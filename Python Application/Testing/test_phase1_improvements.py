"""Regression tests for the Phase 1 improvements: stable person labels (M1),
model validation and startup manifest (M3), rate-limited error reporting (M4),
class-aware detector smoothing (M5), single-flip frame orientation (S1),
trajectory transform (S2), warm-up size (S3), and command-line words (S5).
"""
import io
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
import depth
import models
import movement
import stream
from models import (
    DEPTH_TASKS,
    DepthSmoother,
    Detection,
    check_model_task,
    load_model,
    resolve_model_path,
)
from receiver import FrameReceiver
from stream import DisplayStats, ErrorReporter, _timing_lines


# --------------------------------------------------------------------------
# M1: stable person labels
# --------------------------------------------------------------------------
class StableLabelTests(unittest.TestCase):
    def labels(self, detections):
        with patch("stream.cv2.putText") as put_text:
            stream.draw_detections(np.zeros((200, 200, 3), np.uint8), detections)
        return [call.args[1] for call in put_text.call_args_list]

    def test_label_follows_the_person_not_the_detection_order(self):
        a = Detection((10, 10, 50, 90), "person", 0, 0.9, track_id=7, movement="stationary")
        b = Detection((110, 10, 150, 90), "person", 0, 0.8, track_id=3, movement="locomotion")
        first = self.labels([a, b])
        swapped = self.labels([b, a])
        self.assertEqual(sorted(first), sorted(swapped))
        self.assertTrue(any(text.startswith("P7 stationary") for text in first))
        self.assertTrue(any(text.startswith("P3 locomotion") for text in first))

# --------------------------------------------------------------------------
# M3: model loading, task validation, manifest
# --------------------------------------------------------------------------
class ModelValidationTests(unittest.TestCase):
    def test_wrong_task_is_rejected_with_a_clear_message(self):
        pose_model = SimpleNamespace(task="pose", names={0: "person"})
        with self.assertRaisesRegex(ValueError, "'pose' model, but the depth model needs a depth"):
            load_model("pose_model.pt", "depth model", DEPTH_TASKS, loader=lambda p: pose_model)

    def test_matching_task_and_test_doubles_are_accepted(self):
        check_model_task(SimpleNamespace(task="depth"), DEPTH_TASKS, "d.pt", "depth model")
        check_model_task(SimpleNamespace(), DEPTH_TASKS, "d.pt", "depth model")  # no task attr

    def test_missing_file_error_lists_available_models(self):
        def loader(path):
            raise FileNotFoundError(path)

        with self.assertRaises(FileNotFoundError) as caught:
            load_model("no_such_model.pt", "object detector", models.DETECTOR_TASKS, loader)
        message = str(caught.exception)
        self.assertIn("object detector file 'no_such_model.pt' was not found", message)
        self.assertIn("config.py", message)

    def test_model_file_names_resolve_to_the_weights_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "weights.pt").write_bytes(b"x")
            with patch("models.MODEL_DIR", Path(folder)):
                self.assertEqual(resolve_model_path("weights.pt"), str(Path(folder) / "weights.pt"))
                self.assertEqual(resolve_model_path("absent.pt"), "absent.pt")
            absolute = str(Path(folder) / "weights.pt")
            self.assertEqual(resolve_model_path(absolute), absolute)

    def test_missing_model_error_lists_the_weights_folder(self):
        def loader(path):
            raise FileNotFoundError(path)

        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "present.pt").write_bytes(b"x")
            with patch("models.MODEL_DIR", Path(folder)):
                with self.assertRaises(FileNotFoundError) as caught:
                    load_model("absent.pt", "depth model", models.DEPTH_TASKS, loader)
        message = str(caught.exception)
        self.assertIn(str(Path(folder)), message)
        self.assertIn("present.pt", message)

    def test_configured_models_are_in_the_weights_folder(self):
        if not config.MODEL_DIR.is_dir():
            self.skipTest("weights folder not present")
        names = [config.DEPTH_MODEL_PATH, config.POSE_MODEL_PATH]
        names += [cfg.path for cfg in config.MODELS]
        if config.POSE_DEPTH_SOURCE == "segmentation":
            names.append(config.SEGMENTATION_MODEL_PATH)
        for name in names:
            with self.subTest(model=name):
                self.assertTrue((config.MODEL_DIR / name).is_file())

    def test_real_pose_weights_in_the_depth_slot_fail_at_startup(self):
        if not (config.MODEL_DIR / "pose_model.pt").exists():
            self.skipTest("pose_model.pt not present")
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "'pose' model"):
                models.DepthEstimator(str(config.MODEL_DIR / "pose_model.pt"), 640)

    def test_report_runtime_prints_device_per_loaded_model(self):
        backend = SimpleNamespace(fp16=True, parameters=lambda: iter([]))
        loaded = SimpleNamespace(
            task="detect", names={0: "x"},
            predictor=SimpleNamespace(device="cuda:0", model=backend),
        )
        detector = SimpleNamespace(path="object_model.pt", model=loaded)
        pose = SimpleNamespace(path="pose_model.pt", model=None,
                               segmentation_path=None, segmentation_model=None)
        output = io.StringIO()
        with redirect_stdout(output):
            depth.report_runtime([detector], SimpleNamespace(), pose)
        self.assertEqual(
            output.getvalue().strip(),
            "detector 1: object_model.pt -> device=cuda:0 fp16=True dtype=None",
        )


# --------------------------------------------------------------------------
# M4: error reporting without traceback spam
# --------------------------------------------------------------------------
class ErrorReporterTests(unittest.TestCase):
    def raise_and_report(self, reporter, error):
        try:
            raise error
        except Exception:
            reporter.report()

    def test_repeated_errors_print_one_traceback_then_summaries(self):
        reporter = ErrorReporter("depth", interval_s=5.0)
        clock = {"t": 0.0}
        output = io.StringIO()
        with patch("stream.time.perf_counter", side_effect=lambda: clock["t"]), patch(
            "stream.traceback.print_exc"
        ) as print_exc, redirect_stdout(output):
            for step in range(20):  # 20 identical errors over 2 s
                clock["t"] = step * 0.1
                self.raise_and_report(reporter, RuntimeError("model down"))
            self.assertEqual(print_exc.call_count, 1)
            self.assertNotIn("more error", output.getvalue())

            clock["t"] = 6.0  # interval elapsed -> one summary line
            self.raise_and_report(reporter, RuntimeError("model down"))
            self.assertIn("[depth] 20 more error(s)", output.getvalue())
            self.assertIn("latest: RuntimeError: model down", output.getvalue())

            reporter.recovered()
            self.assertIn("[depth] recovered after 21 error(s)", output.getvalue())

            clock["t"] = 7.0  # a new failure after recovery is shown in full
            self.raise_and_report(reporter, ValueError("bad input"))
            self.assertEqual(print_exc.call_count, 2)
        self.assertEqual(reporter.count, 22)

    def test_recovered_is_silent_without_errors(self):
        reporter = ErrorReporter("inference")
        output = io.StringIO()
        with redirect_stdout(output):
            reporter.recovered()
        self.assertEqual(output.getvalue(), "")

    def test_worker_counts_errors_and_keeps_running(self):
        class Receiver:
            running = True
            frames = [np.zeros((2, 2, 3))] * 4

            def get_new_frame(self, last_id, timeout=None, copy=True):
                if self.frames:
                    self.frames = self.frames[1:]
                    return np.zeros((2, 2, 3)), last_id + 1
                self.running = False
                return None, last_id

        pose = SimpleNamespace(last_result=None, last_ms=0.0)
        worker = stream.InferenceWorker(Receiver(), [], pose, SimpleNamespace(depth_map=None))
        effects = [RuntimeError("x"), RuntimeError("x"), RuntimeError("x"), []]
        with patch("stream.process_frame", side_effect=effects), patch(
            "stream.traceback.print_exc"
        ) as print_exc, patch("stream.time.sleep"), redirect_stdout(io.StringIO()):
            worker.run()
        self.assertEqual(print_exc.call_count, 1)
        self.assertEqual(worker.errors.count, 3)
        self.assertEqual(worker.inferred, 1)

# --------------------------------------------------------------------------
# M5: class-aware smoothing
# --------------------------------------------------------------------------
class ClassAwareSmoothingTests(unittest.TestCase):
    def test_overlapping_objects_of_different_classes_are_not_blended(self):
        smoother = DepthSmoother(alpha=0.5, box_alpha=0.5, fast_alpha=None)
        smoother.update([Detection((0, 0, 100, 100), "cup", 1, 0.9, depth=1.0)])
        bottle = Detection((4, 4, 104, 104), "bottle", 2, 0.9, depth=3.0)
        smoother.update([bottle])
        self.assertEqual(bottle.box, (4, 4, 104, 104))
        self.assertEqual(bottle.depth, 3.0)
        self.assertEqual(len(smoother.tracks), 2)

    def test_same_class_is_still_smoothed(self):
        smoother = DepthSmoother(alpha=0.5, box_alpha=0.5, fast_alpha=None)
        smoother.update([Detection((0, 0, 100, 100), "cup", 1, 0.9, depth=1.0)])
        cup = Detection((4, 4, 104, 104), "cup", 1, 0.9, depth=3.0)
        smoother.update([cup])
        self.assertEqual(cup.box, (2, 2, 102, 102))
        self.assertEqual(cup.depth, 2.0)

    def test_tracks_without_a_class_still_match(self):
        smoother = DepthSmoother(alpha=0.5, box_alpha=0.5, fast_alpha=None)
        smoother.tracks.append({"box": (0, 0, 10, 10), "value": None, "missed": 0})
        detection = Detection((0, 0, 10, 10), "cup", 1, 0.9)
        smoother.update([detection])
        self.assertEqual(len(smoother.tracks), 1)


# --------------------------------------------------------------------------
# S1: single vertical flip
# --------------------------------------------------------------------------
class OrientationTests(unittest.TestCase):
    def test_decoded_frames_match_the_previous_rotate_and_mirror(self):
        image = np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)
        ok, jpeg = cv2.imencode(".png", image)  # lossless, so pixels compare exactly
        receiver = FrameReceiver(SimpleNamespace(settimeout=lambda t: None))
        receiver.raw = b"\xff\xd8" + b"\x00" * 2 + b"\xff\xd9"  # placeholder
        with patch("receiver.is_complete_jpeg", return_value=True), patch(
            "receiver.cv2.imdecode", return_value=image.copy()
        ):
            receiver.raw = jpeg.tobytes()
            receiver.raw_id = 1
            receiver.eof = True
            receiver._decode_loop()
        frame, _ = receiver.get_new_frame(0, timeout=0)
        expected = cv2.flip(cv2.rotate(image, cv2.ROTATE_180), 1)
        np.testing.assert_array_equal(frame, expected)


# --------------------------------------------------------------------------
# S2: trajectory transform
# --------------------------------------------------------------------------
class TrajectoryTransformTests(unittest.TestCase):
    def test_vectorised_transform_matches_per_point_transform(self):
        rng = np.random.default_rng(1)
        transform = np.array([[0.99, -0.02, 4.0], [0.02, 0.99, -3.0]], np.float32)
        points = [tuple(p) for p in rng.uniform(0, 640, (50, 2))]
        expected = [
            movement.PoseMovementTracker._transform_point(transform, p) for p in points
        ]
        np.testing.assert_allclose(
            movement._transform_points(transform, points), expected, atol=1e-3
        )
        self.assertEqual(movement._transform_points(transform, []), [])

    def run_tracker_twice(self, transform):
        keypoints = np.full((17, 3), 0.9, np.float32)
        keypoints[:, :2] = 50
        boxes = SimpleNamespace(
            xyxy=SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([[10, 10, 90, 90]]))),
            conf=SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([0.9]))),
            cls=SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([0]))),
            __len__=lambda self=None: 1,
        )

        class Boxes:
            xyxy = boxes.xyxy
            conf = boxes.conf
            cls = boxes.cls

            def __len__(self):
                return 1

        result = SimpleNamespace(
            boxes=Boxes(),
            keypoints=SimpleNamespace(data=SimpleNamespace(
                cpu=lambda: SimpleNamespace(numpy=lambda: np.array([keypoints])))),
        )
        model = SimpleNamespace(names={}, predict=lambda *a, **k: [result])
        with patch("movement.YOLO", side_effect=[model]):
            tracker = movement.PoseMovementTracker("pose.pt", "seg.pt")
        frame = np.zeros((100, 100, 3), np.uint8)
        with patch.object(tracker, "_camera_transform", return_value=(np.eye(2, 3, dtype=np.float32), True)):
            tracker.run(frame)
        trajectory_before = tracker.tracks[1]["trajectory"]
        points_before = list(trajectory_before)
        with patch.object(tracker, "_camera_transform", return_value=(transform, True)):
            tracker.run(frame)
        return trajectory_before, points_before, tracker.tracks[1]["trajectory"]

    def test_identity_transform_does_not_rebuild_the_trajectory(self):
        before, _, after = self.run_tracker_twice(np.eye(2, 3, dtype=np.float32))
        self.assertIs(before, after)

    def test_camera_motion_still_moves_stored_points(self):
        shift = np.array([[1, 0, 10], [0, 1, 0]], np.float32)
        before, points_before, after = self.run_tracker_twice(shift)
        self.assertIsNot(before, after)
        self.assertAlmostEqual(after[0][0], points_before[0][0] + 10, places=3)


# --------------------------------------------------------------------------
# S3: warm-up dimensions
# --------------------------------------------------------------------------
class WarmupTests(unittest.TestCase):
    def test_default_warmup_uses_the_esp32_frame_size(self):
        self.assertEqual(config.WARMUP_SHAPE, (480, 640, 3))


# --------------------------------------------------------------------------
# S5: command-line options
# --------------------------------------------------------------------------
class CommandLineTests(unittest.TestCase):
    def flags(self, *words):
        import importlib
        with patch.object(sys, "argv", ["depth.py", *words]):
            module = importlib.reload(config)
            flags = (module.DEBUG, module.WEBCAM, module.RECORD, module.TIMING_LOG)
        importlib.reload(config)  # restore the test run's own settings
        return flags

    def test_words_switch_features_on(self):
        self.assertEqual(self.flags(), (False, False, False, False))
        self.assertEqual(self.flags("debug", "record"), (True, False, True, False))
        self.assertEqual(self.flags("webcam", "timelog"), (False, True, False, True))
        self.assertEqual(self.flags("-q", "Testing"), (False, False, False, False))

    def test_webcam_uses_the_configured_camera_index(self):
        class Capture:
            def isOpened(self):
                return False

            def release(self):
                pass

        stub = SimpleNamespace(warmup=lambda *a: None, reset=lambda: None)
        with patch.object(depth, "WEBCAM", True), patch.object(depth, "CAMERA_INDEX", 3), patch.object(
            depth, "MODELS", []
        ), patch.object(depth, "DepthEstimator", return_value=stub), patch.object(
            depth, "PoseMovementTracker", return_value=stub
        ), patch("depth.cv2.VideoCapture", return_value=Capture()) as capture, patch(
            "depth.cv2.destroyAllWindows"
        ), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "camera index 3"):
                depth.main()
        capture.assert_called_once_with(3)


if __name__ == "__main__":
    unittest.main()
