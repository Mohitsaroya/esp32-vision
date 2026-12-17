"""Regression tests for the Phase 1 improvements: stable person labels (M1),
model validation and startup manifest (M3), rate-limited error reporting (M4),
class-aware detector smoothing (M5), single-flip frame orientation (S1),
trajectory transform (S2), webcam warm-up (S3), and command-line options (S5).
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
    describe_environment,
    describe_model,
    file_fingerprint,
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

    def test_hud_reports_people_count(self):
        timing = {"people": 2, "mode": "synced"}
        self.assertIn("People: 2", _timing_lines(timing))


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

    def test_relative_model_paths_resolve_from_any_working_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "weights.pt").write_bytes(b"x")
            with patch("models.APP_DIR", Path(folder)):
                self.assertEqual(resolve_model_path("weights.pt"), str(Path(folder) / "weights.pt"))
                self.assertEqual(resolve_model_path("absent.pt"), "absent.pt")
            absolute = str(Path(folder) / "weights.pt")
            self.assertEqual(resolve_model_path(absolute), absolute)

    def test_real_pose_weights_in_the_depth_slot_fail_at_startup(self):
        if not (APP_DIR / "pose_model.pt").exists():
            self.skipTest("pose_model.pt not present")
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "'pose' model"):
                models.DepthEstimator(str(APP_DIR / "pose_model.pt"), 640)

    def test_fingerprint_and_manifest_line(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.pt"
            path.write_bytes(b"abc")
            self.assertEqual(file_fingerprint(str(path)), "ba7816bf8f01")
            self.assertEqual(file_fingerprint(str(Path(folder) / "none")), "unavailable")
            model = SimpleNamespace(task="detect", names={0: "a", 1: "b"})
            line = describe_model("detector 1", str(path), model)
        self.assertIn("task=detect", line)
        self.assertIn("classes=2", line)
        self.assertIn("sha256=ba7816bf8f01", line)
        self.assertIn("not initialised", line)

    def test_environment_lines_name_the_libraries(self):
        lines = describe_environment()
        self.assertIn("torch", lines[0])
        self.assertIn("ultralytics", lines[0])
        self.assertTrue(lines[1].startswith("  GPU:"))

    def test_report_runtime_prints_manifest_for_loaded_models(self):
        backend = SimpleNamespace(fp16=False, parameters=lambda: iter([]))
        loaded = SimpleNamespace(
            task="detect", names={0: "x"},
            predictor=SimpleNamespace(device="cpu", model=backend),
        )
        detector = SimpleNamespace(path="object_model.pt", model=loaded)
        depth_model = SimpleNamespace(path="depth_model.pt", model=SimpleNamespace(
            task="depth", names={}, predictor=SimpleNamespace(device="cpu", model=backend)))
        pose = SimpleNamespace(path="pose_model.pt", model=None, segmentation_path=None,
                               segmentation_model=None)
        output = io.StringIO()
        with redirect_stdout(output):
            depth.report_runtime([detector], depth_model, pose)
        text = output.getvalue()
        self.assertIn("Runtime:", text)
        self.assertIn("detector 1: object_model.pt", text)
        self.assertIn("depth: depth_model.pt", text)
        self.assertNotIn("pose:", text)
        silent = io.StringIO()
        with redirect_stdout(silent):
            depth.report_runtime([], SimpleNamespace(), SimpleNamespace())
        self.assertEqual(silent.getvalue(), "")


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

            clock["t"] = 6.5  # a new kind of error gets its own traceback
            self.raise_and_report(reporter, ValueError("bad input"))
            self.assertEqual(print_exc.call_count, 2)

            reporter.recovered()
            self.assertIn("[depth] recovered after 22 error(s)", output.getvalue())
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

    def test_hud_shows_error_counts(self):
        stats = DisplayStats(
            SimpleNamespace(received=0),
            SimpleNamespace(errors=SimpleNamespace(count=3)),
            SimpleNamespace(),
            "synced",
            SimpleNamespace(errors=SimpleNamespace(count=1)),
        )
        lines = _timing_lines(stats.on_present(1.0, 1, None, None))
        self.assertIn("Errors: inference 3 | depth 1", lines)
        clean = DisplayStats(SimpleNamespace(received=0), SimpleNamespace(), None, "synced")
        self.assertFalse(any(
            line.startswith("Errors") for line in _timing_lines(clean.on_present(1.0, 1, None, None))
        ))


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
    class Model:
        def __init__(self):
            self.shapes = []

        def warmup(self, shape=None):
            self.shapes.append(shape)

    def capture(self, width, height):
        values = {cv2.CAP_PROP_FRAME_WIDTH: width, cv2.CAP_PROP_FRAME_HEIGHT: height}
        return SimpleNamespace(get=lambda prop: values[prop])

    def test_default_warmup_uses_the_esp32_frame_size(self):
        self.assertEqual(config.WARMUP_SHAPE, (480, 640, 3))

    def test_four_by_three_webcam_needs_no_extra_warmup(self):
        models_ = [self.Model(), self.Model(), self.Model()]
        result = depth.warmup_for_capture(self.capture(1280, 960), [models_[0]], models_[1], models_[2])
        self.assertIsNone(result)
        self.assertEqual([m.shapes for m in models_], [[], [], []])

    def test_widescreen_webcam_warms_every_model_at_its_size(self):
        models_ = [self.Model(), self.Model(), self.Model()]
        with redirect_stdout(io.StringIO()):
            result = depth.warmup_for_capture(
                self.capture(1280, 720), [models_[0]], models_[1], models_[2]
            )
        self.assertEqual(result, (720, 1280))
        self.assertEqual([m.shapes for m in models_], [[(720, 1280, 3)]] * 3)

    def test_unknown_capture_size_is_ignored(self):
        self.assertIsNone(depth.warmup_for_capture(object(), [], None, None))
        self.assertIsNone(depth.warmup_for_capture(self.capture(0, 0), [], None, None))


# --------------------------------------------------------------------------
# S5: command-line options
# --------------------------------------------------------------------------
class CommandLineTests(unittest.TestCase):
    def test_flags_and_legacy_words(self):
        args = config.parse_cli(["debug", "--webcam", "--camera", "2", "--port", "6000", "--no-sync"])
        self.assertTrue(args.debug and args.webcam)
        self.assertEqual((args.camera, args.port, args.sync), (2, 6000, False))
        self.assertEqual(args.unknown, [])
        legacy = config.parse_cli(["webcam"])
        self.assertTrue(legacy.webcam)
        self.assertFalse(legacy.debug)

    def test_defaults_match_the_previous_constants(self):
        args = config.parse_cli([])
        self.assertEqual((args.host, args.port, args.camera), ("0.0.0.0", 5001, 0))
        self.assertTrue(args.sync)
        self.assertFalse(args.debug or args.webcam)

    def test_unknown_arguments_never_exit(self):
        args = config.parse_cli(["-q", "Testing", "--deb"])  # e.g. a test runner's
        self.assertEqual(args.unknown, ["-q", "Testing", "--deb"])
        self.assertFalse(args.debug)  # abbreviations are not expanded

    def test_help_prints_options_and_exits(self):
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as caught:
            depth.check_cli(["--help"])
        self.assertEqual(caught.exception.code, 0)
        for option in ("--debug", "--webcam", "--camera", "--port", "--no-sync"):
            self.assertIn(option, output.getvalue())

    def test_unknown_arguments_are_reported(self):
        output = io.StringIO()
        with patch.object(depth, "CLI", SimpleNamespace(unknown=["--fast"])), redirect_stdout(output):
            depth.check_cli(["--fast"])
        self.assertIn("Ignoring unrecognised arguments: --fast", output.getvalue())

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
