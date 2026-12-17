"""Tests for the overlay-latency optimisations: frame/result synchronisation,
keypoint depth sampling, adaptive smoothing, depth staleness, vectorised pose
change, and half-resolution camera-motion estimation."""
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
import movement
import stream
from models import (
    DepthEstimator,
    DepthSmoother,
    Detection,
    adaptive_alpha,
    adaptive_smooth_box,
    describe_runtime,
    smooth_box,
)
from movement import (
    PoseMovementTracker,
    PoseSample,
    _body_root,
    _body_scale,
    _pose_change,
    _prepare_flow_gray,
    classify_movement,
)
from receiver import FrameReceiver, WebcamFrameReceiver
from stream import (
    DisplayStats,
    InferenceResult,
    InferenceWorker,
    current_depth_map,
    process_frame,
    read_frame,
    run_stream,
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def stamped(index, shape=(24, 32, 3)):
    frame = np.zeros(shape, dtype=np.uint8)
    frame[0, 0, 0] = index
    return frame


def stamp(frame):
    return int(frame[0, 0, 0])


class TimedReceiver:
    """Receiver test double with frame timestamps (like the real ones)."""

    def __init__(self, frames, interval=0.0):
        self.frames = list(frames)
        self.interval = interval
        self.cond = threading.Condition()
        self.frame = None
        self.frame_id = 0
        self.frame_time = None
        self.running = True
        self.received = 0
        self.dropped = 0
        self.superseded = 0
        self.stopped = False
        self.joined = False
        self.thread = threading.Thread(target=self._produce, daemon=True)

    def start(self):
        self.thread.start()

    def _produce(self):
        for frame in self.frames:
            if self.stopped:
                break
            time.sleep(self.interval)
            with self.cond:
                self.frame = frame
                self.frame_id += 1
                self.frame_time = time.perf_counter()
                self.received += 1
                self.cond.notify_all()
        with self.cond:
            self.running = False
            self.cond.notify_all()

    def get_new_frame_info(self, last_id, timeout=None, copy=True):
        with self.cond:
            self.cond.wait_for(
                lambda: self.frame_id != last_id or not self.running, timeout
            )
            if self.frame_id == last_id:
                return None, last_id, None
            frame = self.frame.copy() if copy else self.frame
            return frame, self.frame_id, self.frame_time

    def get_new_frame(self, last_id, timeout=None, copy=True):
        frame, frame_id, _ = self.get_new_frame_info(last_id, timeout, copy)
        return frame, frame_id

    def stop(self):
        self.stopped = True

    def join(self, timeout=2):
        self.joined = True
        self.thread.join(timeout)


class NullPose:
    last_result = None
    last_ms = 0.0

    def run(self, frame, depth_map):
        return []


class NullDepth:
    depth_map = None
    depth_time = None
    last_ms = 0.0

    def run(self, frame, captured_at=None):
        pass


def headless_window():
    return (
        patch("stream.cv2.namedWindow"),
        patch("stream.cv2.getWindowImageRect", return_value=(0, 0, 32, 24)),
        patch("stream.cv2.imshow"),
        patch("stream.cv2.waitKey", return_value=-1),
    )


# --------------------------------------------------------------------------
# Frame / result synchronisation
# --------------------------------------------------------------------------
class SynchronisationTests(unittest.TestCase):
    def test_worker_binds_each_result_to_its_source_frame(self):
        receiver = TimedReceiver([stamped(1), stamped(2)])
        worker = InferenceWorker(receiver, [], NullPose(), NullDepth())

        def fake_process(frame, *args, **kwargs):
            return [Detection((0, 0, 1, 1), f"src{stamp(frame)}", 1, 0.9)]

        with patch("stream.process_frame", side_effect=fake_process):
            receiver.start()
            worker.run()
        result = worker.latest_result()
        self.assertIsInstance(result, InferenceResult)
        self.assertEqual(result.detections[0].label, f"src{stamp(result.frame)}")
        self.assertEqual(result.frame_id, receiver.frame_id)
        self.assertIsNotNone(result.captured_at)
        self.assertGreaterEqual(result.completed_at, result.captured_at)
        self.assertTrue(worker.finished)

    def test_wait_for_result_blocks_until_new_result_and_ends_cleanly(self):
        worker = InferenceWorker(TimedReceiver([]), [], NullPose(), NullDepth())
        started = time.perf_counter()
        self.assertIsNone(worker.wait_for_result(0, timeout=0.05))
        self.assertGreaterEqual(time.perf_counter() - started, 0.04)

        def publish():
            time.sleep(0.05)
            with worker.result_cond:
                worker._seq = 1
                worker._result = InferenceResult(1, stamped(5), 5, 0.0)
                worker.result_cond.notify_all()

        threading.Thread(target=publish).start()
        result = worker.wait_for_result(0, timeout=2)
        self.assertEqual(result.frame_id, 5)
        # Same sequence number -> nothing new; finished -> returns promptly.
        with worker.result_cond:
            worker.finished = True
            worker.result_cond.notify_all()
        started = time.perf_counter()
        self.assertIsNone(worker.wait_for_result(1, timeout=2))
        self.assertLess(time.perf_counter() - started, 0.5)

    def test_worker_counts_frames_skipped_while_busy(self):
        class Jumping:
            running = True
            ids = [1, 4, 5]

            def get_new_frame(self, last_id, timeout=None, copy=True):
                if self.ids:
                    return stamped(1), self.ids.pop(0)
                self.running = False
                return None, last_id

        worker = InferenceWorker(Jumping(), [], NullPose(), NullDepth())
        with patch("stream.process_frame", return_value=[]):
            worker.run()
        self.assertEqual(worker.inferred, 3)
        self.assertEqual(worker.skipped, 2)

    def test_synced_display_draws_overlay_on_its_own_frame_only(self):
        """End to end with real threads: fast camera, slow inference."""
        frames = [stamped(i) for i in range(1, 41)]
        receiver = TimedReceiver(frames, interval=0.005)
        drawn = []

        def slow_process(frame, *args, **kwargs):
            time.sleep(0.03)  # inference slower than the camera
            return [Detection((0, 0, 1, 1), str(stamp(frame)), 1, 0.9)]

        def record(frame, detections, pose_result=None):
            drawn.append((stamp(frame), int(detections[0].label)))

        windows = headless_window()
        with patch("stream.process_frame", side_effect=slow_process), patch(
            "stream.draw_detections", side_effect=record
        ), windows[0], windows[1], windows[2], windows[3]:
            stop, count = run_stream(
                receiver, [], NullPose(), NullDepth(), False, 0, "t",
                sync_overlay=True,
            )
        self.assertFalse(stop)
        self.assertGreater(len(drawn), 3)
        for shown, source in drawn:
            self.assertEqual(shown, source)
        self.assertEqual(count, len(drawn))
        self.assertTrue(receiver.joined)

    def test_latest_mode_still_available_and_reports_overlay_offset(self):
        frames = [stamped(i) for i in range(1, 41)]
        receiver = TimedReceiver(frames, interval=0.005)
        offsets = []
        original_present = stream.DisplayStats.on_present

        def spy(self, now, frame_id, captured_at, source):
            timing = original_present(self, now, frame_id, captured_at, source)
            if source is not None:
                offsets.append(timing["overlay_offset_frames"])
            return timing

        def slow_process(frame, *args, **kwargs):
            time.sleep(0.03)
            return []

        windows = headless_window()
        with patch("stream.process_frame", side_effect=slow_process), patch.object(
            stream.DisplayStats, "on_present", spy
        ), windows[0], windows[1], windows[2], windows[3]:
            run_stream(
                receiver, [], NullPose(), NullDepth(), False, 0, "t",
                sync_overlay=False,
            )
        self.assertTrue(offsets)
        self.assertTrue(all(offset >= 0 for offset in offsets))
        self.assertGreater(max(offsets), 0)  # the trailing the sync mode removes

    def test_synced_display_shows_raw_frames_when_inference_stalls(self):
        receiver = TimedReceiver([stamped(i) for i in range(1, 6)], interval=0.03)
        drawn_overlays = []
        shown = []

        def failing_process(*args, **kwargs):
            raise RuntimeError("model down")

        windows = headless_window()
        with patch("stream.process_frame", side_effect=failing_process), patch(
            "stream.traceback.print_exc"
        ), patch("stream.STALE_AFTER_S", 0.0), patch(
            "stream.draw_detections",
            side_effect=lambda *a, **k: drawn_overlays.append(a),
        ), windows[0], windows[1], patch(
            "stream.cv2.imshow", side_effect=lambda name, frame: shown.append(frame)
        ), windows[3]:
            stop, count = run_stream(
                receiver, [], NullPose(), NullDepth(), False, 0, "t",
                sync_overlay=True,
            )
        self.assertFalse(stop)
        self.assertGreater(count, 0)
        self.assertEqual(drawn_overlays, [])

    def test_synced_display_quits_on_key_and_stops_everything(self):
        receiver = TimedReceiver([stamped(i) for i in range(1, 200)], interval=0.01)
        windows = headless_window()
        with patch("stream.process_frame", return_value=[]), windows[0], windows[
            1
        ], windows[2], patch("stream.cv2.waitKey", return_value=ord("q")):
            stop, count = run_stream(
                receiver, [], NullPose(), NullDepth(), True, 0, "t",
                sync_overlay=True,
            )
        self.assertTrue(stop)
        self.assertEqual(count, 1)
        self.assertTrue(receiver.stopped and receiver.joined)

    def test_synced_debug_hud_reports_zero_overlay_offset(self):
        receiver = TimedReceiver([stamped(i) for i in range(1, 6)], interval=0.01)
        captured = []
        windows = headless_window()
        with patch("stream.process_frame", return_value=[]), patch(
            "stream.DEBUG", True
        ), patch(
            "stream.draw_hud", side_effect=lambda *a: captured.append(a[-1])
        ), windows[0], windows[1], windows[2], windows[3]:
            run_stream(
                receiver, [], NullPose(), NullDepth(), False, 0, "t",
                sync_overlay=True,
            )
        self.assertTrue(captured)
        for timing in captured:
            self.assertEqual(timing["overlay_offset_frames"], 0)
            self.assertEqual(timing["overlay_offset_ms"], 0.0)
            self.assertGreaterEqual(timing["frame_age_ms"], 0.0)
            self.assertEqual(timing["mode"], "synced")

    def test_display_stats_and_hud_lines(self):
        receiver = SimpleNamespace(received=0, superseded=3)
        worker = SimpleNamespace(skipped=2)
        depth = SimpleNamespace(depth_time=9.5)
        stats = DisplayStats(receiver, worker, depth, "latest")
        stats._camera_mark = (8.0, 0)
        receiver.received = 30
        timing = stats.on_present(10.0, 12, 9.9, (9, 9.7))
        self.assertEqual(timing["overlay_offset_frames"], 3)
        self.assertAlmostEqual(timing["overlay_offset_ms"], 200.0)
        self.assertAlmostEqual(timing["frame_age_ms"], 100.0)
        self.assertAlmostEqual(timing["depth_age_ms"], 500.0)
        self.assertAlmostEqual(timing["camera_fps"], 15.0)
        lines = stream._timing_lines(timing)
        self.assertIn("Overlay vs frame: 3 frames (200 ms)", lines)
        self.assertIn("Frame age at display: 100 ms", lines)
        self.assertIn("Skipped: 2 inference / 3 decode", lines)
        self.assertIn("Overlay vs frame: no overlay", stream._timing_lines(
            stats.on_present(10.5, 13, None, None)
        ))
        self.assertEqual(stream._timing_lines(None), [])

    def test_read_frame_supports_receivers_without_timestamps(self):
        class Plain:
            def get_new_frame(self, last_id, timeout=None, copy=True):
                return stamped(1), last_id + 1

        frame, frame_id, captured_at = read_frame(Plain(), 0)
        self.assertEqual((stamp(frame), frame_id, captured_at), (1, 1, None))


# --------------------------------------------------------------------------
# Receivers: timestamps, newest-frame-wins buffering
# --------------------------------------------------------------------------
class ReceiverTimestampTests(unittest.TestCase):
    def test_tcp_receiver_keeps_only_the_newest_jpeg_and_stamps_it(self):
        receiver = FrameReceiver.__new__(FrameReceiver)
        FrameReceiver.__init__(receiver, SimpleNamespace(settimeout=lambda t: None))
        ok, encoded = cv2.imencode(".jpg", np.full((8, 8, 3), 90, np.uint8))
        receiver.raw = encoded.tobytes()
        receiver.raw_id = 3  # two JPEGs were overwritten before decoding
        receiver.raw_time = 123.0
        receiver.eof = True
        receiver._decode_loop()
        frame, frame_id, captured_at = receiver.get_new_frame_info(0, timeout=0)
        self.assertEqual(frame_id, 1)
        self.assertEqual(captured_at, 123.0)
        self.assertEqual(receiver.superseded, 2)
        self.assertEqual(receiver.get_new_frame(1, timeout=0), (None, 1))

    def test_webcam_receiver_stamps_frames(self):
        class Capture:
            reads = 0

            def read(self):
                self.reads += 1
                return (self.reads == 1), np.zeros((2, 2, 3), np.uint8)

            def release(self):
                pass

        receiver = WebcamFrameReceiver(Capture())
        with patch("builtins.print"):
            receiver._read_loop()
        frame, frame_id, captured_at = receiver.get_new_frame_info(0, timeout=0)
        self.assertEqual(frame_id, 1)
        self.assertIsInstance(captured_at, float)
        self.assertEqual(
            receiver.get_new_frame_info(1, timeout=0), (None, 1, None)
        )


# --------------------------------------------------------------------------
# Depth: staleness and keypoint sampling
# --------------------------------------------------------------------------
class DepthTests(unittest.TestCase):
    def test_depth_snapshot_pairs_map_and_time(self):
        with patch("models.YOLO", return_value=SimpleNamespace()):
            estimator = DepthEstimator("depth.pt", imgsz=32)
        depth = np.ones((2, 2), np.float32)
        with patch.object(estimator, "estimate", return_value=depth):
            estimator.run(np.zeros((2, 2, 3)), captured_at=5.0)
        depth_map, captured_at = estimator.snapshot()
        self.assertIs(depth_map, depth)
        self.assertEqual(captured_at, 5.0)
        estimator.reset()
        self.assertEqual(estimator.snapshot(), (None, None))
        replacement = np.zeros((1, 1))
        estimator.depth_map = replacement  # set directly (as tests/tools may)
        self.assertIs(estimator.snapshot()[0], replacement)

    def test_stale_depth_maps_are_not_used(self):
        depth = SimpleNamespace(
            snapshot=lambda: (np.ones((2, 2)), 1.0), depth_map=None
        )
        self.assertIsNotNone(current_depth_map(depth, frame_time=1.5, max_age_s=1.0))
        self.assertIsNone(current_depth_map(depth, frame_time=2.5, max_age_s=1.0))
        self.assertIsNotNone(current_depth_map(depth, frame_time=None))
        legacy = SimpleNamespace(depth_map=np.ones((1, 1)))
        self.assertIsNotNone(current_depth_map(legacy, frame_time=99.0))
        self.assertIsNone(current_depth_map(SimpleNamespace(depth_map=None), 1.0))

    def test_process_frame_drops_stale_depth_for_labels_and_pose(self):
        pose_calls = []

        class Pose(NullPose):
            def run(self, frame, depth_map):
                pose_calls.append(depth_map)
                return []

        class Detector:
            cfg = SimpleNamespace(show_depth=True, depth_percentile=5)
            cache = [Detection((0, 0, 2, 2), "cup", 1, 0.9)]
            smoother = None

            def due(self, tick):
                return False

        depth = SimpleNamespace(
            snapshot=lambda: (np.full((4, 4), 2.0, np.float32), 0.0),
            depth_map=None,
        )
        fresh = process_frame(
            np.zeros((4, 4, 3)), 0, [Detector()], Pose(), depth, None, frame_time=0.5
        )
        stale = process_frame(
            np.zeros((4, 4, 3)), 0, [Detector()], Pose(), depth, None,
            frame_time=0.0 + config.DEPTH_MAX_AGE_S + 1,
        )
        self.assertEqual(fresh[0].depth, 2.0)
        self.assertIsNone(stale[0].depth)
        self.assertIsNotNone(pose_calls[0])
        self.assertIsNone(pose_calls[1])

    def test_keypoint_depth_uses_median_of_confident_torso_patches(self):
        depth_map = np.full((48, 64), 9.0, np.float32)  # background
        depth_map[10:40, 20:44] = 2.0                    # person
        depth_map[12, 22] = 0.0                          # invalid pixel
        depth_map[13, 23] = np.nan
        keypoints = np.zeros((17, 3), np.float32)
        # Frame is 2x the depth-map resolution.
        keypoints[5] = (50, 30, 0.9)
        keypoints[6] = (80, 30, 0.9)
        keypoints[11] = (50, 70, 0.9)
        keypoints[12] = (80, 70, 0.1)   # low confidence: ignored
        depth = DepthEstimator.depth_at_keypoints(depth_map, keypoints, (96, 128, 3))
        self.assertEqual(depth, 2.0)

    def test_keypoint_depth_needs_enough_valid_keypoints(self):
        depth_map = np.full((10, 10), 3.0, np.float32)
        keypoints = np.zeros((17, 3), np.float32)
        keypoints[5] = (5, 5, 0.9)
        self.assertIsNone(
            DepthEstimator.depth_at_keypoints(depth_map, keypoints, (10, 10, 3))
        )
        keypoints[6] = (50, 5, 0.9)  # outside the frame: ignored
        self.assertIsNone(
            DepthEstimator.depth_at_keypoints(depth_map, keypoints, (10, 10, 3))
        )
        keypoints[11] = (np.nan, 5, 0.9)  # non-finite: ignored
        self.assertIsNone(
            DepthEstimator.depth_at_keypoints(depth_map, keypoints, (10, 10, 3))
        )
        keypoints[12] = (7, 7, 0.9)
        self.assertEqual(
            DepthEstimator.depth_at_keypoints(depth_map, keypoints, (10, 10, 3)), 3.0
        )
        zero_map = np.zeros((10, 10), np.float32)
        self.assertIsNone(
            DepthEstimator.depth_at_keypoints(zero_map, keypoints, (10, 10, 3))
        )
        self.assertIsNone(DepthEstimator.depth_at_keypoints(depth_map, None, (10, 10)))
        self.assertIsNone(
            DepthEstimator.depth_at_keypoints(depth_map, np.zeros(3), (10, 10))
        )
        self.assertEqual(
            DepthEstimator.depth_at_keypoints(
                depth_map, np.zeros((12, 2)) + 5, (10, 10, 3), indices=(5, 6, 11, 12)
            ),
            3.0,  # keypoints without a confidence column count as confident
        )


class FakeModel:
    def __init__(self, names=None, result=None):
        self.names = names or {}
        self.result = result
        self.predict_calls = []

    def predict(self, *args, **kwargs):
        self.predict_calls.append(kwargs)
        return [self.result]


def pose_result(box, keypoints):
    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value)

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    class Boxes:
        def __init__(self):
            self.xyxy = Tensor([box])
            self.conf = Tensor([0.9])
            self.cls = Tensor([0])

        def __len__(self):
            return 1

    return SimpleNamespace(
        boxes=Boxes(), keypoints=SimpleNamespace(data=Tensor([keypoints]))
    )


class TrackerDepthTests(unittest.TestCase):
    def make_tracker(self, result, **kwargs):
        pose = FakeModel(result=result)
        segment = FakeModel(names={0: "person"})
        with patch("movement.YOLO", side_effect=[pose, segment]) as yolo:
            tracker = PoseMovementTracker("pose.pt", "seg.pt", **kwargs)
        return tracker, pose, segment, yolo

    def test_keypoint_mode_loads_no_segmentation_model(self):
        tracker, pose, segment, yolo = self.make_tracker(None)
        self.assertEqual(yolo.call_count, 1)
        self.assertIsNone(tracker.segmentation_model)
        tracker.warmup()
        self.assertEqual(len(pose.predict_calls), 1)
        self.assertEqual(pose.predict_calls[0]["imgsz"], config.POSE_IMGSZ)
        with self.assertRaises(ValueError):
            self.make_tracker(None, depth_source="mask")

    def test_keypoint_mode_depth_and_box_fallback(self):
        keypoints = np.zeros((17, 3), np.float32)
        keypoints[[5, 6, 11, 12], 0] = (40, 60, 40, 60)
        keypoints[[5, 6, 11, 12], 1] = (40, 40, 70, 70)
        keypoints[[5, 6, 11, 12], 2] = 0.9
        result = pose_result((30, 20, 70, 95), keypoints)
        tracker, pose, segment, _ = self.make_tracker(result)
        depth_map = np.full((100, 100), 5.0, np.float32)
        depth_map[30:80, 35:65] = 2.0
        frame = np.zeros((100, 100, 3), np.uint8)
        with patch.object(
            tracker, "_camera_transform",
            return_value=(np.eye(2, 3, dtype=np.float32), False),
        ):
            found = tracker.run(frame, depth_map)
            self.assertEqual(found[0].depth, 2.0)
            self.assertEqual(segment.predict_calls, [])

            keypoints[:, 2] = 0.0  # torso not visible -> box percentile
            fresh, _, _, _ = self.make_tracker(pose_result((30, 20, 70, 95), keypoints))
            with patch.object(
                fresh, "_camera_transform",
                return_value=(np.eye(2, 3, dtype=np.float32), False),
            ):
                fallback = fresh.run(frame, depth_map)
            expected = DepthEstimator.depth_in_box(
                depth_map, (30, 20, 70, 95), frame.shape, config.DEPTH_PERCENTILE
            )
            self.assertEqual(fallback[0].depth, expected)

            no_depth = tracker.run(frame, None)
            self.assertIsNone(no_depth[0].depth)
        self.assertGreaterEqual(tracker.last_track_ms, 0.0)
        self.assertEqual(tracker.last_seg_ms, 0.0)

    def test_segmentation_mode_is_still_supported(self):
        keypoints = np.full((17, 3), 0.9, np.float32)
        keypoints[:, :2] = 50
        result = pose_result((10, 10, 90, 90), keypoints)
        pose = FakeModel(result=result)
        mask = np.zeros((100, 100))
        mask[20:80, 20:80] = 1
        segment = FakeModel(
            names={0: "person"},
            result=SimpleNamespace(
                boxes=result.boxes, masks=SimpleNamespace(data=result.boxes.xyxy.__class__([mask]))
            ),
        )
        with patch("movement.YOLO", side_effect=[pose, segment]):
            tracker = PoseMovementTracker(
                "pose.pt", "seg.pt", depth_source="segmentation"
            )
        depth_map = np.full((100, 100), 7.0, np.float32)
        depth_map[20:80, 20:80] = 3.0
        with patch.object(
            tracker, "_camera_transform",
            return_value=(np.eye(2, 3, dtype=np.float32), False),
        ):
            found = tracker.run(np.zeros((100, 100, 3), np.uint8), depth_map)
        self.assertEqual(found[0].depth, 3.0)
        self.assertEqual(len(segment.predict_calls), 1)


# --------------------------------------------------------------------------
# Adaptive smoothing
# --------------------------------------------------------------------------
class SmoothingTests(unittest.TestCase):
    def test_small_moves_are_damped_large_moves_snap(self):
        previous = (100, 100, 200, 300)
        jitter = (102, 101, 202, 301)
        self.assertLess(adaptive_alpha(previous, jitter, 0.7, 1.0, 0.15), 0.8)
        damped = adaptive_smooth_box(previous, jitter, 0.7, 1.0, 0.15)
        self.assertTrue(all(o <= v <= n for o, v, n in zip(previous, damped, jitter)))
        self.assertNotEqual(damped, jitter)

        walk = (160, 100, 260, 300)  # 60 px on a 200 px box
        self.assertEqual(adaptive_smooth_box(previous, walk, 0.7, 1.0, 0.15), walk)

    def test_alpha_ramps_monotonically_and_can_be_disabled(self):
        previous = (0, 0, 100, 100)
        alphas = [
            adaptive_alpha(previous, (d, 0, 100 + d, 100), 0.5, 1.0, 0.2)
            for d in range(0, 40, 2)
        ]
        self.assertEqual(alphas[0], 0.5)
        self.assertEqual(alphas[-1], 1.0)
        self.assertTrue(all(a <= b for a, b in zip(alphas, alphas[1:])))
        self.assertEqual(adaptive_alpha(previous, (50, 0, 150, 100), 0.3, None, 0.2), 0.3)
        self.assertEqual(adaptive_alpha(previous, (50, 0, 150, 100), 0.3, 1.0, 0), 0.3)
        self.assertEqual(
            adaptive_smooth_box(previous, (10, 10, 110, 110), 0.5, None, None),
            smooth_box(previous, (10, 10, 110, 110), 0.5),
        )

    def test_detector_boxes_catch_up_in_one_update_after_a_large_move(self):
        smoother = DepthSmoother(box_alpha=0.7)
        smoother.update([Detection((100, 100, 200, 200), "cup", 1, 0.9)])
        moved = Detection((140, 100, 240, 200), "cup", 1, 0.9)
        smoother.update([moved])
        self.assertEqual(moved.box, (140, 100, 240, 200))

    def test_old_fixed_alpha_needed_several_cycles(self):
        """Documents the trailing the adaptive filter removes."""
        box = (100, 100, 200, 200)
        target = (140, 100, 240, 200)
        cycles = 0
        while abs(box[0] - target[0]) > 2:
            box = smooth_box(box, target, 0.3)
            cycles += 1
        self.assertGreaterEqual(cycles, 8)

    def test_pose_track_box_follows_walk_within_one_inference(self):
        keypoints = np.full((17, 3), 0.9, np.float32)
        keypoints[:, :2] = (150, 150)
        model = FakeModel(result=pose_result((100, 50, 200, 350), keypoints))
        with patch("movement.YOLO", side_effect=[model]):
            tracker = PoseMovementTracker("pose.pt", "seg.pt")
        identity = (np.eye(2, 3, dtype=np.float32), True)
        frame = np.zeros((400, 640, 3), np.uint8)
        with patch.object(tracker, "_camera_transform", return_value=identity):
            tracker.run(frame)
            moved_keypoints = keypoints.copy()
            moved_keypoints[:, 0] += 60
            model.result = pose_result((160, 50, 260, 350), moved_keypoints)
            found = tracker.run(frame)
        self.assertEqual(found[0].box, (160, 50, 260, 350))
        self.assertEqual(found[0].track_id, 1)


# --------------------------------------------------------------------------
# Pose change: identical results to the original all-pairs implementation
# --------------------------------------------------------------------------
def reference_pose_change(history):
    """Verbatim copy of the original (pre-optimisation) _pose_change."""
    regions = (
        (0, 1, 2, 3, 4),
        (5, 7, 9),
        (6, 8, 10),
        (11, 13, 15),
        (12, 14, 16),
    )
    largest_change = None
    for first_index, first in enumerate(history[:-1]):
        for second in history[first_index + 1:]:
            if first.keypoints.shape != second.keypoints.shape:
                continue
            first_root = _body_root(first.keypoints, first.box)
            second_root = _body_root(second.keypoints, second.box)
            scale = max(
                (_body_scale(first.keypoints, first.box)
                 + _body_scale(second.keypoints, second.box)) / 2,
                1,
            )
            for region in regions:
                indices = np.asarray(region)
                valid = (
                    (first.keypoints[indices, 2] >= config.POSE_KEYPOINT_CONF)
                    & (second.keypoints[indices, 2] >= config.POSE_KEYPOINT_CONF)
                )
                if np.count_nonzero(valid) < 2:
                    continue
                points = indices[valid]
                first_relative = (first.keypoints[points, :2] - first_root) / scale
                second_relative = (second.keypoints[points, :2] - second_root) / scale
                change = float(np.mean(np.linalg.norm(
                    second_relative - first_relative, axis=1
                )))
                if largest_change is None or change > largest_change:
                    largest_change = change
    return largest_change


class PoseChangeTests(unittest.TestCase):
    def random_history(self, rng, length, dropout):
        base = np.zeros((17, 3), np.float32)
        base[:, 0] = rng.uniform(150, 350, 17)
        base[:, 1] = rng.uniform(50, 450, 17)
        history = []
        for index in range(length):
            keypoints = base.copy()
            keypoints[:, :2] += rng.normal(0, rng.uniform(0.5, 25), (17, 2))
            keypoints[:, 2] = np.where(rng.random(17) < dropout, 0.1, 0.9)
            x = rng.uniform(-20, 20)
            box = (int(140 + x), 40, int(360 + x), int(460 + rng.uniform(-10, 10)))
            history.append(PoseSample(
                index * 0.05, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), box,
                keypoints.astype(np.float32), None, True,
            ))
        return history

    def test_matches_original_implementation_on_random_histories(self):
        rng = np.random.default_rng(42)
        for trial in range(300):
            history = self.random_history(
                rng, int(rng.integers(0, 33)), float(rng.uniform(0, 0.9))
            )
            if trial % 25 == 0 and len(history) > 3:
                history[1].keypoints = np.zeros((16, 3), np.float32)  # mismatch
            expected = reference_pose_change(history)
            actual = _pose_change(history)
            with self.subTest(trial=trial):
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    self.assertAlmostEqual(actual, expected, places=4)

    def test_still_detects_oscillation_between_middle_samples(self):
        history = self.random_history(np.random.default_rng(1), 5, 0.0)
        for sample in history:
            sample.keypoints = history[0].keypoints.copy()
        history[2].keypoints[:5, 0] += 25  # head turns and comes back
        self.assertGreater(_pose_change(history), config.POSE_CHANGE_THRESHOLD)
        self.assertAlmostEqual(_pose_change([history[0], history[-1]]), 0.0)

    def test_is_much_cheaper_than_the_original(self):
        history = self.random_history(np.random.default_rng(3), 20, 0.1)

        def timed(fn, repeats=5):
            started = time.perf_counter()
            for _ in range(repeats):
                fn(history)
            return (time.perf_counter() - started) / repeats

        self.assertLess(timed(_pose_change), timed(reference_pose_change) / 3)


# --------------------------------------------------------------------------
# Camera-motion compensation at half resolution
# --------------------------------------------------------------------------
def textured_scene(seed=0, shape=(480, 640)):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (shape[0] // 8, shape[1] // 8), dtype=np.uint8)
    scene = cv2.resize(noise, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(scene, (3, 3), 0)


def shifted(image, dx, dy, angle=0.0):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    matrix[:, 2] += (dx, dy)
    return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)


class CameraMotionTests(unittest.TestCase):
    def estimate(self, before, after, flow_scale):
        tracker = PoseMovementTracker.__new__(PoseMovementTracker)
        tracker.tracks = {1: {"box": (250, 100, 390, 420)}}
        with patch("movement.CAMERA_FLOW_SCALE", flow_scale):
            tracker.previous_gray = _prepare_flow_gray(before)
            return tracker._camera_transform(_prepare_flow_gray(after))

    def test_half_resolution_recovers_full_resolution_translation(self):
        scene = textured_scene()
        for dx, dy in ((6, 4), (-15, 3), (25, -9)):
            with self.subTest(shift=(dx, dy)):
                transform, reliable = self.estimate(scene, shifted(scene, dx, dy), 0.5)
                self.assertTrue(reliable)
                self.assertAlmostEqual(transform[0, 2], dx, delta=0.6)
                self.assertAlmostEqual(transform[1, 2], dy, delta=0.6)

    def test_half_resolution_matches_full_resolution_with_rotation(self):
        scene = textured_scene(seed=4)
        after = shifted(scene, 8, -5, angle=1.5)
        half, half_ok = self.estimate(scene, after, 0.5)
        full, full_ok = self.estimate(scene, after, 1.0)
        self.assertTrue(half_ok and full_ok)
        np.testing.assert_allclose(half[:, :2], full[:, :2], atol=0.01)
        np.testing.assert_allclose(half[:, 2], full[:, 2], atol=1.0)

    def test_prepare_flow_gray_scales_or_passes_through(self):
        gray = np.zeros((480, 640), np.uint8)
        with patch("movement.CAMERA_FLOW_SCALE", 0.5):
            self.assertEqual(_prepare_flow_gray(gray).shape, (240, 320))
        for scale in (1.0, 0, 2.0):
            with patch("movement.CAMERA_FLOW_SCALE", scale):
                self.assertIs(_prepare_flow_gray(gray), gray)


class MovementIntegrationTests(unittest.TestCase):
    """Tracker.run() end to end with real optical flow (no model)."""

    def run_sequence(self, camera_dx, person_dx, arm_swing=0.0):
        scene = textured_scene(seed=7)
        frame_shape = scene.shape
        base_keypoints = np.zeros((17, 3), np.float32)
        base_keypoints[:, 0] = np.linspace(290, 350, 17)
        base_keypoints[:, 1] = np.linspace(120, 400, 17)
        base_keypoints[:, 2] = 0.9
        model = FakeModel()
        with patch("movement.YOLO", side_effect=[model]):
            tracker = PoseMovementTracker("pose.pt", "seg.pt")
        clock = {"t": 0.0}
        states = []
        for step in range(20):
            camera = camera_dx * step
            person = person_dx * step
            image = shifted(scene, camera, 0)
            keypoints = base_keypoints.copy()
            keypoints[:, 0] += camera + person
            if arm_swing:
                keypoints[[7, 9], 0] += arm_swing * (step % 2)
            x0 = int(260 + camera + person)
            model.result = pose_result((x0, 100, x0 + 120, 420), keypoints)
            frame = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            with patch.object(
                movement, "time", SimpleNamespace(perf_counter=lambda: clock["t"])
            ):
                found = tracker.run(frame)
            clock["t"] += 0.05
            states.append(found[0].movement)
        self.assertEqual(frame_shape, (480, 640))
        return states[-1]

    def test_camera_pan_is_not_mistaken_for_walking(self):
        self.assertEqual(self.run_sequence(camera_dx=4, person_dx=0), "camera-induced")

    def test_walking_with_static_camera_is_locomotion(self):
        self.assertEqual(self.run_sequence(camera_dx=0, person_dx=4), "locomotion")

    def test_walking_while_camera_pans_is_locomotion(self):
        self.assertEqual(self.run_sequence(camera_dx=3, person_dx=5), "locomotion")

    def test_arm_motion_in_place_is_postural(self):
        self.assertEqual(
            self.run_sequence(camera_dx=0, person_dx=0, arm_swing=40), "postural"
        )

    def test_still_person_is_stationary(self):
        self.assertEqual(self.run_sequence(camera_dx=0, person_dx=0), "stationary")


class ConfigTests(unittest.TestCase):
    def test_latency_configuration(self):
        self.assertTrue(config.SYNC_OVERLAY)
        self.assertEqual(config.DEPTH_MAX_FPS, 8)
        self.assertEqual(config.POSE_IMGSZ % 32, 0)
        self.assertEqual(config.MODELS[0].run_every, 1)
        self.assertEqual(config.MODELS[0].imgsz % 32, 0)
        self.assertIn(config.POSE_DEPTH_SOURCE, {"keypoints", "segmentation"})
        self.assertGreater(config.BOX_SMOOTH_ALPHA, 0.3)

    def test_describe_runtime_handles_uninitialised_and_loaded_models(self):
        self.assertEqual(describe_runtime(SimpleNamespace()), "not initialised")

        class Backend:
            fp16 = True
            device = "cuda:0"

            def parameters(self):
                return iter([SimpleNamespace(dtype="torch.float16")])

        model = SimpleNamespace(predictor=SimpleNamespace(device="cuda:0", model=Backend()))
        self.assertEqual(
            describe_runtime(model), "device=cuda:0 fp16=True dtype=torch.float16"
        )


if __name__ == "__main__":
    unittest.main()
