import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import stream
from config import ModelConfig
from models import Detection
from stream import (
    DepthWorker,
    InferenceWorker,
    configure_connection,
    draw_hud,
    fit_frame_to_window,
    is_duplicate_person_detection,
    process_frame,
    run_stream,
)


class ScriptReceiver:
    def __init__(self, frames=()):
        self.frames = list(frames)
        self.running = True
        self.received = len(self.frames)
        self.dropped = 0
        self.started = False
        self.stopped = False
        self.joined = False

    def start(self):
        self.started = True

    def get_new_frame(self, last_id, timeout=None, copy=True):
        if self.frames:
            frame = self.frames.pop(0)
            self.running = bool(self.frames)
            return frame, last_id + 1
        self.running = False
        return None, last_id

    def stop(self):
        self.stopped = True

    def join(self, timeout=2):
        self.joined = True


class IntermittentReceiver(ScriptReceiver):
    def __init__(self, frames=()):
        super().__init__(frames)
        self.empty_reads = 1

    def get_new_frame(self, last_id, timeout=None, copy=True):
        if self.empty_reads:
            self.empty_reads -= 1
            return None, last_id
        return super().get_new_frame(last_id, timeout, copy)


class FakeDetector:
    def __init__(self, detections=(), due=True, show_depth=False, smoother=None):
        self.cfg = SimpleNamespace(
            show_depth=show_depth,
            depth_percentile=5,
        )
        self.cache = list(detections)
        self._due = due
        self.smoother = smoother
        self.runs = 0

    def due(self, tick):
        return self._due

    def run(self, frame):
        self.runs += 1


class FakePoseTracker:
    def __init__(self, detections=()):
        self.detections = list(detections)
        self.last_result = "pose-result"
        self.last_ms = 4.0
        self.calls = []

    def run(self, frame, depth_map):
        self.calls.append((frame, depth_map))
        return list(self.detections)


class FakeDepthEstimator:
    def __init__(self, depth_map=None):
        self.depth_map = depth_map
        self.last_ms = 3.0
        self.calls = []

    @staticmethod
    def depth_in_box(depth_map, box, shape, percentile):
        return 2.5

    def run(self, frame, captured_at=None):
        self.calls.append(frame)


class WorkerTests(unittest.TestCase):
    def test_process_frame_runs_due_detectors_and_attaches_depth(self):
        original = Detection((0, 0, 10, 10), "cup", 1, 0.8)
        class Smoother:
            def __init__(self):
                self.updated = None

            def update(self, detections, **timing):
                self.updated = detections
                self.timing = timing

        smoother = Smoother()
        detector = FakeDetector(
            [original], show_depth=True, smoother=smoother
        )
        pose = FakePoseTracker()
        depth = FakeDepthEstimator(np.ones((4, 4), dtype=np.float32))
        with patch("stream.DepthEstimator.depth_in_box", return_value=2.5):
            output = process_frame(
                np.zeros((20, 20, 3)),
                1,
                [detector],
                pose,
                depth,
                None,
            )
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0].depth, 2.5)
        self.assertIsNot(output[0], original)
        self.assertIsNone(original.depth)
        self.assertIs(pose.calls[0][1], depth.depth_map)
        self.assertEqual(len(smoother.updated), 1)

    def test_process_frame_uses_pool_and_filters_non_due_or_low_confidence(self):
        first = FakeDetector([Detection((0, 0, 5, 5), "cup", 1, 0.4)])
        second_due = FakeDetector([Detection((2, 2, 4, 4), "cup", 1, 0.8)])
        skipped = FakeDetector([Detection((6, 6, 9, 9), "cup", 1, 0.9)], due=False)

        class FakePool:
            def __init__(self):
                self.called = False

            def map(self, fn, tasks):
                self.called = True
                return list(map(fn, tasks))

        pool = FakePool()
        result = process_frame(
            np.zeros((10, 10, 3)),
            0,
            [first, second_due, skipped],
            FakePoseTracker(),
            FakeDepthEstimator(),
            pool,
        )
        self.assertTrue(pool.called)
        self.assertEqual(first.runs, 1)
        self.assertEqual(second_due.runs, 1)
        self.assertEqual(skipped.runs, 0)
        self.assertEqual([item.conf for item in result], [0.8, 0.9])

    def test_duplicate_person_uses_containment_and_rejects_degenerate_boxes(self):
        detection = Detection((0, 0, 100, 100), "PERSON", 0, 0.9)
        self.assertTrue(is_duplicate_person_detection(detection, [(10, 10, 60, 60)]))
        self.assertFalse(
            is_duplicate_person_detection(
                Detection((5, 5, 5, 10), "person", 0, 0.9), [(0, 0, 10, 10)]
            )
        )

    def test_depth_worker_runs_for_new_frames_and_reports_errors(self):
        frame = np.ones((3, 3, 3))
        receiver = ScriptReceiver([frame])
        estimator = FakeDepthEstimator()
        worker = DepthWorker(receiver, estimator)
        worker.run()
        self.assertEqual(estimator.calls, [frame])

        class FailingEstimator:
            def run(self, frame, captured_at=None):
                raise RuntimeError("model failure")

        receiver = ScriptReceiver([frame])
        worker = DepthWorker(receiver, FailingEstimator())
        with patch("stream.traceback.print_exc") as print_mock, patch.object(
            worker.stop_event, "wait"
        ):
            worker.run()
        print_mock.assert_called_once()

    def test_depth_worker_continues_after_empty_reads_and_waits_for_frame_rate(self):
        frame = np.ones((3, 3, 3))
        receiver = IntermittentReceiver([frame])
        estimator = FakeDepthEstimator()
        worker = DepthWorker(receiver, estimator, max_fps=20)
        with patch("stream.time.perf_counter", side_effect=[0.0, 0.0]), patch.object(
            worker.stop_event, "wait"
        ) as wait:
            worker.run()
        self.assertEqual(estimator.calls, [frame])
        self.assertEqual(wait.call_args.args, (0.05,))

    def test_depth_worker_stop_joins_started_thread(self):
        worker = DepthWorker(ScriptReceiver(), FakeDepthEstimator())
        worker.start()
        worker.stop()
        self.assertTrue(worker.stop_event.is_set())

    def test_inference_worker_updates_snapshot_and_fps(self):
        frame = np.zeros((3, 3, 3))
        receiver = ScriptReceiver([frame])
        detection = Detection((0, 0, 1, 1), "cup", 1, 0.8)
        pose = FakePoseTracker()
        worker = InferenceWorker(receiver, [], pose, FakeDepthEstimator())
        with patch("stream.process_frame", return_value=[detection]):
            worker.run()
        found, pose_result, age, fps, latency = worker.snapshot()
        self.assertEqual(found, [detection])
        self.assertEqual(pose_result, "pose-result")
        self.assertGreaterEqual(age, 0)
        self.assertGreater(fps, 0)
        self.assertGreaterEqual(latency, 0)

    def test_inference_worker_recovers_after_inference_exception(self):
        frame = np.zeros((3, 3, 3))
        receiver = ScriptReceiver([frame, frame])
        pose = FakePoseTracker()
        worker = InferenceWorker(receiver, [], pose, FakeDepthEstimator())
        with patch(
            "stream.process_frame",
            side_effect=[RuntimeError("failed frame"), []],
        ), patch("stream.traceback.print_exc") as print_mock, patch(
            "stream.time.sleep"
        ):
            worker.run()
        print_mock.assert_called_once()
        self.assertEqual(worker.snapshot()[0], [])

    def test_inference_worker_continues_after_temporary_empty_read(self):
        frame = np.zeros((3, 3, 3))
        receiver = IntermittentReceiver([frame])
        worker = InferenceWorker(
            receiver, [], FakePoseTracker(), FakeDepthEstimator()
        )
        with patch("stream.process_frame", return_value=[Detection(
            (0, 0, 1, 1), "cup", 1, 0.8
        )]):
            worker.run()
        self.assertEqual(len(worker.snapshot()[0]), 1)

    def test_inference_worker_creates_and_closes_parallel_pool(self):
        class Pool:
            def __init__(self, max_workers):
                self.max_workers = max_workers
                self.shutdown_called = False

            def shutdown(self, wait):
                self.shutdown_called = True

        receiver = ScriptReceiver([np.zeros((2, 2, 3))])
        with patch("stream.PARALLEL", True), patch(
            "stream.ThreadPoolExecutor", Pool
        ), patch("stream.process_frame", return_value=[]):
            worker = InferenceWorker(
                receiver, [object(), object()], FakePoseTracker(), FakeDepthEstimator()
            )
            worker.run()
        self.assertEqual(worker.pool.max_workers, 2)
        self.assertTrue(worker.pool.shutdown_called)

    def test_worker_stop_signals_thread_and_waits(self):
        worker = InferenceWorker(
            ScriptReceiver(),
            [],
            FakePoseTracker(),
            FakeDepthEstimator(),
        )
        worker.start()
        worker.stop()
        self.assertTrue(worker.stop_event.is_set())

    def test_run_stream_renders_debug_frame_and_stops_workers(self):
        frame = np.zeros((20, 30, 3), dtype=np.uint8)
        receiver = ScriptReceiver([frame])
        detector = SimpleNamespace(last_ms=2.0)
        pose = FakePoseTracker()
        depth = FakeDepthEstimator()
        state = {}

        class Worker:
            def __init__(self, *args):
                state["worker"] = self

            def start(self):
                pass

            def snapshot(self):
                return [], None, 0.0, 20.0, 5.0

            def stop(self):
                self.stopped = True

        class DWorker:
            def __init__(self, *args):
                state["depth_worker"] = self

            def start(self):
                pass

            def stop(self):
                self.stopped = True

        with patch("stream.InferenceWorker", Worker), patch(
            "stream.DepthWorker", DWorker
        ), patch("stream.DEBUG", True), patch(
            "stream.cv2.namedWindow"
        ), patch("stream.cv2.getWindowImageRect", return_value=(0, 0, 30, 20)), patch(
            "stream.cv2.imshow"
        ), patch("stream.cv2.waitKey", return_value=ord("q")), patch(
            "stream.draw_hud"
        ) as hud, patch("builtins.print") as print_mock:
            stop, count = run_stream(
                receiver, [detector], pose, depth, True, 99, "test",
                sync_overlay=False,
            )
        self.assertTrue(stop)
        self.assertEqual(count, 100)
        self.assertTrue(receiver.started and receiver.stopped and receiver.joined)
        self.assertTrue(state["worker"].stopped)
        self.assertTrue(state["depth_worker"].stopped)
        hud.assert_called_once()
        self.assertTrue(any("Frames: 100" in str(call) for call in print_mock.call_args_list))

    def test_run_stream_quits_while_waiting_for_frame_without_depth_worker(self):
        class WaitingReceiver(ScriptReceiver):
            def get_new_frame(self, last_id, timeout=None, copy=True):
                return None, last_id

        receiver = WaitingReceiver()
        pose = FakePoseTracker()
        depth = FakeDepthEstimator()
        state = {}

        class Worker:
            def __init__(self, *args):
                state["worker"] = self

            def start(self):
                pass

            def snapshot(self):
                return [], None, float("inf"), 0.0, 0.0

            def stop(self):
                self.stopped = True

        with patch("stream.InferenceWorker", Worker), patch(
            "stream.cv2.namedWindow"
        ), patch("stream.cv2.waitKey", return_value=ord("q")):
            stop, count = run_stream(
                receiver, [], pose, depth, False, 4, "test",
                sync_overlay=False,
            )
        self.assertTrue(stop)
        self.assertEqual(count, 4)
        self.assertTrue(receiver.stopped)
        self.assertTrue(state["worker"].stopped)

    def test_run_stream_exits_when_receiver_reaches_eof(self):
        receiver = ScriptReceiver()
        state = {}

        class Worker:
            def __init__(self, *args):
                state["worker"] = self

            def start(self):
                pass

            def stop(self):
                self.stopped = True

        with patch("stream.InferenceWorker", Worker), patch(
            "stream.cv2.namedWindow"
        ):
            stop, count = run_stream(
                receiver, [], FakePoseTracker(), FakeDepthEstimator(), False, 2, "test",
                sync_overlay=False,
            )
        self.assertFalse(stop)
        self.assertEqual(count, 2)
        self.assertTrue(receiver.stopped)
        self.assertTrue(state["worker"].stopped)

    def test_run_stream_continues_after_temporary_empty_read(self):
        receiver = IntermittentReceiver([np.zeros((4, 4, 3), dtype=np.uint8)])
        state = {}

        class Worker:
            def __init__(self, *args):
                state["worker"] = self

            def start(self):
                pass

            def snapshot(self):
                return [], None, float("inf"), 0.0, 0.0

            def stop(self):
                self.stopped = True

        with patch("stream.InferenceWorker", Worker), patch(
            "stream.cv2.namedWindow"
        ), patch("stream.cv2.getWindowImageRect", return_value=(0, 0, 4, 4)), patch(
            "stream.cv2.imshow"
        ), patch("stream.cv2.waitKey", side_effect=[0, ord("q")]):
            stop, count = run_stream(
                receiver, [], FakePoseTracker(), FakeDepthEstimator(), False, 0, "test",
                sync_overlay=False,
            )
        self.assertTrue(stop)
        self.assertEqual(count, 1)
        self.assertTrue(state["worker"].stopped)

    def test_draw_detections_includes_depth_and_optional_text_fields(self):
        detection = Detection(
            (10, 10, 50, 50),
            "cup",
            1,
            0.9,
            show_conf=False,
            depth=0.8,
            travel_px=12.0,
        )
        with patch("stream.cv2.putText") as put_text:
            stream.draw_detections(np.zeros((60, 60, 3), dtype=np.uint8), [detection])
        text = [call.args[1] for call in put_text.call_args_list]
        # Changed in Phase 2: the travelled-pixel count is no longer shown;
        # the value itself is still computed (travel_px above).
        self.assertIn("cup | D under 1 m", text)
        self.assertFalse(any(" px" in label for label in text))


class StreamUtilityTests(unittest.TestCase):
    def test_class_color_resolves_a_collision_and_caches_color(self):
        index = len(stream._CLASS_COLORS)
        saturation_levels = (255, 195, 230, 165, 215, 180, 240, 205)
        value_levels = (255, 215, 180, 240, 195)
        hsv = np.array(
            [[[
                (index * 67) % 180,
                saturation_levels[(index // 180) % len(saturation_levels)],
                value_levels[(index // (180 * len(saturation_levels))) % len(value_levels)],
            ]]],
            dtype=np.uint8,
        )
        colliding = tuple(
            int(channel)
            for channel in stream.cv2.cvtColor(hsv, stream.cv2.COLOR_HSV2BGR)[0, 0]
        )
        stream._USED_CLASS_COLORS.add(colliding)
        try:
            color = stream.class_color("forced-color-collision")
            self.assertNotEqual(color, colliding)
            self.assertEqual(stream.class_color("forced-color-collision"), color)
        finally:
            stream._USED_CLASS_COLORS.discard(colliding)

    def test_draw_hud_displays_stats_for_every_source(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        detector = SimpleNamespace(last_ms=2.0)
        pose = SimpleNamespace(last_ms=3.0)
        depth = SimpleNamespace(last_ms=4.0)
        receiver = SimpleNamespace(dropped=2, received=9)
        with patch("stream.cv2.putText") as put_text:
            draw_hud(frame, 30.0, 20.0, 5.0, [detector], pose, depth, receiver)
        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("Display: 30.0 fps", labels)
        self.assertIn("Inference: 20.0 fps (5 ms)", labels)
        self.assertIn("Dropped: 2/9", labels)
        self.assertTrue(any(label.startswith("pose:") for label in labels))

    def test_connection_options_and_frame_fit_scaling_modes(self):
        class Connection:
            def __init__(self):
                self.options = []

            def setsockopt(self, *args):
                self.options.append(args)

        connection = Connection()
        configure_connection(connection)
        self.assertEqual(len(connection.options), 3)

        frame = np.full((2, 4, 3), 5, dtype=np.uint8)
        with patch("stream.cv2.resize", wraps=stream.cv2.resize) as resize:
            downscaled = fit_frame_to_window(frame, 2, 2)
            self.assertEqual(downscaled.shape, (2, 2, 3))
            self.assertEqual(resize.call_args.kwargs["interpolation"], stream.cv2.INTER_AREA)
            upscaled = fit_frame_to_window(frame, 8, 4)
            self.assertEqual(upscaled.shape, (4, 8, 3))
            self.assertEqual(resize.call_args.kwargs["interpolation"], stream.cv2.INTER_LINEAR)
        same = fit_frame_to_window(frame, 4, 2)
        self.assertTrue(np.array_equal(same[:, :, :], frame))


if __name__ == "__main__":
    unittest.main()
