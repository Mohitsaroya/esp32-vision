import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import depth


class ModelStub:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.warmed = 0
        self.resets = 0

    def warmup(self):
        self.warmed += 1

    def reset(self):
        self.resets += 1


class FakeServer:
    def __init__(self, accepts=()):
        self.accepts = list(accepts)
        self.options = []
        self.address = None
        self.backlog = None
        self.closed = False

    def setsockopt(self, *args):
        self.options.append(args)

    def settimeout(self, value):
        self.timeout = value

    def bind(self, address):
        self.address = address

    def listen(self, backlog):
        self.backlog = backlog

    def accept(self):
        if not self.accepts:
            raise KeyboardInterrupt()
        item = self.accepts.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.closed = True


class Capture:
    def __init__(self, opened=True):
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def release(self):
        self.released = True


class DepthApplicationTests(unittest.TestCase):
    def setup_models(self):
        detector_instances = []
        depth_instances = []
        pose_instances = []

        def detector(*args, **kwargs):
            instance = ModelStub(*args, **kwargs)
            detector_instances.append(instance)
            return instance

        def depth_estimator(*args, **kwargs):
            instance = ModelStub(*args, **kwargs)
            depth_instances.append(instance)
            return instance

        def pose_tracker(*args, **kwargs):
            instance = ModelStub(*args, **kwargs)
            pose_instances.append(instance)
            return instance

        patches = (
            patch.object(depth, "Detector", side_effect=detector),
            patch.object(depth, "DepthEstimator", side_effect=depth_estimator),
            patch.object(depth, "PoseMovementTracker", side_effect=pose_tracker),
        )
        return patches, detector_instances, depth_instances, pose_instances

    def test_tcp_server_recovers_after_disconnect_until_stop_requested(self):
        first_connection, second_connection = object(), object()
        server = FakeServer([
            (first_connection, ("192.0.2.1", 1)),
            (second_connection, ("192.0.2.2", 2)),
        ])
        patches, detectors, depths, poses = self.setup_models()
        with patches[0], patches[1], patches[2], patch.object(
            depth, "WEBCAM", False
        ), patch.object(depth, "MODELS", [depth.MODELS[0]]), patch(
            "depth.socket.socket", return_value=server
        ), patch("depth.configure_connection") as configure, patch(
            "depth.FrameReceiver", side_effect=lambda connection: connection
        ) as make_receiver, patch(
            "depth.run_stream", side_effect=[(False, 4), (True, 7)]
        ) as run, patch("depth.cv2.destroyAllWindows"):
            depth.main()

        self.assertTrue(server.closed)
        self.assertEqual(server.backlog, 2)
        self.assertEqual(server.address, (depth.HOST, depth.PORT))
        configure.assert_any_call(first_connection)
        configure.assert_any_call(second_connection)
        self.assertEqual(make_receiver.call_count, 2)
        self.assertEqual(run.call_count, 2)
        self.assertEqual([item.warmed for item in detectors], [1])
        self.assertEqual(depths[0].warmed, 1)
        self.assertEqual(poses[0].warmed, 1)
        self.assertEqual(detectors[0].resets, 2)
        self.assertEqual(depths[0].resets, 2)
        self.assertEqual(poses[0].resets, 2)

    def test_tcp_server_handles_keyboard_interrupt_and_closes(self):
        server = FakeServer([KeyboardInterrupt()])
        patches, _, _, _ = self.setup_models()
        with patches[0], patches[1], patches[2], patch.object(
            depth, "WEBCAM", False
        ), patch.object(depth, "MODELS", []), patch(
            "depth.socket.socket", return_value=server
        ), patch("depth.cv2.destroyAllWindows") as destroy:
            depth.main()
        self.assertTrue(server.closed)
        destroy.assert_called_once()

    def test_webcam_open_failure_releases_capture_and_propagates(self):
        capture = Capture(opened=False)
        patches, _, _, _ = self.setup_models()
        with patches[0], patches[1], patches[2], patch.object(
            depth, "WEBCAM", True
        ), patch.object(depth, "MODELS", []), patch(
            "depth.cv2.VideoCapture", return_value=capture
        ), patch("depth.cv2.destroyAllWindows"):
            with self.assertRaisesRegex(RuntimeError, "Could not open"):
                depth.main()
        self.assertTrue(capture.released)

    def test_webcam_stream_warms_resets_and_runs_receiver(self):
        capture = Capture()
        receiver = object()
        patches, detectors, depths, poses = self.setup_models()
        with patches[0], patches[1], patches[2], patch.object(
            depth, "WEBCAM", True
        ), patch.object(depth, "MODELS", [depth.MODELS[0]]), patch(
            "depth.cv2.VideoCapture", return_value=capture
        ), patch("depth.WebcamFrameReceiver", return_value=receiver) as make_receiver, patch(
            "depth.run_stream", return_value=(True, 8)
        ) as run, patch("depth.cv2.destroyAllWindows"):
            depth.main()
        make_receiver.assert_called_once_with(capture)
        run.assert_called_once_with(
            receiver,
            detectors and [detectors[0]],
            poses[0],
            depths[0],
            True,
            0,
            "Webcam | Detection + Depth",
        )
        self.assertEqual(detectors[0].resets, 1)
        self.assertEqual(depths[0].resets, 1)
        self.assertEqual(poses[0].resets, 1)

    def test_running_as_script_invokes_main(self):
        server = FakeServer([KeyboardInterrupt()])
        with patch("config.WEBCAM", False), patch("config.MODELS", []), patch(
            "depth.socket.socket", return_value=server
        ), patch("models.Detector", ModelStub), patch(
            "models.DepthEstimator", ModelStub
        ), patch("movement.PoseMovementTracker", ModelStub), patch(
            "depth.cv2.destroyAllWindows"
        ):
            runpy.run_path(str(APP_DIR / "depth.py"), run_name="__main__")
        self.assertTrue(server.closed)


if __name__ == "__main__":
    unittest.main()
