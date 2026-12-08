import sys
import struct
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from receiver import FrameReceiver, WebcamFrameReceiver, is_complete_jpeg


class FakeConnection:
    def __init__(self, data=b"", error=None, shutdown_error=None):
        self.data = bytearray(data)
        self.error = error
        self.shutdown_error = shutdown_error
        self.closed = False
        self.timeout = None

    def settimeout(self, timeout):
        self.timeout = timeout

    def recv_into(self, target, size):
        if self.error is not None:
            error, self.error = self.error, None
            raise error
        if not self.data:
            return 0
        count = min(size, len(self.data), 3)
        target[:count] = self.data[:count]
        del self.data[:count]
        return count

    def shutdown(self, how):
        if self.shutdown_error is not None:
            raise self.shutdown_error

    def close(self):
        self.closed = True


def encoded_jpeg():
    image = np.zeros((24, 40, 3), dtype=np.uint8)
    image[:12, :] = 255
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise AssertionError("Could not encode the fixture JPEG.")
    return encoded.tobytes()


class FrameReceiverTests(unittest.TestCase):
    def test_decoded_frames_are_flipped_vertically(self):
        # receiver.py rotates by 180 degrees and then mirrors horizontally,
        # which leaves a net vertical flip.
        image = np.zeros((24, 40, 3), dtype=np.uint8)
        image[:12, :] = 255
        ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(ok)

        receiver = FrameReceiver(FakeConnection())
        receiver.raw = encoded.tobytes()
        receiver.raw_id = 1
        receiver.eof = True
        receiver._decode_loop()

        top_mean = receiver.frame[:12].mean()
        bottom_mean = receiver.frame[12:].mean()
        self.assertLess(top_mean, bottom_mean)

    def test_jpeg_validation_requires_markers_and_ignores_zero_padding(self):
        self.assertTrue(is_complete_jpeg(b"\xff\xd8data\xff\xd9\x00\x00"))
        self.assertFalse(is_complete_jpeg(b"\xff\xd8\xff"))
        self.assertFalse(is_complete_jpeg(b"\x00\x00data\xff\xd9"))

    def test_read_loop_handles_fragmented_frame_and_eof(self):
        jpeg = encoded_jpeg()
        connection = FakeConnection(struct.pack("!I", len(jpeg)) + jpeg)
        receiver = FrameReceiver(connection)
        receiver._read_loop()
        self.assertEqual(receiver.received, 1)
        self.assertTrue(receiver.eof)
        receiver._decode_loop()
        self.assertEqual(receiver.frame_id, 1)
        frame, frame_id = receiver.get_new_frame(0, timeout=0)
        self.assertEqual(frame_id, 1)
        self.assertEqual(frame.shape, (24, 40, 3))

    def test_read_loop_rejects_zero_and_oversized_frames(self):
        for size in (0, 2_000_001):
            with self.subTest(size=size):
                receiver = FrameReceiver(FakeConnection(struct.pack("!I", size)))
                with patch("builtins.print"):
                    receiver._read_loop()
                self.assertTrue(receiver.eof)
                self.assertEqual(receiver.received, 0)

    def test_read_loop_handles_truncated_payload_and_socket_error(self):
        connection = FakeConnection(struct.pack("!I", 8) + b"bad")
        receiver = FrameReceiver(connection)
        receiver._read_loop()
        self.assertTrue(receiver.eof)
        self.assertEqual(receiver.received, 0)

        receiver = FrameReceiver(FakeConnection(error=OSError("disconnected")))
        with patch("builtins.print") as print_mock:
            receiver._read_loop()
        self.assertTrue(receiver.eof)
        print_mock.assert_called_once()

    def test_decode_loop_drops_invalid_and_undecodable_jpegs(self):
        receiver = FrameReceiver(FakeConnection())
        receiver.raw = b"not a jpeg"
        receiver.raw_id = 1
        receiver.eof = True
        receiver._decode_loop()
        self.assertEqual(receiver.dropped, 1)
        self.assertFalse(receiver.running)

        receiver = FrameReceiver(FakeConnection())
        receiver.raw = b"\xff\xd8bad\xff\xd9"
        receiver.raw_id = 1
        receiver.eof = True
        with patch("receiver.cv2.imdecode", return_value=None):
            receiver._decode_loop()
        self.assertEqual(receiver.dropped, 1)

    def test_frame_access_timeout_copy_and_stop(self):
        connection = FakeConnection(shutdown_error=OSError("already closed"))
        receiver = FrameReceiver(connection)
        receiver.running = False
        self.assertEqual(receiver.get_new_frame(0, timeout=0), (None, 0))
        receiver.frame = np.ones((2, 2, 3))
        receiver.frame_id = 1
        copied, frame_id = receiver.get_new_frame(0, timeout=0)
        self.assertEqual(frame_id, 1)
        self.assertIsNot(copied, receiver.frame)
        shared, _ = receiver.get_new_frame(0, timeout=0, copy=False)
        self.assertIs(shared, receiver.frame)
        receiver.stop()
        self.assertTrue(receiver.eof)
        self.assertTrue(connection.closed)

    def test_webcam_receiver_publishes_frames_and_stops_on_capture_failure(self):
        class Capture:
            def __init__(self):
                self.responses = [
                    (True, np.ones((2, 3, 3), dtype=np.uint8)),
                    (False, None),
                ]
                self.released = False

            def read(self):
                return self.responses.pop(0)

            def release(self):
                self.released = True

        capture = Capture()
        receiver = WebcamFrameReceiver(capture)
        with patch("builtins.print"):
            receiver._read_loop()
        self.assertFalse(receiver.running)
        self.assertEqual(receiver.received, 1)
        frame, frame_id = receiver.get_new_frame(0, timeout=0)
        self.assertEqual(frame_id, 1)
        self.assertEqual(frame.shape, (2, 3, 3))
        receiver.stop()
        self.assertTrue(capture.released)
        self.assertTrue(receiver.stop_event.is_set())
        self.assertEqual(receiver.get_new_frame(1, timeout=0), (None, 1))

    def test_webcam_receiver_suppresses_failure_message_when_stopped(self):
        class Capture:
            def read(self):
                return False, None

            def release(self):
                pass

        receiver = WebcamFrameReceiver(Capture())
        receiver.stop_event.set()
        with patch("builtins.print") as print_mock:
            receiver._read_loop()
        print_mock.assert_not_called()
        self.assertFalse(receiver.running)

    def test_receiver_start_and_join_manages_both_threads(self):
        receiver = FrameReceiver(FakeConnection())
        receiver.start()
        receiver.join(timeout=1)
        self.assertTrue(receiver.eof)
        self.assertFalse(receiver.running)

        class Capture:
            def read(self):
                return False, None

            def release(self):
                pass

        webcam = WebcamFrameReceiver(Capture())
        with patch("builtins.print"):
            webcam.start()
            webcam.join(timeout=1)
        self.assertFalse(webcam.running)


if __name__ == "__main__":
    unittest.main()
