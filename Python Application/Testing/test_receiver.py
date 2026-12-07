import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from receiver import FrameReceiver


class FrameReceiverTests(unittest.TestCase):
    def test_decoded_frames_are_flipped_horizontally(self):
        image = np.zeros((24, 40, 3), dtype=np.uint8)
        image[:, :20] = 255
        ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(ok)

        class FakeConnection:
            def settimeout(self, timeout):
                pass

        receiver = FrameReceiver(FakeConnection())
        receiver.raw = encoded.tobytes()
        receiver.raw_id = 1
        receiver.eof = True
        receiver._decode_loop()

        left_mean = receiver.frame[:, :20].mean()
        right_mean = receiver.frame[:, 20:].mean()
        self.assertLess(left_mean, right_mean)


if __name__ == "__main__":
    unittest.main()
