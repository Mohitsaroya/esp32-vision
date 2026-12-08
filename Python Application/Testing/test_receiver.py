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
    def test_decoded_frames_are_flipped_vertically(self):
        # receiver.py rotates by 180 degrees and then mirrors horizontally,
        # which leaves a net vertical flip.
        image = np.zeros((24, 40, 3), dtype=np.uint8)
        image[:12, :] = 255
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

        top_mean = receiver.frame[:12].mean()
        bottom_mean = receiver.frame[12:].mean()
        self.assertLess(top_mean, bottom_mean)

if __name__ == "__main__":
    unittest.main()
