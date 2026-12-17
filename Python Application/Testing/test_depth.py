import sys
import unittest
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from config import DEPTH_IMGSZ
from models import DepthEstimator


class DepthMaskTests(unittest.TestCase):
    def test_depth_in_mask_uses_median_valid_person_pixels_only(self):
        depth_map = np.array(
            [
                [20.0, 20.0, 20.0, 20.0],
                [20.0, 2.0, 2.2, 20.0],
                [20.0, 1.8, 0.0, 20.0],
                [20.0, 20.0, 20.0, 20.0],
            ],
            dtype=np.float32,
        )
        person_mask = np.zeros((4, 4), dtype=bool)
        person_mask[1:3, 1:3] = True

        self.assertAlmostEqual(
            DepthEstimator.depth_in_mask(depth_map, person_mask),
            2.0,
        )

    def test_depth_in_mask_returns_none_without_valid_person_pixels(self):
        self.assertIsNone(
            DepthEstimator.depth_in_mask(
                np.zeros((2, 2), dtype=np.float32),
                np.ones((2, 2), dtype=bool),
            )
        )

    def test_depth_in_mask_rejects_misaligned_masks(self):
        with self.assertRaises(ValueError):
            DepthEstimator.depth_in_mask(
                np.ones((2, 2), dtype=np.float32),
                np.ones((3, 3), dtype=bool),
            )

    def test_depth_inference_input_size_is_640_not_training_size_768(self):
        self.assertEqual(DEPTH_IMGSZ, 640)


if __name__ == "__main__":
    unittest.main()
