import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from config import ModelConfig
from models import (
    DepthEstimator,
    DepthSmoother,
    Detection,
    Detector,
    iou,
    smooth_box,
)


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class Boxes:
    def __init__(self, xyxy, conf=None, classes=None):
        self.xyxy = Tensor(xyxy)
        self.conf = Tensor(conf if conf is not None else [])
        self.cls = Tensor(classes if classes is not None else [])

    def __len__(self):
        return len(self.xyxy.value)


class ModelStub:
    def __init__(self, names=None, result=None):
        self.names = names or {}
        self.result = result

    def __call__(self, *args, **kwargs):
        return [self.result]


class ModelTests(unittest.TestCase):
    def test_iou_handles_intersection_and_non_intersection(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 5, 15, 15)), 1 / 7)
        self.assertEqual(iou((0, 0, 2, 2), (3, 3, 4, 4)), 0.0)

    def test_smooth_box_blends_coordinates(self):
        self.assertEqual(
            smooth_box((0, 10, 20, 30), (10, 20, 30, 40), 0.5),
            (5, 15, 25, 35),
        )

    def test_depth_smoother_matches_and_expires_tracks(self):
        smoother = DepthSmoother(
            alpha=0.5, box_alpha=0.5, max_missed=1, fast_alpha=None
        )
        first = Detection((0, 0, 10, 10), "cup", 1, 0.8, depth=2.0)
        smoother.update([first])

        matched = Detection((2, 2, 12, 12), "cup", 1, 0.8, depth=4.0)
        smoother.update([matched])
        self.assertEqual(matched.box, (1, 1, 11, 11))
        self.assertEqual(matched.depth, 3.0)

        missing_depth = Detection((2, 2, 12, 12), "cup", 1, 0.8)
        smoother.update([missing_depth])
        self.assertIsNone(missing_depth.depth)
        smoother.update([])
        self.assertEqual(len(smoother.tracks), 1)
        smoother.update([])
        self.assertEqual(smoother.tracks, [])

        smoother.update([Detection((50, 50, 60, 60), "cup", 1, 0.8)])
        self.assertEqual(len(smoother.tracks), 1)
        smoother.reset()
        self.assertEqual(smoother.tracks, [])

    def test_depth_smoother_preserves_depth_when_a_match_has_no_new_depth(self):
        smoother = DepthSmoother()
        smoother.update([Detection((0, 0, 10, 10), "cup", 1, 0.8)])
        detection = Detection((0, 0, 10, 10), "cup", 1, 0.8, depth=5.0)
        smoother.update([detection])
        self.assertEqual(detection.depth, 5.0)
        self.assertEqual(smoother.tracks[0]["value"], 5.0)

    def test_depth_smoother_resolves_competing_matches_without_double_use(self):
        smoother = DepthSmoother(iou_thresh=0.1)
        smoother.update([
            Detection((0, 0, 10, 10), "cup", 1, 0.8, depth=1.0),
            Detection((1, 1, 11, 11), "cup", 1, 0.8, depth=2.0),
        ])
        detections = [
            Detection((0, 0, 10, 10), "cup", 1, 0.8, depth=3.0),
            Detection((1, 1, 11, 11), "cup", 1, 0.8, depth=4.0),
        ]
        smoother.update(detections)
        self.assertEqual(len(smoother.tracks), 2)

    def test_detector_inference_clips_boxes_and_handles_empty_results(self):
        cfg = ModelConfig(path="mock.pt", smooth_alpha=0, show_conf=False)
        result = SimpleNamespace(
            boxes=Boxes(
                [[-3, -2, 30, 25], [5, 5, 5, 8], [90, 70, 120, 100]],
                [0.8, 0.9, 0.7],
                [0, 1, 9],
            )
        )
        model = ModelStub(
            names={0: "person"},
            result=result,
        )
        with patch("models.YOLO", return_value=model):
            detector = Detector(cfg)
        found = detector.infer(np.zeros((80, 100, 3), dtype=np.uint8))
        self.assertEqual([item.box for item in found], [(0, 0, 30, 25), (90, 70, 100, 80)])
        self.assertEqual([item.label for item in found], ["person", "9"])
        self.assertFalse(found[0].show_conf)
        self.assertGreaterEqual(detector.last_ms, 0)

        detector.model.result = SimpleNamespace(boxes=None)
        self.assertEqual(detector.infer(np.zeros((10, 10, 3))), [])
        detector.model.result = SimpleNamespace(boxes=Boxes([]))
        self.assertEqual(detector.infer(np.zeros((10, 10, 3))), [])

    def test_detector_schedule_reset_warmup_and_run(self):
        cfg = ModelConfig(path="mock.pt", run_every=3, smooth_alpha=0)
        model = ModelStub(names={})
        with patch("models.YOLO", return_value=model):
            detector = Detector(cfg)
        with patch.object(detector, "infer", return_value=[] ) as infer:
            self.assertTrue(detector.due(7))
            detector.run(np.zeros((2, 2, 3)))
            self.assertFalse(detector.due(1))
            self.assertTrue(detector.due(3))
            detector.warmup()
            detector.reset()
        self.assertEqual(infer.call_count, 2)
        self.assertFalse(detector.has_run)
        self.assertEqual(detector.cache, [])

    def test_detector_reset_clears_an_enabled_smoother(self):
        with patch("models.YOLO", return_value=ModelStub()):
            detector = Detector(ModelConfig(path="mock.pt", smooth_alpha=0.1))
        detector.smoother.tracks.append({"box": (0, 0, 1, 1), "value": 1, "missed": 0})
        detector.reset()
        self.assertEqual(detector.smoother.tracks, [])

    def test_detector_run_every_zero_is_treated_as_one(self):
        detector = Detector.__new__(Detector)
        detector.cfg = ModelConfig(path="mock.pt", run_every=0)
        detector.has_run = True
        self.assertTrue(detector.due(5))

    def test_depth_estimator_returns_clean_two_dimensional_depth(self):
        model = ModelStub()
        with patch("models.YOLO", return_value=model):
            estimator = DepthEstimator("depth.pt", imgsz=32)
        result = SimpleNamespace(
            depth=SimpleNamespace(
                data=Tensor([[[1.0, np.nan], [np.inf, -np.inf]]])
            )
        )
        estimator.model.result = result
        depth = estimator.estimate(np.zeros((2, 2, 3), dtype=np.uint8))
        np.testing.assert_array_equal(depth, [[1.0, 0.0], [0.0, 0.0]])
        self.assertGreaterEqual(estimator.last_ms, 0)

        result.depth.data = Tensor([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_array_equal(
            estimator.estimate(np.zeros((2, 2, 3))), [[1, 2], [3, 4]]
        )
        with patch.object(estimator, "estimate", return_value=np.ones((1, 1))) as estimate:
            estimator.run(np.zeros((1, 1, 3)))
            estimator.warmup()
            estimator.reset()
        self.assertEqual(estimate.call_count, 2)
        self.assertIsNone(estimator.depth_map)

    def test_depth_in_box_scales_coordinates_filters_invalid_and_handles_empty(self):
        depth = np.array(
            [[0, 0, 0, 0], [0, 2, 4, 0], [0, np.nan, np.inf, 0], [0, 0, 0, 0]],
            dtype=np.float32,
        )
        self.assertEqual(
            DepthEstimator.depth_in_box(depth, (25, 25, 75, 75), (100, 100, 3), 50),
            3.0,
        )
        self.assertIsNone(
            DepthEstimator.depth_in_box(
                np.zeros((2, 2)), (-20, -20, -10, -10), (100, 100, 3)
            )
        )


if __name__ == "__main__":
    unittest.main()
