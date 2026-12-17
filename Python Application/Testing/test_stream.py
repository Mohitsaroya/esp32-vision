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
from models import Detection, smooth_box
from stream import (
    _format_depth_label,
    class_color,
    draw_detections,
    fit_frame_to_window,
    is_duplicate_person_detection,
    process_frame,
)


class DetectionRenderingTests(unittest.TestCase):
    def test_fit_frame_to_fullscreen_preserves_aspect_ratio_with_bars(self):
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)

        fitted = fit_frame_to_window(frame, 1920, 1080)

        self.assertEqual(fitted.shape, (1080, 1920, 3))
        self.assertTrue(np.all(fitted[:, :240] == 0))
        self.assertTrue(np.all(fitted[:, 240:1680] == 100))
        self.assertTrue(np.all(fitted[:, 1680:] == 0))

    def test_fit_frame_to_window_uses_frame_when_size_is_unavailable(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertIs(fit_frame_to_window(frame, 0, 0), frame)

    def test_model_config_does_not_require_a_name(self):
        config = ModelConfig(path="objects.pt")
        self.assertEqual(config.path, "objects.pt")

    def test_depth_under_one_meter_uses_threshold_label(self):
        self.assertEqual(_format_depth_label(0.82), "D under 1 m")

    def test_depth_at_or_above_one_meter_keeps_numeric_estimate(self):
        self.assertEqual(_format_depth_label(1.0), "D 1.00 m")
        self.assertEqual(_format_depth_label(2.36), "D 2.36 m")

    def test_suppresses_overlapping_object_person_box(self):
        detection = Detection(
            box=(44, 56, 590, 399),
            label="person",
            class_id=0,
            conf=0.8,
        )
        self.assertTrue(
            is_duplicate_person_detection(detection, [(89, 60, 566, 397)])
        )

    def test_keeps_person_box_when_pose_model_did_not_detect_it(self):
        detection = Detection(
            box=(10, 10, 100, 200),
            label="person",
            class_id=0,
            conf=0.8,
        )
        self.assertFalse(is_duplicate_person_detection(detection, []))

    def test_does_not_remove_other_object_detections(self):
        detection = Detection(
            box=(44, 56, 590, 399),
            label="chair",
            class_id=2,
            conf=0.8,
        )
        self.assertFalse(
            is_duplicate_person_detection(detection, [(89, 60, 566, 397)])
        )

    def test_box_smoothing_reduces_a_single_frame_jump(self):
        previous = (10, 10, 110, 110)
        current = (30, 30, 130, 130)
        smoothed = smooth_box(previous, current, alpha=0.3)
        self.assertTrue(all(old < value < new for old, value, new in zip(
            previous, smoothed, current
        )))

    def test_renders_person_path_and_distance(self):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        detection = Detection(
            box=(10, 10, 100, 110),
            label="person",
            class_id=0,
            conf=0.9,
            track_id=1,
            movement="locomotion",
            travel_px=18.0,
            trajectory=[(15.0, 100.0), (40.0, 95.0), (70.0, 90.0)],
        )
        draw_detections(frame, [detection])
        self.assertGreater(np.count_nonzero(frame), 0)

    def test_renders_class_label_without_model_prefix(self):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        detection = Detection((10, 10, 100, 100), "chair", 2, 0.8)

        with patch("stream.cv2.putText") as put_text:
            draw_detections(frame, [detection])

        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("chair 80%", labels)

    def test_person_labels_use_stable_track_ids(self):
        # Changed in M1: labels previously numbered people by their position
        # in the detection list ("P1/2"), which swapped between people when
        # the detection order changed. They now show the track ID.
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        detections = [
            Detection((5, 5, 40, 60), "person", 0, 0.9, "pose",
                      track_id=17, movement="stationary"),
            Detection((50, 5, 90, 60), "person", 0, 0.9, "pose",
                      track_id=42, movement="locomotion"),
        ]

        for ordering in (detections, detections[::-1]):
            with patch("stream.cv2.putText") as put_text:
                draw_detections(frame, ordering)
            labels = [call.args[1] for call in put_text.call_args_list]
            self.assertTrue(any(label.startswith("P17 stationary") for label in labels))
            self.assertTrue(any(label.startswith("P42 locomotion") for label in labels))

    def test_single_person_label_shows_its_track_id(self):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        detection = Detection(
            (5, 5, 40, 60), "person", 0, 0.9, "pose",
            track_id=99, movement="indeterminate",
        )

        with patch("stream.cv2.putText") as put_text:
            draw_detections(frame, [detection])

        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertTrue(any(label.startswith("P99 indeterminate") for label in labels))

    def test_uses_ultralytics_pose_plot_for_keypoints_and_skeleton(self):
        class FakePoseResult:
            def __init__(self):
                self.plot_options = None

            def plot(self, **options):
                self.plot_options = options
                rendered = options["img"].copy()
                rendered[20, 20] = (1, 2, 3)
                return rendered

        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        pose_result = FakePoseResult()
        draw_detections(frame, [], pose_result)

        self.assertEqual(frame[20, 20].tolist(), [1, 2, 3])
        self.assertTrue(pose_result.plot_options["kpt_line"])
        self.assertFalse(pose_result.plot_options["boxes"])
        self.assertFalse(pose_result.plot_options["labels"])

    def test_class_colors_are_unique_across_365_classes(self):
        colors = {
            class_color(f"color-test-class-{class_id}")
            for class_id in range(365)
        }
        self.assertEqual(len(colors), 365)
        self.assertEqual(
            class_color("color-test-class-0"),
            class_color("color-test-class-0"),
        )

    def test_pipeline_keeps_only_the_pose_box_for_a_detected_person(self):
        object_person = Detection(
            box=(44, 56, 590, 399),
            label="person",
            class_id=0,
            conf=0.8,
        )
        pose_person = Detection(
            box=(89, 60, 566, 397),
            label="person",
            class_id=0,
            conf=0.9,
            track_id=1,
        )

        class FakeDetector:
            cfg = SimpleNamespace(show_depth=False)
            smoother = None
            cache = [object_person]

            def due(self, tick):
                return True

            def run(self, frame):
                pass

        class FakePoseTracker:
            def run(self, frame, depth_map):
                return [pose_person]

        class FakeDepthEstimator:
            depth_map = None

        detections = process_frame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            0,
            [FakeDetector()],
            FakePoseTracker(),
            FakeDepthEstimator(),
            None,
        )
        self.assertEqual(detections, [pose_person])

    def test_pipeline_uses_inclusive_fifty_percent_confidence_cutoff(self):
        detections_to_return = [
            Detection((10, 10, 50, 80), "cup", 7, 0.49),
            Detection((60, 10, 100, 80), "cup", 7, 0.50),
            Detection((110, 10, 150, 80), "cup", 7, 0.51),
        ]

        class FakeDetector:
            cfg = SimpleNamespace(show_depth=False)
            smoother = None
            cache = detections_to_return

            def due(self, tick):
                return True

            def run(self, frame):
                pass

        class FakePoseTracker:
            def run(self, frame, depth_map):
                return []

        class FakeDepthEstimator:
            depth_map = None

        visible = process_frame(
            np.zeros((100, 120, 3), dtype=np.uint8),
            0,
            [FakeDetector()],
            FakePoseTracker(),
            FakeDepthEstimator(),
            None,
        )
        self.assertEqual([d.conf for d in visible], [0.50, 0.51])


if __name__ == "__main__":
    unittest.main()
