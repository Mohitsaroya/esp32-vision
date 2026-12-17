import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from movement import (
    MovementHysteresis,
    PoseMovementTracker,
    PoseSample,
    _body_root,
    _body_scale,
    _pose_change,
    _matching_person_mask,
    classify_movement,
)


def make_history(kind):
    history = []
    for index in range(5):
        x = index * 6.0
        center = (100.0 + x, 100.0)
        position = (x, 0.0) if kind == "locomotion" else (0.0, 0.0)
        camera_position = (x, 0.0) if kind == "camera-induced" else (0.0, 0.0)
        reliable = kind != "uncertain-camera"
        keypoints = np.array(
            [
                (100, 35, 0), (95, 33, 0), (105, 33, 0), (90, 35, 0),
                (110, 35, 0), (80, 60, 0), (120, 60, 0), (70, 90, 0),
                (130, 90, 0), (65, 120, 0), (135, 120, 0), (90, 120, 0),
                (110, 120, 0), (90, 150, 0), (110, 150, 0), (90, 180, 0),
                (110, 180, 0),
            ],
            dtype=np.float32,
        )
        keypoints[:, 2] = 0.9
        if kind in {"locomotion", "camera-induced", "uncertain-camera"}:
            keypoints[:, 0] += x
        if kind == "postural" and index == 4:
            keypoints[[7, 9], 0] += 30.0
        if kind == "arms" and index == 4:
            keypoints[[7, 9], 0] += 30.0
        if kind == "head" and index == 4:
            keypoints[:5, 0] += 30.0
        if kind == "head-cycle":
            keypoints[:5, 0] += (0, 20, 0, -20, 0)[index]
        moving = kind in {"locomotion", "camera-induced", "uncertain-camera"}
        box_height = 160 + index * 5 if kind == "depth" else 160
        box_x_offset = index * 5 if kind == "arms" else 0
        history.append(
            PoseSample(
                timestamp=index * 0.2,
                root=center if moving else (100.0, 100.0),
                position=position,
                camera_position=camera_position,
                box=(50 + box_x_offset, 20, 150 + box_x_offset, 20 + box_height),
                keypoints=keypoints,
                depth=2.0 - index * 0.125 if kind == "depth" else 2.0,
                camera_reliable=reliable,
            )
        )
    return history


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class Boxes:
    def __init__(self, boxes, confidences=None, classes=None):
        self.xyxy = Tensor(boxes)
        self.conf = Tensor(confidences if confidences is not None else [])
        self.cls = Tensor(classes if classes is not None else [])

    def __len__(self):
        return len(self.xyxy.value)


class FakeModel:
    def __init__(self, names=None, result=None):
        self.names = names or {}
        self.result = result
        self.predict_calls = []

    def predict(self, *args, **kwargs):
        self.predict_calls.append((args, kwargs))
        return [self.result]


class MovementClassificationTests(unittest.TestCase):
    def test_classifies_stationary_person(self):
        self.assertEqual(classify_movement(make_history("stationary")), "stationary")

    def test_classifies_postural_change(self):
        self.assertEqual(classify_movement(make_history("postural")), "postural")

    def test_classifies_head_motion_as_postural(self):
        self.assertEqual(classify_movement(make_history("head")), "postural")

    def test_classifies_repeated_head_motion_as_postural(self):
        self.assertEqual(classify_movement(make_history("head-cycle")), "postural")

    def test_classifies_arm_motion_as_postural_without_root_translation(self):
        self.assertEqual(classify_movement(make_history("arms")), "postural")

    def test_classifies_camera_compensated_position_change(self):
        self.assertEqual(classify_movement(make_history("locomotion")), "locomotion")

    def test_identifies_camera_induced_image_motion(self):
        self.assertEqual(classify_movement(make_history("camera-induced")), "camera-induced")

    def test_uses_depth_and_person_scale_as_positional_evidence(self):
        self.assertEqual(classify_movement(make_history("depth")), "locomotion")

    def test_marks_unreliable_camera_motion_indeterminate(self):
        self.assertEqual(classify_movement(make_history("uncertain-camera")), "indeterminate")

    def test_requires_a_temporal_window(self):
        self.assertEqual(classify_movement(make_history("locomotion")[:2]), "indeterminate")

    def test_hysteresis_holds_state_until_candidate_persists(self):
        states = MovementHysteresis(hold_s=0.3)
        self.assertEqual(states.update("stationary", 0.0), "indeterminate")
        self.assertEqual(states.update("stationary", 0.2), "indeterminate")
        self.assertEqual(states.update("stationary", 0.31), "stationary")
        self.assertEqual(states.update("postural", 1.0), "stationary")
        self.assertEqual(states.update("postural", 1.31), "postural")

    def test_travel_accumulator_filters_small_jitter(self):
        track = {
            "ground_filter": (100.0, 100.0),
            "distance_anchor": (100.0, 100.0),
            "travel_px": 0.0,
            "trajectory": [],
        }
        for point in [(100.5, 100.2), (99.8, 100.3), (100.4, 99.9)]:
            PoseMovementTracker._update_travel(track, point, camera_reliable=True)
        self.assertEqual(track["travel_px"], 0.0)
        PoseMovementTracker._update_travel(
            track, (110.0, 100.0), camera_reliable=True
        )
        self.assertGreater(track["travel_px"], 0.0)
        self.assertEqual(len(track["trajectory"]), 1)

    def test_uses_visible_ankles_as_the_ground_point(self):
        keypoints = np.zeros((17, 3), dtype=np.float32)
        keypoints[15] = (10, 20, 0.9)
        keypoints[16] = (30, 40, 0.9)
        self.assertEqual(
            PoseMovementTracker._ground_point(keypoints, (0, 0, 40, 50)),
            (20.0, 30.0),
        )
        keypoints[16, 2] = 0.0
        self.assertEqual(
            PoseMovementTracker._ground_point(keypoints, (0, 0, 40, 50)),
            (10.0, 20.0),
        )
        keypoints[15, 2] = 0.0
        self.assertEqual(
            PoseMovementTracker._ground_point(keypoints, (0, 0, 40, 50)),
            (20.0, 50.0),
        )

    def test_matches_the_person_mask_with_the_best_box_overlap(self):
        first_mask = np.zeros((20, 20), dtype=bool)
        second_mask = np.ones((20, 20), dtype=bool)
        matched = _matching_person_mask(
            (10, 10, 30, 30),
            [(0, 0, 20, 20), (11, 11, 29, 29)],
            [first_mask, second_mask],
        )
        self.assertIs(matched, second_mask)

    def test_does_not_use_a_person_mask_without_a_box_match(self):
        mask = np.ones((20, 20), dtype=bool)
        self.assertIsNone(
            _matching_person_mask(
                (50, 50, 60, 60),
                [(0, 0, 20, 20)],
                [mask],
            )
        )

    def test_unreliable_camera_motion_does_not_add_travel(self):
        track = {
            "ground_filter": (100.0, 100.0),
            "distance_anchor": (100.0, 100.0),
            "travel_px": 0.0,
            "trajectory": [(100.0, 100.0)],
        }
        PoseMovementTracker._update_travel(
            track, (140.0, 100.0), camera_reliable=False
        )
        self.assertEqual(track["travel_px"], 0.0)
        self.assertEqual(track["trajectory"], [(140.0, 100.0)])

    def test_pose_helpers_handle_visible_landmarks_and_fallbacks(self):
        points = np.zeros((17, 3), dtype=np.float32)
        self.assertEqual(_body_root(points, (10, 20, 30, 60)), (20.0, 40.0))
        points[5] = (10, 20, 0.9)
        points[6] = (30, 20, 0.9)
        self.assertEqual(_body_root(points, (10, 20, 30, 60)), (20.0, 20.0))
        points[11] = (10, 40, 0.9)
        points[12] = (30, 40, 0.9)
        self.assertEqual(_body_root(points, (10, 20, 30, 60)), (20.0, 40.0))
        self.assertEqual(_body_scale(points, (10, 20, 30, 60)), 20.0)
        self.assertEqual(_body_scale(np.zeros((17, 3)), (0, 0, 20, 40)), 14.0)

    def test_pose_change_ignores_shape_mismatch_and_unobservable_regions(self):
        history = make_history("stationary")[:2]
        history[0].keypoints = np.zeros((16, 3), dtype=np.float32)
        self.assertIsNone(_pose_change(history))
        history[0].keypoints = np.zeros((17, 3), dtype=np.float32)
        history[1].keypoints = np.zeros((17, 3), dtype=np.float32)
        self.assertIsNone(_pose_change(history))

    def test_movement_requires_elapsed_time_and_classifies_unreliable_posture(self):
        quick = make_history("locomotion")
        for sample in quick:
            sample.timestamp = 0.01
        self.assertEqual(classify_movement(quick), "indeterminate")

        history = make_history("uncertain-camera")
        history[-1].keypoints[[7, 9], 0] += 30.0
        self.assertEqual(classify_movement(history), "postural")

    def test_depth_change_requires_both_depth_and_box_scale_evidence(self):
        history = make_history("depth")
        history[-1].box = (50, 20, 150, 20 + 160)
        self.assertEqual(classify_movement(history), "stationary")

    def test_matching_mask_rejects_empty_or_mismatched_lists(self):
        self.assertIsNone(_matching_person_mask((0, 0, 10, 10), [], []))
        with self.assertRaises(ValueError):
            _matching_person_mask((0, 0, 10, 10), [(0, 0, 10, 10)], [])

    def test_tracker_initialization_warmup_and_reset(self):
        pose_model = FakeModel()
        segment_model = FakeModel(names={2: "person"})
        with patch("movement.YOLO", side_effect=[pose_model, segment_model]):
            tracker = PoseMovementTracker(
                "pose.pt", "segment.pt", depth_source="segmentation"
            )
        self.assertEqual(tracker.person_class_id, 2)
        tracker.warmup()
        self.assertEqual(len(pose_model.predict_calls), 1)
        self.assertEqual(len(segment_model.predict_calls), 1)
        tracker.last_result = object()
        tracker.previous_gray = np.ones((2, 2), dtype=np.uint8)
        tracker.tracks[1] = {}
        tracker.reset()
        self.assertIsNone(tracker.last_result)
        self.assertIsNone(tracker.previous_gray)
        self.assertEqual(tracker.tracks, {})
        self.assertEqual(tracker.next_track_id, 1)

    def test_tracker_rejects_segmentation_model_without_person_class(self):
        with patch("movement.YOLO", side_effect=[FakeModel(), FakeModel(names={})]):
            with self.assertRaisesRegex(ValueError, "No 'person' class"):
                PoseMovementTracker(
                    "pose.pt", "segment.pt", depth_source="segmentation"
                )

    def test_camera_transform_falls_back_when_tracking_is_unreliable(self):
        tracker = PoseMovementTracker.__new__(PoseMovementTracker)
        tracker.previous_gray = None
        tracker.tracks = {}
        identity, reliable = tracker._camera_transform(np.zeros((20, 20)))
        np.testing.assert_array_equal(identity, np.eye(2, 3, dtype=np.float32))
        self.assertFalse(reliable)

        tracker.previous_gray = np.zeros((20, 20), dtype=np.uint8)
        identity = np.eye(2, 3, dtype=np.float32)

        with patch("movement.cv2.goodFeaturesToTrack", return_value=None):
            transform, reliable = tracker._camera_transform(tracker.previous_gray)
        np.testing.assert_array_equal(transform, identity)
        self.assertFalse(reliable)

        points = np.arange(12, dtype=np.float32).reshape(6, 1, 2)
        with patch(
            "movement.cv2.goodFeaturesToTrack",
            return_value=points[:5],
        ):
            _, reliable = tracker._camera_transform(tracker.previous_gray)
        self.assertFalse(reliable)

        tracker.tracks = {1: {"box": (1, 2, 5, 6)}}
        with patch("movement.cv2.rectangle", wraps=__import__("cv2").rectangle) as rect, patch(
            "movement.cv2.goodFeaturesToTrack", return_value=points
        ), patch(
            "movement.cv2.calcOpticalFlowPyrLK",
            return_value=(points, np.zeros((6, 1), dtype=np.uint8), None),
        ):
            _, reliable = tracker._camera_transform(tracker.previous_gray)
        rect.assert_called_once()
        self.assertFalse(reliable)
        tracker.tracks = {}

        with patch("movement.cv2.goodFeaturesToTrack", return_value=points), patch(
            "movement.cv2.calcOpticalFlowPyrLK",
            return_value=(None, None, None),
        ):
            _, reliable = tracker._camera_transform(tracker.previous_gray)
        self.assertFalse(reliable)

        with patch("movement.cv2.goodFeaturesToTrack", return_value=points), patch(
            "movement.cv2.calcOpticalFlowPyrLK",
            return_value=(points + 1, np.ones((6, 1), dtype=np.uint8), None),
        ), patch(
            "movement.cv2.estimateAffinePartial2D",
            return_value=(np.eye(2, 3), np.array([[1], [1], [1], [0], [0], [0]])),
        ):
            _, reliable = tracker._camera_transform(tracker.previous_gray)
        self.assertFalse(reliable)

        with patch("movement.cv2.goodFeaturesToTrack", return_value=points), patch(
            "movement.cv2.calcOpticalFlowPyrLK",
            return_value=(points, np.ones((6, 1), dtype=np.uint8), None),
        ), patch("movement.cv2.estimateAffinePartial2D", return_value=(None, None)):
            _, reliable = tracker._camera_transform(tracker.previous_gray)
        self.assertFalse(reliable)

        transform = np.array([[1, 0, 2], [0, 1, 3]], dtype=np.float64)
        with patch("movement.cv2.goodFeaturesToTrack", return_value=points), patch(
            "movement.cv2.calcOpticalFlowPyrLK",
            return_value=(points + 1, np.ones((6, 1), dtype=np.uint8), None),
        ), patch(
            "movement.cv2.estimateAffinePartial2D",
            return_value=(transform, np.ones((6, 1), dtype=np.uint8)),
        ):
            actual, reliable = tracker._camera_transform(tracker.previous_gray)
        self.assertTrue(reliable)
        self.assertEqual(actual.dtype, np.float32)

    def test_tracker_run_creates_matches_and_expires_tracks(self):
        points = np.zeros((17, 3), dtype=np.float32)
        points[:, 0] = 50
        points[:, 1] = 50
        points[:, 2] = 0.9
        pose_result = SimpleNamespace(
            boxes=Boxes([[10, 10, 90, 90]], [0.9], [0]),
            keypoints=SimpleNamespace(data=Tensor([points])),
        )
        segmentation_result = SimpleNamespace(
            boxes=Boxes([[0, 0, 5, 5], [10, 10, 90, 90]], [0.9, 0.9], [3, 2]),
            masks=SimpleNamespace(
                data=Tensor([np.zeros((20, 20)), np.ones((20, 20))])
            ),
        )
        pose_model = FakeModel(result=pose_result)
        segment_model = FakeModel(names={2: "person"}, result=segmentation_result)
        with patch("movement.YOLO", side_effect=[pose_model, segment_model]):
            tracker = PoseMovementTracker("pose.pt", "segment.pt")

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        depth = np.full((20, 20), 2.0, dtype=np.float32)
        with patch.object(
            tracker,
            "_camera_transform",
            return_value=(np.eye(2, 3, dtype=np.float32), False),
        ):
            first = tracker.run(frame, depth)
            self.assertEqual(len(first), 1)
            self.assertEqual(first[0].track_id, 1)
            self.assertEqual(first[0].depth, 2.0)

            with patch("movement.MOVEMENT_WINDOW_S", -1):
                second = tracker.run(frame, depth)
            self.assertEqual(second[0].track_id, 1)
            self.assertEqual(second[0].movement, "indeterminate")
            self.assertEqual(tracker.tracks[1]["missed"], 0)
            with patch("movement.MOVEMENT_WINDOW_S", -1):
                tracker.run(frame, depth)
            self.assertEqual(len(tracker.tracks[1]["history"]), 2)

            # Changed in Phase 2: confirmed tracks now expire after
            # TRACK_MAX_MISSED_S unseen (time-based, independent of frame
            # rate) instead of after 10 missed frames. The 11 empty frames
            # are therefore run 0.1 s apart, as they would be in real time.
            pose_model.result = SimpleNamespace(boxes=None, keypoints=None)
            clock = {"t": __import__("time").perf_counter()}
            with patch(
                "movement.time",
                SimpleNamespace(perf_counter=lambda: clock["t"]),
            ):
                for _ in range(11):
                    clock["t"] += 0.1
                    tracker.run(frame, depth)
        self.assertEqual(tracker.tracks, {})

    def test_tracker_handles_empty_or_invalid_pose_results(self):
        empty_result = SimpleNamespace(boxes=None, keypoints=None)
        pose_model = FakeModel(result=empty_result)
        segment_model = FakeModel(names={0: "person"})
        with patch("movement.YOLO", side_effect=[pose_model, segment_model]):
            tracker = PoseMovementTracker("pose.pt", "segment.pt")
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        with patch.object(
            tracker,
            "_camera_transform",
            return_value=(np.eye(2, 3, dtype=np.float32), False),
        ):
            self.assertEqual(tracker.run(frame, np.ones((20, 20))), [])
            pose_model.result = SimpleNamespace(
                boxes=Boxes(
                    [[1, 1, 8, 8], [1, 1, 1, 8], [-3, -3, -1, -1]],
                    [0.9, 0.9, 0.9],
                    [1, 0, 0],
                ),
                keypoints=SimpleNamespace(
                    data=Tensor([
                        np.ones((17, 3)),
                        np.ones((17, 3)),
                        np.ones((17, 3)),
                    ])
                ),
            )
            self.assertEqual(tracker.run(frame), [])

    def test_tracker_can_create_new_track_when_no_existing_track_matches(self):
        points = np.ones((17, 3), dtype=np.float32)
        first_result = SimpleNamespace(
            boxes=Boxes([[0, 0, 10, 10]], [0.9], [0]),
            keypoints=SimpleNamespace(data=Tensor([points])),
        )
        next_result = SimpleNamespace(
            boxes=Boxes(
                [[10, 10, 20, 20], [11, 11, 21, 21]],
                [0.9, 0.9],
                [0, 0],
            ),
            keypoints=SimpleNamespace(data=Tensor([points, points])),
        )
        pose_model = FakeModel(result=first_result)
        segment_model = FakeModel(names={0: "person"})
        with patch("movement.YOLO", side_effect=[pose_model, segment_model]):
            tracker = PoseMovementTracker("pose.pt", "segment.pt")
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch.object(
            tracker,
            "_camera_transform",
            return_value=(np.eye(2, 3, dtype=np.float32), False),
        ):
            self.assertEqual(tracker.run(frame)[0].track_id, 1)
            pose_model.result = next_result
            found = tracker.run(frame)
            self.assertEqual(len(found), 2)
            self.assertEqual({detection.track_id for detection in found}, {1, 2})


if __name__ == "__main__":
    unittest.main()
