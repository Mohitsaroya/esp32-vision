import sys
import unittest
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from movement import (
    MovementHysteresis,
    PoseMovementTracker,
    PoseSample,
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


if __name__ == "__main__":
    unittest.main()
