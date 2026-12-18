"""Regression tests for Phase 2: connection handling (H5), timing log (H6),
depth filtering (H2), confidence hysteresis (M2), video recording (M9), the
removed pixel-count label, and the person tracking / trajectory fixes.
"""
import csv
import io
import math
import queue
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
import depth
import movement
import receiver as receiver_module
import stream
import telemetry
from models import DepthFilter, DepthSmoother, Detection, keep_visible
from movement import PoseMovementTracker
from receiver import FrameReceiver
from stream import InferenceWorker, process_frame, run_stream, trail_segments
from telemetry import TimingLog, VideoRecorder, output_path


# --------------------------------------------------------------------------
# Synthetic people (same geometry as the tracking scenario harness)
# --------------------------------------------------------------------------
TEMPLATE = np.array([
    (0.00, -0.93), (-0.03, -0.95), (0.03, -0.95), (-0.06, -0.93), (0.06, -0.93),
    (-0.13, -0.80), (0.13, -0.80), (-0.17, -0.62), (0.17, -0.62),
    (-0.18, -0.47), (0.18, -0.47), (-0.09, -0.50), (0.09, -0.50),
    (-0.09, -0.27), (0.09, -0.27), (-0.08, -0.04), (0.08, -0.04),
], dtype=np.float32)


def person(gx, gy, height=300, conf=0.9):
    keypoints = np.zeros((17, 3), np.float32)
    keypoints[:, 0] = gx + TEMPLATE[:, 0] * height
    keypoints[:, 1] = gy + TEMPLATE[:, 1] * height
    keypoints[:, 2] = 0.9
    box = (gx - 0.22 * height, gy - height, gx + 0.22 * height, gy)
    return box, keypoints, conf


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy = Tensor(np.reshape(xyxy, (-1, 4)))
        self.conf = Tensor(conf)
        self.cls = Tensor(np.zeros(len(conf)))

    def __len__(self):
        return len(self.conf.value)


class Scene:
    """Drives a PoseMovementTracker frame by frame with a fake clock."""

    def __init__(self, fps=20.0, width=640, transform=None):
        self.dt = 1.0 / fps
        self.model = SimpleNamespace(names={}, result=None)
        self.model.predict = lambda *a, **k: [self.model.result]
        with patch("movement.YOLO", side_effect=[self.model]):
            self.tracker = PoseMovementTracker("pose.pt", "seg.pt")
        self.clock = 100.0
        self.frame = np.zeros((480, width, 3), np.uint8)
        self.transform = transform if transform is not None else np.eye(2, 3, dtype=np.float32)

    def step(self, people, depth_map=None, transform=None):
        if people:
            self.model.result = SimpleNamespace(
                boxes=Boxes([p[0] for p in people], [p[2] for p in people]),
                keypoints=SimpleNamespace(data=Tensor([p[1] for p in people])),
            )
        else:
            self.model.result = SimpleNamespace(boxes=None, keypoints=None)
        fake_time = SimpleNamespace(perf_counter=lambda: self.clock)
        matrix = self.transform if transform is None else transform
        with patch.object(movement, "time", fake_time), patch.object(
            self.tracker, "_camera_transform", return_value=(matrix, True)
        ):
            found = self.tracker.run(self.frame, depth_map)
        self.clock += self.dt
        return found


def ids_by_position(found):
    return {round((d.box[0] + d.box[2]) / 2): d.track_id for d in found if d.track_id}


# --------------------------------------------------------------------------
# Tracking: false track creation
# --------------------------------------------------------------------------
class FalseTrackTests(unittest.TestCase):
    def test_weak_unmatched_pose_never_creates_a_track(self):
        scene = Scene()
        found = scene.step([person(320, 420, conf=0.4)])
        self.assertEqual(scene.tracker.tracks, {})
        self.assertEqual(len(found), 1)
        self.assertIsNone(found[0].track_id)
        self.assertFalse(found[0].visible)
        self.assertEqual(scene.tracker.next_track_id, 1)

    def test_single_frame_false_positive_disappears_without_a_trail(self):
        scene = Scene()
        found = scene.step([person(320, 420, conf=0.55)])
        self.assertIsNone(found[0].trajectory)      # unconfirmed: no trail
        scene.step([])
        self.assertEqual(scene.tracker.tracks, {})  # tentative: gone at once

    def test_trail_appears_only_after_confirmation(self):
        scene = Scene()
        trails = []
        for i in range(5):
            found = scene.step([person(100 + 10 * i, 420)])
            trails.append(found[0].trajectory)
        self.assertIsNone(trails[0])
        self.assertIsNone(trails[1])
        self.assertIsNotNone(trails[config.TRACK_CONFIRM_HITS - 1])
        self.assertGreater(len(trails[-1]), 1)


# --------------------------------------------------------------------------
# Tracking: missed detections
# --------------------------------------------------------------------------
class MissedDetectionTests(unittest.TestCase):
    def walk(self, scene, start, frames, speed_px=8):
        found = None
        for i in range(frames):
            found = scene.step([person(start + speed_px * i, 420)])
        return found

    def test_short_occlusion_keeps_the_id_and_breaks_the_trail(self):
        scene = Scene(fps=20)
        before = self.walk(scene, 100, 10)
        track_id = before[0].track_id
        for _ in range(8):                      # 0.4 s unseen
            scene.step([])
        after = scene.step([person(100 + 8 * 18, 420)])
        self.assertEqual(after[0].track_id, track_id)
        self.assertTrue(after[0].trajectory_breaks)
        segments = trail_segments(after[0])
        # The pieces are separate: nothing is drawn across the gap.
        self.assertGreaterEqual(len(after[0].trajectory_breaks), 1)
        last_before_gap = after[0].trajectory[after[0].trajectory_breaks[-1] - 1]
        first_after_gap = after[0].trajectory[after[0].trajectory_breaks[-1]]
        self.assertGreater(abs(first_after_gap[0] - last_before_gap[0]), 50)
        self.assertTrue(all(len(seg) >= 2 for seg in segments))

    def test_new_segment_starts_exactly_at_the_observed_point(self):
        scene = Scene(fps=20)
        self.walk(scene, 100, 6)
        for _ in range(8):
            scene.step([])
        box, keypoints, _ = person(300, 420)
        after = scene.step([(box, keypoints, 0.9)])
        observed = PoseMovementTracker._ground_point(keypoints, tuple(int(v) for v in box))
        first = after[0].trajectory[after[0].trajectory_breaks[-1]]
        self.assertAlmostEqual(first[0], observed[0], delta=1.0)
        self.assertAlmostEqual(first[1], observed[1], delta=1.0)

    def test_confirmed_track_expires_after_the_time_limit(self):
        scene = Scene(fps=20)
        self.walk(scene, 100, 5)
        frames = int(config.TRACK_MAX_MISSED_S * 20) + 2
        for _ in range(frames):
            scene.step([])
        self.assertEqual(scene.tracker.tracks, {})

    def test_survival_does_not_depend_on_frame_rate(self):
        for fps in (8, 30):
            scene = Scene(fps=fps)
            self.walk(scene, 100, 6)
            for _ in range(int(0.5 * fps)):   # 0.5 s gap at any frame rate
                scene.step([])
            found = scene.step([person(160, 420)])
            with self.subTest(fps=fps):
                self.assertEqual(found[0].track_id, 1)


# --------------------------------------------------------------------------
# Tracking: ID switching
# --------------------------------------------------------------------------
class IdSwitchTests(unittest.TestCase):
    def crossing(self, fps, speed, same_depth):
        scene = Scene(fps=fps)
        dt = 1.0 / fps
        ids = {1: set(), 2: set()}
        for i in range(int(640 / speed * fps)):
            t = i * dt
            a_x, b_x = 60 + speed * t, 580 - speed * t
            people = [(1, person(a_x, 430, 300))]
            b_y, b_h = (425, 290) if same_depth else (370, 230)
            if abs(a_x - b_x) >= 70:
                people.append((2, person(b_x, b_y, b_h)))
            found = scene.step([p for _, p in people])
            for gt, entry in people:
                for detection in found:
                    if np.allclose(detection.keypoints, entry[1]) and detection.track_id:
                        ids[gt].add(detection.track_id)
        return ids

    def test_people_crossing_keep_their_ids(self):
        for fps in (8, 20, 30):
            for speed in (100, 240):
                for same_depth in (False, True):
                    ids = self.crossing(fps, speed, same_depth)
                    with self.subTest(fps=fps, speed=speed, same_depth=same_depth):
                        self.assertEqual(len(ids[1]), 1)
                        self.assertEqual(len(ids[2]), 1)
                        self.assertNotEqual(ids[1], ids[2])

    def test_stale_track_does_not_steal_a_visible_person(self):
        scene = Scene(fps=20)
        for i in range(4):  # two people side by side, both confirmed
            scene.step([person(200 + 8 * i, 430), person(300, 430)])
        # Person 2 disappears; person 1 walks onto the spot where 2 was.
        for i in range(6):
            found = scene.step([person(232 + 12 * i, 430)])
        self.assertEqual(found[0].track_id, 1)


# --------------------------------------------------------------------------
# Tracking: implausible jumps
# --------------------------------------------------------------------------
class ImplausibleJumpTests(unittest.TestCase):
    def test_far_detection_starts_a_new_track(self):
        scene = Scene(fps=20)
        for _ in range(4):
            scene.step([person(100, 420)])
        found = scene.step([person(500, 420)])      # 400 px in 50 ms
        self.assertNotEqual(found[0].track_id, 1)

    def test_size_mismatch_starts_a_new_track(self):
        scene = Scene(fps=20)
        for _ in range(4):
            scene.step([person(300, 420, height=300)])
        found = scene.step([person(310, 420, height=150)])  # half the size
        self.assertNotEqual(found[0].track_id, 1)

    def test_large_step_within_the_gate_breaks_the_trail(self):
        scene = Scene(fps=20)
        for i in range(5):
            found = scene.step([person(200 + 5 * i, 420)])
        jumped = scene.step([person(300, 420)])  # within gate, beyond plausible step
        self.assertEqual(jumped[0].track_id, found[0].track_id)
        self.assertTrue(jumped[0].trajectory_breaks)

    def test_leaving_at_the_edge_does_not_hand_the_track_to_a_newcomer(self):
        scene = Scene(fps=20)
        for i in range(8):
            scene.step([person(520 + 12 * i, 420)])   # walks out on the right
        for _ in range(6):
            scene.step([])
        found = scene.step([person(470, 425, height=280)])
        self.assertNotEqual(found[0].track_id, 1)


# --------------------------------------------------------------------------
# Tracking: camera movement
# --------------------------------------------------------------------------
class CameraMovementTests(unittest.TestCase):
    def test_camera_pan_keeps_the_track_and_moves_the_trail(self):
        scene = Scene(fps=20)
        pan = np.array([[1, 0, -40], [0, 1, 0]], np.float32)  # big pan left
        for i in range(4):
            found = scene.step([person(300 + 6 * i, 420)])
        trail_before = list(found[0].trajectory)
        # The person stands still in the world; the image shifts 40 px.
        found = scene.step([person(318 - 40, 420)], transform=pan)
        self.assertEqual(found[0].track_id, 1)
        self.assertAlmostEqual(found[0].trajectory[0][0], trail_before[0][0] - 40, delta=0.5)
        self.assertFalse(found[0].trajectory_breaks)


# --------------------------------------------------------------------------
# Tracking: termination and trail cleanup
# --------------------------------------------------------------------------
class TerminationTests(unittest.TestCase):
    def test_old_trail_points_expire(self):
        scene = Scene(fps=10)
        for i in range(int((config.TRAJECTORY_MAX_AGE_S + 2) * 10)):
            found = scene.step([person(100 + 3 * i, 420)])
        track = scene.tracker.tracks[found[0].track_id]
        oldest = track["trajectory_meta"][0][0]
        self.assertLessEqual(scene.clock - scene.dt - oldest, config.TRAJECTORY_MAX_AGE_S + 1e-6)
        self.assertEqual(len(track["trajectory"]), len(track["trajectory_meta"]))

    def test_unreliable_camera_restarts_the_trail(self):
        scene = Scene(fps=20)
        for i in range(5):
            scene.step([person(100 + 8 * i, 420)])
        fake_time = SimpleNamespace(perf_counter=lambda: scene.clock)
        scene.model.result = SimpleNamespace(
            boxes=Boxes([person(140, 420)[0]], [0.9]),
            keypoints=SimpleNamespace(data=Tensor([person(140, 420)[1]])),
        )
        with patch.object(movement, "time", fake_time), patch.object(
            scene.tracker, "_camera_transform",
            return_value=(np.eye(2, 3, dtype=np.float32), False),
        ):
            found = scene.tracker.run(scene.frame)
        self.assertEqual(len(found[0].trajectory), 1)


# --------------------------------------------------------------------------
# Drawing: pixel count removed, segments, skeletons
# --------------------------------------------------------------------------
class DrawingTests(unittest.TestCase):
    def labels(self, detections):
        with patch("stream.cv2.putText") as put_text:
            stream.draw_detections(np.zeros((300, 300, 3), np.uint8), detections)
        return [call.args[1] for call in put_text.call_args_list]

    def test_person_label_has_no_pixel_count_but_keeps_the_rest(self):
        detection = Detection((10, 30, 100, 200), "person", 0, 0.9, track_id=4,
                              movement="locomotion", depth=2.4, travel_px=123.0)
        text = self.labels([detection])
        self.assertIn("P4 locomotion 90% | D 2.40 m", text)
        self.assertFalse(any("px" in line for line in text))

    def test_travel_is_still_measured(self):
        scene = Scene(fps=20)
        for i in range(10):
            found = scene.step([person(100 + 10 * i, 420)])
        self.assertGreater(found[0].travel_px, 0)

    def test_segments_are_split_at_breaks(self):
        detection = Detection((0, 0, 1, 1), "person", 0, 0.9,
                              trajectory=[(0, 0), (1, 1), (50, 50), (51, 51), (52, 52)],
                              trajectory_breaks=[2])
        segments = trail_segments(detection)
        self.assertEqual([len(s) for s in segments], [2, 3])
        lone = Detection((0, 0, 1, 1), "person", 0, 0.9,
                         trajectory=[(0, 0), (5, 5), (9, 9)], trajectory_breaks=[2])
        self.assertEqual([len(s) for s in trail_segments(lone)], [2])
        self.assertEqual(trail_segments(Detection((0, 0, 1, 1), "x", 1, 0.9)), [])

    def test_old_segments_are_drawn_dim_and_never_joined(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        detection = Detection((150, 10, 190, 40), "person", 0, 0.9, track_id=1,
                              movement="stationary",
                              trajectory=[(10, 80), (40, 80), (110, 80), (140, 80)],
                              trajectory_breaks=[2])
        with patch("stream.cv2.putText"):
            stream.draw_detections(frame, [detection])
        color = np.array(stream.class_color("person"))
        self.assertEqual(frame[80, 75].tolist(), [0, 0, 0])      # gap stays empty
        self.assertLess(frame[80, 25].max(), color.max())        # older: dimmed
        self.assertGreater(frame[80, 125].max(), frame[80, 25].max())

    def test_skeletons_only_for_people_that_are_shown(self):
        shown = Detection((50, 20, 150, 300), "person", 0, 0.9, track_id=1,
                          movement="stationary", keypoints=person(100, 300, 280)[1])
        frame = np.zeros((320, 400, 3), np.uint8)
        with patch("stream.cv2.putText"):
            stream.draw_detections(frame, [shown], pose_result="unused")
        self.assertGreater(frame[:, :200].sum(), 0)
        self.assertEqual(frame[:, 250:].sum(), 0)  # nobody else drawn

    def test_skeleton_pixels_match_ultralytics_plot(self):
        weights = config.MODEL_DIR / "pose_model.pt"
        if not weights.exists():
            self.skipTest("pose_model.pt not present")
        from ultralytics import YOLO
        from ultralytics.utils import ASSETS
        image = cv2.resize(cv2.imread(str(ASSETS / "zidane.jpg")), (640, 480))
        result = YOLO(str(weights)).predict(image, imgsz=480, verbose=False)[0]
        expected = result.plot(img=image.copy(), kpt_line=True, labels=False,
                               boxes=False, masks=False, probs=False)
        frame = image.copy()
        stream.draw_skeletons(frame, [
            Detection((0, 0, 1, 1), "person", 0, 0.9, keypoints=k)
            for k in result.keypoints.data.cpu().numpy()
        ])
        np.testing.assert_array_equal(frame, expected)


# --------------------------------------------------------------------------
# M2: confidence hysteresis
# --------------------------------------------------------------------------
class HysteresisTests(unittest.TestCase):
    def test_keep_visible(self):
        self.assertTrue(keep_visible(0.5, False))
        self.assertFalse(keep_visible(0.45, False))
        self.assertTrue(keep_visible(0.45, True))
        self.assertFalse(keep_visible(0.3, True))

    def test_person_confidence_hovering_at_threshold_does_not_flicker(self):
        scene = Scene()
        states = []
        for i in range(40):
            conf = 0.5 + 0.06 * math.sin(i * 1.7)
            found = scene.step([person(320, 420, conf=conf)])
            states.append(found[0].visible)
        self.assertTrue(all(states))

    def test_person_disappears_when_confidence_really_drops(self):
        scene = Scene()
        for conf in (0.8, 0.6, 0.4):
            found = scene.step([person(320, 420, conf=conf)])
            self.assertTrue(found[0].visible)
        found = scene.step([person(320, 420, conf=0.3)])
        self.assertFalse(found[0].visible)

    def test_detector_objects_use_the_same_hysteresis(self):
        smoother = DepthSmoother()
        shown = []
        for conf in (0.6, 0.45, 0.4, 0.3, 0.45):
            detection = Detection((0, 0, 50, 50), "cup", 1, conf)
            smoother.update([detection], now=time.perf_counter())
            shown.append(detection.visible)
        self.assertEqual(shown, [True, True, True, False, False])
        hidden = Detection((100, 100, 150, 150), "cup", 1, 0.45)
        smoother.update([hidden], now=time.perf_counter())
        self.assertFalse(hidden.visible)

    def test_process_frame_hides_by_flag_and_falls_back_to_threshold(self):
        class Pose:
            last_result = None

            def run(self, frame, depth_map):
                return [
                    Detection((0, 0, 9, 9), "person", 0, 0.4, track_id=1, visible=True),
                    Detection((20, 0, 29, 9), "person", 0, 0.9, visible=False),
                ]

        detector = SimpleNamespace(
            cfg=SimpleNamespace(show_depth=False), smoother=None,
            cache=[Detection((50, 50, 60, 60), "cup", 1, 0.45),
                   Detection((70, 70, 80, 80), "cup", 1, 0.55)],
            due=lambda tick: False,
        )
        shown = process_frame(np.zeros((100, 100, 3)), 0, [detector], Pose(),
                              SimpleNamespace(depth_map=None), None)
        self.assertEqual([(d.label, d.conf) for d in shown],
                         [("cup", 0.55), ("person", 0.4)])


# --------------------------------------------------------------------------
# H2: depth filtering
# --------------------------------------------------------------------------
class DepthFilterTests(unittest.TestCase):
    def test_isolated_outlier_is_ignored(self):
        f = DepthFilter(tau_s=0.3, outlier_ratio=0.25, confirm=2)
        for i, sample in enumerate([2.0, 2.02, 1.98, 6.0, 2.01, 2.0]):
            value = f.update(sample, i * 0.125)
        self.assertAlmostEqual(value, 2.0, delta=0.05)
        self.assertEqual(f.rejected, 1)

    def test_real_change_is_accepted_after_confirmation(self):
        f = DepthFilter(tau_s=0.3, outlier_ratio=0.25, confirm=2)
        f.update(2.0, 0.0)
        self.assertEqual(f.update(3.0, 0.125), 2.0)   # held back once
        self.assertAlmostEqual(f.update(3.05, 0.25), 3.025, delta=0.01)

    def test_disagreeing_outliers_are_not_accepted(self):
        f = DepthFilter(tau_s=0.3, outlier_ratio=0.25, confirm=2)
        f.update(2.0, 0.0)
        f.update(4.0, 0.1)
        f.update(8.0, 0.2)   # disagrees with 4.0
        self.assertEqual(f.value, 2.0)

    def test_time_based_smoothing_and_invalid_samples(self):
        f = DepthFilter(tau_s=0.3, outlier_ratio=0.5, confirm=2)
        f.update(2.0, 0.0)
        value = f.update(2.4, 0.3)  # one time constant: 63 % of the way
        self.assertAlmostEqual(value, 2.0 + 0.4 * (1 - math.exp(-1)), places=6)
        for bad in (None, float("nan"), -1.0, 0.0):
            self.assertEqual(f.update(bad, 0.4), value)
        instant = DepthFilter(tau_s=0, outlier_ratio=0.5)
        instant.update(2.0, 0.0)
        self.assertEqual(instant.update(2.4, 0.0), 2.4)

    def test_settling_time_does_not_depend_on_inference_rate(self):
        def settle(inference_fps):
            f, depth_fps, t, estimate = DepthFilter(), 8, 0.0, None
            next_map, current = 0.0, 3.0
            while t < 5:
                if t >= next_map:
                    current = 3.0 if t == 0 else 2.6
                    estimate = f.update(current, t)  # only on new maps
                    next_map += 1 / depth_fps
                if t > 0 and abs(estimate - 2.6) < 0.02:
                    return t
                t += 1 / inference_fps
            return None

        times = [settle(fps) for fps in (8, 15, 25, 40)]
        self.assertTrue(all(t is not None for t in times))
        self.assertLess(max(times) - min(times), 0.13)  # within one depth frame

    def test_smoother_only_samples_new_depth_maps(self):
        smoother = DepthSmoother()
        first_map, second_map = object(), object()
        a = Detection((0, 0, 50, 50), "cup", 1, 0.9, depth=2.0)
        smoother.update([a], now=0.0, depth_token=first_map)
        for step in range(1, 5):  # same map, different (noisy) depth readings
            d = Detection((0, 0, 50, 50), "cup", 1, 0.9, depth=2.0 + 0.1 * step)
            smoother.update([d], now=0.05 * step, depth_token=first_map)
            self.assertEqual(d.depth, 2.0)
        d = Detection((0, 0, 50, 50), "cup", 1, 0.9, depth=2.2)
        smoother.update([d], now=0.3, depth_token=second_map)
        self.assertGreater(d.depth, 2.0)

    def test_person_depth_ignores_a_single_bad_depth_map(self):
        scene = Scene(fps=20)
        good = np.full((480, 640), 2.0, np.float32)
        for _ in range(4):
            scene.step([person(320, 420)], np.full((480, 640), 2.0, np.float32))
        spike = scene.step([person(320, 420)], np.full((480, 640), 7.0, np.float32))
        self.assertAlmostEqual(spike[0].depth, 2.0, delta=0.01)
        after = scene.step([person(320, 420)], good)
        self.assertAlmostEqual(after[0].depth, 2.0, delta=0.01)

    def test_one_bad_depth_map_reused_by_several_frames_is_still_one_sample(self):
        # Depth runs slower than inference, so the same depth map is used by
        # several inference cycles. It must count as one sample: otherwise a
        # single bad map would "confirm" itself and be accepted.
        scene = Scene(fps=20)
        for _ in range(4):
            scene.step([person(320, 420)], np.full((480, 640), 2.0, np.float32))
        bad = np.full((480, 640), 7.0, np.float32)
        for _ in range(3):
            found = scene.step([person(320, 420)], bad)
        self.assertAlmostEqual(found[0].depth, 2.0, delta=0.01)

    def test_person_depth_follows_a_real_change(self):
        scene = Scene(fps=20)
        for _ in range(4):
            scene.step([person(320, 420)], np.full((480, 640), 2.0, np.float32))
        for _ in range(12):
            found = scene.step([person(320, 420)], np.full((480, 640), 3.0, np.float32))
        self.assertAlmostEqual(found[0].depth, 3.0, delta=0.05)


# --------------------------------------------------------------------------
# H5: connection waiting, reconnection and shutdown
# --------------------------------------------------------------------------
def listening_socket():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(2)
    return server, server.getsockname()[1]


class ConnectionTests(unittest.TestCase):
    def test_connection_pending_detects_a_waiting_client(self):
        server, port = listening_socket()
        try:
            self.assertFalse(depth.connection_pending(server))
            client = socket.create_connection(("127.0.0.1", port))
            deadline = time.monotonic() + 2
            while not depth.connection_pending(server) and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(depth.connection_pending(server))
            client.close()
        finally:
            server.close()
        self.assertFalse(depth.connection_pending(object()))

    def test_waiting_screen_keeps_window_alive_and_q_quits(self):
        server_calls = {"n": 0}

        class Server:
            def setsockopt(self, *a):
                pass

            def settimeout(self, value):
                self.timeout = value

            def bind(self, address):
                pass

            def listen(self, backlog):
                pass

            def accept(self):
                server_calls["n"] += 1
                raise socket.timeout()

            def close(self):
                self.closed = True

        server = Server()
        stub = SimpleNamespace(warmup=lambda *a: None, reset=lambda: None)
        shown = []
        with patch.object(depth, "WEBCAM", False), patch.object(depth, "MODELS", []), patch.object(
            depth, "DepthEstimator", return_value=stub
        ), patch.object(depth, "PoseMovementTracker", return_value=stub), patch(
            "depth.socket.socket", return_value=server
        ), patch("depth.cv2.namedWindow"), patch(
            "depth.cv2.imshow", side_effect=lambda name, img: shown.append(img)
        ), patch("depth.cv2.waitKey", side_effect=[-1, -1, ord("q")]), patch(
            "depth.cv2.destroyAllWindows"
        ), redirect_stdout(io.StringIO()):
            depth.main()
        self.assertEqual(server.timeout, config.ACCEPT_POLL_S)
        self.assertEqual(server_calls["n"], 3)
        self.assertEqual(len(shown), 3)
        self.assertTrue(server.closed)

    def run_session(self, server, conn, should_end):
        frames = []
        windows = (
            patch("stream.cv2.namedWindow"),
            patch("stream.cv2.getWindowImageRect", return_value=(0, 0, 64, 48)),
            patch("stream.cv2.imshow"),
            patch("stream.cv2.waitKey", return_value=-1),
        )
        with patch("stream.process_frame", return_value=[]), windows[0], windows[1], windows[2], windows[3]:
            started = time.monotonic()
            stop, count = run_stream(
                FrameReceiver(conn), [], SimpleNamespace(last_result=None, last_ms=0.0),
                SimpleNamespace(depth_map=None, last_ms=0.0), False, 0, "t",
                should_end=should_end,
            )
        return stop, time.monotonic() - started

    def test_reconnecting_camera_replaces_a_silent_connection_immediately(self):
        server, port = listening_socket()
        try:
            old_client = socket.create_connection(("127.0.0.1", port))
            conn, _ = server.accept()
            # The old connection goes silent (no FIN), like a rebooted ESP32;
            # 0.3 s later the camera connects again.
            threading.Timer(0.3, lambda: socket.create_connection(("127.0.0.1", port))).start()
            stop, elapsed = self.run_session(
                server, conn, should_end=lambda: depth.connection_pending(server)
            )
            self.assertFalse(stop)
            self.assertLess(elapsed, 1.5)          # not the full socket timeout
            self.assertTrue(depth.connection_pending(server))
            old_client.close()
        finally:
            server.close()

    def test_silent_connection_times_out_after_socket_timeout(self):
        self.assertEqual(config.SOCKET_TIMEOUT_S, 3)
        server, port = listening_socket()
        try:
            client = socket.create_connection(("127.0.0.1", port))
            conn, _ = server.accept()
            with patch.object(receiver_module, "SOCKET_TIMEOUT_S", 0.3), redirect_stdout(io.StringIO()):
                stop, elapsed = self.run_session(server, conn, should_end=None)
            self.assertFalse(stop)
            self.assertLess(elapsed, 2.0)
            client.close()
        finally:
            server.close()

    def test_frames_are_received_over_a_real_socket(self):
        server, port = listening_socket()
        try:
            client = socket.create_connection(("127.0.0.1", port))
            conn, _ = server.accept()
            ok, jpeg = cv2.imencode(".jpg", np.full((48, 64, 3), 128, np.uint8))
            payload = jpeg.tobytes()

            def send():
                for _ in range(5):
                    client.sendall(struct.pack("!I", len(payload)) + payload)
                    time.sleep(0.02)
                client.close()

            threading.Thread(target=send).start()
            shown = []
            windows = (
                patch("stream.cv2.namedWindow"),
                patch("stream.cv2.getWindowImageRect", return_value=(0, 0, 64, 48)),
                patch("stream.cv2.imshow", side_effect=lambda n, f: shown.append(f)),
                patch("stream.cv2.waitKey", return_value=-1),
            )
            with patch("stream.process_frame", return_value=[]), windows[0], windows[1], windows[2], windows[3], redirect_stdout(io.StringIO()):
                stop, count = run_stream(
                    FrameReceiver(conn), [], SimpleNamespace(last_result=None, last_ms=0.0),
                    SimpleNamespace(depth_map=None, last_ms=0.0), False, 0, "t",
                    should_end=lambda: depth.connection_pending(server),
                )
            self.assertFalse(stop)
            self.assertGreater(count, 0)
            self.assertEqual(shown[0].shape, (48, 64, 3))
        finally:
            server.close()


# --------------------------------------------------------------------------
# H6: timing log
# --------------------------------------------------------------------------
class TimingLogTests(unittest.TestCase):
    def read(self, path):
        with open(path, encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_one_clean_row_per_displayed_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.csv"
            log = TimingLog(path)
            log.log(log.t0 + 1.0, 10, frame_age_ms=150.04, overlay_offset_ms=0.0,
                    inference_ms=140.26, detector_ms=53.3, pose_ms=74.0,
                    tracking_ms=5.6, depth_ms=74.3, depth_age_ms=0.0, people=1,
                    display_fps=5.7, camera_fps=26.3, unknown=1)
            log.log(log.t0 + 1.2, 14, frame_age_ms=160.0)
            with redirect_stdout(io.StringIO()):
                log.close()
            with open(path, encoding="utf-8") as handle:
                header = handle.readline().strip().split(",")
            rows = self.read(path)
        self.assertEqual(header, TimingLog.FIELDS)
        self.assertEqual(len(header), 15)
        self.assertEqual(rows[0]["t_s"], "1.0")
        self.assertEqual(rows[0]["frame_age_ms"], "150.0")
        self.assertEqual(rows[0]["inference_ms"], "140.3")
        self.assertEqual(rows[0]["frames_skipped"], "0")
        self.assertEqual(rows[1]["frames_skipped"], "3")  # frames 11-13 not shown
        self.assertEqual(rows[1]["pose_ms"], "")          # missing -> empty
        self.assertNotIn("unknown", rows[0])

    def test_full_queue_drops_instead_of_blocking(self):
        with tempfile.TemporaryDirectory() as folder:
            log = TimingLog(Path(folder) / "t.csv", queue_size=1)
            with patch.object(log._queue, "put_nowait", side_effect=queue.Full):
                started = time.perf_counter()
                for frame_id in range(100):
                    log.log(time.perf_counter(), frame_id)
                self.assertLess(time.perf_counter() - started, 0.5)
            self.assertEqual(log.dropped, 100)
            with redirect_stdout(io.StringIO()) as out:
                log.close()
            self.assertIn("100 dropped", out.getvalue())

    def test_depth_age_is_never_negative(self):
        worker = InferenceWorker(
            SimpleNamespace(running=False), [SimpleNamespace(last_ms=3.0)],
            SimpleNamespace(last_ms=4.0, last_track_ms=1.0),
            SimpleNamespace(depth_time=10.5, last_ms=9.0),
        )
        newer_depth = worker._cycle_timings(0.1, captured_at=10.0)
        older_depth = worker._cycle_timings(0.1, captured_at=11.0)
        self.assertEqual(newer_depth["depth_age_ms"], 0.0)
        self.assertAlmostEqual(older_depth["depth_age_ms"], 500.0)
        self.assertEqual(newer_depth["detector_ms"], 3.0)
        self.assertAlmostEqual(newer_depth["inference_ms"], 100.0)

    def test_pipeline_logs_inference_and_display_rows_for_the_same_frames(self):
        frames = [np.full((24, 32, 3), i, np.uint8) for i in range(1, 9)]

        class Receiver:
            def __init__(self):
                self.cond = threading.Condition()
                self.frame, self.frame_id, self.frame_time = None, 0, None
                self.running, self.received, self.dropped, self.superseded = True, 0, 0, 0

            def start(self):
                def produce():
                    for frame in frames:
                        time.sleep(0.01)
                        with self.cond:
                            self.frame, self.frame_time = frame, time.perf_counter()
                            self.frame_id += 1
                            self.received += 1
                            self.cond.notify_all()
                    with self.cond:
                        self.running = False
                        self.cond.notify_all()
                self.thread = threading.Thread(target=produce)
                self.thread.start()

            def get_new_frame_info(self, last_id, timeout=None, copy=True):
                with self.cond:
                    self.cond.wait_for(lambda: self.frame_id != last_id or not self.running, timeout)
                    if self.frame_id == last_id:
                        return None, last_id, None
                    return (self.frame.copy() if copy else self.frame), self.frame_id, self.frame_time

            def get_new_frame(self, last_id, timeout=None, copy=True):
                return self.get_new_frame_info(last_id, timeout, copy)[:2]

            def stop(self):
                pass

            def join(self, timeout=2):
                self.thread.join(timeout)

        pose = SimpleNamespace(last_result=None, last_ms=4.0, last_track_ms=1.0, last_seg_ms=0.0,
                               run=lambda f, d: [])
        depth_estimator = SimpleNamespace(depth_map=None, depth_time=None, last_ms=9.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.csv"
            log = TimingLog(path)
            windows = (
                patch("stream.cv2.namedWindow"),
                patch("stream.cv2.getWindowImageRect", return_value=(0, 0, 32, 24)),
                patch("stream.cv2.imshow"),
                patch("stream.cv2.waitKey", return_value=-1),
            )
            with windows[0], windows[1], windows[2], windows[3]:
                run_stream(Receiver(), [], pose, depth_estimator, False, 0, "t",
                           sync_overlay=True, timing_log=log)
            with redirect_stdout(io.StringIO()):
                log.close()
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row["overlay_offset_ms"], "0.0")   # synced
            self.assertGreaterEqual(float(row["frame_age_ms"]), 0.0)
            self.assertGreaterEqual(float(row["inference_ms"]), 0.0)
            self.assertEqual(row["pose_ms"], "4.0")
            self.assertEqual(row["depth_ms"], "9.0")
            self.assertEqual(row["tracking_ms"], "1.0")
        ids = [int(r["frame_id"]) for r in rows]
        self.assertEqual(ids, sorted(ids))

    def test_output_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(telemetry, "APP_DIR", Path(folder)):
                path = output_path("timing", "logs", ".csv")
            self.assertEqual(path.parent, Path(folder) / "logs")
            self.assertTrue(path.parent.is_dir())
            self.assertTrue(path.name.startswith("timing_") and path.suffix == ".csv")

    def test_diagnostics_are_opened_only_when_requested(self):
        with patch.object(depth, "TIMING_LOG", False), patch.object(depth, "RECORD", False):
            self.assertEqual(depth.open_diagnostics(), (None, None))
        with tempfile.TemporaryDirectory() as folder, patch.object(
            telemetry, "APP_DIR", Path(folder)
        ), patch.object(depth, "TIMING_LOG", True), patch.object(depth, "RECORD", True), \
                redirect_stdout(io.StringIO()):
            log, recorder = depth.open_diagnostics()
            self.assertTrue(log.path.parent.name == "logs")
            self.assertTrue(recorder.path.parent.name == "recordings")
            log.close()
            recorder.close()


# --------------------------------------------------------------------------
# M9: recording
# --------------------------------------------------------------------------
class RecorderTests(unittest.TestCase):
    def frames_in(self, path):
        capture = cv2.VideoCapture(str(path))
        count = 0
        while capture.read()[0]:
            count += 1
        capture.release()
        return count

    def test_variable_rate_frames_become_a_constant_rate_video(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "r.avi"
            recorder = VideoRecorder(path, fps=10)
            frame = np.zeros((48, 64, 3), np.uint8)
            for t in (0.0, 0.05, 0.3, 0.32, 1.0):   # irregular display times
                recorder.submit(frame.copy(), t)
            with redirect_stdout(io.StringIO()):
                recorder.close()
            # 1.0 s at 10 fps -> slots 0..10 -> 11 frames, in real time
            self.assertEqual(recorder.written, 11)
            self.assertEqual(self.frames_in(path), 11)

    def test_long_stall_is_capped_and_size_changes_are_handled(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "r.avi"
            recorder = VideoRecorder(path, fps=10, max_repeat_s=0.5)
            recorder.submit(np.zeros((48, 64, 3), np.uint8), 0.0)
            recorder.submit(np.zeros((96, 128, 3), np.uint8), 10.0)
            with redirect_stdout(io.StringIO()):
                recorder.close()
            self.assertEqual(self.frames_in(path), 6)  # 1 + capped 5

    def test_full_queue_drops_frames_and_unwritable_path_disables(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = VideoRecorder(Path(folder) / "r.avi", fps=10)
            with patch.object(recorder._queue, "put_nowait", side_effect=queue.Full):
                recorder.submit(np.zeros((8, 8, 3), np.uint8), 0.0)
            self.assertEqual(recorder.dropped, 1)
            with redirect_stdout(io.StringIO()):
                recorder.close()
            broken = VideoRecorder(Path(folder), fps=10)  # a directory
            with redirect_stdout(io.StringIO()) as out:
                broken.submit(np.zeros((8, 8, 3), np.uint8), 0.0)
                broken.close()
            self.assertIsNotNone(broken.error)
            broken.submit(np.zeros((8, 8, 3), np.uint8), 1.0)  # ignored now

    def test_displayed_frames_are_sent_to_the_recorder(self):
        recorded = []
        recorder = SimpleNamespace(submit=lambda frame, t: recorded.append(frame))
        stats = stream.DisplayStats(SimpleNamespace(received=0))
        worker = SimpleNamespace(snapshot=lambda: ([], None, 0.0, 10.0, 5.0))
        frame = np.zeros((24, 32, 3), np.uint8)
        with patch("stream.cv2.getWindowImageRect", return_value=(0, 0, 32, 24)), patch(
            "stream.cv2.imshow"
        ), patch("stream.cv2.waitKey", return_value=-1):
            stream._present(frame, 1, None, ([], None), (1, None), stats, worker, [],
                            None, None, SimpleNamespace(dropped=0, received=0), "t", 0,
                            recorder=recorder)
        self.assertIs(recorded[0], frame)


if __name__ == "__main__":
    unittest.main()
