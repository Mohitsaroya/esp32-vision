import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    BOX_SMOOTH_ALPHA,
    CAMERA_MOTION_THRESHOLD_PX,
    DEFAULT_IMGSZ,
    DEVICE,
    GROUND_POINT_SMOOTH_ALPHA,
    MOVEMENT_STATE_HOLD_S,
    MOVEMENT_MIN_DURATION_S,
    MOVEMENT_MIN_SAMPLES,
    MOVEMENT_WINDOW_S,
    POSE_CONF,
    POSE_KEYPOINT_CONF,
    POSE_MODEL_PATH,
    SEGMENTATION_MODEL_PATH,
    POSE_CHANGE_THRESHOLD,
    POSE_USE_DEPTH,
    QUANTIZE,
    TRAJECTORY_MAX_POINTS,
    TRAVEL_NOISE_THRESHOLD_PX,
)
from models import DepthEstimator, Detection, iou, smooth_box


@dataclass
class PoseSample:
    timestamp: float
    root: tuple[float, float]
    position: tuple[float, float]
    camera_position: tuple[float, float]
    box: tuple[int, int, int, int]
    keypoints: np.ndarray
    depth: float | None
    camera_reliable: bool


def _distance(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _matching_person_mask(box, segmentation_boxes, segmentation_masks):
    if len(segmentation_boxes) != len(segmentation_masks):
        raise ValueError("Segmentation boxes and masks must have matching lengths.")
    if not segmentation_boxes:
        return None

    best_index = max(
        range(len(segmentation_boxes)),
        key=lambda index: iou(box, segmentation_boxes[index]),
    )
    if iou(box, segmentation_boxes[best_index]) < 0.1:
        return None
    return segmentation_masks[best_index]


def _body_root(keypoints, box):
    visible = keypoints[:, 2] >= POSE_KEYPOINT_CONF
    for indices in ((11, 12), (5, 6)):
        valid = [index for index in indices if visible[index]]
        if valid:
            point = np.mean(keypoints[valid, :2], axis=0)
            return float(point[0]), float(point[1])
    return (float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2))


def _body_scale(keypoints, box):
    visible = keypoints[:, 2] >= POSE_KEYPOINT_CONF
    shoulders = [index for index in (5, 6) if visible[index]]
    hips = [index for index in (11, 12) if visible[index]]
    if shoulders and hips:
        shoulder_center = np.mean(keypoints[shoulders, :2], axis=0)
        hip_center = np.mean(keypoints[hips, :2], axis=0)
        torso_scale = float(np.linalg.norm(shoulder_center - hip_center))
        if torso_scale > 1:
            return torso_scale
    return max((box[3] - box[1]) * 0.35, 1)


def _pose_change(history: list[PoseSample]) -> float | None:
    regions = (
        (0, 1, 2, 3, 4),
        (5, 7, 9),
        (6, 8, 10),
        (11, 13, 15),
        (12, 14, 16),
    )
    largest_change = None

    for first_index, first in enumerate(history[:-1]):
        for second in history[first_index + 1:]:
            if first.keypoints.shape != second.keypoints.shape:
                continue

            first_root = _body_root(first.keypoints, first.box)
            second_root = _body_root(second.keypoints, second.box)
            scale = max(
                (_body_scale(first.keypoints, first.box)
                 + _body_scale(second.keypoints, second.box)) / 2,
                1,
            )
            for region in regions:
                indices = np.asarray(region)
                valid = (
                    (first.keypoints[indices, 2] >= POSE_KEYPOINT_CONF)
                    & (second.keypoints[indices, 2] >= POSE_KEYPOINT_CONF)
                )
                if np.count_nonzero(valid) < 2:
                    continue

                points = indices[valid]
                first_relative = (
                    first.keypoints[points, :2] - first_root
                ) / scale
                second_relative = (
                    second.keypoints[points, :2] - second_root
                ) / scale
                change = float(np.mean(np.linalg.norm(
                    second_relative - first_relative, axis=1
                )))
                if largest_change is None or change > largest_change:
                    largest_change = change

    return largest_change


def classify_movement(history: list[PoseSample]) -> str:
    """Classify a tracked person over a short, camera-compensated time window."""
    if len(history) < MOVEMENT_MIN_SAMPLES:
        return "indeterminate"

    start, current = history[0], history[-1]
    if current.timestamp - start.timestamp < MOVEMENT_MIN_DURATION_S:
        return "indeterminate"

    body_height = max(
        (start.box[3] - start.box[1] + current.box[3] - current.box[1]) / 2,
        1,
    )
    position_threshold = max(10.0, body_height * 0.1)
    raw_motion = _distance(current.root, start.root)
    adjusted_motion = _distance(current.position, start.position)
    camera_motion = _distance(current.camera_position, start.camera_position)
    camera_reliable = all(sample.camera_reliable for sample in history)
    pose_change = _pose_change(history)

    if (
        camera_reliable
        and raw_motion >= position_threshold
        and camera_motion >= max(position_threshold, CAMERA_MOTION_THRESHOLD_PX)
        and adjusted_motion < position_threshold * 0.75
    ):
        return "camera-induced"

    if not camera_reliable and raw_motion >= position_threshold:
        return (
            "postural"
            if pose_change is not None and pose_change >= POSE_CHANGE_THRESHOLD
            else "indeterminate"
        )

    if adjusted_motion >= position_threshold:
        return "locomotion"

    if pose_change is not None and pose_change >= POSE_CHANGE_THRESHOLD:
        return "postural"

    if (
        camera_reliable
        and start.depth is not None
        and current.depth is not None
        and start.depth > 0
    ):
        depth_change = abs(current.depth - start.depth) / start.depth
        scale_change = abs(
            (current.box[3] - current.box[1])
            / max(start.box[3] - start.box[1], 1)
            - 1
        )
        if depth_change >= 0.15 and scale_change >= 0.12:
            return "locomotion"

    return "stationary"


class MovementHysteresis:
    """Require a candidate movement state to persist before changing labels."""

    def __init__(self, hold_s=MOVEMENT_STATE_HOLD_S):
        self.hold_s = hold_s
        self.stable = "indeterminate"
        self.pending = None
        self.pending_since = None

    def update(self, candidate, timestamp):
        if candidate == self.stable:
            self.pending = None
            self.pending_since = None
            return self.stable

        if candidate != self.pending:
            self.pending = candidate
            self.pending_since = timestamp
            return self.stable

        if timestamp - self.pending_since >= self.hold_s:
            self.stable = candidate
            self.pending = None
            self.pending_since = None
        return self.stable


class PoseMovementTracker:
    """Track people, compensate global camera motion, and classify movement."""

    def __init__(
        self,
        path: str = POSE_MODEL_PATH,
        segmentation_path: str = SEGMENTATION_MODEL_PATH,
    ):
        print(f"Loading pose model from {path}...")
        self.model = YOLO(path)
        print(f"Loading person segmentation model from {segmentation_path}...")
        self.segmentation_model = YOLO(segmentation_path)
        self.person_class_id = next(
            (
                int(class_id)
                for class_id, name in self.segmentation_model.names.items()
                if str(name).casefold() == "person"
            ),
            None,
        )
        if self.person_class_id is None:
            raise ValueError(
                f"No 'person' class found in {segmentation_path}."
            )
        self.last_ms = 0.0
        self.last_result = None
        self.previous_gray = None
        self.tracks = {}
        self.next_track_id = 1
        print("Pose model loaded.")

    def reset(self):
        self.last_result = None
        self.previous_gray = None
        self.tracks.clear()
        self.next_track_id = 1

    def warmup(self, shape=(240, 320, 3)):
        self.model.predict(
            np.zeros(shape, dtype=np.uint8),
            imgsz=DEFAULT_IMGSZ,
            device=DEVICE,
            quantize=QUANTIZE,
            verbose=False,
        )
        self.segmentation_model.predict(
            np.zeros(shape, dtype=np.uint8),
            imgsz=DEFAULT_IMGSZ,
            classes=[self.person_class_id],
            device=DEVICE,
            quantize=QUANTIZE,
            retina_masks=True,
            verbose=False,
        )

    def _camera_transform(self, gray):
        if self.previous_gray is None:
            return np.eye(2, 3, dtype=np.float32), False

        height, width = self.previous_gray.shape
        mask = np.full((height, width), 255, dtype=np.uint8)
        for track in self.tracks.values():
            x1, y1, x2, y2 = track["box"]
            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)

        points = cv2.goodFeaturesToTrack(
            self.previous_gray,
            maxCorners=160,
            qualityLevel=0.01,
            minDistance=8,
            mask=mask,
        )
        if points is None or len(points) < 6:
            return np.eye(2, 3, dtype=np.float32), False

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous_gray, gray, points, None
        )
        if next_points is None or status is None:
            return np.eye(2, 3, dtype=np.float32), False

        good = status.reshape(-1) == 1
        before = points.reshape(-1, 2)[good]
        after = next_points.reshape(-1, 2)[good]
        if len(before) < 6:
            return np.eye(2, 3, dtype=np.float32), False

        transform, inliers = cv2.estimateAffinePartial2D(
            before,
            after,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
        )
        if transform is None or inliers is None:
            return np.eye(2, 3, dtype=np.float32), False
        inlier_count = int(np.count_nonzero(inliers))
        if inlier_count < 4 or inlier_count / len(before) < 0.4:
            return np.eye(2, 3, dtype=np.float32), False
        return transform.astype(np.float32), True

    @staticmethod
    def _transform_point(transform, point):
        x, y = point
        mapped = transform @ np.array([x, y, 1.0], dtype=np.float32)
        return float(mapped[0]), float(mapped[1])

    @staticmethod
    def _center(box):
        return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    @staticmethod
    def _ground_point(keypoints, box):
        ankles = keypoints[[15, 16]]
        visible = ankles[:, 2] >= POSE_KEYPOINT_CONF
        if np.any(visible):
            point = np.mean(ankles[visible, :2], axis=0)
            return float(point[0]), float(point[1])
        return (float((box[0] + box[2]) / 2), float(box[3]))

    @staticmethod
    def _update_travel(track, ground_point, camera_reliable):
        if not camera_reliable:
            track["ground_filter"] = ground_point
            track["distance_anchor"] = ground_point
            track["trajectory"].clear()
            track["trajectory"].append(ground_point)
            return

        old_ground = track["ground_filter"]
        filtered_ground = (
            old_ground[0]
            + GROUND_POINT_SMOOTH_ALPHA * (ground_point[0] - old_ground[0]),
            old_ground[1]
            + GROUND_POINT_SMOOTH_ALPHA * (ground_point[1] - old_ground[1]),
        )
        anchor_distance = _distance(filtered_ground, track["distance_anchor"])
        if anchor_distance >= TRAVEL_NOISE_THRESHOLD_PX:
            track["travel_px"] += anchor_distance - TRAVEL_NOISE_THRESHOLD_PX
            track["distance_anchor"] = filtered_ground
            track["trajectory"].append(filtered_ground)
        track["ground_filter"] = filtered_ground

    def run(self, frame, depth_map=None) -> list[Detection]:
        t0 = time.perf_counter()
        result = self.model.predict(
            frame,
            imgsz=DEFAULT_IMGSZ,
            conf=POSE_CONF,
            classes=[0],
            device=DEVICE,
            quantize=QUANTIZE,
            verbose=False,
        )[0]
        self.last_result = result
        self.last_ms = (time.perf_counter() - t0) * 1000

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        transform, camera_reliable = self._camera_transform(gray)
        self.previous_gray = gray

        for track in self.tracks.values():
            old_center = track["predicted_center"]
            predicted_center = self._transform_point(transform, old_center)
            track["camera_position"] = (
                track["camera_position"][0] + predicted_center[0] - old_center[0],
                track["camera_position"][1] + predicted_center[1] - old_center[1],
            )
            track["predicted_center"] = predicted_center
            track["ground_filter"] = self._transform_point(
                transform, track["ground_filter"]
            )
            track["distance_anchor"] = self._transform_point(
                transform, track["distance_anchor"]
            )
            track["trajectory"] = deque(
                (
                    self._transform_point(transform, point)
                    for point in track["trajectory"]
                ),
                maxlen=TRAJECTORY_MAX_POINTS,
            )
            track["camera_reliable_since_seen"] &= camera_reliable
            track["missed"] += 1

        poses = []
        if result.boxes is not None and len(result.boxes) and result.keypoints is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            keypoints = result.keypoints.data.cpu().numpy()
            height, width = frame.shape[:2]
            for box, confidence, class_id, points in zip(
                boxes, confidences, classes, keypoints
            ):
                if class_id != 0:
                    continue
                x1 = int(np.clip(box[0], 0, width - 1))
                y1 = int(np.clip(box[1], 0, height - 1))
                x2 = int(np.clip(box[2], 0, width))
                y2 = int(np.clip(box[3], 0, height))
                if x2 <= x1 or y2 <= y1:
                    continue
                poses.append({
                    "box": (x1, y1, x2, y2),
                    "conf": float(confidence),
                    "keypoints": points.astype(np.float32),
                })

        segmentation_boxes = []
        segmentation_masks = []
        if POSE_USE_DEPTH and depth_map is not None and poses:
            segmentation_result = self.segmentation_model.predict(
                frame,
                imgsz=DEFAULT_IMGSZ,
                conf=POSE_CONF,
                classes=[self.person_class_id],
                device=DEVICE,
                quantize=QUANTIZE,
                retina_masks=True,
                verbose=False,
            )[0]
            if (
                segmentation_result.boxes is not None
                and segmentation_result.masks is not None
            ):
                boxes = segmentation_result.boxes.xyxy.cpu().numpy()
                class_ids = segmentation_result.boxes.cls.cpu().numpy().astype(int)
                masks = segmentation_result.masks.data.cpu().numpy()
                for seg_box, class_id, seg_mask in zip(boxes, class_ids, masks):
                    if class_id == self.person_class_id:
                        segmentation_boxes.append(tuple(seg_box.tolist()))
                        segmentation_masks.append(seg_mask.astype(bool))

        tracks = list(self.tracks.items())
        pairs = []
        for pose_index, pose in enumerate(poses):
            center = self._center(pose["box"])
            for track_index, (_, track) in enumerate(tracks):
                overlap = iou(pose["box"], track["box"])
                distance = _distance(center, track["predicted_center"])
                max_distance = max(
                    (pose["box"][3] - pose["box"][1]) * 0.75,
                    30.0,
                )
                if overlap >= 0.1 or distance <= max_distance:
                    score = overlap + 0.25 * max(0.0, 1 - distance / max_distance)
                    pairs.append((score, pose_index, track_index))
        pairs.sort(reverse=True)

        matches = {}
        used_tracks = set()
        for _, pose_index, track_index in pairs:
            if pose_index in matches or track_index in used_tracks:
                continue
            matches[pose_index] = tracks[track_index][0]
            used_tracks.add(track_index)

        now = time.perf_counter()
        detections = []
        for pose_index, pose in enumerate(poses):
            box = pose["box"]
            center = self._center(box)
            root = _body_root(pose["keypoints"], box)
            ground_point = self._ground_point(pose["keypoints"], box)
            depth = None
            if POSE_USE_DEPTH and depth_map is not None:
                person_mask = _matching_person_mask(
                    box, segmentation_boxes, segmentation_masks
                )
                if person_mask is not None:
                    depth = DepthEstimator.depth_in_mask(depth_map, person_mask)

            if pose_index in matches:
                track_id = matches[pose_index]
                track = self.tracks[track_id]
                previous = track["history"][-1]
                predicted_root = self._transform_point(transform, previous.root)
                corrected = (
                    root[0] - predicted_root[0],
                    root[1] - predicted_root[1],
                )
                position = (
                    previous.position[0] + corrected[0],
                    previous.position[1] + corrected[1],
                )
                if depth is not None:
                    depth = (
                        depth
                        if track["depth"] is None
                        else 0.2 * depth + 0.8 * track["depth"]
                    )
                    track["depth"] = depth
                sample = PoseSample(
                    timestamp=now,
                    root=root,
                    position=position,
                    camera_position=track["camera_position"],
                    box=box,
                    keypoints=pose["keypoints"],
                    depth=depth,
                    camera_reliable=track["camera_reliable_since_seen"],
                )
                track["history"].append(sample)
                while (
                    len(track["history"]) > 2
                    and now - track["history"][0].timestamp > MOVEMENT_WINDOW_S
                ):
                    track["history"].popleft()
                movement = classify_movement(list(track["history"]))
                movement = track["movement_filter"].update(movement, now)

                self._update_travel(track, ground_point, camera_reliable)

                track["box"] = box
                track["display_box"] = smooth_box(
                    track["display_box"], box, BOX_SMOOTH_ALPHA
                )
                track["predicted_center"] = center
                track["missed"] = 0
                track["camera_reliable_since_seen"] = True
                display_box = track["display_box"]
            else:
                track_id = self.next_track_id
                self.next_track_id += 1
                sample = PoseSample(
                    timestamp=now,
                    root=root,
                    position=(0.0, 0.0),
                    camera_position=(0.0, 0.0),
                    box=box,
                    keypoints=pose["keypoints"],
                    depth=depth,
                    camera_reliable=True,
                )
                self.tracks[track_id] = {
                    "box": box,
                    "display_box": box,
                    "predicted_center": center,
                    "camera_position": (0.0, 0.0),
                    "camera_reliable_since_seen": True,
                    "history": deque([sample], maxlen=32),
                    "missed": 0,
                    "depth": depth,
                    "ground_filter": ground_point,
                    "distance_anchor": ground_point,
                    "travel_px": 0.0,
                    "trajectory": deque(
                        [ground_point], maxlen=TRAJECTORY_MAX_POINTS
                    ),
                    "movement_filter": MovementHysteresis(),
                }
                movement = "indeterminate"
                display_box = box

            detections.append(
                Detection(
                    box=display_box,
                    label="person",
                    class_id=0,
                    conf=pose["conf"],
                    model_name="pose",
                    track_id=track_id,
                    movement=movement,
                    keypoints=pose["keypoints"],
                    depth=depth,
                    travel_px=self.tracks[track_id]["travel_px"],
                    trajectory=list(self.tracks[track_id]["trajectory"]),
                )
            )

        self.tracks = {
            track_id: track
            for track_id, track in self.tracks.items()
            if track["missed"] <= 10
        }
        return detections
