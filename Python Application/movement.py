import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    BOX_SMOOTH_ALPHA,
    CAMERA_FLOW_SCALE,
    CAMERA_MOTION_THRESHOLD_PX,
    DEPTH_PERCENTILE,
    DEVICE,
    GROUND_POINT_SMOOTH_ALPHA,
    MOVEMENT_STATE_HOLD_S,
    MOVEMENT_MIN_DURATION_S,
    MOVEMENT_MIN_SAMPLES,
    MOVEMENT_WINDOW_S,
    POSE_CONF,
    POSE_DEPTH_SOURCE,
    POSE_IMGSZ,
    POSE_KEYPOINT_CONF,
    POSE_MODEL_PATH,
    SEGMENTATION_IMGSZ,
    SEGMENTATION_MODEL_PATH,
    POSE_CHANGE_THRESHOLD,
    POSE_USE_DEPTH,
    QUANTIZE,
    TRACK_CONFIRM_HITS,
    TRACK_CREATE_CONF,
    TRACK_GATE_BASE,
    TRACK_GATE_MIN_PX,
    TRACK_GATE_SPEED,
    TRACK_MAX_MISSED,
    TRACK_MAX_MISSED_S,
    TRACK_MAX_SIZE_RATIO,
    TRACK_STALE_S,
    TRAJECTORY_GAP_S,
    TRAJECTORY_MAX_AGE_S,
    TRAJECTORY_MAX_POINTS,
    TRAJECTORY_STEP_BASE,
    TRAJECTORY_STEP_SPEED,
    TRAVEL_NOISE_THRESHOLD_PX,
    WARMUP_SHAPE,
)
from models import (
    POSE_TASKS,
    SEGMENTATION_TASKS,
    DepthEstimator,
    DepthFilter,
    Detection,
    adaptive_smooth_box,
    iou,
    keep_visible,
    load_model,
)

# A track whose last box touched the left or right frame edge (within this
# many pixels) most likely walked out of view when it disappears, so it is
# dropped after EDGE_MAX_MISSED frames instead of waiting for someone else to
# step into its place.
EDGE_MARGIN_PX = 8
EDGE_MAX_MISSED = 2


@dataclass
class PoseSample:
    """
    One observation of a tracked person, used to classify movement.

    Parameters:
        timestamp (float): time.perf_counter() value of the observation.
        root (tuple[float, float]): Body root (hip or shoulder centre) in
            frame pixels.
        position (tuple[float, float]): Accumulated camera-compensated position.
        camera_position (tuple[float, float]): Accumulated image motion caused
            by the camera at the person's location.
        box (tuple[int, int, int, int]): Pose box as (x1, y1, x2, y2).
        keypoints (np.ndarray): Keypoints as rows of (x, y, conf).
        depth (float | None): Smoothed distance in metres, if known.
        camera_reliable (bool): Whether camera motion was estimated reliably
            since the person was last seen.
    """
    timestamp: float
    root: tuple[float, float]
    position: tuple[float, float]
    camera_position: tuple[float, float]
    box: tuple[int, int, int, int]
    keypoints: np.ndarray
    depth: float | None
    camera_reliable: bool


def _distance(a, b):
    """
    Computes the Euclidean distance between two points.

    Parameters:
        a (tuple[float, float]): First point as (x, y).
        b (tuple[float, float]): Second point as (x, y).

    Returns:
        float: Distance in pixels.
    """
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _matching_person_mask(box, segmentation_boxes, segmentation_masks):
    """
    Finds the segmentation mask that belongs to a pose box.

    Parameters:
        box (tuple): Pose box as (x1, y1, x2, y2).
        segmentation_boxes (list[tuple]): Boxes of the segmented people.
        segmentation_masks (list[np.ndarray]): Masks in the same order as
            segmentation_boxes.

    Returns:
        np.ndarray | None: The mask whose box overlaps most, or None if there
            are no masks or the best overlap is below 0.1.

    Raises:
        ValueError: If the box and mask lists have different lengths.
    """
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
    """
    Finds a stable reference point on the body.

    Uses the hip centre when a hip is visible, then the shoulder centre, and
    falls back to the box centre.

    Parameters:
        keypoints (np.ndarray): Keypoints as rows of (x, y, conf).
        box (tuple): Pose box as (x1, y1, x2, y2).

    Returns:
        tuple[float, float]: The root point in frame pixels.
    """
    visible = keypoints[:, 2] >= POSE_KEYPOINT_CONF
    for indices in ((11, 12), (5, 6)):
        valid = [index for index in indices if visible[index]]
        if valid:
            point = np.mean(keypoints[valid, :2], axis=0)
            return float(point[0]), float(point[1])
    return (float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2))


def _body_scale(keypoints, box):
    """
    Estimates the person's size, used to normalise keypoint movement.

    Uses the shoulder-to-hip distance when both are visible, otherwise 35 %
    of the box height.

    Parameters:
        keypoints (np.ndarray): Keypoints as rows of (x, y, conf).
        box (tuple): Pose box as (x1, y1, x2, y2).

    Returns:
        float: Body scale in pixels (at least 1).
    """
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


_POSE_REGIONS = (
    (0, 1, 2, 3, 4),
    (5, 7, 9),
    (6, 8, 10),
    (11, 13, 15),
    (12, 14, 16),
)
_POSE_REGION_INDICES = tuple(np.asarray(region) for region in _POSE_REGIONS)
_MIN_POSE_KEYPOINTS = max(max(region) for region in _POSE_REGIONS) + 1


def _pose_change(history: list[PoseSample]) -> float | None:
    """
    Measures how much a person's pose changed within a history window.

    Every pair of samples in the window is compared, so oscillating motion
    (such as a head turning left and back) is detected even when the first
    and last samples match. Keypoints are taken relative to the body root and
    divided by the body scale, so walking alone does not count as a pose
    change. Pairs are evaluated with array operations, and samples whose
    keypoint arrays differ in shape are never compared.

    Parameters:
        history (list[PoseSample]): Samples of one person, oldest first.

    Returns:
        float | None: Largest mean normalised keypoint change of any body
            region between any two samples, or None if no region was visible
            in both samples of any pair.
    """
    groups: dict[tuple, list[PoseSample]] = {}
    for sample in history:
        groups.setdefault(np.shape(sample.keypoints), []).append(sample)

    largest_change = None
    for shape, samples in groups.items():
        if len(samples) < 2 or len(shape) != 2 or shape[0] < _MIN_POSE_KEYPOINTS:
            continue
        change = _pose_change_same_shape(samples)
        if change is not None and (largest_change is None or change > largest_change):
            largest_change = change
    return largest_change


def _pose_change_same_shape(samples: list[PoseSample]) -> float | None:
    """
    Computes _pose_change() for samples whose keypoint arrays share a shape.

    Parameters:
        samples (list[PoseSample]): At least two samples with equally shaped
            keypoint arrays.

    Returns:
        float | None: Largest normalised regional change across all pairs, or
            None if no region was observable in any pair.
    """
    keypoints = np.stack([np.asarray(s.keypoints) for s in samples])
    roots = np.array(
        [_body_root(s.keypoints, s.box) for s in samples], dtype=np.float64
    )
    scales = np.array(
        [_body_scale(s.keypoints, s.box) for s in samples], dtype=np.float64
    )
    relative = keypoints[:, :, :2].astype(np.float64) - roots[:, None, :]
    visible = keypoints[:, :, 2] >= POSE_KEYPOINT_CONF

    first, second = np.triu_indices(len(samples), k=1)
    pair_scale = np.maximum((scales[first] + scales[second]) / 2, 1)
    distances = np.linalg.norm(
        (relative[second] - relative[first]) / pair_scale[:, None, None],
        axis=2,
    )
    both_visible = visible[first] & visible[second]

    largest_change = None
    for indices in _POSE_REGION_INDICES:
        valid = both_visible[:, indices]
        counts = valid.sum(axis=1)
        observable = counts >= 2
        if not np.any(observable):
            continue
        sums = np.where(valid, distances[:, indices], 0.0).sum(axis=1)
        change = float(np.max(sums[observable] / counts[observable]))
        if largest_change is None or change > largest_change:
            largest_change = change
    return largest_change


_IDENTITY = np.eye(2, 3, dtype=np.float32)


def _transform_points(transform, points):
    """
    Applies a 2x3 affine transform to many points at once.

    Parameters:
        transform (np.ndarray): 2x3 affine matrix.
        points (Iterable[tuple[float, float]]): Points as (x, y).

    Returns:
        list[tuple[float, float]]: The transformed points, in the same order.
    """
    array = np.asarray(list(points), dtype=np.float64).reshape(-1, 2)
    if not len(array):
        return []
    mapped = array @ np.asarray(transform, dtype=np.float64)[:, :2].T
    mapped += np.asarray(transform, dtype=np.float64)[:, 2]
    return [(float(x), float(y)) for x, y in mapped]


def _prepare_flow_gray(gray, scale=None):
    """
    Downscales a grayscale frame for camera-motion estimation.

    Parameters:
        gray (np.ndarray): Full-resolution grayscale frame.
        scale (float | None): Scale factor; None uses CAMERA_FLOW_SCALE.

    Returns:
        np.ndarray: The downscaled frame, or the input itself if scale is 1 or
            more.
    """
    scale = _flow_scale() if scale is None else scale
    if scale >= 1:
        return gray
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _flow_scale():
    """
    Returns the resolution scale used for camera-motion estimation.

    Returns:
        float: CAMERA_FLOW_SCALE if it is between 0 and 1, otherwise 1.0.
    """
    return CAMERA_FLOW_SCALE if 0 < CAMERA_FLOW_SCALE < 1 else 1.0


def classify_movement(history: list[PoseSample]) -> str:
    """
    Classifies how a tracked person moved over a short time window.

    Positions are camera-compensated, so image motion caused by the camera
    panning is not mistaken for walking.

    Parameters:
        history (list[PoseSample]): Samples of one person, oldest first.

    Returns:
        str: One of "locomotion", "postural", "camera-induced", "stationary"
            or "indeterminate" (not enough samples, time or reliable evidence).
    """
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
    """
    Stops movement labels from flickering.

    A new label only replaces the current one after it has been proposed
    continuously for a minimum time.
    """

    def __init__(self, hold_s=MOVEMENT_STATE_HOLD_S):
        """
        Creates a filter whose initial label is "indeterminate".

        Parameters:
            hold_s (float): Seconds a new label must persist before it is shown.
        """
        self.hold_s = hold_s
        self.stable = "indeterminate"
        self.pending = None
        self.pending_since = None

    def update(self, candidate, timestamp):
        """
        Feeds in the latest raw label and returns the label to display.

        Parameters:
            candidate (str): Raw label from classify_movement().
            timestamp (float): time.perf_counter() value of the observation.

        Returns:
            str: The stable label.
        """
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
    """
    Tracks people across frames and classifies their movement.

    Runs the pose model, compensates for camera motion with sparse optical
    flow, matches people to tracks, estimates each person's distance, and
    records their travel and trajectory.
    """

    def __init__(
        self,
        path: str = POSE_MODEL_PATH,
        segmentation_path: str = SEGMENTATION_MODEL_PATH,
        depth_source: str | None = None,
    ):
        """
        Loads the pose model, and the segmentation model if it is needed.

        Parameters:
            path (str): Path to the pose model weights.
            segmentation_path (str): Path to the segmentation model weights; only
                loaded when depth_source is "segmentation".
            depth_source (str | None): "keypoints" to sample depth at the torso
                keypoints, "segmentation" to use person masks, or None to use
                POSE_DEPTH_SOURCE.

        Raises:
            ValueError: If depth_source is unknown, or the segmentation model has
                no "person" class.
        """
        self.depth_source = depth_source or POSE_DEPTH_SOURCE
        if self.depth_source not in {"keypoints", "segmentation"}:
            raise ValueError(f"Unknown POSE_DEPTH_SOURCE {self.depth_source!r}.")
        print(f"Loading pose model from {path}...")
        self.path = path
        self.segmentation_path = segmentation_path
        self.model = load_model(path, "pose model", POSE_TASKS, loader=YOLO)
        self.segmentation_model = None
        self.person_class_id = None
        if self.depth_source == "segmentation":
            print(
                f"Loading person segmentation model from {segmentation_path}..."
            )
            self.segmentation_model = load_model(
                segmentation_path,
                "person segmentation model",
                SEGMENTATION_TASKS,
                loader=YOLO,
            )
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
        self.last_seg_ms = 0.0
        self.last_track_ms = 0.0
        self.last_result = None
        self.previous_gray = None
        self.tracks = {}
        self.next_track_id = 1
        self._last_depth_map = None
        print("Pose model loaded.")

    def reset(self):
        """
        Clears all tracks and the previous frame, e.g. when a new stream starts.

        Returns:
            None
        """
        self.last_result = None
        self.previous_gray = None
        self.tracks.clear()
        self.next_track_id = 1
        self._last_depth_map = None

    def warmup(self, shape=WARMUP_SHAPE):
        """
        Runs each loaded model once on a blank image so the first real frame is not slow.

        Parameters:
            shape (tuple): Shape of the blank image as (height, width, channels).

        Returns:
            None
        """
        self.model.predict(
            np.zeros(shape, dtype=np.uint8),
            imgsz=POSE_IMGSZ,
            device=DEVICE,
            quantize=QUANTIZE,
            verbose=False,
        )
        if self.segmentation_model is None:
            return
        self.segmentation_model.predict(
            np.zeros(shape, dtype=np.uint8),
            imgsz=SEGMENTATION_IMGSZ,
            classes=[self.person_class_id],
            device=DEVICE,
            quantize=QUANTIZE,
            retina_masks=True,
            verbose=False,
        )

    def _camera_transform(self, gray):
        """
        Estimates global camera motion between the previous frame and this one.

        Corners are tracked outside the people's boxes with Lucas-Kanade optical
        flow, and a similarity transform is fitted with RANSAC. Both frames are
        the downscaled frames from _prepare_flow_gray(); the returned transform
        is expressed in full-frame pixels.

        Parameters:
            gray (np.ndarray): Downscaled grayscale version of the current frame.

        Returns:
            tuple: (transform, reliable), where transform is a 2x3 float32 affine
                matrix (identity when unreliable) and reliable is a bool.
        """
        if self.previous_gray is None:
            return np.eye(2, 3, dtype=np.float32), False

        scale = _flow_scale()
        height, width = self.previous_gray.shape
        mask = np.full((height, width), 255, dtype=np.uint8)
        for track in self.tracks.values():
            x1, y1, x2, y2 = (int(round(v * scale)) for v in track["box"])
            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)

        points = cv2.goodFeaturesToTrack(
            self.previous_gray,
            maxCorners=160,
            qualityLevel=0.01,
            minDistance=max(1.0, 8 * scale),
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
            ransacReprojThreshold=3.0 * scale,
        )
        if transform is None or inliers is None:
            return np.eye(2, 3, dtype=np.float32), False
        inlier_count = int(np.count_nonzero(inliers))
        if inlier_count < 4 or inlier_count / len(before) < 0.4:
            return np.eye(2, 3, dtype=np.float32), False
        transform = np.asarray(transform, dtype=np.float32).copy()
        # Rotation/scale terms are resolution independent; translation
        # scales back up to full-frame pixels.
        transform[:, 2] /= scale
        return transform, True

    @staticmethod
    def _transform_point(transform, point):
        """
        Applies a 2x3 affine transform to a point.

        Parameters:
            transform (np.ndarray): 2x3 affine matrix.
            point (tuple[float, float]): Point as (x, y).

        Returns:
            tuple[float, float]: The transformed point.
        """
        x, y = point
        mapped = transform @ np.array([x, y, 1.0], dtype=np.float32)
        return float(mapped[0]), float(mapped[1])

    @staticmethod
    def _center(box):
        """
        Returns the centre of a box.

        Parameters:
            box (tuple): Box as (x1, y1, x2, y2).

        Returns:
            tuple[float, float]: Centre as (x, y).
        """
        return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    @staticmethod
    def _ground_point(keypoints, box):
        """
        Finds where the person touches the ground.

        Uses the mean of the visible ankles, falling back to the middle of the
        box's bottom edge.

        Parameters:
            keypoints (np.ndarray): Keypoints as rows of (x, y, conf).
            box (tuple): Pose box as (x1, y1, x2, y2).

        Returns:
            tuple[float, float]: Ground point in frame pixels.
        """
        ankles = keypoints[[15, 16]]
        visible = ankles[:, 2] >= POSE_KEYPOINT_CONF
        if np.any(visible):
            point = np.mean(ankles[visible, :2], axis=0)
            return float(point[0]), float(point[1])
        return (float((box[0] + box[2]) / 2), float(box[3]))

    @staticmethod
    def _update_travel(track, ground_point, camera_reliable, now=None, body_height=None):
        """
        Updates a track's travelled distance and trajectory with a new ground point.

        The ground point is smoothed and movement below the noise threshold is
        ignored. When camera motion is unreliable the trajectory restarts at the
        new point and no travel is added.

        When ``now`` and ``body_height`` are given, an observation that follows
        a gap longer than TRAJECTORY_GAP_S, or that is further from the last
        point than a person could plausibly move in that time, starts a new
        trail segment at the observed point: no connecting line, no smoothed
        "glide" between the two positions, and no travel is counted for it.

        Parameters:
            track (dict): The track to update in place.
            ground_point (tuple[float, float]): Current ground point.
            camera_reliable (bool): Whether camera motion was estimated reliably.
            now (float | None): Time of the observation.
            body_height (float | None): Person's box height in pixels, used to
                scale the plausible step size.

        Returns:
            None
        """
        if not camera_reliable:
            track["ground_filter"] = ground_point
            track["distance_anchor"] = ground_point
            track["trajectory"].clear()
            if track.get("trajectory_meta") is not None:
                track["trajectory_meta"].clear()
            PoseMovementTracker._append_trail(track, ground_point, now, new_segment=True)
            track["trail_time"] = now
            return

        last_time = track.get("trail_time")
        if now is not None and body_height and last_time is not None:
            gap = max(0.0, now - last_time)
            max_step = body_height * (
                TRAJECTORY_STEP_BASE + TRAJECTORY_STEP_SPEED * gap
            )
            if (
                gap > TRAJECTORY_GAP_S
                or _distance(ground_point, track["ground_filter"]) > max_step
            ):
                track["ground_filter"] = ground_point
                track["distance_anchor"] = ground_point
                PoseMovementTracker._append_trail(
                    track, ground_point, now, new_segment=True
                )
                track["trail_time"] = now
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
            PoseMovementTracker._append_trail(track, filtered_ground, now)
        track["ground_filter"] = filtered_ground
        track["trail_time"] = now

    @staticmethod
    def _append_trail(track, point, now, new_segment=False):
        """
        Appends a point to a track's trajectory and its timing metadata.

        Parameters:
            track (dict): The track to update in place.
            point (tuple[float, float]): Ground point to append.
            now (float | None): Time of the observation.
            new_segment (bool): Start a new trail segment at this point.

        Returns:
            None
        """
        track["trajectory"].append(point)
        meta = track.get("trajectory_meta")
        if meta is None:
            return
        if new_segment or not meta:
            track["trajectory_segment"] = track.get("trajectory_segment", 0) + 1
        meta.append((now, track.get("trajectory_segment", 0)))

    @staticmethod
    def _expire_trail(track, now):
        """
        Drops trajectory points older than TRAJECTORY_MAX_AGE_S.

        Parameters:
            track (dict): The track to update in place.
            now (float): Current time.

        Returns:
            None
        """
        meta = track.get("trajectory_meta")
        if not meta:
            return
        while meta and meta[0][0] is not None and now - meta[0][0] > TRAJECTORY_MAX_AGE_S:
            meta.popleft()
            track["trajectory"].popleft()

    @staticmethod
    def _trail_for_display(track):
        """
        Returns a confirmed track's trajectory and its segment breaks.

        Parameters:
            track (dict): The track.

        Returns:
            tuple: (points, breaks). points is a list of (x, y) or None if
                the track is not yet confirmed; breaks lists the indices where
                a new segment starts.
        """
        if track.get("hits", TRACK_CONFIRM_HITS) < TRACK_CONFIRM_HITS:
            return None, None
        points = list(track["trajectory"])
        meta = list(track.get("trajectory_meta") or [])
        breaks = [
            index for index in range(1, len(meta))
            if meta[index][1] != meta[index - 1][1]
        ]
        return points, breaks

    @staticmethod
    def _association_score(pose, track, now):
        """
        Scores how plausibly a detected pose continues an existing track.

        A pose is only eligible if its box height is within
        TRACK_MAX_SIZE_RATIO of the track's, and its body root is within a
        gate that grows with how long the track has been unseen:
        body_height * (TRACK_GATE_BASE + TRACK_GATE_SPEED * seconds unseen).
        The body root (hips or shoulders) is used rather than the box centre
        because outstretched arms and partial occlusion move the box centre.

        Recently seen tracks score higher than tracks that have been missing.

        Parameters:
            pose (dict): Detected pose with "box" and "root".
            track (dict): Existing track.
            now (float): Current time.

        Returns:
            float | None: Higher is better; None if the pairing is implausible.
        """
        height = max(pose["box"][3] - pose["box"][1], 1)
        track_height = max(track["box"][3] - track["box"][1], 1)
        if max(height, track_height) / min(height, track_height) > TRACK_MAX_SIZE_RATIO:
            return None
        unseen = max(0.0, now - track.get("last_seen", now))
        gate = max(
            TRACK_GATE_MIN_PX,
            track_height * (TRACK_GATE_BASE + TRACK_GATE_SPEED * unseen),
        )
        distance = _distance(pose["root"], track.get("root", track["predicted_center"]))
        if distance > gate:
            return None
        # A track that has not been seen for a while has an uncertain position
        # (it is frozen where the person disappeared), so it ranks below a
        # track seen in the previous frame. Otherwise a person walking past
        # the spot where someone else was hidden would "steal" that track.
        staleness = min(1.0, unseen / TRACK_STALE_S) if TRACK_STALE_S > 0 else 0.0
        return iou(pose["box"], track["box"]) + 0.5 * (1 - distance / gate) - 0.5 * staleness

    @staticmethod
    def _expired(track, now):
        """
        Decides whether a track should be deleted.

        Unconfirmed tracks are deleted as soon as they are missed (single-frame
        false positives never linger). Tracks that were last seen at the left
        or right frame edge are deleted after EDGE_MAX_MISSED frames, because
        the person most likely walked out of view. Other tracks survive
        TRACK_MAX_MISSED frames, but no longer than TRACK_MAX_MISSED_S.

        Parameters:
            track (dict): The track.
            now (float): Current time.

        Returns:
            bool: True if the track should be removed.
        """
        missed = track["missed"]
        if not missed:
            return False
        if track.get("hits", TRACK_CONFIRM_HITS) < TRACK_CONFIRM_HITS:
            return True
        limit = EDGE_MAX_MISSED if track.get("at_edge") else TRACK_MAX_MISSED
        last_seen = track.get("last_seen")
        too_old = last_seen is not None and now - last_seen > TRACK_MAX_MISSED_S
        return missed > limit or too_old

    def run(self, frame, depth_map=None) -> list[Detection]:
        """
        Detects, tracks and classifies the people in a frame.

        Parameters:
            frame (np.ndarray): BGR image.
            depth_map (np.ndarray | None): Depth map for distance estimates, or
                None to skip them.

        Returns:
            list[Detection]: One person detection per pose, with track ID,
                movement label, depth, travel and trajectory filled in.
        """
        t0 = time.perf_counter()
        result = self.model.predict(
            frame,
            imgsz=POSE_IMGSZ,
            conf=POSE_CONF,
            classes=[0],
            device=DEVICE,
            quantize=QUANTIZE,
            verbose=False,
        )[0]
        self.last_result = result
        self.last_ms = (time.perf_counter() - t0) * 1000
        track_started = time.perf_counter()
        now = track_started
        seg_ms = 0.0
        depth_is_new = depth_map is not None and depth_map is not self._last_depth_map
        if depth_map is not None:
            self._last_depth_map = depth_map

        gray = _prepare_flow_gray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        transform, camera_reliable = self._camera_transform(gray)
        self.previous_gray = gray

        # The transform is exactly the identity whenever camera motion could
        # not be estimated; stored points then need no update.
        identity = np.array_equal(transform, _IDENTITY)
        for track in self.tracks.values():
            old_center = track["predicted_center"]
            predicted_center = self._transform_point(transform, old_center)
            track["camera_position"] = (
                track["camera_position"][0] + predicted_center[0] - old_center[0],
                track["camera_position"][1] + predicted_center[1] - old_center[1],
            )
            track["predicted_center"] = predicted_center
            if "root" in track:
                track["root"] = self._transform_point(transform, track["root"])
            track["ground_filter"] = self._transform_point(
                transform, track["ground_filter"]
            )
            track["distance_anchor"] = self._transform_point(
                transform, track["distance_anchor"]
            )
            if not identity and track["trajectory"]:
                track["trajectory"] = deque(
                    _transform_points(transform, track["trajectory"]),
                    maxlen=TRAJECTORY_MAX_POINTS,
                )
            self._expire_trail(track, now)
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
        if (
            POSE_USE_DEPTH
            and depth_map is not None
            and poses
            and self.segmentation_model is not None
        ):
            seg_started = time.perf_counter()
            segmentation_result = self.segmentation_model.predict(
                frame,
                imgsz=SEGMENTATION_IMGSZ,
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
            seg_ms = (time.perf_counter() - seg_started) * 1000

        for pose in poses:
            pose["root"] = _body_root(pose["keypoints"], pose["box"])

        # Confidence-aware association: confident poses are matched first;
        # weaker poses (POSE_CONF..TRACK_CREATE_CONF) may then only continue
        # remaining tracks and never start new ones, so a single low-quality
        # detection cannot create a ghost track.
        tracks = list(self.tracks.items())
        matches = {}
        used_tracks = set()
        confident = [i for i, pose in enumerate(poses) if pose["conf"] >= TRACK_CREATE_CONF]
        weak = [i for i, pose in enumerate(poses) if pose["conf"] < TRACK_CREATE_CONF]
        for group in (confident, weak):
            pairs = []
            for pose_index in group:
                for track_index, (_, track) in enumerate(tracks):
                    if track_index in used_tracks:
                        continue
                    score = self._association_score(poses[pose_index], track, now)
                    if score is not None:
                        pairs.append((score, pose_index, track_index))
            pairs.sort(reverse=True)
            for _, pose_index, track_index in pairs:
                if pose_index in matches or track_index in used_tracks:
                    continue
                matches[pose_index] = tracks[track_index][0]
                used_tracks.add(track_index)

        detections = []
        frame_width = frame.shape[1]
        for pose_index, pose in enumerate(poses):
            box = pose["box"]
            center = self._center(box)
            root = pose["root"]
            ground_point = self._ground_point(pose["keypoints"], box)
            if pose_index not in matches and pose["conf"] < TRACK_CREATE_CONF:
                # Too weak to start a track: report it (for duplicate-box
                # suppression) but never show it.
                detections.append(Detection(
                    box=box, label="person", class_id=0, conf=pose["conf"],
                    keypoints=pose["keypoints"], visible=False,
                ))
                continue
            at_edge = box[0] <= EDGE_MARGIN_PX or box[2] >= frame_width - EDGE_MARGIN_PX
            depth = None
            if POSE_USE_DEPTH and depth_map is not None:
                depth = self._person_depth(
                    depth_map,
                    frame.shape,
                    box,
                    pose["keypoints"],
                    segmentation_boxes,
                    segmentation_masks,
                )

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
                # Distance is filtered over time and only updated when the
                # depth map is new, so the label settles equally fast at any
                # inference rate and isolated outliers are rejected.
                depth_filter = track.setdefault("depth_filter", DepthFilter())
                if depth is not None and depth_is_new:
                    depth_filter.update(depth, now)
                if depth is not None:
                    depth = depth_filter.value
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

                self._update_travel(
                    track, ground_point, camera_reliable,
                    now=now, body_height=box[3] - box[1],
                )

                track["box"] = box
                track["display_box"] = adaptive_smooth_box(
                    track["display_box"], box, BOX_SMOOTH_ALPHA
                )
                track["predicted_center"] = center
                track["root"] = root
                track["missed"] = 0
                track["hits"] = track.get("hits", 0) + 1
                track["last_seen"] = now
                track["at_edge"] = at_edge
                track["visible"] = keep_visible(pose["conf"], track.get("visible"))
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
                depth_filter = DepthFilter()
                if depth is not None:
                    depth = depth_filter.update(depth, now)
                    sample.depth = depth
                self.tracks[track_id] = {
                    "box": box,
                    "display_box": box,
                    "predicted_center": center,
                    "root": root,
                    "hits": 1,
                    "last_seen": now,
                    "at_edge": at_edge,
                    "visible": keep_visible(pose["conf"], False),
                    "depth_filter": depth_filter,
                    "trail_time": now,
                    "trajectory_meta": deque(
                        [(now, 1)], maxlen=TRAJECTORY_MAX_POINTS
                    ),
                    "trajectory_segment": 1,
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

            trajectory, breaks = self._trail_for_display(self.tracks[track_id])
            detections.append(
                Detection(
                    box=display_box,
                    label="person",
                    class_id=0,
                    conf=pose["conf"],
                    track_id=track_id,
                    movement=movement,
                    keypoints=pose["keypoints"],
                    depth=depth,
                    travel_px=self.tracks[track_id]["travel_px"],
                    trajectory=trajectory,
                    trajectory_breaks=breaks,
                    visible=self.tracks[track_id]["visible"],
                )
            )

        self.tracks = {
            track_id: track
            for track_id, track in self.tracks.items()
            if not self._expired(track, now)
        }
        self.last_seg_ms = seg_ms
        self.last_track_ms = max(
            0.0, (time.perf_counter() - track_started) * 1000 - seg_ms
        )
        return detections

    def _person_depth(
        self,
        depth_map,
        frame_shape,
        box,
        keypoints,
        segmentation_boxes=(),
        segmentation_masks=(),
    ):
        """
        Estimates one person's distance from the depth map.

        In keypoints mode the median of small depth patches at the shoulders and
        hips is used, falling back to the box percentile estimate when too few
        of those keypoints are confident. In segmentation mode the median depth
        under the matched person mask is used.

        Parameters:
            depth_map (np.ndarray): 2-D depth map.
            frame_shape (tuple): Shape of the frame.
            box (tuple): Pose box as (x1, y1, x2, y2).
            keypoints (np.ndarray): The person's keypoints as rows of (x, y, conf).
            segmentation_boxes (sequence): Person boxes from the segmentation model
                (segmentation mode only).
            segmentation_masks (sequence): Masks matching segmentation_boxes
                (segmentation mode only).

        Returns:
            float | None: Distance in metres, or None if it cannot be estimated.
        """
        if self.depth_source == "segmentation":
            person_mask = _matching_person_mask(
                box, list(segmentation_boxes), list(segmentation_masks)
            )
            if person_mask is None:
                return None
            return DepthEstimator.depth_in_mask(depth_map, person_mask)

        depth = DepthEstimator.depth_at_keypoints(depth_map, keypoints, frame_shape)
        if depth is None:
            depth = DepthEstimator.depth_in_box(
                depth_map, box, frame_shape, DEPTH_PERCENTILE
            )
        return depth
