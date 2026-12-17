import hashlib
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from config import (
    APP_DIR,
    BOX_SMOOTH_FAST_ALPHA,
    BOX_SMOOTH_SNAP_RATIO,
    DEPTH_IMGSZ,
    DEPTH_OUTLIER_CONFIRM,
    DEPTH_OUTLIER_RATIO,
    DEPTH_SMOOTH_TAU_S,
    DETECTION_BOX_SMOOTH_ALPHA,
    DISPLAY_CONF_THRESHOLD,
    DISPLAY_KEEP_CONF,
    DEVICE,
    KEYPOINT_DEPTH_MIN_POINTS,
    KEYPOINT_DEPTH_RADIUS,
    POSE_DEPTH_KEYPOINTS,
    POSE_KEYPOINT_CONF,
    QUANTIZE,
    WARMUP_SHAPE,
    ModelConfig,
)

DETECTOR_TASKS = frozenset({"detect", "segment"})
DEPTH_TASKS = frozenset({"depth"})
POSE_TASKS = frozenset({"pose"})
SEGMENTATION_TASKS = frozenset({"segment"})


@dataclass
class Detection:
    """
    One detected object or person, ready to be drawn.

    Parameters:
        box (tuple): Bounding box as (x1, y1, x2, y2) in frame pixels.
        label (str): Class name shown on the box.
        class_id (int): Model class ID.
        conf (float): Detection confidence between 0 and 1.
        show_conf (bool): Whether the confidence is shown in the label.
        depth (float | None): Estimated distance in metres, if known.
        track_id (int | None): Person track ID; None for non-person objects.
        movement (str | None): Movement class of a tracked person.
        keypoints (np.ndarray | None): Pose keypoints as rows of (x, y, conf).
        travel_px (float | None): Accumulated ground-plane travel in pixels.
        trajectory (list[tuple[float, float]] | None): Recent observed
            ground points used to draw the person's path; None until the
            track is confirmed.
        trajectory_breaks (list[int] | None): Indices into trajectory where
            a new trail segment starts (after a gap or an implausible jump),
            so segments are drawn without a connecting line.
        visible (bool | None): Whether the detection should be shown,
            decided with confidence hysteresis; None means "use the plain
            display threshold".
    """
    box: tuple
    label: str
    class_id: int
    conf: float
    show_conf: bool = True
    depth: float | None = None
    track_id: int | None = None
    movement: str | None = None
    keypoints: np.ndarray | None = None
    travel_px: float | None = None
    trajectory: list[tuple[float, float]] | None = None
    trajectory_breaks: list[int] | None = None
    visible: bool | None = None


def resolve_model_path(path) -> str:
    """
    Finds a model file relative to the working directory or the app folder.

    Lets depth.py be started from any directory: a relative path that does not
    exist in the working directory is looked up next to the application files.

    Parameters:
        path (str | Path): Model path as written in config.py.

    Returns:
        str: The path that exists, or the original path if neither exists.
    """
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return str(path)
    in_app = APP_DIR / candidate
    return str(in_app) if in_app.exists() else str(path)


def load_model(path, role, expected_tasks, loader=None):
    """
    Loads a YOLO model and checks that it is the right kind of model.

    Parameters:
        path (str): Model path as written in config.py.
        role (str): What the model is used for, for error messages
            (e.g. "depth model").
        expected_tasks (frozenset[str]): Ultralytics task names accepted for
            this role, e.g. {"depth"}.
        loader (callable | None): Function that loads a model from a path;
            None uses ultralytics.YOLO.

    Returns:
        YOLO: The loaded model.

    Raises:
        FileNotFoundError: If the model file does not exist.
        ValueError: If the file holds a model for a different task, e.g. a
            pose model configured as the depth model.
    """
    resolved = resolve_model_path(path)
    try:
        model = (loader or YOLO)(resolved)
    except FileNotFoundError as error:
        available = sorted(p.name for p in APP_DIR.glob("*.pt"))
        raise FileNotFoundError(
            f"The {role} file '{path}' was not found in the working directory "
            f"or in {APP_DIR}. Model files there: {', '.join(available) or 'none'}."
            " Check the path in config.py."
        ) from error
    check_model_task(model, expected_tasks, path, role)
    return model


def check_model_task(model, expected_tasks, path, role):
    """
    Verifies that a loaded model performs the task its role needs.

    Objects without a string ``task`` attribute (test doubles) are accepted.

    Parameters:
        model (YOLO): The loaded model.
        expected_tasks (frozenset[str]): Accepted Ultralytics task names.
        path (str): Model path, for the error message.
        role (str): What the model is used for, for the error message.

    Returns:
        None

    Raises:
        ValueError: If the model's task is not one of expected_tasks.
    """
    task = getattr(model, "task", None)
    if not isinstance(task, str) or task in expected_tasks:
        return
    raise ValueError(
        f"'{path}' is a '{task}' model, but the {role} needs a "
        f"{' or '.join(sorted(expected_tasks))} model. Check the path in config.py."
    )


def file_fingerprint(path, length=12) -> str:
    """
    Returns the start of a file's SHA-256 hash, to identify model versions.

    Parameters:
        path (str): File to hash.
        length (int): Number of hex characters to return.

    Returns:
        str: Hash prefix, or "unavailable" if the file cannot be read.
    """
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return "unavailable"
    return digest.hexdigest()[:length]


def describe_model(role, path, model) -> str:
    """
    Builds one startup-manifest line for a loaded model.

    Parameters:
        role (str): What the model is used for.
        path (str): Model path as written in config.py.
        model (YOLO): The loaded model (after warm-up, for device info).

    Returns:
        str: Role, file, task, class count, size, hash and runtime device.
    """
    resolved = resolve_model_path(path)
    try:
        size = f"{Path(resolved).stat().st_size / 1e6:.1f} MB"
    except OSError:
        size = "size unknown"
    names = getattr(model, "names", None) or {}
    return (
        f"  {role}: {path} | task={getattr(model, 'task', '?')} | "
        f"classes={len(names)} | {size} | sha256={file_fingerprint(resolved)} | "
        f"{describe_runtime(model)}"
    )


def describe_environment() -> list[str]:
    """
    Describes the Python, library and GPU versions in use.

    Returns:
        list[str]: Lines for the startup manifest.
    """
    import cv2
    import torch
    import ultralytics

    lines = [
        f"  Python {platform.python_version()} | torch {torch.__version__} | "
        f"ultralytics {ultralytics.__version__} | opencv {cv2.__version__} | "
        f"numpy {np.__version__}"
    ]
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        lines.append(
            f"  GPU: {props.name} | {props.total_memory / 2**30:.1f} GiB | "
            f"CUDA {torch.version.cuda}"
        )
    else:
        lines.append("  GPU: none (running on CPU)")
    return lines


def iou(a, b):
    """
    Computes the intersection-over-union of two boxes.

    Parameters:
        a (tuple): First box as (x1, y1, x2, y2).
        b (tuple): Second box as (x1, y1, x2, y2).

    Returns:
        float: Overlap ratio between 0 (disjoint) and 1 (identical).
    """
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def smooth_box(previous, current, alpha=0.3):
    """
    Blends a new box towards the previous one to reduce frame-to-frame jitter.

    Parameters:
        previous (tuple): Previous box as (x1, y1, x2, y2).
        current (tuple): Newly detected box as (x1, y1, x2, y2).
        alpha (float): Weight of the new box; 1 uses it unchanged.

    Returns:
        tuple: The blended box with integer coordinates.
    """
    return tuple(
        int(round(old * (1 - alpha) + new * alpha))
        for old, new in zip(previous, current)
    )


def adaptive_alpha(previous, current, alpha, fast_alpha=None, snap_ratio=None):
    """
    Chooses a smoothing factor that grows with how far a box moved.

    A move of 0 px uses alpha, a move of snap_ratio times the box size or
    more uses fast_alpha, and the factor ramps linearly in between. Small
    jitter is still damped while real movement is followed within one update.

    Parameters:
        previous (tuple): Previous box as (x1, y1, x2, y2).
        current (tuple): Newly detected box as (x1, y1, x2, y2).
        alpha (float): Factor used for very small moves.
        fast_alpha (float | None): Factor used for large moves; None disables
            adaptation.
        snap_ratio (float | None): Move size, as a fraction of the box size,
            at which fast_alpha is reached; None or 0 disables adaptation.

    Returns:
        float: The smoothing factor to use for this update.
    """
    if fast_alpha is None or not snap_ratio or snap_ratio <= 0:
        return alpha
    size = max(previous[2] - previous[0], previous[3] - previous[1], 1)
    motion = max(abs(new - old) for old, new in zip(previous, current))
    ramp = min(1.0, (motion / size) / snap_ratio)
    return alpha + (fast_alpha - alpha) * ramp


def adaptive_smooth_box(
    previous,
    current,
    alpha,
    fast_alpha=BOX_SMOOTH_FAST_ALPHA,
    snap_ratio=BOX_SMOOTH_SNAP_RATIO,
):
    """
    Smooths a box with a factor that depends on how far it moved.

    Parameters:
        previous (tuple): Previous box as (x1, y1, x2, y2).
        current (tuple): Newly detected box as (x1, y1, x2, y2).
        alpha (float): Factor used for very small moves.
        fast_alpha (float | None): Factor used for large moves; None gives
            plain exponential smoothing.
        snap_ratio (float | None): Move size, as a fraction of the box size,
            at which fast_alpha is reached.

    Returns:
        tuple: The smoothed box with integer coordinates.
    """
    return smooth_box(
        previous,
        current,
        adaptive_alpha(previous, current, alpha, fast_alpha, snap_ratio),
    )


def keep_visible(conf, was_visible, show=DISPLAY_CONF_THRESHOLD, keep=DISPLAY_KEEP_CONF):
    """
    Decides whether a detection is shown, with hysteresis.

    A detection appears once its confidence reaches ``show`` and stays visible
    while it is at least ``keep``, so a confidence hovering around ``show``
    does not make it flicker.

    Parameters:
        conf (float): Current detection confidence.
        was_visible (bool): Whether the same object was shown last update.
        show (float): Confidence needed to appear.
        keep (float): Confidence needed to stay visible.

    Returns:
        bool: True if the detection should be shown.
    """
    return conf >= show or (bool(was_visible) and conf >= keep)


class DepthFilter:
    """
    Time-based smoothing of a distance estimate with outlier rejection.

    Updated only with samples from new depth maps, so its response time is
    the same at any inference rate. A sample that differs from the estimate by
    more than ``outlier_ratio`` is held back; the estimate only jumps to the
    new distance once ``confirm`` consecutive samples agree on it.
    """

    def __init__(
        self,
        tau_s=DEPTH_SMOOTH_TAU_S,
        outlier_ratio=DEPTH_OUTLIER_RATIO,
        confirm=DEPTH_OUTLIER_CONFIRM,
    ):
        """
        Creates an empty filter.

        Parameters:
            tau_s (float): Smoothing time constant in seconds; 0 disables
                smoothing (outlier rejection still applies).
            outlier_ratio (float): Relative change treated as an outlier.
            confirm (int): Consecutive agreeing outliers needed to accept a
                new distance.
        """
        self.tau_s = tau_s
        self.outlier_ratio = outlier_ratio
        self.confirm = max(1, int(confirm))
        self.value = None
        self.time = None
        self.pending = []
        self.rejected = 0

    def update(self, sample, now):
        """
        Adds a distance sample from a new depth map.

        Parameters:
            sample (float | None): Measured distance in metres; None is ignored.
            now (float): time.perf_counter() value of the sample.

        Returns:
            float | None: The filtered distance.
        """
        if sample is None or not math.isfinite(sample) or sample <= 0:
            return self.value
        if self.value is None:
            self.value, self.time, self.pending = float(sample), now, []
            return self.value
        if abs(sample - self.value) > self.outlier_ratio * self.value:
            self.pending.append(float(sample))
            low, high = min(self.pending), max(self.pending)
            if high > low * (1 + self.outlier_ratio):
                self.pending = [float(sample)]  # outliers disagree: keep latest
            if len(self.pending) >= self.confirm:
                self.value = float(np.median(self.pending))
                self.time, self.pending = now, []
            else:
                self.rejected += 1
            return self.value
        self.pending = []
        elapsed = max(0.0, now - self.time) if self.time is not None else 0.0
        alpha = 1.0 if self.tau_s <= 0 else 1.0 - math.exp(-elapsed / self.tau_s)
        self.value += alpha * (float(sample) - self.value)
        self.time = now
        return self.value


class DepthSmoother:
    """
    Smooths detector boxes and depth values over time.

    Detections are matched to existing tracks by box overlap. Matched boxes
    are smoothed adaptively and depth values exponentially; unmatched tracks
    expire after a number of missed updates.
    """

    def __init__(
        self,
        alpha=0.15,
        box_alpha=DETECTION_BOX_SMOOTH_ALPHA,
        iou_thresh=0.3,
        max_missed=10,
        fast_alpha=BOX_SMOOTH_FAST_ALPHA,
        snap_ratio=BOX_SMOOTH_SNAP_RATIO,
    ):
        """
        Creates a smoother with no tracks.

        Parameters:
            alpha (float): Weight of a new depth value.
            box_alpha (float): Box smoothing factor for small moves.
            iou_thresh (float): Minimum overlap for a detection to match a track.
            max_missed (int): Updates a track may go unmatched before it is removed.
            fast_alpha (float | None): Box smoothing factor for large moves; None
                disables adaptive smoothing.
            snap_ratio (float | None): Move size, as a fraction of the box size,
                at which fast_alpha is reached.
        """
        self.alpha = alpha
        self.box_alpha = box_alpha
        self.fast_alpha = fast_alpha
        self.snap_ratio = snap_ratio
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed
        self.tracks = []
        self._last_token = None

    def reset(self):
        """
        Removes all tracks, e.g. when a new stream starts.

        Returns:
            None
        """
        self.tracks = []
        self._last_token = None

    def update(self, detections, now=None, depth_token=None):
        """
        Matches detections to tracks and smooths them in place.

        Each matched detection's box and depth are replaced with the smoothed
        values, and its ``visible`` flag is set with confidence hysteresis;
        unmatched detections start new tracks.

        Without ``now`` depth is smoothed per call with ``alpha`` (original
        behaviour). With ``now`` each track uses a DepthFilter that only takes
        a sample when ``depth_token`` (the depth map) has changed, smooths over
        elapsed time, and rejects isolated outliers.

        Parameters:
            detections (list[Detection]): Detections from the current frame.
            now (float | None): Current time.perf_counter() value.
            depth_token (object | None): The depth map the depths came from.

        Returns:
            None
        """
        timed = now is not None
        new_depth = (
            timed and depth_token is not None and depth_token is not self._last_token
        )
        if timed:
            self._last_token = depth_token
        for track in self.tracks:
            track["missed"] += 1

        pairs = []
        for detection_index, detection in enumerate(detections):
            for track_index, track in enumerate(self.tracks):
                if track.get("class_id", detection.class_id) != detection.class_id:
                    continue  # never blend boxes/depths of different classes
                score = iou(detection.box, track["box"])
                if score >= self.iou_thresh:
                    pairs.append((score, detection_index, track_index))
        pairs.sort(reverse=True)

        used_detections, used_tracks = set(), set()
        for _, detection_index, track_index in pairs:
            if detection_index in used_detections or track_index in used_tracks:
                continue
            used_detections.add(detection_index)
            used_tracks.add(track_index)
            detection = detections[detection_index]
            track = self.tracks[track_index]
            detection.box = adaptive_smooth_box(
                track["box"],
                detection.box,
                self.box_alpha,
                self.fast_alpha,
                self.snap_ratio,
            )

            if timed:
                depth_filter = track.setdefault("filter", DepthFilter())
                if new_depth:
                    depth_filter.update(detection.depth, now)
                track["value"] = depth_filter.value
                detection.depth = depth_filter.value
            elif detection.depth is not None:
                if track["value"] is None:
                    track["value"] = detection.depth
                else:
                    track["value"] = (
                        self.alpha * detection.depth
                        + (1 - self.alpha) * track["value"]
                    )
                detection.depth = track["value"]

            track["visible"] = keep_visible(detection.conf, track.get("visible"))
            detection.visible = track["visible"]
            track["box"] = detection.box
            track["missed"] = 0

        for detection_index, detection in enumerate(detections):
            if detection_index not in used_detections:
                track = {
                    "box": detection.box,
                    "class_id": detection.class_id,
                    "value": detection.depth,
                    "missed": 0,
                    "visible": keep_visible(detection.conf, False),
                }
                if timed:
                    track["filter"] = DepthFilter()
                    track["value"] = track["filter"].update(detection.depth, now)
                    detection.depth = track["value"]
                detection.visible = track["visible"]
                self.tracks.append(track)

        self.tracks = [
            track for track in self.tracks
            if track["missed"] <= self.max_missed
        ]


class Detector:
    """
    Runs one YOLO object-detection model and caches its latest detections.
    """
    def __init__(self, cfg: ModelConfig):
        """
        Loads the model described by a ModelConfig.

        Parameters:
            cfg (ModelConfig): Model path and inference settings.
        """
        self.cfg = cfg
        print(f"Loading model from {cfg.path}...")
        self.path = cfg.path
        self.model = load_model(cfg.path, "object detector", DETECTOR_TASKS)
        self.names = self.model.names
        self.last_ms = 0.0
        self.cache: list[Detection] = []
        self.has_run = False
        self.smoother = (
            DepthSmoother(alpha=cfg.smooth_alpha) if cfg.smooth_alpha > 0 else None
        )
        print("Model loaded.")

    def reset(self):
        """
        Clears cached detections and smoothing state.

        Returns:
            None
        """
        self.cache = []
        self.has_run = False
        if self.smoother is not None:
            self.smoother.reset()

    def due(self, tick: int) -> bool:
        """
        Checks whether the model should run on this inference cycle.

        Parameters:
            tick (int): Inference cycle counter.

        Returns:
            bool: True if the model has never run or the cycle matches run_every,
                False otherwise.
        """
        return (not self.has_run) or tick % max(1, self.cfg.run_every) == 0

    def run(self, frame):
        """
        Runs detection on a frame and stores the result in the cache.

        Parameters:
            frame (np.ndarray): BGR image.

        Returns:
            None
        """
        self.cache = self.infer(frame)
        self.has_run = True

    def warmup(self, shape=WARMUP_SHAPE):
        """
        Runs one inference on a blank image so the first real frame is not slow.

        Parameters:
            shape (tuple): Shape of the blank image as (height, width, channels).

        Returns:
            None
        """
        self.infer(np.zeros(shape, dtype=np.uint8))

    def infer(self, frame) -> list[Detection]:
        """
        Runs the model on a frame and converts the output to detections.

        Boxes are clipped to the frame, and boxes with no area are dropped.

        Parameters:
            frame (np.ndarray): BGR image.

        Returns:
            list[Detection]: Detections found in the frame.
        """
        t0 = time.perf_counter()
        result = self.model(
            frame,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            classes=self.cfg.classes,
            device=DEVICE,
            quantize=QUANTIZE,
            verbose=False,
        )[0]
        self.last_ms = (time.perf_counter() - t0) * 1000

        detections = []
        if result.boxes is None or len(result.boxes) == 0:
            return detections

        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)

        height, width = frame.shape[:2]
        for (x1, y1, x2, y2), confidence, class_id in zip(
            xyxy, confs, classes
        ):
            x1 = int(np.clip(x1, 0, width - 1))
            x2 = int(np.clip(x2, 0, width))
            y1 = int(np.clip(y1, 0, height - 1))
            y2 = int(np.clip(y2, 0, height))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    box=(x1, y1, x2, y2),
                    label=str(self.names.get(class_id, class_id)),
                    class_id=int(class_id),
                    conf=float(confidence),
                    show_conf=self.cfg.show_conf,
                )
            )
        return detections


class DepthEstimator:
    """
    Runs a YOLO depth model and keeps the latest depth map.
    """
    def __init__(self, path: str, imgsz: int = DEPTH_IMGSZ):
        """
        Loads the depth model.

        Parameters:
            path (str): Path to the depth model weights.
            imgsz (int): Inference input size in pixels.
        """
        print(f"Loading depth model from {path}...")
        self.path = path
        self.model = load_model(path, "depth model", DEPTH_TASKS)
        self.imgsz = imgsz
        self.depth_map: np.ndarray | None = None
        # perf_counter() time at which the source frame became available;
        # None when unknown. Used to skip depth maps that are too old.
        self.depth_time: float | None = None
        self._latest = (None, None)
        self.last_ms = 0.0
        print("Depth model loaded.")

    def reset(self):
        """
        Discards the current depth map and its timestamp.

        Returns:
            None
        """
        self.depth_map = None
        self.depth_time = None
        self._latest = (None, None)

    def run(self, frame, captured_at=None):
        """
        Estimates depth for a frame and publishes the map with its timestamp.

        The map and timestamp are published together so readers in other threads
        never pair a new map with an old timestamp.

        Parameters:
            frame (np.ndarray): BGR image.
            captured_at (float | None): time.perf_counter() value at which the
                frame became available, or None if unknown.

        Returns:
            None
        """
        depth_map = self.estimate(frame)
        # Publish map and timestamp as one tuple so readers in other threads
        # never pair a new map with an old timestamp (or vice versa).
        self._latest = (depth_map, captured_at)
        self.depth_map = depth_map
        self.depth_time = captured_at

    def snapshot(self):
        """
        Returns the latest depth map together with its source frame's time.

        Returns:
            tuple: (depth_map, captured_at), where depth_map is an np.ndarray or
                None and captured_at is a float or None.
        """
        depth_map, captured_at = self._latest
        if depth_map is not self.depth_map:  # depth_map was set directly
            return self.depth_map, self.depth_time
        return depth_map, captured_at

    def warmup(self, shape=WARMUP_SHAPE):
        """
        Runs one depth inference on a blank image so the first real frame is not slow.

        Parameters:
            shape (tuple): Shape of the blank image as (height, width, channels).

        Returns:
            None
        """
        self.estimate(np.zeros(shape, dtype=np.uint8))

    def estimate(self, frame) -> np.ndarray:
        """
        Runs the depth model on a frame.

        NaN and infinite values are replaced with 0, which the sampling helpers
        treat as invalid.

        Parameters:
            frame (np.ndarray): BGR image.

        Returns:
            np.ndarray: 2-D depth map in metres.
        """
        t0 = time.perf_counter()
        result = self.model(
            frame,
            imgsz=self.imgsz,
            device=DEVICE,
            quantize=QUANTIZE,
            verbose=False,
        )[0]
        depth = result.depth.data.cpu().numpy()
        if depth.ndim == 3:
            depth = depth[0]
        self.last_ms = (time.perf_counter() - t0) * 1000
        return np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def depth_in_box(depth_map, box, frame_shape, percentile=5.0):
        """
        Estimates the distance of the region inside a box.

        The box is given in frame coordinates and mapped to the depth map's
        resolution. Zero and non-finite depth values are ignored.

        Parameters:
            depth_map (np.ndarray): 2-D depth map.
            box (tuple): Box as (x1, y1, x2, y2) in frame pixels.
            frame_shape (tuple): Shape of the frame the box belongs to.
            percentile (float): Percentile of the valid depth values to return;
                low values favour the nearest surface in the box.

        Returns:
            float | None: Depth in metres, or None if the box has no valid depth.
        """
        frame_height, frame_width = frame_shape[:2]
        depth_height, depth_width = depth_map.shape[:2]
        scale_x, scale_y = depth_width / frame_width, depth_height / frame_height

        x1, y1, x2, y2 = box
        dx1 = int(np.clip(x1 * scale_x, 0, depth_width - 1))
        dx2 = int(np.clip(np.ceil(x2 * scale_x), dx1 + 1, depth_width))
        dy1 = int(np.clip(y1 * scale_y, 0, depth_height - 1))
        dy2 = int(np.clip(np.ceil(y2 * scale_y), dy1 + 1, depth_height))

        region = depth_map[dy1:dy2, dx1:dx2]
        region = region[np.isfinite(region) & (region > 0)]
        if region.size == 0:
            return None
        return float(np.percentile(region, percentile))

    @staticmethod
    def depth_at_keypoints(
        depth_map,
        keypoints,
        frame_shape,
        indices=POSE_DEPTH_KEYPOINTS,
        radius=KEYPOINT_DEPTH_RADIUS,
        min_conf=POSE_KEYPOINT_CONF,
        min_points=KEYPOINT_DEPTH_MIN_POINTS,
    ):
        """
        Estimates a person's distance from depth patches around pose keypoints.

        Each confident keypoint inside the frame is mapped to the depth map's
        resolution, and the valid depth values in a small square patch around it
        are collected. The median of all collected values is returned.

        Parameters:
            depth_map (np.ndarray): 2-D depth map.
            keypoints (np.ndarray): Keypoints as rows of (x, y) or (x, y, conf)
                in frame pixels.
            frame_shape (tuple): Shape of the frame the keypoints belong to.
            indices (tuple[int, ...]): Keypoints to sample; shoulders and hips by
                default.
            radius (int): Half-size of each square patch in depth-map pixels.
            min_conf (float): Minimum keypoint confidence to use a keypoint.
            min_points (int): Minimum number of usable keypoints.

        Returns:
            float | None: Median depth in metres, or None if fewer than
                min_points keypoints had valid depth, so the caller can fall back
                to a box estimate.
        """
        if keypoints is None or depth_map is None:
            return None
        keypoints = np.asarray(keypoints)
        if keypoints.ndim != 2 or keypoints.shape[1] < 2:
            return None
        frame_height, frame_width = frame_shape[:2]
        depth_height, depth_width = depth_map.shape[:2]
        scale_x = depth_width / frame_width
        scale_y = depth_height / frame_height

        patches = []
        for index in indices:
            if index >= len(keypoints):
                continue
            x, y = keypoints[index, 0], keypoints[index, 1]
            conf = keypoints[index, 2] if keypoints.shape[1] > 2 else 1.0
            if not (np.isfinite(x) and np.isfinite(y)) or conf < min_conf:
                continue
            if not (0 <= x < frame_width and 0 <= y < frame_height):
                continue
            dx = int(x * scale_x)
            dy = int(y * scale_y)
            patch = depth_map[
                max(0, dy - radius):dy + radius + 1,
                max(0, dx - radius):dx + radius + 1,
            ]
            valid = patch[np.isfinite(patch) & (patch > 0)]
            if valid.size:
                patches.append(valid)

        if len(patches) < max(1, min_points):
            return None
        return float(np.median(np.concatenate(patches)))

    @staticmethod
    def depth_in_mask(depth_map, mask):
        """
        Estimates the distance of the pixels covered by a segmentation mask.

        Parameters:
            depth_map (np.ndarray): 2-D depth map.
            mask (np.ndarray): Boolean mask with the same shape as depth_map.

        Returns:
            float | None: Median valid depth in metres, or None if the mask covers
                no valid depth.

        Raises:
            ValueError: If the mask and depth map shapes differ.
        """
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != depth_map.shape:
            raise ValueError(
                f"Segmentation mask shape {mask.shape} does not match "
                f"depth map shape {depth_map.shape}."
            )
        values = depth_map[mask & np.isfinite(depth_map) & (depth_map > 0)]
        if values.size == 0:
            return None
        return float(np.median(values))


def describe_runtime(model) -> str:
    """
    Describes the device and precision an Ultralytics model actually ran at.

    Must be called after the model has run at least once, because the
    predictor and its backend are created on the first call.

    Parameters:
        model (YOLO): A loaded Ultralytics model.

    Returns:
        str: Text such as "device=cuda:0 fp16=True dtype=torch.float16", or
            "not initialised" if the model has not run yet.
    """
    predictor = getattr(model, "predictor", None)
    backend = getattr(predictor, "model", None)
    if predictor is None or backend is None:
        return "not initialised"
    device = getattr(predictor, "device", None) or getattr(backend, "device", None)
    dtype = None
    # Ultralytics 8.4 wraps the network as AutoBackend -> backend -> model;
    # older versions expose the parameters on AutoBackend itself.
    candidates = (backend, getattr(backend, "model", None),
                  getattr(getattr(backend, "backend", None), "model", None))
    for candidate in candidates:
        try:
            dtype = next(candidate.parameters()).dtype
            break
        except Exception:
            continue
    fp16 = getattr(backend, "fp16", None)
    return f"device={device} fp16={fp16} dtype={dtype}"
