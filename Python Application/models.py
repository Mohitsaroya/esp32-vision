import time
from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from config import DEPTH_IMGSZ, DEVICE, QUANTIZE, ModelConfig


@dataclass
class Detection:
    box: tuple
    label: str
    class_id: int
    conf: float
    model_name: str
    show_conf: bool = True
    depth: float | None = None
    track_id: int | None = None
    movement: str | None = None
    keypoints: np.ndarray | None = None
    travel_px: float | None = None
    trajectory: list[tuple[float, float]] | None = None


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def smooth_box(previous, current, alpha=0.3):
    """Blend matched box coordinates to reduce frame-to-frame jitter."""
    return tuple(
        int(round(old * (1 - alpha) + new * alpha))
        for old, new in zip(previous, current)
    )


class DepthSmoother:
    """Exponential smoothing of depth, tracked per object via box IoU."""

    def __init__(self, alpha=0.15, box_alpha=0.3, iou_thresh=0.3, max_missed=10):
        self.alpha = alpha
        self.box_alpha = box_alpha
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed
        self.tracks = []

    def reset(self):
        self.tracks = []

    def update(self, detections):
        for track in self.tracks:
            track["missed"] += 1

        pairs = []
        for detection_index, detection in enumerate(detections):
            for track_index, track in enumerate(self.tracks):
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
            detection.box = smooth_box(
                track["box"], detection.box, self.box_alpha
            )

            if detection.depth is not None:
                if track["value"] is None:
                    track["value"] = detection.depth
                else:
                    track["value"] = (
                        self.alpha * detection.depth
                        + (1 - self.alpha) * track["value"]
                    )
                detection.depth = track["value"]

            track["box"] = detection.box
            track["missed"] = 0

        for detection_index, detection in enumerate(detections):
            if detection_index not in used_detections:
                self.tracks.append({
                    "box": detection.box,
                    "value": detection.depth,
                    "missed": 0,
                })

        self.tracks = [
            track for track in self.tracks
            if track["missed"] <= self.max_missed
        ]


class Detector:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        print(f"Loading '{cfg.name}' from {cfg.path}...")
        self.model = YOLO(cfg.path)
        self.names = self.model.names
        self.last_ms = 0.0
        self.cache: list[Detection] = []
        self.has_run = False
        self.smoother = (
            DepthSmoother(alpha=cfg.smooth_alpha) if cfg.smooth_alpha > 0 else None
        )
        print(f"'{cfg.name}' loaded.")

    def reset(self):
        self.cache = []
        self.has_run = False
        if self.smoother is not None:
            self.smoother.reset()

    def due(self, tick: int) -> bool:
        return (not self.has_run) or tick % max(1, self.cfg.run_every) == 0

    def run(self, frame):
        self.cache = self.infer(frame)
        self.has_run = True

    def warmup(self, shape=(240, 320, 3)):
        self.infer(np.zeros(shape, dtype=np.uint8))

    def infer(self, frame) -> list[Detection]:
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
                    model_name=self.cfg.name,
                    show_conf=self.cfg.show_conf,
                )
            )
        return detections


class DepthEstimator:
    def __init__(self, path: str, imgsz: int = DEPTH_IMGSZ):
        print(f"Loading depth model from {path}...")
        self.model = YOLO(path)
        self.imgsz = imgsz
        self.depth_map: np.ndarray | None = None
        self.last_ms = 0.0
        print("Depth model loaded.")

    def reset(self):
        self.depth_map = None

    def run(self, frame):
        self.depth_map = self.estimate(frame)

    def warmup(self, shape=(240, 320, 3)):
        self.estimate(np.zeros(shape, dtype=np.uint8))

    def estimate(self, frame) -> np.ndarray:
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
        """Sample a frame-coordinate box from the depth-map resolution."""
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
    def depth_in_mask(depth_map, mask):
        """Return median valid depth under a mask aligned to the depth map."""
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
