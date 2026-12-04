import sys
from dataclasses import dataclass

import torch


HOST = "0.0.0.0"
PORT = 5001
WINDOW_NAME = "Camera | Detection + Depth"

DEBUG = "debug" in sys.argv[1:]
WEBCAM = "webcam" in sys.argv[1:]

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
QUANTIZE = "16" if DEVICE != "cpu" else None
PARALLEL = DEVICE != "cpu"
if DEVICE != "cpu":
    torch.backends.cudnn.benchmark = True

DEFAULT_IMGSZ = 640
DEPTH_IMGSZ = 640
DEPTH_MAX_FPS = 25
STALE_AFTER_S = 0.75
SOCKET_TIMEOUT_S = 10
DISPLAY_CONF_THRESHOLD = 0.2
DEPTH_PERCENTILE = 5.0


@dataclass
class ModelConfig:
    name: str
    path: str
    conf: float = 0.25
    imgsz: int = DEFAULT_IMGSZ
    classes: list | None = None
    show_depth: bool = True
    show_conf: bool = True
    depth_percentile: float = DEPTH_PERCENTILE
    smooth_alpha: float = 0.15
    run_every: int = 2


DEPTH_MODEL_PATH = "depth_model.pt"
POSE_MODEL_PATH = "pose_model.pt"
SEGMENTATION_MODEL_PATH = "segmentation_model_general.pt"
POSE_USE_DEPTH = True
POSE_CONF = 0.35
BOX_SMOOTH_ALPHA = 0.3
GROUND_POINT_SMOOTH_ALPHA = 0.35
TRAVEL_NOISE_THRESHOLD_PX = 2.0
MOVEMENT_STATE_HOLD_S = 0.3
TRAJECTORY_MAX_POINTS = 120
MOVEMENT_WINDOW_S = 1.0
MOVEMENT_MIN_DURATION_S = 0.4
MOVEMENT_MIN_SAMPLES = 4
POSE_KEYPOINT_CONF = 0.35
POSE_CHANGE_THRESHOLD = 0.08
CAMERA_MOTION_THRESHOLD_PX = 10.0

MODELS = [
    ModelConfig(name="objects", path="365_objects_model.pt", conf=0.3, smooth_alpha=0.15, show_depth=False)
]
