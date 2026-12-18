import sys
from dataclasses import dataclass
from pathlib import Path

import torch


APP_DIR = Path(__file__).resolve().parent
# Model weight files (.pt). The model paths below are file names in this folder.
MODEL_DIR = APP_DIR / "weights"
WINDOW_NAME = "Camera | Detection + Depth"
HOST = "0.0.0.0"
PORT = 5001
CAMERA_INDEX = 0  # local camera used in webcam mode

# Command-line words, e.g. "python depth.py debug record":
#   debug   - timing HUD and periodic statistics
#   webcam  - use the local camera instead of waiting for the ESP32
#   record  - save the annotated video to recordings/
#   timelog - save per-frame timings to logs/ (CSV)
DEBUG = "debug" in sys.argv[1:]
WEBCAM = "webcam" in sys.argv[1:]
RECORD = "record" in sys.argv[1:]
TIMING_LOG = "timelog" in sys.argv[1:]

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
# Ultralytics >= 8.4 precision argument: "16" -> FP16 on CUDA. Ultralytics
# itself forces FP32 on CPU. depth.py prints the precision each model actually
# runs at after warm-up, so this can be verified on the target machine.
QUANTIZE = "16" if DEVICE != "cpu" else None
PARALLEL = DEVICE != "cpu"
if DEVICE != "cpu":
    torch.backends.cudnn.benchmark = True

DEFAULT_IMGSZ = 640
# Blank image used for model warm-up: the ESP32-CAM's VGA frame size.
WARMUP_SHAPE = (480, 640, 3)
ERROR_LOG_INTERVAL_S = 5.0  # repeated worker errors are summarised this often
STALE_AFTER_S = 0.75
# A silent ESP32 (Wi-Fi drop, brown-out) is treated as disconnected after this
# long. The firmware sends 15+ fps and reconnects 1 s after a failure, so 3 s
# of silence means the connection is gone. Was 10.
SOCKET_TIMEOUT_S = 3
ACCEPT_POLL_S = 0.5        # how often the waiting screen refreshes / checks keys
# Show a detection once its confidence reaches DISPLAY_CONF_THRESHOLD, and keep
# showing it while it stays at or above DISPLAY_KEEP_CONF (hysteresis against
# flicker when confidence hovers around the threshold).
DISPLAY_CONF_THRESHOLD = 0.5
DISPLAY_KEEP_CONF = 0.35
DEPTH_PERCENTILE = 5.0

# --- Overlay / frame synchronisation --------------------------------------
# True: every overlay is drawn on the exact camera frame it was computed from
# (display rate follows inference rate; no overlay trailing).
# False: previous behaviour - newest camera frame + latest finished results.
SYNC_OVERLAY = True

# --- Depth ----------------------------------------------------------------
# DEPTH_IMGSZ is deliberately left at 640. Measured on this model, metric
# depth on people is +40..+110 % larger at 384 than at 640 (e.g. 3.42 m ->
# 5.92 m), so 384 would make the distance labels wrong. The latency win comes
# from DEPTH_MAX_FPS instead.
DEPTH_IMGSZ = 640
DEPTH_MAX_FPS = 8          # was 25: depth is now ~1/3 of the GPU time it was
DEPTH_MAX_AGE_S = 1.0      # depth maps older than this are not used for labels
# Distance labels are filtered over time, and only when a new depth map
# arrives (not once per inference cycle). A jump larger than
# DEPTH_OUTLIER_RATIO is ignored unless DEPTH_OUTLIER_CONFIRM consecutive
# depth maps agree on the new value.
DEPTH_SMOOTH_TAU_S = 0.3
DEPTH_OUTLIER_RATIO = 0.25
DEPTH_OUTLIER_CONFIRM = 2

# --- Pose / person depth --------------------------------------------------
POSE_IMGSZ = 480           # was DEFAULT_IMGSZ (640)
# "keypoints": sample the depth map at shoulders/hips (no extra model pass).
# "segmentation": previous behaviour - person mask from SEGMENTATION_MODEL_PATH.
POSE_DEPTH_SOURCE = "keypoints"
POSE_DEPTH_KEYPOINTS = (5, 6, 11, 12)   # shoulders and hips
KEYPOINT_DEPTH_RADIUS = 3               # half-size of each sampled patch (px)
KEYPOINT_DEPTH_MIN_POINTS = 2           # fewer valid keypoints -> box fallback
SEGMENTATION_IMGSZ = DEFAULT_IMGSZ

# --- Camera-motion compensation -------------------------------------------
CAMERA_FLOW_SCALE = 0.5    # optical flow runs at half resolution


@dataclass
class ModelConfig:
    """
    Settings for one object-detection model run by a Detector.

    Parameters:
        path (str): Path to the YOLO weights file.
        conf (float): Minimum confidence for a detection to be kept.
        imgsz (int): Inference input size in pixels (a multiple of 32).
        classes (list | None): Class IDs to keep, or None for all classes.
        show_depth (bool): Whether to attach a depth estimate to each detection.
        show_conf (bool): Whether to show the confidence in the box label.
        depth_percentile (float): Percentile of the depth values inside a box
            used as the object's distance.
        smooth_alpha (float): Exponential smoothing factor for depth values;
            0 disables box and depth smoothing.
        run_every (int): Run the model on every n-th inference cycle and reuse
            the previous detections in between.
    """
    path: str
    conf: float = 0.25
    imgsz: int = DEFAULT_IMGSZ
    classes: list | None = None
    show_depth: bool = True
    show_conf: bool = True
    depth_percentile: float = DEPTH_PERCENTILE
    smooth_alpha: float = 0.15
    run_every: int = 2


# File names in MODEL_DIR (Python Application/weights/).
DEPTH_MODEL_PATH = "depth_model.pt"
POSE_MODEL_PATH = "pose_model.pt"
SEGMENTATION_MODEL_PATH = "segmentation_model_general.pt"
POSE_USE_DEPTH = True
POSE_CONF = 0.35

# --- Box smoothing --------------------------------------------------------
# Adaptive exponential smoothing: small (jitter-sized) moves are blended with
# *_ALPHA, and the blend rises linearly to BOX_SMOOTH_FAST_ALPHA as the move
# approaches BOX_SMOOTH_SNAP_RATIO of the box size, so real movement is
# followed within one inference cycle.
BOX_SMOOTH_ALPHA = 0.7             # pose boxes; was 0.3 (fixed)
DETECTION_BOX_SMOOTH_ALPHA = 0.7   # detector boxes; was 0.3 (hard-coded)
BOX_SMOOTH_FAST_ALPHA = 1.0
BOX_SMOOTH_SNAP_RATIO = 0.15
GROUND_POINT_SMOOTH_ALPHA = 0.5    # trajectory trail; was 0.35

# --- Person tracking --------------------------------------------------------
TRACK_CREATE_CONF = DISPLAY_CONF_THRESHOLD  # weaker poses only update tracks
TRACK_CONFIRM_HITS = 3        # observations before a track's trail is drawn
# A confirmed track survives TRACK_MAX_MISSED_S unseen (time-based, so the
# same at any inference rate; it was 10 frames, i.e. 0.33 s at 30 fps but
# 1.25 s at 8 fps). TRACK_MAX_MISSED is only a safety cap in frames.
TRACK_MAX_MISSED = 30
TRACK_MAX_MISSED_S = 1.0
# Association gate: a detection may only continue a track if its body root is
# within body_height * (TRACK_GATE_BASE + TRACK_GATE_SPEED * seconds unseen)
# of the track's last (camera-compensated) position, and its box height is
# within a factor TRACK_MAX_SIZE_RATIO of the track's.
TRACK_GATE_BASE = 0.35        # body heights
TRACK_GATE_SPEED = 1.5        # body heights per second (brisk walk ~0.9)
TRACK_GATE_MIN_PX = 30.0
TRACK_MAX_SIZE_RATIO = 1.5
# A track unseen for this long ranks fully below one seen in the last frame
# (its position is frozen where the person disappeared).
TRACK_STALE_S = 0.3
# Trajectory trails are drawn from observed ground points only. A new trail
# segment starts (no connecting line) after a gap longer than
# TRAJECTORY_GAP_S or a step larger than body_height * (TRAJECTORY_STEP_BASE
# + TRAJECTORY_STEP_SPEED * seconds since the last point).
TRAJECTORY_GAP_S = 0.25
TRAJECTORY_STEP_BASE = 0.15
TRAJECTORY_STEP_SPEED = 2.0
TRAJECTORY_MAX_AGE_S = 4.0    # older trail points are dropped

# --- Diagnostics -------------------------------------------------------------
RECORD_FPS = 15.0             # output frame rate of recorded videos
RECORD_QUEUE = 32             # frames buffered before new frames are dropped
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
    # imgsz was 640 and run_every was 2 (boxes reused from the previous frame).
    ModelConfig(
        path="object_model.pt",
        conf=0.3,
        imgsz=480,
        smooth_alpha=0.15,
        show_depth=True,
        run_every=1,
    )
]
