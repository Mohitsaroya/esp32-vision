import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch


APP_DIR = Path(__file__).resolve().parent
WINDOW_NAME = "Camera | Detection + Depth"
LEGACY_FLAGS = ("debug", "webcam")


def build_arg_parser(add_help=True):
    """
    Builds the command-line parser for depth.py.

    Parameters:
        add_help (bool): Whether to add the -h/--help option.

    Returns:
        argparse.ArgumentParser: The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="depth.py",
        description=(
            "Object detection, pose tracking and depth estimation for an "
            "ESP32-CAM stream (or a local webcam)."
        ),
        epilog=(
            "The bare words 'debug' and 'webcam' are still accepted, "
            "e.g. 'python depth.py debug'."
        ),
        add_help=add_help,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="show the timing HUD and print periodic statistics",
    )
    parser.add_argument(
        "--webcam", action="store_true",
        help="use a local camera instead of waiting for the ESP32",
    )
    parser.add_argument(
        "--camera", type=int, default=0, metavar="INDEX",
        help="local camera index for --webcam (default: 0)",
    )
    parser.add_argument(
        "--host", default="0.0.0.0",
        help="address the ESP32 server listens on (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port", type=int, default=5001,
        help="TCP port the ESP32 connects to (default: 5001)",
    )
    parser.add_argument(
        "--timing-log", nargs="?", const="auto", default=None, metavar="CSV",
        help=(
            "write per-frame timings to a CSV file (default name: "
            "logs/timing_<date>_<time>.csv)"
        ),
    )
    parser.add_argument(
        "--record", nargs="?", const="auto", default=None, metavar="VIDEO",
        help=(
            "record the annotated video (default name: "
            "recordings/recording_<date>_<time>.mp4; use .avi for MJPG)"
        ),
    )
    parser.add_argument(
        "--no-sync", dest="sync", action="store_false",
        help=(
            "draw overlays on the newest camera frame instead of the frame "
            "they were computed from (previous behaviour)"
        ),
    )
    return parser


def parse_cli(argv=None):
    """
    Parses command-line options without failing on unrecognised arguments.

    Unrecognised arguments are kept in the result's ``unknown`` list instead of
    raising, so importing this module from other tools (e.g. a test runner
    with its own arguments) never exits the process.

    Parameters:
        argv (list[str] | None): Arguments to parse; None uses sys.argv[1:].

    Returns:
        argparse.Namespace: Parsed options plus an ``unknown`` list.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    legacy = {word for word in argv if word in LEGACY_FLAGS}
    rest = [word for word in argv if word not in LEGACY_FLAGS]
    args, unknown = build_arg_parser(add_help=False).parse_known_args(rest)
    args.debug = args.debug or "debug" in legacy
    args.webcam = args.webcam or "webcam" in legacy
    args.unknown = unknown
    return args


CLI = parse_cli()
HOST = CLI.host
PORT = CLI.port
DEBUG = CLI.debug
WEBCAM = CLI.webcam
CAMERA_INDEX = CLI.camera
TIMING_LOG_PATH = CLI.timing_log   # None (off), "auto", or a file path
RECORD_PATH = CLI.record           # None (off), "auto", or a file path

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
# Ultralytics >= 8.4 precision argument: "16" -> FP16 on CUDA. Ultralytics
# itself forces FP32 on CPU. depth.py prints the precision each model actually
# runs at after warm-up, so this can be verified on the target machine.
QUANTIZE = "16" if DEVICE != "cpu" else None
PARALLEL = DEVICE != "cpu"
if DEVICE != "cpu":
    torch.backends.cudnn.benchmark = True

DEFAULT_IMGSZ = 640
# Blank image used for model warm-up: the ESP32-CAM's VGA frame size. A
# webcam with a different aspect ratio gets an extra warm-up at its own size.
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
SYNC_OVERLAY = CLI.sync  # True unless --no-sync is given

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
TIMING_LOG_QUEUE = 2048       # rows buffered before new rows are dropped
RECORD_FPS = 15.0             # output frame rate of --record videos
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
