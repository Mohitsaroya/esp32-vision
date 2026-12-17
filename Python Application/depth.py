import select
import socket
import sys
import time

import cv2
import numpy as np

from config import (
    ACCEPT_POLL_S,
    CAMERA_INDEX,
    CLI,
    DEBUG,
    DEPTH_IMGSZ,
    DEPTH_MODEL_PATH,
    DEVICE,
    HOST,
    MODELS,
    POSE_MODEL_PATH,
    POSE_USE_DEPTH,
    PORT,
    QUANTIZE,
    PARALLEL,
    RECORD_FPS,
    RECORD_PATH,
    RECORD_QUEUE,
    TIMING_LOG_PATH,
    TIMING_LOG_QUEUE,
    WARMUP_SHAPE,
    WEBCAM,
    WINDOW_NAME,
    build_arg_parser,
)
from models import (
    DepthEstimator,
    Detector,
    describe_environment,
    describe_model,
)
from movement import PoseMovementTracker
from receiver import FrameReceiver, WebcamFrameReceiver
from stream import configure_connection, run_stream
from telemetry import TimingLog, VideoRecorder, resolve_output_path


def report_runtime(detectors, depth_estimator, pose_tracker):
    """
    Prints the startup manifest: library versions, GPU, and every model.

    For each model it shows the file, its task, class count, size, a short
    SHA-256 fingerprint, and the device and precision it actually runs at.
    Should be called after warm-up, because Ultralytics only creates the
    underlying predictor on a model's first inference.

    Parameters:
        detectors (list[Detector]): Object detectors in use.
        depth_estimator (DepthEstimator): The depth model wrapper.
        pose_tracker (PoseMovementTracker): The pose tracker; its segmentation
            model is reported too when one is loaded.

    Returns:
        None
    """
    entries = [
        (f"detector {index}", getattr(detector, "path", None),
         getattr(detector, "model", None))
        for index, detector in enumerate(detectors, start=1)
    ]
    entries += [
        ("depth", getattr(depth_estimator, "path", None),
         getattr(depth_estimator, "model", None)),
        ("pose", getattr(pose_tracker, "path", None),
         getattr(pose_tracker, "model", None)),
        ("segmentation", getattr(pose_tracker, "segmentation_path", None),
         getattr(pose_tracker, "segmentation_model", None)),
    ]
    entries = [
        entry for entry in entries
        if entry[1] is not None and entry[2] is not None
        and hasattr(entry[2], "predictor")
    ]
    if not entries:
        return
    print("Runtime:")
    for line in describe_environment():
        print(line)
    print("Models:")
    for role, path, model in entries:
        print(describe_model(role, path, model))


def warmup_for_capture(capture, detectors, depth_estimator, pose_tracker):
    """
    Warms the models up again at a webcam's frame size if it differs.

    The default warm-up uses the ESP32-CAM's 640x480 frame. A camera with a
    different aspect ratio (e.g. 16:9) gives the models a different input
    tensor shape, which would otherwise make the first real frames slow while
    the GPU re-tunes for the new shape.

    Parameters:
        capture (cv2.VideoCapture): The opened camera.
        detectors (list[Detector]): Object detectors.
        depth_estimator (DepthEstimator): Depth model wrapper.
        pose_tracker (PoseMovementTracker): Pose tracker.

    Returns:
        tuple[int, int] | None: The camera's (height, width) if an extra
            warm-up was run, otherwise None.
    """
    get = getattr(capture, "get", None)
    if get is None:
        return None
    width = int(get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        return None
    default_height, default_width = WARMUP_SHAPE[:2]
    if height * default_width == width * default_height:
        return None  # same aspect ratio -> same input tensor shape
    shape = (height, width, 3)
    print(f"Warming up for the {width}x{height} webcam...")
    for model in [*detectors, depth_estimator, pose_tracker]:
        model.warmup(shape)
    return height, width


def connection_pending(server):
    """
    Checks, without blocking, whether a new client is waiting to connect.

    Used while a stream is running: the ESP32 only opens a new connection
    after its old one failed (e.g. it rebooted), so a pending connection
    means the current one is dead even if the socket has not timed out yet.

    Parameters:
        server (socket.socket): The listening socket.

    Returns:
        bool: True if a connection is waiting to be accepted.
    """
    try:
        readable, _, _ = select.select([server], [], [], 0)
    except (OSError, ValueError, TypeError):
        return False
    return bool(readable)


def show_waiting_screen(window_name, lines, size=WARMUP_SHAPE):
    """
    Shows a status screen and processes window events.

    Keeps the window responsive (no "Not Responding") while no camera is
    connected, and lets the user quit with "q".

    Parameters:
        window_name (str): Name of the OpenCV window.
        lines (list[str]): Text lines to show.
        size (tuple): Screen shape as (height, width, channels).

    Returns:
        bool: True if "q" was pressed.
    """
    screen = np.zeros(size, dtype=np.uint8)
    for index, line in enumerate(lines):
        cv2.putText(
            screen, line, (20, 40 + 30 * index), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 1, cv2.LINE_AA,
        )
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, screen)
    return cv2.waitKey(1) & 0xFF == ord("q")


def open_diagnostics():
    """
    Creates the timing log and video recorder requested on the command line.

    Returns:
        tuple: (timing_log, recorder); each is None when not requested.
    """
    timing_log = recorder = None
    log_path = resolve_output_path(TIMING_LOG_PATH, "timing", "logs", ".csv")
    if log_path is not None:
        timing_log = TimingLog(log_path, TIMING_LOG_QUEUE)
        print(f"Timing log: {log_path}")
    video_path = resolve_output_path(RECORD_PATH, "recording", "recordings", ".mp4")
    if video_path is not None:
        recorder = VideoRecorder(video_path, RECORD_FPS, RECORD_QUEUE)
        print(f"Recording to: {video_path}")
    return timing_log, recorder


def main():
    """
    Loads and warms up all models, then serves frames until stopped.

    In webcam mode (--webcam) frames come from the camera chosen with
    --camera (default 0). Otherwise a TCP server waits for the ESP32-CAM, runs the stream
    for each connection, and waits again after a disconnect until "q" is
    pressed or the program is interrupted.

    Returns:
        None
    """
    print(
        f"Device: {DEVICE} | quantize: {QUANTIZE} | "
        f"parallel: {PARALLEL} | debug: {DEBUG}"
    )

    detectors = [Detector(cfg) for cfg in MODELS]
    depth_estimator = DepthEstimator(DEPTH_MODEL_PATH, DEPTH_IMGSZ)
    pose_tracker = PoseMovementTracker(POSE_MODEL_PATH)

    print("Warming up models...")
    for detector in detectors:
        detector.warmup()
    depth_estimator.warmup()
    pose_tracker.warmup()
    print("Warm-up done.")
    report_runtime(detectors, depth_estimator, pose_tracker)

    need_depth = POSE_USE_DEPTH or any(cfg.show_depth for cfg in MODELS)
    frame_count = 0
    stop_server = False
    server = None
    timing_log, recorder = open_diagnostics()
    extras = {
        key: value
        for key, value in (("timing_log", timing_log), ("recorder", recorder))
        if value is not None
    }

    try:
        if WEBCAM:
            capture = cv2.VideoCapture(CAMERA_INDEX)
            if not capture.isOpened():
                capture.release()
                raise RuntimeError(
                    f"Could not open the laptop webcam (camera index {CAMERA_INDEX})."
                )
            print("Webcam connected.")
            warmup_for_capture(capture, detectors, depth_estimator, pose_tracker)
            for detector in detectors:
                detector.reset()
            depth_estimator.reset()
            pose_tracker.reset()

            receiver = WebcamFrameReceiver(capture)
            if timing_log is not None:
                timing_log.session += 1
            stop_server, frame_count = run_stream(
                receiver,
                detectors,
                pose_tracker,
                depth_estimator,
                need_depth,
                frame_count,
                "Webcam | Detection + Depth",
                **extras,
            )
        else:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((HOST, PORT))
            server.listen(2)
            # Wait for connections in short slices so the window stays
            # responsive, "q" works, and Ctrl+C is handled promptly (a
            # blocking accept() cannot be interrupted on Windows).
            server.settimeout(ACCEPT_POLL_S)
            print(f"Waiting for ESP32 on port {PORT}...")
            connections = 0
            waiting_since = time.monotonic()

            while not stop_server:
                try:
                    conn, address = server.accept()
                except socket.timeout:
                    waited = time.monotonic() - waiting_since
                    status = (
                        "Waiting for the ESP32-CAM" if connections == 0
                        else f"ESP32 disconnected - waiting to reconnect "
                             f"(connections so far: {connections})"
                    )
                    stop_server = show_waiting_screen(WINDOW_NAME, [
                        status,
                        f"Listening on {HOST}:{PORT} for {waited:.0f} s",
                        "Press q to quit",
                    ])
                    continue
                configure_connection(conn)
                connections += 1
                print(f"ESP32 connected: {address}")

                for detector in detectors:
                    detector.reset()
                depth_estimator.reset()
                pose_tracker.reset()

                receiver = FrameReceiver(conn)
                if timing_log is not None:
                    timing_log.session += 1
                stop_server, frame_count = run_stream(
                    receiver,
                    detectors,
                    pose_tracker,
                    depth_estimator,
                    need_depth,
                    frame_count,
                    WINDOW_NAME,
                    should_end=lambda: connection_pending(server),
                    **extras,
                )

                if not stop_server:
                    print("ESP32 disconnected. Waiting for reconnection...")
                    waiting_since = time.monotonic()

    except KeyboardInterrupt:
        print("Stream interrupted.")
    finally:
        if server is not None:
            server.close()
        if recorder is not None:
            recorder.close()
        if timing_log is not None:
            timing_log.close()
        cv2.destroyAllWindows()
        print("Receiver stopped.")


def check_cli(argv):
    """
    Handles --help and warns about unrecognised command-line arguments.

    Parameters:
        argv (list[str]): Command-line arguments, without the program name.

    Returns:
        None
    """
    if "-h" in argv or "--help" in argv:
        build_arg_parser().print_help()
        sys.exit(0)
    if CLI.unknown:
        print(f"Ignoring unrecognised arguments: {' '.join(CLI.unknown)}")


if __name__ == "__main__":
    check_cli(sys.argv[1:])
    main()
