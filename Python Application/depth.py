import select
import socket
import time

import cv2
import numpy as np

from config import (
    ACCEPT_POLL_S,
    CAMERA_INDEX,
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
    RECORD,
    RECORD_FPS,
    RECORD_QUEUE,
    TIMING_LOG,
    WARMUP_SHAPE,
    WEBCAM,
    WINDOW_NAME,
)
from models import DepthEstimator, Detector, describe_runtime
from movement import PoseMovementTracker
from receiver import FrameReceiver, WebcamFrameReceiver
from stream import configure_connection, run_stream
from telemetry import TimingLog, VideoRecorder, output_path


def report_runtime(detectors, depth_estimator, pose_tracker):
    """
    Prints the device and precision each loaded model actually runs at.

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
    for role, path, model in entries:
        if path is not None and model is not None and hasattr(model, "predictor"):
            print(f"  {role}: {path} -> {describe_runtime(model)}")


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
    if TIMING_LOG:
        timing_log = TimingLog(output_path("timing", "logs", ".csv"))
        print(f"Timing log: {timing_log.path}")
    if RECORD:
        recorder = VideoRecorder(
            output_path("recording", "recordings", ".mp4"), RECORD_FPS, RECORD_QUEUE
        )
        print(f"Recording to: {recorder.path}")
    return timing_log, recorder


def main():
    """
    Loads and warms up all models, then serves frames until stopped.

    In webcam mode (the "webcam" command-line word) frames come from camera
    CAMERA_INDEX. Otherwise a TCP server waits for the ESP32-CAM, runs the stream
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
            for detector in detectors:
                detector.reset()
            depth_estimator.reset()
            pose_tracker.reset()

            receiver = WebcamFrameReceiver(capture)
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


if __name__ == "__main__":
    main()
