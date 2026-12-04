import socket

import cv2

from config import (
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
    WEBCAM,
    WINDOW_NAME,
)
from models import DepthEstimator, Detector
from movement import PoseMovementTracker
from receiver import FrameReceiver, WebcamFrameReceiver
from stream import configure_connection, run_stream


def main():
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

    need_depth = POSE_USE_DEPTH or any(cfg.show_depth for cfg in MODELS)
    frame_count = 0
    stop_server = False
    server = None

    try:
        if WEBCAM:
            capture = cv2.VideoCapture(0)
            if not capture.isOpened():
                capture.release()
                raise RuntimeError("Could not open the laptop webcam (camera index 0).")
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
            )
        else:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((HOST, PORT))
            server.listen(2)
            print(f"Waiting for ESP32 on port {PORT}...")

            while not stop_server:
                conn, address = server.accept()
                configure_connection(conn)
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
                )

                if not stop_server:
                    print("ESP32 disconnected. Waiting for reconnection...")

    except KeyboardInterrupt:
        print("Stream interrupted.")
    finally:
        if server is not None:
            server.close()
        cv2.destroyAllWindows()
        print("Receiver stopped.")


if __name__ == "__main__":
    main()
