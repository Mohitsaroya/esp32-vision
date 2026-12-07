import socket
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import cv2
import numpy as np

from config import (
    DEBUG,
    DEPTH_MAX_FPS,
    DISPLAY_CONF_THRESHOLD,
    PARALLEL,
    STALE_AFTER_S,
)
from models import DepthEstimator, Detection, Detector, iou
from movement import PoseMovementTracker


_CLASS_COLORS: dict[str, tuple[int, int, int]] = {}
_USED_CLASS_COLORS: set[tuple[int, int, int]] = set()


def class_color(class_name: str) -> tuple[int, int, int]:
    key = class_name
    if key not in _CLASS_COLORS:
        index = len(_CLASS_COLORS)
        saturation_levels = (255, 195, 230, 165, 215, 180, 240, 205)
        value_levels = (255, 215, 180, 240, 195)
        while True:
            hue = (index * 67) % 180
            saturation = saturation_levels[(index // 180) % len(saturation_levels)]
            value = value_levels[
                (index // (180 * len(saturation_levels))) % len(value_levels)
            ]
            hsv = np.array([[[hue, saturation, value]]], dtype=np.uint8)
            color = tuple(
                int(channel)
                for channel in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
            )
            if color not in _USED_CLASS_COLORS:
                _USED_CLASS_COLORS.add(color)
                _CLASS_COLORS[key] = color
                break
            index += 1
    return _CLASS_COLORS[key]


class DepthWorker(threading.Thread):
    """Estimate depth in a separate thread so it doesn't block detections."""

    def __init__(self, receiver, estimator, max_fps=0):
        super().__init__(daemon=True)
        self.receiver = receiver
        self.estimator = estimator
        self.min_dt = 1.0 / max_fps if max_fps else 0.0
        self.stop_event = threading.Event()

    def run(self):
        last_id = 0
        while not self.stop_event.is_set():
            frame, frame_id = self.receiver.get_new_frame(
                last_id, timeout=0.2, copy=False
            )
            if frame is None:
                if not self.receiver.running:
                    break
                continue
            last_id = frame_id

            started = time.perf_counter()
            try:
                self.estimator.run(frame)
            except Exception:
                traceback.print_exc()
                self.stop_event.wait(0.5)
                continue
            spare = self.min_dt - (time.perf_counter() - started)
            if spare > 0:
                self.stop_event.wait(spare)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=3)


def process_frame(frame, tick, detectors, pose_tracker, depth_estimator, pool):
    """Run detectors and pose tracking, then attach depth to detections."""
    tasks = [lambda detector=det: detector.run(frame)
             for det in detectors if det.due(tick)]

    if pool is not None and len(tasks) > 1:
        list(pool.map(lambda task: task(), tasks))
    else:
        for task in tasks:
            task()

    depth_map = depth_estimator.depth_map
    all_detections = []
    for detector in detectors:
        detections = [replace(detection) for detection in detector.cache]

        if depth_map is not None and detector.cfg.show_depth:
            for detection in detections:
                detection.depth = DepthEstimator.depth_in_box(
                    depth_map,
                    detection.box,
                    frame.shape,
                    detector.cfg.depth_percentile,
                )
        if detector.smoother is not None:
            detector.smoother.update(detections)

        all_detections.extend(detections)

    pose_detections = pose_tracker.run(frame, depth_map)
    pose_boxes = [detection.box for detection in pose_detections]
    all_detections = [
        detection
        for detection in all_detections
        if not is_duplicate_person_detection(detection, pose_boxes)
    ]
    all_detections.extend(pose_detections)
    return [
        detection for detection in all_detections
        if detection.conf >= DISPLAY_CONF_THRESHOLD
    ]


def is_duplicate_person_detection(detection, pose_boxes):
    if detection.label.casefold() != "person":
        return False

    x1, y1, x2, y2 = detection.box
    area = max(0, x2 - x1) * max(0, y2 - y1)
    if area == 0:
        return False

    for pose_box in pose_boxes:
        if iou(detection.box, pose_box) >= 0.35:
            return True
        px1, py1, px2, py2 = pose_box
        intersection = max(0, min(x2, px2) - max(x1, px1)) * max(
            0, min(y2, py2) - max(y1, py1)
        )
        pose_area = max(0, px2 - px1) * max(0, py2 - py1)
        smaller_area = min(area, pose_area)
        if smaller_area and intersection / smaller_area >= 0.65:
            return True
    return False


def _format_depth_label(depth):
    if depth < 1.0:
        return "D under 1 m"
    return f"D {depth:.2f} m"


class InferenceWorker(threading.Thread):
    """Run model inference on the newest available frame."""

    def __init__(self, receiver, detectors, pose_tracker, depth_estimator):
        super().__init__(daemon=True)
        self.receiver = receiver
        self.detectors = detectors
        self.pose_tracker = pose_tracker
        self.depth_estimator = depth_estimator
        self.stop_event = threading.Event()

        self.lock = threading.Lock()
        self._detections: list[Detection] = []
        self._pose_result = None
        self._stamp = 0.0
        self.fps = 0.0
        self.latency_ms = 0.0

        n_jobs = len(detectors)
        self.pool = (
            ThreadPoolExecutor(max_workers=n_jobs)
            if PARALLEL and n_jobs > 1
            else None
        )

    def snapshot(self):
        """Return detections, pose result, age, inference FPS, and latency."""
        with self.lock:
            age = time.perf_counter() - self._stamp if self._stamp else float("inf")
            return (
                self._detections,
                self._pose_result,
                age,
                self.fps,
                self.latency_ms,
            )

    def run(self):
        last_id = 0
        tick = 0
        try:
            while not self.stop_event.is_set():
                frame, frame_id = self.receiver.get_new_frame(
                    last_id, timeout=0.2, copy=False
                )
                if frame is None:
                    if not self.receiver.running:
                        break
                    continue
                last_id = frame_id

                started = time.perf_counter()
                try:
                    detections = process_frame(
                        frame,
                        tick,
                        self.detectors,
                        self.pose_tracker,
                        self.depth_estimator,
                        self.pool,
                    )
                except Exception:
                    traceback.print_exc()
                    time.sleep(0.5)
                    continue
                pose_result = getattr(self.pose_tracker, "last_result", None)
                elapsed = time.perf_counter() - started
                tick += 1

                with self.lock:
                    self._detections = detections
                    self._pose_result = pose_result
                    self._stamp = time.perf_counter()
                    self.latency_ms = elapsed * 1000
                    instant_fps = 1.0 / max(elapsed, 1e-6)
                    self.fps = (
                        instant_fps
                        if self.fps == 0
                        else 0.9 * self.fps + 0.1 * instant_fps
                    )
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=False)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=3)


def draw_detections(frame, detections, pose_result=None):
    if pose_result is not None:
        rendered = pose_result.plot(
            img=frame,
            kpt_line=True,
            labels=False,
            boxes=False,
            masks=False,
            probs=False,
        )
        frame[:] = rendered

    person_count = sum(detection.track_id is not None for detection in detections)
    person_number = 0
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        color = class_color(detection.label)
        if detection.trajectory and len(detection.trajectory) > 1:
            path = np.asarray(detection.trajectory, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [path], False, color, 2, cv2.LINE_AA)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        if detection.track_id is not None:
            person_number += 1
            name = f"P{person_number}/{person_count} {detection.movement}"
        else:
            name = detection.label
        text = name
        if detection.show_conf:
            text += f" {detection.conf:.0%}"
        if detection.depth is not None:
            text += f" | {_format_depth_label(detection.depth)}"
        if detection.travel_px is not None:
            text += f" | {detection.travel_px:.0f} px"

        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        text_y = max(y1 - 6, text_height + 4)
        cv2.rectangle(
            frame,
            (x1, text_y - text_height - 4),
            (x1 + text_width + 4, text_y + 2),
            color,
            -1,
        )
        cv2.putText(
            frame,
            text,
            (x1 + 2, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )


def draw_hud(
    frame,
    display_fps,
    inference_fps,
    inference_ms,
    detectors,
    pose_tracker,
    depth_estimator,
    receiver,
):
    cv2.putText(
        frame,
        f"Display: {display_fps:.1f} fps",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2,
    )
    cv2.putText(
        frame,
        f"Inference: {inference_fps:.1f} fps ({inference_ms:.0f} ms)",
        (10, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
    )
    y = 68
    cv2.putText(
        frame,
        f"depth: {depth_estimator.last_ms:.0f} ms",
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        1,
    )
    y += 18
    for detector_index, detector in enumerate(detectors, start=1):
        cv2.putText(
            frame,
            f"Detector {detector_index}: {detector.last_ms:.0f} ms",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
        )
        y += 18
    cv2.putText(
        frame,
        f"pose: {pose_tracker.last_ms:.0f} ms",
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        1,
    )
    y += 18
    cv2.putText(
        frame,
        f"Dropped: {receiver.dropped}/{receiver.received}",
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        1,
    )


def configure_connection(conn):
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)


def fit_frame_to_window(frame, window_width, window_height):
    frame_height, frame_width = frame.shape[:2]
    if window_width <= 0 or window_height <= 0:
        return frame

    scale = min(window_width / frame_width, window_height / frame_height)
    width = max(1, round(frame_width * scale))
    height = max(1, round(frame_height * scale))
    if width == frame_width and height == frame_height:
        resized = frame
    else:
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (width, height), interpolation=interpolation)

    canvas = np.zeros(
        (window_height, window_width) + frame.shape[2:],
        dtype=frame.dtype,
    )
    x = (window_width - width) // 2
    y = (window_height - height) // 2
    canvas[y:y + height, x:x + width] = resized
    return canvas


def run_stream(
    receiver,
    detectors,
    pose_tracker,
    depth_estimator,
    need_depth,
    frame_count,
    window_name,
):
    receiver.start()
    worker = InferenceWorker(receiver, detectors, pose_tracker, depth_estimator)
    worker.start()
    depth_worker = None
    if need_depth:
        depth_worker = DepthWorker(receiver, depth_estimator, DEPTH_MAX_FPS)
        depth_worker.start()

    stop_stream = False
    last_id = 0
    display_fps = 0.0
    last_time = time.perf_counter()
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while True:
            frame, last_id = receiver.get_new_frame(last_id, timeout=0.1)

            if frame is None:
                if not receiver.running:
                    break
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stop_stream = True
                    break
                continue

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now
            display_fps = (
                instant_fps
                if display_fps == 0
                else 0.9 * display_fps + 0.1 * instant_fps
            )

            (
                detections,
                pose_result,
                age,
                inference_fps,
                inference_ms,
            ) = worker.snapshot()
            if age <= STALE_AFTER_S:
                draw_detections(frame, detections, pose_result)

            if DEBUG:
                draw_hud(
                    frame,
                    display_fps,
                    inference_fps,
                    inference_ms,
                    detectors,
                    pose_tracker,
                    depth_estimator,
                    receiver,
                )
            _, _, window_width, window_height = cv2.getWindowImageRect(window_name)
            cv2.imshow(
                window_name,
                fit_frame_to_window(frame, window_width, window_height),
            )

            frame_count += 1
            if DEBUG and frame_count % 100 == 0:
                print(
                    f"Frames: {frame_count} | Display: {display_fps:.1f} fps | "
                    f"Inference: {inference_fps:.1f} fps "
                    f"({inference_ms:.0f} ms) | "
                    f"Dropped: {receiver.dropped}/{receiver.received}"
                )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_stream = True
                break
    finally:
        receiver.stop()
        worker.stop()
        if depth_worker is not None:
            depth_worker.stop()
        receiver.join(timeout=2)

    return stop_stream, frame_count
