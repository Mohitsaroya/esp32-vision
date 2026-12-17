"""End-to-end overlay-latency benchmark for the depth.py pipeline.

Runs the application's real receiver, InferenceWorker, DepthWorker and
run_stream() against a simulated camera, with only the OpenCV window calls
stubbed out.  The simulated camera translates a still image containing people
left/right at a known speed, and stamps every frame's index into pixel (0, 0)
so the harness can tell which camera frame is on screen and which camera frame
each overlay was computed from.

Metrics (all on the PC side; the ESP32's own capture/transmit latency is not
visible here):
  overlay_vs_frame_offset_*  how many frames / ms older the overlay's source
                             frame is than the frame it is drawn on (trailing)
  displayed_frame_age_ms     time from frame arrival to it being shown
  person_box_error_vs_same_frame_detection_px
                             drawn person box vs. what the pose model reports
                             on that exact displayed frame (lag + smoothing)

Usage (from the "Python Application" folder):
  python Testing/latency_benchmark.py . run1 [seconds] [camera_fps] [speed_px_s]
Set BENCH_SYNC=0 to measure the previous "newest frame" overlay mode.
"""
import json
import statistics
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

APP = Path(sys.argv[1]).resolve()
LABEL = sys.argv[2]
SECONDS = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
CAMERA_FPS = float(sys.argv[4]) if len(sys.argv) > 4 else 15.0
SPEED = float(sys.argv[5]) if len(sys.argv) > 5 else 120.0
AMPLITUDE = 120.0
from ultralytics.utils import ASSETS  # noqa: E402

IMAGE = str(ASSETS / "zidane.jpg")

sys.path.insert(0, str(APP))
sys.argv = [sys.argv[0]]  # keep config's argv flags (debug/webcam) off
import os
os.chdir(APP)

import config  # noqa: E402
import stream  # noqa: E402
from models import DepthEstimator, Detector  # noqa: E402
from movement import PoseMovementTracker  # noqa: E402
from receiver import WebcamFrameReceiver  # noqa: E402

if os.environ.get("BENCH_SYNC") is not None:
    stream.SYNC_OVERLAY = bool(int(os.environ["BENCH_SYNC"]))

BASE = cv2.resize(cv2.imread(IMAGE), (640, 480))


def shift_at(t):
    """Triangle wave: walk A -> B -> A at SPEED px/s, +-AMPLITUDE px."""
    period = 4 * AMPLITUDE / SPEED
    phase = (t % period) / period
    return AMPLITUDE * (4 * phase - 1 if phase < 0.5 else 3 - 4 * phase)


def make_frame(index, dx):
    matrix = np.float32([[1, 0, dx], [0, 1, 0]])
    frame = cv2.warpAffine(BASE, matrix, (640, 480), borderMode=cv2.BORDER_REPLICATE)
    frame[0, 0, 0] = index % 256
    frame[0, 0, 1] = (index // 256) % 256
    return frame


def stamp_of(frame):
    return int(frame[0, 0, 0]) + 256 * int(frame[0, 0, 1])


class FakeCapture:
    def __init__(self):
        self.index = 0
        self.start = None
        self.capture_time = {}
        self.shift = {}

    def read(self):
        if self.start is None:
            self.start = time.perf_counter()
        due = self.start + self.index / CAMERA_FPS
        delay = due - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        elapsed = time.perf_counter() - self.start
        if elapsed > SECONDS:
            return False, None
        dx = shift_at(self.index / CAMERA_FPS)
        index = self.index + 1  # receiver ids start at 1
        frame = make_frame(index, dx)
        self.capture_time[index] = time.perf_counter()
        self.shift[index] = dx
        self.index += 1
        return True, frame

    def release(self):
        pass


class Tagged(list):
    src = None


def main():
    detectors = [Detector(cfg) for cfg in config.MODELS]
    depth_estimator = DepthEstimator(config.DEPTH_MODEL_PATH, config.DEPTH_IMGSZ)
    pose_tracker = PoseMovementTracker(config.POSE_MODEL_PATH)
    for d in detectors:
        d.warmup()
    depth_estimator.warmup()
    pose_tracker.warmup()

    # Reference: pose-box centres on the unshifted frame.
    ref = pose_tracker.model.predict(BASE, imgsz=640, conf=config.POSE_CONF, verbose=False)[0]
    ref_centers = [((b[0] + b[2]) / 2) for b in ref.boxes.xyxy.cpu().numpy()]
    pose_tracker.reset()

    capture = FakeCapture()
    receiver = WebcamFrameReceiver(capture)

    samples = []          # one per rendered overlay
    shown = {"frames": 0, "overlay": 0}
    inferred = {"count": 0}
    timing = {"det": [], "pose": [], "depth": [], "cycle": [], "track": []}
    original_process = stream.process_frame
    original_draw = stream.draw_detections

    def process_wrapper(frame, *args, **kwargs):
        src = stamp_of(frame)
        t0 = time.perf_counter()
        result = original_process(frame, *args, **kwargs)
        timing["cycle"].append((time.perf_counter() - t0) * 1000)
        timing["det"].append(detectors[0].last_ms if detectors else 0.0)
        timing["pose"].append(pose_tracker.last_ms)
        timing["depth"].append(depth_estimator.last_ms)
        if hasattr(pose_tracker, "last_track_ms"):
            timing["track"].append(pose_tracker.last_track_ms)
        inferred["count"] += 1
        tagged = Tagged(result)
        tagged.src = src
        return tagged

    def draw_wrapper(frame, detections, pose_result=None, *args, **kwargs):
        now = time.perf_counter()
        shown_index = stamp_of(frame)
        src = getattr(detections, "src", None)
        shown["overlay"] += 1
        if src is not None and shown_index in capture.capture_time and src in capture.capture_time:
            expected = [c + capture.shift[shown_index] for c in ref_centers]
            errors = []
            for det in detections:
                if det.track_id is None:
                    continue
                cx = (det.box[0] + det.box[2]) / 2
                errors.append(float(min(abs(cx - e) for e in expected)))
            centers = [float((det.box[0] + det.box[2]) / 2)
                       for det in detections if det.track_id is not None]
            samples.append({
                "shown": shown_index,
                "centers": centers,
                "offset_frames": shown_index - src,
                "offset_ms": (capture.capture_time[shown_index] - capture.capture_time[src]) * 1000,
                "age_ms": (now - capture.capture_time[shown_index]) * 1000,
                "result_age_ms": (now - capture.capture_time[src]) * 1000,
                "box_err_px": max(errors) if errors else None,
                "t": now,
            })
        return original_draw(frame, detections, pose_result, *args, **kwargs)

    def imshow(*_):
        shown["frames"] += 1

    with patch.object(stream, "process_frame", process_wrapper), patch.object(
        stream, "draw_detections", draw_wrapper
    ), patch.object(stream.cv2, "namedWindow"), patch.object(
        stream.cv2, "imshow", imshow
    ), patch.object(stream.cv2, "waitKey", return_value=-1), patch.object(
        stream.cv2, "getWindowImageRect", return_value=(0, 0, 640, 480)
    ), patch.object(stream.cv2, "destroyAllWindows", create=True):
        t0 = time.perf_counter()
        stream.run_stream(
            receiver, detectors, pose_tracker, depth_estimator,
            True, 0, "bench",
        )
        wall = time.perf_counter() - t0

    # Reference: what the same pose model (same imgsz) reports on the exact
    # displayed frame.  Error vs this isolates latency + smoothing error from
    # the detector's own noise.
    pose_imgsz = getattr(config, "POSE_IMGSZ", 640)
    ref_cache = {}
    for sample in samples:
        index = sample["shown"]
        if index not in ref_cache:
            frame = make_frame(index, capture.shift[index])
            result = pose_tracker.model.predict(
                frame, imgsz=pose_imgsz, conf=config.POSE_CONF, classes=[0], verbose=False)[0]
            ref_cache[index] = [float((b[0] + b[2]) / 2) for b in result.boxes.xyxy.cpu().numpy()]
        refs = ref_cache[index]
        errors = [min(abs(c - r) for r in refs) for c in sample["centers"]] if refs else []
        sample["lag_err_px"] = max(errors) if errors else None

    def stats(values):
        values = [v for v in values if v is not None]
        if not values:
            return None
        values = sorted(values)
        return {
            "mean": round(statistics.fmean(values), 1),
            "p50": round(values[len(values) // 2], 1),
            "p95": round(values[int(len(values) * 0.95) - 1 if len(values) > 1 else 0], 1),
        }

    report = {
        "label": LABEL,
        "seconds": round(wall, 1),
        "camera_fps": round(receiver.received / wall, 1),
        "camera_frames": receiver.received,
        "inferred_frames": inferred["count"],
        "skipped_by_inference": receiver.received - inferred["count"],
        "inference_fps": round(inferred["count"] / wall, 1),
        "rendered_fps": round(shown["frames"] / wall, 1),
        "rendered_frames": shown["frames"],
        "frames_with_overlay": shown["overlay"],
        "detector_ms": stats(timing["det"]),
        "pose_ms": stats(timing["pose"]),
        "depth_ms": stats(timing["depth"]),
        "tracking_ms": stats(timing["track"]),
        "inference_cycle_ms": stats(timing["cycle"]),
        "overlay_vs_frame_offset_frames": stats([s["offset_frames"] for s in samples]),
        "overlay_vs_frame_offset_ms": stats([s["offset_ms"] for s in samples]),
        "displayed_frame_age_ms": stats([s["age_ms"] for s in samples]),
        "overlay_result_age_ms": stats([s["result_age_ms"] for s in samples]),
        "person_box_error_vs_static_ref_px": stats([s["box_err_px"] for s in samples]),
        "person_box_error_vs_same_frame_detection_px": stats([s["lag_err_px"] for s in samples]),
        "motion_speed_px_s": SPEED,
    }
    print(json.dumps(report, indent=1, default=float))
    out = APP / f"latency_{LABEL}.json"
    out.write_text(json.dumps(report, indent=1, default=float))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
