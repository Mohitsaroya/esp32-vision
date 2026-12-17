"""Optional diagnostics: per-frame timing CSV log and annotated video recording.

Both write from their own background thread through a bounded queue, so a
slow disk can never stall inference or the display: when the queue is full,
new items are dropped and counted instead.
"""
import csv
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from config import APP_DIR


def default_output_path(kind, folder, extension):
    """
    Builds a timestamped output path inside the application folder.

    Parameters:
        kind (str): File name prefix, e.g. "timing".
        folder (str): Sub-folder of the application folder, e.g. "logs".
        extension (str): File extension including the dot, e.g. ".csv".

    Returns:
        Path: e.g. <app>/logs/timing_20261217_013000.csv
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return APP_DIR / folder / f"{kind}_{stamp}{extension}"


def resolve_output_path(value, kind, folder, extension):
    """
    Turns a --timing-log / --record value into a path, creating its folder.

    Parameters:
        value (str | None): None (disabled), "auto", or a file path.
        kind (str): Prefix for automatic names.
        folder (str): Sub-folder for automatic names.
        extension (str): Extension for automatic names.

    Returns:
        Path | None: The output path, or None when disabled.
    """
    if not value:
        return None
    path = default_output_path(kind, folder, extension) if value == "auto" else Path(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class ResourceMonitor:
    """
    Samples process memory and GPU memory at most once per interval.
    """

    def __init__(self, interval_s=1.0):
        """
        Creates a monitor; the first call to sample() measures immediately.

        Parameters:
            interval_s (float): Minimum seconds between measurements.
        """
        self.interval_s = interval_s
        self._last_time = None
        self._last = {}
        try:
            import psutil
            self._process = psutil.Process(os.getpid())
        except Exception:
            self._process = None
        try:
            import torch
            self._torch = torch if torch.cuda.is_available() else None
        except Exception:
            self._torch = None

    def sample(self, now=None):
        """
        Returns current memory figures, re-measuring if the interval passed.

        Parameters:
            now (float | None): Current time.perf_counter() value.

        Returns:
            dict: rss_mb (process resident memory), threads, and, on a CUDA
                machine, vram_alloc_mb and vram_reserved_mb.
        """
        now = time.perf_counter() if now is None else now
        if self._last_time is not None and now - self._last_time < self.interval_s:
            return self._last
        self._last_time = now
        values = {"threads": threading.active_count()}
        if self._process is not None:
            try:
                values["rss_mb"] = round(self._process.memory_info().rss / 2**20, 1)
            except Exception:
                pass
        if self._torch is not None:
            values["vram_alloc_mb"] = round(self._torch.cuda.memory_allocated() / 2**20, 1)
            values["vram_reserved_mb"] = round(self._torch.cuda.memory_reserved() / 2**20, 1)
        self._last = values
        return values


class TimingLog:
    """
    Writes one CSV row per inference cycle and per displayed frame.

    Rows have an ``event`` column ("inference" or "display"); columns that do
    not apply to an event are left empty. Times are seconds since the log was
    opened, so rows can be lined up across threads.
    """

    FIELDS = [
        "event", "session", "t_s", "frame_id", "frame_arrival_s",
        "inference_start_s", "inference_end_s", "cycle_ms",
        "detector_ms", "pose_ms", "tracking_ms", "segmentation_ms",
        "depth_ms", "depth_age_ms", "people", "detections",
        "source_frame_id", "frame_age_ms", "overlay_offset_ms",
        "display_fps", "inference_fps", "camera_fps",
        "rss_mb", "threads", "vram_alloc_mb", "vram_reserved_mb",
    ]

    def __init__(self, path, queue_size=2048):
        """
        Opens the log and starts its writer thread.

        Parameters:
            path (str | Path): CSV file to write (overwritten).
            queue_size (int): Rows buffered before new rows are dropped.
        """
        self.path = Path(path)
        self.t0 = time.perf_counter()
        self.session = 0
        self.rows = 0
        self.dropped = 0
        self._queue = queue.Queue(maxsize=queue_size)
        self._handle = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def rel(self, timestamp):
        """
        Converts a time.perf_counter() value to seconds since the log opened.

        Parameters:
            timestamp (float | None): perf_counter value.

        Returns:
            float | None: Relative seconds rounded to 0.1 ms, or None.
        """
        if timestamp is None:
            return None
        return round(timestamp - self.t0, 4)

    def log(self, event, **values):
        """
        Queues a row without blocking; drops it if the queue is full.

        Parameters:
            event (str): "inference" or "display".
            **values: Column values; unknown keys are ignored.

        Returns:
            None
        """
        row = {key: values[key] for key in self.FIELDS if key in values}
        row["event"] = event
        row["session"] = self.session
        row.setdefault("t_s", self.rel(time.perf_counter()))
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def _run(self):
        """
        Writer thread: writes queued rows until close() is called.

        Returns:
            None
        """
        while True:
            row = self._queue.get()
            if row is None:
                break
            self._writer.writerow(row)
            self.rows += 1
            if self._queue.empty():
                self._handle.flush()

    def close(self):
        """
        Writes the remaining rows and closes the file.

        Returns:
            None
        """
        self._queue.put(None)
        self._thread.join(timeout=5)
        self._handle.close()
        print(f"Timing log: {self.rows} rows written to {self.path}"
              + (f" ({self.dropped} dropped)" if self.dropped else ""))


class VideoRecorder:
    """
    Records displayed (annotated) frames to a video file at a constant rate.

    Frames arrive at a variable rate (in synchronised mode, at the inference
    rate). Each frame is written as many times as output-frame slots have
    passed since the previous one, so the video plays back in real time.
    """

    def __init__(self, path, fps=15.0, queue_size=32, max_repeat_s=5.0):
        """
        Starts the writer thread; the file is opened on the first frame.

        Parameters:
            path (str | Path): Output file; ".avi" uses MJPG, anything else
                mp4v.
            fps (float): Output frame rate.
            queue_size (int): Frames buffered before new frames are dropped.
            max_repeat_s (float): Longest stall filled by repeating a frame.
        """
        self.path = Path(path)
        self.fps = float(fps)
        self.max_repeat = max(1, int(max_repeat_s * self.fps))
        self.submitted = 0
        self.dropped = 0
        self.written = 0
        self.error = None
        self._writer = None
        self._size = None
        self._t0 = None
        self._queue = queue.Queue(maxsize=queue_size)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame, timestamp):
        """
        Queues a frame without blocking; drops it if the queue is full.

        The frame must not be modified afterwards (the display passes frames
        it no longer uses).

        Parameters:
            frame (np.ndarray): BGR image as displayed (before window scaling).
            timestamp (float): time.perf_counter() value when it was shown.

        Returns:
            None
        """
        if self.error is not None:
            return
        try:
            self._queue.put_nowait((frame, timestamp))
            self.submitted += 1
        except queue.Full:
            self.dropped += 1

    def _open(self, frame):
        """
        Opens the video file using the first frame's size.

        Parameters:
            frame (np.ndarray): First frame.

        Returns:
            None
        """
        height, width = frame.shape[:2]
        codec = "MJPG" if self.path.suffix.lower() == ".avi" else "mp4v"
        writer = cv2.VideoWriter(
            str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, (width, height)
        )
        if not writer.isOpened():
            self.error = f"could not open {self.path} for writing ({codec})"
            print(f"Recording disabled: {self.error}")
            return
        self._writer = writer
        self._size = (width, height)

    def _run(self):
        """
        Writer thread: encodes queued frames until close() is called.

        Returns:
            None
        """
        while True:
            item = self._queue.get()
            if item is None:
                break
            frame, timestamp = item
            if self._writer is None and self.error is None:
                self._open(frame)
                self._t0 = timestamp
            if self._writer is None:
                continue
            if (frame.shape[1], frame.shape[0]) != self._size:
                frame = cv2.resize(frame, self._size)
            slot = int((timestamp - self._t0) * self.fps)
            repeats = min(self.max_repeat, slot + 1 - self.written)
            if self.written == 0:
                repeats = max(1, repeats)
            for _ in range(max(0, repeats)):
                self._writer.write(frame)
                self.written += 1
            if repeats > 0 and slot + 1 > self.written:
                self.written = slot + 1  # stall longer than max_repeat_s

    def close(self):
        """
        Finishes writing queued frames and closes the file.

        Returns:
            None
        """
        self._queue.put(None)
        self._thread.join(timeout=10)
        if self._writer is not None:
            self._writer.release()
            print(f"Recording: {self.written} frames ({self.written / self.fps:.1f} s) "
                  f"written to {self.path}"
                  + (f" ({self.dropped} frames dropped)" if self.dropped else ""))
