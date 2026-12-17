"""Optional diagnostics: per-frame timing CSV log and annotated video recording.

Both write from their own background thread through a bounded queue, so a
slow disk can never stall inference or the display: when the queue is full,
new items are dropped and counted instead.
"""
import csv
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from config import APP_DIR


def output_path(kind, folder, extension):
    """
    Builds a timestamped output path in a sub-folder of the app, creating it.

    Parameters:
        kind (str): File name prefix, e.g. "timing".
        folder (str): Sub-folder of the application folder, e.g. "logs".
        extension (str): File extension including the dot, e.g. ".csv".

    Returns:
        Path: e.g. <app>/logs/timing_20261217_013000.csv
    """
    path = APP_DIR / folder / f"{kind}_{datetime.now():%Y%m%d_%H%M%S}{extension}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class TimingLog:
    """
    Writes one CSV row per displayed frame from a background thread.

    Columns:
        t_s               seconds since the log was opened
        frame_id          camera frame shown
        frames_skipped    camera frames between this and the previous shown one
        frame_age_ms      frame arrival on the PC -> shown on screen
        overlay_offset_ms how much older the overlay's frame is (0 when synced)
        inference_ms      whole inference cycle for the overlay
        detector_ms, pose_ms, tracking_ms, depth_ms   model / step timings
        depth_age_ms      how much older the depth map's frame was (>= 0)
        people            people shown
        display_fps, camera_fps
        vram_mb           GPU memory allocated by PyTorch (empty on CPU)

    Rows are queued without blocking; if the disk falls behind, rows are
    dropped and counted instead of slowing the display.
    """

    FIELDS = [
        "t_s", "frame_id", "frames_skipped", "frame_age_ms", "overlay_offset_ms",
        "inference_ms", "detector_ms", "pose_ms", "tracking_ms", "depth_ms",
        "depth_age_ms", "people", "display_fps", "camera_fps", "vram_mb",
    ]

    def __init__(self, path, queue_size=2048):
        """
        Opens the CSV file and starts the writer thread.

        Parameters:
            path (str | Path): File to write (overwritten).
            queue_size (int): Rows buffered before new rows are dropped.
        """
        self.path = Path(path)
        self.t0 = time.perf_counter()
        self.rows = 0
        self.dropped = 0
        self._last_frame_id = None
        self._queue = queue.Queue(maxsize=queue_size)
        self._handle = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._handle)
        self._writer.writerow(self.FIELDS)
        self._cuda = _cuda_module()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def log(self, now, frame_id, **values):
        """
        Queues one row for a displayed frame.

        Parameters:
            now (float): time.perf_counter() value when the frame was shown.
            frame_id (int): ID of the camera frame shown.
            **values: Remaining columns by name; unknown names are ignored and
                missing ones are left empty.

        Returns:
            None
        """
        skipped = 0
        if self._last_frame_id is not None and frame_id > self._last_frame_id:
            skipped = frame_id - self._last_frame_id - 1
        self._last_frame_id = frame_id
        values.update(t_s=round(now - self.t0, 3), frame_id=frame_id, frames_skipped=skipped)
        if self._cuda is not None:
            values["vram_mb"] = round(self._cuda.memory_allocated() / 2**20, 1)
        row = [_format(values.get(field)) for field in self.FIELDS]
        row[0] = values["t_s"]  # keep millisecond resolution for time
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


def _format(value):
    """
    Formats a CSV cell: empty for None, one decimal place for floats.

    Parameters:
        value (object): Cell value.

    Returns:
        object: The value to write.
    """
    if value is None:
        return ""
    if isinstance(value, float):
        return round(value, 1)
    return value


def _cuda_module():
    """
    Returns torch.cuda if a GPU is in use, otherwise None.

    Returns:
        module | None: torch.cuda or None.
    """
    try:
        import torch
        return torch.cuda if torch.cuda.is_available() else None
    except Exception:
        return None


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
