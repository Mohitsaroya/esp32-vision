import socket
import struct
import threading
import time

import cv2
import numpy as np

from config import SOCKET_TIMEOUT_S


JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


def is_complete_jpeg(data) -> bool:
    """
    Checks whether a buffer holds a complete JPEG image.

    Trailing zero padding after the end-of-image marker is allowed.

    Parameters:
        data (bytes | bytearray): Raw image data.

    Returns:
        bool: True if the data starts with the JPEG start marker and ends with
            the end marker, False otherwise.
    """
    if len(data) < 4 or bytes(data[:2]) != JPEG_SOI:
        return False
    tail = bytes(data[-16:]).rstrip(b"\x00")
    return tail.endswith(JPEG_EOI)


class FrameReceiver:
    """
    Receives and decodes length-prefixed JPEG frames from the ESP32 over TCP.

    A reader thread receives frames into a single "latest JPEG" slot and a
    decoder thread decodes whatever is newest, so a slow consumer never works
    through a backlog of old frames.
    """
    def __init__(self, conn):
        """
        Prepares the receiver for a connected socket. Threads start with start().

        Parameters:
            conn (socket.socket): Connected socket from the ESP32.
        """
        self.conn = conn
        conn.settimeout(SOCKET_TIMEOUT_S)

        self.cond = threading.Condition()
        self.frame = None
        self.frame_id = 0
        self.frame_time = None
        self.running = True

        # Single-slot "latest JPEG" buffer: the reader overwrites it, so the
        # decoder always picks the newest frame and never works through a
        # backlog of stale ones.
        self.raw_cond = threading.Condition()
        self.raw = None
        self.raw_id = 0
        self.raw_time = None
        self.eof = False

        self.received = 0
        self.dropped = 0
        self.superseded = 0  # JPEGs replaced by a newer one before decoding

        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.decoder = threading.Thread(target=self._decode_loop, daemon=True)

    def start(self):
        """
        Starts the reader and decoder threads.

        Returns:
            None
        """
        self.reader.start()
        self.decoder.start()

    def _recv_exact(self, size):
        """
        Reads exactly the requested number of bytes from the socket.

        Parameters:
            size (int): Number of bytes to read.

        Returns:
            bytearray | None: The data, or None if the connection closed first.
        """
        buf = bytearray(size)
        view = memoryview(buf)
        received = 0
        while received < size:
            count = self.conn.recv_into(view[received:], size - received)
            if count == 0:
                return None
            received += count
        return buf

    def _read_loop(self):
        """
        Reader thread: receives frames and stores the newest one.

        Each frame is a 4-byte big-endian length followed by the JPEG data. The
        loop stops on disconnect, socket error, an invalid length, or stop().

        Returns:
            None
        """
        try:
            while not self.eof:
                header = self._recv_exact(4)
                if header is None:
                    print("ESP32 disconnected.")
                    break

                size = struct.unpack("!I", header)[0]
                if size == 0 or size > 2_000_000:
                    print("Invalid frame size:", size)
                    break

                jpeg = self._recv_exact(size)
                if jpeg is None:
                    break

                self.received += 1
                arrived = time.perf_counter()
                with self.raw_cond:
                    self.raw = jpeg
                    self.raw_time = arrived
                    self.raw_id += 1
                    self.raw_cond.notify()
        except OSError as error:
            if not self.eof:
                print("Receiver error:", error)
        finally:
            with self.raw_cond:
                self.eof = True
                self.raw_cond.notify_all()

    def _decode_loop(self):
        """
        Decoder thread: decodes the newest JPEG and publishes it as a frame.

        Incomplete or undecodable JPEGs are counted as dropped. Frames are
        flipped vertically to match the camera's mounting (equivalent to the
        earlier 180-degree rotation followed by a horizontal mirror).

        Returns:
            None
        """
        last = 0
        try:
            while True:
                with self.raw_cond:
                    self.raw_cond.wait_for(
                        lambda: self.raw_id != last or self.eof
                    )
                    if self.raw_id == last:
                        break
                    self.superseded += max(0, self.raw_id - last - 1)
                    jpeg, last = self.raw, self.raw_id
                    arrived = self.raw_time

                if not is_complete_jpeg(jpeg):
                    self.dropped += 1
                    continue

                frame = cv2.imdecode(
                    np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if frame is None:
                    self.dropped += 1
                    continue

                # The camera is mounted upside down and mirrored: rotating
                # 180 degrees and then mirroring left-right equals a single
                # vertical flip (one pass and one allocation instead of two).
                frame = cv2.flip(frame, 0)

                with self.cond:
                    self.frame = frame
                    self.frame_time = (
                        arrived if arrived is not None else time.perf_counter()
                    )
                    self.frame_id += 1
                    self.cond.notify_all()
        finally:
            with self.cond:
                self.running = False
                self.cond.notify_all()

    def get_new_frame(self, last_id, timeout=None, copy=True):
        """
        Waits for a frame newer than the one the caller already has.

        Parameters:
            last_id (int): ID of the caller's most recent frame (0 for none).
            timeout (float | None): Maximum seconds to wait; None waits forever.
            copy (bool): Return a copy that the caller may modify.

        Returns:
            tuple: (frame, frame_id); frame is None on timeout or end of stream.
        """
        frame, frame_id, _ = self.get_new_frame_info(last_id, timeout, copy)
        return frame, frame_id

    def get_new_frame_info(self, last_id, timeout=None, copy=True):
        """
        Waits for a newer frame and returns it with its arrival time.

        The arrival time is when the complete JPEG was received from the ESP32,
        the earliest point at which the PC knows the frame exists.

        Parameters:
            last_id (int): ID of the caller's most recent frame (0 for none).
            timeout (float | None): Maximum seconds to wait; None waits forever.
            copy (bool): Return a copy that the caller may modify.

        Returns:
            tuple: (frame, frame_id, captured_at); (None, last_id, None) on
                timeout or end of stream.
        """
        with self.cond:
            self.cond.wait_for(
                lambda: self.frame_id != last_id or not self.running,
                timeout=timeout,
            )
            if self.frame_id == last_id:
                return None, last_id, None
            frame = self.frame.copy() if copy else self.frame
            return frame, self.frame_id, self.frame_time

    def stop(self):
        """
        Stops receiving and closes the socket.

        Returns:
            None
        """
        with self.raw_cond:
            self.eof = True
            self.raw_cond.notify_all()
        try:
            self.conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.conn.close()

    def join(self, timeout=2):
        """
        Waits for the reader and decoder threads to finish.

        Parameters:
            timeout (float): Maximum seconds to wait for each thread.

        Returns:
            None
        """
        self.reader.join(timeout)
        self.decoder.join(timeout)


class WebcamFrameReceiver:
    """
    Reads frames from a local camera (cv2.VideoCapture) in a background thread.

    Offers the same interface as FrameReceiver, so the rest of the
    application works with either source.
    """
    def __init__(self, capture):
        """
        Prepares the receiver for an opened capture. The thread starts with start().

        Parameters:
            capture (cv2.VideoCapture): An opened camera capture.
        """
        self.capture = capture
        self.cond = threading.Condition()
        self.frame = None
        self.frame_id = 0
        self.frame_time = None
        self.running = True
        self.received = 0
        self.dropped = 0
        self.superseded = 0
        self.stop_event = threading.Event()
        self.reader = threading.Thread(target=self._read_loop, daemon=True)

    def start(self):
        """
        Starts the capture thread.

        Returns:
            None
        """
        self.reader.start()

    def _read_loop(self):
        """
        Capture thread: reads frames and publishes the newest one with its time.

        Stops when a read fails or stop() is called.

        Returns:
            None
        """
        try:
            while not self.stop_event.is_set():
                ok, frame = self.capture.read()
                if not ok:
                    if not self.stop_event.is_set():
                        print("Webcam capture failed.")
                    break
                captured = time.perf_counter()
                with self.cond:
                    self.frame = frame
                    self.frame_time = captured
                    self.frame_id += 1
                    self.received += 1
                    self.cond.notify_all()
        finally:
            with self.cond:
                self.running = False
                self.cond.notify_all()

    def get_new_frame(self, last_id, timeout=None, copy=True):
        """
        Waits for a frame newer than the one the caller already has.

        Parameters:
            last_id (int): ID of the caller's most recent frame (0 for none).
            timeout (float | None): Maximum seconds to wait; None waits forever.
            copy (bool): Return a copy that the caller may modify.

        Returns:
            tuple: (frame, frame_id); frame is None on timeout or end of stream.
        """
        frame, frame_id, _ = self.get_new_frame_info(last_id, timeout, copy)
        return frame, frame_id

    def get_new_frame_info(self, last_id, timeout=None, copy=True):
        """
        Waits for a newer frame and returns it with its capture time.

        Parameters:
            last_id (int): ID of the caller's most recent frame (0 for none).
            timeout (float | None): Maximum seconds to wait; None waits forever.
            copy (bool): Return a copy that the caller may modify.

        Returns:
            tuple: (frame, frame_id, captured_at); (None, last_id, None) on
                timeout or end of stream.
        """
        with self.cond:
            self.cond.wait_for(
                lambda: self.frame_id != last_id or not self.running,
                timeout=timeout,
            )
            if self.frame_id == last_id:
                return None, last_id, None
            frame = self.frame.copy() if copy else self.frame
            return frame, self.frame_id, self.frame_time

    def stop(self):
        """
        Stops capturing and releases the camera.

        Returns:
            None
        """
        self.stop_event.set()
        self.capture.release()

    def join(self, timeout=2):
        """
        Waits for the capture thread to finish.

        Parameters:
            timeout (float): Maximum seconds to wait.

        Returns:
            None
        """
        self.reader.join(timeout)
