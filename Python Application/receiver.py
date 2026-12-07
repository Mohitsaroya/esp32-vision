import socket
import struct
import threading

import cv2
import numpy as np

from config import SOCKET_TIMEOUT_S


JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


def is_complete_jpeg(data) -> bool:
    """True if data starts with SOI and ends with EOI (ignoring zero padding)."""
    if len(data) < 4 or bytes(data[:2]) != JPEG_SOI:
        return False
    tail = bytes(data[-16:]).rstrip(b"\x00")
    return tail.endswith(JPEG_EOI)


class FrameReceiver:
    def __init__(self, conn):
        self.conn = conn
        conn.settimeout(SOCKET_TIMEOUT_S)

        self.cond = threading.Condition()
        self.frame = None
        self.frame_id = 0
        self.running = True

        self.raw_cond = threading.Condition()
        self.raw = None
        self.raw_id = 0
        self.eof = False

        self.received = 0
        self.dropped = 0

        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.decoder = threading.Thread(target=self._decode_loop, daemon=True)

    def start(self):
        self.reader.start()
        self.decoder.start()

    def _recv_exact(self, size):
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
                with self.raw_cond:
                    self.raw = jpeg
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
        last = 0
        try:
            while True:
                with self.raw_cond:
                    self.raw_cond.wait_for(
                        lambda: self.raw_id != last or self.eof
                    )
                    if self.raw_id == last:
                        break
                    jpeg, last = self.raw, self.raw_id

                if not is_complete_jpeg(jpeg):
                    self.dropped += 1
                    continue

                frame = cv2.imdecode(
                    np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if frame is None:
                    self.dropped += 1
                    continue

                frame = cv2.rotate(frame, cv2.ROTATE_180)
                frame = cv2.flip(frame, 1)

                with self.cond:
                    self.frame = frame
                    self.frame_id += 1
                    self.cond.notify_all()
        finally:
            with self.cond:
                self.running = False
                self.cond.notify_all()

    def get_new_frame(self, last_id, timeout=None, copy=True):
        """Wait for a newer frame, returning (None, last_id) on timeout/EOF."""
        with self.cond:
            self.cond.wait_for(
                lambda: self.frame_id != last_id or not self.running,
                timeout=timeout,
            )
            if self.frame_id == last_id:
                return None, last_id
            return (self.frame.copy() if copy else self.frame), self.frame_id

    def stop(self):
        with self.raw_cond:
            self.eof = True
            self.raw_cond.notify_all()
        try:
            self.conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.conn.close()

    def join(self, timeout=2):
        self.reader.join(timeout)
        self.decoder.join(timeout)


class WebcamFrameReceiver:
    def __init__(self, capture):
        self.capture = capture
        self.cond = threading.Condition()
        self.frame = None
        self.frame_id = 0
        self.running = True
        self.received = 0
        self.dropped = 0
        self.stop_event = threading.Event()
        self.reader = threading.Thread(target=self._read_loop, daemon=True)

    def start(self):
        self.reader.start()

    def _read_loop(self):
        try:
            while not self.stop_event.is_set():
                ok, frame = self.capture.read()
                if not ok:
                    if not self.stop_event.is_set():
                        print("Webcam capture failed.")
                    break
                with self.cond:
                    self.frame = frame
                    self.frame_id += 1
                    self.received += 1
                    self.cond.notify_all()
        finally:
            with self.cond:
                self.running = False
                self.cond.notify_all()

    def get_new_frame(self, last_id, timeout=None, copy=True):
        with self.cond:
            self.cond.wait_for(
                lambda: self.frame_id != last_id or not self.running,
                timeout=timeout,
            )
            if self.frame_id == last_id:
                return None, last_id
            return (self.frame.copy() if copy else self.frame), self.frame_id

    def stop(self):
        self.stop_event.set()
        self.capture.release()

    def join(self, timeout=2):
        self.reader.join(timeout)
