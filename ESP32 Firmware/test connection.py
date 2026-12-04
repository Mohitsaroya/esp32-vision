"""Bare-bones ESP32 stream viewer: receive JPEG frames, show them. No models.

Same protocol as depth.py: 4-byte big-endian length, then the JPEG bytes.
Run:  python viewer_only.py
Quit: press q in the window.

If the ESP32 CAM is setup right, this should show frames.
"""
import socket
import struct
import time

import cv2
import numpy as np

HOST = "0.0.0.0"
PORT = 5001
ROTATE_180 = True   # depth.py rotates 180, so this matches


def recv_exact(conn, size):
    buf = bytearray(size)
    view = memoryview(buf)
    got = 0
    while got < size:
        n = conn.recv_into(view[got:], size - got)
        if n == 0:
            return None
        got += n
    return buf


def main():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    print(f"Waiting for ESP32 on port {PORT}...")

    quit_requested = False
    try:
        while not quit_requested:
            conn, addr = server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            conn.settimeout(10)
            print(f"ESP32 connected: {addr}")

            t_conn = time.perf_counter()
            t_last = t_conn
            t_report = t_conn
            frames = 0
            bytes_in = 0
            bad = 0
            fps = 0.0

            try:
                while True:
                    header = recv_exact(conn, 4)
                    if header is None:
                        print("ESP32 closed the connection.")
                        break
                    size = struct.unpack("!I", header)[0]
                    if size == 0 or size > 2_000_000:
                        print("Invalid frame size:", size)
                        break

                    jpeg = recv_exact(conn, size)
                    if jpeg is None:
                        print("ESP32 closed the connection mid-frame.")
                        break
                    bytes_in += size + 4

                    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        bad += 1
                        continue
                    if ROTATE_180:
                        frame = cv2.rotate(frame, cv2.ROTATE_180)

                    frames += 1
                    now = time.perf_counter()
                    inst = 1.0 / max(now - t_last, 1e-6)
                    t_last = now
                    fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst

                    cv2.putText(frame, f"{fps:.1f} fps", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.imshow("viewer only", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        quit_requested = True
                        break

                    # once a second: how fast is data actually arriving?
                    if now - t_report >= 1.0:
                        dt = now - t_report
                        print(
                            f"{fps:5.1f} fps | {bytes_in * 8 / dt / 1e6:5.2f} Mbit/s | "
                            f"avg frame {bytes_in / max(frames, 1) / 1024:.0f} KB | "
                            f"bad frames {bad}"
                        )
                        t_report = now
                        bytes_in = 0
                        frames = 0
            except (socket.timeout, OSError) as e:
                print("Socket error:", e)
            finally:
                conn.close()
                print(f"Connection lasted {time.perf_counter() - t_conn:.1f} s")

            if not quit_requested:
                print("Waiting for reconnection...")
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()