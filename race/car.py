"""The real car: RTSP video in, UDP commands out.
Packet format from the course starting point: github.com/naomital/my-car-control"""
import os
import socket
import threading
import time

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay|stimeout;3000000")
import cv2  # noqa: E402  (the option above must be set first)

from .config import CarLink, car_control  # noqa: E402

BASE = bytes.fromhex("ca47d500000000006680808000008099")


def packet(steer_byte, throttle_byte):
    p = bytearray(BASE)
    p[9], p[10] = steer_byte, throttle_byte
    p[14] = p[9] ^ p[10] ^ p[11]
    return bytes(p)


class RealCar:
    name = "car"

    def __init__(self, link=None, sign=None):
        self.link = link or CarLink()
        self.sign = car_control().steer_sign if sign is None else sign
        # One decoder thread. With N threads the decoder holds N-1 frames back: 0.6 s of delay on a 16-thread PC!
        one = [cv2.CAP_PROP_N_THREADS, 1] if hasattr(cv2, "CAP_PROP_N_THREADS") else []
        self.cap = cv2.VideoCapture(self.link.rtsp, cv2.CAP_FFMPEG, one)
        if not self.cap.isOpened():
            raise ConnectionError(f"No video from {self.link.rtsp}. Is this computer on the car's WiFi?")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd, self.cmd_time = (50.0, 0.0), time.time()
        self.latest, self.count, self.seen = None, 0, 0
        self.fresh = threading.Event()      # a new command goes out at once
        self.new, self.alive, self.t0 = threading.Condition(), True, time.time()
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._grab, self._send)]
        for th in self.threads:
            th.start()

    def _grab(self):                    # always keep only the newest frame
        while self.alive:
            ok, frame = self.cap.read()
            if not ok:
                break
            with self.new:
                self.latest = (time.time() - self.t0, frame)
                self.count += 1
                self.new.notify()

    def _send(self):                    # 20 packets a second, as the car expects
        while self.alive:
            wheel, speed = self.cmd
            if time.time() - self.cmd_time > 0.5:
                speed = 0.0             # the program froze or the video died: stop
            self._packet(wheel, speed)
            self.fresh.wait(0.05)
            self.fresh.clear()

    def _packet(self, wheel, speed):
        k = self.link
        s = 0x80 + self.sign * (wheel - 50) / 50 * k.steer_range
        speed = max(0.0, min(100.0, speed))
        g = 0x80 + (k.throttle_start + speed / 100 * k.throttle_range if speed > 0.5 else 0)
        try:
            self.sock.sendto(packet(int(max(0, min(255, round(s)))), int(round(g))), (k.ip, k.port))
        except OSError:
            pass                        # WiFi dropped; the car stops by itself

    def drive(self, wheel, speed):
        self.cmd, self.cmd_time = (wheel, speed), time.time()
        self.fresh.set()

    def read(self, timeout=1.0):
        with self.new:
            if not self.new.wait_for(lambda: self.count > self.seen, timeout):
                return None
            self.seen = self.count
            return self.latest

    def close(self):
        self.drive(50, 0)
        self.alive = False
        for _ in range(10):
            self._packet(50, 0)
            time.sleep(0.03)
        self.threads[0].join(4)
        self.cap.release()
        self.sock.close()
