"""FPV simulator: drives a virtual car on a flat picture of a real track.

Same camera geometry as the real car, plus the things that make the real car hard:
video delay, slow motor and steering response, blur, noise, wheel trim error.
"""
import math
import time
from collections import deque

import cv2
import numpy as np

from .config import Camera, Control
from .board import LANE_CM, BoardCamera
from .mat import MAT_CAM, RACE_CAMERA, camera_for
from .pilot import CAR

FPS = 25.0
CAR_HALF_WIDTH = 0.13    # W (3 cm car on a 12 cm lane)


class SimCar:
    name = "sim"

    def __init__(self, track="assets/my_track", reverse=False, realtime=False, latency=0.25,
                 trim_deg=0.0, speed_gain=1.0, noise=5.0, start=0.0, seed=0, thick=0,
                 cam_height=None, light=1.0, cam=None, steer_gain=1.0):
        d = np.load(track + ".npz")
        self.ppw = float(d["lane_px"])
        self.centre = d["centre"][::-1] if reverse else d["centre"]
        self.centre = np.roll(self.centre, -int(start * len(self.centre)), 0)
        top = cv2.imread(track + ".png")
        if thick:
            top = cv2.erode(top, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thick, thick)))
        self.top = top
        if light != 1.0:
            self.top = cv2.convertScaleAbs(self.top, alpha=light)
        mat = "race_mat" in track
        self.cam, self.phys = camera_for(cam_height or (MAT_CAM if mat else Camera.cam_height), **{**(RACE_CAMERA if mat else {}), **(cam or {})})
        self.latency, self.trim, self.gain = latency, trim_deg, speed_gain
        self.steer_gain = steer_gain
        self.noise, self.realtime = noise, realtime
        self.rng = np.random.default_rng(seed)
        a, b = self.centre[0], self.centre[6]
        self.x, self.y = a / self.ppw
        self.yaw = math.atan2(*(b - a)[::-1])
        self.v = self.steer = self.t = 0.0
        self.cmd, self.delay = (50.0, 0.0), deque()
        self.idx, self.progress, self.offsets = 0, 0, []
        c = self.cam
        u, v = np.meshgrid(np.arange(c.width), np.arange(int(c.horizon) + 3, c.height))
        self.Z = c.focal * c.cam_height / (v - c.horizon)
        self.X = (u - c.cx) * self.Z / c.focal
        self.room = self._room()
        self.t0 = time.time()

    def _room(self):
        img = np.full((int(self.cam.horizon) + 3, 3600, 3), (185, 195, 200), np.uint8)
        for _ in range(60):
            x, w, h = self.rng.integers(0, 3600), self.rng.integers(30, 220), self.rng.integers(30, 200)
            col = tuple(int(q) for q in self.rng.integers(30, 220, 3))
            cv2.rectangle(img, (x, img.shape[0] - h), (x + w, img.shape[0]), col, -1)
        return cv2.GaussianBlur(img, (5, 5), 0)

    def drive(self, wheel, speed):
        self.cmd = (wheel, speed)

    def _physics(self, dt):
        wheel, speed = self.cmd
        want = math.radians((wheel - 50) / 50 * self.phys.max_steer_deg * self.steer_gain + self.trim)
        self.steer += (want - self.steer) * min(1, dt / 0.08)
        self.v += (speed / 100 * self.phys.speed_at_100 * self.gain - self.v) * min(1, dt / 0.15)
        self.yaw += self.v * math.tan(self.steer) / self.phys.wheelbase * dt
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        d = np.hypot(*(self.centre / self.ppw - [self.x, self.y]).T)
        n = len(d)
        near = (self.idx + np.arange(-40, 41)) % n     # stay on our part of the track
        j = int(near[np.argmin(d[near])])
        self.progress += (j - self.idx + n // 2) % n - n // 2
        self.idx = j
        self.offsets.append(float(d[j]))

    def _render(self):
        ax = self.phys.axle_back
        fx, fy, sx, sy = math.cos(self.yaw), math.sin(self.yaw), -math.sin(self.yaw), math.cos(self.yaw)
        wx = (self.x + (self.Z + ax) * fx + self.X * sx) * self.ppw
        wy = (self.y + (self.Z + ax) * fy + self.X * sy) * self.ppw
        ground = cv2.remap(self.top, wx.astype(np.float32), wy.astype(np.float32), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(70, 80, 90))
        off = int((self.yaw % (2 * math.pi)) / (2 * math.pi) * 3600)
        wall = np.take(self.room, (off + np.arange(self.cam.width)) % 3600, axis=1)
        f = cv2.GaussianBlur(np.vstack([wall, ground])[:self.cam.height], (5, 5), 0)
        if self.noise:
            n = np.empty(f.shape, np.int16)
            cv2.randn(n, 0, self.noise)
            f = cv2.add(f, n, dtype=cv2.CV_8U)
        return f

    def read(self):
        """Next frame, already `latency` seconds old, as with the real car."""
        for _ in range(4):
            self._physics(1 / FPS / 4)
        self.t += 1 / FPS
        if self.realtime:
            time.sleep(max(0, self.t0 + self.t - time.time()))
        self.delay.append(self._render())
        while len(self.delay) > int(round(self.latency * FPS)) + 1:
            self.delay.popleft()
        return self.t, self.delay[0]

    @property
    def laps(self):
        return self.progress / len(self.centre)

    @property
    def off_track(self):
        return bool(self.offsets) and self.offsets[-1] > 0.5 - CAR_HALF_WIDTH * self.cam.cam_height / Camera.cam_height

    def close(self):
        pass


class BoardSim(SimCar):
    """The pink board with the measured car: camera, delay, slow motor and steering, motion blur."""

    def __init__(self, reverse=True, start=0.13, noise=6.0, blur=0.030, seed=0, realtime=False, cam=None, light=0.8, **car):
        super().__init__("assets/board", reverse=reverse, start=start, noise=noise, seed=seed, realtime=realtime)
        self.car = {**CAR, **car}
        self.latency = self.car["delay"]
        self.cam, self.blur, self.light = BoardCamera(**(cam or {})), blur, light
        X, Z = self.cam.floor()
        self.sky = ~np.isfinite(Z) | (Z > 9)
        self.X, self.Z = np.where(self.sky, 0, X), np.where(self.sky, 1, Z)
        self.v = self.k = 0.0
        self.go = False
        self.phys.axle_back = self.car["axle"] / LANE_CM

    def _physics(self, dt):
        c = self.car
        wheel, speed = self.cmd
        u = 16 + 0.75 * speed if speed > 0.5 else 0.0
        self.go = (self.go or u > c["stick"]) and u > 0
        full = c["motor_gain"] * max(u - c["motor_zero"], 0) / (1 + c["scrub"] * abs(self.k)) if self.go else 0.0
        self.v += (full - self.v) * min(1, dt / c["motor_tau"])
        self.k += (c["a"] + c["b"] * (wheel - 50) / 50 - self.k) * min(1, dt / c["steer_tau"])
        self.yaw += self.v * self.k * dt
        self.x += self.v / LANE_CM * math.cos(self.yaw) * dt
        self.y += self.v / LANE_CM * math.sin(self.yaw) * dt
        d = np.hypot(*(self.centre / self.ppw - [self.x, self.y]).T)
        n = len(d)
        near = (self.idx + np.arange(-40, 41)) % n
        j = int(near[np.argmin(d[near])])
        self.progress += (j - self.idx + n // 2) % n - n // 2
        self.idx = j
        self.offsets.append(float(d[j]))

    def _one(self, yaw, x, y):
        ax = self.phys.axle_back
        x, y = x + ax * math.cos(yaw), y + ax * math.sin(yaw)
        yaw -= self.car["camera_yaw"]
        cs, sn = math.cos(yaw), math.sin(yaw)
        wx, wy = (x + self.Z * cs - self.X * sn) * self.ppw, (y + self.Z * sn + self.X * cs) * self.ppw
        f = cv2.remap(self.top, wx.astype(np.float32), wy.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=(125, 135, 140))
        f[self.sky] = (170, 185, 190)
        return f

    def _render(self):
        v = self.v / LANE_CM
        parts = [self._one(self.yaw + self.v * self.k * s, self.x + v * math.cos(self.yaw) * s,
                           self.y + v * math.sin(self.yaw) * s) for s in np.linspace(-0.5, 0.5, 4) * self.blur]
        f = cv2.addWeighted(cv2.addWeighted(parts[0], .5, parts[1], .5, 0), .5, cv2.addWeighted(parts[2], .5, parts[3], .5, 0), .5, 0)
        f = cv2.GaussianBlur(cv2.convertScaleAbs(f, alpha=self.light), (3, 3), 0)
        n = np.empty(f.shape, np.int16)
        cv2.randn(n, 0, self.noise)
        return cv2.add(f, n, dtype=cv2.CV_8U)

    @property
    def off_track(self):
        return bool(self.offsets) and self.offsets[-1] > 0.5 - 0.13        # 3.2 cm wide car, 12.4 cm lane
