"""Drives the board by looking ahead: the measured car model is simulated for the next second with many
steering plans, and the plan that stays closest to the planned line wins. 25 times a second.

Units here: centimetres, seconds, radians. Curvature is 1/cm, positive to the right."""
import math

import numpy as np

from .board import LANE_CM
from .vision import Lane

# Fitted to recordings of the real car (see docs/TESTING.md)
CAR = dict(delay=0.25, motor_tau=0.45, motor_gain=3.3, motor_zero=15.3, stick=17.8, scrub=5.1,
           steer_tau=0.04, a=0.012, b=0.105, camera_yaw=0.085, axle=3.2)
MODEL = 2                                     # corrections saved for an older model are not reused
DELAYS = np.arange(0.06, 0.801, 0.02)         # the delay is measured while driving
DT = 0.04


class Pilot:
    def __init__(self, mat, cam, tracker, speed=16.0, car=None):
        self.mat, self.cam, self.tracker = mat, cam, tracker
        self.car = {**CAR, **(car or {})}
        self.target = speed                       # cm/s
        tracker.back = 0.0
        self.start_pose = None
        line = mat.line * LANE_CM
        self.line, self.n = line, len(line)
        self.step_cm = mat.step * LANE_CM
        self.heading = np.arctan2(np.sin(mat.heading), np.cos(mat.heading))
        self._raster()
        self.rng = np.random.default_rng(0)
        self.log, self.plan = [], np.zeros(5)
        self.v = self.k = 0.0
        self.scale, self.offset = 1.0, 0.0        # learned: motor strength, steering centre
        self.t_seen = None
        self.moving, self.kick = False, 0.0
        self.progress, self.idx, self.lane_off = 0, None, 0.0
        self.shift = None
        self.memory, self.body = [], None
        self.delay = self.car["delay"]
        self.k_d, self.turned = np.full(len(DELAYS), self.car["a"]), []
        self.delay_cost = 1.5 * ((DELAYS - self.delay) / 0.3) ** 2

    def _raster(self):
        """Nearest point of the planned line for every half centimetre of the board."""
        self.cell = 0.5
        h, w = self.mat.dh / self.mat.dppw * LANE_CM, self.mat.dw / self.mat.dppw * LANE_CM
        yy, xx = np.mgrid[0:h:self.cell, 0:w:self.cell]
        pts = np.stack([xx.ravel(), yy.ravel()], 1)
        pick = np.arange(0, self.n, 3)
        near = np.concatenate([np.argmin(((pts[i:i + 4000, None] - self.line[pick][None]) ** 2).sum(2), 1)
                               for i in range(0, len(pts), 4000)])
        self.near = pick[near].reshape(xx.shape)

    # ---- car model
    def _throttle_for(self, v, k):
        c = self.car
        return c["motor_zero"] + v * (1 + c["scrub"] * abs(k)) / (c["motor_gain"] * self.scale)

    def _speed_from(self, u, k):
        c = self.car
        return c["motor_gain"] * self.scale * max(u - c["motor_zero"], 0) / (1 + c["scrub"] * abs(k)) if self.moving else 0.0

    def _command(self, t):
        u, w = 0.0, 0.0
        for tt, uu, ww in self.log:
            if tt > t:
                break
            u, w = uu, ww
        return u, w

    def _forward(self, state, t0, t1):
        x, y, h, v, k = state
        c, n = self.car, max(1, int(round((t1 - t0) / 0.02)))
        dt = (t1 - t0) / n
        for i in range(n):
            u, w = self._command(t0 + (i + 0.5) * dt)
            v += (self._speed_from(u, k) - v) * min(1, dt / c["motor_tau"])
            k += (c["a"] + self.offset + c["b"] * w - k) * min(1, dt / c["steer_tau"])
            h2 = h + v * k * dt
            x += v * math.cos((h + h2) / 2) * dt
            y += v * math.sin((h + h2) / 2) * dt
            h = h2
        return x, y, h, v, k

    # ---- choose the steering
    def _best_plan(self, state, done):
        c, H = self.car, 30
        knots = np.array([0, 0.2, 0.45, 0.75, 1.2])
        tt = (np.arange(H) + 0.5) * DT
        W = np.stack([np.interp(tt, knots, row) for row in np.eye(5)], 1)       # (H, 5)
        mean = np.interp(knots + DT, knots, self.plan)
        x0, y0, h0, v0, k0 = state
        vt = self.target
        best, sig = None, 0.45
        for it in range(4):
            u = np.clip(mean + self.rng.normal(0, sig, (90, 5)), -1, 1)
            u[0] = np.clip(mean, -1, 1)
            if best is not None:
                u[1] = best[1]
            cmd = u @ W.T                                                         # (N, H)
            N = len(u)
            x, y, h = np.full(N, x0), np.full(N, y0), np.full(N, h0)
            v, k = np.full(N, max(v0, 4.0)), np.full(N, k0)
            cost = 0.05 * ((u[:, 0] - (self.log[-1][2] if self.log else 0)) ** 2) + 0.02 * (np.diff(u, axis=1) ** 2).sum(1)
            for s in range(H):
                v = v + (vt - v) * DT / c["motor_tau"]
                k = k + (c["a"] + self.offset + c["b"] * cmd[:, s] - k) * DT / c["steer_tau"]
                h = h + v * k * DT
                x, y = x + v * np.cos(h) * DT, y + v * np.sin(h) * DT
                i = np.clip((x / self.cell).astype(int), 0, self.near.shape[1] - 1)
                j = np.clip((y / self.cell).astype(int), 0, self.near.shape[0] - 1)
                m = self.near[j, i]
                hd = self.heading[m]
                e = -(x - self.line[m, 0]) * np.sin(hd) + (y - self.line[m, 1]) * np.cos(hd) - self.shift * max(0.0, 1 - (done + vt * s * DT) / 45.0)
                a = np.angle(np.exp(1j * (h - hd)))
                cost += (e * e * 0.10 + 0.6 * np.maximum(np.abs(e) - 2.0, 0) ** 2 + 1.2 * a * a) * (0.4 + s / H)
            o = np.argsort(cost)
            elite = u[o[:10]]
            mean, sig = elite.mean(0), np.maximum(elite.std(0), 0.03)
            best = (cost[o[0]], u[o[0]])
        self.plan = best[1]
        return float(best[1][0])

    # ---- one video frame
    def step(self, frame, t):
        c, tr = self.car, self.tracker
        seen = t - self.delay
        if self.t_seen is None:
            pose, q = tr.pose if self.start_pose is None else self.start_pose, tr.quality
            tr.pose = pose
            self.t_seen = seen
            ds = da = 0.0
        else:
            before = self.body
            self.t_seen = min(self.t_seen, seen - 0.001) if seen - self.t_seen < 0.3 else seen - 0.04
            pred = self._forward((*before, self.v, self.k), self.t_seen, seen)
            dt = seen - self.t_seen
            self.v, self.k = pred[3], pred[4]
            cam = self._camera_pose(pred[:3])
            old = tr.pose
            tr.pose = np.array([cam[0], cam[1], old[2] + float(np.angle(np.exp(1j * (cam[2] - old[2]))))])
            pose, q = tr.track(frame, 0.0, 0.0)
            self.t_seen = seen
            ds, da = dt, 0.0
        body = self._body_pose(pose)
        if self.body is not None and ds > 0 and q > 0.35:
            self._learn(body, pred, ds)
            self._measure_delay(t, body[2], q)
        self.body = body

        state = self._forward((*body, self.v, self.k), seen, t + 0.02)          # where it is right now
        x, y, h, v, k = state
        i = self._index(x, y)
        if self.idx is not None:
            self.progress += (i - self.idx + self.n // 2) % self.n - self.n // 2
        self.idx = i
        hd = self.heading[i]
        e = -(x - self.line[i, 0]) * math.sin(hd) + (y - self.line[i, 1]) * math.cos(hd)
        if self.shift is None:
            self.shift = e
        done = self.progress * self.step_cm
        left = self.shift * max(0.0, 1 - done / 45.0)
        self.lane_off = self.mat.nearest(body[0] / LANE_CM, body[1] / LANE_CM, self.mat.centre)[1]
        w = self._best_plan(state, done)

        want = self.target
        if abs(e - left) > 2.0 or q < 0.35:
            want *= 0.8
        if tr.bad > 14:
            want = 0.0
        if want <= 0:
            u = 0.0
        elif not self.moving:                       # overcome the static friction, gently
            self.kick = max(self.kick + 0.12, 18.0)
            u = min(self.kick, 34.0)
            uu = self._command(seen)[0]
            self.moving = bool(uu >= c["stick"]) if len(self.log) > 3 else False
        else:
            u = self._throttle_for(want, k) + 0.35 * (want - v)
            u = float(np.clip(u, 15.0, 60.0))
        self.log = self.log[-150:] + [(t, u, w)]
        self.memory.append((t, *body, q))
        speed = max(0.0, (u - 16.0) / 0.75)
        return self._lane(pose, q), 50 + 50 * w, speed

    def _learn(self, body, pred, dt):
        ex, ey = body[0] - pred[0], body[1] - pred[1]
        along = ex * math.cos(body[2]) + ey * math.sin(body[2])
        turn = float(np.angle(np.exp(1j * (body[2] - pred[2]))))
        old = self.v
        self.v = float(np.clip(self.v + 0.12 * np.clip(along / dt, -30, 30), 0, 70))
        self.k = float(np.clip(self.k + 0.10 * np.clip(turn / dt, -2, 2) / max(self.v, 8.0), -0.13, 0.13))
        if self.v > 6:
            self.scale = float(np.clip(self.scale * (1 + 0.05 * np.clip((self.v - old) / self.v, -.3, .3)), 0.4, 2.2))
            self.offset = float(np.clip(self.offset + 0.009 * np.clip(turn / dt, -1, 1) / max(self.v, 8.0), -0.03, 0.03))

    def _measure_delay(self, t, heading, q):
        """Which delay explains the turns seen in the video? Compare all of them with the commands sent."""
        c, last = self.car, self.turned[-1][0] if self.turned else t - DT
        dt = min(t - last, 0.1)
        w = np.array([self._command(t - d)[1] for d in DELAYS])
        self.k_d = self.k_d + (c["a"] + c["b"] * w - self.k_d) * (1 - math.exp(-dt / c["steer_tau"]))
        total = self.turned[-1][1] if self.turned else np.zeros(len(DELAYS))
        self.turned = self.turned[-12:] + [(t, total + self.v * self.k_d * dt, heading)]
        old = self.turned[0]
        if self.v < 5 or q < 0.5 or t - old[0] < 0.2:
            return
        miss = (self.turned[-1][1] - old[1]) - float(np.angle(np.exp(1j * (heading - old[2]))))
        self.delay_cost = 0.995 * self.delay_cost + np.minimum((miss / 0.12) ** 2, 9.0) * 0.12
        best = float(DELAYS[int(np.argmin(self.delay_cost))])
        now = float(np.interp(self.delay, DELAYS, self.delay_cost))
        if now - self.delay_cost.min() > 0.5:
            self.delay += float(np.clip(best - self.delay, -0.04, 0.04))

    def _body_pose(self, pose):
        h = pose[2] + self.car["camera_yaw"]
        return (pose[0] * LANE_CM - self.car["axle"] * math.cos(h), pose[1] * LANE_CM - self.car["axle"] * math.sin(h), h)

    def _camera_pose(self, b):
        a = self.car["axle"]
        return ((b[0] + a * math.cos(b[2])) / LANE_CM, (b[1] + a * math.sin(b[2])) / LANE_CM, b[2] - self.car["camera_yaw"])

    def _index(self, x, y):
        j = min(max(int(y / self.cell), 0), self.near.shape[0] - 1)
        return int(self.near[j, min(max(int(x / self.cell), 0), self.near.shape[1] - 1)])

    # ---- for the overlay and the race loop
    def to_image(self, pts):
        u, v, _ = self.cam.project(pts[:, 0], np.maximum(pts[:, 1], 0.1))
        return np.stack([u, v], 1)

    def _lane(self, pose, q):
        i, _ = self.mat.nearest(pose[0], pose[1], self.mat.centre)
        p = self.mat.centre[(i + np.arange(0, 110, 3)) % 1200] - pose[:2]
        cs, sn = math.cos(pose[2]), math.sin(pose[2])
        return Lane(np.zeros(5), np.stack([-p[:, 0] * sn + p[:, 1] * cs, p[:, 0] * cs + p[:, 1] * sn], 1), q)

    @property
    def laps(self):
        return self.progress / self.n

    def learned(self):
        return {"model": MODEL, "scale": round(self.scale, 3), "offset": round(self.offset, 5), "delay": round(self.delay, 3)}

    def remember(self, saved):
        if saved.get("model") == MODEL:
            self.scale, self.offset = saved["scale"], saved["offset"]
            self.delay = saved["delay"]
            self.delay_cost = 1.5 * ((DELAYS - self.delay) / 0.3) ** 2
