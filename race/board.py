"""Precise position on a drawn board: every dark line pixel in the picture is placed on the floor
and compared with the lines of the map. Accurate to a few millimetres, and fast."""
import math

import cv2
import numpy as np


# Fitted once from still pictures of the flat board (lengths in lane widths).
BOARD_CAMERA = dict(f=376.9, cx=380.8, cy=214.3, k1=0.070, k2=0.024, h=0.268, pitch=-0.082, roll=0.010)
WIDTH, HEIGHT = 848, 478
LANE_CM = 12.44


class BoardCamera:
    width, height = WIDTH, HEIGHT

    def __init__(self, **p):
        self.p = {**BOARD_CAMERA, **p}
        for k, v in self.p.items():
            setattr(self, k, v)

    def project(self, X, Z):
        """Floor point (X right, Z forward from the camera) -> pixel. Also says if it is in front."""
        cp, sp, cr, sr = math.cos(self.pitch), math.sin(self.pitch), math.cos(self.roll), math.sin(self.roll)
        y, z = self.h * cp - Z * sp, self.h * sp + Z * cp
        x, y = X * cr - y * sr, X * sr + y * cr
        ok = z > 0.12
        z = np.maximum(z, 0.12)
        x, y = x / z, y / z
        r = np.sqrt(x * x + y * y) + 1e-9
        t = np.arctan(r)
        s = self.f * t * (1 + self.k1 * t ** 2 + self.k2 * t ** 4) / r
        return self.cx + x * s, self.cy + y * s, ok

    def floor(self):
        """For every pixel: the floor point it sees (nan above the horizon)."""
        u, v = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
        dx, dy = (u - self.cx) / self.f, (v - self.cy) / self.f
        rd = np.sqrt(dx * dx + dy * dy) + 1e-9
        tt = np.linspace(0, 1.45, 3000)
        t = np.interp(rd, tt * (1 + self.k1 * tt ** 2 + self.k2 * tt ** 4), tt)
        s = np.tan(t) / rd
        x, y = dx * s, dy * s
        cp, sp, cr, sr = math.cos(self.pitch), math.sin(self.pitch), math.cos(self.roll), math.sin(self.roll)
        x, y = x * cr + y * sr, -x * sr + y * cr
        yg, zg = y * cp + sp, -y * sp + cp
        good = yg > 0.02
        k = np.where(good, self.h / np.where(good, yg, 1), np.nan)
        return x * k, zg * k


def line_mask(frame):
    """Dark marker lines on the bright board."""
    g = frame[..., 1]
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    around = cv2.resize(cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), (g.shape[1], g.shape[0]))
    dark = cv2.subtract(around, g)
    return (dark > cv2.max(around // 5, 12)) & (around > 40)


class BoardTracker:
    REACH = 4.5

    def __init__(self, mat, cam, axle_back, seed=0):
        self.mat, self.cam, self.back = mat, cam, axle_back
        self.rng = np.random.default_rng(seed)
        self.X, self.Z = cam.floor()
        v = np.arange(HEIGHT)[:, None] * np.ones(WIDTH)
        self.use = np.isfinite(self.Z) & (self.Z > 0.1) & (self.Z < self.REACH) & (np.abs(self.X) < 3.5) & (v < HEIGHT - 3)
        self.pose, self.quality, self.bad = None, 0.0, 0
        self.near = np.minimum(mat.line_distance, 0.30).ravel()

    def observe(self, frame):
        if frame.shape[1] != WIDTH or frame.shape[0] != HEIGHT:
            frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        self.mask = line_mask(frame) & self.use
        j, i = np.nonzero(self.mask)
        if len(i) < 60:
            return None
        X, Z = self.X[j, i], self.Z[j, i]
        # near lines cover many pixels, far lines few: pick points evenly along the floor
        w = Z ** 1.6 + 0.02
        pick = self.rng.choice(len(i), min(420, len(i)), replace=False, p=w / w.sum())
        X, Z = X[pick], Z[pick]
        return X, Z, 0.022 + 0.016 * Z * Z      # expected error grows with distance

    def score(self, poses, obs, wide=1.0):
        X, Z, sig = obs
        c, s = np.cos(poses[:, 2:3]), np.sin(poses[:, 2:3])
        m = self.mat
        i = ((poses[:, :1] + Z * c - X * s) * m.dppw).astype(np.int32)
        j = ((poses[:, 1:2] + Z * s + X * c) * m.dppw).astype(np.int32)
        np.clip(i, 0, m.dw - 1, out=i)
        np.clip(j, 0, m.dh - 1, out=j)
        d = self.near[j * m.dw + i] / (sig * wide)
        return np.exp(-0.5 * d * d).mean(1)

    def _search(self, start, obs, steps, prior=None, tight=(0.10, 0.10, 0.12), pull=0.02):
        best = start
        for spread, n, wide in steps:
            c = np.vstack([best, np.repeat(best, max(1, n // len(best)), 0)])
            c[len(best):] += self.rng.normal(0, 1, (len(c) - len(best), 3)) * [spread, spread, spread * 0.9]
            raw = self.score(c, obs, wide)
            sc = raw if prior is None else raw - pull * np.minimum((((c - prior) / tight) ** 2).sum(1), 12)
            o = np.argsort(-sc)[:8]
            best, q = c[o], raw[o]
        return best, q

    def locate(self, frame, where=None):
        obs = self.observe(frame)
        if obs is None:
            self.pose, self.quality = np.array([*self.mat.centre[0], self.mat.dir[0]]), 0.0
            return self.pose, 0.0
        idx = np.arange(0, 1200, 5) if where is None else np.asarray(where)
        m = self.mat
        off, turn = [a.ravel() for a in np.meshgrid(np.linspace(-0.32, 0.32, 7), np.linspace(-0.4, 0.4, 9))]
        n = len(off)
        ii = np.repeat(idx, n)
        c = np.column_stack([m.centre[ii] + m.normal[ii] * np.tile(off, len(idx))[:, None], m.dir[ii] + np.tile(turn, len(idx))])
        sc = np.concatenate([self.score(c[k:k + 1000], obs, 2.5) for k in range(0, len(c), 1000)])
        found = []
        for q0 in c[np.argsort(-sc)[:60:4]]:
            b, q = self._search(q0[None], obs, ((0.08, 150, 1.6), (0.03, 80, 1.0), (0.01, 60, 1.0)))
            found.append((q[0], b[0]))
        q, self.pose = max(found, key=lambda r: r[0])
        self.quality, self.bad = float(q), 0
        return self.pose, self.quality

    def track(self, frame, ds, dyaw, slack=0.0):
        if self.pose is None:
            return self.locate(frame)
        x, y, a = self.pose
        rx, ry = x - self.back * math.cos(a), y - self.back * math.sin(a)
        rx, ry, a = rx + ds * math.cos(a + dyaw / 2), ry + ds * math.sin(a + dyaw / 2), a + dyaw
        prior = np.array([rx + self.back * math.cos(a), ry + self.back * math.sin(a), a])
        obs = self.observe(frame)
        if obs is None:
            self.pose, self.quality, self.bad = prior, 0.0, self.bad + 1
            return prior, 0.0
        g = 1 + min(self.bad, 15) / 5
        b, q = self._search(prior[None], obs, ((0.07 * g, 260, 2.0), (0.03, 120, 1.2), (0.012, 90, 1.0), (0.005, 60, 1.0)),
                            prior, (0.06 * g, 0.06 * g, 0.08 * g))
        q = float(q[0])
        if q < 0.30:                         # blurred or blocked: trust the motion model
            self.bad += 1
            self.pose, self.quality = (prior if self.bad < 12 else b[0]), q
            return self.pose, q
        self.bad = 0
        self.pose, self.quality = b[0], q
        return self.pose, q
