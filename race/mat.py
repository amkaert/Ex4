"""Drive on a KNOWN track: find where the car is on the map, then follow a planned line.

The camera cannot see the lane inside a tight U-turn, but the printed race mat never changes. So we
compare every frame with the map and keep the car's position: x, y (in lane widths W) and direction.
"""
import math

import cv2
import numpy as np

from .config import Camera, Control
from .vision import Lane

PPW = 50
MAT_CAM = 0.219          # camera height in lane widths on the race mat


RACE_CAMERA = dict(horizon=233.0, focal=530.0, cx=433.0)     # fitted to the course video of the race mat


def camera_for(cam_height, **cam):
    """A wider lane means the same car is smaller, measured in lane widths."""
    k = cam_height / Camera.cam_height
    c = Control()
    return Camera(cam_height=cam_height, **cam), Control(
        axle_back=c.axle_back * k, wheelbase=c.wheelbase * k, speed_at_100=c.speed_at_100 * k)


def features(bgr, asphalt, white):
    """Brightness plus two colour differences (yellow/sand/blue, red/green), per unit of brightness."""
    p = bgr.astype(np.float32)
    span = white - asphalt
    b, g, r = p[..., 0], p[..., 1], p[..., 2]
    return np.stack([np.clip((p.max(-1) - asphalt) / span, 0, 1), COLOUR * np.clip((r - b) / span, -1, 1),
                     COLOUR * np.clip((r - g) / span, -1, 1)], -1)


def board_features(bgr, road):
    """Drawn board: how dark (the marker lines) and how much of the board's own colour (not the floor)."""
    p = bgr.astype(np.float32)
    g, tint = p[..., 1], p[..., 2] - p[..., 1]
    dark = np.clip((road[1] - g) / (0.75 * road[1]), 0, 1.1)
    own = np.clip(tint / max(road[2] - road[1], 20.0), 0, 1.2)
    return np.stack([dark, 0.35 * own, np.zeros_like(dark)], -1)


COLOUR = 0.8


class MatMap:
    def __init__(self, track="assets/race_mat", reverse=False, cut=0.08):
        d = np.load(track + ".npz")
        ppw = float(d["lane_px"])
        top = cv2.imread(track + ".png")
        c = d["centre"][::-1] if reverse else d["centre"]
        self.centre = self._even(c / ppw)
        small = cv2.resize(top, None, fx=PPW / ppw, fy=PPW / ppw, interpolation=cv2.INTER_AREA)
        i = (self.centre * PPW).astype(int)
        n = self._normals(self.centre) * PPW * 0.25
        side = np.vstack([i + n, i - n]).astype(int)
        road = np.median(small[side[:, 1], side[:, 0]], 0)
        self.board = "board" in track
        if self.board:
            self.img = cv2.GaussianBlur(board_features(small, road), (3, 3), 0)
            self._line_map(top, ppw)
        else:
            self.img = self._mat_image(small, road)
        self.h, self.w = self.img.shape[:2]
        self.flat = self.img.reshape(-1, 3)
        self.soft = cv2.GaussianBlur(self.img, (0, 0), 5).reshape(-1, 3)    # forgiving version for wide search
        n = self._normals(self.centre)
        self.normal, self.dir = n, np.arctan2(-n[:, 0], n[:, 1])
        self.cstep = float(np.hypot(*(np.roll(self.centre, -1, 0) - self.centre).T).mean())
        key = "line_reverse" if reverse else "line_forward"
        self.line = self._even(d[key]) if key in d.files else self._race_line(cut)     # planned by plan_line.py
        t = np.roll(self.line, -1, 0) - np.roll(self.line, 1, 0)
        self.heading = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
        self.step = float(np.hypot(*(np.roll(self.line, -1, 0) - self.line).T).mean())
        k = np.gradient(self.heading) / self.step
        k[[0, -1]] = k[[1, -2]]
        kk = np.r_[k[-12:], k, k[:12]]
        self.curv = np.convolve(kk, np.ones(9) / 9, "same")[12:-12]

    def _line_map(self, top, ppw):
        """Distance from every floor point to the nearest marker line, 100 points per lane width."""
        g = top[..., 1]
        dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((25, 25), np.uint8))
        self.lines = ((dark > 30) & (cv2.dilate(g, np.ones((25, 25), np.uint8)) > 60)).astype(np.uint8)
        self.dppw = 100.0
        d = cv2.distanceTransform(1 - self.lines, cv2.DIST_L2, 5) / ppw
        self.line_distance = cv2.resize(d, None, fx=self.dppw / ppw, fy=self.dppw / ppw, interpolation=cv2.INTER_AREA)
        self.dh, self.dw = self.line_distance.shape

    @staticmethod
    def _mat_image(small, road):
        small = np.clip(small.astype(np.float32) - road + road.max(), 0, 255)      # asphalt becomes grey
        return cv2.GaussianBlur(features(small, float(road.max()), 215.0), (5, 5), 0)

    @staticmethod
    def _even(c, n=1200):
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T))]
        u = np.linspace(0, s[-1], n, endpoint=False)
        return np.stack([np.interp(u, s, np.r_[c[:, i], c[0, i]]) for i in (0, 1)], 1)

    @staticmethod
    def _normals(c):
        t = np.roll(c, -3, 0) - np.roll(c, 3, 0)
        t /= np.hypot(*t.T)[:, None]
        return np.stack([-t[:, 1], t[:, 0]], 1)

    def _race_line(self, cut):
        """Pull the centre line tight like a rubber band, never more than `cut` W from the centre."""
        n, off = self._normals(self.centre), np.zeros(len(self.centre))
        if cut <= 0:
            return self.centre.copy()
        # Least bending: move every point to reduce the change of direction around it, long arcs first.
        for gap, rounds in ((40, 700), (24, 700), (12, 500)):
            for _ in range(rounds):
                p = self.centre + n * off[:, None]
                d = (np.roll(p, gap, 0) + np.roll(p, -gap, 0)) / 2 - p
                bend = d - (np.roll(d, gap, 0) + np.roll(d, -gap, 0)) / 2
                off = np.clip(off + 0.35 * (bend * n).sum(1), -cut, cut)
                off = (np.roll(off, 1) + 2 * off + np.roll(off, -1)) / 4
        return self._even(self.centre + n * off[:, None])

    def start_area(self):
        """Lane points around the start line (the chequered line on the long straight)."""
        if self.board:
            x, y = self.centre.T                      # the long straight (right side of the board photo)
            return np.flatnonzero((x > x.max() - 0.35) & (y > np.percentile(y, 25)) & (y < np.percentile(y, 75)))[::4]
        x, y = self.centre.T
        return np.flatnonzero((x < 3.4) & (y > 2.6) & (y < 4.3))[::4]

    def nearest(self, x, y, line=None):
        d = np.hypot(*((self.line if line is None else line) - [x, y]).T)
        i = int(np.argmin(d))
        return i, float(d[i])


class MatTracker:
    def __init__(self, mat, cam, axle_back, seed=0):
        self.mat, self.cam, self.back = mat, cam, axle_back
        self.rng = np.random.default_rng(seed)
        z = np.concatenate([np.arange(0.40, 1.3, 0.07), np.arange(1.3, 2.9, 0.13)])
        pts = [(x, zz) for zz in z for x in np.arange(-1.5, 1.51, 0.075 if zz < 1.3 else 0.15)]
        if mat.board:                      # thin lines: look further, so the next corner fixes the position
            z = np.concatenate([np.arange(0.36, 1.3, 0.08), np.arange(1.3, 2.4, 0.13), np.arange(2.4, 5.2, 0.22)])
            pts = [(x, zz) for zz in z for x in np.arange(-0.95 * zz, 0.95 * zz + 0.01, max(0.06, 0.055 * zz))
                   if abs(x) < 3.0]
        X, Z = np.array(pts).T
        u, v = self.project(X, Z, cam)
        ok = (u > 5) & (u < cam.width - 6) & (v < cam.height - 5)
        self.X, self.Z = X[ok].astype(np.float32), Z[ok].astype(np.float32)
        self.u, self.v = u[ok].astype(int), v[ok].astype(int)
        self.wt = np.where(self.Z < 1.3, 1.0, 1.6).astype(np.float32)
        if mat.board:
            self.wt = np.clip(self.Z, 0.6, 2.5).astype(np.float32)
        self.wt /= self.wt.sum()
        self.pose, self.quality, self.bad, self.asphalt = None, 0.0, 0, None

    @staticmethod
    def project(X, Z, cam):
        mid = cam.height / 2
        x, y = X / Z, (cam.horizon - mid) / cam.focal + cam.cam_height / Z
        k = 1 / np.sqrt(1 + cam.bend * (x * x + y * y))
        return cam.cx + cam.focal * x * k, mid + cam.focal * y * k

    def observe(self, frame):
        c = self.cam
        if frame.shape[1] != c.width or frame.shape[0] != c.height:
            frame = cv2.resize(frame, (c.width, c.height), interpolation=cv2.INTER_AREA)
        k = 3 if self.mat.board else 7
        p = cv2.GaussianBlur(frame, (k, k), 0)[self.v, self.u].astype(np.float32)
        if self.mat.board:
            tint = p[:, 2] - p[:, 1]
            own = p[(tint > 35) & (p[:, 1] > 60)]
            road = np.median(own, 0) if len(own) > 30 else (self.asphalt if self.asphalt is not None else np.array([165., 125., 240.]))
            self.asphalt = road if self.asphalt is None else 0.9 * self.asphalt + 0.1 * road
            o = board_features(p, self.asphalt)
        else:
            v = p.max(1)
            road = np.median(p[v <= np.percentile(v, 35)], 0)
            self.asphalt = road if self.asphalt is None else 0.9 * self.asphalt + 0.1 * road
            p = np.clip(p - self.asphalt + self.asphalt.max(), 0, 255)
            level = float(self.asphalt.max())
            o = features(p, level, max(float(np.percentile(v, 97)), level + 70))
        o = o - (o * self.wt[:, None]).sum(0)
        self.detail = float(np.sqrt((o * o * self.wt[:, None]).sum()))
        return (o * self.wt[:, None] / max(self.detail, 1e-3)).ravel()

    def score(self, poses, obs, soft=False):
        """Correlation (-1..1) between the picture and what each pose should see."""
        p = poses.astype(np.float32)
        c, s = np.cos(p[:, 2:3]), np.sin(p[:, 2:3])
        i = ((p[:, :1] + self.Z * c - self.X * s) * PPW).astype(np.int32)
        j = ((p[:, 1:2] + self.Z * s + self.X * c) * PPW).astype(np.int32)
        np.clip(i, 0, self.mat.w - 1, out=i)
        np.clip(j, 0, self.mat.h - 1, out=j)
        m = (self.mat.soft if soft else self.mat.flat).take(j * self.mat.w + i, axis=0)     # (poses, points, 3)
        flat = m.reshape(len(p), -1)
        mean = np.einsum("npc,p->nc", m, self.wt)
        sq = (flat * flat) @ np.repeat(self.wt, 3)
        sd = np.sqrt(np.maximum(sq - (mean * mean).sum(1), 0))
        return (flat @ obs) / np.maximum(sd, 0.08)      # obs has zero mean

    def _refine(self, best, obs, prior=None, spread=(0.10, 0.10, 0.10)):
        spread = np.array(spread)
        for sig, n in ((1.0, 260), (0.4, 160), (0.15, 100)):
            cand = np.repeat(best[:8], n // len(best[:8]) + 1, 0)
            cand = np.vstack([best[:8], cand + self.rng.normal(0, 1, cand.shape) * spread * sig])
            raw = self.score(cand, obs)
            sc = raw * min(1.0, self.detail / 0.18)
            if prior is not None:
                sc = sc - 0.05 * (((cand - prior) / spread) ** 2).sum(1)
            o = np.argsort(-sc)
            best = cand[o]
        return best[0], float(raw[o[0]])

    def locate(self, frame, where=None):
        """Search the whole track (or only the line points `where`), car facing the race direction."""
        obs = self.observe(frame)
        idx = np.arange(0, len(self.mat.centre), 6) if where is None else np.asarray(where)
        n = self.mat._normals(self.mat.centre)[idx]
        base, h = self.mat.centre[idx], np.arctan2(-n[:, 0], n[:, 1])
        c = np.vstack([np.column_stack([base + n * o, h + a]) for o in (-0.24, -0.12, 0, 0.12, 0.24)
                       for a in (-0.3, -0.15, 0, 0.15, 0.3)])
        sc = np.concatenate([self.score(c[i:i + 800], obs) for i in range(0, len(c), 800)])
        top = c[np.argsort(-sc)[:40]]
        best = max((self._refine(q[None], obs, spread=(0.06, 0.06, 0.06)) for q in top[::4]), key=lambda r: r[1])
        self.pose, self.quality, self.bad = best[0], best[1], 0
        return self.pose, self.quality

    def on_track(self, i, lat, turn):
        """Track coordinates (index along the lane, W to the right, rad off the lane) -> pose."""
        i = np.asarray(i).astype(int) % 1200
        m = self.mat
        return np.column_stack([m.centre[i] + m.normal[i] * np.asarray(lat)[:, None], m.dir[i] + turn])

    # ---- belief along the lane: many places at once, so one bad frame cannot lose the car
    BINS = 400                                   # 0.08 W each

    def _start_belief(self):
        self.V = np.full(self.BINS, -9.0)
        i, _ = self.mat.nearest(self.pose[0], self.pose[1], self.mat.centre)
        k = np.arange(-6, 7)
        self.V[(i // 3 + k) % self.BINS] = -0.08 * np.abs(k)
        self.lat = np.zeros(self.BINS)
        self.dh = np.zeros(self.BINS)
        self.lat[:], self.dh[:] = self._lane_state(self.pose, i)

    def _lane_state(self, pose, i):
        m = self.mat
        return (float((pose[:2] - m.centre[i]) @ m.normal[i]),
                float(np.clip(np.angle(np.exp(1j * (pose[2] - m.dir[i]))), -1.2, 1.2)))

    def track(self, frame, ds, dyaw, slack=0.05):
        """ds (W) and dyaw (rad): how far the car should have moved since the last frame."""
        m, r, B = self.mat, self.rng, self.BINS
        if self.pose is None:
            self.locate(frame)
            self._start_belief()
            return self.pose, self.quality
        if not hasattr(self, "V"):
            self._start_belief()
        x, y, a = self.pose
        rx, ry = x - self.back * math.cos(a), y - self.back * math.sin(a)
        rx, ry, a = rx + ds * math.cos(a + dyaw / 2), ry + ds * math.sin(a + dyaw / 2), a + dyaw
        prior = np.array([rx + self.back * math.cos(a), ry + self.back * math.sin(a), a])

        # 1. move the belief forward: between "hardly moved" and "faster than expected"
        cell = 3 * m.cstep
        ks = np.arange(-1, int((ds * 1.5 + slack + 0.10) / cell) + 2)
        miss = np.maximum(np.abs(ks * cell - ds) - 0.5 * cell, 0) / (slack + 0.35 * abs(ds) + 0.02)
        moved = np.stack([np.roll(self.V, k) for k in ks]) - 0.05 * miss[:, None] ** 2
        pick = moved.argmax(0)
        V = moved.max(0)
        src = (np.arange(B) - ks[pick]) % B
        d3 = m.dir[::3]
        self.lat, self.dh = self.lat[src], np.clip(
            self.dh[src] + dyaw - np.angle(np.exp(1j * (d3 - d3[src]))), -1.1, 1.1)

        # 2. compare the picture with the map at the likely places
        obs = self.observe(frame)
        worth = min(1.0, self.detail / 0.25)
        act = np.argsort(-V)[:26]
        act = act[V[act] > V.max() - 1.6]
        n1, n2 = 14, 22
        la = np.hstack([self.lat[act][:, None] + r.normal(0, 0.07, (len(act), n1)), r.uniform(-.48, .48, (len(act), n2))])
        dh = np.hstack([self.dh[act][:, None] + r.normal(0, 0.09, (len(act), n1)), r.uniform(-.75, .75, (len(act), n2))])
        la[:, 0], dh[:, 0] = self.lat[act], self.dh[act]
        la = np.clip(la, -.5, .5)
        poses = self.on_track(np.repeat(act * 3 + 1, n1 + n2), la.ravel(), dh.ravel())
        sc = self.score(poses, obs, soft=True).reshape(len(act), -1) * worth
        sc = sc - 0.10 * np.minimum(((la - self.lat[act][:, None]) / 0.2) ** 2 + ((dh - self.dh[act][:, None]) / 0.25) ** 2, 2.5)
        k = sc.argmax(1)
        rows = np.arange(len(act))
        new = np.full(B, -9.0)
        new[act] = 0.88 * (V[act] - V.max()) + 0.5 * (sc[rows, k] - sc.max())
        self.lat[act], self.dh[act] = la[rows, k], dh[rows, k]
        self.V = new

        if self.bad > 6 and self.bad % 8 == 7:          # lost: look at the whole track again
            b = np.arange(0, B, 3)
            la, dh = [g.ravel() for g in np.meshgrid([-.3, -.1, .1, .3], [-.6, -.35, -.12, .12, .35, .6])]
            allp = self.on_track(np.repeat(b * 3 + 1, len(la)), np.tile(la, len(b)), np.tile(dh, len(b)))
            g = np.concatenate([self.score(allp[i:i + 1200], obs, soft=True) for i in range(0, len(allp), 1200)])
            g = g.reshape(len(b), -1)
            k = g.argmax(1)
            v = 0.5 * worth * (g.max(1) - g.max()) - 0.25
            better = v > self.V[b]
            self.V[b[better]] = v[better]
            self.lat[b[better]], self.dh[b[better]] = la[k][better], dh[k][better]
            new = self.V
            act = np.argsort(-new)[:26]

        # 3. sharpen the best places on the detailed map
        top = act[np.argsort(-new[act])[:5]]
        seeds = np.vstack([prior[None], self.on_track(top * 3 + 1, self.lat[top], self.dh[top])])
        sv = np.r_[0.0 if new[self.mat.nearest(*prior[:2], m.centre)[0] // 3] > new.max() - 0.35 else -0.5, new[top] - new.max()]
        best, bias = seeds, sv
        for sig, n in ((0.6, 24), (0.25, 14), (0.1, 10)):
            c = np.vstack([best, np.repeat(best, n, 0) + r.normal(0, 1, (len(best) * n, 3)) * np.array([.07, .07, .06]) * sig])
            bb = np.r_[bias, np.repeat(bias, n)]
            raw = self.score(c, obs)
            far = np.minimum((((c[:, :2] - prior[:2]) / 0.12) ** 2).sum(1) + (np.angle(np.exp(1j * (c[:, 2] - prior[2]))) / 0.12) ** 2, 12)
            tot = raw * worth + 0.6 * bb - 0.012 * far
            o = np.argsort(-tot)[:8]
            best, bias = c[o], bb[o]
        q = float(raw[o[0]])
        self.pose, self.quality = best[0], q
        i, _ = m.nearest(best[0][0], best[0][1], m.centre)
        self.lat[i // 3], self.dh[i // 3] = self._lane_state(best[0], i)
        self.bad = self.bad + 1 if q < 0.40 else 0
        return self.pose, q


class MatDriver:
    """Follows the planned line and learns the car's real speed and steering while driving."""

    def __init__(self, mat, cam, cfg, tracker=None):
        self.mat, self.cam, self.cfg = mat, cam, cfg
        self.tracker = tracker or MatTracker(mat, cam, cfg.axle_back)
        self.start_pose = None
        self.log, self.prev, self.wheel, self.speed = [], None, 50.0 + cfg.steer_trim, 0.0
        self.gain = cfg.speed_at_100 / 100           # W per second for each 1% of speed
        full = math.tan(math.radians(cfg.max_steer_deg)) / cfg.wheelbase
        self.turn = np.array([-full * cfg.steer_trim / 50, full])     # curvature = turn . (1, wheel)
        self.P = np.diag([0.3, 0.3])
        self.v, self.k, self.hist = 0.0, 0.0, []
        self.progress, self.idx, self.good, self.off = 0, None, 0, 0.0
        self.shift, self.shift_from, self.lane_off = None, 0, 0.0
        self.latency, self.track_log, self.boost, self.next_check = cfg.latency_s, [], 0.0, 0.0

    def _command_at(self, t):
        w, s = 50.0 + self.cfg.steer_trim, 0.0
        for tt, ww, ss in self.log:
            if tt <= t:
                w, s = ww, ss
        return (w - 50) / 50, s

    def _advance(self, v, k, t0, t1):
        """Simple motor and steering model between two moments. Returns v, k, distance, turn."""
        ds = da = 0.0
        n = max(1, int(round((t1 - t0) / 0.02)))
        dt = (t1 - t0) / n
        for i in range(n):
            w, s = self._command_at(t0 + (i + 0.5) * dt)
            v += (self.gain * s - v) * min(1, dt / 0.15)
            k += (self.turn @ (1.0, w) - k) * min(1, dt / 0.08)
            ds += v * dt
            da += v * k * dt
        return v, k, ds, da

    def _learn(self, t):
        """Compare the movement seen in the last 0.4 s with the movement we commanded."""
        self.hist = [h for h in self.hist if t - h[0] < 0.45]
        if len(self.hist) < 8 or self.good < 12:
            return
        a, b = self.hist[0], self.hist[-1]
        seen = float(np.sum([h[1] for h in self.hist[1:]]))
        model = float(np.sum([h[2] for h in self.hist[1:]]))
        turned = float(np.angle(np.exp(1j * (b[3] - a[3]))))
        if model > 0.15 and seen < 0.03 and self.speed > 5:
            self.boost = min(30.0, self.boost + 0.5)       # the motor hums but the car does not move
            return
        if model > 0.10:
            self.gain *= 1 + 0.04 * float(np.clip(seen / model - 1, -0.5, 0.5))
        if seen > 0.12:
            w = np.mean([h[4] for h in self.hist[1:]])
            x = np.array([1.0, w])
            g = self.P @ x / (6.0 + x @ self.P @ x)
            self.turn = self.turn + g * (turned / seen - self.turn @ x)
            self.P = self.P - np.outer(g, x @ self.P) + np.eye(2) * 0.0004
            base = math.tan(math.radians(self.cfg.max_steer_deg)) / self.cfg.wheelbase
            self.turn = np.clip(self.turn, [-0.35 * base, 0.45 * base], [0.35 * base, 1.8 * base])

    def _learn_latency(self, t):
        """Slide our steering commands against the turning seen in the video; best overlap = delay."""
        if t < self.next_check or len(self.track_log) < 45 or self.good < 12:
            return
        self.next_check = t + 0.4
        tt, yaw, _ = np.array(self.track_log).T
        yaw = np.unwrap(yaw)
        n = 4
        rate, mid = (yaw[n:] - yaw[:-n]) / (tt[n:] - tt[:-n]), (tt[n:] + tt[:-n]) / 2
        ct, cw, cs = np.array(self.log).T
        grid = np.arange(0.04, 0.61, 0.02)
        fit = []
        for lag in grid:
            i = np.clip(np.searchsorted(ct, mid - lag - 0.08, side="right") - 1, 0, len(ct) - 1)
            x = (self.turn[0] + self.turn[1] * (cw[i] - 50) / 50) * cs[i]
            ok = mid - lag - 0.08 > ct[0]
            if ok.sum() < 28 or x[ok].std() < 1e-3:
                return
            fit.append(np.corrcoef(x[ok], rate[ok])[0, 1])
        k = int(np.argmax(fit))
        if fit[k] > 0.75:
            self.latency += 0.3 * float(np.clip(grid[k] + 0.04 - self.latency, -0.1, 0.1))

    def learned(self):
        return {"gain": round(self.gain, 5), "turn": [round(float(v), 4) for v in self.turn],
                "latency_s": round(self.latency, 3)}

    def remember(self, saved):
        self.gain, self.latency = saved["gain"], saved["latency_s"]
        self.turn = np.array(saved["turn"], float)

    def step(self, frame, t):
        c, m = self.cfg, self.mat
        self._learn_latency(t)
        seen_t = t - self.latency
        if self.prev is None:
            self.tracker.pose = self.start_pose
            ds = da = 0.0
        else:
            self.v, self.k, ds, da = self._advance(self.v, self.k, min(self.last_seen_t, seen_t), seen_t)
        old = self.tracker.pose
        pose, q = self.tracker.track(frame, ds, da)
        self.good = self.good + 1 if q > (0.4 if self.mat.board else 0.5) else 0
        if old is not None:
            back = self.tracker.back
            ax = lambda p: p[:2] - back * np.array([math.cos(p[2]), math.sin(p[2])])
            d = ax(pose) - ax(old)
            moved = float(d @ [math.cos(pose[2]), math.sin(pose[2])])
            self.hist.append((t, moved, ds, float(pose[2]), self._command_at(seen_t - 0.08)[0]))
            self._learn(t)
        self.prev, self.last_seen_t = t, seen_t
        self.track_log = self.track_log[-140:] + [(t, float(pose[2]), q)]

        # where will the rear axle be when this command arrives?
        _, _, ahead, turn = self._advance(self.v, self.k, seen_t, t + 0.02)
        a = pose[2] + turn
        x = pose[0] - c.axle_back * math.cos(pose[2]) + ahead * math.cos(pose[2] + turn / 2)
        y = pose[1] - c.axle_back * math.sin(pose[2]) + ahead * math.sin(pose[2] + turn / 2)
        i, off = m.nearest(x, y)
        self.lane_off = m.nearest(pose[0] - c.axle_back * math.cos(pose[2]), pose[1] - c.axle_back * math.sin(pose[2]), m.centre)[1]
        if self.idx is not None:
            self.progress += (i - self.idx + 600) % 1200 - 600
        self.idx, self.off = i, off
        if self.shift is None:                       # join the planned line gently from where the car stands
            nx, ny = -math.sin(m.heading[i]), math.cos(m.heading[i])
            self.shift = float((x - m.line[i][0]) * nx + (y - m.line[i][1]) * ny) if m.board else 0.0
            self.shift_from = self.progress
        speed_now = self.gain * self.speed
        look = float(np.clip(c.lookahead * 0.45 + 0.14 * speed_now, 0.28, 0.75))
        j = (i + int(look / m.step)) % 1200
        left = max(0.0, 1 - (self.progress - self.shift_from + look / m.step) * m.step / 3.5) if m.board else 0.0
        tx, ty = m.line[j] + self.shift * left * np.array([-math.sin(m.heading[j]), math.cos(m.heading[j])]) - [x, y]
        off = abs(off - abs(self.shift) * left) if m.board else off
        side = -tx * math.sin(a) + ty * math.cos(a)
        want_k = 2 * side / max(tx * tx + ty * ty, 0.02)
        wheel = 50 + 50 * (want_k - self.turn[0]) / self.turn[1]
        self.wheel = float(np.clip(0.25 * self.wheel + 0.75 * wheel, 0, 100))

        reach = int((0.35 + 0.35 * speed_now) / m.step)
        bend = float(np.abs(m.curv[(i + np.arange(-4, reach)) % 1200]).max())
        want = c.speed_max - (c.speed_max - c.speed_min) * min(1.0, max(0.0, bend - 0.4) / 1.2)
        if off > 0.18:
            want = min(want, c.speed_min)
        if q < 0.35 and self.tracker.bad > 8:
            want = 0.0 if self.tracker.bad > 25 else min(want, c.speed_min * 0.7)
        if want > 0:
            want = min(100.0, max(want, c.speed_min * 0.7) + self.boost)
        self.speed = float(min(want, self.speed + (0.5 if m.board else 3.0)))
        self.log = self.log[-170:] + [(t, self.wheel, self.speed)]
        return self._lane(pose, q), self.wheel, self.speed

    def to_image(self, pts):
        """Track points (W, from the camera) -> picture, for the overlay."""
        if self.mat.board:
            u, v, _ = self.cam.project(pts[:, 0], np.maximum(pts[:, 1], 0.1))
        else:
            u, v = MatTracker.project(pts[:, 0], np.maximum(pts[:, 1], 0.1), self.cam)
        return np.stack([u, v], 1)

    def _lane(self, pose, q):
        """The lane centre ahead, seen from the camera, for the overlay."""
        i, _ = self.mat.nearest(pose[0], pose[1], self.mat.centre)
        p = self.mat.centre[(i + np.arange(0, 110, 3)) % 1200] - pose[:2]
        cs, sn = math.cos(pose[2]), math.sin(pose[2])
        pts = np.stack([-p[:, 0] * sn + p[:, 1] * cs, p[:, 0] * cs + p[:, 1] * sn], 1)
        return Lane(np.zeros(5), pts, q)

    @property
    def laps(self):
        return self.progress / 1200


def fit_camera(frames, mat, start=None, seed=0):
    """Car standing still on the mat: find the camera height and horizon that match the map best."""
    base = {"cam_height": MAT_CAM, **RACE_CAMERA}
    rng = np.random.default_rng(seed)

    def test(p, poses, wide):
        cam, _ = camera_for(p["cam_height"], horizon=p["horizon"], focal=p["focal"], cx=p["cx"])
        tr = MatTracker(mat, cam, 0.1, seed)
        q, out = 0.0, []
        for f, pose in zip(frames, poses):
            tr.asphalt = None
            obs = tr.observe(f)
            b, v = tr._refine(pose[None], obs, spread=(wide, wide, wide * 0.7))
            q += v / len(frames)
            out.append(b)
        # all cars carry the same camera: stay near the known values unless the picture clearly disagrees
        q -= 0.012 * (((p["cam_height"] - MAT_CAM) / 0.02) ** 2 + ((p["cx"] - 433) / 14) ** 2
                      + ((p["horizon"] - 233) / 14) ** 2 + ((p["focal"] - 530) / 60) ** 2)
        return q, p, out

    cam, _ = camera_for(**base)
    tr = MatTracker(mat, cam, 0.1, seed)
    pose, _ = tr.locate(frames[0], start)
    best = test(base, [pose] * len(frames), 0.12)
    for sig in (1.0, 0.6, 0.35, 0.2):
        for _ in range(60):
            p = dict(best[1])
            p["horizon"] = float(np.clip(p["horizon"] + rng.normal(0, 7) * sig, 205, 268))
            p["cam_height"] = float(np.clip(p["cam_height"] + rng.normal(0, 0.018) * sig, 0.15, 0.29))
            p["focal"] = float(np.clip(p["focal"] + rng.normal(0, 30) * sig, 380, 680))
            p["cx"] = float(np.clip(p["cx"] + rng.normal(0, 8) * sig, 390, 465))
            r = test(p, best[2], 0.10 * sig + 0.02)
            if r[0] > best[0]:
                best = r
    return best
