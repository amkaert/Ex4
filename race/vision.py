"""Find the lane centre in an FPV frame.

1. Warp the floor to a top view ("bird's eye").
2. Keep thin lines only (dark on bright, or bright on dark: picked automatically).
3. Short pieces are dashes (centre line), long pieces are borders.
4. Try many possible centre curves and keep the one that best has dashes under it
   and borders half a lane to each side. Start from the previous frame's answer.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Camera, Control

PPW = 50                 # top-view pixels per lane width
X_RANGE = 1.8            # W to each side
Z_NEAR, Z_FAR = 0.45, 3.3
S = np.linspace(0.0, 2.7, 28)   # arc length along the centre curve, starting beside the camera
SEG = 0.7                # the curvature may change every SEG
DS = S[1] - S[0]
MIN_CONF = 0.15
PAD = 60                 # pixels around the top view, for the remembered lane


@dataclass
class Lane:
    params: np.ndarray    # x0, heading, then the curvature of three pieces
    points: np.ndarray    # (N,2) x right, z forward, in W, from the camera
    conf: float


K1, K2, K3 = np.clip(S, 0, SEG), np.clip(S - SEG, 0, SEG), np.maximum(S - 2 * SEG, 0)


def curve(p):
    """p: (N,5) -> x, z, heading arrays of shape (N, len(S)). S=0 is level with the camera, so
    the curve also covers the floor the camera cannot see: tight corners happen there."""
    p = np.atleast_2d(p)
    th = p[:, 1:2] + p[:, 2:3] * K1 + p[:, 3:4] * K2 + p[:, 4:5] * K3
    mid = (th[:, 1:] + th[:, :-1]) / 2
    zero = np.zeros((len(p), 1))
    x = p[:, :1] + np.hstack([zero, np.cumsum(np.sin(mid), 1) * DS])
    z = np.hstack([zero, np.cumsum(np.cos(mid), 1) * DS])
    return x, z, th


class LaneFinder:
    def __init__(self, cam=None, seed=0, lines="auto", axle_back=None):
        """lines: "dark" (marker on a board), "bright" (white on a dark mat) or "auto"."""
        self.lines = lines
        self.axle_back = Control().axle_back if axle_back is None else axle_back
        self.cam = cam or Camera()
        self.rng = np.random.default_rng(seed)
        self.w, self.h = int(2 * X_RANGE * PPW), int((Z_FAR - Z_NEAR) * PPW)
        c = self.cam
        px, pz = np.meshgrid(np.arange(self.w), np.arange(self.h))
        X, Z = px / PPW - X_RANGE, Z_FAR - pz / PPW
        u = c.cx + c.focal * X / Z
        v = c.horizon + c.focal * c.cam_height / Z
        self.map = cv2.convertMaps(u.astype(np.float32), v.astype(np.float32), cv2.CV_16SC2)
        self.visible = ((u > 3) & (u < c.width - 4) & (v < c.height - 3)).astype(np.uint8)
        self.inner = cv2.erode(self.visible, np.ones((7, 7), np.uint8),
                               borderType=cv2.BORDER_CONSTANT, borderValue=0)
        self.near = (self.visible > 0) & (Z < 1.4)
        self.reset()

    def reset(self):
        self.last, self.misses, self.asphalt = None, 0, None
        self.polarity, self.votes = {"dark": (1, 99), "bright": (-1, 99)}.get(self.lines, (0, 0))
        self.misses = 0

    # ---- step 1-3
    def mat_maps(self, frame):
        """Printed mat: the lane is a ribbon of dark asphalt with white dashes in the middle.
        Everything big and not asphalt (white line, red kerb, sand, grass, floor) is "outside"."""
        top = cv2.remap(cv2.GaussianBlur(frame, (3, 3), 0), *self.map, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        vis = self.visible > 0
        v = top.max(2).astype(np.float32)
        level = float(np.percentile(v[self.near], 25))          # asphalt is most of what is near
        self.asphalt = level if self.asphalt is None else 0.9 * self.asphalt + 0.1 * level
        white = max(float(np.percentile(v[vis], 98)), self.asphalt + 60)
        mask = ((v > self.asphalt + 0.42 * (white - self.asphalt)) & vis).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        ext = np.hypot(st[:, 2], st[:, 3]) / PPW
        area = st[:, 4] / PPW ** 2
        edge = np.zeros(n, bool)
        edge[np.unique(lab[vis & (self.inner == 0)])] = True
        dash = (st[:, 4] >= 5) & (ext < 0.40) & (area < 0.035)
        big = (ext >= 0.55) | (area > 0.06)
        either = edge & ~big & (ext > 0.12)
        dash[0] = big[0] = either[0] = False
        outside = big[lab]
        rim = outside & (cv2.dilate((~outside & vis).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        self.debug = (cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), mask)
        return self._soft(dash[lab]), self._soft(rim | either[lab]), self._soft(outside)

    def line_maps(self, frame):
        if self.lines == "bright":
            return self.mat_maps(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        top = cv2.remap(cv2.GaussianBlur(gray, (3, 3), 0), *self.map, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        closed = cv2.morphologyEx(top, cv2.MORPH_CLOSE, k)
        opened = cv2.morphologyEx(top, cv2.MORPH_OPEN, k)
        dark = closed.astype(np.int16) - top
        bright = top.astype(np.int16) - opened
        vis = self.visible > 0
        surface = np.percentile(top[vis], 85)
        # Bright board -> dark lines. Dark mat -> bright lines. Decided in the first
        # second and then locked, so a dark floor around the board cannot flip it.
        dark_m = (dark > np.maximum(16, closed * 0.18)) & (closed > 0.6 * surface) & vis
        bright_m = (bright > 45) & (opened < 110) & vis
        if self.votes < 25:
            self.polarity += 1 if np.median(top[self.near]) > 95 else -1
            self.votes += 1
        mask = (dark_m if self.polarity >= 0 else bright_m)
        mask = mask.astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        ext = np.hypot(st[:, 2], st[:, 3]) / PPW
        area = st[:, 4]
        edge = np.zeros(n, bool)
        edge[np.unique(lab[(self.visible > 0) & (self.inner == 0)])] = True
        is_dash = (area >= 5) & (ext < 0.42)
        is_solid = (area >= 12) & ((ext >= 0.42) | (edge & (ext > 0.12)))
        blob = area / PPW ** 2 / np.maximum(ext, 0.05) > 0.2     # drawings, signs: too fat for a line
        is_solid &= ~blob
        is_dash[0] = is_solid[0] = False
        self.debug = (top, mask)
        # A dash cut by the picture edge may look like either, so it never counts against the centre.
        long_line = is_solid & (ext >= 0.42)
        return self._soft(is_dash[lab]), self._soft(is_solid[lab]), self._soft(long_line[lab])

    @staticmethod
    def _soft(m):
        d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3) / PPW
        return np.exp(-(np.minimum(d, 1.0) / 0.07) ** 2 / 2)

    # ---- step 4
    def _look(self, img, x, z):
        i = np.round((x + X_RANGE) * PPW).astype(int)
        j = np.round((Z_FAR - z) * PPW).astype(int)
        ok = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        i, j = np.where(ok, i, 0), np.where(ok, j, 0)
        ok &= self.visible[j, i] > 0
        return np.where(ok, img[j, i], 0.0), ok

    def _score(self, p, dash, solid, long_line):
        x, z, th = curve(p)
        wt = np.linspace(1.0, 0.5, len(S))[None]
        nx, nz = np.cos(th) * 0.5, -np.sin(th) * 0.5
        d, ok = self._look(dash, x, z)
        s, _ = self._look(long_line, x, z)
        total = ((1.6 * d - 1.3 * s) * wt).sum(1)
        norm = (ok * wt).sum(1)
        for sg in (-1, 1):
            b, okb = self._look(solid, x + sg * nx, z + sg * nz)
            bd, _ = self._look(dash, x + sg * nx, z + sg * nz)
            total += ((b - 0.6 * bd) * wt).sum(1)
            norm += (okb * wt).sum(1)
        # Hypotheses that are mostly outside the picture cannot win on a few lucky points.
        return total / np.maximum(norm, 0.40 * 3 * wt.sum()) \
            - 0.006 * (p[:, 2:] ** 2).sum(1) - 0.006 * (np.diff(p[:, 2:], axis=1) ** 2).sum(1) \
            - 0.35 * s.max(1)          # a lane centre never crosses a border

    def _predict(self, ds, dyaw):
        """Move the remembered lane by the car's own motion since the last frame."""
        q = self.path - [ds * np.sin(dyaw / 2), ds * np.cos(dyaw / 2)]
        c, s = np.cos(dyaw), np.sin(dyaw)
        # the camera sits ahead of the rear axle, so turning also swings it sideways
        back = self.axle_back
        x, z = q[:, 0], q[:, 1] + back
        self.path = np.stack([x * c - z * s, x * s + z * c - back], 1)
        img = np.full((self.h + 2 * PAD, self.w + 2 * PAD), 255, np.uint8)
        px = np.stack([(self.path[:, 0] + X_RANGE) * PPW, (Z_FAR - self.path[:, 1]) * PPW], 1) + PAD
        cv2.polylines(img, [np.round(px).astype(np.int32)], False, 0, 1)
        self.near_path = cv2.distanceTransform(img, cv2.DIST_L2, 3) / PPW
        p = self.last.copy()
        p[0] += np.sin(p[1]) * ds - dyaw * back
        p[1] += p[2] * ds - dyaw
        return p

    def _penalty(self, p, prior, weight):
        if prior is None:
            return 0.10 * p[:, 0] ** 2 + 0.05 * p[:, 1] ** 2
        x, z, _ = curve(p)
        i = np.clip(np.round((x[:, :9] + X_RANGE) * PPW).astype(int) + PAD, 0, self.w + 2 * PAD - 1)
        j = np.clip(np.round((Z_FAR - z[:, :9]) * PPW).astype(int) + PAD, 0, self.h + 2 * PAD - 1)
        return weight * np.minimum(self.near_path[j, i], 0.6).mean(1)

    def find(self, frame, motion=None):
        """motion: (distance in W, turn in radians) since the last frame, if known."""
        c = self.cam
        if frame.shape[1] != c.width or frame.shape[0] != c.height:
            frame = cv2.resize(frame, (c.width, c.height), interpolation=cv2.INTER_AREA)
        maps = self.line_maps(frame)
        lim = np.array([0.9, 1.3, 2.6, 2.6, 2.6])
        sd = np.array([.12, .2, .7, .8, .8])
        weight = 0.4 if motion is None else 1.1
        prior = self._predict(*(motion or (0.0, 0.0))) if self.last is not None and self.misses < 15 else None
        r = self.rng
        wide = r.uniform(-1, 1, (1200 if prior is None else 250, 5)) * lim
        if prior is None:
            cand = wide
        else:
            cand = np.vstack([prior, prior + r.normal(0, 1, (400, 5)) * sd, wide])
        best = None
        for sig in (None, 0.5, 0.2, 0.08):
            if sig is not None:
                top = best[:12]
                cand = np.vstack([top, np.repeat(top, 14, 0)
                                  + r.normal(0, 1, (len(top) * 14, 5)) * sd * sig])
            cand = np.clip(cand, -lim, lim)
            raw = self._score(cand, *maps)
            sc = raw - self._penalty(cand, prior, weight)
            order = np.argsort(-sc)
            best = cand[order]
        p, conf = best[0], float(raw[order[0]])
        if conf > MIN_CONF:
            self.misses = 0
            self.last = p if prior is None else 0.9 * p + 0.1 * prior
            x, z, _ = curve(self.last)
            self.path = np.stack([x[0], z[0]], 1)
        else:
            self.misses += 1
            if prior is None:
                return None
            self.last = prior          # not seen: trust the remembered lane for a moment
        return Lane(self.last, self.path.copy(), conf)

    def to_image(self, pts):
        c = self.cam
        z = np.maximum(pts[:, 1], 0.1)
        return np.stack([c.cx + c.focal * pts[:, 0] / z,
                         c.horizon + c.focal * c.cam_height / z], 1)


def fit_lane_width(frames, lines="dark"):
    """The camera height in lane widths depends on the track: a wide lane makes it small.
    The car must stand on a straight. Fits three parallel straight lines; returns (value, confidence)."""
    x0, th = np.meshgrid(np.linspace(-0.4, 0.4, 41), np.linspace(-0.3, 0.3, 41))
    cand = np.zeros((x0.size, 5))
    cand[:, 0], cand[:, 1] = x0.ravel(), th.ravel()
    near = S < 1.7                    # the straight may end further ahead
    x, z, a = (v[:, near] for v in curve(cand))
    heights = np.geomspace(0.13, 0.50, 55)
    scores = []
    for h in heights:
        f = LaneFinder(Camera(cam_height=float(h)), lines=lines)
        total = 0.0
        for fr in frames:
            dash, solid, long_line = f.line_maps(cv2.resize(fr, (f.cam.width, f.cam.height)))
            side = []
            for sg in (-0.5, 0.5):
                v, ok = f._look(solid, x + sg * np.cos(a), z - sg * np.sin(a))
                side.append(v.sum(1) / np.maximum(ok.sum(1), 5))
            d, ok = f._look(dash, x, z)
            s, _ = f._look(long_line, x, z)
            mid = (d - s).sum(1) / np.maximum(ok.sum(1), 5)
            total += float((np.minimum(*side) + 0.7 * mid).max())   # both borders must fit
        scores.append(total / len(frames))
    i = int(np.argmax(scores))
    return float(heights[i]), scores[i]
