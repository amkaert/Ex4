"""Lane -> wheel % and speed %.   Wheel: 0 = full left, 50 = straight, 100 = full right."""
import math

import numpy as np

from .config import Control


class Driver:
    def __init__(self, cfg=None):
        self.cfg = cfg or Control()
        self.reset()

    def reset(self):
        self.wheel, self.speed = 50.0, 0.0
        self.last_seen = None
        self.log = []                 # (time, wheel, speed) of recent commands

    def motion(self, t0, t1):
        """Distance (W) and turn (rad) between two frames, from the commands in effect then."""
        c, ds = self.cfg, 0.0
        wheel, speed = 50.0 + c.steer_trim, 0.0
        for t, w, s in self.log:
            if t <= t1 - c.latency_s - 0.08:      # 0.08 s: motor and steering response
                wheel, speed = w, s
        ds = speed / 100 * c.speed_at_100 * min(t1 - t0, 0.2)
        return ds, ds * self._curv(wheel)

    def _curv(self, wheel):
        c = self.cfg
        return math.tan((wheel - c.steer_trim - 50) / 50 * math.radians(c.max_steer_deg)) / c.wheelbase

    def step(self, lane, t):
        out = self._decide(lane, t)
        self.log = self.log[-40:] + [(t, *out)]
        return out

    def _decide(self, lane, t):
        """t in seconds. Returns (wheel, speed)."""
        c = self.cfg
        if lane is None or lane.conf < c.min_conf:
            # Not seen: slow down and follow the remembered lane, then stop.
            if lane is None or self.last_seen is None or t - self.last_seen > c.lost_stop_s:
                self.speed = 0.0
                return self.wheel, self.speed
            self.speed = min(self.speed, c.speed_min)
        else:
            self.last_seen = t

        full = math.radians(c.max_steer_deg)
        # Where will the car be when this command takes effect?
        dist = self.speed / 100 * c.speed_at_100 * c.latency_s
        yaw = self._curv(self.wheel) * dist
        x = dist * math.sin(yaw / 2)
        z = -c.axle_back + dist * math.cos(yaw / 2)

        dx, dz = lane.points[:, 0] - x, lane.points[:, 1] - z
        lat = dx * math.cos(yaw) - dz * math.sin(yaw)
        fwd = dx * math.sin(yaw) + dz * math.cos(yaw)
        r = np.hypot(lat, fwd)
        i = int(np.argmin(np.abs(r - (c.lookahead + c.axle_back)) + 10 * (fwd < 0)))
        steer = math.atan(2 * c.wheelbase * lat[i] / max(r[i], 0.2) ** 2)
        wheel = 50 + 50 * steer / full + c.steer_trim
        self.wheel = float(np.clip(0.3 * self.wheel + 0.7 * wheel, 0, 100))

        bend = max(abs(lane.params[2]), abs(lane.params[3])) / 2.0
        want = c.speed_max - (c.speed_max - c.speed_min) * min(1.0, bend)
        self.speed = float(min(want, self.speed + 4.0))   # slow down at once, speed up gently
        return self.wheel, self.speed
