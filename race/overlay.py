import cv2
import numpy as np

from .vision import MIN_CONF


def draw(frame, finder, lane, wheel, speed, note=""):
    """Yellow lane centre + required controls, on a copy resized to the working size."""
    c = finder.cam
    out = cv2.resize(frame, (c.width, c.height), interpolation=cv2.INTER_AREA)
    if lane is not None and lane.conf >= MIN_CONF:
        x, z = lane.points[:, 0], lane.points[:, 1]
        th = np.arctan2(np.gradient(x), np.gradient(z))
        half = np.stack([np.cos(th), -np.sin(th)], 1) * 0.035
        ok = z > 0.4
        if ok.any():
            ok = np.arange(len(ok)) >= int(np.argmax(ok))          # from the first visible point...
            if (z[ok] <= 0.4).any():                               # ...to where the lane turns out of view
                ok &= np.arange(len(ok)) < int(np.argmax(ok & (z <= 0.4)))
        poly = np.vstack([finder.to_image(lane.points + half)[ok],
                          finder.to_image(lane.points - half)[ok][::-1]])
        if len(poly) >= 4:
            layer = out.copy()
            pts = np.round(np.clip(poly, -4000, 4000) * 8).astype(np.int32)
            cv2.fillPoly(layer, [pts], (0, 230, 255), cv2.LINE_AA, 3)
            out = cv2.addWeighted(layer, 0.7, out, 0.3, 0)
    rows = [f"Wheel: {wheel:.0f}%", f"Speed: {speed:.0f}%"] + ([note] if note else [])
    for i, txt in enumerate(rows):
        for col, w in (((0, 0, 0), 5), ((60, 255, 90), 2)):
            cv2.putText(out, txt, (20, 40 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.95, col, w, cv2.LINE_AA)
    return out
