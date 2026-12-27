"""Turn a photo of a paper track into a flat top view + centre line for the simulator.

    python -m race.make_track photo.jpg out_name x1,y1 x2,y2 x3,y3 x4,y4
Corners in photo pixels: top-left, top-right, bottom-right, bottom-left.
"""
import sys

import cv2
import numpy as np

H, W = 1500, 1050   # 100 x 70 cm board at 15 px/cm


def flatten(img, corners):
    M = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC)


def centre_line(top):
    """The lane is the ring between the two longest closed lines. Walk midway between them."""
    g = cv2.GaussianBlur(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((25, 25), np.uint8))
    m = cv2.dilate((dark > 25).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    order = 1 + np.argsort(-(st[1:, 2] * st[1:, 3]))
    outer, inner = lab == order[0], lab == order[1]
    fill = lambda b: cv2.drawContours(np.zeros(b.shape, np.uint8), cv2.findContours(
        b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
    A, B = fill(outer), fill(inner)
    da = cv2.distanceTransform(A, cv2.DIST_L2, 5)
    db = cv2.distanceTransform(1 - B, cv2.DIST_L2, 5)
    mid = ((da > db) & (A > 0)).astype(np.uint8)
    c = max(cv2.findContours(mid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
    k = 41
    c = np.stack([np.convolve(np.r_[c[-k:, i], c[:, i], c[:k, i]], np.ones(k) / k, "same")[k:-k]
                  for i in (0, 1)], 1)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T))]
    u = np.linspace(0, s[-1], 800, endpoint=False)
    c = np.stack([np.interp(u, s, np.r_[c[:, i], c[0, i]]) for i in (0, 1)], 1)
    ij = c.astype(int)
    width = float(np.median((da + db)[ij[:, 1], ij[:, 0]]))
    return c, width


if __name__ == "__main__":
    photo, name = sys.argv[1:3]
    top = flatten(cv2.imread(photo), [tuple(map(float, a.split(","))) for a in sys.argv[3:7]])
    c, width = centre_line(top)
    cv2.imwrite(f"assets/{name}.png", top)
    np.savez(f"assets/{name}.npz", centre=c, lane_px=width)
    L = np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T).sum()
    print(f"lane width {width:.0f}px = {width / 15:.1f} cm, lap {L / 15:.0f} cm = {L / width:.1f} lanes")
