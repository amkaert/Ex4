"""Preliminary requirement 1: lane centre + wheel/speed on a recorded FPV video.

    python overlay_video.py path/to/video.mp4 [dark|bright]     colour of the track lines; default: automatic
"""
import os
import sys
import time

import cv2
import numpy as np

from race.control import Driver
from race.overlay import draw
from race.recorder import Recorder
from race.vision import LaneFinder


def main(path, lines="auto"):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 5 < fps < 61 else 25.0
    finder, driver = LaneFinder(lines=lines), Driver()
    rec = Recorder(os.path.splitext(os.path.basename(path))[0], fps, original=False)
    n, seen, ms = 0, 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        lane = finder.find(frame)
        wheel, speed = driver.step(lane, n / fps)
        ms.append((time.perf_counter() - t0) * 1000)
        seen += lane is not None and lane.conf >= driver.cfg.min_conf
        rec.add(n / fps, frame, draw(frame, finder, lane, wheel, speed), wheel, speed)
        n += 1
    out = rec.close()
    print(f"{n} frames | lane seen in {100 * seen / max(n, 1):.1f}% | "
          f"compute {np.mean(ms):.1f} ms avg, {np.percentile(ms, 99):.1f} ms p99 "
          f"(budget {1000 / fps:.0f} ms)\nsaved to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3]) if len(sys.argv) > 1 else sys.exit(__doc__)
