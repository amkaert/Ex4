"""Save one run: original.mp4, overlay.mp4, commands.csv (one row per video frame)."""
import csv
import os
import queue
import threading
import time

import cv2


class Recorder:
    def __init__(self, name, fps=25.0, root="runs", original=True):
        self.dir = os.path.join(root, time.strftime("%Y%m%d_%H%M%S_") + name)
        os.makedirs(self.dir, exist_ok=True)
        self.fps, self.keep_original = fps, original
        self.q, self.vids, self.n = queue.Queue(), {}, 0
        self.f = open(os.path.join(self.dir, "commands.csv"), "w", newline="")
        self.csv = csv.writer(self.f)
        self.csv.writerow(["time", "frame", "wheel", "speed"])
        self.th = threading.Thread(target=self._work)
        self.th.start()

    def add(self, t, frame, overlay, wheel, speed):
        self.q.put((t, self.n, frame if self.keep_original else None, overlay, wheel, speed))
        self.n += 1

    def _write(self, name, img):
        if name not in self.vids:
            h, w = img.shape[:2]
            self.vids[name] = cv2.VideoWriter(os.path.join(self.dir, name + ".mp4"),
                                              cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self.vids[name].write(img)

    def _work(self):
        while (item := self.q.get()) is not None:
            t, n, frame, overlay, wheel, speed = item
            if frame is not None:
                self._write("original", frame)
            self._write("overlay", overlay)
            self.csv.writerow([f"{t:.3f}", n, f"{wheel:.1f}", f"{speed:.1f}"])

    def close(self):
        self.q.put(None)
        self.th.join()
        self.f.close()
        for v in self.vids.values():
            v.release()
        return self.dir
