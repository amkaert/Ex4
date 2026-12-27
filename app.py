"""The race app. Run it on the laptop, open it on a phone in the same WiFi.

    python app.py          real car
    python app.py --sim    simulator, no car needed
"""
import os
import socket
import sys
import threading
import time

import cv2
from flask import Flask, Response, jsonify, request, send_file

from race.config import Control, car_control, load_board, load_mat, save_measured
from race.loop import race_board, race_mat
from race.recorder import Recorder
from race.sim import BoardSim, SimCar

SIM = "--sim" in sys.argv
PORT = 8000
HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = self.stop = False
        self.jpg, self.laps, self.wheel, self.speed, self.t = b"", 0, 50, 0, 0.0
        self.message = "Ready"

    def start(self, top, track, reverse, seconds):
        with self.lock:
            if self.running:
                return
            self.running, self.stop, self.laps, self.t = True, False, 0, 0.0
            self.message = "Connecting"
        threading.Thread(target=self._run, args=(top, track, reverse, seconds), daemon=True).start()

    def _run(self, top, track, reverse, seconds):
        car = rec = None
        try:
            mat = track == "mat"
            if SIM:
                car = SimCar("assets/race_mat", reverse, realtime=True, start=0.045) if mat else BoardSim(realtime=True)
                cfg, (camera, learned), board = Control(), (None, None), None
            else:
                from race.car import RealCar
                car, cfg, (camera, learned), board = RealCar(), car_control(), load_mat(), load_board()
            rec = Recorder("sim" if SIM else "car", root=os.path.join(HERE, "runs"))
            stop = lambda: self.stop
            if mat:
                out, camera, learned = race_mat(car, seconds, rec, lambda *a: self._frame(car, *a), top, reverse,
                                                stop, camera, learned, cfg.steer_trim, cfg.max_steer_deg, self._say)
                if not SIM and learned:
                    save_measured(mat_camera=camera, mat_learned=learned)
                self.message = f"Done: {out['ended']}, {out['laps']} laps in {out['seconds']} s"
            else:
                out, board = race_board(car, seconds, rec, lambda *a: self._frame(car, *a), top, True, stop, board, self._say)
                if not SIM and board:
                    save_measured(mat_board=board)
                self.message = f"Done: {out['ended']}, {out['laps']} laps in {out['seconds']} s | delay {out.get('delay')} s"
        except Exception as e:
            self.message = f"Error: {e}"
        finally:
            if car:
                car.close()
            if rec:
                self.message += f" | saved in runs/{os.path.basename(rec.close())}"
            self.speed, self.running = 0, False

    def _say(self, text):
        self.message = text

    def _frame(self, car, img, wheel, speed, t, laps=None):
        self.jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        self.wheel, self.speed, self.t = wheel, speed, t
        if laps is not None:
            self.laps = max(0, int(laps))
        elif SIM:
            self.laps = int(car.laps)


state = State()


@app.get("/")
def page():
    return send_file(os.path.join(HERE, "web", "index.html"))


@app.get("/video")
def video():
    def frames():
        last = None
        while True:
            if state.jpg and state.jpg is not last:
                last = state.jpg
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + last + b"\r\n"
            time.sleep(0.03)
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=f")


@app.get("/status")
def status():
    return jsonify(running=state.running, message=state.message, laps=state.laps, sim=SIM,
                   wheel=round(state.wheel), speed=round(state.speed), t=round(state.t, 1))


@app.post("/start")
def start():
    d = request.get_json(force=True)
    top = max(8.0, min(100.0, float(d.get("speed", 14))))
    track = d.get("track") if d.get("track") in ("mat", "board") else "board"
    state.start(top, track, bool(d.get("reverse")), max(5.0, min(180.0, float(d.get("seconds", 60)))))
    return status()


@app.post("/stop")
def stop():
    state.stop = True
    return status()


@app.post("/lap")
def lap():
    state.laps += 1
    return status()


def my_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("172.16.11.1", 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    print(f"\n  On this computer:  http://localhost:{PORT}\n  On your phone:     http://{my_ip()}:{PORT}\n")
    app.run("0.0.0.0", PORT, threaded=True)
