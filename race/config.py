"""All tunable numbers live here. Length unit: W = one lane width (border to border)."""
import json
import os
from dataclasses import dataclass, replace

MEASURED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "car.json")


@dataclass
class Camera:
    """Simple ground-plane camera, for a frame resized to width x height."""
    width: int = 848
    height: int = 478
    horizon: float = 236.0   # image row of the horizon
    focal: float = 470.0     # pixels
    cam_height: float = 0.339  # camera height, in lane widths
    cx: float = 424.0
    bend: float = 0.0        # lens distortion (0 = none, wide lens about 0.5)


@dataclass
class Control:
    lookahead: float = 0.65    # W, measured from the camera
    axle_back: float = 0.25    # W, rear axle behind the camera
    wheelbase: float = 0.30    # W
    max_steer_deg: float = 28.0  # real wheel angle at 0% / 100%
    speed_max: float = 20.0    # % on straights
    speed_min: float = 16.0    # % in the tightest corner
    min_conf: float = 0.15     # below this the lane counts as "not seen"
    lost_stop_s: float = 0.7   # stop after this long without a lane
    latency_s: float = 0.25    # camera + network delay (measure: calibrate.py latency)
    speed_at_100: float = 8.0  # W per second at 100% (measure: calibrate.py speed)
    steer_trim: float = 0.0    # % added to the wheel if the car pulls to one side
    steer_sign: int = 1        # -1 if the car turns the wrong way


@dataclass
class CarLink:
    ip: str = "172.16.11.1"
    port: int = 23458
    rtsp: str = "rtsp://172.16.11.1/live/ch00_1"
    steer_range: int = 127     # byte distance from centre to full lock
    throttle_start: int = 16   # below this the car hardly moves
    throttle_range: int = 75   # added on top at 100%: then 1% is about 1 cm per second (measured)


def _measured():
    if not os.path.exists(MEASURED):
        return {}
    with open(MEASURED) as f:
        return json.load(f)


def load_mat():
    """What was learned on the race mat: camera fit and the car's real speed, steering and delay."""
    m = _measured()
    return m.get("mat_camera"), m.get("mat_learned")


def load_board():
    return _measured().get("mat_board")


def car_camera():
    return Camera(cam_height=_measured().get("cam_height", Camera.cam_height))


def car_control():
    """Control settings for the real car: the defaults plus what calibrate.py measured."""
    m = {k: v for k, v in _measured().items() if not k.startswith("mat_")}
    scale = m.pop("cam_height", Camera.cam_height) / Camera.cam_height   # car size, in lane widths
    c = Control()
    return replace(c, **{"wheelbase": c.wheelbase * scale, "axle_back": c.axle_back * scale,
                         "speed_at_100": c.speed_at_100 * scale, **m})


def save_measured(**values):
    with_old = {**_measured(), **values}
    with open(MEASURED, "w") as f:
        json.dump(with_old, f, indent=2)
    print("saved to car.json:", values)
