"""Measure YOUR car, one short test at a time (computer on the car's WiFi).

    python calibrate.py video            is there a picture? saves car_view.jpg
    python calibrate.py wheels           car in your hand: left, right, forward
    python calibrate.py lane             car on a straight, mid-lane: learns the lane width
                                         (white lines: python calibrate.py lane bright)
    python calibrate.py speed 20         drives straight for 1.5 s, you measure the distance
    python calibrate.py circle           full right circle, you measure its diameter
    python calibrate.py latency          how late is the video?
"""
import math
import sys
import time

import cv2
import numpy as np

from race.car import RealCar
from race.config import Camera, car_control, save_measured
from race.overlay import draw
from race.vision import LaneFinder, fit_lane_width


def ask(text):
    return float(input(text + ": ").replace(",", "."))


def hold(car, wheel, speed, seconds):
    end = time.time() + seconds
    while time.time() < end:
        car.drive(wheel, speed)
        time.sleep(0.03)


def video(car):
    t0, n, frame = time.time(), 0, None
    while time.time() - t0 < 4:
        got = car.read()
        if got:
            n, frame = n + 1, got[1]
    if frame is None:
        return print("No frames arrived.")
    cv2.imwrite("car_view.jpg", frame)
    print(f"OK: {frame.shape[1]}x{frame.shape[0]}, {n / 4:.0f} frames per second. Saved car_view.jpg")


def lane(car):
    lines = sys.argv[2] if len(sys.argv) > 2 else "dark"
    input("Car in the middle of the lane, on a straight, facing along it. Enter to measure")
    frames = [got[1] for got in (car.read() for _ in range(12)) if got][-6:]
    if not frames:
        return print("No frames arrived.")
    h, conf = fit_lane_width(frames, lines)
    cam = Camera(cam_height=h)
    finder = LaneFinder(cam, lines=lines)
    for f in frames:
        found = finder.find(f)
    cv2.imwrite("lane_view.jpg", draw(f, finder, found, 50, 0))
    if conf < 1.2:
        return print("Lane not clear (is this a straight part?). Look at lane_view.jpg, fix the light or the position, and try again.")
    save_measured(cam_height=round(h, 3))
    print("Open lane_view.jpg: the yellow line must lie on the dashed line.")


def wheels(car):
    input("Hold the car in the air and press Enter")
    for name, w, s in (("LEFT", 0, 0), ("RIGHT", 100, 0), ("STRAIGHT", 50, 0), ("FORWARD", 50, 20)):
        print(name)
        hold(car, w, s, 1.5)
    hold(car, 50, 0, 0.3)
    if input("Did LEFT and RIGHT look correct? (y/n) ").lower().startswith("n"):
        save_measured(steer_sign=-car_control().steer_sign)


def speed(car):
    pct = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    input(f"Car on the floor, 1.5 m free ahead. Enter to drive at {pct:.0f}% for 1.5 s")
    hold(car, 50 + car_control().steer_trim, pct, 1.5)
    hold(car, 50, 0, 0.5)
    cm, lane = ask("Distance driven, cm"), ask("Lane width on your track (border to border), cm")
    if cm < 3:
        return print("The motor did not move the car. Try a higher number: python calibrate.py speed 30")
    save_measured(speed_at_100=round(cm / lane / 1.5 / (pct / 100), 2))
    side = ask("Sideways drift, cm (right is +, left is -, 0 if straight)")
    if abs(side) > 1:
        bend = 2 * side * lane / cm ** 2          # curvature in 1/W
        c = car_control()
        deg = math.degrees(math.atan(bend * c.wheelbase))
        save_measured(steer_trim=round(c.steer_trim - 50 * deg / c.max_steer_deg, 1))


def circle(car):
    input("Car on the floor, 1 m free all around. Enter to drive a circle to the right for 4 s")
    hold(car, 100, 22, 4)
    hold(car, 50, 0, 0.5)
    d, lane = ask("Circle diameter (middle of the car), cm"), ask("Lane width, cm")
    deg = math.degrees(math.atan(car_control().wheelbase / (d / 2 / lane)))
    save_measured(max_steer_deg=round(deg, 1))
    print(f"Turning radius {d / 2:.0f} cm. The tightest corner on the track should not be tighter than that.")


def latency(car):
    input("Car on the floor, facing something with detail, 50 cm free. Enter to start")
    delays = []
    for _ in range(3):
        hold(car, 50, 0, 1.0)
        prev, base, t0, start = None, [], time.time(), None
        while time.time() - t0 < 2.0:
            now = time.time() - t0
            if now > 1.0 and start is None:
                start = time.time()
            car.drive(50, 30 if start and time.time() - start < 0.4 else 0)
            got = car.read(0.2)
            if not got:
                continue
            g = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(got[1], cv2.COLOR_BGR2GRAY), (212, 120)), (5, 5), 0)
            if prev is not None:
                change = float(cv2.absdiff(g, prev).mean())
                if start is None:
                    base.append(change)
                elif change > np.mean(base) + 6 * np.std(base) + 0.5:
                    delays.append(time.time() - start)
                    break
            prev = g
    if not delays:
        return print("No movement seen in the video. Did the car move?")
    # part of the delay is the motor itself starting, which the controller models separately
    value = max(0.05, float(np.median(delays)) - 0.08)
    print("measured:", [f"{d:.2f}" for d in delays])
    save_measured(latency_s=round(value, 2))


if __name__ == "__main__":
    tests = {f.__name__: f for f in (video, lane, wheels, speed, circle, latency)}
    if len(sys.argv) < 2 or sys.argv[1] not in tests:
        sys.exit(__doc__)
    car = RealCar()
    try:
        tests[sys.argv[1]](car)
    finally:
        car.close()
