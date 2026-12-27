"""Measure how the car really moves: right circle, left circle, and two straight drives.
Everything is recorded in runs/motion_... so the numbers can be checked from the video.

    python motion_test.py
"""
import json
import os
import time

from race.car import RealCar
from race.recorder import Recorder

TESTS = [
    ("right", 100, 30, 9.0, "Middle of the board, LEFT half. It will circle to the RIGHT"),
    ("left", 0, 30, 9.0, "Middle of the board, RIGHT half. It will circle to the LEFT"),
    ("straight30", 45.3, 30, 3.0, "Start of the long straight, facing along it"),
    ("straight60", 45.3, 60, 2.0, "Start of the long straight again, facing along it"),
]


def ask_number(text):
    while True:
        try:
            return float(input(text + ": ").strip().replace(",", ".") or 0)
        except ValueError:
            print("Please type a number, for example 24.5")


def main():
    car, notes = RealCar(), {}
    try:
        for name, wheel, speed, seconds, where in TESTS:
            print(f"\n=== {name.upper()} ===\n{where}.")
            input("Put the car there, take your hand away, press Enter ")
            car.drive(wheel, 0)
            car.seen = car.count
            rec, t0 = Recorder("motion_" + name), None
            while True:
                got = car.read()
                if got is None:
                    print("No video. Check the WiFi.")
                    break
                t, frame = got
                t0 = t if t0 is None else t0
                go = speed if 1.0 <= t - t0 < 1.0 + seconds else 0
                car.drive(wheel, go)
                rec.add(t - t0, frame, frame[::4, ::4], wheel, go)
                if t - t0 > seconds + 2.0:
                    break
            car.drive(50, 0)
            folder = rec.close()
            if name in ("right", "left"):
                notes[name] = ask_number("Circle diameter, cm (outer front wheel to the opposite side). 0 = no full circle")
            else:
                notes[name] = ask_number("Distance driven, cm")
            with open(os.path.join(folder, "note.json"), "w") as f:
                json.dump(notes, f)
            time.sleep(0.2)
        print("\nDone. Thank you. Numbers:", notes)
    finally:
        car.close()


if __name__ == "__main__":
    main()
