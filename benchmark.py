"""Benchmark: 1-minute simulated races on the board, with a car that differs from what the driver believes.

    python benchmark.py [speed in cm/s]
Score = laps in 60 s, and 0 if the car ever leaves the lane.
"""
import sys
from multiprocessing import Pool

import numpy as np

from race.loop import race_board
from race.sim import BoardSim

CASES = {
    "nominal": {},
    "video delay 0.10 s": dict(delay=0.10),
    "video delay 0.45 s": dict(delay=0.45),
    "motor 20% weaker": dict(motor_gain=2.64),
    "motor 25% stronger": dict(motor_gain=4.1),
    "steering 12% weaker": dict(b=0.092),
    "slow steering": dict(steer_tau=0.15),
    "camera turned 2 deg more": dict(camera_yaw=0.12),
    "heavy noise, dim light": dict(noise=18, light=0.55),
}


def one(job):
    name, kw, speed = job
    car = BoardSim(seed=1, **kw)
    r, _ = race_board(car, 60, top=speed)
    return name, r["ended"], car.laps, max(car.offsets), float(np.mean(car.offsets))


def run(speed):
    with Pool() as pool:
        rows = pool.map(one, [(n, kw, speed) for n, kw in CASES.items()], chunksize=1)
    print("| condition | result | laps | max offset | mean offset |\n|---|---|---|---|---|")
    for n, end, laps, mx, mean in rows:
        print(f"| {n} | {'finished' if end == 'time' else end} | {laps:.2f} | {mx:.2f} | {mean:.2f} |")
    ok = sum(r[1] == "time" for r in rows)
    print(f"\n{speed:.0f} cm/s: {ok}/{len(rows)} clean races, score "
          f"{np.mean([r[2] if r[1] == 'time' else 0 for r in rows]):.2f} laps", flush=True)


if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 24.0)
