"""python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from race.car import packet  # noqa: E402
from race.config import Control  # noqa: E402
from race.control import Driver  # noqa: E402
from race.loop import race, race_board  # noqa: E402
from race.sim import BoardSim, SimCar  # noqa: E402
from race.vision import Lane  # noqa: E402


def lane(side, conf=1.0):
    z = np.linspace(0, 2.7, 28)
    return Lane(np.zeros(5), np.stack([side * z, z], 1), conf)


class Tests(unittest.TestCase):
    def test_packet_matches_course_format(self):
        p = packet(0x80, 0x8A)
        self.assertEqual(len(p), 16)
        self.assertEqual((p[9], p[10], p[14]), (0x80, 0x8A, 0x80 ^ 0x8A ^ 0x80))

    def test_wheel_direction(self):
        self.assertAlmostEqual(Driver().step(lane(0), 0)[0], 50, places=3)
        self.assertGreater(Driver().step(lane(0.4), 0)[0], 55)
        self.assertLess(Driver().step(lane(-0.4), 0)[0], 45)

    def test_stops_when_lane_is_lost(self):
        d = Driver()
        for i in range(20):
            d.step(lane(0), i / 25)
        self.assertGreater(d.speed, 0)
        for i in range(20, 50):
            d.step(lane(0, conf=0), i / 25)
        self.assertEqual(d.speed, 0)

    def test_full_lap_both_directions_under_a_minute(self):
        for rev in (False, True):
            car = SimCar(reverse=rev)
            self.assertEqual(race(car, 59, cfg=Control())["ended"], "time")
            self.assertGreaterEqual(car.laps, 1)

    def test_lap_of_the_board_and_delay_is_measured(self):
        car = BoardSim(delay=0.45)
        out, _ = race_board(car, 18, top=24)
        self.assertEqual(out["ended"], "time")
        self.assertGreaterEqual(car.laps, 1)
        self.assertAlmostEqual(out["delay"], 0.45, delta=0.08)


if __name__ == "__main__":
    unittest.main()
