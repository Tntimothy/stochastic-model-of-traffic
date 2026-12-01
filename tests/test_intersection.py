import unittest

import numpy as np

from intersection import APPROACHES, CAR_LEN, PATHS, STOP, WINDOW_SECONDS, path_length, point_at, step


def car(s: float) -> dict:
    path = PATHS[("west", "east")]
    return {"path": path, "length": path_length(path), "s": s, "v": 50 / 3.6, "signal": "sg1", "waited": 0.0, "stopped": False}


class IntersectionStepTests(unittest.TestCase):
    def test_cars_queue_on_red_and_leave_together_on_green(self):
        sg1 = np.zeros(WINDOW_SECONDS, dtype=int)
        sg1[30:] = 1  # red for 30 s, then green
        signals = {"sg1": sg1}
        cars = {a: [] for a in APPROACHES}
        cars["west"] = [car(STOP["west"] - 40), car(STOP["west"] - 80)]
        waits = {a: [] for a in APPROACHES}
        t = 0.0
        while t < 29:
            step(cars, signals, t, 0.1, waits)
            t += 0.1
        front, back = cars["west"]
        self.assertLess(front["s"], STOP["west"])
        self.assertGreaterEqual(front["s"] - back["s"], CAR_LEN)
        self.assertTrue(front["stopped"] and back["stopped"])
        self.assertEqual(waits["west"], [])
        while t < 40:
            step(cars, signals, t, 0.1, waits)
            t += 0.1
        self.assertEqual(len(waits["west"]), 2)
        for wait in waits["west"]:
            self.assertGreater(wait, 20)
            self.assertLess(wait, 30.5)

    def test_point_at_follows_turns(self):
        path = PATHS[("east", "north")]
        corner = path[1]
        first_leg = abs(path[0][0] - corner[0])
        self.assertEqual(point_at(path, first_leg)[:2], corner)
        x, y, horizontal = point_at(path, first_leg + 10)
        self.assertEqual((x, y, horizontal), (corner[0], corner[1] - 10, False))


if __name__ == "__main__":
    unittest.main()
