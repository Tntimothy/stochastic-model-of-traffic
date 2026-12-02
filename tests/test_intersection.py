import unittest

import numpy as np

from intersection import APPROACHES, CAR_LEN, PATHS, STOP, WINDOW_SECONDS, cycle_at, path_length, point_at, step


def car(s: float) -> dict:
    path = PATHS[("west", "east")]
    return {"path": path, "length": path_length(path), "s": s, "v": 50 / 3.6, "signal": "sg1", "waited": 0.0, "stopped": False, "cycle": None}


class IntersectionStepTests(unittest.TestCase):
    def test_cars_queue_on_red_and_leave_together_on_green(self):
        sg1 = np.zeros(WINDOW_SECONDS, dtype=int)
        sg1[0], sg1[30:50] = 1, 1  # red from 1 s to 30 s, green to 50 s, then red: one full cycle
        signals = {"sg1": sg1}
        cars = {a: [] for a in APPROACHES}
        cars["west"] = [car(STOP["west"] - 40), car(STOP["west"] - 80)]
        waits = {a: [] for a in APPROACHES}
        arrivals = []
        t = 0.0
        while t < 29:
            step(cars, signals, t, 0.1, waits, arrivals)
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
        self.assertEqual(len(arrivals), 2)
        for arrived in arrivals:  # the cycle each car landed in predicts the wait it actually had
            self.assertAlmostEqual(arrived["cycle"]["wait"], arrived["waited"], delta=0.2)

    def test_cycle_at_reads_the_red_then_green_cycle(self):
        states = np.array([1] * 5 + [0] * 30 + [1] * 20 + [0] * 30 + [1] * 10)
        self.assertEqual(cycle_at(states, 15.0), {"red": 30.0, "green": 20.0, "offset": 10.0, "wait": 20.0})
        self.assertEqual(cycle_at(states, 40.0)["wait"], 0.0)  # arrived on green
        self.assertIsNone(cycle_at(states, 2.0))  # cycle starts before the log

    def test_report_checks_hold_on_a_synthetic_morning(self):
        from intersection_report import simulate

        cycle = np.r_[np.zeros(30, int), np.ones(20, int)]  # 30 s red, 20 s green
        columns = {s: np.resize(cycle, WINDOW_SECONDS) for s in ("sg1", "sg2", "sg4", "sg5", "sg6")}
        for d in ("d4", "d5", "d6"):  # one detector pulse every 10 s
            columns[d] = (np.arange(WINDOW_SECONDS) % 10 == 0).astype(int)
        run = simulate(columns, seed=1, seconds=600)
        self.assertGreater(sum(run["generated"].values()), 0)
        self.assertEqual(run["red_crossings"], 0)
        self.assertGreaterEqual(run["min_gap"], CAR_LEN)
        self.assertLess(run["worst_wait_error"], 1e-6)
        self.assertEqual(simulate(columns, seed=1, seconds=600)["waits"], run["waits"])

    def test_point_at_follows_turns(self):
        path = PATHS[("east", "north")]
        corner = path[1]
        first_leg = abs(path[0][0] - corner[0])
        self.assertEqual(point_at(path, first_leg)[:2], corner)
        self.assertEqual(point_at(path, first_leg + 10), (corner[0], corner[1] - 10, 0.0, -1.0))


if __name__ == "__main__":
    unittest.main()
