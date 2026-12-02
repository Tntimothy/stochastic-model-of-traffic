import unittest

import numpy as np

from main import road_time_seconds
from trips import Race, WhatIf, car_state, is_red, light_positions, plan_run

SEGMENTS = [
    {"segment_id": 1, "distance_km": 2.0, "average_speed_kmh": 30.0, "signals_after_segment": 1},
    {"segment_id": 2, "distance_km": 4.0, "average_speed_kmh": 30.0, "signals_after_segment": 3},
]
PAIRS = np.array([[30.0, 20.0], [40.0, 10.0]])


class VisualizationPlanTests(unittest.TestCase):
    def test_run_matches_model_and_ends_at_destination(self):
        run = plan_run(SEGMENTS, np.random.default_rng(3), PAIRS)
        free_flow = sum(road_time_seconds(s["distance_km"], s["average_speed_kmh"]) for s in SEGMENTS)
        waits = [max(light["red"] - light["offset"], 0.0) for light in run["lights"]]
        self.assertEqual(len(run["lights"]), 4)
        self.assertAlmostEqual(run["total"], free_flow + sum(waits))
        self.assertAlmostEqual(run["distance"], 6.0)
        x, waiting, delay = car_state(run, run["total"] + 1)
        self.assertAlmostEqual(x, 6.0)
        self.assertFalse(waiting)
        self.assertAlmostEqual(delay, sum(waits))

    def test_car_waits_only_while_its_light_is_red(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            run = plan_run(SEGMENTS, rng, PAIRS)
            for t0, t1, x0, x1 in run["legs"]:
                if x0 == x1:
                    light = next(l for l in run["lights"] if l["x"] == x0)
                    self.assertTrue(is_red(light, (t0 + t1) / 2))
                    self.assertTrue(car_state(run, (t0 + t1) / 2)[1])
                    self.assertFalse(is_red(light, t1 + 1e-6))

    def test_what_if_settings_change_the_lights_and_reds(self):
        self.assertEqual(light_positions(SEGMENTS, 3), [2.0, 4.0, 6.0])
        run = plan_run(SEGMENTS, np.random.default_rng(1), PAIRS, red_factor=2.0, signal_count=0)
        self.assertEqual(run["lights"], [])
        self.assertAlmostEqual(run["total"], 12 * 60)
        run = plan_run(SEGMENTS, np.random.default_rng(1), PAIRS, red_factor=2.0, signal_count=6)
        self.assertEqual(len(run["lights"]), 6)
        self.assertTrue(all(light["red"] in (60.0, 80.0) for light in run["lights"]))  # every drawn red doubled

    def test_race_counts_each_finished_trip_once(self):
        race = Race({"Local": SEGMENTS}, PAIRS, np.random.default_rng(2), lanes=2)
        for _ in range(200):
            race.advance(0.1, 60)  # past the end, but less than the hold before new runs
        self.assertEqual(race.stats("Local")[0], 2)
        race.fast_forward(100)
        n, avg, p90 = race.stats("Local")
        self.assertEqual(n, 102)
        self.assertGreaterEqual(p90, avg)

    def test_what_if_baseline_is_main_py_result(self):
        what = WhatIf({"Local": SEGMENTS, "Fast": SEGMENTS[:1]}, PAIRS)
        base = what.history[0]["mean_minutes"]
        what.choose("lights", 8)
        self.assertTrue(what.pending())
        what.rerun()
        self.assertGreater(what.history[-1]["mean_minutes"], base)
        self.assertFalse(what.pending())


if __name__ == "__main__":
    unittest.main()
