import unittest

import numpy as np

from main import (
    calculate_signal_wait,
    expected_mean_signal_wait,
    intersection_waits,
    road_time_seconds,
    sample_phase_pairs,
)


class TrafficModelTests(unittest.TestCase):
    def setUp(self):
        self.pairs = np.array([[10.0, 20.0], [20.0, 40.0], [15.0, 25.0]])

    def test_road_time(self):
        self.assertAlmostEqual(road_time_seconds(2, 36), 200)

    def test_wait_during_red(self):
        self.assertAlmostEqual(calculate_signal_wait(35, 10), 25)

    def test_no_wait_during_green(self):
        self.assertAlmostEqual(calculate_signal_wait(35, 40), 0)

    def test_duration_weighted_sampling(self):
        pairs = np.array([[10.0, 20.0], [20.0, 40.0]])
        red, _ = sample_phase_pairs(50_000, np.random.default_rng(7), pairs)
        self.assertAlmostEqual(float(np.mean(red == 20)), 2 / 3, delta=0.012)

    def test_simulated_mean_matches_expected_wait(self):
        expected = expected_mean_signal_wait(self.pairs)
        observed = intersection_waits(150_000, np.random.default_rng(9), self.pairs).mean()
        self.assertAlmostEqual(float(observed), expected, delta=0.12)

    def test_same_seed_repeats_results(self):
        first = intersection_waits(2_000, np.random.default_rng(42), self.pairs)
        second = intersection_waits(2_000, np.random.default_rng(42), self.pairs)
        np.testing.assert_array_equal(first, second)

    def test_wait_is_within_valid_bounds(self):
        rng = np.random.default_rng(10)
        red, green = sample_phase_pairs(20_000, rng, self.pairs)
        waits = calculate_signal_wait(red, rng.random(20_000) * (red + green))
        self.assertTrue(np.all(waits >= 0))
        self.assertTrue(np.all(waits <= red))


if __name__ == "__main__":
    unittest.main()
