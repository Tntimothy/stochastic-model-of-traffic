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
    def test_road_time_equation(self):
        self.assertAlmostEqual(road_time_seconds(2.0, 36.0), 200.0)

    def test_wait_during_red(self):
        self.assertAlmostEqual(calculate_signal_wait(35.0, 10.0), 25.0)

    def test_no_wait_when_arrival_is_during_green(self):
        self.assertAlmostEqual(calculate_signal_wait(35.0, 40.0), 0.0)

    def test_cycle_sampling_is_length_biased(self):
        pairs = np.asarray([[10.0, 20.0], [20.0, 40.0]])
        red, _ = sample_phase_pairs(60_000, np.random.default_rng(7), pairs)
        observed = float(np.mean(red == 20.0))
        self.assertAlmostEqual(observed, 2.0 / 3.0, delta=0.01)

    def test_mean_wait_matches_time_weighted_expectation(self):
        pairs = np.asarray([[10.0, 20.0], [20.0, 40.0], [15.0, 25.0]])
        expected = expected_mean_signal_wait(pairs)
        observed = float(np.mean(intersection_waits(200_000, np.random.default_rng(9), pairs)))
        self.assertAlmostEqual(observed, expected, delta=0.10)

    def test_summary_fallback_matches_time_weighted_mean(self):
        source = {"red": (35.19, 38.46), "green": (14.76, 6.43)}
        expected = expected_mean_signal_wait(source)
        observed = float(np.mean(intersection_waits(200_000, np.random.default_rng(11), source)))
        self.assertAlmostEqual(observed, expected, delta=0.10)

    def test_repeatable_with_same_seed(self):
        pairs = np.asarray([[10.0, 20.0], [20.0, 40.0], [15.0, 25.0]])
        first = intersection_waits(1000, np.random.default_rng(42), pairs)
        second = intersection_waits(1000, np.random.default_rng(42), pairs)
        np.testing.assert_array_equal(first, second)

    def test_waits_are_nonnegative_and_do_not_exceed_red(self):
        pairs = np.asarray([[10.0, 20.0], [20.0, 40.0], [15.0, 25.0]])
        rng = np.random.default_rng(10)
        red, green = sample_phase_pairs(20_000, rng, pairs)
        offset = rng.random(20_000) * (red + green)
        waits = np.asarray(calculate_signal_wait(red, offset))
        self.assertTrue(np.all(waits >= 0))
        self.assertTrue(np.all(waits <= red))


if __name__ == "__main__":
    unittest.main()
