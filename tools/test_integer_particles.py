"""Conservation and missing-data regression tests for integer allocation."""
import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("profile", Path(__file__).with_name("get-sample-profile.py"))
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


class IntegerParticlesTests(unittest.TestCase):
    def test_largest_remainders_and_missing_levels(self):
        values = np.array([[0.4, 1.8, np.nan], [0.4, 0.1, np.nan], [0.2, 0.1, np.nan], [np.nan, np.nan, np.nan]])
        result = profile.integer_particles(values)
        np.testing.assert_equal(result, [[1, 2, np.nan], [0, 0, np.nan], [0, 0, np.nan], [np.nan, np.nan, np.nan]])
        self.assertIs(type(profile.particle_list(result, True)[0][0]), int)

    def test_random_distributions_preserve_exact_total(self):
        rng = np.random.default_rng(42)
        totals = rng.integers(0, 1000000, size=100)
        weights = rng.random((51, len(totals)))
        values = weights / weights.sum(axis=0) * totals
        result = profile.integer_particles(values)
        np.testing.assert_array_equal(result.sum(axis=0), totals)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(np.abs(result - values) < 1))

    def test_fractional_interpolated_total_is_rejected(self):
        values = np.array([[1.0, np.nan, 2.0], [0.0, np.nan, 0.0]])
        totals = np.array([1.0, np.nan, 2.0])
        profile.interpolate_time(values, totals, [1])
        with self.assertRaisesRegex(ValueError, "Fractional particle total"):
            profile.integer_particles(values)

    def test_integral_interpolated_total_and_noise(self):
        values = np.array([[0.2, np.nan, 1.2], [0.8, np.nan, 1.8]])
        totals = np.array([1.0, np.nan, 3.0])
        profile.interpolate_time(values, totals, [1])
        np.testing.assert_array_equal(profile.integer_particles(values).sum(axis=0), [1, 2, 3])
        self.assertEqual(profile.integer_total(1480.0000000000002), 1480)

    def test_invalid_counts(self):
        for value in (-1.0, math.inf, 2**54):
            with self.assertRaises(ValueError):
                profile.integer_total(value)
        with self.assertRaises(ValueError):
            profile.integer_particles(np.array([[-0.1], [1.1]]))


if __name__ == "__main__":
    unittest.main()
