"""Sigma-to-metric particle redistribution: exact conservation, nulls, classes."""
import importlib.util
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from netCDF4 import Dataset
import numpy as np

spec = importlib.util.spec_from_file_location("profile", Path(__file__).with_name("get-sample-profile.py"))
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)
dataset_spec = importlib.util.spec_from_file_location("create_dataset", Path(__file__).with_name("create-dataset.py"))
create_dataset = importlib.util.module_from_spec(dataset_spec)
dataset_spec.loader.exec_module(create_dataset)

WACOMM_SIGMA = -(np.arange(30) + 0.5) / 30  # the 30 uniform s_rho levels of wcm3 d03


class RedistributionTests(unittest.TestCase):
    def redistribute(self, counts, water_depth, max_depth=50, sigma=WACOMM_SIGMA):
        order, edges = profile.sigma_layer_edges(sigma, water_depth)
        return profile.redistribute_particles(np.asarray(counts, float)[order], edges, max_depth)

    def test_interfaces_follow_wacomm_sigma(self):
        order, edges = profile.sigma_layer_edges(WACOMM_SIGMA, 30.0)
        np.testing.assert_allclose(edges, np.arange(31))
        np.testing.assert_array_equal(order, np.arange(30))
        with self.assertRaises(ValueError):
            profile.sigma_layer_edges([-0.9, -0.2], 10)  # not midpoints of [0, -1] interfaces

    def test_random_columns_conserve_exactly(self):
        rng = np.random.default_rng(7)
        for _ in range(2000):
            water_depth = float(rng.uniform(0.2, 140))
            counts = rng.integers(0, 1000, 30) * (rng.random(30) < 0.6)
            levels, below = self.redistribute(counts, water_depth)
            self.assertEqual(int(levels.sum()) + below, int(counts.sum()))
            self.assertEqual(len(levels), int(min(50, water_depth)) + 1)
            self.assertTrue(np.all(levels >= 0))
            self.assertEqual(levels.dtype.kind, "i")
            if water_depth <= 50:
                self.assertEqual(below, 0)

    def test_redistribution_not_interpolation(self):
        # One populated layer: its particles land only in levels it overlaps.
        counts = np.zeros(30)
        counts[3] = 7  # layer 3 at 30 m water depth spans 3-4 m
        levels, below = self.redistribute(counts, 30.0)
        self.assertEqual(below, 0)
        self.assertEqual(levels.sum(), 7)
        self.assertEqual(set(np.flatnonzero(levels)), {3, 4})  # levels 3 [2.5,3.5] and 4 [3.5,4.5]
        np.testing.assert_array_equal(levels[[3, 4]], [4, 3])  # 3.5 each, tie to shallower

    def test_deep_column_reports_particles_below_max_depth(self):
        counts = np.full(30, 10)
        levels, below = self.redistribute(counts, 100.0)  # 3.333 m layers, 50 m cut inside layer 15
        self.assertEqual(len(levels), 51)
        self.assertEqual(levels.sum() + below, 300)
        self.assertEqual(levels.sum(), 150)
        self.assertEqual(below, 150)

    def test_shallow_column_has_null_levels(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "wcm.nc"
            with Dataset(path, "w") as source:
                for name, size in (("ocean_time", 1), ("s_rho", 30), ("eta", 1), ("xi", 1)):
                    source.createDimension(name, size)
                time = source.createVariable("ocean_time", "f8", ("ocean_time",))
                time.units = "hours since 2021-10-19 00:00:00"
                time[:] = 10
                source.createVariable("s_rho", "f8", ("s_rho",))[:] = WACOMM_SIGMA
                source.createVariable("h", "f8", ("eta", "xi"))[:] = 12.4
                source.createVariable("mask_rho", "f8", ("eta", "xi"))[:] = 1
                source.createVariable("zeta", "f8", ("ocean_time", "eta", "xi"))[:] = 0.3
                conc = source.createVariable("conc", "f4", ("ocean_time", "s_rho", "eta", "xi"), fill_value=1e37)
                conc[:] = np.arange(30, dtype=float)[None, :, None, None]
            with Dataset(path) as source:
                levels, water_depth, total, below = profile.hourly_profile(
                    source, datetime(2021, 10, 19, 10, tzinfo=UTC), (0, 0), np.arange(51))
        self.assertAlmostEqual(water_depth, 12.7)
        self.assertTrue(np.isfinite(levels[:13]).all())  # levels 0..12 within 12.7 m
        self.assertTrue(np.isnan(levels[13:]).all())
        self.assertEqual(total, sum(range(30)))
        self.assertEqual(np.nansum(levels) + below, total)
        self.assertEqual(below, 0)

    def test_interpolated_hour_keeps_identity(self):
        particles = np.array([[4.0, np.nan, 2.0], [6.0, np.nan, 1.0]])
        totals, below = np.array([12.0, np.nan, 5.0]), np.array([2.0, np.nan, 2.0])
        profile.interpolate_time(particles, totals, [1], below)
        _, totals, below, depth = profile.finish_totals(particles, totals, below, False)
        np.testing.assert_allclose(depth + below, totals)

    def test_official_mpn_classes(self):
        cases = {0: 0, 67: 0, 230: 0, 230.1: 1, 4600: 1, 4601: 2, 46000: 2, 46001: 3}
        for mpn, expected in cases.items():
            self.assertEqual(create_dataset.classify_mpn(mpn), expected, mpn)
        record = {"MPN": 4601.0}
        self.assertTrue(create_dataset.set_class(record))
        self.assertEqual((record["CLASS"], record["CLASS_NAME"]), (2, "C"))
        self.assertFalse(create_dataset.set_class(record))


if __name__ == "__main__":
    unittest.main()
