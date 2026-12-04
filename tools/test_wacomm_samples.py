"""Regression checks for sampling-time grid depths, relocation, and inactivity."""
from datetime import UTC, datetime
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from netCDF4 import Dataset
import numpy as np
from shapely.geometry import box

spec = importlib.util.spec_from_file_location("prepare_samples", Path(__file__).with_name("prepare-samples.py"))
prepare = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = prepare
spec.loader.exec_module(prepare)
profile_spec = importlib.util.spec_from_file_location("sample_profile", Path(__file__).with_name("get-sample-profile.py"))
profile = importlib.util.module_from_spec(profile_spec)
profile_spec.loader.exec_module(profile)


class WaCommSamplesTests(unittest.TestCase):
    def test_matching_grid_depth_and_relocation(self):
        hour = datetime(2021, 10, 19, 10, tzinfo=UTC)
        areas = {"A": box(13.9, 39.9, 14.1, 40.1)}
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "2021/10/19/wcm3_d03_20211019Z1000.nc"
            path.parent.mkdir(parents=True)
            with Dataset(path, "w") as source:
                source.createDimension("ocean_time", 1)
                source.createDimension("eta", 2)
                source.createDimension("xi", 2)
                timestamp = source.createVariable("ocean_time", "f8", ("ocean_time",))
                timestamp.units = "hours since 2021-10-19 00:00:00"
                timestamp[:] = [10]
                source.createVariable("zeta", "f8", ("ocean_time", "eta", "xi"))[:] = 0
                for name, values in {
                    "lat_rho": [[40, 40], [40.01, 40.01]],
                    "lon_rho": [[14, 14.01], [14, 14.01]],
                    "h": [[2, 17], [24, 35]],
                    "mask_rho": [[0, 1], [1, 1]],
                }.items():
                    source.createVariable(name, "f8", ("eta", "xi"))[:] = values
            grid = prepare.WaCommGrid(path, hour, 7.5, areas)
            matches = prepare.locate([(40, 14), (40.01, 14.01)], grid, areas, 7.5, 25, 1000)
            moved = matches[(40, 14)]
            self.assertTrue(moved.active)
            self.assertGreater(moved.shift, 0)
            self.assertIn("WaCoMM", moved.note)
            self.assertEqual(moved.depth, float(grid.depth[moved.cell]))
            self.assertEqual(moved.final, (float(grid.lat[moved.cell]), float(grid.lon[moved.cell])))
            unchanged = matches[(40.01, 14.01)]
            self.assertEqual(unchanged.depth, 35)
            self.assertTrue(unchanged.active)
            self.assertEqual(unchanged.shift, 0)
            with self.assertRaisesRegex(ValueError, "differs from matching WaCoMM h"):
                profile.get_profile(str(path), {"LATITUDE": 40.01, "LONGITUDE": 14.01,
                                    "SEAFLOOR_DEPTH": 999, "DATE_TIME": "2021-10-19T10:00:00Z"},
                                    1, 50, True, True, require_wacomm_depth=True)
            with self.assertRaisesRegex(ValueError, "ocean_time differs"):
                prepare.WaCommGrid(path, hour.replace(hour=9), 7.5, areas)
            with Dataset(path, "a") as source:
                source["zeta"][0, 1, 1] = -1e38
            invalid_surface = prepare.WaCommGrid(path, hour, 7.5, areas)
            self.assertFalse(invalid_surface.eligible[1, 1])

    def test_missing_history_never_invents_depth(self):
        match = prepare.missing_locations([(40, 14)], {"A": box(13.9, 39.9, 14.1, 40.1)}, "/missing.nc")[(40, 14)]
        self.assertFalse(match.active)
        self.assertIsNone(match.depth)
        self.assertIn("/missing.nc", match.note)
        self.assertEqual(match.final, match.source)


if __name__ == "__main__":
    unittest.main()
