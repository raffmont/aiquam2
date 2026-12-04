import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from netCDF4 import Dataset
import numpy as np
from spatial_measurements import measure, ranking_key, GEOD

spec = importlib.util.spec_from_file_location("profile", Path(__file__).with_name("get-sample-profile.py"))
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


class SpatialTests(unittest.TestCase):
    def test_tie_prefers_nearest(self):
        self.assertGreater(ranking_key({"signal_mean_particles": 10, "distance_m": 2}),
                           ranking_key({"signal_mean_particles": 10, "distance_m": 90}))

    def test_sea_only_reproducible_and_corrupt_hour_interpolation(self):
        with TemporaryDirectory() as scratch:
            template = str(Path(scratch) / "YYYY/MM/DD/wcm3_d03_YYYYMMDDZHH00.nc")
            for hour in (8, 9, 10):
                path = Path(scratch) / f"2021/10/19/wcm3_d03_20211019Z{hour:02d}00.nc"
                path.parent.mkdir(parents=True, exist_ok=True)
                with Dataset(path, "w") as source:
                    for name, size in (("ocean_time", 1), ("s_rho", 2), ("eta", 7), ("xi", 7)):
                        source.createDimension(name, size)
                    time = source.createVariable("ocean_time", "f8", ("ocean_time",))
                    time.units = "hours since 2021-10-19 00:00:00"
                    time[:] = hour
                    if hour == 9:  # Existing but malformed history must be logged, not crash.
                        continue
                    source.createVariable("s_rho", "f8", ("s_rho",))[:] = [-.75, -.25]
                    y, x = np.meshgrid(40 + np.arange(-3, 4)*.0003, 14 + np.arange(-3, 4)*.0003, indexing="ij")
                    for name, values in (("lat_rho", y), ("lon_rho", x), ("h", np.full((7,7),20.)), ("mask_rho", (x >= 14).astype(float))):
                        source.createVariable(name,"f8",("eta","xi"))[:] = values
                    source.createVariable("zeta","f8",("ocean_time","eta","xi"))[:] = 0
                    source.createVariable("conc","f8",("ocean_time","s_rho","eta","xi"))[:] = np.arange(1,8)[None,None,None,:] * (hour-7)
            sample = dict(ID="test", DATE_TIME="2021-10-19T10:00:00Z", LATITUDE=40, LONGITUDE=14, SEAFLOOR_DEPTH=20, MPN=67)
            first, _ = measure(profile, template, sample, 3, 50, True, True, False, 8, 150)
            second, _ = measure(profile, template, sample, 3, 50, True, True, False, 8, 150)
            self.assertEqual(first, second)
            measurements = first["position_measurements"]
            self.assertEqual(len(measurements["candidates"]), 8)
            for c in measurements["candidates"]:
                self.assertGreaterEqual(c["cell"][1], 3)
                self.assertLessEqual(GEOD.inv(14,40,c["longitude"],c["latitude"])[2], 150+1e-6)
            selected = measurements["candidates"][measurements["selected_index"]]
            self.assertEqual(ranking_key(selected), max(map(ranking_key, measurements["candidates"])))
            self.assertEqual(first["archive_quality"]["interpolated_columns"], [1])
            for col in range(3):
                self.assertAlmostEqual(sum(r[col] for r in first["particles"] if r[col] is not None), first["particle_totals"]["depth_range"][col])
            self.assertAlmostEqual(first["particle_totals"]["depth_range"][1],
                                   (first["particle_totals"]["depth_range"][0]+first["particle_totals"]["depth_range"][2])/2)


if __name__ == "__main__":
    unittest.main()
