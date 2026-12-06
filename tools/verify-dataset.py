#!/usr/bin/env python3
"""Check profiles against CSV selection, official classes and native hourly sigma counts.

For every observed sample hour the native WaComM column is re-read and checked:
water_column equals the raw sum of the sigma-layer counts; depth_range equals
the sum of the 1 m levels; depth_range + below_max_depth == water_column;
levels are whole particles, non-null exactly where the level center is within
the water depth, and identical to a fresh redistribution of the native column.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from spatial_measurements import ranking_key, GEOD
from bisect import bisect_left

from netCDF4 import Dataset, date2index
import numpy as np

spec = importlib.util.spec_from_file_location("sample_profile", Path(__file__).with_name("get-sample-profile.py"))
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--samples", type=Path,
                        help="Samples CSV if it moved since extraction; its SHA-256 must still match the manifest")
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    require(manifest["status"] == "complete", "Dataset not complete")
    samples_file = args.samples or Path(manifest["samples_file"])
    require(samples_file.is_file(), f"Samples CSV not found: {samples_file} (pass --samples if it moved)")
    require(hashlib.sha256(samples_file.read_bytes()).hexdigest() == manifest["samples_sha256"], "CSV changed since extraction")
    rows = list(csv.DictReader(samples_file.open(encoding="utf-8", newline="")))
    selected = [r for r in rows if r["MATRIX_ID"] == manifest["matrix"] and r["PARAMETER_ID"] == manifest["parameter"]
                and (not manifest["active_only"] or r["ACTIVE"] == "True")][:manifest["selected_count"]]
    require([r["ID"] for r in selected] == [e["id"] for e in manifest["samples"]], "Incorrect selected sample order")
    audit = json.loads(samples_file.with_suffix(".provenance.json").read_text())
    source_cells = {tuple(row[:3]): tuple(source[12:14])
                    for row, source in zip(audit["tables"]["samples"][1:], audit["tables"]["sources"][1:])}
    hours, depth = manifest["max_hours"], manifest["max_depth"]
    groups = defaultdict(list)
    sample_hours = unavailable_sample_hours = 0
    for row, entry in zip(selected, manifest["samples"]):
        profile = json.loads((args.dataset / entry["file"]).read_text())
        require(entry["status"] == "complete", f"Failed sample: {row['ID']}")
        require(profile["original_position"]["seafloor_depth"] == float(row["SEAFLOOR_DEPTH"]), "Original depth differs from CSV")
        expected_class = bisect_left((230, 4600, 46000), profile["MPN"])
        require(profile["CLASS"] == expected_class and profile["CLASS_NAME"] == ("A", "B", "C", "prohibited")[expected_class],
                f"Class differs from Reg. (EU) 2019/627 ranges: {row['ID']}")
        require(len(profile["particles"]) == depth + 1 and all(len(r) == hours for r in profile["particles"]), "Incorrect profile shape")
        require(all(v is None or isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for r in profile["particles"] for v in r), "Invalid particle level")
        if manifest["particles_as_integers"]:
            require(all(v is None or type(v) is int for r in profile["particles"] for v in r), "Noninteger particle level")
        measurements = profile["position_measurements"]
        candidates = measurements["candidates"]
        require(len(candidates) == manifest["number_of_samples"], "Incorrect number of measurements")
        selected_index = max(range(len(candidates)), key=lambda i: ranking_key(candidates[i]))
        require(selected_index == measurements["selected_index"], "Incorrect signal selection")
        for candidate in candidates:
            distance = GEOD.inv(float(row["LONGITUDE"]), float(row["LATITUDE"]), candidate["longitude"], candidate["latitude"])[2]
            require(distance <= manifest["sample_position_range"] + 1e-6, "Measurement outside position range")
        selected_measurement = candidates[selected_index]
        require(profile["SEAFLOOR_DEPTH"] == selected_measurement["seafloor_depth"], "Selected depth differs")
        if manifest["plot"]:
            require((args.dataset / entry["plot"]).is_file(), "Missing plot")
        cell = tuple(selected_measurement["cell"])
        unavailable_sample_hours += len(profile["archive_quality"]["unavailable_hours"])
        t0 = extractor.sampling_hour(row["DATE_TIME"])
        for column in range(hours):
            values = [r[column] for r in profile["particles"] if r[column] is not None]
            expected = profile["particle_totals"]["depth_range"][column]
            require((not values and expected is None) or (values and expected is not None and math.isclose(math.fsum(values), expected, rel_tol=1e-10, abs_tol=1e-8)), "Depth bins do not sum to hourly total")
            totals = profile["particle_totals"]
            if expected is not None:
                require(math.isclose(expected + totals["below_max_depth"][column], totals["water_column"][column], rel_tol=1e-12, abs_tol=1e-6),
                        f"Levels + below_max_depth differ from the sigma-column total: {row['ID']} column {column}")
            hour = t0 - timedelta(hours=column)
            if column not in {q["column"] for q in profile["archive_quality"]["unavailable_hours"]}:
                groups[extractor.archive_location(manifest["source"], hour)].append((profile, row, column, hour, cell))
            sample_hours += 1
    native_checked = missing_hours = 0
    for filename, checks in groups.items():
        try:
            history = Dataset(filename)
        except FileNotFoundError:
            missing_hours += len(checks)
            continue
        with history:
            for profile, row, column, hour, cell in checks:
                index = date2index(hour.replace(tzinfo=None), history["ocean_time"], select="exact")
                water_depth = float(history["h"][cell]) + float(history["zeta"][(index, *cell)])
                if column == 0:
                    for candidate in profile["position_measurements"]["candidates"]:
                        c = tuple(candidate["cell"])
                        h = float(history["h"][c])
                        surface = float(np.ma.asarray(history["zeta"][(index, *c)]).filled(np.nan))
                        mask = float(np.ma.asarray(history["mask_rho"][c]).filled(np.nan))
                        require(np.isfinite(surface) and abs(surface) < 1e30 and h + surface > 0 and mask != 0,
                                "A proposed measurement falls on land/dry cell")
                        require(math.isclose(h, candidate["seafloor_depth"], abs_tol=1e-8), "Candidate depth differs from native WaCoMM")
                counts = extractor.numeric(history["conc"][(index, slice(None), *cell)])
                totals = profile["particle_totals"]
                label = f"{row['ID']} {hour.isoformat()}"
                # Independent of the redistribution code: the raw sigma-column sum.
                require(totals["water_column"][column] == int(math.fsum(counts)), f"Sigma-column total mismatch: {label}")
                require(math.isclose(profile["model_water_depth"][column], water_depth, rel_tol=0, abs_tol=1e-6), f"Water depth mismatch: {label}")
                levels = [r[column] for r in profile["particles"]]
                require(all((v is not None) == (k <= water_depth) for k, v in enumerate(levels)), f"Null levels do not match water depth: {label}")
                require(all(type(v) is int for v in levels if v is not None), f"Observed level is not a whole particle count: {label}")
                fresh, _, total, below = extractor.hourly_profile(history, hour, cell, np.arange(depth + 1))
                require(levels == extractor.particle_list(fresh, True) and totals["below_max_depth"][column] == below,
                        f"Levels differ from native redistribution: {label}")
                native_checked += 1
    report = {"status": "verified", "samples": len(selected), "sample_hours": sample_hours,
              "native_sample_hours_checked": native_checked, "missing_archive_sample_hours": missing_hours,
              "unavailable_sample_hours": unavailable_sample_hours,
              "integer_levels": manifest["particles_as_integers"], "hourly_totals_conserved": True,
              "sigma_to_metric_conservation": "depth_range + below_max_depth == water_column (raw sigma sum), every hour",
              "class_scheme": "Reg. (EU) 2019/627: A<=230, B<=4600, C<=46000, else prohibited",
              "spatial_selection_verified": True,
              "samples_sha256": manifest["samples_sha256"]}
    (args.dataset / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
