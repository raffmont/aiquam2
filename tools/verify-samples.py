#!/usr/bin/env python3
"""Verify CSV provenance and independently re-read every assigned WaCoMM h cell."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

from netCDF4 import Dataset, num2date
import numpy as np
from shapely.geometry import Point, shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--areas", type=Path, default=Path("data/banchi.geojson"))
    args = parser.parse_args()
    audit = json.loads(args.samples.with_suffix(".provenance.json").read_text())
    digest = hashlib.sha256(args.samples.read_bytes()).hexdigest()
    if audit.get("csv_sha256") != digest:
        raise ValueError("CSV checksum differs from provenance")
    with args.samples.open(encoding="utf-8", newline="") as stream:
        raw = list(csv.reader(stream))
    expected = [["" if v is None else str(v) for v in row] for row in audit["tables"]["samples"]]
    if raw != expected:
        raise ValueError("CSV rows differ from preparation audit")
    rows = [dict(zip(raw[0], row)) for row in raw[1:]]
    sources = audit["tables"]["sources"]
    source_headers = sources[0]
    if len(rows) != len(sources) - 1:
        raise ValueError("Broken source-row linkage")
    areas = {str(f["properties"]["CODICE"]): shape(f["geometry"])
             for f in json.loads(args.areas.read_text())["features"]}
    histories = {datetime.fromisoformat(h["hour"]): h for h in audit["history_checks"]}
    groups = defaultdict(list)
    for number, (row, source_values) in enumerate(zip(rows, sources[1:]), 2):
        source = dict(zip(source_headers, source_values))
        if source["SAMPLES_ROW"] != number or source["ID"] != row["ID"]:
            raise ValueError(f"Invalid source linkage at row {number}")
        history = histories[datetime.fromisoformat(row["DATE_TIME"])]
        if history["status"] != "checked":
            if row["ACTIVE"] != "False" or row["SEAFLOOR_DEPTH"] or "history unavailable" not in row["NOTE"]:
                raise ValueError(f"Unverified model data at row {number}")
            continue
        if row["ACTIVE"] == "True":
            if not row["AREA_ID"] or not areas[row["AREA_ID"]].covers(Point(float(row["LONGITUDE"]), float(row["LATITUDE"]))):
                raise ValueError(f"Active location outside assigned area at row {number}")
            if float(row["SEAFLOOR_DEPTH"]) < 7.5:
                raise ValueError(f"Active location too shallow at row {number}")
        groups[history["file"]].append((row, source))
    cells_checked = 0
    for index, (filename, group) in enumerate(groups.items(), 1):
        with Dataset(filename) as history:
            time_axis = history["ocean_time"]
            timestamp = num2date(time_axis[0], time_axis.units)
            checked = set()
            for row, source in group:
                when = datetime.fromisoformat(row["DATE_TIME"])
                if (timestamp.year, timestamp.month, timestamp.day, timestamp.hour) != (when.year, when.month, when.day, when.hour):
                    raise ValueError(f"History time mismatch: {filename}")
                cell = source["WACOMM_ETA"], source["WACOMM_XI"]
                if (cell, row["SEAFLOOR_DEPTH"]) in checked:
                    continue
                depth = float(history["h"][cell])
                if not np.isfinite(depth) or not np.isclose(float(row["SEAFLOOR_DEPTH"]), depth, rtol=0, atol=1e-8):
                    raise ValueError(f"CSV depth differs from WaCoMM h: {row['ID']} {filename}")
                if row["ACTIVE"] == "True":
                    zeta = float(np.ma.asarray(history["zeta"][(0, *cell)]).filled(np.nan))
                    if not np.isfinite(zeta) or abs(zeta) >= 1e30 or depth + zeta <= 0:
                        raise ValueError(f"Active sample has no valid WaCoMM water: {row['ID']} {filename}")
                checked.add((cell, row["SEAFLOOR_DEPTH"]))
                cells_checked += 1
        print(f"Verified history {index}/{len(groups)}", flush=True)
    print(json.dumps({"csv_sha256": digest, "rows": len(rows),
                      "active_rows": sum(r["ACTIVE"] == "True" for r in rows),
                      "histories_reopened": len(groups), "assigned_cells_checked": cells_checked,
                      "status": "verified"}, indent=2))


if __name__ == "__main__":
    main()
