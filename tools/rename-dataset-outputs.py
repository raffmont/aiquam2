#!/usr/bin/env python3
"""Migrate a finished dataset's default filenames and manifest without recomputing."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sample_output import default_output_stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    path = args.dataset / "manifest.json"
    manifest = json.loads(path.read_text())
    if manifest["status"] == "running":
        raise ValueError("Wait until the dataset run has finished before renaming")
    with Path(manifest["samples_file"]).open(encoding="utf-8", newline="") as stream:
        samples = {row["ID"]: row for row in csv.DictReader(stream)
                   if row["MATRIX_ID"] == manifest["matrix"] and row["PARAMETER_ID"] == manifest["parameter"]}
    changes = []
    for entry in manifest["samples"]:
        stem = default_output_stem(samples[entry["id"]])
        for field, suffix in (("file", ".json"), ("plot", ".png")):
            if field not in entry:
                continue
            old_name = entry[field]
            new_name = stem + suffix
            # Only migrate the former default; preserve explicitly named files.
            if old_name not in {entry["id"] + suffix, new_name}:
                continue
            old, new = args.dataset / old_name, args.dataset / new_name
            if old != new and old.exists() and new.exists() and old.read_bytes() != new.read_bytes():
                raise ValueError(f"Conflicting destination: {new}")
            if entry["status"] == "complete" and not old.exists() and not new.exists():
                raise ValueError(f"Missing completed output: {old}")
            changes.append((old, new))
            entry[field] = new_name
    for old, new in changes:
        if old != new and old.exists():
            old.replace(new)
    manifest["default_filename_pattern"] = "YYYYMMDDZHH00_ID (sampling hour UTC)"
    with TemporaryDirectory(dir=args.dataset) as scratch:
        staged = Path(scratch) / path.name
        staged.write_text(json.dumps(manifest, indent=2) + "\n")
        staged.replace(path)
    print(f"Updated default filenames and manifest for {len(manifest['samples'])} samples", flush=True)


if __name__ == "__main__":
    main()
