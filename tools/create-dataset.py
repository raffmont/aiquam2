#!/usr/bin/env python3
"""Build profiles from CSV rows, filtering before taking the requested limit.

Preserves input order; selects active rows by default. Outputs one JSON profile
per sample and a manifest. --no-active-only explicitly includes inactive rows.
"""

import argparse
from bisect import bisect_left
import csv
import importlib.util
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from sample_output import default_output_stem
from spatial_measurements import measure

_extractor = None
# Regulation (EU) 2019/627, Articles 53-55: E. coli MPN per 100 g of flesh and
# intravalvular liquid. Inclusive upper limits: 230 is A, 230.1 is B.
MPN_CLASS_UPPER_LIMITS = (230, 4600, 46000)
MPN_CLASS_NAMES = ("A", "B", "C", "prohibited")
MPN_CLASS_SCHEME = "Reg. (EU) 2019/627 Art. 53-55, per sample: A<=230, B<=4600, C<=46000, else prohibited"


def classify_mpn(mpn):
    """Return the official class index (0=A, 1=B, 2=C, 3=prohibited)."""
    if not math.isfinite(mpn) or mpn < 0:
        raise ValueError("MPN must be finite and nonnegative")
    return bisect_left(MPN_CLASS_UPPER_LIMITS, mpn)


def set_class(profile):
    """Write CLASS, CLASS_NAME and CLASS_SCHEME from the profile's MPN."""
    sample_class = classify_mpn(profile["MPN"])
    changed = (profile.get("CLASS"), profile.get("CLASS_NAME"), profile.get("CLASS_SCHEME")) != (
        sample_class, MPN_CLASS_NAMES[sample_class], MPN_CLASS_SCHEME)
    profile.update(CLASS=sample_class, CLASS_NAME=MPN_CLASS_NAMES[sample_class], CLASS_SCHEME=MPN_CLASS_SCHEME)
    return changed


def process_sample(sample, args, matrix_labels, parameter_labels):
    global _extractor
    if _extractor is None:
        spec = importlib.util.spec_from_file_location("sample_profile", Path(__file__).with_name("get-sample-profile.py"))
        _extractor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_extractor)
    stem = default_output_stem(sample)
    entry = {"id": sample["ID"], "active": sample.get("ACTIVE"), "file": f"{stem}.json"}
    try:
        sample = dict(sample)
        sample["MPN"] = float(sample.get("MPN", sample.get("NPM")))
        classify_mpn(sample["MPN"])  # reject an invalid MPN before reading the archive
        sample["AREA_NAME"] = _extractor.area_name(sample)
        sample["MATRIX"] = matrix_labels.get(sample["MATRIX_ID"], sample["MATRIX_ID"])
        sample["PARAMETER"] = parameter_labels.get(sample["PARAMETER_ID"], sample["PARAMETER_ID"])
        if args.workbook and args.plot:
            labeled = _extractor.find_sample(args.workbook, tuple(sample[k] for k in _extractor.SAMPLE_KEY), include_labels=True)
            sample.update({key: labeled[key] for key in ("MATRIX", "PARAMETER")})
        profile, plotted_sample = measure(_extractor, args.source, sample, args.max_hours, args.max_depth,
                                          args.interpolate_time,
                                          args.particles_as_integers, args.number_of_samples, args.sample_position_range)
        set_class(profile)
        write_json(args.output_dir / entry["file"], profile)
        if args.plot:
            plotname = f"{stem}.png"
            with TemporaryDirectory(dir=args.output_dir) as scratch:
                staged = Path(scratch) / plotname
                _extractor.plot_profile(profile, plotted_sample, staged)
                staged.replace(args.output_dir / plotname)
            entry["plot"] = plotname
        entry.update(status="complete", observed_hours=profile["archive_quality"]["observed_hours"],
                     interpolated_hours=len(profile["archive_quality"]["interpolated_columns"]),
                     unfilled_hours=len(profile["archive_quality"]["unfilled_columns"]))
        selected = profile["position_measurements"]["candidates"][profile["position_measurements"]["selected_index"]]
        entry.update(selected_distance_m=selected["distance_m"], signal_mean_particles=selected["signal_mean_particles"])
    except Exception as exc:
        # Isolate corrupt archives and individual sample errors from the batch.
        entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    return entry


def write_json(path, value):
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        staged.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--parameter", required=True)
    parser.add_argument("--max_depth", "--max-depth", type=int, default=50)
    parser.add_argument("--max_hours", "--max-hours", type=int, default=72)
    parser.add_argument("--number_of_samples", type=int, default=1)
    parser.add_argument("--sample_position_range", type=float, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="reuse completed outputs only when input, extraction source, and settings match")
    parser.add_argument("--interpolate-time", action="store_true")
    parser.add_argument("--particles_as_integers", "--particles-as-integers", action="store_true")
    parser.add_argument("--plot", action="store_true", help="write a PNG heatmap per sample")
    parser.add_argument("--workbook", type=Path, help="optional workbook for plot codebook labels")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--active-only", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.max_depth < 0 or args.max_hours < 1 or args.limit is not None and args.limit < 1:
        parser.error("Depth must be nonnegative; hours and limit must be positive")
    if args.number_of_samples < 1 or args.sample_position_range < 0 or not math.isfinite(args.sample_position_range) or args.workers < 1:
        parser.error("Measurement count and workers must be positive; position range must be finite and nonnegative")
    samples_hash = hashlib.sha256(args.samples.read_bytes()).hexdigest()
    provenance_path = args.samples.with_suffix(".provenance.json")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else {}
    if provenance.get("csv_sha256") and provenance["csv_sha256"] != samples_hash:
        parser.error("CSV differs from its WaCoMM preparation provenance; rebuild samples")
    codebook = provenance.get("tables", {})
    matrix_labels = dict(codebook.get("matrix", [])[1:])
    parameter_labels = {row[0]: row[1] for row in codebook.get("parameters", [])[1:]}
    with args.samples.open(encoding="utf-8", newline="") as stream:
        samples = [row for row in csv.DictReader(stream)
                   if row["MATRIX_ID"] == args.matrix and row["PARAMETER_ID"] == args.parameter
                   and (not args.active_only or row.get("ACTIVE", "").lower() in {"true", "1"})]
    samples = samples[:args.limit]
    if not samples:
        parser.error("No matching samples")
    keys = [(s["ID"], s["MATRIX_ID"], s["PARAMETER_ID"]) for s in samples]
    if len(set(keys)) != len(keys):
        parser.error("Duplicate sample keys")
    for sample in samples:
        if not sample["ID"] or any(c in sample["ID"] for c in ("/", "\\")) or sample["ID"] in {".", ".."}:
            parser.error("Sample ID cannot be used as a filename")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"source": args.source, "samples_file": str(args.samples),
                "samples_sha256": samples_hash,
                "matrix": args.matrix, "parameter": args.parameter,
                "max_depth": args.max_depth, "max_hours": args.max_hours,
                "number_of_samples": args.number_of_samples, "sample_position_range": args.sample_position_range,
                "workers": args.workers,
                "default_filename_pattern": "YYYYMMDDZHH00_ID (sampling hour UTC)",
                "source_sha256": {str(p.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(Path(__file__).resolve().parent.glob("*.py"))},
                "vertical_method": "sigma-layer particles redistributed to 1 m levels by overlap thickness, "
                                   "integer largest remainder per layer; levels below the water depth are null; "
                                   "sum(levels) + below_max_depth = sigma-column total",
                "class_scheme": MPN_CLASS_SCHEME,
                "interpolate_time": args.interpolate_time, "active_only": args.active_only,
                "particles_as_integers": args.particles_as_integers, "plot": args.plot,
                "depth_reference": "WaCoMM h at selected measurement sampling hour",
                "selected_count": len(samples), "status": "running", "samples": []}
    manifest_path = args.output_dir / "manifest.json"
    completed = {}
    if args.resume and manifest_path.is_file():
        previous = json.loads(manifest_path.read_text())
        settings = ("source", "samples_sha256", "matrix", "parameter", "max_depth", "max_hours",
                    "number_of_samples", "sample_position_range", "vertical_method", "interpolate_time",
                    "active_only", "particles_as_integers", "plot", "selected_count")
        if any(previous.get(key) != manifest[key] for key in settings):
            parser.error("Cannot resume: CSV or extraction settings differ from saved run")
        for name in ("tools/spatial_measurements.py", "tools/get-sample-profile.py", "tools/sample_output.py"):
            if previous.get("source_sha256", {}).get(name) != manifest["source_sha256"].get(name):
                parser.error(f"Cannot resume: extraction source changed: {name}")
        saved = {entry["id"]: entry for entry in previous["samples"] if entry["status"] == "complete"}
        for index, sample in enumerate(samples):
            entry = saved.get(sample["ID"])
            if entry and (args.output_dir / entry["file"]).is_file() and (not args.plot or (args.output_dir / entry.get("plot", "missing")).is_file()):
                profile_path = args.output_dir / entry["file"]
                profile = json.loads(profile_path.read_text())
                if profile["ID"] == sample["ID"] and profile["DATE_TIME"] == sample["DATE_TIME"]:
                    if set_class(profile):
                        write_json(profile_path, profile)
                    completed[index] = entry
        manifest["resumed_count"] = len(completed)
        manifest["previous_source_sha256"] = previous["source_sha256"]
        manifest["samples"] = [completed[i] for i in sorted(completed)]
        print(f"Resuming: {len(completed)} completed profiles retained", flush=True)
    write_json(manifest_path, manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_sample, sample, args, matrix_labels, parameter_labels): index
                   for index, sample in enumerate(samples) if index not in completed}
        for future in as_completed(futures):
            index = futures[future]
            try:
                entry = future.result()
            except Exception as exc:
                entry = {"id": samples[index]["ID"], "status": "failed", "error": str(exc)}
            completed[index] = entry
            manifest["samples"] = [completed[i] for i in sorted(completed)]
            print(f"[{len(completed)}/{len(samples)}] {entry['id']} {entry['status']} {entry.get('error', '')}", flush=True)
            write_json(manifest_path, manifest)
    failures = sum(s["status"] == "failed" for s in manifest["samples"])
    manifest["status"] = "failed" if failures else "complete"
    write_json(manifest_path, manifest)
    print(f"Completed {len(samples) - failures}/{len(samples)} profiles", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
