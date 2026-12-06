#!/usr/bin/env python3
"""Audit CLASS labels and evaluate elevated-class screening with historical folds."""
import argparse
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from mpn_model import (
    CLASS_COUNT,
    features,
    load_profiles,
    metrics,
    run_provenance,
    schema,
    write_json,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location('train_mpn', Path(__file__).with_name('train-mpn.py'))
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

HYDRO_FIELDS = ('rain_24h_mm', 'rain_72h_mm', 'discharge_24h_mean_m3s', 'discharge_72h_mean_m3s')
CUTS = (1, 2)  # CLASS >= 1: B or worse (MPN > 230); CLASS >= 2: C or worse (MPN > 4600)
CONFIG = {'task': 'classification', 'target': 'CLASS'}
SEED = 42


def audit(records, provenance):
    tables = json.loads(provenance.read_text())['tables']
    samples, sources = tables['samples'], tables['sources']
    fields = ('ID', 'DATE_TIME', 'PARAMETER_ID', 'NPM')
    indices = [samples[0].index(field) for field in fields]
    source_fields = ('SOURCE_FILE', 'SOURCE_SHEET', 'SOURCE_ROW', 'ESITO', 'RESULT_STATUS')
    source_indices = [sources[0].index(field) for field in source_fields]
    links = defaultdict(list)
    for index, (sample, source) in enumerate(zip(samples[1:], sources[1:], strict=True), 2):
        if source[sources[0].index('SAMPLES_ROW')] != index or source[sources[0].index('ID')] != sample[indices[0]]:
            raise ValueError(f'Provenance row mismatch at {index}')
        links[tuple(sample[i] for i in indices)].append(dict(zip(
            source_fields, (source[i] for i in source_indices), strict=True)))

    groups = defaultdict(list)
    statuses = defaultdict(Counter)
    mapped = []
    for record in records:
        key = tuple(record[field] for field in (*fields[:3], 'MPN'))
        match = links[key]
        if len(match) != 1:
            raise ValueError(f'Expected one lab source match for {record["_path"]}')
        item = {field: record[field] for field in ('ID', 'DATE_TIME', 'CLASS', 'MPN', 'AREA_ID')}
        item.update(profile=Path(record['_path']).name, lab=match[0])
        status = match[0]['RESULT_STATUS']
        statuses[record['DATE_TIME'][:4]][status] += 1
        if status == 'NEGATIVO mapped to 18':
            mapped.append(item)
        payload = [record[k] for k in ('particles', 'mask', 'particle_totals')]
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        groups[digest].append(item)
    conflicts = {key: items for key, items in groups.items() if len({x['CLASS'] for x in items}) > 1}
    return {'samples': len(records), 'lab_status_by_year': statuses, 'mapped_negatives': mapped,
            'conflicting_input_groups': conflicts, 'provenance_sha256': hashlib.sha256(
                provenance.read_bytes()).hexdigest()}


def hydro_features(records, path):
    """Match independently prepared upstream features, available at sampling time."""
    lookup = {}
    for row in json.loads(path.read_text()):
        timestamps = [datetime.fromisoformat(row[field]) for field in ('DATE_TIME', 'window_end', 'available_at')]
        if any(value.utcoffset() is None for value in timestamps):
            raise ValueError('DATE_TIME, window_end and available_at must have explicit time zones')
        sample, end, ready = timestamps
        key = (row['AREA_ID'], sample.timestamp())
        if key in lookup:
            raise ValueError(f'Duplicate hydrometeorological feature key: {key}')
        if not end <= ready <= sample:
            raise ValueError(f'Feature window or availability extends beyond sampling: {key}')
        values = np.asarray([row[field] for field in HYDRO_FIELDS], dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f'Expected finite nonnegative hydrometeorological values: {key}')
        lookup[key] = np.log1p(values)
    keys = [(record['AREA_ID'], record['_time']) for record in records]
    missing = sum(key not in lookup for key in keys)
    if missing:
        raise ValueError(f'Missing hydrometeorological features for {missing} profiles; use matched coverage')
    return np.stack([lookup[key] for key in keys])


def context_features(records):
    rows = []
    for record in records:
        depth = np.asarray(record['model_water_depth'][1:], dtype=float)
        row = [record['SEAFLOOR_DEPTH']]
        for length in (6, 24, 71):
            window = depth[:length]
            valid = np.isfinite(window)
            values = window[valid] - record['SEAFLOOR_DEPTH']
            row.extend([float(valid.mean()) if len(valid) else 0,
                        float(values.mean()) if len(values) else np.nan,
                        float(np.ptp(values)) if len(values) else np.nan])
        rows.append(row)
    return np.asarray(rows)


def get_scores(inputs, y, train, test, series=None):
    scores = {'prior': trainer.baseline(y[train], len(test), CONFIG)}
    for name, x in inputs.items():
        model = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                              LogisticRegression(C=0.01, max_iter=1000))
        model.fit(x[train], y[train])
        aligned = np.zeros((len(test), CLASS_COUNT))
        aligned[:, model.classes_] = model.predict_proba(x[test])
        scores[name] = aligned
    if series is not None:
        from aeon.classification.convolution_based import MiniRocketClassifier
        model = MiniRocketClassifier(n_kernels=2016, n_jobs=2, random_state=SEED,
                                     estimator=LogisticRegression(C=0.03, max_iter=5000))
        model.fit(series[train], y[train])
        aligned = np.zeros((len(test), CLASS_COUNT))
        aligned[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(series[test])
        scores['minirocket'] = aligned
    return scores


def threshold_for_f1(truth, score):
    precision, recall, thresholds = precision_recall_curve(truth, score)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    # For exact ties use the higher threshold to limit alerts.
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def screening(truth, score, threshold):
    flag = score >= threshold
    tp = int(np.sum(truth & flag))
    fp = int(np.sum(~truth & flag))
    fn = int(np.sum(truth & ~flag))
    return {'average_precision': float(average_precision_score(truth, score)) if truth.any() else None,
            'threshold': threshold, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': int(np.sum(~truth & ~flag)),
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--provenance', type=Path, default=Path(
        'data/outputs/lab-homogenization-2021-2024/bivalve_lab_samples.provenance.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/outputs/class-validation/particles-71x50-screening'))
    parser.add_argument('--water-depth-context', action='store_true', help='Run the separate water-depth ablation')
    parser.add_argument('--hydro-features', type=Path, help='Optional matched upstream weather and flow JSON')
    parser.add_argument('--minirocket', action='store_true', help='Include the temporal comparator (requires aeon)')
    args = parser.parse_args()
    records = load_profiles(args.dataset, labelled='CLASS')
    signature = schema(records)
    y = np.array([record['CLASS'] for record in records])
    review = audit(records, args.provenance)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'label-review.json', review)

    profile, raw = features(records, particles_only=True)
    series = None
    if args.minirocket:
        benchmark_spec = importlib.util.spec_from_file_location(
            'class_benchmark', Path(__file__).with_name('benchmark-class.py'))
        benchmark = importlib.util.module_from_spec(benchmark_spec)
        benchmark_spec.loader.exec_module(benchmark)
        series = benchmark.pooled_series(raw)
    inputs = {'profile': profile}
    if args.water_depth_context:
        context = context_features(records)
        inputs.update(water_depth_context=context, profile_plus_water_depth=np.column_stack((profile, context)))
    if args.hydro_features is not None:
        hydro = hydro_features(records, args.hydro_features)
        inputs.update(hydro_only=hydro, profile_plus_hydro=np.column_stack((profile, hydro)))
        if args.water_depth_context:
            inputs['profile_plus_water_depth_and_hydro'] = np.column_stack((profile, context, hydro))
    fit, test, folds = trainer.split_indices(records, .2, 3, 'temporal', signature['shape'][1], SEED)
    oof = [get_scores(inputs, y, train, valid, series) for train, valid in folds]
    validation = np.concatenate([valid for _, valid in folds])
    holdout = get_scores(inputs, y, fit, test, series)
    results = {}
    for cut in CUTS:
        truth = y[validation] >= cut
        if not truth.any() or truth.all():
            raise ValueError(f'Threshold CLASS >= {cut} requires both outcomes in development')
        runs = {}
        for name, values in holdout.items():
            dev_score = np.concatenate([fold[name][:, cut:].sum(axis=1) for fold in oof])
            threshold = threshold_for_f1(truth, dev_score)
            runs[name] = {'development': screening(truth, dev_score, threshold),
                          'holdout': screening(y[test] >= cut, values[:, cut:].sum(axis=1), threshold)}
        results[str(cut)] = runs
    write_json(args.output_dir / 'screening.json', {
        'target': 'CLASS', 'development_n': len(validation), 'train_n': len(fit), 'holdout_n': len(test),
        'hydro_features_used': args.hydro_features is not None, 'screening': results,
        'multiclass_holdout': metrics(y[test], holdout, CONFIG),
        'holdout_files': [records[index]['_path'] for index in test],
        'provenance': run_provenance([r['_path'] for r in records]),
    })


if __name__ == '__main__':
    main()
