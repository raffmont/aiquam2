#!/usr/bin/env python3
"""Train concentration-profile experts for stored CLASS or numerical MPN."""
import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from mpn_model import (
    CLASS_PARTICLE_LAYOUT,
    FORMAT_VERSION,
    class_count,
    class_targets,
    features,
    fit_experts,
    load_profiles,
    metrics,
    numeric_lab_mask,
    predict_experts,
    prediction_rows,
    run_provenance,
    schema,
    write_json,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


def split_indices(records, fraction, folds, split, purge_hours, seed):
    """Return untouched holdout and development-only CV partitions."""
    times = np.asarray([r['_time'] for r in records])
    if split == 'temporal':
        # All samples on a UTC sampling day stay together, across locations.
        groups = np.floor(times / 86400).astype(int)
        unique = np.unique(groups)
        held_count = max(1, int(np.ceil(len(unique) * fraction)))
        development_groups = unique[:-held_count]
        test = np.flatnonzero(np.isin(groups, unique[-held_count:]))
        train = np.flatnonzero(np.isin(groups, development_groups)
                               & (times < times[test].min() - purge_hours * 3600))
        available = np.unique(groups[train])
        if len(available) < folds + 1:
            raise ValueError('Too few independent sampling days after holdout/purge; '
                             'supply more data or reduce --folds')
        blocks = np.array_split(available, folds + 1)
        partitions = []
        for i in range(1, len(blocks)):
            valid = train[np.isin(groups[train], blocks[i])]
            fit = train[(groups[train] < blocks[i][0])
                        & (times[train] < times[valid].min() - purge_hours * 3600)]
            if not len(fit):
                raise ValueError('A rolling fold has no training data after purge; reduce --folds')
            partitions.append((fit, valid))
    else:
        if any(not r.get('AREA_ID') for r in records):
            raise ValueError('Area splitting requires AREA_ID on every profile')
        groups = np.asarray([r['AREA_ID'] for r in records])
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=fraction,
                                            random_state=seed).split(times, groups=groups))
        if len(np.unique(groups[train])) < folds:
            raise ValueError('Too few development areas for --folds')
        partitions = [(train[a], train[b]) for a, b in GroupKFold(folds).split(
            train, groups=groups[train])]
    return train, test, partitions


def baseline(y_train, count, config):
    if config['task'] == 'classification':
        counts = np.bincount(class_targets(y_train, config), minlength=class_count(config))
        return np.tile(counts / counts.sum(), (count, 1))
    return np.full(count, np.median(np.log1p(y_train)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/outputs/mpn-model'))
    parser.add_argument('--task', choices=['regression', 'classification'], default='regression')
    parser.add_argument('--class-boundaries', type=float, nargs='+', default=[],
                        help='Optional legacy MPN bins. Classification otherwise reads stored CLASS.')
    parser.add_argument('--balance', choices=['none', 'weighted', 'smote'], default='weighted')
    parser.add_argument('--regression-model', choices=['ensemble', 'exposure'], default='ensemble',
                        help='Use the full ensemble or an unweighted five-window exposure ridge model')
    parser.add_argument('--numeric-lab-provenance', type=Path,
                        help='Use only numeric lab reports, excluding mapped NEGATIVO by source status')
    parser.add_argument('--split', choices=['temporal', 'area'], default='temporal')
    parser.add_argument('--holdout-fraction', type=float, default=0.2)
    parser.add_argument('--folds', type=int, default=3)
    parser.add_argument('--purge-hours', type=float, default=None,
                        help='Temporal gap; defaults to profile hours, cannot be shorter')
    parser.add_argument('--rocket', action='store_true', help='Add optional aeon time-series expert')
    parser.add_argument('--trees', type=int, default=300)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--jobs', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.holdout_fraction < 0.5 or args.folds < 2:
        parser.error('Use 0 < --holdout-fraction < 0.5 and --folds >= 2')
    if args.trees < 1 or args.iterations < 1:
        parser.error('--trees and --iterations must be positive')
    if (any(not np.isfinite(x) or x <= 0 for x in args.class_boundaries)
            or args.class_boundaries != sorted(set(args.class_boundaries))):
        parser.error('--class-boundaries must be distinct, increasing positive values')
    if args.task == 'regression' and (args.balance == 'smote' or args.class_boundaries):
        parser.error('SMOTE and --class-boundaries require --task classification')
    if args.regression_model == 'exposure' and (
        args.task != 'regression' or args.balance != 'none' or args.rocket
    ):
        parser.error('Use --task regression --balance none without --rocket for the exposure model')
    if args.numeric_lab_provenance is not None and args.task != 'regression':
        parser.error('--numeric-lab-provenance requires --task regression')
    target_field = 'CLASS' if args.task == 'classification' and not args.class_boundaries else 'MPN'
    records = load_profiles(args.dataset, labelled=target_field)
    signature = schema(records)
    purge = signature['shape'][1] if args.purge_hours is None else args.purge_hours
    if not np.isfinite(purge) or purge < signature['shape'][1]:
        parser.error('--purge-hours must be at least the profile duration')
    y = np.asarray([r[target_field] for r in records],
                   dtype=int if target_field == 'CLASS' else float)
    keep = (numeric_lab_mask(records, args.numeric_lab_provenance)
            if args.numeric_lab_provenance is not None else np.ones(len(y), dtype=bool))
    if len(np.unique(y[keep])) < 2:
        raise ValueError(f'{target_field} is constant: cannot learn a concentration–target relationship. '
                         'At least two distinct eligible labels are required.')
    particles_only = target_field == 'CLASS'
    summary, temporal = features(records, particles_only=particles_only)
    config = {'target': target_field, 'task': args.task, 'boundaries': args.class_boundaries, 'balance': args.balance,
              'rocket': args.rocket, 'seed': args.seed, 'jobs': args.jobs,
              'trees': args.trees, 'iterations': args.iterations,
              'regression_model': args.regression_model}
    if particles_only:
        config['feature_layout'] = CLASS_PARTICLE_LAYOUT
    if args.task == 'classification' and len(np.unique(class_targets(y, config))) < 2:
        raise ValueError('All target values fall in one class; supply more varied labels')
    train, test, partitions = split_indices(records, args.holdout_fraction, args.folds,
                                            args.split, purge, args.seed)
    train, test = train[keep[train]], test[keep[test]]
    partitions = [(fit[keep[fit]], valid[keep[valid]]) for fit, valid in partitions]
    if any(not len(fit) or not len(valid) for fit, valid in [*partitions, (train, test)]):
        raise ValueError('A partition is empty after lab status filtering; adjust the split')
    fold_reports, oof_rows = [], []
    for number, (fit, valid) in enumerate(partitions, 1):
        print(f'Fold {number}/{len(partitions)}: {len(fit)} training, {len(valid)} validation', flush=True)
        model = fit_experts(summary[fit], temporal[fit], y[fit], config)
        outputs = predict_experts(model, summary[valid], temporal[valid])
        outputs['baseline'] = baseline(y[fit], len(valid), config)
        fold_reports.append({'fold': number, 'train_files': [records[i]['_path'] for i in fit],
                             'validation_files': [records[i]['_path'] for i in valid],
                             'metrics': metrics(y[valid], outputs, config)})
        if args.task == 'classification':
            fold_reports[-1]['train_class_support'] = np.bincount(
                class_targets(y[fit], config), minlength=class_count(config)).tolist()
        for row in prediction_rows([records[i] for i in valid], y[valid], outputs, config):
            row['fold'] = number
            oof_rows.append(row)
    print(f'Holdout: {len(train)} training, {len(test)} untouched test profiles', flush=True)
    model = fit_experts(summary[train], temporal[train], y[train], config)
    outputs = predict_experts(model, summary[test], temporal[test])
    outputs['baseline'] = baseline(y[train], len(test), config)
    holdout_metrics = metrics(y[test], outputs, config)
    # Complete honest evaluation before fitting the deployable model on all data.
    print('Fitting final model on all eligible labelled profiles', flush=True)
    final = fit_experts(summary[keep], temporal[keep], y[keep], config)
    final.update(format_version=FORMAT_VERSION, schema=signature)
    dataset_index = [{'file': r['_path'], 'sha256': hashlib.sha256(Path(r['_path']).read_bytes()).hexdigest()}
                     for r in records]
    report = {
        'created_utc': datetime.now(UTC).isoformat(),
        'target': target_field, 'config': config, 'schema': signature,
        'versions': {'numpy': np.__version__, 'sklearn': sklearn.__version__},
        'provenance': run_provenance([*(r['_path'] for r in records),
                                      *([args.numeric_lab_provenance] if args.numeric_lab_provenance else [])]),
        'samples': len(records), 'split': args.split, 'purge_hours': purge,
        'folds': fold_reports, 'holdout_metrics': holdout_metrics,
        'holdout_files': [records[i]['_path'] for i in test],
        'holdout_train_files': [records[i]['_path'] for i in train],
        'deployment_model_fit_samples': int(keep.sum()), 'dataset': dataset_index,
        'label_scope': ('stored_class' if target_field == 'CLASS' else
                        'numeric_lab_reports' if args.numeric_lab_provenance else 'stored_mpn'),
        'excluded_label_files': [r['_path'] for r, included in zip(records, keep, strict=True) if not included],
        'lab_provenance_sha256': (hashlib.sha256(args.numeric_lab_provenance.read_bytes()).hexdigest()
                                  if args.numeric_lab_provenance else None),
        'notes': ['Evaluation uses development-only models; model.joblib is refitted on eligible data.',
                  'Equal expert weights; balancing and preprocessing fit on training partitions only.',
                  'Classification scores are uncalibrated after balancing; they are not risk probabilities.',
                  ('Stored CLASS is used directly.' if target_field == 'CLASS'
                   else 'No legal or laboratory MPN thresholds are assumed.')],
    }
    if args.task == 'classification':
        report['class_score_order'] = list(range(class_count(config)))
        report['holdout_train_class_support'] = np.bincount(
            class_targets(y[train], config), minlength=class_count(config)).tolist()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, args.output_dir / 'model.joblib')
    write_json(args.output_dir / 'report.json', report)
    write_json(args.output_dir / 'holdout-predictions.json', list(prediction_rows(
        [records[i] for i in test], y[test], outputs, config)))
    write_json(args.output_dir / 'validation-predictions.json', oof_rows)
    print(json.dumps(holdout_metrics['ensemble'], indent=2))
    print(f'Model and evaluation written to {args.output_dir.resolve()}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, ImportError, OSError, KeyError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
