#!/usr/bin/env python3
"""Compare additional CLASS models on the same chronological folds as train-mpn."""
import argparse
import importlib.util
import warnings
from pathlib import Path

import aeon
import numpy as np
import sklearn
from aeon.classification.convolution_based import MiniRocketClassifier
from aeon.classification.interval_based import DrCIFClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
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
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Import the existing command's split logic to keep partition membership identical.
spec = importlib.util.spec_from_file_location('train_mpn', Path(__file__).with_name('train-mpn.py'))
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

CONFIG = {'task': 'classification', 'target': 'CLASS'}
SEED = 42


def pooled_series(temporal):
    """Sum raw counts by depth band, carrying a separate observed fraction."""
    counts, valid, wet = np.split(temporal, 3, axis=1)
    bands = [(0, 5), (5, 10), (10, 20), (20, 35), (35, counts.shape[1])]
    channels = []
    for lo, hi in bands:
        if hi > lo:
            channels.extend([
                np.log1p(np.expm1(counts[:, lo:hi]).sum(axis=1)),
                valid[:, lo:hi].mean(axis=1),
                wet[:, lo:hi].mean(axis=1),
            ])
    return np.stack(channels, axis=1)


def ordinal_scores(x_fit, y_fit, x_test):
    """Model the ordered class exceedances and reconcile crossing scores."""
    cumulative = []
    for cut in range(1, CLASS_COUNT):
        label = (y_fit >= cut).astype(int)
        if np.unique(label).size < 2:
            cumulative.append(np.full(len(x_test), label[0], dtype=float))
            continue
        model = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                              LogisticRegression(C=0.01, max_iter=1000))
        model.fit(x_fit, label)
        cumulative.append(model.predict_proba(x_test)[:, 1])

    # Interior classes absent from training share identical adjacent thresholds.
    cumulative = np.minimum.accumulate(np.column_stack(cumulative), axis=1)
    edges = np.column_stack([np.ones(len(x_test)), cumulative, np.zeros(len(x_test))])
    return -np.diff(edges, axis=1)


def evaluate(summary, temporal, y, fit, test, jobs):
    scores = {'majority': trainer.baseline(y[fit], len(test), CONFIG)}
    scores['ordinal_logistic'] = ordinal_scores(summary[fit], y[fit], summary[test])
    estimators = {
        'balanced_random_forest': (make_pipeline(
            SimpleImputer(keep_empty_features=True),
            BalancedRandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                           n_jobs=jobs, random_state=SEED),
        ), summary),
        'minirocket': (MiniRocketClassifier(n_kernels=2016, n_jobs=jobs, random_state=SEED,
                                          estimator=LogisticRegression(C=0.03, max_iter=1000)), temporal),
        'drcif': (DrCIFClassifier(n_estimators=100, n_jobs=jobs, random_state=SEED), temporal),
    }
    for name, (model, x) in estimators.items():
        print(f'  {name}', flush=True)
        model.fit(x[fit], y[fit])
        aligned = np.zeros((len(test), CLASS_COUNT))
        aligned[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(x[test])
        scores[name] = aligned
    scores['ordinal_temporal_vote'] = np.mean(
        [scores[name] for name in ('ordinal_logistic', 'minirocket', 'drcif')], axis=0)

    result = metrics(y[test], scores, CONFIG)
    for name, values in scores.items():
        for cut in (2, 3):
            positive = y[test] >= cut
            result[name][f'ap_class_ge_{cut}'] = (float(average_precision_score(
                positive, values[:, cut:].sum(axis=1))) if positive.any() else None)
    return {
        'training_support': np.bincount(y[fit], minlength=CLASS_COUNT).tolist(),
        'evaluation_support': np.bincount(y[test], minlength=CLASS_COUNT).tolist(),
        'metrics': result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--output', type=Path, default=Path('data/outputs/class-validation/particles-71x50-benchmark.json'))
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    records = load_profiles(args.dataset, labelled='CLASS')
    schema(records)
    y = np.array([record['CLASS'] for record in records])
    summary, temporal = features(records, particles_only=True)
    bands = pooled_series(temporal)
    purge_hours = temporal.shape[-1] + 1
    fit, holdout, folds = trainer.split_indices(records, .2, 3, 'temporal', purge_hours, SEED)
    validation = []
    for index, (train, test) in enumerate(folds, 1):
        print(f'Fold {index}: {len(train)} train, {len(test)} validation', flush=True)
        validation.append(evaluate(summary, bands, y, train, test, args.jobs))
    models = validation[0]['metrics']
    mean_f1 = {name: float(np.mean([fold['metrics'][name]['macro_f1'] for fold in validation]))
               for name in models}
    print(f'Mean development macro-F1: {mean_f1}', flush=True)
    print(f'Holdout: {len(fit)} train, {len(holdout)} test', flush=True)
    result = {
        'target': 'CLASS',
        'samples': len(records),
        'seed': SEED,
        'purge_hours': purge_hours,
        'particle_matrix_shape': [71, 50],
        'versions': {'aeon': aeon.__version__, 'sklearn': sklearn.__version__},
        'mean_development_macro_f1': mean_f1,
        'development_folds': validation,
        'holdout': evaluate(summary, bands, y, fit, holdout, args.jobs),
        'holdout_files': [records[index]['_path'] for index in holdout],
        'provenance': run_provenance([r['_path'] for r in records]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(args.output.resolve())


if __name__ == '__main__':
    # Constant bands are expected for zero counts and fully valid or missing intervals.
    warnings.filterwarnings('once', message=r'Data seen by instance of .*very little variation')
    main()
