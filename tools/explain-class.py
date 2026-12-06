#!/usr/bin/env python3
"""Explain which inputs CLASS models rely on, using grouped permutation importance.

Models are fitted on the same development data as the other benchmarks and
explained on the untouched 2024 holdout, so importance reflects generalization,
not memorization. Columns are permuted in interpretable groups, sharing one row
permutation per group:

  * by kind: particle levels, particle dynamics, observation coverage and depth mask;
  * by depth band and by look-back window.

The central question is whether a model uses the simulated particle signal or
only data-availability artefacts (coverage, seabed depth). A drop in log-loss
skill when a group is permuted means the model relies on it; a near-zero or
negative drop means the group carries no generalizable information.
Standardized logistic coefficients are reported as a second, global view.
"""
import argparse
import importlib.util
import warnings
from pathlib import Path

import numpy as np
from mpn_model import (
    features as profile_features,
)
from mpn_model import (
    CLASS_COUNT,
    load_profiles,
    run_provenance,
    summary_feature_names,
    write_json,
)
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location('train_mpn', Path(__file__).with_name('train-mpn.py'))
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

SEED = 42
KINDS = {'level': ('mean', 'max', 'cumulative', 'nonzero_fraction'),
         'dynamics': ('std', 'slope', 'hours_since_peak'),
         'coverage': ('coverage',)}


def groups(names):
    """Map interpretable group labels to column indices."""
    out = {'kind: depth mask': [i for i, n in enumerate(names) if n.startswith('depth_mask')]}
    parts = [n.split('|') if '|' in n else None for n in names]
    for kind, statistics in KINDS.items():
        out[f'kind: particle {kind}' if kind != 'coverage' else 'kind: hourly coverage'] = [
            i for i, p in enumerate(parts) if p and p[2] in statistics]
    out['all particle values (level + dynamics)'] = (out['kind: particle level']
                                                     + out['kind: particle dynamics'])
    for stream in dict.fromkeys(p[0] for p in parts if p):
        out[f'stream: {stream}'] = [i for i, p in enumerate(parts) if p and p[0] == stream and p[2] != 'coverage']
    for window in dict.fromkeys(p[1] for p in parts if p):
        out[f'window: {window}'] = [i for i, p in enumerate(parts) if p and p[1] == window and p[2] != 'coverage']
    return out


def skill(model, x, y, labels, prior):
    """Log-loss skill relative to the training class prior, and balanced accuracy."""
    proba = np.zeros((len(y), len(labels)))
    proba[:, np.searchsorted(labels, model.classes_)] = model.predict_proba(x)
    proba = np.clip(proba, 1e-6, 1)
    proba /= proba.sum(axis=1, keepdims=True)
    reference = log_loss(y, np.tile(prior, (len(y), 1)), labels=labels)
    return 1 - log_loss(y, proba, labels=labels) / reference, balanced_accuracy_score(y, proba.argmax(1))


def explain(model, x, y, labels, prior, column_groups, repeats, rng):
    base_skill, base_bacc = skill(model, x, y, labels, prior)
    result = {}
    for name, columns in column_groups.items():
        drops, bacc_drops = [], []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[:, columns] = x[rng.permutation(len(x))][:, columns]
            s, b = skill(model, shuffled, y, labels, prior)
            drops.append(base_skill - s)
            bacc_drops.append(base_bacc - b)
        result[name] = {'columns': len(columns),
                        'skill_drop_mean': float(np.mean(drops)), 'skill_drop_std': float(np.std(drops)),
                        'balanced_accuracy_drop_mean': float(np.mean(bacc_drops))}
    return {'log_loss_skill': float(base_skill), 'balanced_accuracy': float(base_bacc),
            'permutation_importance': dict(sorted(result.items(), key=lambda kv: -kv[1]['skill_drop_mean']))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--output', type=Path, default=Path('data/outputs/explainability/class-importance.json'))
    parser.add_argument('--repeats', type=int, default=30)
    args = parser.parse_args()
    warnings.filterwarnings('ignore', category=RuntimeWarning)

    records = load_profiles(args.dataset, labelled='CLASS')
    y = np.array([r['CLASS'] for r in records])
    summary, _ = profile_features(records, particles_only=True)
    names = summary_feature_names(summary.shape[1] - 240, particles_only=True)
    if len(names) != summary.shape[1]:
        raise ValueError('Feature names do not match the summary layout')
    train, test, _ = trainer.split_indices(records, .2, 3, 'temporal', 72, SEED)
    labels = np.arange(CLASS_COUNT)
    prior = (np.bincount(y[train], minlength=CLASS_COUNT) + 1) / (len(train) + CLASS_COUNT)
    column_groups = groups(names)

    models = {
        'logistic_regression': make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                             StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)),
        'extra_trees': make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                     ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, max_features=0.8,
                                                          random_state=SEED, n_jobs=2)),
    }
    rng = np.random.default_rng(SEED)
    report = {'target': 'CLASS', 'holdout_n': len(test), 'train_n': len(train), 'repeats': args.repeats,
              'skill_definition': '1 - logloss(model) / logloss(training class prior); >0 beats the prior',
              'groups': {k: [names[i] for i in v] for k, v in column_groups.items()}, 'models': {}}
    for name, model in models.items():
        model.fit(summary[train], y[train])
        report['models'][name] = explain(model, summary[test], y[test], labels, prior,
                                         column_groups, args.repeats, rng)
        print(f"{name}: holdout log-loss skill {report['models'][name]['log_loss_skill']:+.3f}, "
              f"balanced accuracy {report['models'][name]['balanced_accuracy']:.3f}")
        for group, values in list(report['models'][name]['permutation_importance'].items())[:6]:
            print(f"  {group:42s} {values['skill_drop_mean']:+.4f} ± {values['skill_drop_std']:.4f}")
    coefficients = models['logistic_regression'][-1].coef_
    strength = np.abs(coefficients).max(axis=0)
    report['logistic_top_coefficients'] = [
        {'feature': names[i], 'max_abs_standardized_coefficient': float(strength[i]),
         'by_class': dict(zip(map(str, models['logistic_regression'][-1].classes_),
                              map(float, coefficients[:, i]), strict=True))}
        for i in np.argsort(-strength)[:15]]
    report['provenance'] = run_provenance([r['_path'] for r in records])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(args.output.resolve())


if __name__ == '__main__':
    main()
