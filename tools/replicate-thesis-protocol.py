#!/usr/bin/env python3
"""Replicate the thesis evaluation protocol and measure how much of its score is leakage.

The thesis (De Vita, Ch. 5-6) labels E. coli MPN with four classes (<=78, <=230,
<=4600, >4600), keeps 105 samples from 2022-2023 (62/12/29/2 per class), balances
them with SMOTE to 4 x 62 = 248 rows, and reports accuracy on a 35-row test set with
8/9/9/9 rows per class. Only 2 real samples exceed 4600 and only 12 fall in 78-230,
so that test set must contain SMOTE rows: oversampling happened before the split.

This script rebuilds a univariate, thesis-like 72-hour water-column particle series
for each profile and compares, over repeated seeds:

  thesis            SMOTE on all rows, then a stratified 35-row test split (as printed)
  thesis_permuted   the same, after randomly permuting the labels (no signal at all)
  thesis_cleaned    label-aware selection (Sec. 5.3 drops rows "without coherent
                    relationship"): keep, per class, the rows whose neighbours most
                    often share their label, then the thesis protocol
  cleaned_permuted  the same label-aware selection applied to permuted labels
  train_only_smote  split the real rows first, SMOTE only the training part
  grouped_by_day    as above, with sampling days kept on one side of the split
  temporal_2024     train on 2021-2023 data, test on all 2024 data (no subsampling)

Every model is five-neighbour KNN on standardized log1p counts, the thesis's best
single model. The majority-class rate of each test set is reported alongside.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from imblearn.over_sampling import SMOTE
from mpn_model import run_provenance
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

THESIS_UPPER_LIMITS = (78, 230, 4600)  # Chapter 5: classes 0..3
THESIS_COUNTS = {0: 62, 1: 12, 2: 29, 3: 2}  # Chapter 5, 105 samples
THESIS_TEST_ROWS = 35  # Table 6.1


def thesis_class(mpn):
    return int(np.searchsorted(THESIS_UPPER_LIMITS, mpn, side='left'))


def series(record):
    """Oldest-first 72-hour water-column total, gaps linearly interpolated as in Sec. 5.3.1."""
    values = np.asarray(record['particle_totals']['water_column'], dtype=float)[::-1]
    good = np.isfinite(values)
    if not good.any():
        return None
    hours = np.arange(len(values))
    return np.log1p(np.interp(hours, hours[good], values[good]))


def load(dataset):
    rows, paths = [], []
    for path in sorted(Path(dataset).glob('*.json')):
        if not path.name[:8].isdigit():
            continue
        record = json.loads(path.read_text())
        x = series(record)
        if x is None or not isinstance(record.get('MPN'), (int, float)):
            continue
        paths.append(path)
        rows.append((x, thesis_class(record['MPN']), int(record['DATE_TIME'][:4]), record['DATE_TIME'][:10]))
    x, y, year, day = map(np.asarray, zip(*rows, strict=True))
    return np.stack(x), y.astype(int), year.astype(int), day, paths


def knn():
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, algorithm='kd_tree'))


def smote(x, y, seed):
    """Balance every present class to the largest; a singleton class is duplicated first."""
    counts = np.bincount(y)
    single = np.flatnonzero(np.isin(y, np.flatnonzero(counts == 1)))
    x, y = np.concatenate([x, x[single]]), np.concatenate([y, y[single]])
    present = np.bincount(y)[np.bincount(y) > 0]
    if len(present) < 2:
        return x, y
    return SMOTE(k_neighbors=min(5, int(present.min()) - 1), random_state=seed).fit_resample(x, y)


def score(truth, pred, classes=4):
    support = np.bincount(truth, minlength=classes)
    return {
        'accuracy': float(np.mean(truth == pred)),
        'balanced_accuracy': float(balanced_accuracy_score(truth, pred)),
        'majority_rate': float(support.max() / support.sum()),
        'test_support': support.tolist(),
        'confusion_matrix': confusion_matrix(truth, pred, labels=range(classes)).tolist(),
    }


def thesis_subset(y, year, rng):
    """Draw 105 real 2022-2023 rows with the thesis class composition."""
    pool = np.flatnonzero(np.isin(year, [2022, 2023]))
    chosen = [rng.choice(pool[y[pool] == c], n, replace=False) for c, n in THESIS_COUNTS.items()]
    return np.concatenate(chosen)


def cleaned_subset(x, y, pool, rng):
    """Mimic manual, label-aware cleaning: keep rows most consistent with their neighbours."""
    scaled = StandardScaler().fit_transform(x[pool])
    neighbours = KNeighborsClassifier(n_neighbors=6, algorithm='kd_tree').fit(scaled, y[pool]).kneighbors(
        scaled, return_distance=False)[:, 1:]
    agreement = (y[pool][neighbours] == y[pool][:, None]).mean(axis=1) + rng.uniform(0, 1e-6, len(pool))
    chosen = []
    for c, n in THESIS_COUNTS.items():
        members = np.flatnonzero(y[pool] == c)
        chosen.append(pool[members[np.argsort(-agreement[members])[:n]]])
    return np.concatenate(chosen)


def leaky(x, y, seed):
    xs, ys = smote(x, y, seed)
    train_x, test_x, train_y, test_y = train_test_split(
        xs, ys, test_size=THESIS_TEST_ROWS, stratify=ys, random_state=seed)
    return score(test_y, knn().fit(train_x, train_y).predict(test_x))


def honest(x, y, seed, groups=None):
    if groups is None:
        train, test = train_test_split(np.arange(len(y)), test_size=THESIS_TEST_ROWS,
                                       stratify=y, random_state=seed)
    else:
        train, test = next(GroupShuffleSplit(1, test_size=THESIS_TEST_ROWS / len(y),
                                             random_state=seed).split(x, y, groups))
    train_x, train_y = smote(x[train], y[train], seed)
    return score(y[test], knn().fit(train_x, train_y).predict(x[test]))


def summarize(runs):
    keys = ('accuracy', 'balanced_accuracy', 'majority_rate')
    out = {k: {'mean': float(np.mean([r[k] for r in runs])),
               'p05': float(np.percentile([r[k] for r in runs], 5)),
               'p95': float(np.percentile([r[k] for r in runs], 95))} for k in keys}
    out['runs'] = len(runs)
    out['example'] = runs[0]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--output', type=Path, default=Path('data/outputs/thesis-review/protocol-replication.json'))
    parser.add_argument('--repeats', type=int, default=200)
    args = parser.parse_args()
    warnings.filterwarnings('ignore', message='y_pred contains classes not in y_true')

    x, y, year, day, paths = load(args.dataset)
    counts = {int(yr): np.bincount(y[year == yr], minlength=4).tolist() for yr in np.unique(year)}
    names = ('thesis', 'thesis_permuted', 'thesis_cleaned', 'cleaned_permuted', 'train_only_smote', 'grouped_by_day')
    results = {name: [] for name in names}
    pool = np.flatnonzero(np.isin(year, [2022, 2023]))
    for seed in range(args.repeats):
        rng = np.random.default_rng(seed)
        subset = thesis_subset(y, year, rng)
        xs, ys = x[subset], y[subset]
        results['thesis'].append(leaky(xs, ys, seed))
        results['thesis_permuted'].append(leaky(xs, rng.permutation(ys), seed))
        cleaned = cleaned_subset(x, y, pool, rng)
        results['thesis_cleaned'].append(leaky(x[cleaned], y[cleaned], seed))
        permuted = y.copy()
        permuted[pool] = rng.permutation(y[pool])
        cleaned = cleaned_subset(x, permuted, pool, rng)
        results['cleaned_permuted'].append(leaky(x[cleaned], permuted[cleaned], seed))
        results['train_only_smote'].append(honest(xs, ys, seed))
        results['grouped_by_day'].append(honest(xs, ys, seed, groups=day[subset]))

    train, test = year < 2024, year == 2024
    train_x, train_y = smote(x[train], y[train], 0)
    temporal = score(y[test], knn().fit(train_x, train_y).predict(x[test]))

    report = {
        'description': __doc__.strip().splitlines()[0],
        'labels': 'thesis classes: 0 <=78, 1 <=230, 2 <=4600, 3 >4600 MPN/100 g',
        'features': 'log1p 72-hour water-column particle total, oldest first, gaps interpolated',
        'model': 'StandardScaler + KNeighborsClassifier(n_neighbors=5, kd_tree: exact, thread-independent distances)',
        'profiles': len(y), 'class_counts_by_year': counts,
        'thesis_subset': {'counts': THESIS_COUNTS, 'test_rows': THESIS_TEST_ROWS},
        'protocols': {name: summarize(runs) for name, runs in results.items()},
        'temporal_2024': temporal,
        'provenance': run_provenance(paths),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print('class counts by year', counts)
    for name, summary in report['protocols'].items():
        print(f"{name:18s} acc {summary['accuracy']['mean']:.3f} "
              f"[{summary['accuracy']['p05']:.3f}-{summary['accuracy']['p95']:.3f}]  "
              f"bal {summary['balanced_accuracy']['mean']:.3f}  majority {summary['majority_rate']['mean']:.3f}")
    print(f"temporal_2024      acc {temporal['accuracy']:.3f}  bal {temporal['balanced_accuracy']:.3f}  "
          f"majority {temporal['majority_rate']:.3f}  support {temporal['test_support']}")


if __name__ == '__main__':
    main()
