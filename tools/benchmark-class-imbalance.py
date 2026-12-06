#!/usr/bin/env python3
"""Cost-sensitive contamination-class benchmark on particle profiles only.

Inputs are the 72-hour x 50-level WaComM particle profiles and their depth
mask; MPN and CLASS are used only as labels. Two targets are scored:

  regulatory    A (CLASS 0, <=230), B (CLASS 1, <=4600), C (CLASS 2-3, >4600)
                Primary target. The stored CLASS follows Reg. (EU) 2019/627; C and
                prohibited (>46000) are merged because prohibited has 2 samples.
  stored_class  the four stored official CLASS values, scored with argmax (for reference)

One Health asymmetry: under-predicting the class costs more than over-predicting it.
The cost matrix (rows true, columns predicted) is fixed before any result is seen:

        A   B   C
    A   0   1   2
    B   5   0   1
    C  10   5   0

Imbalance is handled only inside training folds (class weights, SMOTE, balanced
undersampling ensembles). Decisions are moved to the cost matrix by per-class
probability scales tuned on out-of-fold development predictions.

Development = 2021-2023, 5-fold StratifiedGroupKFold grouped by ISO week (samples
from the same week and identical profiles never straddle train and validation).
The proposed model with the lowest development cost is chosen before the 2024
holdout is scored once. The thesis models (KNN k=5 on the 72-hour water-column
series, with and without SMOTE, and a 1-D CNN) are run under the same protocol.
"""
import argparse
import importlib.util
import json
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE
from mpn_model import CLASS_COUNT, features, load_profiles, run_provenance, write_json
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from thesis_class import CompactCNN, band_series

spec = importlib.util.spec_from_file_location('thesis_protocol', Path(__file__).with_name('replicate-thesis-protocol.py'))
thesis_protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(thesis_protocol)

SEED = 42
COST = np.array([[0, 1, 2], [5, 0, 1], [10, 5, 0]], dtype=float)
REGULATORY = ('A <=230', 'B 230-4600', 'C >4600')
SCALES = 2.0 ** np.linspace(-3, 7, 21)


def has_module(name):
    return importlib.util.find_spec(name) is not None


class Rocket(TransformerMixin, BaseEstimator):
    """Multivariate ROCKET: random dilated kernels, max and proportion-of-positive features."""

    def __init__(self, n_kernels=2000, seed=SEED):
        self.n_kernels = n_kernels
        self.seed = seed

    def _convolve(self, z, kernel):
        channels, weights, bias, dilation, padding = kernel
        length = weights.shape[1]
        pad = (length - 1) * dilation // 2 if padding else 0
        data = np.pad(z[:, channels], ((0, 0), (0, 0), (pad, pad)))
        steps = data.shape[2] - (length - 1) * dilation
        index = np.arange(steps)[:, None] + np.arange(length)[None, :] * dilation
        out = np.einsum('nctl,cl->nt', data[:, :, index], weights) + bias
        return out

    def fit(self, x, y=None):
        rng = np.random.default_rng(self.seed)
        self.mean_ = x.mean(axis=(0, 2), keepdims=True)
        self.std_ = x.std(axis=(0, 2), keepdims=True).clip(min=1e-6)
        z = (x - self.mean_) / self.std_
        n, c, t = z.shape
        self.kernels_ = []
        for _ in range(self.n_kernels):
            length = int(rng.choice([7, 9, 11]))
            channels = np.sort(rng.choice(c, size=int(rng.integers(1, c + 1)), replace=False))
            weights = rng.normal(size=(len(channels), length))
            weights -= weights.mean(axis=1, keepdims=True)
            dilation = int(2 ** rng.uniform(0, np.log2((t - 1) / (length - 1))))
            kernel = [channels, weights, 0.0, dilation, bool(rng.integers(2))]
            # Bias from the convolution of a random training example (as in MiniRocket).
            sample = self._convolve(z[[int(rng.integers(n))]], kernel)[0]
            kernel[2] = -float(np.quantile(sample, rng.uniform(.25, .75)))
            self.kernels_.append(tuple(kernel))
        return self

    def transform(self, x):
        z = (x - self.mean_) / self.std_
        out = np.empty((len(x), 2 * len(self.kernels_)))
        for k, kernel in enumerate(self.kernels_):
            conv = self._convolve(z, kernel)
            out[:, 2 * k] = conv.max(axis=1)
            out[:, 2 * k + 1] = (conv > 0).mean(axis=1)
        return out


class SmoteModel(BaseEstimator):
    """Impute and scale, then SMOTE the training rows only (singleton classes duplicated first)."""

    def __init__(self, model='knn'):
        self.model = model

    def fit(self, x, y):
        self.prepare_ = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                      StandardScaler()).fit(x)
        z = self.prepare_.transform(x)
        labels, counts = np.unique(y, return_counts=True)
        if (counts < counts.max()).any():
            keep = np.concatenate([np.flatnonzero(y == label).repeat(2 if count == 1 else 1)
                                   for label, count in zip(labels, counts, strict=True)])
            z, y = z[keep], y[keep]
            smallest = int(np.unique(y, return_counts=True)[1].min())
            z, y = SMOTE(k_neighbors=min(5, smallest - 1), random_state=SEED).fit_resample(z, y)
        self.model_ = (KNeighborsClassifier(n_neighbors=5, algorithm='kd_tree') if self.model == 'knn'
                       else LogisticRegression(C=0.05, max_iter=5000)).fit(z, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, x):
        return self.model_.predict_proba(self.prepare_.transform(x))


class SeriesCNN(CompactCNN):
    def fit(self, x, y):
        return super().fit(x[:, None, :].astype(np.float32), y)

    def predict_proba(self, x):
        return super().predict_proba(x[:, None, :].astype(np.float32))


def representations(records):
    summary, temporal = features(records, particles_only=True)
    counts, coverage, _ = band_series(temporal)
    column = np.log1p(np.expm1(counts).sum(axis=1, keepdims=True))
    series = []
    for record in records:
        values = thesis_protocol.series(record)
        series.append(np.zeros(72) if values is None else values)
    return {'summary': summary, 'bands': np.concatenate([counts, column, coverage], axis=1),
            'series': np.asarray(series)}


def summary_pipeline(model):
    return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), model)


def model_specs():
    specs = {
        'prior (constant policy)': ('baseline', 'summary', lambda: DummyClassifier(strategy='prior')),
        'logistic, class weights': ('proposed', 'summary', lambda: summary_pipeline(
            LogisticRegression(C=0.05, class_weight='balanced', max_iter=5000))),
        'logistic, SMOTE in fold': ('proposed', 'summary', lambda: SmoteModel('logistic')),
        'SVM RBF, class weights': ('proposed', 'summary', lambda: summary_pipeline(
            SVC(C=1.0, class_weight='balanced', probability=True, random_state=SEED))),
        'random forest, class weights': ('proposed', 'summary', lambda: summary_pipeline(
            RandomForestClassifier(n_estimators=500, min_samples_leaf=5, class_weight='balanced_subsample',
                                   max_features='sqrt', n_jobs=4, random_state=SEED))),
        'balanced random forest (undersampling)': ('proposed', 'summary', lambda: summary_pipeline(
            BalancedRandomForestClassifier(n_estimators=500, min_samples_leaf=2, sampling_strategy='all',
                                           replacement=True, bootstrap=False, n_jobs=4, random_state=SEED))),
        'gradient boosting, class weights': ('proposed', 'summary', lambda: summary_pipeline(
            HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, l2_regularization=1.0,
                                           min_samples_leaf=20, class_weight='balanced', random_state=SEED))),
        'ROCKET + logistic, class weights': ('proposed', 'bands', lambda: make_pipeline(
            Rocket(), StandardScaler(), LogisticRegression(C=0.005, class_weight='balanced', max_iter=5000))),
        'thesis KNN k=5 (water-column series)': ('thesis', 'series', lambda: make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5, algorithm='kd_tree'))),
        'thesis KNN k=5 + SMOTE (train only)': ('thesis', 'series', lambda: SmoteModel('knn')),
    }
    if has_module('torch'):
        specs['thesis 1-D CNN (water-column series)'] = ('thesis', 'series', lambda: SeriesCNN(gamma=0.0))
    if has_module('aeon'):
        from aeon.transformations.collection.convolution_based import MiniRocket

        specs['MiniRocket + logistic, class weights'] = ('proposed', 'bands', lambda: make_pipeline(
            MiniRocket(n_kernels=10000, random_state=SEED), StandardScaler(),
            LogisticRegression(C=0.005, class_weight='balanced', max_iter=5000)))
    return specs


def full_proba(model, x, classes):
    proba = model.predict_proba(x)
    out = np.zeros((len(x), len(classes)))
    for column, label in enumerate(model.classes_):
        out[:, int(np.flatnonzero(classes == label)[0])] = proba[:, column]
    return out


def decide(proba, scales):
    return (proba * scales @ COST).argmin(axis=1)


def tune_scales(y, proba):
    best = (np.inf, None)
    for b in SCALES:
        for c in SCALES:
            scales = np.array([1.0, b, c])
            cost = COST[y, decide(proba, scales)].mean()
            if cost < best[0] - 1e-12:
                best = (cost, scales)
    return best[1]


def regulatory_metrics(y, pred, proba):
    unsafe, alert = y >= 1, pred >= 1
    score = proba[:, 1:].sum(axis=1)
    return {
        'cost_per_sample': float(COST[y, pred].mean()),
        'unsafe_recall (B or C flagged as B or C)': float(alert[unsafe].mean()),
        'C_recall': float((pred[y == 2] == 2).mean()) if (y == 2).any() else None,
        'underestimated_unsafe_fraction': float((pred[unsafe] < y[unsafe]).mean()),
        'unsafe_alert_precision': float(unsafe[alert].mean()) if alert.any() else None,
        'alert_rate': float(alert.mean()),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'macro_f1': float(f1_score(y, pred, average='macro', labels=[0, 1, 2], zero_division=0)),
        'unsafe_roc_auc': float(roc_auc_score(unsafe, score)) if 0 < unsafe.sum() < len(y) else None,
        'unsafe_average_precision': float(average_precision_score(unsafe, score)),
        'confusion_matrix (rows true A,B,C; columns predicted)': confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }


def class_metrics(y, pred, labels):
    return {'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, average='macro', labels=labels, zero_division=0)),
            'accuracy': float((y == pred).mean()),
            'confusion_matrix': confusion_matrix(y, pred, labels=labels).tolist()}


def day_bootstrap(y, pred_a, pred_b, days, repeats=2000):
    """95% interval of cost(a) - cost(b), resampling whole sampling days."""
    rng = np.random.default_rng(SEED)
    unique = np.unique(days)
    index = [np.flatnonzero(days == d) for d in unique]
    diff = COST[y, pred_a] - COST[y, pred_b]
    sums = np.array([diff[i].sum() for i in index])
    sizes = np.array([len(i) for i in index])
    draws = rng.integers(len(unique), size=(repeats, len(unique)))
    values = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def run(target, y, reps, specs, development, holdout, groups, days, folds):
    classes = np.unique(y)
    oof, test = {}, {}
    for name, (_, representation, make) in specs.items():
        x = reps[representation]
        proba = np.zeros((len(y), len(classes)))
        for fit, valid in folds:
            fit, valid = development[fit], development[valid]
            proba[valid] = full_proba(make().fit(x[fit], y[fit]), x[valid], classes)
        oof[name] = proba[development]
        test[name] = full_proba(make().fit(x[development], y[development]), x[holdout], classes)
        print(f'  [{target}] {name}', flush=True)
    return classes, oof, test


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--output', type=Path, default=Path('data/outputs/class-imbalance/report.json'))
    args = parser.parse_args()
    warnings.filterwarnings('ignore')

    records = load_profiles(args.dataset, labelled='CLASS', particles_only=True)
    stored = np.array([r['CLASS'] for r in records])
    regulatory = np.minimum(stored, 2)
    year = np.array([r['DATE_TIME'][:4] for r in records])
    when = [datetime.fromtimestamp(r['_time'], UTC) for r in records]
    groups = np.array([f'{w.isocalendar().year}-{w.isocalendar().week:02d}' for w in when])
    days = np.array([w.date().isoformat() for w in when])
    development, holdout = np.flatnonzero(year != '2024'), np.flatnonzero(year == '2024')
    reps = representations(records)
    specs = model_specs()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(development, regulatory[development], groups[development]))
    print(f'{len(records)} profiles: development {len(development)}, 2024 holdout {len(holdout)}; '
          f'models: {", ".join(specs)}', flush=True)

    # Primary target: regulatory class with cost-sensitive decisions.
    y = regulatory
    _, oof, test = run('regulatory', y, reps, specs, development, holdout, groups, days, folds)
    yd, yt = y[development], y[holdout]
    proposed = [n for n, s in specs.items() if s[0] == 'proposed']
    dev_scores, scales = {}, {}
    for name in specs:
        scales[name] = tune_scales(yd, oof[name])
        dev_scores[name] = regulatory_metrics(yd, decide(oof[name], scales[name]), oof[name])
    ranked = sorted(proposed, key=lambda n: dev_scores[n]['cost_per_sample'])
    ensemble = f'soft vote of top 3 on development ({", ".join(ranked[:3])})'
    oof[ensemble] = np.mean([oof[n] for n in ranked[:3]], axis=0)
    test[ensemble] = np.mean([test[n] for n in ranked[:3]], axis=0)
    specs_kind = {n: s[0] for n, s in specs.items()} | {ensemble: 'proposed'}
    scales[ensemble] = tune_scales(yd, oof[ensemble])
    dev_scores[ensemble] = regulatory_metrics(yd, decide(oof[ensemble], scales[ensemble]), oof[ensemble])
    selected = min((n for n, k in specs_kind.items() if k == 'proposed'), key=lambda n: dev_scores[n]['cost_per_sample'])
    print('selected on development:', selected, flush=True)

    holdout_scores, predictions = {}, {}
    for name in specs_kind:
        predictions[name] = decide(test[name], scales[name])
        holdout_scores[name] = regulatory_metrics(yt, predictions[name], test[name])
        holdout_scores[name]['argmax'] = regulatory_metrics(yt, test[name].argmax(axis=1), test[name])
        holdout_scores[name]['cost_minus_prior_policy_95ci'] = day_bootstrap(
            yt, predictions[name], predictions['prior (constant policy)'], days[holdout])
    constant = {label: float(COST[yt, k].mean()) for k, label in enumerate(REGULATORY)}

    # Reference target: the four stored official CLASS values, argmax decisions.
    y6 = stored
    labels6 = list(range(CLASS_COUNT))
    classes6, oof6, test6 = run('stored_class', y6, reps, specs, development, holdout, groups, days, folds)
    stored_scores = {name: {'development': class_metrics(y6[development], classes6[oof6[name].argmax(axis=1)], labels6),
                            'holdout_2024': class_metrics(y6[holdout], classes6[test6[name].argmax(axis=1)], labels6)}
                     for name in specs}

    counts = {'regulatory': {y: {label: int((regulatory[idx] == k).sum()) for k, label in enumerate(REGULATORY)}
                             for y, idx in (('development', development), ('holdout_2024', holdout))},
              'stored_class': {y: {str(k): int((stored[idx] == k).sum()) for k in labels6}
                               for y, idx in (('development', development), ('holdout_2024', holdout))}}
    report = {
        'inputs': 'particle profiles (72 h x 50 levels) and depth mask only; MPN and CLASS used as labels',
        'cost_matrix (rows true A,B,C; columns predicted)': COST.tolist(),
        'validation': '2021-2023 development, 5-fold StratifiedGroupKFold by ISO week; 2024 scored once',
        'class_counts': counts, 'models': {n: k for n, k in specs_kind.items()},
        'selected_on_development': selected,
        'development_regulatory': dev_scores,
        'decision_scales (A, B, C)': {n: s.tolist() for n, s in scales.items()},
        'holdout_regulatory': holdout_scores,
        'holdout_constant_policies_cost': constant,
        'stored_class_argmax': stored_scores,
        'thesis_protocol_reference': 'data/outputs/thesis-review/protocol-replication.json',
        'provenance': run_provenance([r['_path'] for r in records]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)

    print(f"\n2024 holdout, regulatory classes {counts['regulatory']['holdout_2024']}")
    print('constant policies, cost/sample:', {k: round(v, 3) for k, v in constant.items()})
    head = f"{'model':58s} {'devcost':>7s} {'cost':>6s} {'unsafeR':>7s} {'C_R':>5s} {'prec':>5s} {'alert':>5s} " \
           f"{'balAcc':>6s} {'AUC':>5s}  95% CI cost-prior"
    print(head)
    for name in sorted(specs_kind, key=lambda n: holdout_scores[n]['cost_per_sample']):
        h = holdout_scores[name]
        fmt = lambda v: f'{v:.2f}' if v is not None else '  - '
        tag = ' <- selected' if name == selected else f' [{specs_kind[name]}]'
        print(f"{name[:58]:58s} {dev_scores[name]['cost_per_sample']:7.3f} {h['cost_per_sample']:6.3f} "
              f"{fmt(h['unsafe_recall (B or C flagged as B or C)']):>7s} {fmt(h['C_recall']):>5s} "
              f"{fmt(h['unsafe_alert_precision']):>5s} {fmt(h['alert_rate']):>5s} {fmt(h['balanced_accuracy']):>6s} "
              f"{fmt(h['unsafe_roc_auc']):>5s}  [{h['cost_minus_prior_policy_95ci'][0]:+.3f}, "
              f"{h['cost_minus_prior_policy_95ci'][1]:+.3f}]{tag}")
    print('\nstored CLASS (argmax): development / 2024 balanced accuracy and macro-F1')
    for name, s in stored_scores.items():
        print(f"  {name[:58]:58s} {s['development']['balanced_accuracy']:.3f} {s['development']['macro_f1']:.3f}"
              f" | {s['holdout_2024']['balanced_accuracy']:.3f} {s['holdout_2024']['macro_f1']:.3f}")
    print(json.dumps({'selected': selected, 'confusion_2024': holdout_scores[selected][
        'confusion_matrix (rows true A,B,C; columns predicted)']}))
    print(args.output.resolve())


if __name__ == '__main__':
    main()
