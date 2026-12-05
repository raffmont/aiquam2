#!/usr/bin/env python3
"""Predict whether a mussel sample exceeds 230 E. coli MPN/100 g (class A limit).

The binary target is the decision that matters for harvesting and is unaffected
by the 2023 change in how results below detection were reported (<18 and 67
are both compliant). Predictors are grouped and all known before sampling:

  history   the same area's earlier laboratory results (at least 2 days before)
  season    day-of-year harmonics
  weather   WRF rain and runoff over nearby land, sea-surface temperature
  particles WaComM exposure: mean particles over the last 6/12/24/48/71 hours

Every feature set is fitted with logistic regression and gradient boosting on
the same three expanding, purged development folds as the other benchmarks.
The configuration with the best mean development average precision (AP) is
selected before the untouched 2024 holdout is scored; other rows on the holdout
are ablations. The alert threshold maximizes F1 on pooled development
predictions. The thesis model's operational aiq3 class is scored as a comparator.
"""
import argparse
import importlib.util
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from mpn_model import features, load_profiles, run_provenance, write_json
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location('train_mpn', Path(__file__).with_name('train-mpn.py'))
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

LIMIT = 230.0
SEED = 42
LAG_DAYS = 2
PRIOR_STRENGTH = 5.0


def history_features(records):
    """Earlier results at the same area, using only samples at least LAG_DAYS before."""
    times = np.array([r['_time'] for r in records])
    areas = np.array([str(r.get('AREA_ID')) for r in records])
    exceed = np.array([r['MPN'] > LIMIT for r in records], dtype=float)
    log_mpn = np.log10(np.maximum([r['MPN'] for r in records], 18.0))
    rows = []
    for i in range(len(records)):
        cutoff = times[i] - LAG_DAYS * 86400
        earlier = times < cutoff
        global_rate = exceed[earlier].mean() if earlier.any() else np.nan
        same = earlier & (areas == areas[i])
        if same.any():
            last = np.flatnonzero(same)[np.argmax(times[same])]
            last_day = times[last] // 86400
            last_samples = same & (times // 86400 == last_day)
            n, k = same.sum(), exceed[same].sum()
            shrunk = (k + PRIOR_STRENGTH * global_rate) / (n + PRIOR_STRENGTH)
            rows.append([shrunk, exceed[last_samples].max(), log_mpn[last_samples].max(),
                         math.log1p((times[i] - times[last]) / 86400), math.log1p(n)])
        else:
            rows.append([global_rate, np.nan, np.nan, np.nan, 0.0])
    names = ['area_exceed_rate', 'last_exceeded', 'last_log10_mpn', 'log_days_since_last', 'log_previous_samples']
    return np.array(rows, dtype=float), names


def season_features(records):
    day = np.array([(r['_time'] / 86400) % 365.25 for r in records]) * 2 * math.pi / 365.25
    return np.column_stack([np.sin(day), np.cos(day)]), ['season_sin', 'season_cos']


def weather_features(records, drivers):
    keys = ['rain_24h_10km', 'rain_72h_10km', 'rain_168h_10km', 'rain_24h_25km', 'rain_72h_25km',
            'rain_168h_25km', 'runoff_24h_10km', 'runoff_72h_10km']
    rows = []
    for r in records:
        d = drivers.get((r['ID'], r['DATE_TIME']), {})
        rows.append([math.log1p(d[k]) if d.get(k) is not None else np.nan for k in keys]
                    + [d['sst_c'] if d.get('sst_c') is not None else np.nan])
    return np.array(rows, dtype=float), [f'log1p_{k}' for k in keys] + ['sst_c']


def particle_features(records):
    _, temporal = features(records, particles_only=True)
    counts, observed = np.expm1(temporal[:, :50]), temporal[:, 50:100]
    totals = counts.sum(axis=1)
    known = observed.any(axis=1)
    rows = []
    for hours in (6, 12, 24, 48, 71):
        n = known[:, -hours:].sum(axis=1)
        mean = np.divide(totals[:, -hours:].sum(axis=1), n, out=np.full(len(records), np.nan), where=n > 0)
        rows.append(np.log1p(mean))
    return np.column_stack(rows), [f'log1p_mean_particles_{h}h' for h in (6, 12, 24, 48, 71)]


def models():
    impute = lambda: SimpleImputer(strategy='median', keep_empty_features=True)
    return {
        'logistic': lambda: make_pipeline(impute(), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
        'boosting': lambda: make_pipeline(impute(), HistGradientBoostingClassifier(
            max_depth=3, max_iter=150, learning_rate=0.05, l2_regularization=1.0, min_samples_leaf=20,
            random_state=SEED)),
    }


def scores(y, p, prior):
    return {'average_precision': float(average_precision_score(y, p)),
            'roc_auc': float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
            'brier_skill': float(1 - brier_score_loss(y, p) / brier_score_loss(y, np.full(len(y), prior))),
            'prevalence': float(y.mean()), 'n': len(y)}


def best_threshold(y, p):
    best = (-1.0, 0.5)
    for threshold in np.unique(p):
        alert = p >= threshold
        tp = (alert & y).sum()
        f1 = 2 * tp / (alert.sum() + y.sum()) if alert.sum() + y.sum() else 0
        if f1 > best[0] or (f1 == best[0] and threshold > best[1]):
            best = (f1, float(threshold))
    return best[1]


def alerts(y, p, threshold):
    alert = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, alert, labels=[False, True]).ravel()
    return {'threshold': threshold, 'confusion_matrix [[TN, FP], [FN, TP]]': [[int(tn), int(fp)], [int(fn), int(tp)]],
            'precision': float(tp / (tp + fp)) if tp + fp else None, 'recall': float(tp / (tp + fn)) if tp + fn else None}


def day_bootstrap(y, p_model, p_ref, days, repeats=2000):
    rng = np.random.default_rng(SEED)
    unique = np.unique(days)
    index = {d: np.flatnonzero(days == d) for d in unique}
    diffs = []
    for _ in range(repeats):
        rows = np.concatenate([index[d] for d in rng.choice(unique, len(unique))])
        if 0 < y[rows].sum() < len(rows):
            diffs.append(average_precision_score(y[rows], p_model[rows]) - average_precision_score(y[rows], p_ref[rows]))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--drivers', type=Path, default=Path('data/outputs/drivers-2021-2024/drivers.json'))
    parser.add_argument('--output', type=Path, default=Path('data/outputs/exceedance/report.json'))
    args = parser.parse_args()
    warnings.filterwarnings('ignore', category=RuntimeWarning)

    records = load_profiles(args.dataset, labelled=True, particles_only=True)
    drivers = {(d['ID'], d['DATE_TIME']): d for d in json.loads(args.drivers.read_text())['records']}
    y = np.array([r['MPN'] > LIMIT for r in records])
    days = np.array([int(r['_time'] // 86400) for r in records])
    groups = {}
    for name, (values, names) in {'history': history_features(records), 'season': season_features(records),
                                  'weather': weather_features(records, drivers),
                                  'particles': particle_features(records)}.items():
        groups[name] = (values, names)
    feature_sets = {
        'history': ['history'], 'season': ['season'], 'weather': ['weather'], 'particles': ['particles'],
        'history+season': ['history', 'season'],
        'history+season+weather': ['history', 'season', 'weather'],
        'weather+particles': ['weather', 'particles'],
        'all': ['history', 'season', 'weather', 'particles'],
    }
    train, test, folds = trainer.split_indices(records, .2, 3, 'temporal', 72, SEED)

    development = defaultdict(list)
    oof = defaultdict(lambda: np.full(len(y), np.nan))
    for fit, valid in folds:
        prior = y[fit].mean()
        development['prior'].append(average_precision_score(y[valid], np.full(len(valid), prior)))
        oof['prior'][valid] = prior
        for set_name, members in feature_sets.items():
            x = np.column_stack([groups[g][0] for g in members])
            for model_name, make in models().items():
                p = make().fit(x[fit], y[fit]).predict_proba(x[valid])[:, 1]
                development[f'{set_name} | {model_name}'].append(average_precision_score(y[valid], p))
                oof[f'{set_name} | {model_name}'][valid] = p
    mean_dev = {k: float(np.mean(v)) for k, v in development.items()}
    selected = max((k for k in mean_dev if k != 'prior'), key=mean_dev.get)
    print('development mean AP:', json.dumps(dict(sorted(mean_dev.items(), key=lambda kv: -kv[1])), indent=1))
    print('selected on development:', selected, flush=True)

    validated = np.concatenate([valid for _, valid in folds])
    prior = y[train].mean()
    holdout, predictions = {}, {'prior': np.full(len(test), prior)}
    holdout['prior'] = scores(y[test], predictions['prior'], prior)
    for set_name, members in feature_sets.items():
        x = np.column_stack([groups[g][0] for g in members])
        for model_name, make in models().items():
            key = f'{set_name} | {model_name}'
            model = make().fit(x[train], y[train])
            p = model.predict_proba(x[test])[:, 1]
            predictions[key] = p
            holdout[key] = scores(y[test], p, prior)
            holdout[key]['alerts'] = alerts(y[test], p, best_threshold(y[validated], oof[key][validated]))
            if model_name == 'logistic':
                coef = model[-1].coef_[0]
                names = [n for g in members for n in groups[g][1]]
                holdout[key]['standardized_coefficients'] = dict(zip(names, map(float, coef), strict=True))
    holdout[selected]['ap_minus_prior_95ci_by_sampling_day'] = day_bootstrap(
        y[test], predictions[selected], predictions['prior'], days[test])

    # Operational thesis model (aiq3): classes >= 2 mean > 230 MPN in the thesis scheme.
    aiq3 = np.array([drivers.get((r['ID'], r['DATE_TIME']), {}).get('aiq3_class') for r in records], dtype=object)
    comparator = {}
    for label, rows in (('2022-2023 (thesis training period)', np.flatnonzero(
            [r['DATE_TIME'][:4] in ('2022', '2023') for r in records])), ('2024 holdout', test)):
        have = rows[[aiq3[i] is not None for i in rows]]
        if len(have):
            cls = np.array([aiq3[i] for i in have], dtype=float)
            comparator[label] = {'n_with_prediction': len(have), 'n_rows': len(rows),
                                 'class_counts': {str(int(c)): int((cls == c).sum()) for c in np.unique(cls)},
                                 **alerts(y[have], cls, 2.0),
                                 'average_precision_of_class_as_score': float(average_precision_score(y[have], cls))
                                 if 0 < y[have].sum() < len(have) else None,
                                 'prevalence': float(y[have].mean())}

    coverage = {name: float(np.isfinite(values).all(axis=1).mean()) for name, (values, _) in groups.items()}
    report = {'target': f'MPN > {LIMIT:g} E. coli/100 g', 'samples': len(y), 'train_n': len(train),
              'holdout_n': len(test), 'holdout_prevalence': float(y[test].mean()),
              'feature_groups': {k: v[1] for k, v in groups.items()}, 'complete_feature_rows': coverage,
              'development_mean_ap': mean_dev, 'selected_on_development': selected,
              'holdout': holdout, 'operational_aiq3': comparator,
              'provenance': run_provenance([r['_path'] for r in records] + [args.drivers])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(f"\nholdout prevalence {y[test].mean():.3f} (n={len(test)})")
    for key, value in sorted(holdout.items(), key=lambda kv: -kv[1]['average_precision']):
        mark = ' <- selected' if key == selected else ''
        print(f"  {key:36s} AP {value['average_precision']:.3f}  AUC {value['roc_auc'] or 0:.3f}  "
              f"Brier skill {value['brier_skill']:+.3f}{mark}")
    print('selected 95% CI of AP - prior:', holdout[selected]['ap_minus_prior_95ci_by_sampling_day'])
    print('selected alerts:', holdout[selected]['alerts'])
    print('operational aiq3:', json.dumps(comparator, indent=1))
    print(args.output.resolve())


if __name__ == '__main__':
    main()
