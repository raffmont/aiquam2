#!/usr/bin/env python3
"""Clean-room analysis of the homogenized 2021-2024 dataset.

Written from the documented file format only (README: 51 depth rows 0-50 m,
72 hourly columns newest first including the sampling hour, a binary depth
mask, MPN and CLASS labels). It imports no project module and does not reuse
earlier features, models or conclusions. Questions, features and tests were
fixed before looking at the results:

  Q1 integrity   Does every file satisfy the format and the labelling rules?
  Q2 labels      How are the legal classes distributed over years and areas,
                 and how would each area be classified under Reg. (EU) 2019/627?
  Q3 replicates  How often do samples taken at the same time and area agree?
                 This is the ceiling for any predictor of a per-sample class.
  Q4 exposure    Do eight pre-specified exposure features differ between safe
                 (A) and unsafe (B or worse) samples, overall and per year?
                 Mann-Whitney U with Benjamini-Hochberg correction.
  Q5 prediction  Can a simple regularized model rank unsafe samples above safe
                 ones better than chance? Grouped-by-week CV and leave-one-year-out,
                 compared with a label-permutation null distribution.

E1 is exploratory and was added after the results of Q2 were seen.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LIMITS = (230.0, 4600.0, 46000.0)
NAMES = ('A', 'B', 'C', 'prohibited')
SEED = 20261206
FEATURES = {
    'column_mean_72h': 'log1p mean water-column particles per hour, 72 h',
    'column_mean_24h': 'log1p mean water-column particles per hour, last 24 h',
    'column_max_72h': 'log1p maximum hourly water-column particles, 72 h',
    'hours_with_particles': 'fraction of observed hours with any particle, 72 h',
    'rope_layer_mean_72h': 'log1p mean particles in 0-10 m per hour, 72 h',
    'rope_layer_mean_24h': 'log1p mean particles in 0-10 m per hour, last 24 h',
    'hours_since_particles': 'hours from sampling back to the last hour with particles (72 if none)',
    'water_levels': 'number of 1 m levels in the water column (mask sum)',
}


def legal_class(mpn):
    return sum(mpn > limit for limit in LIMITS)


def load(directory):
    rows = []
    for path in sorted(Path(directory).glob('*.json')):
        record = json.loads(path.read_text())
        if 'particles' in record:
            record['_file'] = path.name
            rows.append(record)
    return rows


def integrity(records):
    issues = Counter()
    for r in records:
        p = np.array(r['particles'], dtype=float)  # None -> nan
        m = np.array(r['mask'])
        if p.shape != (51, 72):
            issues['shape not 51x72'] += 1
            continue
        if m.shape != (51,) or not np.isin(m, (0, 1)).all():
            issues['mask not binary per level'] += 1
        if np.isfinite(p[m == 0]).any():
            issues['value below the seabed (mask 0)'] += 1
        if (p[np.isfinite(p)] < 0).any():
            issues['negative particles'] += 1
        if not np.isfinite(p).any():
            issues['no observed value'] += 1
        totals = np.array(r['particle_totals']['depth_range'], dtype=float)
        observed = np.isfinite(p).any(axis=0)
        if not np.allclose(np.nansum(p, axis=0)[observed], totals[observed], rtol=1e-9, atol=1e-6):
            issues['levels do not sum to depth_range total'] += 1
        if not (isinstance(r['MPN'], (int, float)) and r['MPN'] > 0):
            issues['MPN not positive'] += 1
        if r['MPN'] == 18:
            issues['MPN 18 left after homogenization'] += 1
        if r['CLASS'] != legal_class(r['MPN']):
            issues['CLASS differs from legal rule'] += 1
        if datetime.fromisoformat(r['DATE_TIME']).tzinfo is None:
            issues['DATE_TIME without timezone'] += 1
    keys = Counter((r['ID'], r['DATE_TIME']) for r in records)
    issues['duplicate ID and time'] = sum(v - 1 for v in keys.values() if v > 1)
    return {k: v for k, v in issues.items()} or {'none': 0}


def area_classification(mpns):
    """Reg. (EU) 2019/627 Art. 53-55 applied to one area's results in one year."""
    mpns = np.asarray(mpns)
    if (mpns <= 230).mean() >= .8 and (mpns <= 700).all():
        return 'A'
    if (mpns <= 4600).mean() >= .9 and (mpns <= 46000).all():
        return 'B'
    if (mpns <= 46000).all():
        return 'C'
    return 'not classifiable'


def exposure(records):
    out = []
    for r in records:
        p = np.array(r['particles'], dtype=float)
        m = np.array(r['mask'], dtype=bool)
        p[~m] = np.nan
        observed = np.isfinite(p).any(axis=0)  # per hour, newest first
        column = np.where(observed, np.nansum(p, axis=0), np.nan)
        rope = np.where(np.isfinite(p[:11]).any(axis=0), np.nansum(p[:11], axis=0), np.nan)
        hits = np.flatnonzero(np.nan_to_num(column) > 0)
        out.append([
            math.log1p(np.nanmean(column)), math.log1p(np.nanmean(column[:24])), math.log1p(np.nanmax(column)),
            float(np.nanmean(column > 0)), math.log1p(np.nanmean(rope)), math.log1p(np.nanmean(rope[:24])),
            float(hits[0]) if len(hits) else 72.0, float(m.sum()),
        ])
    return np.array(out)


def benjamini_hochberg(p):
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def cv_scores(x, y, groups, splits):
    """Out-of-fold probabilities from a fixed, strongly regularized logistic regression."""
    proba = np.full(len(y), np.nan)
    for train, test in splits(groups):
        if 0 < y[train].sum() < len(train):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000))
            proba[test] = model.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return proba


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024-homogenized/data'))
    parser.add_argument('--output', type=Path, default=Path('data/outputs/cleanroom/report.json'))
    parser.add_argument('--permutations', type=int, default=500)
    args = parser.parse_args()
    records = load(args.dataset)
    rng = np.random.default_rng(SEED)
    year = np.array([r['DATE_TIME'][:4] for r in records])
    years = sorted(set(year))
    mpn = np.array([float(r['MPN']) for r in records])
    cls = np.array([legal_class(v) for v in mpn])
    unsafe = cls >= 1
    report = {'dataset': str(args.dataset), 'samples': len(records)}

    # Q1
    report['Q1_integrity_issues'] = integrity(records)

    # Q2
    by_year = {y: {NAMES[k]: int((cls[year == y] == k).sum()) for k in range(4)} for y in years}
    tolerance = {'A tolerance 230-700': int(((mpn > 230) & (mpn <= 700)).sum()),
                 'B tolerance 4600-46000': int(((mpn > 4600) & (mpn <= 46000)).sum())}
    values = Counter(mpn.tolist())
    per_area = defaultdict(list)
    for r, v in zip(records, mpn, strict=True):
        per_area[(str(r['AREA_ID']), r['DATE_TIME'][:4])].append(v)
    areas = {}
    for (area, y), v in sorted(per_area.items()):
        areas.setdefault(area, {})[y] = {'n': len(v), 'class': area_classification(v) if len(v) >= 6 else 'too few (<6)',
                                         'unsafe_fraction': round(float(np.mean(np.array(v) > 230)), 3)}
    status = Counter(e['class'] for a in areas.values() for e in a.values())
    month = Counter((r['DATE_TIME'][5:7], bool(u)) for r, u in zip(records, unsafe, strict=True))
    report['Q2_labels'] = {
        'legal_class_counts': {NAMES[k]: int((cls == k).sum()) for k in range(4)}, 'by_year': by_year,
        'tolerance_bands': tolerance, 'most_common_mpn': [[v, n] for v, n in values.most_common(8)],
        'distinct_mpn_values': len(values),
        'unsafe_fraction_by_month': {m: round(month[(m, True)] / (month[(m, True)] + month[(m, False)]), 3)
                                     for m in sorted({k[0] for k in month})},
        'area_year_classification_counts': dict(status), 'areas': areas,
    }

    # Q3: replicates = same sampling hour and area
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[(r['DATE_TIME'], str(r['AREA_ID']))].append(i)
    multi = [g for g in groups.values() if len(g) > 1]
    pairs_same = pairs = 0
    for g in multi:
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                pairs += 1
                pairs_same += unsafe[g[a]] == unsafe[g[b]]
    p_unsafe = unsafe.mean()
    chance = p_unsafe ** 2 + (1 - p_unsafe) ** 2
    observed_agreement = pairs_same / pairs if pairs else float('nan')
    identical = defaultdict(list)
    for i, r in enumerate(records):
        identical[json.dumps(r['particles'])].append(i)
    conflict = [g for g in identical.values() if len(g) > 1 and len(set(unsafe[g])) > 1]
    report['Q3_replicates'] = {
        'groups_same_hour_and_area': len(multi), 'samples_in_groups': int(sum(map(len, multi))),
        'pairs': pairs, 'safe_unsafe_agreement': observed_agreement, 'agreement_expected_by_chance': chance,
        'kappa': (observed_agreement - chance) / (1 - chance) if pairs else None,
        'groups_all_same_legal_class': int(sum(len(set(cls[g])) == 1 for g in multi)),
        'identical_profiles_with_conflicting_safe_unsafe': len(conflict),
        'samples_in_conflicting_identical_profiles': int(sum(map(len, conflict))),
    }

    # Q4
    x = exposure(records)
    tests = {}
    pvalues = []
    for j, name in enumerate(FEATURES):
        row = {}
        for label, sel in [('all', np.ones(len(records), bool))] + [(y, year == y) for y in years]:
            a, b = x[sel & unsafe, j], x[sel & ~unsafe, j]
            u = mannwhitneyu(a, b, alternative='two-sided')
            row[label] = {'auc': float(u.statistic / (len(a) * len(b))), 'p': float(u.pvalue),
                          'median_unsafe': float(np.median(a)), 'median_safe': float(np.median(b))}
            pvalues.append(u.pvalue)
        tests[name] = row
    adjusted = iter(benjamini_hochberg(pvalues))
    for row in tests.values():
        for entry in row.values():
            entry['p_bh'] = float(next(adjusted))
    report['Q4_exposure'] = {'features': FEATURES, 'unsafe_vs_safe': tests}

    # Q5
    week = np.array([f'{d.isocalendar().year}-{d.isocalendar().week:02d}' for d in
                     (datetime.fromisoformat(r['DATE_TIME']).astimezone(UTC) for r in records)])
    weekly = lambda g: GroupKFold(n_splits=5).split(x, unsafe, g)
    yearly = lambda g: ((np.flatnonzero(year != y), np.flatnonzero(year == y)) for y in years)
    results = {}
    for scheme, splits in (('grouped_by_week_5fold', weekly), ('leave_one_year_out', yearly)):
        proba = cv_scores(x, unsafe, week, splits)
        auc = roc_auc_score(unsafe, proba)
        null = []
        for _ in range(args.permutations):
            shuffled = rng.permutation(unsafe)
            null.append(roc_auc_score(shuffled, cv_scores(x, shuffled, week, splits)))
        null = np.array(null)
        results[scheme] = {'auc': float(auc), 'average_precision': float(average_precision_score(unsafe, proba)),
                           'prevalence': float(unsafe.mean()),
                           'permutation_null_auc_95': [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
                           'permutation_p': float((1 + (null >= auc).sum()) / (1 + len(null)))}
        if scheme == 'leave_one_year_out':
            results[scheme]['auc_by_test_year'] = {y: float(roc_auc_score(unsafe[year == y], proba[year == y]))
                                                   for y in years}
    report['Q5_prediction'] = results

    # E1 (exploratory, added after Q2 showed persistent area classes): does an area's
    # unsafe fraction in earlier calendar years rank this year's samples? Shrunk with
    # 5 pseudo-samples at the earlier-years overall rate.
    area = np.array([str(r['AREA_ID']) for r in records])
    numeric_year = year.astype(int)
    e1 = {}
    for y in sorted(set(numeric_year))[1:]:
        rows = np.flatnonzero(numeric_year == y)
        earlier = numeric_year < y
        overall = unsafe[earlier].mean()
        score = [(unsafe[earlier & (area == area[i])].sum() + 5 * overall) / ((earlier & (area == area[i])).sum() + 5)
                 for i in rows]
        e1[str(y)] = float(roc_auc_score(unsafe[rows], score))
    report['E1_exploratory_area_history_auc'] = e1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'Q2_labels'} | {
        'Q2_labels': {k: v for k, v in report['Q2_labels'].items() if k != 'areas'}}, indent=1))


if __name__ == '__main__':
    main()
