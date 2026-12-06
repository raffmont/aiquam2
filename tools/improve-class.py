#!/usr/bin/env python3
"""Select a conservative CLASS decision rule on historical out-of-fold predictions."""
import argparse
import hashlib
import importlib.util
from collections import Counter
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from mpn_model import (
    CLASS_COUNT,
    CLASS_PARTICLE_LAYOUT,
    FORMAT_VERSION,
    class_decision_scores,
    exposure_windows,
    features,
    load_profiles,
    metrics,
    run_provenance,
    write_json,
)
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location('train_mpn', Path(__file__).with_name('train-mpn.py'))
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

CONFIG = {'target': 'CLASS', 'task': 'classification', 'boundaries': [],
          'feature_layout': CLASS_PARTICLE_LAYOUT}
ZERO_FACTORS = (0., .125, .25, .5, .75, 1.)
HIGHER_FACTORS = (*ZERO_FACTORS, 1.5, 2., 3., 4.)


def candidates(all_classes=False):
    models = {
        'compact_logistic': ('exposure_windows', make_pipeline(
            SimpleImputer(keep_empty_features=True), StandardScaler(),
            LogisticRegression(C=.1, max_iter=1000))),
        'regularized_logistic': ('summary', make_pipeline(
            SimpleImputer(keep_empty_features=True), StandardScaler(),
            LogisticRegression(C=.01, max_iter=1000))),
        'compact_forest': ('exposure_windows', make_pipeline(
            SimpleImputer(keep_empty_features=True),
            ExtraTreesClassifier(n_estimators=250, min_samples_leaf=15, random_state=42, n_jobs=2))),
        'regularized_forest': ('summary', make_pipeline(
            SimpleImputer(keep_empty_features=True),
            ExtraTreesClassifier(n_estimators=250, min_samples_leaf=15, random_state=42, n_jobs=2))),
    }
    if all_classes:
        for representation in ('summary', 'exposure_windows'):
            models[f'weighted_logistic_{representation}'] = (representation, make_pipeline(
                SimpleImputer(keep_empty_features=True), StandardScaler(),
                LogisticRegression(C=.03, max_iter=1000, class_weight='balanced')))
            models[f'weighted_forest_{representation}'] = (representation, make_pipeline(
                SimpleImputer(keep_empty_features=True),
                ExtraTreesClassifier(n_estimators=250, min_samples_leaf=8,
                                     class_weight='balanced', random_state=42, n_jobs=2)))
    return models


def fit_candidates(inputs, y, train, duplicate_keys, all_classes=False):
    frequency = Counter(duplicate_keys[i] for i in train)
    weights = np.array([frequency[duplicate_keys[i]] ** -.5 for i in train])
    weights /= weights.mean()
    fitted = candidates(all_classes)
    for representation, model in fitted.values():
        last_step = model.steps[-1][0]
        model.fit(inputs[representation][train], y[train], **{f'{last_step}__sample_weight': weights})
    return fitted


def scores(fitted, inputs, test):
    predictions = {}
    for name, (representation, model) in fitted.items():
        aligned = np.zeros((len(test), CLASS_COUNT))
        aligned[:, model.classes_] = model.predict_proba(inputs[representation][test])
        predictions[name] = aligned
    predictions['vote'] = np.mean(list(predictions.values()), axis=0)
    return predictions


def search(folds, margin, max_override_rate):
    """Prefer higher macro-F1 while limiting departures from the common class."""
    majority_accuracy = [float(np.mean(truth == prior.argmax(axis=1))) for truth, prior, _ in folds]
    best = None
    evaluated = 0
    for name, strength_zero, strength_higher in product(folds[0][2], ZERO_FACTORS, HIGHER_FACTORS):
        weights = [strength_zero, 1., *([strength_higher] * 4)]
        fold_results = []
        for (truth, _, candidates_by_name), reference in zip(folds, majority_accuracy, strict=True):
            labels = class_decision_scores(candidates_by_name[name], weights).argmax(axis=1)
            confusion = np.bincount(CLASS_COUNT * truth + labels, minlength=CLASS_COUNT ** 2).reshape(CLASS_COUNT, CLASS_COUNT)
            support = confusion.sum(axis=1)
            accuracy = confusion.trace() / len(truth)
            if accuracy < reference - margin or np.mean(labels != 1) > max_override_rate:
                break
            denominator = support + confusion.sum(axis=0)
            present = support > 0
            macro_f1 = np.mean(2 * confusion.diagonal()[present] / denominator[present])
            fold_results.append((float(macro_f1), float(accuracy)))
        else:
            evaluated += 1
            mean_f1, mean_accuracy = np.mean(fold_results, axis=0)
            key = (mean_f1, mean_accuracy, -abs(1. - strength_zero), -abs(1. - strength_higher))
            if best is None or key > best[0]:
                best = (key, name, weights, fold_results)
    _, name, weights, fold_results = best
    return {'candidate': name, 'class_score_weights': weights, 'fold_scores': fold_results,
            'eligible_rules': evaluated, 'accuracy_margin': margin, 'max_override_rate': max_override_rate}


def search_all_classes(folds):
    """Compare pooled and event-period robust equal-class objectives."""
    truth = np.concatenate([labels for labels, _, _ in folds])
    seen = np.concatenate([prior[np.arange(len(labels)), labels] > 0 for labels, prior, _ in folds])
    # Keep errors on unseen labels in precision denominators. Only classes
    # known during at least one of their validation events enter selection.
    eligible = np.unique(truth[seen])
    support = np.bincount(truth, minlength=CLASS_COUNT)[eligible]
    sizes = [len(labels) for labels, _, _ in folds]
    slices = np.split(np.arange(len(truth)), np.cumsum(sizes)[:-1])
    best = {}
    for name in folds[0][2]:
        scores_by_class = np.concatenate([predictions[name] for _, _, predictions in folds])
        # The majority class (A) keeps weight 1 as the reference scale.
        options = [(.25, .5, 1., 2., 4.) if cls in eligible and cls != 0 else (1.,)
                   for cls in range(CLASS_COUNT)]
        for weights in product(*options):
            labels = class_decision_scores(scores_by_class, weights).argmax(axis=1)
            cm = np.bincount(CLASS_COUNT * truth + labels, minlength=CLASS_COUNT ** 2).reshape(CLASS_COUNT, CLASS_COUNT)
            tp = cm.diagonal()[eligible]
            recall = float(np.mean(tp / support))
            f1 = float(np.mean(2 * tp / (support + cm.sum(axis=0)[eligible])))
            # Give each class equal weight and use its weakest observed period.
            # The floor keeps one zero-recall class from tying all candidates.
            period_recall = np.ones((len(slices), len(eligible)))
            for fold_index, indices in enumerate(slices):
                fold_support = np.bincount(truth[indices], minlength=CLASS_COUNT)[eligible]
                matched = truth[indices][labels[indices] == truth[indices]]
                fold_tp = np.bincount(matched, minlength=CLASS_COUNT)[eligible]
                np.divide(fold_tp, fold_support, out=period_recall[fold_index], where=fold_support > 0)
            worst_by_class = period_recall.min(axis=0)
            robustness = float(np.exp(np.log(worst_by_class + .02).mean()) - .02)
            coverage = float(np.exp(np.log(tp / support + .02).mean()) - .02)
            distance = sum(abs(np.log2(weights)))
            for objective, key in [('balanced_accuracy', (recall, f1, -distance)),
                                   ('macro_f1', (f1, recall, -distance)),
                                   ('class_coverage', (coverage, f1, -distance)),
                                   ('period_robust_coverage', (robustness, f1, -distance))]:
                if objective not in best or key > best[objective][0]:
                    best[objective] = (key, {
                        'candidate': name, 'class_score_weights': list(weights), 'objective': objective,
                        'development_balanced_accuracy': recall, 'development_macro_f1': f1,
                        'selection_classes': eligible.tolist(),
                        'development_period_robust_coverage': robustness,
                        'development_class_coverage': coverage,
                    })
    return {name: policy for name, (_, policy) in best.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--all-classes', action='store_true',
                        help='Compare equal-class recall, macro-F1 and class-coverage rules')
    args = parser.parse_args()
    if args.output_dir is None:
        run = 'all-classes' if args.all_classes else 'conservative'
        args.output_dir = Path('data/outputs/class-validation') / run
    records = load_profiles(args.dataset, labelled='CLASS')
    y = np.array([record['CLASS'] for record in records])
    summary, temporal = features(records, particles_only=True)
    inputs = {'summary': summary, 'exposure_windows': exposure_windows(summary, temporal)}
    # Downweight exact repeated inputs within an event. Dates are used only for training weights.
    duplicate_keys = [(int(record['_time'] // 86400), hashlib.sha256(profile.tobytes()).digest())
                      for record, profile in zip(records, temporal, strict=True)]
    train, test, splits = trainer.split_indices(records, .2, 3, 'temporal', 72, 42)
    dev = []
    for fit, valid in splits:
        models = fit_candidates(inputs, y, fit, duplicate_keys, args.all_classes)
        prior = trainer.baseline(y[fit], len(valid), CONFIG)
        dev.append((y[valid], prior, scores(models, inputs, valid)))
    if args.all_classes:
        alternatives = search_all_classes(dev)
        policy = alternatives['period_robust_coverage']
    else:
        alternatives = {}
        policy = search(dev, margin=.05, max_override_rate=.10)
    print(f'Development choice: {policy}', flush=True)

    models = fit_candidates(inputs, y, train, duplicate_keys, args.all_classes)
    outputs = scores(models, inputs, test)
    outputs['baseline'] = trainer.baseline(y[train], len(test), CONFIG)
    selected = policy['candidate']
    outputs['selected'] = class_decision_scores(outputs[selected], policy['class_score_weights'])
    for objective, rule in alternatives.items():
        outputs[f'{objective}_rule'] = class_decision_scores(
            outputs[rule['candidate']], rule['class_score_weights'])
    report = {
        'target': 'CLASS', 'feature_layout': CLASS_PARTICLE_LAYOUT, 'policy': policy,
        'alternative_policies': alternatives,
        'samples_by_class': np.bincount(y, minlength=CLASS_COUNT).tolist(),
        'sampling_days_by_class': [len({records[i]['DATE_TIME'][:10] for i in np.flatnonzero(y == label)})
                                   for label in range(CLASS_COUNT)],
        'development_baseline': [metrics(truth, {'baseline': prior}, CONFIG)['baseline']
                                 for truth, prior, _ in dev],
        'development_selected': [metrics(truth, {'selected': class_decision_scores(
            predictions[selected], policy['class_score_weights'])}, CONFIG)['selected']
                                 for truth, _, predictions in dev],
        'holdout': metrics(y[test], outputs, CONFIG),
        'holdout_files': [records[i]['_path'] for i in test],
    }
    for name, values in outputs.items():
        # Elevated contamination: official class B or worse (MPN > 230).
        report['holdout'][name]['ap_class_ge_1'] = float(average_precision_score(
            y[test] >= 1, values[:, 1:].sum(axis=1)))

    final = fit_candidates(inputs, y, np.arange(len(y)), duplicate_keys, args.all_classes)
    experts = final.items() if selected == 'vote' else ((selected, final[selected]),)
    # Store only experts used by the selected rule. Keep the same prediction entry point.
    model = {'format_version': FORMAT_VERSION, 'config': {**CONFIG,
             'class_score_weights': policy['class_score_weights']},
             'experts': [(name, rep, fitted) for name, (rep, fitted) in experts],
             'imputer': None}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / 'model.joblib')
    if args.all_classes:
        for name in ('weighted_forest_exposure_windows', 'weighted_logistic_exposure_windows'):
            representation, fitted = final[name]
            comparator = {**model, 'config': CONFIG.copy(),
                          'experts': [(name, representation, fitted)]}
            joblib.dump(comparator, args.output_dir / f'{name}.joblib')
    report['provenance'] = run_provenance([r['_path'] for r in records])
    write_json(args.output_dir / 'report.json', report)
    print(report['holdout']['selected'], flush=True)


if __name__ == '__main__':
    main()
