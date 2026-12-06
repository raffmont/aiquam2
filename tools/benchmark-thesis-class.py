#!/usr/bin/env python3
"""Evaluate thesis-inspired CLASS models while keeping chronological folds intact."""
import argparse
import importlib.util
from pathlib import Path

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from mpn_model import (
    CLASS_COUNT,
    CLASS_PARTICLE_LAYOUT,
    FORMAT_VERSION,
    features,
    hard_class_vote,
    load_profiles,
    metrics,
    run_provenance,
    write_json,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from thesis_class import CompactCNN, ParticleProjection, SamplingDayKNN

spec = importlib.util.spec_from_file_location('train_mpn', Path(__file__).with_name('train-mpn.py'))
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

CONFIG = {'target': 'CLASS', 'task': 'classification', 'boundaries': [],
          'feature_layout': CLASS_PARTICLE_LAYOUT}
VOTE_MEMBERS = ('column_knn', 'trend_residual', 'cnn_focal')
PREDICTORS = (*VOTE_MEMBERS, 'column_day_knn', 'exposure_knn', 'exposure_knn_smote',
              'cnn_cross_entropy', 'majority_vote')


def fit_smote(x, y, days):
    projection = ParticleProjection('exposure_windows')
    scaler = StandardScaler()
    scaled = scaler.fit_transform(projection.transform(x))
    labels, counts = np.unique(y, return_counts=True)
    desired = np.ceil(np.sqrt(counts * counts.max())).astype(int)
    eligible = np.array([len(np.unique(days[y == label])) >= 3 for label in labels]) & (desired > counts)
    strategy = dict(zip(labels[eligible], desired[eligible], strict=True))
    if strategy:
        scaled, y = SMOTE(sampling_strategy=strategy, random_state=42,
                          k_neighbors=min(5, int(counts[eligible].min()) - 1)).fit_resample(scaled, y)
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(scaled, y)
    return make_pipeline(projection, scaler, model)


def fit_models(x, y, days, names=None):
    models = {
        'column_knn': make_pipeline(ParticleProjection('water_column'), StandardScaler(),
                                    KNeighborsClassifier(n_neighbors=5)),
        'column_day_knn': make_pipeline(ParticleProjection('water_column'), StandardScaler(), SamplingDayKNN()),
        'coverage_knn': make_pipeline(ParticleProjection('column_coverage'), StandardScaler(),
                                      KNeighborsClassifier(n_neighbors=5)),
        'exposure_knn': make_pipeline(ParticleProjection('exposure_windows'), StandardScaler(),
                                      KNeighborsClassifier(n_neighbors=5)),
        'trend_residual': make_pipeline(ParticleProjection('trend_residual'), StandardScaler(),
                                        LogisticRegression(C=.01, max_iter=1000)),
        'mask_only': make_pipeline(ParticleProjection('mask_only'), StandardScaler(),
                                   LogisticRegression(C=.01, max_iter=1000)),
        'cnn_focal': make_pipeline(ParticleProjection('cnn'), CompactCNN(gamma=1.5)),
        'cnn_cross_entropy': make_pipeline(ParticleProjection('cnn'), CompactCNN(gamma=0)),
    }
    selected = (*models, 'exposure_knn_smote') if names is None else names
    fitted = {}
    for name in selected:
        if name == 'exposure_knn_smote':
            fitted[name] = fit_smote(x, y, days)
        else:
            params = {'samplingdayknn__days': days} if name == 'column_day_knn' else {}
            fitted[name] = models[name].fit(x, y, **params)
    return fitted


def evaluate(x, y, days, fit, test):
    models = fit_models(x[fit], y[fit], days[fit])
    scores = {'baseline': trainer.baseline(y[fit], len(test), CONFIG)}
    for name, model in models.items():
        aligned = np.zeros((len(test), CLASS_COUNT))
        aligned[:, model.classes_] = model.predict_proba(x[test])
        scores[name] = aligned
    scores['majority_vote'] = hard_class_vote([scores[name] for name in VOTE_MEMBERS])
    return metrics(y[test], scores, CONFIG)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/outputs/dataset-2021-2024/data'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/outputs/class-validation/thesis'))
    args = parser.parse_args()
    records = load_profiles(args.dataset, labelled='CLASS')
    y = np.array([r['CLASS'] for r in records])
    days = np.array([int(r['_time'] // 86400) for r in records])
    _, temporal = features(records, particles_only=True)
    train, holdout, folds = trainer.split_indices(records, .2, 3, 'temporal', 72, 42)
    results = []
    for index, (fit, valid) in enumerate(folds, 1):
        print(f'Fold {index}: {len(fit)} training, {len(valid)} validation', flush=True)
        results.append(evaluate(temporal, y, days, fit, valid))
    averages = {name: float(np.mean([fold[name]['macro_f1'] for fold in results]))
                for name in results[0]}
    selected = max(PREDICTORS, key=averages.__getitem__)
    print(f'Development choice: {selected}; holdout {len(holdout)}', flush=True)
    holdout_metrics = evaluate(temporal, y, days, train, holdout)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = VOTE_MEMBERS if selected == 'majority_vote' else (selected,)
    models = fit_models(temporal, y, days, names)
    config = {**CONFIG}
    if selected == 'majority_vote':
        config['class_vote'] = 'hard'
    joblib.dump({'format_version': FORMAT_VERSION, 'config': config, 'imputer': None,
                 'experts': [(name, 'temporal', model) for name, model in models.items()]},
                args.output_dir / 'model.joblib')
    comparators = fit_models(temporal, y, days, ('column_knn', 'column_day_knn'))
    for name, model in comparators.items():
        joblib.dump({'format_version': FORMAT_VERSION, 'config': CONFIG, 'imputer': None,
                     'experts': [(name, 'temporal', model)]}, args.output_dir / f'{name}.joblib')
    write_json(args.output_dir / 'report.json', {
        'target': 'CLASS', 'feature_layout': CLASS_PARTICLE_LAYOUT, 'samples': len(y),
        'development_mean_macro_f1': averages, 'development_folds': results,
        'selected': selected, 'holdout': holdout_metrics,
        'holdout_files': [records[i]['_path'] for i in holdout],
        'training_samples_for_holdout': len(train), 'final_training_samples': len(y),
        'provenance': run_provenance([r['_path'] for r in records]),
    })
    for name, result in holdout_metrics.items():
        print(name, *(round(result[key], 3) for key in ('macro_f1', 'balanced_accuracy', 'accuracy')))


if __name__ == '__main__':
    main()
