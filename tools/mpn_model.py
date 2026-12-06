"""Profile features, fold-local balancing, and complementary MPN experts.

Only concentration profiles, their validity, and the two physical totals enter
the predictors. IDs, sampling times, area, laboratory codes and labels do not.
"""
import hashlib
import json
import os
import platform
import sys
from collections import defaultdict
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FORMAT_VERSION = 1
CLASS_PARTICLE_LAYOUT = 'particles_71h_50m'
# Official Reg. (EU) 2019/627 classes stored in profile CLASS (inclusive MPN limits).
CLASS_NAMES = ('A', 'B', 'C', 'prohibited')  # <=230, <=4600, <=46000, >46000
CLASS_COUNT = len(CLASS_NAMES)


def load_profiles(source, labelled=True, particles_only=None):
    if particles_only is None:
        particles_only = labelled == 'CLASS'
    source = Path(source)
    paths = sorted(source.glob('*.json')) if source.is_dir() else [source]
    records = []
    seen = set()
    for path in paths:
        try:
            if source.is_dir() and path.name in {
                'manifest.json', 'verification.json', 'download-checksums.json'
            }:
                continue
            record = json.loads(path.read_text())
            if not isinstance(record, dict) or 'particles' not in record:
                raise ValueError('not a concentration profile')
            profile = np.asarray(record['particles'], dtype=float)
            if profile.ndim != 2 or min(profile.shape) < 1:
                raise ValueError('particles must be a nonempty depth-by-hour matrix')
            if particles_only:
                class_particle_matrix(record)
            else:
                if np.isinf(profile).any() or np.any(profile[np.isfinite(profile)] < 0):
                    raise ValueError('particle counts must be nonnegative and finite or null')
                mask = np.asarray(record['mask'])
                if mask.shape != (profile.shape[0],) or not np.isin(mask, [0, 1]).all():
                    raise ValueError('mask must contain one binary value per depth')
                if np.isfinite(profile[mask == 0]).any():
                    raise ValueError('masked depth contains observed particle counts')
                if not np.isfinite(profile).any():
                    raise ValueError('profile has no observations')
                for key in ('water_column', 'depth_range'):
                    values = np.asarray(record['particle_totals'][key], dtype=float)
                    if values.shape != (profile.shape[1],) or np.isinf(values).any():
                        raise ValueError(f'invalid {key} totals')
                    if np.any(values[np.isfinite(values)] < 0):
                        raise ValueError(f'negative {key} totals')
            time = datetime.fromisoformat(record['DATE_TIME'])
            if time.tzinfo is None:
                raise ValueError('DATE_TIME must include timezone')
            record['_time'] = time.astimezone(UTC).timestamp()
            record['_path'] = str(path.resolve())
            key = (record['ID'], record['_time'])
            if key in seen:
                raise ValueError(f'duplicate ID/time: {key}')
            seen.add(key)
            if labelled == 'CLASS':
                target = record.get('CLASS')
                if type(target) is not int or not 0 <= target <= 5:
                    raise ValueError('CLASS must be an integer from 0 to 5')
            elif labelled:
                target = record.get('MPN')
                if isinstance(target, bool) or not isinstance(target, (int, float)):
                    raise ValueError('MPN must be a numerical laboratory result')
                if not np.isfinite(target) or target < 0:
                    raise ValueError('MPN must be finite and nonnegative')
            records.append(record)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{path}: {exc}') from exc
    if not records:
        raise ValueError(f'No profile JSON files found in {source}')
    return sorted(records, key=lambda r: (r['_time'], r['ID']))


def schema(records):
    signatures = {(tuple(np.shape(r['particles'])), r.get('MATRIX_ID'),
                   r.get('PARAMETER_ID'), r.get('depth_reference')) for r in records}
    if len(signatures) != 1:
        raise ValueError('Profiles must share depth/hour shape, matrix, parameter and depth reference')
    shape, matrix, parameter, reference = signatures.pop()
    return {'shape': list(shape), 'matrix': matrix, 'parameter': parameter,
            'depth_reference': reference}


def numeric_lab_mask(records, provenance):
    """Keep actual numeric lab reports, distinguished by source status."""
    tables = json.loads(provenance.read_text())['tables']
    samples, sources = tables['samples'], tables['sources']
    sample_columns = [samples[0].index(name) for name in ('ID', 'DATE_TIME', 'PARAMETER_ID', 'NPM')]
    status_column = sources[0].index('RESULT_STATUS')
    source_id = sources[0].index('ID')
    source_row = sources[0].index('SAMPLES_ROW')
    lookup = defaultdict(list)
    for row_number, (sample, source) in enumerate(zip(samples[1:], sources[1:], strict=True), 2):
        if source[source_id] != sample[sample_columns[0]] or source[source_row] != row_number:
            raise ValueError(f'Provenance tables disagree at sample row {row_number}')
        lookup[tuple(sample[column] for column in sample_columns)].append(source[status_column])
    mask = []
    for record in records:
        key = tuple(record[column] for column in ('ID', 'DATE_TIME', 'PARAMETER_ID', 'MPN'))
        statuses = lookup[key]
        if len(statuses) != 1 or statuses[0] not in {'Numeric', 'NEGATIVO mapped to 18'}:
            raise ValueError(f'Expected one known lab result status for {record["_path"]}, got {statuses}')
        mask.append(statuses[0] == 'Numeric')
    return np.asarray(mask, dtype=bool)


def class_particle_matrix(record):
    """Convert exported depth × lag into a 71-hour × 50-depth model matrix."""
    data = np.asarray(record['particles'], dtype=float)
    if data.shape == (71, 50):
        data = data.T
    mask = np.asarray(record['mask'])
    if data.shape not in {(51, 72), (50, 71)}:
        raise ValueError('CLASS expects the 51×72 export or the 71-hour × 50-depth profile')
    if mask.shape != (data.shape[0],) or not np.isin(mask, [0, 1]).all():
        raise ValueError('mask must contain one binary value per depth')
    wet = mask.astype(bool)
    if data.shape == (51, 72):
        data, wet = data[1:, 1:], wet[1:]
    data = np.where(wet[:, None], data, np.nan)
    if np.isinf(data).any() or np.any(data[np.isfinite(data)] < 0):
        raise ValueError('Valid particle counts must be nonnegative and finite or null')
    if not np.isfinite(data).any():
        raise ValueError('No valid concentrations in retained depths and hours')
    return data[:, ::-1].T, wet


def features(records, particles_only=False):
    """Newest-first input becomes oldest-first; masks distinguish missing from zero."""
    summaries, temporal = [], []
    for record in records:
        if particles_only:
            matrix, wet = class_particle_matrix(record)
            raw = matrix.T
        else:
            raw = np.asarray(record['particles'], dtype=float)[:, ::-1]
            wet = np.asarray(record['mask'], dtype=bool)
        valid = np.isfinite(raw)
        logged = np.log1p(np.where(valid, raw, 0))
        channels = [logged, valid.astype(float)]
        if particles_only:
            channels.append(np.broadcast_to(wet[:, None], raw.shape).astype(float))
        temporal.append(np.concatenate(channels, axis=0))
        row = list(wet.astype(float))
        # Contiguous depth bands within the selected depth range.
        streams = []
        for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 35), (35, raw.shape[0])):
            part = raw[lo:hi]
            observed = np.isfinite(part).any(axis=0)
            streams.append(np.where(observed, np.nansum(part, axis=0), np.nan))
        if particles_only:
            streams.append(np.where(valid.any(axis=0), np.nansum(raw, axis=0), np.nan))
        else:
            for key in ('water_column', 'depth_range'):
                streams.append(np.asarray(record['particle_totals'][key], dtype=float)[::-1])
        for stream in streams:
            for hours in (6, 12, 24, 48, 72):
                window = stream[-hours:]
                good = np.isfinite(window)
                values = np.log1p(window[good])
                row.append(float(good.mean()))
                if len(values):
                    positions = np.flatnonzero(good)
                    slope = (float(np.polyfit(positions, values, 1)[0])
                             if len(values) > 1 else 0.0)
                    row.extend([float(values.mean()), float(values.std()),
                                float(values.max()), float(np.log1p(window[good].sum())),
                                float((values > 0).mean()), slope,
                                float(len(window) - 1 - positions[np.argmax(values)])])
                else:
                    row.extend([np.nan] * 7)
        summaries.append(row)
    return np.asarray(summaries), np.asarray(temporal)


SUMMARY_WINDOWS = (6, 12, 24, 48, 72)
SUMMARY_STATISTICS = ('coverage', 'mean', 'std', 'max', 'cumulative', 'nonzero_fraction',
                      'slope', 'hours_since_peak')


def summary_feature_names(depth_count, particles_only):
    """Names for the columns of features()[0], in the same order."""
    first = 1 if particles_only else 0
    names = [f'depth_mask_{first + i}m' for i in range(depth_count)]
    last = first + depth_count - 1
    streams = [f'band_{first + lo}_{first + hi - 1}m' for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 35))]
    streams.append(f'band_{first + 35}_{last}m')
    streams += ['retained_total'] if particles_only else ['water_column_total', 'depth_range_total']
    for stream in streams:
        for hours in SUMMARY_WINDOWS:
            names += [f'{stream}|{hours}h|{statistic}' for statistic in SUMMARY_STATISTICS]
    return names


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def run_provenance(data_paths=()):
    """Everything needed to rerun a report: command, environment, code and data fingerprints."""
    packages = {}
    for name in ('numpy', 'scipy', 'scikit-learn', 'imbalanced-learn', 'joblib', 'torch', 'aeon'):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    tools = Path(__file__).resolve().parent
    data = sorted(Path(p).resolve() for p in data_paths)
    files = [(p.name, _sha256(p)) for p in data]
    combined = hashlib.sha256(''.join(f'{n}\0{h}\n' for n, h in files).encode()).hexdigest()
    return {
        'created_utc': datetime.now(UTC).isoformat(timespec='seconds'),
        'command': [Path(sys.argv[0]).name, *sys.argv[1:]],
        'python': sys.version.split()[0], 'platform': platform.platform(),
        'packages': packages,
        'thread_limits': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
        'code_sha256': {p.name: _sha256(p) for p in sorted(tools.glob('*.py'))},
        'data': {'files': len(files), 'sha256_of_file_hashes': combined},
    }


def depth_channel_count(temporal, config):
    channels_per_depth = 3 if config.get('feature_layout') == CLASS_PARTICLE_LAYOUT else 2
    return temporal.shape[1] // channels_per_depth


def target_bins(y, boundaries):
    return np.searchsorted(boundaries, y, side='right')


def class_targets(y, config):
    return np.asarray(y, dtype=int) if config.get('target') == 'CLASS' else target_bins(y, config['boundaries'])


def class_count(config):
    return CLASS_COUNT if config.get('target') == 'CLASS' else len(config['boundaries']) + 1


def regression_bins(y):
    """Fixed half-decade log1p bins, without learning edges from held-out targets."""
    return np.floor(np.log10(1 + np.asarray(y)) / 0.5).astype(int)


def balance_weights(labels):
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    weights = 1 / np.sqrt(counts[inverse])
    return weights / weights.mean()


def partial_sample_sizes(counts):
    return np.ceil(np.sqrt(counts * counts.max())).astype(int)


def resampled_indices(labels, seed):
    """Partial random oversampling; no synthetic raw concentration profiles."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    sizes = partial_sample_sizes(np.array([len(group) for group in groups]))
    return np.concatenate([np.concatenate([g, rng.choice(
        g, size - len(g), replace=True)]) for g, size in zip(groups, sizes, strict=True)])


def fit_experts(summary, temporal, y, config):
    classification = config['task'] == 'classification'
    labels = class_targets(y, config) if classification else regression_bins(y)
    target = labels if classification else np.log1p(y)
    if config.get('regression_model') == 'exposure':
        exposure = exposure_windows(summary, temporal)
        model = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), Ridge(alpha=100))
        model.fit(exposure, target)
        return {'experts': [('five_exposure_windows', 'exposure_windows', model)], 'config': config}
    if classification and len(np.unique(target)) < 2:
        raise ValueError('Training partition has fewer than two classes; adjust splits/boundaries')
    seed, jobs = config['seed'], config['jobs']
    balanced = config['balance'] != 'none'
    weights = balance_weights(labels) if balanced else np.ones(len(y))
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    clean = imputer.fit_transform(summary)
    model_types = ((ExtraTreesClassifier, HistGradientBoostingClassifier) if classification
                   else (ExtraTreesRegressor, HistGradientBoostingRegressor))
    trees = model_types[0](n_estimators=config['trees'], min_samples_leaf=3,
                          max_features=0.8, random_state=seed, n_jobs=jobs)
    boost = model_types[1](max_iter=config['iterations'], max_leaf_nodes=15,
                          l2_regularization=5, early_stopping=False, random_state=seed)
    experts = []
    for name, model in [('extra_trees', trees), ('gradient_boosting', boost)]:
        model.fit(clean, target, sample_weight=weights)
        experts.append((name, 'summary', model))
    indices = resampled_indices(labels, seed) if balanced else np.arange(len(y))
    flat = temporal.reshape(len(temporal), -1)
    if classification:
        linear = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    else:
        linear = make_pipeline(StandardScaler(), Ridge(alpha=100))
    linear.fit(flat[indices], target[indices])
    experts.append(('temporal_linear', 'flat', linear))
    if config['balance'] == 'smote':
        if not classification:
            raise ValueError('SMOTE requires classification')
        from imblearn.over_sampling import SMOTE, RandomOverSampler
        scaler = StandardScaler()
        # Binary depth masks are useful to trees, but must not be interpolated.
        exposure = clean[:, depth_channel_count(temporal, config):]
        scaled = scaler.fit_transform(exposure)
        classes, counts = np.unique(target, return_counts=True)
        if config.get('target') == 'CLASS':
            sizes = partial_sample_sizes(counts)
            eligible = (counts >= 3) & (sizes > counts)
            if eligible.any():
                strategy = {int(cls): int(size) for cls, size in
                            zip(classes[eligible], sizes[eligible], strict=True)}
                sampler = SMOTE(sampling_strategy=strategy,
                                k_neighbors=min(5, int(counts[eligible].min()) - 1), random_state=seed)
                sampled_x, sampled_y = sampler.fit_resample(scaled, target)
                expert_name = 'smote_summary'
            else:
                sampled_x, sampled_y = scaled, target
                expert_name = 'exposure_summary'
        else:
            smallest = counts.min()
            sampler = (SMOTE(k_neighbors=min(5, int(smallest) - 1), random_state=seed)
                       if smallest >= 2 else RandomOverSampler(random_state=seed))
            sampled_x, sampled_y = sampler.fit_resample(scaled, target)
            expert_name = 'smote_summary' if smallest >= 2 else 'random_summary'
        smote_model = make_pipeline(scaler, LogisticRegression(C=0.1, max_iter=2000))
        # The scaler is already fitted exclusively on this training partition.
        smote_model[-1].fit(sampled_x, sampled_y)
        experts.append((expert_name, 'exposure', smote_model))
    if config['rocket']:
        if classification:
            from aeon.classification.convolution_based import MultiRocketHydraClassifier
            rocket = MultiRocketHydraClassifier(n_jobs=jobs, random_state=seed)
        else:
            from aeon.regression.convolution_based import MiniRocketRegressor
            rocket = MiniRocketRegressor(n_jobs=jobs, random_state=seed)
        rocket.fit(temporal[indices], target[indices])
        experts.append(('rocket', 'temporal', rocket))
    return {'imputer': imputer, 'experts': experts, 'config': config}


def exposure_windows(summary, temporal):
    """Recover log1p(mean count) from observed fractions and cumulative counts."""
    depth_range = summary[:, -40:].reshape(-1, 5, 8)
    observed_hours = np.rint(depth_range[:, :, 0] * np.minimum(temporal.shape[-1], [6, 12, 24, 48, 72]))
    mean = np.full(observed_hours.shape, np.nan)
    counts = np.expm1(depth_range[:, :, 4])
    np.divide(counts, observed_hours, out=mean, where=observed_hours > 0)
    return np.log1p(mean)


def class_decision_scores(scores, weights):
    adjusted = scores * np.asarray(weights)
    mass = adjusted.sum(axis=1)
    # When all supported alternatives are suppressed, fall back to class 1.
    adjusted[mass == 0, 1] = 1.
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def hard_class_vote(scores):
    """Vote by top class and use mean scores to break a tied vote."""
    scores = np.asarray(scores)
    votes = np.eye(scores.shape[-1])[scores.argmax(axis=2)].sum(axis=0)
    return (votes + 0.5 * scores.mean(axis=0)) / (len(scores) + 0.5)


def predict_experts(model, summary, temporal):
    config = model['config']
    if config.get('regression_model') == 'exposure':
        inputs = {'exposure_windows': exposure_windows(summary, temporal)}
    else:
        imputer = model['imputer']
        clean = summary if imputer is None else imputer.transform(summary)
        inputs = {'summary': clean, 'exposure': clean[:, depth_channel_count(temporal, config):],
                  'flat': temporal.reshape(len(temporal), -1), 'temporal': temporal}
        if any(rep == 'exposure_windows' for _, rep, _ in model['experts']):
            inputs['exposure_windows'] = exposure_windows(summary, temporal)
    outputs = {}
    for name, representation, expert in model['experts']:
        if config['task'] == 'classification':
            aligned = np.zeros((len(summary), class_count(config)))
            aligned[:, np.asarray(expert.classes_, dtype=int)] = expert.predict_proba(inputs[representation])
            outputs[name] = aligned
        else:
            outputs[name] = np.maximum(expert.predict(inputs[representation]), 0)
    # Fixed equal weights prevent tuning ensemble weights on evaluation targets.
    member_scores = list(outputs.values())
    outputs['ensemble'] = (hard_class_vote(member_scores) if config.get('class_vote') == 'hard'
                           else np.mean(member_scores, axis=0))
    if 'class_score_weights' in config:
        outputs['ensemble'] = class_decision_scores(outputs['ensemble'], config['class_score_weights'])
    return outputs


def metrics(y, predictions, config):
    result = {}
    if config['task'] == 'classification':
        truth = class_targets(y, config)
        labels = np.arange(class_count(config))
        support = np.bincount(truth, minlength=len(labels))
        present = labels[support > 0]
        for name, probabilities in predictions.items():
            pred = probabilities.argmax(axis=1)
            recalls = recall_score(truth, pred, labels=labels, average=None, zero_division=0)
            precision = precision_score(truth, pred, labels=labels, average=None, zero_division=0)
            predicted_support = np.bincount(pred, minlength=len(labels))
            result[name] = {
                'macro_f1': float(f1_score(truth, pred, labels=present, average='macro', zero_division=0)),
                'balanced_accuracy': float(recalls[present].mean()),
                'accuracy': float(np.mean(truth == pred)),
                'mean_absolute_class_error': float(mean_absolute_error(truth, pred)),
                'recall_by_class': [float(recalls[c]) if support[c] else None for c in labels],
                'precision_by_class': [float(precision[c]) if predicted_support[c] else None for c in labels],
                'confusion_matrix': confusion_matrix(truth, pred, labels=labels).tolist(),
                'support_by_class': support.tolist(),
            }
    else:
        bins = regression_bins(y)
        for name, log_pred in predictions.items():
            pred = np.expm1(log_pred)
            result[name] = {
                'mae_mpn': float(mean_absolute_error(y, pred)),
                'rmse_mpn': float(np.sqrt(mean_squared_error(y, pred))),
                'rmsle': float(np.sqrt(mean_squared_error(np.log1p(y), log_pred))),
                'mae_by_log_range': {str(int(b)): float(mean_absolute_error(y[bins == b], pred[bins == b]))
                                     for b in np.unique(bins)},
                'macro_range_mae': float(np.mean([mean_absolute_error(y[bins == b], pred[bins == b])
                                                 for b in np.unique(bins)])),
            }
    return result


def prediction_rows(records, y, outputs, config):
    for i, record in enumerate(records):
        row = {'file': record['_path'], 'ID': record['ID'], 'DATE_TIME': record['DATE_TIME']}
        quality = record.get('archive_quality')
        if isinstance(quality, dict):
            # Tell users how much of the input was simulated output versus interpolation.
            row['input_quality'] = {
                'observed_hours': quality.get('observed_hours'),
                'interpolated_hours': len(quality.get('interpolated_columns', [])),
                'unfilled_hours': len(quality.get('unfilled_columns', [])),
            }
        if y is not None and config.get('target') == 'CLASS':
            row['CLASS_observed'] = int(y[i])
        elif y is not None:
            row['MPN_observed'] = float(y[i])
        if config['task'] == 'regression':
            row['MPN_predicted'] = float(np.expm1(outputs['ensemble'][i]))
            row['experts'] = {name: float(np.expm1(values[i])) for name, values in outputs.items()
                              if name not in {'ensemble', 'baseline'}}
        else:
            key = 'CLASS_predicted' if config.get('target') == 'CLASS' else 'MPN_class_predicted'
            row[key] = int(outputs['ensemble'][i].argmax())
            row['class_scores'] = outputs['ensemble'][i].tolist()
        yield row


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
