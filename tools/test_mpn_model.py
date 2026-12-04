"""Leakage, missingness, imbalance and end-to-end prediction checks."""
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from mpn_model import (
    CLASS_PARTICLE_LAYOUT,
    balance_weights,
    class_particle_matrix,
    features,
    fit_experts,
    load_profiles,
    numeric_lab_mask,
    predict_experts,
    prediction_rows,
    regression_bins,
    run_provenance,
    schema,
    summary_feature_names,
    target_bins,
)

spec = importlib.util.spec_from_file_location('train_mpn', Path(__file__).with_name('train-mpn.py'))
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


def profile(index, value=None):
    value = float(1 + index % 9) if value is None else value
    counts = np.full((6, 72), value, dtype=float)
    counts[5] = np.nan
    return {
        'ID': str(index), 'DATE_TIME': (datetime(2021, 1, 1, tzinfo=UTC)
                                      + timedelta(days=5 * index)).isoformat(),
        'MPN': float((index % 9 + 1) ** 2), 'AREA_ID': str(index % 6),
        'MATRIX_ID': 'M007', 'PARAMETER_ID': 'P026', 'depth_reference': 'test',
        'particles': [[None if np.isnan(x) else x for x in row] for row in counts],
        'mask': [1, 1, 1, 1, 1, 0],
        'particle_totals': {'water_column': [5 * value] * 72, 'depth_range': [5 * value] * 72},
    }


class MPNTests(unittest.TestCase):
    def test_stored_class_without_mpn_and_missing_training_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            for i in range(12):
                record = profile(i)
                del record['MPN']
                del record['particle_totals']
                record['particles'] = np.full((51, 72), i, dtype=float).tolist()
                record['mask'] = [1] * 51
                record['CLASS'] = 1 if i < 9 else 4
                (Path(folder) / f'{i}.json').write_text(json.dumps(record))
            records = load_profiles(folder, labelled='CLASS')
            summary, temporal = features(records, particles_only=True)
            y = np.array([record['CLASS'] for record in records])
            config = {'target': 'CLASS', 'task': 'classification', 'boundaries': [],
                      'balance': 'smote', 'seed': 42, 'jobs': 1, 'trees': 5,
                      'iterations': 3, 'rocket': False, 'feature_layout': CLASS_PARTICLE_LAYOUT}
            model = fit_experts(summary, temporal, y, config)
            output = predict_experts(model, summary, temporal)['ensemble']
            self.assertEqual(output.shape, (12, 6))
            np.testing.assert_array_equal(output[:, [0, 2, 3, 5]], 0)
            np.testing.assert_allclose(output.sum(axis=1), 1)

    def test_class_particle_crop_and_mask_channels(self):
        counts = np.zeros((51, 72))
        counts[0] = 100
        counts[:, 0] = 200
        counts[1, 1] = 3
        counts[2, 1] = np.nan
        counts[3, 1] = 300
        wet = [1] * 51
        wet[3] = 0
        record = {'particles': counts.tolist(), 'mask': wet}
        matrix, _ = class_particle_matrix(record)
        self.assertEqual(matrix.shape, (71, 50))
        np.testing.assert_equal(matrix[-1, :4], [3, np.nan, np.nan, 0])
        _, temporal = features([record], particles_only=True)
        self.assertEqual(temporal.shape, (1, 150, 71))
        np.testing.assert_equal(temporal[0, 50:54, -1], [1, 0, 0, 1])
        np.testing.assert_equal(temporal[0, 100:104, -1], [1, 1, 0, 1])
        compact = {'particles': counts[1:, 1:].T.tolist(), 'mask': wet[1:]}
        np.testing.assert_equal(class_particle_matrix(compact)[0], matrix)

    def test_numeric_lab_filter_distinguishes_equal_stored_values(self):
        records = [dict(profile(i), MPN=18, _path=str(i)) for i in range(2)]
        tables = {
            'samples': [['ID', 'DATE_TIME', 'PARAMETER_ID', 'NPM'], *[
                [r['ID'], r['DATE_TIME'], r['PARAMETER_ID'], 18] for r in records
            ]],
            'sources': [['SAMPLES_ROW', 'ID', 'RESULT_STATUS'],
                        [2, '0', 'NEGATIVO mapped to 18'], [3, '1', 'Numeric']],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'provenance.json'
            path.write_text(json.dumps({'tables': tables}))
            np.testing.assert_array_equal(numeric_lab_mask(records, path), [False, True])
            records[1]['MPN'] = 19
            with self.assertRaisesRegex(ValueError, 'one known lab result status'):
                numeric_lab_mask(records, path)

    def test_features_exclude_target_and_identity(self):
        a = profile(1)
        b = copy.deepcopy(a)
        b.update(MPN=999999, ID='different', AREA_ID='another', DATE_TIME='2026-01-01T00:00:00Z')
        for left, right in zip(features([a]), features([b])):
            np.testing.assert_equal(left, right)

    def test_missing_zero_and_time_direction(self):
        a = profile(0, 0)
        a['particles'][0][0] = 10
        _, temporal = features([a])
        self.assertAlmostEqual(temporal[0, 0, -1], np.log1p(10))
        self.assertEqual(temporal[0, 6, 0], 1)  # observed zero
        self.assertEqual(temporal[0, 11, 0], 0)  # missing depth
        self.assertEqual(temporal[0, 5, 0], 0)

    def test_load_validation_and_unlabelled_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'profile.json'
            a = profile(0)
            del a['MPN']
            path.write_text(json.dumps(a))
            records = load_profiles(folder, labelled=False)
            self.assertEqual(schema(records)['shape'], [6, 72])
            with self.assertRaisesRegex(ValueError, 'MPN'):
                load_profiles(folder)
            a['particles'][5][0] = 1
            path.write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError, 'masked depth'):
                load_profiles(folder, labelled=False)

    def test_temporal_split_is_grouped_and_purged(self):
        with tempfile.TemporaryDirectory() as folder:
            for i in range(30):
                a = profile(i)
                (Path(folder) / f'{i}.json').write_text(json.dumps(a))
            records = load_profiles(folder)
            train, test, folds = training.split_indices(records, .2, 3, 'temporal', 72, 42)
            for fit, valid in folds + [(train, test)]:
                self.assertTrue(set(fit).isdisjoint(valid))
                self.assertLess(max(records[i]['_time'] for i in fit) + 72 * 3600,
                                min(records[i]['_time'] for i in valid))
                self.assertTrue(set(fit).isdisjoint(test) or np.array_equal(valid, test))

    def test_area_holdout_has_no_shared_areas(self):
        records = [dict(profile(i), _time=i) for i in range(30)]
        train, test, folds = training.split_indices(records, .2, 2, 'area', 72, 42)
        for fit, valid in folds + [(train, test)]:
            self.assertTrue({records[i]['AREA_ID'] for i in fit}.isdisjoint(
                {records[i]['AREA_ID'] for i in valid}))

    def test_rare_ranges_receive_more_weight(self):
        labels = regression_bins(np.array([1, 1, 1, 1000]))
        weights = balance_weights(labels)
        self.assertGreater(weights[-1], weights[0])
        self.assertAlmostEqual(weights.mean(), 1)
        np.testing.assert_array_equal(target_bins([9, 10, 11], [10]), [0, 1, 1])

    def test_classification_smote_and_singleton_fallback(self):
        for minority_count in (1, 3):
            records = [profile(i) for i in range(12)]
            summary, temporal = features(records)
            y = np.array([1] * (12 - minority_count) + [100] * minority_count)
            config = {'task': 'classification', 'boundaries': [10], 'balance': 'smote',
                      'seed': 42, 'jobs': 1, 'trees': 5, 'iterations': 3, 'rocket': False}
            model = fit_experts(summary, temporal, y, config)
            output = predict_experts(model, summary, temporal)
            np.testing.assert_allclose(output['ensemble'].sum(axis=1), 1)
            self.assertEqual(output['ensemble'].shape, (12, 2))
            name = 'random_summary' if minority_count == 1 else 'smote_summary'
            self.assertIn(name, output)

    def test_regression_cli_roundtrip_and_constant_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / 'dataset'
            dataset.mkdir()
            for i in range(28):
                (dataset / f'{i}.json').write_text(json.dumps(profile(i)))
            model_dir = root / 'trained'
            command = [sys.executable, str(Path(__file__).with_name('train-mpn.py')),
                       '--dataset', str(dataset), '--output-dir', str(model_dir),
                       '--trees', '5', '--iterations', '3', '--jobs', '1', '--folds', '2']
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((model_dir / 'report.json').read_text())
            self.assertIn('baseline', report['holdout_metrics'])
            self.assertEqual(report['deployment_model_fit_samples'], 28)
            unlabelled = profile(99)
            del unlabelled['MPN']
            path = root / 'unlabelled.json'
            path.write_text(json.dumps(unlabelled))
            predicted = root / 'predicted.json'
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('predict-mpn.py')),
                                     str(path), '--model', str(model_dir / 'model.joblib'),
                                     '--output', str(predicted)], capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            prediction = json.loads(predicted.read_text())['predictions'][0]['MPN_predicted']
            self.assertTrue(np.isfinite(prediction) and prediction >= 0)
            for file in dataset.glob('*.json'):
                a = json.loads(file.read_text())
                a['MPN'] = 67
                file.write_text(json.dumps(a))
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('MPN is constant', result.stderr)


    def test_summary_feature_names_match_both_layouts(self):
        with tempfile.TemporaryDirectory() as folder:
            for i in range(3):
                record = profile(i)
                (Path(folder) / f'{i}.json').write_text(json.dumps(record))
            records = load_profiles(folder)
            summary, _ = features(records)
            self.assertEqual(len(summary_feature_names(6, False)), summary.shape[1])
            for record in records:
                record['particles'] = np.full((51, 72), 1.0).tolist()
                record['mask'] = [1] * 51
            summary, _ = features(records, particles_only=True)
            names = summary_feature_names(50, True)
            self.assertEqual(len(names), summary.shape[1])
            self.assertEqual(names[0], 'depth_mask_1m')
            self.assertIn('band_36_50m|72h|hours_since_peak', names)

    def test_provenance_and_input_quality_are_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'a.json'
            path.write_text('{}')
            info = run_provenance([path])
            self.assertEqual(info['data']['files'], 1)
            self.assertIn('mpn_model.py', info['code_sha256'])
            self.assertIn('scikit-learn', info['packages'])
            again = run_provenance([path])
            self.assertEqual(info['data'], again['data'])
        record = {'_path': 'x', 'ID': '1', 'DATE_TIME': 't',
                  'archive_quality': {'observed_hours': 45, 'interpolated_columns': [1, 2],
                                      'unfilled_columns': [70]}}
        row = next(prediction_rows([record], None, {'ensemble': np.array([[0.2, 0.8]])},
                                   {'task': 'classification', 'target': 'CLASS'}))
        self.assertEqual(row['input_quality'],
                         {'observed_hours': 45, 'interpolated_hours': 2, 'unfilled_hours': 1})


if __name__ == '__main__':
    unittest.main()
