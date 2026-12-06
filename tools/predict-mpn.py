#!/usr/bin/env python3
"""Predict CLASS or MPN for unlabelled profile JSON files."""
import argparse
import sys
from pathlib import Path

import joblib
from mpn_model import (
    CLASS_NAMES,
    CLASS_PARTICLE_LAYOUT,
    FORMAT_VERSION,
    features,
    load_profiles,
    predict_experts,
    prediction_rows,
    schema,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--model', type=Path, default=Path('data/outputs/mpn-model/model.joblib'))
    parser.add_argument('--output', type=Path, default=Path('data/outputs/mpn-predictions.json'))
    args = parser.parse_args()
    # joblib/pickle can execute code: load only models produced by a trusted source.
    model = joblib.load(args.model)
    if model.get('format_version') != FORMAT_VERSION:
        raise ValueError('Unsupported model format; retrain with this version of the tools')
    particles_only = model['config'].get('feature_layout') == CLASS_PARTICLE_LAYOUT
    records = load_profiles(args.input, labelled=False, particles_only=particles_only)
    if not particles_only and schema(records) != model['schema']:
        raise ValueError('Input schema differs from training (shape, matrix, parameter or depth reference)')
    summary, temporal = features(records, particles_only=particles_only)
    outputs = predict_experts(model, summary, temporal)
    rows = list(prediction_rows(records, None, outputs, model['config']))
    result = {'target': model['config'].get('target', 'MPN'), 'task': model['config']['task'],
              'class_boundaries': model['config']['boundaries'], 'predictions': rows}
    if result['target'] == 'CLASS':
        result['class_score_order'] = list(CLASS_NAMES)
        if 'class_score_weights' in model['config']:
            result['class_scores_kind'] = 'decision_weighted'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(f'Wrote {len(rows)} predictions to {args.output.resolve()}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, ImportError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
