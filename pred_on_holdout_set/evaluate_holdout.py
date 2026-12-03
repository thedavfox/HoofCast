#!/usr/bin/env python3
"""Evaluate the saved Part 1 pipeline on the held-out data (no refitting)."""
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'prediction'))
from run_model_comparison import TARGET, load_rows, make_feature_matrix


def main():
    rows = load_rows(ROOT / 'Data/holdout_data.csv')
    development = load_rows(ROOT / 'Data/exploration_data.csv')
    overlap = {r['observation_id'] for r in rows} & {r['observation_id'] for r in development}
    if overlap:
        raise ValueError(f'Development and holdout IDs overlap: {len(overlap)}')
    X, _, _ = make_feature_matrix(rows, 'full')
    actual = np.array([float(row[TARGET]) for row in rows])
    model = joblib.load(ROOT / 'prediction/selected_rbf_svr_set_b.pkl')
    raw = model.predict(X)
    predicted = np.clip(raw, 0, 1)
    result = {
        'observations': len(rows),
        'target': TARGET,
        'holdout_mae': float(mean_absolute_error(actual, predicted)),
        'holdout_rmse': float(root_mean_squared_error(actual, predicted)),
        'raw_predictions_outside_0_1': int(np.sum((raw < 0) | (raw > 1))),
        'development_holdout_overlapping_ids': len(overlap),
        'part1_mean_five_fold_mae': 0.09238114108077564,
        'part1_mean_five_fold_rmse': 0.2168432270471273,
        'part1_pooled_oof_rmse': 0.21738523992943676,
    }
    out = ROOT / 'pred_on_holdout_set'
    with (out / 'metrics.json').open('w') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    with (out / 'holdout_predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['observation_id', 'actual', 'prediction_raw', 'prediction_clipped'])
        writer.writerows((r['observation_id'], y, a, b) for r, y, a, b in zip(rows, actual, raw, predicted))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
