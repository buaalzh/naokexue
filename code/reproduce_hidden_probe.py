"""Reconstruct the supplementary hidden-population probe from archived monitors."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def extract_events(path, count=2400):
    with gzip.open(path, 'rt') as stream:
        monitor = np.loadtxt(stream)
    assert np.isfinite(monitor).all()
    assert np.all(np.diff(monitor[:, 0]) > 0)
    assert 0 <= 19270 - monitor[-1, 0] <= .400001
    features = []
    for j in range(count):
        lo = 70 + 8*j + 4.4 + 1e-6
        hi = 70 + 8*(j+1) - 1e-6
        start = np.searchsorted(monitor[:, 0], lo, side='right')
        end = np.searchsorted(monitor[:, 0], hi, side='left')
        window = monitor[start:end]
        expected = np.arange(int(np.floor(lo/.4))+1, int(np.ceil(hi/.4))) * .4
        assert len(window) == len(expected)
        np.testing.assert_allclose(window[:, 0], expected, atol=1e-6, rtol=0)
        features.append(window[:, 2].mean())
    return np.asarray(features)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('probe_check'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = root / 'source_data'
    archived = pd.read_csv(data/'probe_features.csv')
    predictions = pd.read_csv(data/'grid_predictions.csv')
    models = {(r['seed'], r['mode']): r for r in json.loads((data/'probe_models.json').read_text())
              if r['probe'] == 'hidden_events'}
    records = json.loads((root/'probe_resources/raw_manifest.json').read_text())
    for row in records:
        with gzip.open(root/row['file'], 'rb') as f:
            assert hashlib.sha256(f.read()).hexdigest() == row['uncompressed_sha256']
    inputs = np.vstack([np.loadtxt(root/'inputs/train.txt'), np.loadtxt(root/'inputs/grid.txt')])
    rows = []
    for (seed, mode), group in archived.groupby(['seed', 'mode']):
        group = group.sort_values('index')
        assert np.array_equal(group['index'], np.arange(2400))
        assert np.array_equal(group['fit'].to_numpy(), np.arange(2400) < 2000)
        assert np.array_equal(group.target.to_numpy(), inputs[:, 2])
        x = np.column_stack([extract_events(root/f'probe_resources/monitors/{seed}_m{mode}_{p}.txt.gz')
                             for p in ('hidden1', 'hidden2')])
        np.testing.assert_allclose(x, group[['hidden1_event', 'hidden2_event']], atol=1e-12, rtol=0)
        model = models[(seed, mode)]
        stored = expit(((x[2000:] - model['mean']) / model['scale']) @ np.array(model['coef'])[0]
                       + model['intercept'][0])
        target = predictions[(predictions.seed == seed) & (predictions['mode'] == mode)
                             & (predictions.probe == 'hidden_events')].sort_values('index')
        assert len(target) == 400
        np.testing.assert_allclose(stored, target.probability.to_numpy(), atol=1e-12, rtol=0)
        # Match the recorded StandardScaler + L2 logistic-regression estimator.
        fitted = make_pipeline(StandardScaler(), LogisticRegression(
            C=1, solver='lbfgs', max_iter=2000, penalty='l2', tol=1e-4,
            fit_intercept=True, class_weight=None))
        fitted.fit(x[:2000], inputs[:2000, 2].astype(int))
        assert fitted[-1].n_iter_[0] < 2000
        refit = fitted.predict_proba(x[2000:])[:, 1]
        np.testing.assert_allclose(refit, target.probability.to_numpy(), atol=1e-8, rtol=0)
        rows.append(dict(seed=int(seed), mode=int(mode),
                         accuracy=float(((refit >= .5) == target.target.to_numpy()).mean()),
                         probability_max_abs_error=float(np.max(np.abs(refit-target.probability.to_numpy()))),
                         iterations=int(fitted[-1].n_iter_[0])))
    assert len(rows) == 20
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output/'probe_scores.csv', index=False)
    report = dict(status='PASS', groups=20, input_rows=2400, fit_rows=2000, evaluation_rows=400,
                  sklearn_version=sklearn.__version__, numpy_version=np.__version__,
                  maximum_prediction_error=max(r['probability_max_abs_error'] for r in rows),
                  means_percent=pd.DataFrame(rows).groupby('mode').accuracy.mean().mul(100).to_dict())
    (args.output/'result.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
