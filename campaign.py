"""Replayed campaigns (Sections 2.4, 2.5).

Strategies: random, guided (highest prediction), uncertainty (prediction + SD over trees), gp (expected improvement).
Append +constrained, +unconstrained, +copying or +noise to train with synthetic experiments.

    python campaign.py --samples samples.csv --settings settings.csv --voltage 1.8 --start 10
"""
import argparse
import os
import warnings

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from augmentation import GENERATORS
from evaluation import summary
from preprocessing import INPUTS, SETTINGS, prepare

STEPS = 30
RF_PARAMS = dict(n_estimators=600, max_depth=12, max_features='sqrt', min_samples_leaf=1)
XGB_PARAMS = dict(n_estimators=600, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8)


def predict_trees(train, candidates, model, seed, params=None):
    """Prediction and SD over the trees (0 for XGBoost)."""
    scaler = StandardScaler().fit(train[INPUTS].values)
    X, Xc = scaler.transform(train[INPUTS].values), scaler.transform(candidates[INPUTS].values)
    if model == 'XGB':
        from xgboost import XGBRegressor
        m = XGBRegressor(random_state=seed, n_jobs=1, tree_method='hist', **(params or XGB_PARAMS)).fit(X, train.current.values)
        return np.asarray(m.predict(Xc)), np.zeros(len(Xc))
    m = RandomForestRegressor(random_state=seed, n_jobs=1, **(params or RF_PARAMS)).fit(X, train.current.values)
    trees = np.stack([t.predict(Xc) for t in m.estimators_])
    return trees.mean(0), trees.std(0)


def expected_improvement(train, candidates, voltage, all_settings):
    """GP on the objective voltage only; settings scaled to 0-1 over all experiments."""
    t = train[train.voltage.round(1) == voltage]
    lo, span = all_settings.min(0), all_settings.max(0) - all_settings.min(0)
    span = np.where(span > 0, span, 1.0)
    kernel = (ConstantKernel(1.0) * Matern(length_scale=np.ones(len(SETTINGS)), length_scale_bounds=(0.05, 20), nu=2.5)
              + WhiteKernel(1e-2, (1e-4, 1)))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        gp.fit((t[SETTINGS].values - lo) / span, t.current.values)
    mean, sd = gp.predict((candidates[SETTINGS].values - lo) / span, return_std=True)
    gain = mean - t.current.max()
    z = gain / np.maximum(sd, 1e-9)
    return gain * norm.cdf(z) + sd * norm.pdf(z)


def run_campaign(r, data, voltage, n0, strategies, model='RF', ratio=4, params=None):
    """Campaign r for each strategy, all from the same starting set. best_pct: best found so far, % of the pool maximum."""
    holds = data['holds']
    pool = holds[holds.voltage.round(1) == voltage]
    ids, y = pool.exp_id.values, pool.set_index('exp_id').current
    all_settings = data['settings'].loc[holds.exp_id.unique(), SETTINGS].values
    start = [int(e) for e in np.random.default_rng(7000 + r).choice(ids, n0, replace=False)]
    rows = []
    for strategy in strategies:
        base, _, generator = strategy.partition('+')
        measured = list(start)
        rng = np.random.default_rng(7100 + r)
        for step in range(STEPS + 1):
            rows.append({'campaign': r, 'strategy': strategy, 'step': step, 'selected': measured[-1] if step else -1,
                         'best_pct': 100 * y.loc[measured].max() / y.max()})
            rest = [e for e in ids if e not in measured]
            if step == STEPS or not rest:
                break
            if base == 'random':
                measured.append(int(rng.choice(rest)))
                continue
            train = holds[holds.exp_id.isin(measured)]
            if generator:
                synthetic = GENERATORS[generator](data, measured, ratio * len(measured), 60000 + 100 * r + step)
                train = pd.concat([train, synthetic], ignore_index=True)
            candidates = pool[pool.exp_id.isin(rest)]
            if base == 'gp':
                score = expected_improvement(train, candidates, voltage, all_settings)
            else:
                mean, sd = predict_trees(train, candidates, model, r, params)
                score = mean + sd if base == 'uncertainty' else mean
            best = np.flatnonzero(score >= score.max() - 1e-9)  # random tie-breaking
            measured.append(int(candidates.exp_id.values[int(rng.choice(best))]))
    return pd.DataFrame(rows)


def run(data, voltage, n0, strategies, campaigns=50, workers=None, **kwargs):
    f = partial(run_campaign, data=data, voltage=voltage, n0=n0, strategies=strategies, **kwargs)
    with ProcessPoolExecutor(workers or min(60, max(1, (os.cpu_count() or 2) - 1))) as pool:
        return pd.concat(pool.map(f, range(campaigns)), ignore_index=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--samples', required=True, help='CSV of the recorded samples (see preprocessing.py)')
    a.add_argument('--settings', required=True, help='CSV of the settings of each experiment')
    a.add_argument('--voltage', type=float, default=1.8, help='objective voltage (V)')
    a.add_argument('--start', type=int, default=10, help='number of starting experiments')
    a.add_argument('--model', choices=['RF', 'XGB'], default='RF')
    a.add_argument('--ratio', type=int, default=4, help='synthetic experiments per measured experiment')
    a.add_argument('--campaigns', type=int, default=50)
    a.add_argument('--workers', type=int)
    a.add_argument('--strategies', default='random,guided,guided+constrained,guided+unconstrained')
    a.add_argument('--out', default='campaigns.csv')
    o = a.parse_args()
    d = run(prepare(pd.read_csv(o.samples), pd.read_csv(o.settings)), o.voltage, o.start, o.strategies.split(','),
            campaigns=o.campaigns, workers=o.workers, model=o.model, ratio=o.ratio)
    d.to_csv(o.out, index=False)
    print(summary(d).to_string(index=False))
