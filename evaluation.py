"""Statistics of the campaigns (Section 2.5)."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def experiments_needed(d, criterion=90.0, steps=30):
    """Experiments added until the criterion (% of the best) is reached; steps + 1 if never."""
    reached = d[d.best_pct >= criterion - 1e-9].groupby(['campaign', 'strategy']).step.min().unstack()
    return reached.reindex(index=sorted(d.campaign.unique()), columns=list(d.strategy.unique())).fillna(steps + 1)


def saving(needed, strategy, baseline, resamples=5000):
    """Paired over the campaigns: mean saving, bootstrap 95% CI, Wilcoxon signed-rank p."""
    x = (needed[baseline] - needed[strategy]).values
    rng = np.random.default_rng(0)
    means = [rng.choice(x, len(x)).mean() for _ in range(resamples)]
    return {'saved': x.mean(), 'ci_low': np.quantile(means, 0.025), 'ci_high': np.quantile(means, 0.975),
            'saved_pct': 100 * x.mean() / needed[baseline].mean(), 'p': wilcoxon(x)[1] if x.any() else np.nan}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adjusted


def random_choice(y, n0, criterion=90.0, steps=30, draws=200000, seed=0):
    """Mean number needed by random choice; y = current density of the pool at the objective voltage."""
    qualifies = np.asarray(y) >= criterion / 100 * np.max(y)
    rng = np.random.default_rng(seed)
    first = np.array([np.argmax(qualifies[rng.permutation(len(qualifies))]) for _ in range(draws)])
    return np.where(first < n0, 0, np.minimum(first - n0 + 1, steps + 1)).mean()


def summary(d):
    needed, rows = experiments_needed(d), []
    for s in needed:
        base = s.partition('+')[0]
        row = {'strategy': s, 'experiments_to_90pct': needed[s].mean()}
        if base != s and base in needed:
            row.update(saving(needed, s, base))
        rows.append(row)
    return pd.DataFrame(rows).round(3)
