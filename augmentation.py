"""Generators of synthetic experiments (Sections 2.2, 2.3) and feasibility checks (Section 2.6).

All generators take (data, parents, n, seed), with data from preprocessing.prepare(), and return a hold table.
"""
import numpy as np
import pandas as pd

from preprocessing import DISCRETE, INPUTS, RESOLUTION, SETTINGS, response

FIRST_ID = 100000
MIN_LENGTH_S = 4

# noise copies
NOISE = 0.05
BOUNDS = {'ptc_mg_cm2': (0.0, 3.0), 'flow_mL_min': (1.0, 60.0), 'urea_M': (0.0, 1.0)}


def round_to_resolution(x, setting):
    step = RESOLUTION[setting]
    return round(round(float(x) / step) * step, 6)


def mix_continuous(a, b, alpha, setting):
    # keep a parent value such as 0.33 M if the mix is within half a step of it
    x = alpha * a + (1 - alpha) * b
    nearest = min((a, b), key=lambda p: abs(x - p))
    return nearest if abs(x - nearest) <= RESOLUTION[setting] / 2 else round_to_resolution(x, setting)


def replay_hold(j0, length, decay):
    return [round(max(0.0, j0 * (1 + decay / 100 * t)), 4) for t in range(int(length) + 1)]


def _table(seconds, settings):
    seconds = pd.DataFrame(seconds, columns=['exp_id', 'voltage', 'second', 'current'])
    settings = pd.DataFrame(settings).set_index('exp_id')
    return response(seconds, settings)


def constrained(data, parents, n, seed):
    """Constrained augmentation: discrete settings copied from one parent, continuous settings mixed and rounded,
    J0 and hold length mixed at each common voltage, decay rate copied from one parent."""
    main = np.random.RandomState(seed)
    curve_rng = np.random.default_rng(seed + 1)
    copy_rng = np.random.default_rng(seed + 2)
    settings, profiles = data['settings'], data['profiles']
    pairs = [(a, b) for i, a in enumerate(parents) for b in parents[i + 1:]
             if set(profiles[a]) & set(profiles[b])]
    if not pairs:
        raise ValueError('no two parents share a voltage')
    main.shuffle(pairs)
    seconds, new_settings = [], []
    for i in range(n):
        a, b = pairs[i % len(pairs)]
        pa, pb, sa, sb = profiles[a], profiles[b], settings.loc[a], settings.loc[b]
        alpha, e = main.uniform(0.1, 0.9), FIRST_ID + i
        for v in sorted(set(pa) & set(pb)):
            j0 = alpha * pa[v][0] + (1 - alpha) * pb[v][0]
            length = max(alpha * pa[v][1] + (1 - alpha) * pb[v][1], MIN_LENGTH_S)
            decay = pa[v][2] if curve_rng.random() < alpha else pb[v][2]
            seconds += [(e, v, t, j) for t, j in enumerate(replay_hold(j0, length, decay))]
        row = {'exp_id': e}
        for c in SETTINGS:
            if c in DISCRETE:
                row[c] = sa[c] if copy_rng.random() < alpha else sb[c]
            else:
                row[c] = mix_continuous(sa[c], sb[c], alpha, c)
        new_settings.append(row)
    return _table(seconds, new_settings)


def _interpolate(data, parents, n, seed, copied):
    rng = np.random.default_rng(seed)
    holds, settings = data['holds'], data['settings']
    current = {e: holds[holds.exp_id == e].set_index('voltage').current for e in parents}
    rows = []
    for i in range(n):
        a, b = rng.choice(parents, 2, replace=False)
        alpha = rng.uniform(0, 1)
        sa, sb = settings.loc[a, SETTINGS].values, settings.loc[b, SETTINGS].values
        x = alpha * sa + (1 - alpha) * sb
        for c in copied:
            k = SETTINGS.index(c)
            x[k] = sa[k] if rng.random() < alpha else sb[k]
        for v in current[a].index.intersection(current[b].index):
            rows.append([FIRST_ID + i, *x, v, alpha * current[a][v] + (1 - alpha) * current[b][v]])
    return pd.DataFrame(rows, columns=['exp_id'] + INPUTS + ['current'])


def unconstrained(data, parents, n, seed):
    return _interpolate(data, parents, n, seed, copied=())


def copying_rule(data, parents, n, seed, copied=tuple(DISCRETE)):
    # Table S1: copied=('dry_cathode',) etc.
    return _interpolate(data, parents, n, seed, copied)


def noise_copies(data, parents, n, seed):
    """Copies of single experiments with noise on the continuous settings, J0 and the decay rate."""
    rng = np.random.RandomState(seed)
    settings, profiles = data['settings'], data['profiles']
    sd = {c: float(settings[settings.index.isin(parents)][c].std()) or 1.0 for c in RESOLUTION}
    # number the copies in random order
    ids = np.empty(n, int)
    ids[np.random.default_rng(seed).permutation(n)] = FIRST_ID + np.arange(n)
    parent_of = [p for k, p in enumerate(parents) for _ in range(n // len(parents) + (k < n % len(parents)))]
    seconds, new_settings = [], []
    for e, p in zip(ids, parent_of):
        row = {'exp_id': e}
        for c in SETTINGS:
            x = settings.loc[p, c]
            row[c] = x if c in DISCRETE else round_to_resolution(np.clip(x + rng.normal(0, NOISE * sd[c]), *BOUNDS[c]), c)
        for v, (j0, length, decay) in sorted(profiles[p].items()):
            j = max(0.0, j0 + rng.normal(0, NOISE * max(abs(j0) * 0.05, 1.0)))
            k = decay + rng.normal(0, abs(decay) * NOISE + 1e-4)
            seconds += [(e, v, t, x) for t, x in enumerate(replay_hold(j, max(length, MIN_LENGTH_S), k))]
        new_settings.append(row)
    return _table(seconds, new_settings)


GENERATORS = {'constrained': constrained, 'unconstrained': unconstrained, 'copying': copying_rule, 'noise': noise_copies}


def feasibility(synthetic, measured):
    """tested_settings: discrete settings all at tested levels; well_formed: the four conditions of Section 2.6."""
    limit, out = 1.2 * measured.current.max(), []
    for e, g in synthetic.groupby('exp_id'):
        g = g.sort_values('voltage')
        j = g.current.values
        tested = all(np.isclose(g[c].iloc[0], levels, atol=1e-6).any() for c, levels in DISCRETE.items())
        rises = np.all(np.diff(j) >= -np.maximum(5.0, 0.05 * np.abs(j[:-1])))
        low = np.all(np.abs(j[g.voltage.values <= 1.3]) < 20.0)
        out.append({'exp_id': e, 'tested_settings': tested, 'well_formed': bool(rises and low and j.min() >= -1.0 and j.max() <= limit)})
    return pd.DataFrame(out)
