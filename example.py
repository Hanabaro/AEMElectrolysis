"""Test run with made-up data (the measured data cannot be shared). The numbers mean nothing.
"""
import numpy as np
import pandas as pd

from augmentation import constrained, feasibility, unconstrained
from campaign import run
from evaluation import summary
from preprocessing import DISCRETE, prepare


def made_up_data(n=40, seed=1):
    rng = np.random.default_rng(seed)
    settings = pd.DataFrame({'exp_id': np.arange(1, n + 1), 'ptc_mg_cm2': rng.choice([0.5, 1.0, 2.0], n),
                             'flow_mL_min': rng.choice([5.0, 15.0, 30.0, 50.0], n), 'urea_M': rng.choice([0.0, 0.1, 0.5], n),
                             **{c: rng.choice(levels, n) for c, levels in DISCRETE.items()}})
    rows = []
    for s in settings.itertuples():
        scale = 300 * (1 + 0.2 * s.ptc_mg_cm2 + 0.01 * s.flow_mL_min - 0.005 * s.membrane_um - 0.2 * s.dry_cathode
                       + 0.2 * s.nicofe_mg_cm2) * rng.uniform(0.7, 1.3)
        for k, v in enumerate(np.round(np.arange(1.0, 2.21, 0.1), 1), 1):
            for t in range(12):
                j = scale * max(0.0, v - 1.4) ** 1.5 * (1 - 0.002 * t) + rng.normal(0, 0.3)
                rows.append((s.exp_id, k, 12 * k + t, v + rng.normal(0, 0.005), j))
    return pd.DataFrame(rows, columns=['exp_id', 'step_id', 'time_s', 'voltage_V', 'current_mA_cm2']), settings


if __name__ == '__main__':
    print('made-up data, not results of the paper')
    samples, settings = made_up_data()
    data = prepare(samples, settings)
    parents = [int(e) for e in data['settings'].index]
    for f in (constrained, unconstrained):
        c = feasibility(f(data, parents, 100, seed=0), data['holds'])
        print(f"{f.__name__:14s} tested settings {100 * c.tested_settings.mean():.0f}%, "
              f"also well formed {100 * (c.tested_settings & c.well_formed).mean():.0f}%")
    small = dict(n_estimators=100, max_depth=12, max_features='sqrt')  # 600 trees in the paper
    d = run(data, 1.8, 5, ['random', 'guided', 'guided+constrained', 'guided+unconstrained'], campaigns=8, params=small)
    print(summary(d).to_string(index=False))
