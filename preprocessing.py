"""Cleaning of the voltage holds and the hold table used for modelling (Section 2.1).

samples:  exp_id, step_id, time_s, voltage_V, current_mA_cm2
settings: exp_id + SETTINGS
"""
import pandas as pd

# tested levels of the discrete settings
DISCRETE = {'membrane_um': (40.0, 50.0, 80.0), 'dry_cathode': (0.0, 1.0),
            'nicofe_mg_cm2': (0.0, 1.5), 'anode_um': (200.0, 300.0, 1000.0)}
# rounding step of the continuous settings
RESOLUTION = {'ptc_mg_cm2': 0.1, 'flow_mL_min': 0.5, 'urea_M': 0.05}

SETTINGS = ['ptc_mg_cm2', 'flow_mL_min', 'membrane_um', 'urea_M', 'dry_cathode', 'nicofe_mg_cm2', 'anode_um']
INPUTS = SETTINGS + ['voltage']

WINDOW_S = 6     # s, averaging window
V_MAX = 2.3      # V
MIN_J0 = 50.0    # mA cm-2, no decay rate below this


def clean(samples):
    """Drop the first sample of each hold (still the current of the previous step) and the last one (voltage may have
    switched already). Short holds lose only the first sample, or none."""
    s = samples.sort_values(['exp_id', 'step_id', 'time_s'], kind='mergesort').copy()
    hold = [s.exp_id, s.step_id]
    s['voltage'] = s.voltage_V.round(1).groupby(hold).transform(lambda v: v.mode().iloc[0])
    g = s.groupby(['exp_id', 'step_id'])
    position, n = g.cumcount(), g.time_s.transform('size')
    drop = ((position == 0) & (n >= 3)) | ((position == n - 1) & (n >= 4))
    return s[~drop]


def response(seconds, settings):
    """Mean current over the first 6 s of each hold; used for measured and synthetic holds."""
    s = seconds[(seconds.second < WINDOW_S) & (seconds.voltage <= V_MAX + 1e-9)]
    h = s.groupby(['exp_id', 'voltage'], as_index=False)['current'].mean()
    return h.join(settings[SETTINGS], on='exp_id')[['exp_id'] + INPUTS + ['current']]


def hold_profiles(cleaned):
    """{exp_id: {voltage: (J0, length in s, decay in %/s)}}"""
    out = {}
    for (e, _), h in cleaned.groupby(['exp_id', 'step_id']):
        if len(h) < 2:
            continue
        j, t = h.current_mA_cm2.values.astype(float), h.time_s.values.astype(float)
        j0, length = float(j[0]), float(t[-1] - t[0])
        decay = (j[-1] - j0) / j0 * 100 / length if j0 >= MIN_J0 and length > 0 else 0.0
        out.setdefault(int(e), {})[round(float(h.voltage.iloc[0]), 1)] = (j0, length, decay)
    return out


def prepare(samples, settings):
    settings = settings.drop_duplicates('exp_id').set_index('exp_id')[SETTINGS].astype(float)
    c = clean(samples[samples.exp_id.isin(settings.index)])
    start = c.groupby(['exp_id', 'step_id']).time_s.transform('min')
    seconds = pd.DataFrame({'exp_id': c.exp_id.astype(int), 'voltage': c.voltage, 'second': (c.time_s - start).astype(int),
                            'current': c.current_mA_cm2.astype(float)})
    return {'holds': response(seconds, settings), 'profiles': hold_profiles(c), 'settings': settings}
