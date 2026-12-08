"""Extra sEMG features (기민 제안, 2026-12-04) and selectable feature sets.

Added on top of 준영's 24-feature pipeline (jun0604/medical_ai_lecture).
- Extra features are computed per 100 ms window from the preprocessed EMG only
  (no heel-Z, no population fitting), for TA and GAS separately.
- The classifier feature set is chosen with the environment variable
  FES_FEATURE_SET (default 'full24' = 준영's original 24 features).
"""
import os
import numpy as np
import pandas as pd

EPS = 1e-12
SUBRMS_LAST_FRACTION = 0.25   # last 25 ms vs first 75 ms of a 100 ms window (= 50/150 of 200 ms)
AR_ORDER = 4

EXTRA_FEATURES = []
for _m in ('TA', 'GAS'):
    EXTRA_FEATURES += [f'SubRMSRatio_{_m}'] + [f'AR{k}_{_m}' for k in range(1, AR_ORDER + 1)] \
                      + [f'HjorthMob_{_m}', f'HjorthComp_{_m}']


def _subrms_ratio(x):
    n = x.shape[1]
    cut = n - max(1, int(round(n * SUBRMS_LAST_FRACTION)))
    first = np.sqrt(np.mean(x[:, :cut] ** 2, axis=1))
    last = np.sqrt(np.mean(x[:, cut:] ** 2, axis=1))
    return np.log((last + EPS) / (first + EPS))


def _ar_coefficients(x, order=AR_ORDER):
    """Yule-Walker AR(order) per window, sign convention x[n] = -sum a_k x[n-k] + w[n]."""
    x = x - x.mean(axis=1, keepdims=True)
    n = x.shape[1]
    r = np.stack([np.sum(x[:, :n - k] * x[:, k:], axis=1) / n for k in range(order + 1)], axis=1)
    idx = np.abs(np.subtract.outer(np.arange(order), np.arange(order)))
    R = r[:, idx] + EPS * np.eye(order)[None]          # (W, order, order) Toeplitz
    phi = np.linalg.solve(R, r[:, 1:order + 1, None])[..., 0]
    a = -phi
    a[r[:, 0] <= EPS] = np.nan                          # flat window: undefined
    return a


def _hjorth(x):
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    s0, s1, s2 = x.std(axis=1), d1.std(axis=1), d2.std(axis=1)
    mob = s1 / np.where(s0 > EPS, s0, np.nan)
    comp = (s2 / np.where(s1 > EPS, s1, np.nan)) / mob
    return mob, comp


def extra_features(ta, gas):
    """ta, gas: (windows, samples) preprocessed EMG. Returns DataFrame[EXTRA_FEATURES]."""
    cols = {}
    for name, x in (('TA', np.asarray(ta, float)), ('GAS', np.asarray(gas, float))):
        cols[f'SubRMSRatio_{name}'] = _subrms_ratio(x)
        a = _ar_coefficients(x)
        for k in range(AR_ORDER):
            cols[f'AR{k + 1}_{name}'] = a[:, k]
        mob, comp = _hjorth(x)
        cols[f'HjorthMob_{name}'] = mob
        cols[f'HjorthComp_{name}'] = comp
    return pd.DataFrame(cols)[EXTRA_FEATURES]


# ---- feature sets -------------------------------------------------------------
FULL24 = ['RMS_TA', 'WL_TA', 'RMS_Slope_TA', 'RMS_GAS', 'WL_GAS', 'RMS_Slope_GAS',
          'CoactivationDifference_TA_GAS',
          'Velocity_Slope', 'CurrentHeight', 'CurrentJerk', 'CurrentAcceleration',
          'NKPR', 'Absolute_NKPR', 'NKPR_Slope',
          'PPTS_Early', 'PPTS_Approaching', 'PPTS_TargetA', 'PPTS_TargetB', 'PPTS_TargetDistance_Slope',
          'NST_Magnitude', 'NST_Angle', 'NST_Speed', 'NST_AngularVelocity', 'NST_Curvature']
# Heel-Z dependent: Z branch (4) + NKPR (heel velocity residual, 3) + PPTS (templates include Z, 5)
Z_DEPENDENT = FULL24[7:19]
EMG12 = [f for f in FULL24 if f not in Z_DEPENDENT]

B = {
    'TA': ['RMS_TA', 'WL_TA', 'RMS_Slope_TA'],
    'GAS': ['RMS_GAS', 'WL_GAS', 'RMS_Slope_GAS'],
    'Coordination': ['CoactivationDifference_TA_GAS'],
    'Z': ['Velocity_Slope', 'CurrentHeight', 'CurrentJerk', 'CurrentAcceleration'],
    'NKPR': ['NKPR', 'Absolute_NKPR', 'NKPR_Slope'],
    'PPTS': ['PPTS_Early', 'PPTS_Approaching', 'PPTS_TargetA', 'PPTS_TargetB', 'PPTS_TargetDistance_Slope'],
    'NST': ['NST_Magnitude', 'NST_Angle', 'NST_Speed', 'NST_AngularVelocity', 'NST_Curvature'],
}
GROUP_OF = {f: g for g, fs in B.items() for f in fs}
GROUP_OF.update({f: 'Kimin' for f in EXTRA_FEATURES})


def _cat(*names):
    return [f for n in names for f in B[n]]


FEATURE_SETS = {
    # 2026-12-04 first ablation
    'full24': FULL24,
    'emg12': EMG12,
    'z12': Z_DEPENDENT,
    'full24_kimin': FULL24 + EXTRA_FEATURES,
    'emg12_kimin': EMG12 + EXTRA_FEATURES,
    # 2026-12-04 Junyoung's 8 combinations (numbered as in his message)
    'c1_z4': _cat('Z'),
    'c2_emg12': _cat('TA', 'GAS', 'Coordination', 'NST'),
    'c3_base11': _cat('TA', 'GAS', 'Coordination', 'Z'),
    'c4_base_nkpr14': _cat('TA', 'GAS', 'Coordination', 'Z', 'NKPR'),
    'c5_base_ppts16': _cat('TA', 'GAS', 'Coordination', 'Z', 'PPTS'),
    'c6_base_nst16': _cat('TA', 'GAS', 'Coordination', 'Z', 'NST'),
    'c7_z_fusion12': _cat('Z', 'NKPR', 'PPTS'),
    'c8_full24': _cat('TA', 'GAS', 'Coordination', 'Z', 'NKPR', 'PPTS', 'NST'),
}
COMBOS8 = [k for k in FEATURE_SETS if k.startswith('c')]


def selected_features(all_features):
    name = os.environ.get('FES_FEATURE_SET', 'full24')
    if name not in FEATURE_SETS:
        raise ValueError(f'Unknown FES_FEATURE_SET={name}; choose from {sorted(FEATURE_SETS)}')
    feats = FEATURE_SETS[name]
    missing = [f for f in feats if f not in all_features]
    if missing:
        raise ValueError(f'Feature set {name} needs missing columns {missing}')
    return list(feats)
