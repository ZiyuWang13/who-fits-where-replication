"""Functions and constants copied verbatim from a frozen analysis script (no edits).

Source script SHA-256: 87c921a9f69d122c840553842170961e07a4bd1a0e31a6f67aa048abd72f2f9a
Source script name: run_results23_partB.py
Copied names (with dependencies): CONTRASTS, bootstrap, contrast_table
Only the definitions below were copied; file paths, I/O and pipeline code of the source script were not.
"""
import hashlib
import numpy as np
import pandas as pd


R = 10000


SEED = 20261109


CONTRASTS = {
    'MB-FB': {'MB': 1, 'FB': -1}, 'MH-FH': {'MH': 1, 'FH': -1}, 'MT-FT': {'MT': 1, 'FT': -1},
    'MH-MB': {'MH': 1, 'MB': -1}, 'MT-MB': {'MT': 1, 'MB': -1},
    'FH-FB': {'FH': 1, 'FB': -1}, 'FT-FB': {'FT': 1, 'FB': -1},
}


def child_seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(f'{SEED}|{key}'.encode()).digest()[:8], 'big') % (2**63 - 1)


def bootstrap(v: np.ndarray, key: str) -> dict:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {'estimate': np.nan, 'ci_low': np.nan, 'ci_high': np.nan, 'bootstrap_p': np.nan, 'N_blocks': 0, 'R': R, 'seed': child_seed(key)}
    rng = np.random.default_rng(child_seed(key))
    idx = rng.integers(0, len(v), size=(R, len(v)))
    b = v[idx].mean(axis=1)
    p = 2 * min((1 + np.sum(b <= 0)) / (R + 1), (1 + np.sum(b >= 0)) / (R + 1))
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {'estimate': float(v.mean()), 'ci_low': float(lo), 'ci_high': float(hi), 'bootstrap_p': float(min(1, p)), 'N_blocks': int(len(v)), 'R': R, 'seed': child_seed(key)}


def contrast_table(metrics: pd.DataFrame, value_cols: list[str], key_prefix: str, sample_label: str = 'primary') -> pd.DataFrame:
    rows = []
    for outcome in metrics.outcome.drop_duplicates():
        m = metrics[metrics.outcome.eq(outcome)]
        for col in value_cols:
            w = m.pivot(index='sample_id', columns='profile', values=col)
            for name, weights in CONTRASTS.items():
                need = list(weights)
                q = w[need].dropna()
                vals = sum(weights[p] * q[p] for p in need).to_numpy(float)
                b = bootstrap(vals, f'{key_prefix}|{sample_label}|{outcome}|{col}|{name}')
                b.update({'sample': sample_label, 'outcome': outcome, 'measure': col, 'contrast': name})
                rows.append(b)
    return pd.DataFrame(rows)
