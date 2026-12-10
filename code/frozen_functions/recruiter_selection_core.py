"""Functions and constants copied verbatim from a frozen analysis script (no edits).

Source script SHA-256: a22be55811a105cfc2dc287cf13d4ff710a0c661bed4135fd324449ed7f08cd7
Source script name: run_selection_followup.py
Copied names (with dependencies): CONTRASTS, bootstrap
Only the definitions below were copied; file paths, I/O and pipeline code of the source script were not.
"""
import hashlib
import numpy as np


R = 10_000


SEED = 20261109


CONTRASTS = {
    'MB-FB': {'MB': 1, 'FB': -1},
    'MH-FH': {'MH': 1, 'FH': -1},
    'MT-FT': {'MT': 1, 'FT': -1},
    'MH-MB': {'MH': 1, 'MB': -1},
    'MT-MB': {'MT': 1, 'MB': -1},
    'FH-FB': {'FH': 1, 'FB': -1},
    'FT-FB': {'FT': 1, 'FB': -1},
}


def child_seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(f'{SEED}|{key}'.encode()).digest()[:8], 'big') % (2**63 - 1)


def bootstrap(values: np.ndarray, key: str) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return {'estimate': np.nan, 'ci_low': np.nan, 'ci_high': np.nan, 'N_blocks': 0,
                'blocks_lost': 105, 'R': R, 'seed': child_seed(key)}
    rng = np.random.default_rng(child_seed(key))
    idx = rng.integers(0, n, size=(R, n))
    reps = values[idx].mean(axis=1)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {'estimate': float(values.mean()), 'ci_low': float(lo), 'ci_high': float(hi),
            'N_blocks': int(n), 'blocks_lost': int(105 - n), 'R': R, 'seed': child_seed(key)}
