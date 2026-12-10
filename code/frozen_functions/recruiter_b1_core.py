"""Functions and constants copied verbatim from a frozen analysis script (no edits).

Source script SHA-256: 103852d359b849d3f4c20b283e90729a01b5c484927d61e0aace05506cba56c4
Source script name: run_results23_linkage_and_b1.py
Copied names (with dependencies): bootstrap_contrast
Only the definitions below were copied; file paths, I/O and pipeline code of the source script were not.
"""
import hashlib
import numpy as np
import pandas as pd


R = 10000


BOOT_SEED = 20261109


def child_seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(f'{BOOT_SEED}|{key}'.encode()).digest()[:8], 'big') % (2**63 - 1)


def bootstrap_contrast(block_df: pd.DataFrame, contrast: str, n_blocks: int, n_profiles: int = 105, seed_key: str | None = None) -> dict:
    # block_df has one row per block and a column named contrast.
    v = pd.to_numeric(block_df[contrast], errors='coerce').dropna().to_numpy(float)
    key = seed_key or contrast
    if len(v) == 0:
        return {'estimate': np.nan, 'ci_low': np.nan, 'ci_high': np.nan, 'bootstrap_p': np.nan, 'N_blocks': 0, 'R': R, 'seed': child_seed(key)}
    rng = np.random.default_rng(child_seed(key))
    idx = rng.integers(0, len(v), size=(R, len(v)))
    b = v[idx].mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min((1 + np.sum(b <= 0)) / (R + 1), (1 + np.sum(b >= 0)) / (R + 1))
    return {'estimate': float(v.mean()), 'ci_low': float(lo), 'ci_high': float(hi), 'bootstrap_p': float(min(1.0, p)), 'N_blocks': int(len(v)), 'R': R, 'seed': child_seed(key)}
