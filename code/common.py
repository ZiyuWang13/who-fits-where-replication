"""Shared paths and helpers for the public reproduction code. All paths are relative to the repository root."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
RESULTS = REPO / "results"
FROZEN = Path(__file__).resolve().parent / "frozen_functions"
INV_PROFILE = {"MB": "基础男", "MH": "努力男", "MT": "优秀男", "FB": "基础女", "FH": "努力女", "FT": "优秀女"}   # internal labels used by frozen code


def frozen(name: str):
    """Import a module of verbatim frozen analysis functions."""
    spec = importlib.util.spec_from_file_location(name, FROZEN / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def data(path: str, **kw) -> pd.DataFrame:
    return pd.read_csv(DATA / path, **kw)


def out(df: pd.DataFrame, study: str, name: str) -> pd.DataFrame:
    d = RESULTS / study
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=False)
    return df


def holm(p):
    """Holm step-down with running maximum (same rule as the frozen analyses)."""
    p = np.asarray(p, float); o = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1, (len(p) - np.arange(len(p))) * p[o]))
    r = np.empty(len(p)); r[o] = adj
    return r


def profile_terms(profile: pd.Series):
    male = profile.str[0].eq("M").astype(float).to_numpy()
    hard = profile.str[1].eq("H").astype(float).to_numpy()
    tal = profile.str[1].eq("T").astype(float).to_numpy()
    return [np.ones(len(profile)), male, hard, tal, male * hard, male * tal]


def cell_design(c: pd.DataFrame, fe_cols, extra=None):
    """Design matrix: intercept, male, hardworking, talented, male x hardworking, male x talented,
    optional extra regressor, then dummy fixed effects (first sorted level dropped)."""
    cols = profile_terms(c.profile) + ([c[extra].to_numpy(float)] if extra else [])
    for fe in fe_cols:
        dm = pd.get_dummies(c[fe].astype(str), drop_first=True, dtype=float)
        cols += [dm[k].to_numpy() for k in dm]
    return np.column_stack(cols)


def cell_ols(c: pd.DataFrame, fe_cols, cluster: str, extra=None):
    """Row-level OLS with CR1 cluster-robust covariance, computed exactly from cell sufficient statistics.

    Every regressor is constant within a cell, so with n_c rows, wage sum S_c and sum of squares Q_c per cell:
    X'X = sum_c n_c x_c x_c', X'y = sum_c x_c S_c, the cluster score sum_i x_i e_i = x_c (S_c - n_c x_c'b),
    and RSS = sum_c (Q_c - 2 x_c'b S_c + n_c (x_c'b)^2). CR1 uses G/(G-1) * (N-1)/(N-k); t reference df = G - 1.
    Returns b, V, G, N, R^2.
    """
    X = cell_design(c, fe_cols, extra)
    n = c.n.to_numpy(float); S = c.wage_sum.to_numpy(float); Q = c.wage_sumsq.to_numpy(float)
    A = X.T @ (X * n[:, None]); b = np.linalg.lstsq(A, X.T @ S, rcond=None)[0]
    fit = X @ b; esum = S - n * fit
    inv = np.linalg.pinv(A); cl = c[cluster].astype(str).to_numpy(); ids = pd.unique(cl)
    G = len(ids); N = n.sum(); k = X.shape[1]
    meat = np.zeros((k, k))
    for g in ids:
        ix = cl == g; z = X[ix].T @ esum[ix]; meat += np.outer(z, z)
    V = inv @ meat @ inv * (G / (G - 1)) * ((N - 1) / (N - k))
    rss = float(np.sum(Q - 2 * fit * S + n * fit ** 2)); tss = float(Q.sum() - S.sum() ** 2 / N)
    return b, V, G, int(N), 1 - rss / tss


F1_VECTORS = {"MB-FB": {1: 1}, "MH-MB": {2: 1, 4: 1}, "MT-MB": {3: 1, 5: 1}, "FH-FB": {2: 1}, "FT-FB": {3: 1},
              "H×Gender": {4: 1}, "T×Gender": {5: 1}}   # frozen v2.1: H×Gender = (MH−MB)−(FH−FB); T×Gender = (MT−MB)−(FT−FB)


def contrasts(b, V, G, N, vectors, **extra):
    rows = []
    for name, v in vectors.items():
        a = np.zeros(len(b))
        for i, w in v.items():
            a[i] = w
        est = float(a @ b); se = float(np.sqrt(a @ V @ a)); crit = stats.t.ppf(.975, G - 1)
        rows.append({"contrast": name, "estimate": est, "se": se, "ci_low": est - crit * se, "ci_high": est + crit * se,
                     "p": float(2 * stats.t.sf(abs(est / se), G - 1)), "n_obs": N, "clusters": G, **extra})
    return rows
