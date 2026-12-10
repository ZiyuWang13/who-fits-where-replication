"""Functions and constants copied verbatim from a frozen analysis script (no edits).

Source script SHA-256: 5db3568d3a9d64ea06183805df80739892601ff024d5524761fc20e499347c7d
Source script name: run_study1_phaseB_v21.py
Copied names (with dependencies): BOOT, CN_TO_CODE, F1, GROUPS, SEED, bootstrap_values, holm, pairwise_frame
Only the definitions below were copied; file paths, I/O and pipeline code of the source script were not.
"""
import numpy as np


GROUPS = ["MB", "MH", "MT", "FB", "FH", "FT"]


CN_TO_CODE = {"基础男":"MB", "努力男":"MH", "优秀男":"MT", "基础女":"FB", "努力女":"FH", "优秀女":"FT"}


SEED = 20261109


BOOT = 10_000


F1 = ["MB-FB", "MH-MB", "MT-MB", "FH-FB", "FT-FB", "H×Gender", "T×Gender"]


CONTRAST_COEF = {
    "MB-FB": {"MB":1,"FB":-1}, "MH-MB":{"MH":1,"MB":-1}, "MT-MB":{"MT":1,"MB":-1},
    "FH-FB":{"FH":1,"FB":-1}, "FT-FB":{"FT":1,"FB":-1},
    "H×Gender":{"MH":1,"MB":-1,"FH":-1,"FB":1},
    "T×Gender":{"MT":1,"MB":-1,"FT":-1,"FB":1},
}


def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = np.isfinite(p)
    if not ok.any(): return out
    idx = np.flatnonzero(ok); order = idx[np.argsort(p[idx], kind="stable")]
    adj = np.maximum.accumulate(np.minimum(1.0, (len(order)-np.arange(len(order))) * p[order]))
    out[order] = adj; return out


def contrast(values: dict[str,float], name: str) -> float:
    return float(sum(values.get(g, np.nan) * c for g,c in CONTRAST_COEF[name].items()))


def bootstrap_values(values, statistic, seed, B=BOOT):
    arr=np.asarray(values); n=len(arr); rng=np.random.default_rng(seed)
    out=np.empty(B)
    for i in range(B): out[i]=statistic(arr[rng.integers(0,n,n)])
    lo,hi=np.quantile(out,[.025,.975]); le=(1+np.sum(out<=0))/(B+1); ge=(1+np.sum(out>=0))/(B+1)
    pv=min(1.0,2*min(le,ge))
    return float(lo),float(hi),float(pv),float(out.mean()),float(out.std(ddof=1)),out


def pairwise_frame(wide, name):
    return np.array([contrast(row.to_dict(),name) for _,row in wide.iterrows()],float)
