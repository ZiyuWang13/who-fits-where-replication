"""Functions and constants copied verbatim from a frozen analysis script (no edits).

Source script SHA-256: 3371adbb9bfbd84652ffbae426dfbd7a899c718c6a54b9575642c627c8a5c97b
Source script name: occupational_alignment_analysis.py
Copied names (with dependencies): CONTRASTS, PROFILES, STAGES, contrast_summary, profile_summary
Only the definitions below were copied; file paths, I/O and pipeline code of the source script were not.
"""
import hashlib, json, platform, sys
import numpy as np


BASE_SEED = 20261120


BOOT_R = 10_000


STAGES = ["0.Setup", "1.Submit", "1.1 After Submit", "2.Submit", "2.1 After Submit"]


PROFILES = ["MB", "MH", "MT", "FB", "FH", "FT"]


CONTRASTS = {
    "MB-FB": ("MB", "FB"), "MH-FH": ("MH", "FH"), "MT-FT": ("MT", "FT"),
    "MH-MB": ("MH", "MB"), "MT-MB": ("MT", "MB"), "FH-FB": ("FH", "FB"), "FT-FB": ("FT", "FB"),
    "H_gender": ("MH-FH", "MB-FB"), "T_gender": ("MT-FT", "MB-FB"), "H_minus_T_gender": ("MH-FH", "MT-FT"),
}


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256("|".join([str(BASE_SEED),*map(str,parts)]).encode()).digest()[:8],"big")%(2**63-1)


def ci(values,key):
    x=np.asarray(values,dtype=float); x=x[np.isfinite(x)]; n=len(x)
    if not n: return np.nan,np.nan,np.nan,0
    rng=np.random.default_rng(seed_for('bootstrap',*key)); idx=rng.integers(0,n,size=(BOOT_R,n)); bs=x[idx].mean(axis=1)
    return float(x.mean()),float(np.quantile(bs,.025)),float(np.quantile(bs,.975)),n


def profile_summary(cells, blocks, stage, profile, outcome):
    vals=[cells.get((b,stage,profile),{}).get(outcome,np.nan) for b in blocks]
    est,lo,hi,n=ci(vals,('profile',stage,profile,outcome)); return {'stage':stage,'stage_class':'primary' if stage in ['0.Setup','1.Submit'] else 'supplementary_post_application','comparison':profile,'outcome':outcome,'estimate':est,'ci_low':lo,'ci_high':hi,'n_blocks':n}


def contrast_summary(cells, blocks, stage, name, outcome):
    # Direct profile contrasts or differences of the same block-level profile contrasts.
    if name in ['H_gender','T_gender','H_minus_T_gender']:
        a,b=CONTRASTS[name]
        def pair(block,pair):
            x,y=pair.split('-'); return cells.get((block,stage,x),{}).get(outcome,np.nan)-cells.get((block,stage,y),{}).get(outcome,np.nan)
        vals=[]
        for block in blocks:
            if '-' in a and '-' in b: vals.append(pair(block,a)-pair(block,b))
    else:
        x,y=CONTRASTS[name]; vals=[cells.get((b,stage,x),{}).get(outcome,np.nan)-cells.get((b,stage,y),{}).get(outcome,np.nan) for b in blocks]
    est,lo,hi,n=ci(vals,('contrast',stage,name,outcome)); return {'stage':stage,'stage_class':'primary' if stage in ['0.Setup','1.Submit'] else 'supplementary_post_application','comparison':name,'outcome':outcome,'estimate':est,'ci_low':lo,'ci_high':hi,'n_blocks':n}
