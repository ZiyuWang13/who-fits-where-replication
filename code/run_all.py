"""Run every public analysis in order, then render Figures 2–5.

    python code/run_all.py            # analyses + figures (about 5–10 minutes; permutation tests dominate)
    python code/run_all.py --no-figures

Outputs are written to results/. Nothing outside the repository is read or written, and no network access is used.
"""
from __future__ import annotations

import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STEPS = ["study1_wage_and_accounting.py", "study1_sdr_alignment_keywords.py", "study1_recruiter.py", "study2_llm.py"]
FIGURES = ["figures/plot_fig2.py", "figures/plot_fig3.py", "figures/plot_fig4_fig5.py"]

if __name__ == "__main__":
    steps = STEPS + ([] if "--no-figures" in sys.argv else FIGURES)
    for s in steps:
        t = time.time(); print(f"running {s} ...", flush=True)
        runpy.run_path(str(HERE / s), run_name="__main__")
        print(f"  done in {time.time() - t:.0f}s", flush=True)
