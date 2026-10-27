#!/usr/bin/env python3
"""
Compare the first-shell MRT for the two shell cutoffs: g(r) inflection after the first peak (result-mrt-5ns/,
current paper) vs inflection of the running coordination number n(r) = first minimum of r^2 g(r)
(result-mrt-5ns-cdf/, Savoj et al. 2024 / Agnew et al. 2025). Per model and ion: cutoffs, <tau> = int C(t) dt
+- 5-block SEM, tau at C(t)=1/e, and the ratio new/old.
Output: compare_mrt_cutoffs.csv (+ printed table). Usage (from scan/): python compare_mrt_cutoffs.py
[--new result-mrt-5ns-cdf-raw --out compare_mrt_cutoffs_raw.csv] (n(r) inflection on the raw RDF).
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--new", default="result-mrt-5ns-cdf")
ap.add_argument("--out", default="compare_mrt_cutoffs.csv")
args = ap.parse_args()
OLD, NEW = HERE / "result-mrt-5ns", HERE / args.new
MODELS = {"PET-MAD-40nn-nostress": "PET-MAD-1.5-S", "PET-SOL-S-nostress": "PET-SOL-S",
          "PET-SOL-S-D3-nostress": "PET-SOL-S + D3"}
ORDER = "Li Na K Rb Cs Fr Be Mg Ca Sr Ba Ra F Cl Br I At La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split()


def summary(root, model, ion):
    f = root / model / ion / f"{ion}_mrt_summary.csv"
    return pd.read_csv(f).iloc[0] if f.is_file() else None


rows = []
for model, label in MODELS.items():
    for ion in ORDER:
        o, n = summary(OLD, model, ion), summary(NEW, model, ion)
        if o is None or n is None:
            continue
        rows.append(dict(model=label, ion=ion, rc_old=o.cutoff_A, rc_new=n.cutoff_A, src_new=n.cutoff_source,
                         tau_old=o.mrt_imm, sem_old=o.mrt_imm_sem, tau_new=n.mrt_imm, sem_new=n.mrt_imm_sem,
                         tau1e_old=o.tau_1e, tau1e_new=n.tau_1e, ratio=n.mrt_imm / o.mrt_imm))
df = pd.DataFrame(rows)
df.to_csv(HERE / args.out, index=False, float_format="%.4g")
with pd.option_context("display.max_rows", None, "display.width", 200):
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
