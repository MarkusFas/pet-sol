#!/usr/bin/env python3
"""
Rows of the SI table of hydration-shell dynamics (tab:si-hbond-ratios), per salt (CaCl2, CsCl, MgCl2, NaCl) and model:
water-water H-bond relaxation tau_HB(shell) / tau_HB(bulk) for the cation and the Cl- first shell, and the water
mean residence time <tau> (ps) in the first shell of the cation and of Cl-.
tau_HB = int_0^100ps C(t) dt of the replica-pooled intermittent correlation (Luzar-Chandler criterion,
first-minimum shells, 0.1 ps), +- SEM of the per-replica ratios; same estimator as
make_high_conc_table.py used before the column was dropped from the main table.
Only the rows are written; table environment, caption and header stay in si-pdf.tex.
Input: 1M/results-v3-shellmin-lc/<model>/<salt>/hbond/HBL_*_intermittent_*.dat (mirror of ~/PET-SOL/high-conc/1M)
(read-only; hbond-final.py --hb-criterion luzar-chandler, 1M/run-shellmin-lc.sh).
<tau>: IMM survival function integrated as in the dilute scan, shell cutoff at the inflection of n(r) (first minimum
of r^2 g on the raw RDF), mean +- SEM over the ion instances of all replicas (1M/results-v3-mrt-cdf/<model>/<salt>/
mrt_<ion>_per_instance.csv, mirrored from PET-SOL, 1M/run-mrt-cdf.sh). Replicas in
plot_electrolyte_paper.EXCLUDE_REORIENTATION (PET-MAD-1.5-S NaCl replica 1, autoionized H3O+/OH- pair; one Cl-
there does not decay within the trajectory; PET-MAD-1.5-S CaCl2 replica 0, same) are left out, as for the reorientation.
MgCl2: the water survival function of the Mg2+ shell does not decay within the trajectories (all
instances not_decayed), so <tau> is not determined -> "--" (no footnote, user 2026-11-30).
Output: paper-tables/1M_hbond_ratios.tex
"""
from pathlib import Path

import numpy as np

import pandas as pd

from make_high_conc_table import MODELS, SALTS, pm
from plot_electrolyte_paper import EXCLUDE_REORIENTATION

HERE = Path(__file__).resolve().parent
R_HB = HERE / "1M" / "results-v3-shellmin-lc"   # mirror (from ~/PET-SOL/high-conc/1M, 2026-11-30)
OUT = HERE / "paper-tables" / "1M_hbond_ratios.tex"
R_MRT = HERE / "1M" / "results-v3-mrt-cdf"
POPULATIONS = ("cation_shell", "anion_shell")
DECIMALS = 2
DECIMALS_MRT = 1
LABEL = {}   # salt label overrides for this table (none; MgCl2 Mg-shell MRT footnote dropped 2026-11-30, user)


def ratio(mdir, sd, pop):
    """tau_HB pop / bulk from the pooled curves, SEM of the per-replica ratios."""
    d = R_HB / mdir / sd / "hbond"
    tau = lambda p, tag: np.trapezoid(*np.loadtxt(d / f"HBL_{p}_intermittent_{tag}.dat")[:, ::-1].T)
    reps = sorted(f.stem.rsplit("_", 1)[1] for f in d.glob("HBL_bulk_intermittent_rep*.dat"))
    r = [tau(pop, k) / tau("bulk", k) for k in reps]
    return tau(pop, "average") / tau("bulk", "average"), np.std(r, ddof=1) / np.sqrt(len(r))


def mrt(mdir, sd, ion):
    """<tau> mean +- SEM over the ion instances, excluded replicas dropped."""
    d = pd.read_csv(R_MRT / mdir / sd / f"mrt_{ion}_per_instance.csv")
    t = d[(d.status == "ok") & ~d.replica.isin(EXCLUDE_REORIENTATION.get((mdir, sd), set()))].mrt_imm
    if d.not_decayed.all():                       # Mg2+: no exchange within the trajectory -> not determined
        return np.nan, np.nan
    return t.mean(), t.std(ddof=1) / np.sqrt(len(t))


def main():
    lines = []
    for k, (sd, _, tlab, cat) in enumerate(SALTS):
        if k:
            lines.append(r"    \midrule")   # booktabs (paper commit 1735572)
        if sd in LABEL:
            tlab = LABEL[sd]
        lines.append(rf"    \multirow{{{len(MODELS)}}}{{*}}{{{tlab}}}")
        for mdir, _, lab in MODELS:
            cells = [pm(*ratio(mdir, sd, pop), DECIMALS) for pop in POPULATIONS]
            cells += [pm(*mrt(mdir, sd, ion), DECIMALS_MRT) for ion in (cat, "Cl")]
            lines.append(f"      & {lab} & " + " & ".join(cells) + r" \\")
    lines.append(r"    \bottomrule")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
