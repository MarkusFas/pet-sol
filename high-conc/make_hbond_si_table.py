#!/usr/bin/env python3
"""
Rows of the SI table of water-water H-bond relaxation (tab:si-hbond-ratios): tau_HB(shell) / tau_HB(bulk) for
the cation and the Cl- first shell, per salt (CaCl2, CsCl, NaCl) and model.
tau_HB = int_0^100ps C(t) dt of the replica-pooled intermittent correlation (Luzar-Chandler criterion,
first-minimum shells, 0.1 ps), +- SEM of the per-replica ratios; same estimator as
make_high_conc_table.py used before the column was dropped from the main table.
Only the rows are written; table environment, caption and header stay in si-pdf.tex.
Input: /home/fasching/PET-SOL/high-conc/1M/results-v3-shellmin-lc/<model>/<salt>/hbond/HBL_*_intermittent_*.dat
(read-only; hbond-final.py --hb-criterion luzar-chandler, 1M/run-shellmin-lc.sh).
Output: paper-tables/1M_hbond_ratios.tex
"""
from pathlib import Path

import numpy as np

from make_high_conc_table import MODELS, SALTS, pm

HERE = Path(__file__).resolve().parent
R_HB = Path("/home/fasching/PET-SOL/high-conc/1M/results-v3-shellmin-lc")
OUT = HERE / "paper-tables" / "1M_hbond_ratios.tex"
POPULATIONS = ("cation_shell", "anion_shell")
DECIMALS = 2


def ratio(mdir, sd, pop):
    """tau_HB pop / bulk from the pooled curves, SEM of the per-replica ratios."""
    d = R_HB / mdir / sd / "hbond"
    tau = lambda p, tag: np.trapezoid(*np.loadtxt(d / f"HBL_{p}_intermittent_{tag}.dat")[:, ::-1].T)
    reps = sorted(f.stem.rsplit("_", 1)[1] for f in d.glob("HBL_bulk_intermittent_rep*.dat"))
    r = [tau(pop, k) / tau("bulk", k) for k in reps]
    return tau(pop, "average") / tau("bulk", "average"), np.std(r, ddof=1) / np.sqrt(len(r))


def main():
    lines = []
    for k, (sd, _, tlab, _) in enumerate(SALTS):
        if k:
            lines.append(r"    \hline")
        lines.append(rf"    \multirow{{{len(MODELS)}}}{{*}}{{{tlab}}}")
        for mdir, _, lab in MODELS:
            cells = [pm(*ratio(mdir, sd, pop), DECIMALS) for pop in POPULATIONS]
            lines.append(f"      & {lab} & " + " & ".join(cells) + r" \\")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
