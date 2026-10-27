#!/usr/bin/env python3
"""
Rows of the paper's solvent table (tab:simulated_solvent_properties) from "Simulated Solvent Properties.csv".
Only the rows are written; the table environment, caption and header stay in body.tex (\\input{solvent_table}).

Columns: solvent (model), simulated density +- uncertainty, sigma_LLPR (density_eq24_std of the run's
density_reweight.npz, as parity_plots.py), experimental density, simulated viscosity +- uncertainty,
experimental viscosity. Simulated values are rounded to the first significant digit of their uncertainty;
experimental values are printed as in the CSV. Missing values: --.
Output: paper-tables/solvent_table.tex
"""
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import parity_plots as pp

HERE = Path(__file__).resolve().parent
OUT = HERE / "paper-tables" / "solvent_table.tex"

# model id -> suffix after the solvent name (no suffix: PET-SOL-S + D3, the default model of the table)
SUFFIX = {
    "pet-sol-d3": "",
    "pet-sol": r" (\textit{PET-SOL-S})",
    "pet-mad": r" (\textit{PET-MAD-1.5-S})",
    "pet-mad-d3": r" (\textit{PET-MAD-1.5-S + D3})",
}


def pm(x, s):
    """$x \\pm s$ with both rounded to the first significant digit of s; -- if x is missing."""
    if math.isnan(x):
        return "--"
    if math.isnan(s) or s <= 0:
        return f"${x}$"
    q = Decimal(1).scaleb(min(0, math.floor(math.log10(s))))      # half-up on the decimal value (1.025 -> 1.03)
    r = lambda v: Decimal(str(v)).quantize(q, ROUND_HALF_UP)
    return f"${r(x)} \\pm {r(s)}$"


def main():
    rows = pp.load()
    with open(pp.CSV, newline="") as f:          # as typed in the CSV (parity_plots.load keeps only the LLPR sigma)
        raw = list(pp.csv.DictReader(f))
    exp = [(r["Experimental density"], r["Experimental viscosity"]) for r in raw]
    unc = [pp.num(r["Density uncertainty"]) for r in raw]
    model_id = pp.MODEL_ID
    lines = []
    for r, (rho_exp, mu_exp), s_rho in zip(rows, exp, unc):
        llpr = r["density_err"]
        lines.append("    " + " & ".join([
            r["solvent"] + SUFFIX[model_id[r["model"]]],
            pm(r["density"], s_rho),
            "--" if math.isnan(llpr) else f"${llpr:.2f}$",
            f"${rho_exp}$" if rho_exp else "--",
            pm(r["viscosity"], r["viscosity_err"]),
            f"${mu_exp}$" if mu_exp else "--",
        ]) + r" \\")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(lines)} rows)")


if __name__ == "__main__":
    main()
