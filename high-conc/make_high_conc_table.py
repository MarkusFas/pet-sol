#!/usr/bin/env python3
"""
Rows of the paper's 1 M summary table (tab:high-conc-summary) from the v3 results of the three models.
Only the rows are written; table environment, caption and header stay in body.tex (\\input{1M_solutions_summary}).

Columns per salt (CaCl2, CsCl, MgCl2, NaCl; all 2.5 ns per replica) and model (PET-MAD-1.5-S, PET-SOL-S, PET-SOL-S + D3) + one experiment row:
  D_cation, D_Cl, D_O   pooled MSD (20-250 ps), Yeh-Hummer corrected with the model's own pure-water
                        viscosity, +- replica and viscosity SEM (comparison_diffusivity.csv: D_msd_YH); experiment from
                        experimental_diffusivity_1M.csv (MgCl2 ions: Harris, 0.988 M point)
  Gamma                 KBI activity derivative (u2), molality scale, +- block SEM (comparison_activity.csv:
                        gamma_md_molality_mean); experiment: Pitzer at the simulated molality, mean over the models
  r_max, CN             cation-O first peak (three-bin parabolic vertex) and coordination number to the first
                        minimum (plot_electrolyte_paper.peak / cn_min), pooled RDF <cat>O.csv, +- SEM over the
                        12 block RDFs <cat>O_block*_rep*.csv (4 replicas x 3); experiment: r_max (EXP_RMAX) and
                        CN (EXP_CN) as the ranges of the diffraction/EXAFS values of the chloride solutions compiled
                        by Ohtaki & Radnai (r_max of Na+: and Galib et al.); helpers shared with plot_electrolyte_1M_panels.py (structure, EXP_RMAX)
  tau_reor ratio        water reorientation tau_mean(cation shell)/tau_mean(bulk) of C2(t), first-minimum shells,
                        replica means +- propagated SEM (plot_electrolyte_1M_panels.reorientation_cation_ratio,
                        results-v3-shellmin; PET-MAD-1.5-S NaCl replica 1 excluded)
Fixed decimals per column (DECIMALS); an uncertainty that rounds to zero is printed as "<0.01" (or "<0.1")
(as scan/make_paper_table.py).
Input: 1M/results-v3 (mirror of ~/PET-SOL/high-conc/1M/results-v3; from compile_comparison_1M.py,
scan.py RDFs) and results-v3-shellmin (water_reorientation.py). Output: paper-tables/1M_solutions_summary.tex
"""
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from plot_electrolyte_1M_panels import EXP_RMAX, EXP_RMAX_KEY, reorientation_cation_ratio, structure

HERE = Path(__file__).resolve().parent
R = HERE / "1M" / "results-v3"   # mirror of the files read here (from ~/PET-SOL/high-conc/1M, 2026-11-30)
OUT = HERE / "paper-tables" / "1M_solutions_summary.tex"

# model dir, comparison-csv label, table label
MODELS = [("pet-mad-1.5-s_40nn_nostress", "base (PET-MAD)", "PET-MAD-1.5-S"),
          ("pet_sol-s-best_nostress", "solvent (no D3)", "PET-SOL-S"),
          ("pet_sol-s-best_nostress_D3_r20", "solvent + D3", "PET-SOL-S + D3")]
# salt dir, comparison-csv label, table label, cation
# table rows in the order CsCl, NaCl, CaCl2, MgCl2
SALTS = [("CsCl1_1.0M", "CsCl", r"CsCl (Cs$^+$)", "Cs"),
         ("NaCl1_1.0M", "NaCl", r"NaCl (Na$^+$)", "Na"),
         ("CaCl2_1.0M", "CaCl$_2$", r"CaCl$_2$ (Ca$^{2+}$)", "Ca"),
         ("MgCl2_1.0M", "MgCl$_2$", r"MgCl$_2$ (Mg$^{2+}$)", "Mg")]
SPECIES = ("cation", "anion", "water")
DECIMALS = {"D": 2, "Gamma": 3, "r_max": 2, "CN": 1, "reor": 2}
EXP_D_CSV = HERE / "experimental_diffusivity_1M.csv"   # salt, species, D_exp (1e-9 m^2/s), bibkey
# experimental cation-O coordination number: range over the chloride solutions (Na+: NaCl rows) of
# Ohtaki & Radnai, Chem. Rev. 93, 1157 (1993), Tables 1 and 2
EXP_CN = {"CaCl2_1.0M": ("5.5--10", "ohtaki_structure_1993"),
          "CsCl1_1.0M": ("6--8", "ohtaki_structure_1993"),
          "MgCl2_1.0M": ("6--8.1", "ohtaki_structure_1993"),
          "NaCl1_1.0M": ("4--8", "ohtaki_structure_1993")}


def pm(x, s, nd):
    """$x \\pm s$ with nd decimals; s that rounds to zero -> {<}10^-nd; -- if x is missing."""
    if x is None or math.isnan(x):
        return "--"
    q = Decimal(1).scaleb(-nd)
    r = lambda v: Decimal(str(v)).quantize(q, ROUND_HALF_UP)
    if s is None or math.isnan(s):
        return f"${r(x)}$"
    se = f"{{<}}{q}" if r(s) == 0 else f"{r(s)}"
    return f"${r(x)} \\pm {se}$"


def exp_cell(v, key, notes, nd):
    """Experimental cell with its source as a superscript reference number directly in the cell
    (\\textsuperscript{\\citenum{key}}; key may be a comma-separated list). notes is unused (kept for the call sites)."""
    if v is None or (not isinstance(v, str) and math.isnan(v)):
        return "--"
    cell = v if isinstance(v, str) else f"${v:.{nd}f}$"
    if not isinstance(key, str):
        return cell
    return cell + rf"\textsuperscript{{\citenum{{{key}}}}}"


def main():
    dif = pd.read_csv(R / "comparison_diffusivity.csv")
    act = pd.read_csv(R / "comparison_activity.csv")
    act = act[act.weight_type == "u2"]
    dexp = pd.read_csv(EXP_D_CSV).set_index(["salt", "species"])
    lines, notes = [], []
    for k, (sd, slab, tlab, cat) in enumerate(SALTS):
        if k:
            lines.append(r"    \midrule")   # booktabs (paper commit 1735572)
        lines.append(rf"    \multirow{{{len(MODELS) + 1}}}{{*}}{{{tlab}}}")
        for mdir, mlab, lab in MODELS:
            d = dif[(dif.salt == slab) & (dif.model == mlab)].set_index("species")
            a = act[(act.salt == slab) & (act.model == mlab)].iloc[0]
            rm, srm, cn, scn = structure(mdir, sd, cat)
            cells = [pm(d.loc[sp, "D_msd_YH"], d.loc[sp, "D_msd_YH_err"], DECIMALS["D"])
                     for sp in SPECIES]
            cells += [pm(a.gamma_md_molality_mean, a.gamma_md_molality_sem, DECIMALS["Gamma"]),
                      pm(rm, srm, DECIMALS["r_max"]), pm(cn, scn, DECIMALS["CN"]),
                      pm(*reorientation_cation_ratio(mdir, sd), DECIMALS["reor"])]
            lines.append(f"      & {lab} & " + " & ".join(cells) + r" \\")
        exp = [exp_cell(dexp.D_exp.get((sd, sp), np.nan), dexp.bibkey.get((sd, sp)), notes, DECIMALS["D"])
               for sp in SPECIES]
        exp += [f"${act[act.salt == slab].gamma_exp.mean():.{DECIMALS['Gamma']}f}$",
                exp_cell("{:.2f}--{:.2f}".format(*EXP_RMAX[sd]), EXP_RMAX_KEY[sd], notes, DECIMALS["r_max"])
                if sd in EXP_RMAX else "--",
                exp_cell(*EXP_CN[sd], notes, 0) if sd in EXP_CN else "--", "--"]
        lines.append("      & experiment & " + " & ".join(exp) + r" \\")
    lines.append(r"    \bottomrule")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({sum(l.endswith(chr(92) * 2) for l in lines)} rows)")


if __name__ == "__main__":
    main()
