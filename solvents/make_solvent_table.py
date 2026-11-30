#!/usr/bin/env python3
"""
Rows of the paper's solvent table (tab:simulated_solvent_properties) from "Simulated Solvent Properties.csv".
Only the rows are written; the table environment, caption and header stay in body.tex (\\input{solvent_table}).

Columns: solvent (model), simulated density +- sigma_LLPR (LLPR committee uncertainty, density_eq24_std of the run's
density_reweight.npz, as parity_plots.py; runs without an LLPR evaluation fall back to the block standard error of the
CSV, marked by the footnote NO_LLPR_NOTE), experimental density, simulated viscosity +- block uncertainty,
experimental viscosity. The density block standard error (<= 0.003 g/cm^3) is printed by main() for comparison.
Simulated values are rounded to the first significant digit of their uncertainty;
experimental values are printed as in the CSV, with a table footnote where they are not at 298 K (EXP_NOTE).
Missing values: --.
Second table (paper-tables/solvent_table_exp330K.tex): the same simulated columns with the experimental values at
the simulation temperature, 330 K (exp330K/exp_330K.csv, make_exp_330K.py; CoolProp or DIPPR correlations; none for
EC and EMC -> --), notes EXP_NOTE_330.
Output: paper-tables/solvent_table.tex, paper-tables/solvent_table_exp330K.tex
"""
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import parity_plots as pp
from self_diffusion_vs_exp import build as build_diffusion

HERE = Path(__file__).resolve().parent
OUT = HERE / "paper-tables" / "solvent_table.tex"
OUT_330 = HERE / "paper-tables" / "solvent_table_exp330K.tex"
EXP_330_CSV = HERE / "exp330K" / "exp_330K.csv"

# model id -> suffix after the solvent name (no suffix: PET-SOL-S + D3, the default model of the table)
SUFFIX = {
    "pet-sol-d3": "",
    "pet-sol": r" (PET-SOL-S)",
    "pet-mad": r" (PET-MAD-1.5-S)",
    "pet-mad-d3": r" (PET-MAD-1.5-S + D3)",
}


# experimental values not at 298.15 K: solvent -> (density note, viscosity note); ethylene carbonate is solid
# at room temperature (see bulk_solvent_properties/bulk_solvent_properties.csv)
# one table footnote per solvent, defined at the viscosity and referenced at the density by its letter (as edited in
# the paper: Expt. density and viscosity share one note)
EXP_NOTE = {"Ethylene carbonate": r"Expt. at 313\,K."}
EXP_NOTE_330 = {"Diethyl ether": r"Saturated liquid (normal boiling point 307.6\,K)."}
NO_LLPR_NOTE = r"No LLPR evaluation; block standard error of the density."
# experimental self-diffusion coefficient at 330 K: exp_330K_kind -> table footnote (one note shared by all rows of
# that kind; \footnote at the first, its letter after)
D_NOTE_330 = {
    "scaled": r"Estimated from the 298\,K value, $D(330\,\mathrm{K}) = D(298\,\mathrm{K})\,(330/298.15)\,"
              r"\eta(298\,\mathrm{K})/\eta(330\,\mathrm{K})$, with the experimental viscosities.",
    "extrapolated": r"Extrapolated by 7\,K beyond the highest measured temperature (323\,K).",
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


def sig3(x):
    """Experimental value with at most 3 significant digits (half-up); '' if missing."""
    if math.isnan(x):
        return ""
    d = Decimal(repr(x))
    q = Decimal(1).scaleb(min(0, d.adjusted() - 2))
    return str(d.quantize(q, ROUND_HALF_UP)) if d.as_tuple().exponent < q.as_tuple().exponent else str(d)


def rows_tex(rows, unc, exp, notes, dif, d_notes, exp_d=True):
    """Table rows; exp: per row (expt. density, expt. viscosity, expt. D, D note key) as strings ('' = missing);
    notes: solvent -> one footnote shared by both experimental density/viscosity cells (letter at the density,
    \\footnote at the viscosity); dif: (solvent, model id) -> (D, sigma_D) of the simulation; d_notes: D note key ->
    footnote text, defined at its first row and referenced by its letter afterwards; exp_d=False leaves out the
    experimental D column (330 K table, user 2026-11-21: most 330 K values are only scaled from 298 K)."""
    model_id = pp.MODEL_ID
    lines = []
    n_notes = 0                                   # revtex letters table footnotes a, b, ... in order of appearance
    d_letter = {}
    for r, (rho_exp, eta_exp, d_exp, d_key), s_rho in zip(rows, exp, unc):
        llpr = r["density_err"]
        if math.isnan(llpr):
            n_notes += 1
            rho = pm(r["density"], s_rho) + rf"\footnote{{{NO_LLPR_NOTE}}}"
        else:
            rho = pm(r["density"], llpr)
        note_rho = note_eta = ""
        if r["solvent"] in notes and (rho_exp or eta_exp):
            n_notes += 1
            note_rho = rf"\textsuperscript{{{chr(ord('a') + n_notes - 1)}}}"
            note_eta = rf"\footnote{{{notes[r['solvent']]}}}"
        note_d = ""
        if exp_d and d_exp and d_key in d_notes:
            if d_key in d_letter:
                note_d = rf"\textsuperscript{{{d_letter[d_key]}}}"
            else:
                n_notes += 1
                d_letter[d_key] = chr(ord("a") + n_notes - 1)
                note_d = rf"\footnote{{{d_notes[d_key]}}}"
        D, sD = dif.get((r["solvent"], model_id[r["model"]]), (math.nan, math.nan))
        cells = [
            r["solvent"] + SUFFIX[model_id[r["model"]]],
            rho,
            f"${rho_exp}${note_rho}" if rho_exp else "--",
            pm(r["viscosity"], r["viscosity_err"]),
            f"${eta_exp}${note_eta}" if eta_exp else "--",
            pm(D, sD),
        ]
        if exp_d:
            cells.append(f"${d_exp}${note_d}" if d_exp else "--")
        lines.append("    " + " & ".join(cells) + r" \\")
    return lines


def main():
    rows = pp.load()
    with open(pp.CSV, newline="") as f:          # as typed in the CSV (parity_plots.load keeps only the LLPR sigma)
        raw = list(pp.csv.DictReader(f))
    unc = [pp.num(r["Density uncertainty"]) for r in raw]
    ok = [(u, r["density_err"]) for u, r in zip(unc, rows) if not math.isnan(r["density_err"])]
    print(f"density block SE max {max(u for u, _ in ok):.4f}, sigma_LLPR min {min(l for _, l in ok):.3f} g/cm3; "
          f"min ratio sigma_LLPR / SE {min(l / u for u, l in ok):.0f}")
    OUT.parent.mkdir(exist_ok=True)
    drows = build_diffusion(exclude=())                 # PET-MAD-1.5-S + D3 from NVT (self_diffusion_vs_exp)
    dif = {(d["solvent"], d["model"]): (d["D_YH_simeta"], d["D_YH_simeta_err"]) for d in drows}
    dexp = {d["solvent"]: d for d in drows}           # experimental values are per solvent
    nan = dict(D_exp_298K=math.nan, D_exp_330K=math.nan, exp_330K_kind="")
    exp_rt = [(e["Experimental density"], e["Experimental viscosity"],
               sig3(dexp.get(r["solvent"], nan)["D_exp_298K"]), "") for e, r in zip(raw, rows)]
    with open(EXP_330_CSV, newline="") as f:
        e330 = {r["Solvent"]: (r["Experimental density"], r["Experimental viscosity"]) for r in pp.csv.DictReader(f)}
    exp_330 = [(*e330.get(r["solvent"], ("", "")), sig3(dexp.get(r["solvent"], nan)["D_exp_330K"]),
                dexp.get(r["solvent"], nan)["exp_330K_kind"]) for r in rows]
    for out, exp, notes, d_notes, exp_d in ((OUT, exp_rt, EXP_NOTE, {}, True),
                                            (OUT_330, exp_330, EXP_NOTE_330, D_NOTE_330, False)):
        lines = rows_tex(rows, unc, exp, notes, dif, d_notes, exp_d)
        out.write_text("\n".join(lines + [r"    \bottomrule"]) + "\n")   # booktabs (paper commit 1735572)
        print(f"wrote {out} ({len(lines)} rows)")

if __name__ == "__main__":
    main()
