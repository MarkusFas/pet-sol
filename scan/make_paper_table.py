#!/usr/bin/env python3
"""
SI table of first-shell ion--O properties for all ions x models, from scan/paper-data (export_paper_data.py):
(paper notation, as in the PMF W(r): r_min = PMF minimum = first RDF peak, r_max = PMF barrier = first RDF minimum;
the code keeps the RDF names, so the code's r_max is the paper's r_min and vice versa)
r_max = argmin F, g_max, r_min (first RDF minimum = barrier top), g_min, dF +- committee sigma,
CN (integrated to r_min), r_c (inflection of the running coordination number n(r) = first minimum of r^2 g(r)
on the raw RDF, MRT shell), <tau> +- block SEM. r_max (three-bin parabolic
vertex), r_min and dF carry +- LLPR committee sigma; CN is given without uncertainty.
Output: si_table/scan_summary.tex (longtable, same layout as the paper's scan_summary.tex)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotstyle as ps
import paper_data

HERE = Path(__file__).resolve().parent
MODELS = ("pet-mad", "pet-sol", "pet-sol-d3")
HEADER = ("PET-MAD-1.5-S", "PET-SOL-S", "PET-SOL-S + D3")
ORDER = {
    "alkali": "Li Na K Rb Cs Fr", "alkaline_earth": "Be Mg Ca Sr Ba Ra", "halide": "F Cl Br I",   # At left out (user request 2026-11-20)
    "lanthanide": "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu",
}
T_MAX = 5000.0   # ps analysed
LOWER_BOUND = 0.5 * T_MAX   # <tau> above this: C(t) has not decayed within the trajectory -> lower bound only


def num(x, fmt):
    return "--" if x is None or not np.isfinite(x) else format(x, fmt)


def pm(x, s, fmt, sfmt=None, mark=""):
    if x is None or not np.isfinite(x):
        return "--"
    if s is None or not np.isfinite(s):
        return f"${format(x, fmt)}{mark}$"
    se = format(s, sfmt or fmt)
    if float(se) == 0:                         # sigma below the last digit shown, e.g. La r_max
        se = "{<}" + format(10 ** -int((sfmt or fmt)[1:-1]), sfmt or fmt)
    return f"${format(x, fmt)} \\pm {se}{mark}$"


def sig(x, n=3):
    """n significant digits (for g_min, which spans 1e-3 .. 1)."""
    if x is None or not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    return f"{x:.{n}g}" if x >= 1e-3 else f"{x:.1e}"


def tau(d):
    t, s = float(d["mrt_ps"]), float(d["mrt_sigma_ps"])
    if not np.isfinite(t):
        return "--"
    if t > LOWER_BOUND:                       # Be: C(t) has not decayed within the trajectory
        return f"$>{LOWER_BOUND / 1000:.1f}$\\,ns"
    fmt = ".2f" if t < 10 else (".1f" if t < 100 else ".0f")
    return pm(t, s, fmt)


def rows(d):
    """Table rows of one model/ion: r_max, r_min, dF +- LLPR committee sigma, <tau> +- block standard error."""
    g = lambda k: float(d[k]) if k in d else np.nan
    i = int(np.argmin(np.abs(d["r"] - g("r_max")))) if np.isfinite(g("r_max")) else None
    j = int(np.argmin(np.abs(d["r"] - g("r_min")))) if np.isfinite(g("r_min")) else None
    return {
        r"$r_\mathrm{min}=\arg\min W$ (\AA)": pm(g("r_max"), g("r_max_sigma_committee"), ".2f"),
        r"$g_\mathrm{max}=g(r_\mathrm{min})$": num(d["g"][i] if i is not None else np.nan, ".2f"),
        r"$r_\mathrm{max}=\arg\max W$ (\AA)": pm(g("r_min"), g("r_min_sigma_committee"), ".2f"),
        r"$g_\mathrm{min}=g(r_\mathrm{max})$": sig(d["g"][j] if j is not None else np.nan),
        r"$\Delta F$ ($k_\mathrm{B}T$)": pm(g("dF"), g("dF_sigma_committee"), ".2f"),
        r"CN (to $r_\mathrm{max}$)": num(g("cn"), ".1f"),
        r"$r_\mathrm{c}$, inflection of $n(r)$ (\AA)": num(g("mrt_cutoff_A"), ".2f"),
        r"$\langle\tau\rangle$ (ps)": tau(d),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(HERE / "paper-data-cdf-raw-win2"))   # MRT shell: first min of r^2 g(r); sigma(dF): +-2-bin window (dF_sigma_window.py)
    ap.add_argument("--out", default=str(HERE / "si_table" / "scan_summary.tex"))
    args = ap.parse_args()
    lines = [
        r"\begin{longtable}{@{}l r r r@{}}",
        r"\caption{First-shell ion--O properties across the three MLIP variants: position $r_\mathrm{min}$ "
        r"and height $g_\mathrm{max}$ of the first RDF peak (the minimum of the PMF, $\arg\min W$), position "
        r"$r_\mathrm{max}$ and height $g_\mathrm{min}$ of the following first minimum (the barrier top), "
        r"$\Delta F = k_\mathrm{B}T\ln(g_\mathrm{max}/g_\mathrm{min})$, the coordination number integrated to "
        r"$r_\mathrm{max}$, the shell boundary $r_\mathrm{c}$ used for the residence time (inflection point of the running "
        r"coordination number $n(r)$, i.e.\ the first minimum of $r^2 g(r)$), and "
        r"the mean residence time $\langle\tau\rangle$ with its standard error over five 1\,ns blocks. "
        r"$\langle\tau\rangle > 2.5$\,ns marks residence times beyond half of the 5\,ns trajectory, which are "
        r"lower bounds. "
        r"$\Delta F$ is not finite (--) where $g_\mathrm{min}=0$.} \label{tab:shell_summary} \\",
        r"\toprule", "Quantity & " + " & ".join(HEADER) + r" \\", r"\midrule", r"\endfirsthead",
        r"\multicolumn{4}{l}{\textit{(continued)}} \\", r"\toprule", "Quantity & " + " & ".join(HEADER) + r" \\",
        r"\midrule", r"\endhead", r"\midrule", r"\multicolumn{4}{r}{\textit{continued on next page}} \\",
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ]
    for cat, ions in ORDER.items():
        lines += [r"\midrule", r"\multicolumn{4}{l}{\textbf{%s}} \\" % ps.CATEGORY_STYLE[cat]["label"]]
        for i, ion in enumerate(ions.split()):
            cols = []
            for m in MODELS:
                try:
                    d = paper_data.load(m, ion, args.data_dir)
                except FileNotFoundError:
                    cols.append(None)
                    continue
                cols.append(rows(d))
            keys = next(c for c in cols if c).keys()
            # rule between ions; the first ion of a category follows the category's \midrule
            lines += [r"\cmidrule(lr){1-4}" if i else r"\addlinespace", r"\multicolumn{4}{l}{%s} \\" % ion]
            for k in keys:
                lines.append(k + " & " + " & ".join(c[k] if c else "--" for c in cols) + r" \\")
    lines.append(r"\end{longtable}")
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({sum(1 for l in lines if l.endswith(chr(92)*2))} rows)")


if __name__ == "__main__":
    main()
