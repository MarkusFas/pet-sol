#!/usr/bin/env python3
"""
make_shell_summary_table.py -- RDF-only shell-structure summary table
across the ion scan: first- and second-shell peak position, shell
boundary, and coordination number, for every ion x all three MLIP model
variants. Reads only <ion>O.csv + system_info.txt (no MRT output).

First-shell boundary detection is a vendored copy of the inflection-point
method in mrt-scan-inflection.py's determine_shell_cutoff (same defaults,
same ION_CONFIG fallback table), so the numbers reported here are
consistent with what the MRT pipeline actually used as its cutoff, even
though this script never reads an MRT file.

Second-shell peak/boundary/coordination-number detection does not exist
anywhere else in the repo -- it's new here, built on the same
smoothing/inflection primitives with looser peak-finding thresholds
(second peaks are much weaker bumps than the first).

Usage:
    python make_shell_summary_table.py --rdf-root result \\
        --out-csv si_table/shell_summary.csv --out-tex si_table/shell_summary.tex
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

# --------------------------------------------------------------------------
# Model variants (display order in the output table). Same on-disk tags as
# scan/run-mrt.sh / scan/plot-mrt-rdf.sh.
# --------------------------------------------------------------------------
MODELS = [
    ("PET-MAD-40nn-nostress", "PET-MAD-1.5"),
    ("PET-SOL-S-nostress", "PET-SOL-S"),
    ("PET-SOL-S-D3-nostress", "PET-SOL-S-D3"),
]

# --------------------------------------------------------------------------
# Ion categories and within-category (periodic-table-ish) ordering.
# Matches the category membership in plot-mrt-rdf.py (ALKALI/ALKALINE_EARTH/
# HALIDE/LANTHANIDE), restricted to the 30 ions actually in the scan.
# --------------------------------------------------------------------------
CATEGORY_IONS = {
    "alkali": ["Li", "Na", "K", "Rb", "Cs"],
    "alkaline_earth": ["Be", "Mg", "Ca", "Sr", "Ba", "Ra"],
    "halide": ["F", "Cl", "Br", "I"],
    "lanthanide": ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
                   "Dy", "Ho", "Er", "Tm", "Yb", "Lu"],
}
CATEGORY_LABEL = {
    "alkali": "Alkali",
    "alkaline_earth": "Alkaline earth",
    "halide": "Halide",
    "lanthanide": "Lanthanide",
}
CATEGORY_OF = {ion: cat for cat, ions in CATEGORY_IONS.items() for ion in ions}
ALL_IONS = [ion for ions in CATEGORY_IONS.values() for ion in ions]

# --------------------------------------------------------------------------
# First-shell fallback cutoffs (Angstrom) -- vendored verbatim from
# mrt-scan-inflection.py's ION_CONFIG, used only when RDF-derived
# detection is unavailable or fails its sanity check.
# --------------------------------------------------------------------------
ION_CONFIG = {
    "Li": 2.7, "Na": 3.2, "K": 3.5, "Rb": 3.7, "Cs": 4.0, "Fr": 4.0,
    "F": 3.2, "Cl": 3.7, "Br": 4.0, "I": 4.8,
    "Be": 2.0, "Mg": 2.8, "Ca": 3.2, "Sr": 3.3, "Ba": 3.6, "Ra": 3.7,
    "La": 3.4, "Ce": 3.3, "Pr": 3.3, "Nd": 3.4, "Pm": 3.3, "Sm": 3.3,
    "Eu": 3.3, "Gd": 3.3, "Tb": 3.3, "Dy": 3.2, "Ho": 3.2, "Er": 3.2,
    "Tm": 3.2, "Yb": 3.2, "Lu": 3.0,
}


# ==========================================================================
# Vendored from mrt-scan-inflection.py (unchanged logic)
# ==========================================================================

def _smooth_rdf(r, g, sigma_A):
    """Gaussian-smooth g(r): zero-padded at r=0, edge-padded at r_max."""
    if sigma_A <= 0:
        return g
    from scipy.ndimage import gaussian_filter1d
    bin_width = r[1] - r[0]
    sigma_pts = max(sigma_A / bin_width, 1e-6)
    pad = int(np.ceil(sigma_pts * 4))
    g_left = np.zeros(pad)
    g_right = np.full(pad, g[-1])
    g_padded = np.concatenate([g_left, g, g_right])
    g_smooth_padded = gaussian_filter1d(g_padded, sigma=sigma_pts, mode="nearest")
    return g_smooth_padded[pad:-pad]


def _first_inflection_after_peak(r_s, g_s, imax):
    """First index/r past imax where the curvature flips concave-down ->
    concave-up (steepest-descent point on the peak's trailing edge)."""
    g_tail = g_s[imax:]
    r_tail = r_s[imax:]
    if len(g_tail) < 5:
        return None, None
    d2 = np.gradient(np.gradient(g_tail, r_tail), r_tail)
    sign = np.sign(d2)
    for i in range(1, len(sign) - 1):   # 1, as mrt-scan-inflection.py (narrow Be peak)
        if sign[i] < 0 and sign[i + 1] > 0:
            d2a, d2b = d2[i], d2[i + 1]
            ra, rb = r_tail[i], r_tail[i + 1]
            frac = -d2a / (d2b - d2a)
            r_cross = ra + frac * (rb - ra)
            return imax + i, r_cross
    return None, None


# ==========================================================================
# Coordination number, vendored from plot_compare_cn.py
# ==========================================================================

def coordination_number(r, g, rho):
    """N(r) = 4*pi*rho * cumulative_integral_0^r g(r') r'^2 dr'."""
    dr = r[1] - r[0]
    integrand = g * r ** 2 * dr
    return 4 * np.pi * rho * np.cumsum(integrand)


# ==========================================================================
# First shell: RDF-derived inflection cutoff + hardcoded-fallback sanity
# check, adapted from mrt-scan-inflection.py's determine_shell_cutoff to
# operate on already-loaded/smoothed arrays instead of re-reading a file.
# ==========================================================================

def find_first_shell(r_s, g_s, ion, min_height, prominence,
                      max_cutoff_A, max_shell_width_A):
    peaks, _ = find_peaks(g_s, height=min_height, prominence=prominence)
    if len(peaks) == 0:
        return None  # caller falls back to an all-None row

    imax = peaks[0]
    r_peak, g_peak = r_s[imax], g_s[imax]

    _, r_candidate = _first_inflection_after_peak(r_s, g_s, imax)
    fallback = ION_CONFIG[ion]
    if r_candidate is None:
        return dict(r_peak=r_peak, g_peak=g_peak, r_boundary=fallback,
                     source="fallback",
                     detail="no inflection point found after the first peak")

    shell_width = r_candidate - r_peak
    if r_candidate > max_cutoff_A:
        return dict(r_peak=r_peak, g_peak=g_peak, r_boundary=fallback,
                     source="fallback",
                     detail=f"inflection at r={r_candidate:.2f} A exceeds "
                             f"sanity ceiling {max_cutoff_A} A")
    if shell_width > max_shell_width_A:
        return dict(r_peak=r_peak, g_peak=g_peak, r_boundary=fallback,
                     source="fallback",
                     detail=f"first-shell width {shell_width:.2f} A exceeds "
                             f"sanity ceiling {max_shell_width_A} A")

    return dict(r_peak=r_peak, g_peak=g_peak, r_boundary=float(r_candidate),
                 source="rdf", detail=f"peak={r_peak:.2f} A, "
                                       f"boundary={r_candidate:.2f} A")


# ==========================================================================
# Second shell: new logic, not present anywhere else in the repo. Same
# smoothing/inflection machinery, looser peak-finding thresholds (second
# peaks are much weaker bumps), plus an extra width sanity check and a
# truncation check against the RDF's own r_max (rmax = box.min()/2 in
# scan.py, so it varies per box/ion).
# ==========================================================================

def find_second_shell(r_s, g_s, imax1, r_boundary1, r_max_data,
                       min_height, prominence, max_shell_width_A,
                       near_truncation_frac):
    # index of the first grid point at/after the first-shell boundary
    i0 = int(np.searchsorted(r_s, r_boundary1))
    if i0 >= len(r_s) - 5:
        return dict(r_peak=None, g_peak=None, r_boundary=None,
                     flag="near_truncation",
                     detail="first-shell boundary too close to RDF r_max "
                             "to search for a second peak")

    peaks2, _ = find_peaks(g_s[i0:], height=min_height, prominence=prominence)
    if len(peaks2) == 0:
        return dict(r_peak=None, g_peak=None, r_boundary=None,
                     flag="no_second_peak",
                     detail="no resolvable second peak at current thresholds")

    idx2 = i0 + peaks2[0]
    r_peak2, g_peak2 = r_s[idx2], g_s[idx2]

    _, r_boundary2 = _first_inflection_after_peak(r_s, g_s, idx2)
    if r_boundary2 is None:
        return dict(r_peak=r_peak2, g_peak=g_peak2, r_boundary=None,
                     flag="no_second_inflection",
                     detail=f"second peak found at r={r_peak2:.2f} A but no "
                             f"inflection point past it")

    shell2_width = r_boundary2 - r_peak2
    if shell2_width > max_shell_width_A:
        return dict(r_peak=r_peak2, g_peak=g_peak2, r_boundary=None,
                     flag="implausible_second_shell",
                     detail=f"second-shell width {shell2_width:.2f} A exceeds "
                             f"sanity ceiling {max_shell_width_A} A")

    flag = "ok"
    if r_boundary2 > near_truncation_frac * r_max_data:
        flag = "near_truncation"

    return dict(r_peak=float(r_peak2), g_peak=float(g_peak2),
                 r_boundary=float(r_boundary2), flag=flag,
                 detail=f"peak={r_peak2:.2f} A, boundary={r_boundary2:.2f} A")


# ==========================================================================
# Per (model, ion) row
# ==========================================================================

def load_rdf(rdf_root, model_tag, ion):
    csv_path = Path(rdf_root) / model_tag / ion / f"{ion}O.csv"
    if not csv_path.is_file():
        return None
    arr = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    r, g = arr[:, 0], arr[:, 1]
    return r, g


def load_rho_O(rdf_root, model_tag, ion):
    info_path = Path(rdf_root) / model_tag / ion / "system_info.txt"
    if not info_path.is_file():
        return None
    with open(info_path) as f:
        for line in f:
            key, _, val = line.partition("=")
            if key.strip() == "rho_O":
                return float(val.strip())
    return None


def analyze(rdf_root, model_tag, ion, args):
    loaded = load_rdf(rdf_root, model_tag, ion)
    if loaded is None:
        print(f"  [SKIP] {model_tag}/{ion}: {ion}O.csv not found")
        return None
    r, g = loaded
    rho_O = load_rho_O(rdf_root, model_tag, ion)
    if rho_O is None:
        print(f"  [SKIP] {model_tag}/{ion}: system_info.txt / rho_O missing")
        return None

    g_smooth = _smooth_rdf(r, g, args.smooth_sigma)
    mask = r >= args.r_min
    r_s, g_s = r[mask], g_smooth[mask]
    if len(r_s) < 3:
        print(f"  [SKIP] {model_tag}/{ion}: too few RDF points above "
              f"r_min={args.r_min}")
        return None

    first = find_first_shell(r_s, g_s, ion, args.min_height, args.prominence,
                              args.rdf_cutoff_max, args.rdf_cutoff_max_width)
    if first is None:
        print(f"  [WARN] {model_tag}/{ion}: no clear first peak found")
        row = dict(category=CATEGORY_OF[ion], ion=ion, model=model_tag,
                    r_peak1=None, g_peak1=None, r_boundary1=None,
                    cutoff_source1="none", cn1=None,
                    r_peak2=None, g_peak2=None, r_boundary2=None, cn2=None,
                    second_shell_flag="no_first_peak", footnotes="")
        return row

    N = coordination_number(r, g, rho_O)
    cn1 = float(np.interp(first["r_boundary"], r, N))

    r_max_data = float(r_s[-1])
    imax1 = int(np.searchsorted(r_s, first["r_peak"]))
    second = find_second_shell(r_s, g_s, imax1, first["r_boundary"], r_max_data,
                                args.second_min_height, args.second_prominence,
                                args.second_max_width, args.near_truncation_frac)
    cn2 = (float(np.interp(second["r_boundary"], r, N))
           if second["r_boundary"] is not None else None)

    footnotes = []
    if first["source"] == "fallback":
        footnotes.append("a")  # first-shell cutoff: hardcoded fallback, not RDF-derived
    if ion == "I":
        footnotes.append("b")  # hydration shell ill-defined / cutoff-sensitive
    if second["r_boundary"] is None:
        footnotes.append("c")  # no resolvable second shell
    elif second["flag"] == "near_truncation":
        footnotes.append("d")  # second-shell boundary near RDF truncation radius

    print(f"  [{model_tag:22s}] {ion:>3s}  first: {first['detail']} "
          f"(source={first['source']})  CN1={cn1:.2f}  "
          f"second: {second['detail']}"
          + (f"  CN2={cn2:.2f}" if cn2 is not None else ""))

    return dict(category=CATEGORY_OF[ion], ion=ion, model=model_tag,
                r_peak1=first["r_peak"], g_peak1=first["g_peak"],
                r_boundary1=first["r_boundary"], cutoff_source1=first["source"],
                cn1=cn1,
                r_peak2=second["r_peak"], g_peak2=second["g_peak"],
                r_boundary2=second["r_boundary"], cn2=cn2,
                second_shell_flag=second["flag"],
                footnotes="".join(footnotes))


# ==========================================================================
# LaTeX longtable, grouped by category, one block per ion (quantity rows x
# model columns) -- matches the pasted Paesani-style example layout.
# ==========================================================================

def fmt(x, decimals):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{decimals}f}"


def write_latex(df, models, out_path):
    model_tags = [m for m, _ in models]
    model_labels = [lbl for _, lbl in models]
    ncol = 1 + len(models)

    lines = []
    lines.append(r"% Auto-generated by make_shell_summary_table.py -- RDF-only shell")
    lines.append(r"% summary. Standalone table; not \input{}-ed into body.tex.")
    lines.append(r"\begin{longtable}{@{}l" + " r" * len(models) + r"@{}}")
    lines.append(r"\caption{First- and second-shell ion--O structural features "
                  r"(inflection-point shell boundary; coordination numbers are "
                  r"cumulative $N(r)$ out to that boundary) across the three "
                  r"MLIP variants.} \label{tab:shell_summary} \\")
    lines.append(r"\toprule")
    header = "Quantity & " + " & ".join(model_labels) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\multicolumn{" + str(ncol) + r"}{l}{\textit{(continued)}} \\")
    lines.append(r"\toprule")
    lines.append(header)
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{" + str(ncol) +
                 r"}{r}{\textit{continued on next page}} \\")
    lines.append(r"\endfoot")
    lines.append(r"\bottomrule")
    lines.append(r"\endlastfoot")

    rows_spec = [
        ("second-shell peak position (\\AA)", "r_peak2", 2),
        ("second-shell boundary (\\AA)", "r_boundary2", 2),
        ("second-shell coordination number", "cn2", 1),
        ("first-shell peak position (\\AA)", "r_peak1", 2),
        ("first-shell boundary (\\AA)", "r_boundary1", 2),
        ("first-shell coordination number", "cn1", 1),
    ]

    for cat, cat_ions in CATEGORY_IONS.items():
        cat_ions_present = [i for i in cat_ions if i in set(df["ion"])]
        if not cat_ions_present:
            continue
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{" + str(ncol) + r"}{l}{\textbf{" +
                     CATEGORY_LABEL[cat] + r"}} \\")
        for ion in cat_ions_present:
            lines.append(r"\addlinespace")
            lines.append(r"\multicolumn{" + str(ncol) + r"}{l}{" + ion + r"} \\")
            sub = df[(df["ion"] == ion)].set_index("model")
            fn_all = set()
            for label, col, decimals in rows_spec:
                vals = []
                for tag in model_tags:
                    if tag not in sub.index:
                        vals.append("--")
                        continue
                    r = sub.loc[tag]
                    v = fmt(r[col], decimals)
                    fn = r["footnotes"] if isinstance(r["footnotes"], str) else ""
                    if fn and v != "--" and col in ("r_boundary1", "cn1") and "a" in fn:
                        v += r"$^{\mathrm{a}}$"
                        fn_all.add("a")
                    if fn and "b" in fn:
                        v += r"$^{\mathrm{b}}$"
                        fn_all.add("b")
                    if v == "--" and col in ("r_peak2", "r_boundary2", "cn2"):
                        if "c" in fn:
                            fn_all.add("c")
                        if "d" in fn:
                            fn_all.add("d")
                    vals.append(v)
                lines.append(label + " & " + " & ".join(vals) + r" \\")

    lines.append(r"\end{longtable}")
    lines.append("")
    lines.append(r"\noindent\footnotesize")
    lines.append(r"$^{\mathrm{a}}$RDF-derived first-shell inflection point "
                 r"unavailable/implausible; hardcoded fallback cutoff used "
                 r"instead. "
                 r"$^{\mathrm{b}}$I$^{-}$ hydration shell is genuinely "
                 r"ill-defined; treat as cutoff-sensitive, not a fixed value. "
                 r"$^{\mathrm{c}}$No resolvable second peak at the current "
                 r"detection thresholds. "
                 r"$^{\mathrm{d}}$Second-shell boundary close to the RDF's "
                 r"truncation radius ($r_{\max}=\mathrm{box.min()}/2$); may "
                 r"be an underestimate.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


# ==========================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rdf-root", default="result",
                    help="root containing <model>/<ion>/<ion>O.csv + system_info.txt")
    p.add_argument("--models", nargs="+", default=None,
                    help="subset of model tags to include (default: all three)")
    p.add_argument("--ions", nargs="+", default=None,
                    help="subset of ions to include (default: all 30)")
    p.add_argument("--r-min", type=float, default=1.0)
    p.add_argument("--min-height", type=float, default=1.05)
    p.add_argument("--prominence", type=float, default=0.05)
    p.add_argument("--smooth-sigma", type=float, default=0.08)
    p.add_argument("--rdf-cutoff-max", type=float, default=5.5)
    p.add_argument("--rdf-cutoff-max-width", type=float, default=3.0)
    p.add_argument("--second-min-height", type=float, default=1.01,
                    help="looser than --min-height: second peaks are weak bumps")
    p.add_argument("--second-prominence", type=float, default=0.02)
    p.add_argument("--second-max-width", type=float, default=4.0)
    p.add_argument("--near-truncation-frac", type=float, default=0.95)
    p.add_argument("--out-csv", default="si_table/shell_summary.csv")
    p.add_argument("--out-tex", default="si_table/shell_summary.tex")
    args = p.parse_args()

    models = MODELS if not args.models else [
        (tag, lbl) for tag, lbl in MODELS if tag in args.models]
    ions = ALL_IONS if not args.ions else [i for i in ALL_IONS if i in args.ions]

    rows = []
    for model_tag, model_label in models:
        print(f"== {model_label} ({model_tag}) ==")
        for ion in ions:
            row = analyze(args.rdf_root, model_tag, ion, args)
            if row is not None:
                rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(df)} rows)")

    write_latex(df, models, Path(args.out_tex))
    print(f"Wrote {args.out_tex}")


if __name__ == "__main__":
    main()
