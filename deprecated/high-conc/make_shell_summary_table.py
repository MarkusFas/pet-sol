#!/usr/bin/env python3
"""
Structural-parameter summary table (first/second-shell ion-O peak position,
shell boundary, coordination number) for the high-concentration salt ions --
the high-conc analog of scan/make_shell_summary_table.py, which produced the
"Structural parameters across ion series" table in the PET-SOL paper
(scan_summary.tex, tab:shell_summary) for the dilute single-ion scan.

Same algorithm, vendored verbatim (Gaussian-smoothed RDF, scipy.find_peaks
first-peak detection, first-inflection-after-peak shell boundary, sanity-
ceiling fallback to a hardcoded ION_CONFIG, coordination number as the
cumulative N(r) = 4*pi*rho*int_0^r g(r')r'^2 dr' evaluated at the shell
boundary) -- only the input layout and grouping differ:

  - scan's table is grouped by ion category (alkali/alkaline_earth/halide/
    lanthanide) across ~30 single-ion dilute boxes, one RDF per ion.
  - this one is grouped by SALT (NaCl/CaCl2/CsCl), each contributing its own
    cation and the shared Cl- anion (whose local environment still differs
    per salt due to concentration/counter-ion effects, so it is NOT pooled
    across salts) -- reads <results_root>/<model>/<salt>/<Ion>O.csv (written
    by scan.py) and <results_root>/<model>/<salt>/system_info.txt's
    rho_O_mean (note: high-conc's key is rho_O_mean, not scan's rho_O).

Usage:
    python make_shell_summary_table.py --results-root 3M/results \\
        --out-csv 3M/results/shell_summary.csv --out-tex 3M/results/shell_summary.tex
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

MODELS = [
    ("pet_sol-s-best_nostress", "solvent (no D3)"),
    ("pet_sol-s-best_nostress_D3_r20", "solvent + D3"),
    ("pet-mad-1.5-s_40nn_nostress", "base (PET-MAD)"),
]
SALT_IONS = {
    "NaCl1_3.0M": ("Na", "Cl"),
    "CaCl2_3.0M": ("Ca", "Cl"),
    "CsCl1_3.0M": ("Cs", "Cl"),
}
SALT_LABEL = {"NaCl1_3.0M": "NaCl", "CaCl2_3.0M": "CaCl$_2$", "CsCl1_3.0M": "CsCl"}
ION_TEX = {"Na": "Na$^+$", "Ca": "Ca$^{2+}$", "Cs": "Cs$^+$", "Cl": "Cl$^-$"}

# Vendored verbatim (relevant subset) from scan/mrt-scan-inflection.py /
# scan/make_shell_summary_table.py's ION_CONFIG fallback table.
ION_CONFIG = {"Na": 3.2, "Ca": 3.2, "Cs": 4.0, "Cl": 3.7}


# ==========================================================================
# Vendored from scan/make_shell_summary_table.py (unchanged logic)
# ==========================================================================

def _smooth_rdf(r, g, sigma_A):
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
    g_tail = g_s[imax:]
    r_tail = r_s[imax:]
    if len(g_tail) < 5:
        return None, None
    d2 = np.gradient(np.gradient(g_tail, r_tail), r_tail)
    sign = np.sign(d2)
    for i in range(2, len(sign) - 1):
        if sign[i] < 0 and sign[i + 1] > 0:
            d2a, d2b = d2[i], d2[i + 1]
            ra, rb = r_tail[i], r_tail[i + 1]
            frac = -d2a / (d2b - d2a)
            r_cross = ra + frac * (rb - ra)
            return imax + i, r_cross
    return None, None


def coordination_number(r, g, rho):
    dr = r[1] - r[0]
    integrand = g * r ** 2 * dr
    return 4 * np.pi * rho * np.cumsum(integrand)


def find_first_shell(r_s, g_s, ion, min_height, prominence, max_cutoff_A, max_shell_width_A):
    peaks, _ = find_peaks(g_s, height=min_height, prominence=prominence)
    if len(peaks) == 0:
        return None
    imax = peaks[0]
    r_peak, g_peak = r_s[imax], g_s[imax]
    _, r_candidate = _first_inflection_after_peak(r_s, g_s, imax)
    fallback = ION_CONFIG[ion]
    if r_candidate is None:
        return dict(r_peak=r_peak, g_peak=g_peak, r_boundary=fallback, source="fallback",
                    detail="no inflection point found after the first peak")
    shell_width = r_candidate - r_peak
    if r_candidate > max_cutoff_A:
        return dict(r_peak=r_peak, g_peak=g_peak, r_boundary=fallback, source="fallback",
                    detail=f"inflection at r={r_candidate:.2f} A exceeds sanity ceiling {max_cutoff_A} A")
    if shell_width > max_shell_width_A:
        return dict(r_peak=r_peak, g_peak=g_peak, r_boundary=fallback, source="fallback",
                    detail=f"first-shell width {shell_width:.2f} A exceeds sanity ceiling {max_shell_width_A} A")
    return dict(r_peak=r_peak, g_peak=g_peak, r_boundary=float(r_candidate), source="rdf",
                detail=f"peak={r_peak:.2f} A, boundary={r_candidate:.2f} A")


def find_second_shell(r_s, g_s, imax1, r_boundary1, r_max_data, min_height, prominence,
                       max_shell_width_A, near_truncation_frac):
    i0 = int(np.searchsorted(r_s, r_boundary1))
    if i0 >= len(r_s) - 5:
        return dict(r_peak=None, g_peak=None, r_boundary=None, flag="near_truncation",
                    detail="first-shell boundary too close to RDF r_max to search for a second peak")
    peaks2, _ = find_peaks(g_s[i0:], height=min_height, prominence=prominence)
    if len(peaks2) == 0:
        return dict(r_peak=None, g_peak=None, r_boundary=None, flag="no_second_peak",
                    detail="no resolvable second peak at current thresholds")
    idx2 = i0 + peaks2[0]
    r_peak2, g_peak2 = r_s[idx2], g_s[idx2]
    _, r_boundary2 = _first_inflection_after_peak(r_s, g_s, idx2)
    if r_boundary2 is None:
        return dict(r_peak=r_peak2, g_peak=g_peak2, r_boundary=None, flag="no_second_inflection",
                    detail=f"second peak found at r={r_peak2:.2f} A but no inflection point past it")
    shell2_width = r_boundary2 - r_peak2
    if shell2_width > max_shell_width_A:
        return dict(r_peak=r_peak2, g_peak=g_peak2, r_boundary=None, flag="implausible_second_shell",
                    detail=f"second-shell width {shell2_width:.2f} A exceeds sanity ceiling {max_shell_width_A} A")
    flag = "ok"
    if r_boundary2 > near_truncation_frac * r_max_data:
        flag = "near_truncation"
    return dict(r_peak=float(r_peak2), g_peak=float(g_peak2), r_boundary=float(r_boundary2),
                flag=flag, detail=f"peak={r_peak2:.2f} A, boundary={r_boundary2:.2f} A")


# ==========================================================================

def load_rdf(results_root, model_dir, salt, ion):
    csv_path = Path(results_root) / model_dir / salt / f"{ion}O.csv"
    if not csv_path.is_file():
        return None
    arr = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr[:, 0], arr[:, 1]


def load_rho_O(results_root, model_dir, salt):
    info_path = Path(results_root) / model_dir / salt / "system_info.txt"
    if not info_path.is_file():
        return None
    with open(info_path) as f:
        for line in f:
            key, _, val = line.partition("=")
            if key.strip() == "rho_O_mean":
                try:
                    return float(val.strip())
                except ValueError:
                    return None
    return None


def analyze(results_root, model_dir, salt, ion, args):
    loaded = load_rdf(results_root, model_dir, salt, ion)
    if loaded is None:
        print(f"  [SKIP] {model_dir}/{salt}/{ion}: {ion}O.csv not found")
        return None
    r, g = loaded
    rho_O = load_rho_O(results_root, model_dir, salt)
    if rho_O is None:
        print(f"  [SKIP] {model_dir}/{salt}/{ion}: system_info.txt / rho_O_mean missing")
        return None

    g_smooth = _smooth_rdf(r, g, args.smooth_sigma)
    mask = r >= args.r_min
    r_s, g_s = r[mask], g_smooth[mask]
    if len(r_s) < 3:
        print(f"  [SKIP] {model_dir}/{salt}/{ion}: too few RDF points above r_min={args.r_min}")
        return None

    first = find_first_shell(r_s, g_s, ion, args.min_height, args.prominence,
                              args.rdf_cutoff_max, args.rdf_cutoff_max_width)
    if first is None:
        print(f"  [WARN] {model_dir}/{salt}/{ion}: no clear first peak found")
        return dict(salt=salt, ion=ion, model=model_dir, r_peak1=None, g_peak1=None,
                    r_boundary1=None, cutoff_source1="none", cn1=None, r_peak2=None,
                    g_peak2=None, r_boundary2=None, cn2=None,
                    second_shell_flag="no_first_peak", footnotes="")

    N = coordination_number(r, g, rho_O)
    cn1 = float(np.interp(first["r_boundary"], r, N))
    r_max_data = float(r_s[-1])
    imax1 = int(np.searchsorted(r_s, first["r_peak"]))
    second = find_second_shell(r_s, g_s, imax1, first["r_boundary"], r_max_data,
                                args.second_min_height, args.second_prominence,
                                args.second_max_width, args.near_truncation_frac)
    cn2 = float(np.interp(second["r_boundary"], r, N)) if second["r_boundary"] is not None else None

    footnotes = []
    if first["source"] == "fallback":
        footnotes.append("a")
    if second["r_boundary"] is None:
        footnotes.append("c")
    elif second["flag"] == "near_truncation":
        footnotes.append("d")

    print(f"  [{model_dir:32s}] {salt}/{ion:>3s}  first: {first['detail']} "
          f"(source={first['source']})  CN1={cn1:.2f}  second: {second['detail']}"
          + (f"  CN2={cn2:.2f}" if cn2 is not None else ""))

    return dict(salt=salt, ion=ion, model=model_dir, r_peak1=first["r_peak"],
                g_peak1=first["g_peak"], r_boundary1=first["r_boundary"],
                cutoff_source1=first["source"], cn1=cn1, r_peak2=second["r_peak"],
                g_peak2=second["g_peak"], r_boundary2=second["r_boundary"], cn2=cn2,
                second_shell_flag=second["flag"], footnotes="".join(footnotes))


def fmt(x, decimals):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{decimals}f}"


def write_latex(df, models, out_path):
    model_tags = [m for m, _ in models]
    model_labels = [lbl for _, lbl in models]
    ncol = 1 + len(models)

    lines = []
    lines.append(r"% Auto-generated by make_shell_summary_table.py (high-conc) -- RDF-only")
    lines.append(r"% shell summary. Standalone table fragment.")
    lines.append(r"\begin{longtable}{@{}l" + " r" * len(models) + r"@{}}")
    lines.append(r"\caption{First- and second-shell ion--O structural features "
                  r"(inflection-point shell boundary; coordination numbers are "
                  r"cumulative $N(r)$ out to that boundary) for the 3.0\,M salt "
                  r"ions, across the three MLIP variants -- same method as the "
                  r"ion-scan project's structural-parameters table "
                  r"(\texttt{make\_shell\_summary\_table.py}).} \label{tab:high-conc-shell-summary} \\")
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
    lines.append(r"\multicolumn{" + str(ncol) + r"}{r}{\textit{continued on next page}} \\")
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

    for salt in SALT_IONS:
        salt_rows = df[df["salt"] == salt]
        if salt_rows.empty:
            continue
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{" + str(ncol) + r"}{l}{\textbf{" + SALT_LABEL[salt] + r"}} \\")
        cation, anion = SALT_IONS[salt]
        for ion in (cation, anion):
            ion_rows = salt_rows[salt_rows["ion"] == ion]
            if ion_rows.empty:
                continue
            lines.append(r"\addlinespace")
            lines.append(r"\multicolumn{" + str(ncol) + r"}{l}{" + ION_TEX[ion] + r"} \\")
            sub = ion_rows.set_index("model")
            for label, col, decimals in rows_spec:
                vals = []
                for tag in model_tags:
                    if tag not in sub.index:
                        vals.append("--")
                        continue
                    row = sub.loc[tag]
                    v = fmt(row[col], decimals)
                    fn = row["footnotes"] if isinstance(row["footnotes"], str) else ""
                    if fn and v != "--" and col in ("r_boundary1", "cn1") and "a" in fn:
                        v += r"$^{\mathrm{a}}$"
                    vals.append(v)
                lines.append(label + " & " + " & ".join(vals) + r" \\")

    lines.append(r"\end{longtable}")
    lines.append("")
    lines.append(r"\noindent\footnotesize")
    lines.append(r"$^{\mathrm{a}}$RDF-derived first-shell inflection point "
                 r"unavailable/implausible; hardcoded fallback cutoff used instead "
                 r"(same \texttt{ION\_CONFIG} table as \texttt{mrt\_water\_exchange.py}). "
                 r"$^{\mathrm{c}}$No resolvable second peak at the current detection "
                 r"thresholds. $^{\mathrm{d}}$Second-shell boundary close to the RDF's "
                 r"truncation radius ($r_{\max}=\mathrm{box.min()}/2$); may be an "
                 r"underestimate.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-root", default="3M/results")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--salts", nargs="+", default=list(SALT_IONS.keys()))
    p.add_argument("--r-min", type=float, default=1.0)
    p.add_argument("--min-height", type=float, default=1.05)
    p.add_argument("--prominence", type=float, default=0.05)
    p.add_argument("--smooth-sigma", type=float, default=0.08)
    p.add_argument("--rdf-cutoff-max", type=float, default=5.5)
    p.add_argument("--rdf-cutoff-max-width", type=float, default=3.0)
    p.add_argument("--second-min-height", type=float, default=1.01)
    p.add_argument("--second-prominence", type=float, default=0.02)
    p.add_argument("--second-max-width", type=float, default=4.0)
    p.add_argument("--near-truncation-frac", type=float, default=0.95)
    p.add_argument("--out-csv", default="3M/results/shell_summary.csv")
    p.add_argument("--out-tex", default="3M/results/shell_summary.tex")
    args = p.parse_args()

    models = MODELS if not args.models else [(t, lbl) for t, lbl in MODELS if t in args.models]

    rows = []
    for model_tag, model_label in models:
        print(f"== {model_label} ({model_tag}) ==")
        for salt in args.salts:
            cation, anion = SALT_IONS[salt]
            for ion in (cation, anion):
                row = analyze(args.results_root, model_tag, salt, ion, args)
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
