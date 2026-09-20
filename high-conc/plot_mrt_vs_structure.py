#!/usr/bin/env python3
"""
MRT vs. RDF peak-to-minimum ratio (g_max/g_min) for the high-concentration
salt ions -- the high-conc analog of scan/plot-mrt-rdf.py's headline
mrt_vs_ratio panel, combining mrt_water_exchange.py's per-ion-instance MRT
(mrt_{ion}_summary.csv) with a fresh g_max/g_min detection on the same
<Ion>O.csv RDFs (a literal first-local-minimum search, vendored from
plot-mrt-rdf.py's first_shell_peak_and_min -- a DIFFERENT detector than
make_shell_summary_table.py's inflection-point shell boundary, matching
scan's own convention of using the inflection point for the MRT shell
cutoff but the literal minimum for this specific structural ratio).

Error bars: x (MRT) is the SEM across independently-sampled ion instances
(mrt_water_exchange.py's own error, not a convergence-tail proxy -- see
that script's docstring for why this is more principled here than upstream
scan's non-convergence proxy). y (ratio) is standard first-order error
propagation from the RDF's block std (g_std column), sigma(ratio)/ratio =
sqrt((sigma_gmax/gmax)^2 + (sigma_gmin/gmin)^2), matching this project's
established convention (CLAUDE.md, activity_coefficients.py). --rdf-n-blocks
converts the raw block std to a proper SEM (std/sqrt(N)) if given.

Usage:
    python plot_mrt_vs_structure.py --results-root 3M/results --outdir 3M/results/plots
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

SALT_IONS = {
    "NaCl1_3.0M": ("Na", "Cl"),
    "CaCl2_3.0M": ("Ca", "Cl"),
    "CsCl1_3.0M": ("Cs", "Cl"),
}
SALT_LABEL = {"NaCl1_3.0M": "NaCl", "CaCl2_3.0M": "CaCl$_2$", "CsCl1_3.0M": "CsCl"}
MODELS = [
    ("pet_sol-s-best_nostress", "solvent (no D3)"),
    ("pet_sol-s-best_nostress_D3_r20", "solvent + D3"),
    ("pet-mad-1.5-s_40nn_nostress", "base (PET-MAD)"),
]
ION_COLOR = {"Na": "#0077BB", "Ca": "#EE7733", "Cs": "#CC3311", "Cl": "#009988"}
ION_LABEL = {"Na": "Na$^+$", "Ca": "Ca$^{2+}$", "Cs": "Cs$^+$", "Cl": "Cl$^-$"}
MODEL_MARKER = {"pet_sol-s-best_nostress": "o", "pet_sol-s-best_nostress_D3_r20": "s",
                "pet-mad-1.5-s_40nn_nostress": "^"}


def first_shell_peak_and_min(r, g, g_err=None, r_min=1.0, min_height=1.05, prominence=0.05):
    """Vendored from scan/plot-mrt-rdf.py: literal first peak + literal
    first local minimum after it (NOT the inflection-point boundary used
    for the MRT shell cutoff / make_shell_summary_table.py)."""
    mask = r >= r_min
    r_s, g_s = r[mask], g[mask]
    ge_s = g_err[mask] if g_err is not None else None
    peaks, _ = find_peaks(g_s, height=min_height, prominence=prominence)
    if len(peaks) == 0:
        return None
    imax = peaks[0]
    tail = g_s[imax:]
    mins, _ = find_peaks(-tail, prominence=prominence)
    if len(mins) == 0:
        return None
    imin = imax + mins[0]
    g_max_err = ge_s[imax] if ge_s is not None else None
    g_min_err = ge_s[imin] if ge_s is not None else None
    return r_s[imax], g_s[imax], g_max_err, r_s[imin], g_s[imin], g_min_err


def ratio_error(g_max, g_max_err, g_min, g_min_err):
    if g_max_err is None or g_min_err is None or g_max_err != g_max_err or g_min_err != g_min_err:
        return None
    ratio = g_max / g_min
    rel = np.sqrt((g_max_err / g_max) ** 2 + (g_min_err / g_min) ** 2)
    return ratio * rel


def load_rdf(results_root, model_dir, salt, ion):
    path = Path(results_root) / model_dir / salt / f"{ion}O.csv"
    if not path.is_file():
        return None
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    r, g = arr[:, 0], arr[:, 1]
    g_err = arr[:, 2] if arr.shape[1] > 2 else None
    return r, g, g_err


def load_mrt(results_root, model_dir, salt, ion):
    path = Path(results_root) / model_dir / salt / f"mrt_{ion}_summary.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if df.empty or pd.isna(df["mrt_imm_mean"].iloc[0]):
        return None
    return float(df["mrt_imm_mean"].iloc[0]), (float(df["mrt_imm_sem"].iloc[0])
                                                if pd.notna(df["mrt_imm_sem"].iloc[0]) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", default="3M/results")
    parser.add_argument("--rdf-n-blocks", type=int, default=None,
                         help="Convert RDF block std to SEM (std/sqrt(n)) before propagating")
    parser.add_argument("--r-min", type=float, default=1.0)
    parser.add_argument("--min-height", type=float, default=1.05)
    parser.add_argument("--prominence", type=float, default=0.05)
    parser.add_argument("--outdir", default="3M/results/plots")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    args = parser.parse_args()

    rows = []
    for model_dir, model_label in MODELS:
        for salt, (cation, anion) in SALT_IONS.items():
            for ion in (cation, anion):
                rdf = load_rdf(args.results_root, model_dir, salt, ion)
                mrt = load_mrt(args.results_root, model_dir, salt, ion)
                if rdf is None or mrt is None:
                    print(f"[SKIP] {model_label}/{salt}/{ion}: "
                          f"{'no RDF' if rdf is None else 'no MRT'}")
                    continue
                r, g, g_err = rdf
                peak = first_shell_peak_and_min(r, g, g_err, args.r_min,
                                                 args.min_height, args.prominence)
                if peak is None:
                    print(f"[SKIP] {model_label}/{salt}/{ion}: no resolvable peak+minimum")
                    continue
                r_max, g_max, g_max_err, r_fmin, g_fmin, g_min_err = peak
                if args.rdf_n_blocks and g_max_err is not None and g_min_err is not None:
                    g_max_err = g_max_err / np.sqrt(args.rdf_n_blocks)
                    g_min_err = g_min_err / np.sqrt(args.rdf_n_blocks)
                ratio = g_max / g_fmin
                err = ratio_error(g_max, g_max_err, g_fmin, g_min_err)
                mrt_mean, mrt_sem = mrt
                rows.append(dict(model=model_dir, model_label=model_label, salt=salt,
                                  salt_label=SALT_LABEL[salt], ion=ion, r_max=r_max,
                                  g_max=g_max, r_fmin=r_fmin, g_fmin=g_fmin, ratio=ratio,
                                  ratio_err=err, mrt=mrt_mean, mrt_err=mrt_sem))
                print(f"[{model_label:16s}] {salt}/{ion}: g_max/g_min={ratio:.3f} "
                      f"+/- {err}  MRT={mrt_mean:.2f} +/- {mrt_sem} ps")

    df = pd.DataFrame(rows)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "mrt_vs_ratio.csv", index=False)

    # log-log: g_max/g_min spans ~3 (Cl-/Cs+) to ~300 (Ca2+, whose g_min is
    # close to 0 -- same "near-zero g_min inflates the ratio" pattern
    # CLAUDE.md already documents for Be2+/Mg2+ in the dilute ion scan) and
    # MRT spans ~4 to ~67 ps -- a linear axis leaves 14/18 points crushed
    # into a corner. Only Cl- points get a text label (salt), since it is
    # the one ion that repeats across all three salts; Na+/Ca2+/Cs+ are
    # already salt-unique and fully identified by their (color, marker) pair.
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=200)
    for _, row in df.iterrows():
        color = ION_COLOR[row["ion"]]
        marker = MODEL_MARKER[row["model"]]
        xerr = row["mrt_err"] if pd.notna(row["mrt_err"]) else None
        yerr = row["ratio_err"] if pd.notna(row["ratio_err"]) else None
        ax.errorbar(row["mrt"], row["ratio"], xerr=xerr, yerr=yerr, marker=marker,
                     ms=7, color=color, ecolor=color, elinewidth=1, capsize=2,
                     ls="none", alpha=0.85)
        if row["ion"] == "Cl":
            ax.annotate(row["salt_label"], (row["mrt"], row["ratio"]), fontsize=6,
                         alpha=0.8, xytext=(4, 3), textcoords="offset points")

    ion_handles = [plt.Line2D([], [], marker="o", ls="none", color=ION_COLOR[i], label=ION_LABEL[i])
                   for i in ["Na", "Ca", "Cs", "Cl"]]
    model_handles = [plt.Line2D([], [], marker=MODEL_MARKER[m], ls="none", color="0.3", label=lbl)
                     for m, lbl in MODELS]
    leg1 = ax.legend(handles=ion_handles, title="Ion", fontsize=7, title_fontsize=7,
                      loc="lower right")
    ax.add_artist(leg1)
    ax.legend(handles=model_handles, title="Model", fontsize=7, title_fontsize=7,
              loc="upper left")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"MRT, $\langle\tau\rangle$ (ps)")
    ax.set_ylabel(r"$g_\mathrm{max}/g_\mathrm{min}$")
    ax.set_title("Water exchange rate vs. shell structure (3.0 M)")
    ax.grid(alpha=0.3, which="both")
    ax.minorticks_on()
    fig.tight_layout()

    for ext in args.formats:
        outpath = outdir / f"mrt_vs_ratio.{ext}"
        fig.savefig(outpath, bbox_inches="tight")
        print(f"-> Saved: {outpath}")
    plt.close(fig)

    print(f"-> Saved: {outdir / 'mrt_vs_ratio.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()
