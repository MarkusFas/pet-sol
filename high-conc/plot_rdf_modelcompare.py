#!/usr/bin/env python3
"""
Compare ion-ion, ion-counterion, ion-O, and O-O RDFs across the three MLIP
models, for high-concentration salt systems -- the high-concentration analog
of scan/result/plot_compare_rdf.py's stacked, shared-x-axis panel style (same
PALETTE, ACS-ish sizing, dotted g=1 reference line, per-panel legend).

One figure per salt group, 4 panels stacked and sharing the x-axis:
    ion-ion         : <primary><primary>  (self-pair, e.g. CaCa)
    ion-counterion  : <primary><other>    (e.g. CaCl)
    ion-O           : <primary>O          (e.g. CaO)
    O-O             : OO                  (bulk water structure, same for
                                            both the cation- and
                                            anion-referenced figures since
                                            it doesn't depend on "primary")

The cation is used as "<primary>" by default -- Cl- is the shared
counterion across NaCl/CaCl2/CsCl here, so the cation is the more
differentiating species to plot per salt. Pass --anion-panels to also
produce the Cl-referenced (anion-anion/anion-cation/anion-O) equivalent.

Uses the g_std column scan.py already writes (block std, ddof=1, pooled
across all available replicas) as a shaded uncertainty band. Pass
--n-blocks N to convert that raw block std into a proper SEM
(std/sqrt(N)), matching this project's existing convention (see
CLAUDE.md) of otherwise leaving it as the raw block-to-block std.

Expected input layout (as produced by high-conc/scan.py):
    <results_root>/<model>/<Salt>_<Molarity>M/<Pair>.csv   (columns r,g(r),g_std)

Usage:
    python plot_rdf_modelcompare.py /path/to/3M/results
    python plot_rdf_modelcompare.py /path/to/3M/results --salts CaCl2_3.0M
    python plot_rdf_modelcompare.py /path/to/3M/results --anion-panels
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PALETTE = ["#EE7733", "#0077BB", "#009988", "#EE3377", "#CC3311", "#33BBEE", "#BBBBBB", "#000000"]
FSIZE = np.array([3.25, 2.20935])  # ACS single-column base size, from scan/result/plot_compare_rdf.py

DEFAULT_MODELS = [
    ("pet_sol-s-best_nostress", "PET-SOL"),
    ("pet_sol-s-best_nostress_D3_r20", "PET-SOL+D3"),
    ("pet-mad-1.5-s_40nn_nostress", "PET-MAD"),
]

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
_MOLARITY_SUFFIX = re.compile(r"_[\d.]+M$")


def parse_salt_formula(salt_token: str):
    """"CaCl2" -> ("Ca", "Cl"); mirrors scan.py's parse_salt_formula
    (stoichiometry digit is cosmetic, ignored here too)."""
    tokens = [(sym, count) for sym, count in _FORMULA_TOKEN.findall(salt_token) if sym]
    if len(tokens) != 2:
        return None
    (cation, _), (anion, _) = tokens
    return cation, anion


def load_csv(folder: Path, label: str):
    path = folder / f"{label}.csv"
    if not path.is_file():
        print(f"    [SKIP] {path} not found")
        return None
    return np.loadtxt(path, delimiter=",", skiprows=1)


def plot_panel(ax, pair_label, datasets, n_blocks=None):
    """datasets: list of (folder, model_label, color). Returns True if any
    model had data for this pair."""
    any_data = False
    for folder, model_label, color in datasets:
        data = load_csv(folder, pair_label)
        if data is None:
            continue
        any_data = True
        r, g = data[:, 0], data[:, 1]
        ax.plot(r, g, color=color, lw=1.2, label=model_label, alpha=0.85)
        if data.shape[1] >= 3:
            g_std = data[:, 2]
            if n_blocks:
                g_std = g_std / np.sqrt(n_blocks)
            ax.fill_between(r, g - g_std, g + g_std, color=color, alpha=0.2, lw=0)
    return any_data


def plot_salt(salt_dir_name, results_root, models, outdir, xlim, n_blocks,
              formats, primary="cation", extra_cl_panels=False):
    salt_formula = _MOLARITY_SUFFIX.sub("", salt_dir_name)
    parsed = parse_salt_formula(salt_formula)
    if parsed is None:
        print(f"[SKIP] Could not parse salt formula from '{salt_dir_name}'")
        return
    cation, anion = parsed
    primary_ion, other_ion = (cation, anion) if primary == "cation" else (anion, cation)

    panels = [
        (f"{primary_ion}{primary_ion}", "ion-ion", rf"$g_{{\mathrm{{{primary_ion}{primary_ion}}}}}(r)$"),
        (f"{primary_ion}{other_ion}", "ion-counterion", rf"$g_{{\mathrm{{{primary_ion}{other_ion}}}}}(r)$"),
        (f"{primary_ion}O", "ion-O", rf"$g_{{\mathrm{{{primary_ion}O}}}}(r)$"),
        ("OO", "O-O", r"$g_{\mathrm{OO}}(r)$"),
    ]
    # Cl- is the shared counterion across salts here; add its self-pair and
    # ion-O panels explicitly when requested, unless this is already the
    # Cl-referenced (anion) figure, where ClCl/ClO are the ion-ion/ion-O
    # panels above.
    if extra_cl_panels and primary_ion != "Cl":
        panels += [
            ("ClCl", "ion-ion (Cl)", r"$g_{\mathrm{ClCl}}(r)$"),
            ("ClO", "ion-O (Cl)", r"$g_{\mathrm{ClO}}(r)$"),
        ]

    datasets_by_model = [
        (results_root / model_dir / salt_dir_name, model_label, PALETTE[i % len(PALETTE)])
        for i, (model_dir, model_label) in enumerate(models)
    ]

    fig, axes = plt.subplots(len(panels), 1, sharex=True,
                              figsize=(1.3 * FSIZE[0], 1.3 * FSIZE[1] * len(panels)),
                              dpi=200)

    any_panel_data = False
    for ax, (pair_label, panel_name, ylabel) in zip(axes, panels):
        has_data = plot_panel(ax, pair_label, datasets_by_model, n_blocks=n_blocks)
        any_panel_data = any_panel_data or has_data
        ax.set_ylabel(ylabel)
        ax.axhline(1, c="k", ls="dotted", lw=0.8)
        ax.set_xlim(*xlim)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.legend(fontsize=6, loc="upper right", frameon=False,
                  title=panel_name, title_fontsize=6)

    if not any_panel_data:
        print(f"[SKIP] {salt_dir_name} ({primary}-referenced): no RDF data found "
              f"for any panel/model")
        plt.close(fig)
        return

    axes[-1].set_xlabel(r"$r\,(\mathrm{\AA})$")
    axes[0].set_title(f"{salt_formula}  ({primary_ion} vs. {other_ion}, "
                       f"{primary}-referenced panels)")

    fig.align_labels()
    fig.tight_layout(h_pad=0, w_pad=0)
    fig.subplots_adjust(hspace=0)

    outdir.mkdir(parents=True, exist_ok=True)
    suffix = "" if primary == "cation" else "_anion"
    for ext in formats:
        outpath = outdir / f"rdf_modelcompare_{salt_dir_name}{suffix}.{ext}"
        fig.savefig(outpath, bbox_inches="tight", dpi=200, transparent=False)
        print(f"  -> Saved: {outpath}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Compare ion-ion/ion-counterion/ion-O RDFs across MLIP models, "
                    "for one or more high-concentration salt groups.")
    parser.add_argument("results_root", help="e.g. high-conc/3M/results")
    parser.add_argument("--salts", nargs="+", default=None,
                         help="Salt_molarity group names (e.g. CaCl2_3.0M); default: "
                              "auto-discover all found under the first model's directory")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Model directory names to compare (default: this "
                              "project's 3 standard models)")
    parser.add_argument("--labels", nargs="+", default=None,
                         help="Legend labels for --models, same order (default: "
                              "built-in labels for the 3 standard models)")
    parser.add_argument("--anion-panels", action="store_true",
                         help="Also produce the anion-referenced equivalent figure "
                              "for each salt")
    parser.add_argument("--cl-panels", action="store_true",
                         help="Add ClCl and ClO panels (Cl- is the shared counterion "
                              "across salts here) to each figure, when not already "
                              "covered by the cation/anion panels above")
    parser.add_argument("--xlim", nargs=2, type=float, default=[1, 8])
    parser.add_argument("--n-blocks", type=int, default=None,
                         help="If given, convert the stored block std into a SEM "
                              "(std/sqrt(n_blocks)) for the shaded uncertainty band")
    parser.add_argument("--outdir", default=None, help="Default: <results_root>/plots")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    args = parser.parse_args()

    results_root = Path(args.results_root).resolve()
    if args.models:
        labels = args.labels or args.models
        if len(labels) != len(args.models):
            print("--labels must have the same length as --models")
            sys.exit(1)
        models = list(zip(args.models, labels))
    else:
        models = DEFAULT_MODELS

    if args.salts:
        salts = args.salts
    else:
        first_model_dir = results_root / models[0][0]
        salts = sorted(p.name for p in first_model_dir.iterdir() if p.is_dir()) \
            if first_model_dir.is_dir() else []
        if not salts:
            print(f"No salt groups auto-discovered under {first_model_dir}")
            sys.exit(1)

    outdir = Path(args.outdir).resolve() if args.outdir else results_root / "plots"

    print(f"Models: {[label for _, label in models]}")
    print(f"Salts: {salts}\n")

    for salt in salts:
        print(f"Plotting {salt} ...")
        plot_salt(salt, results_root, models, outdir, tuple(args.xlim), args.n_blocks,
                  args.formats, primary="cation", extra_cl_panels=args.cl_panels)
        if args.anion_panels:
            plot_salt(salt, results_root, models, outdir, tuple(args.xlim), args.n_blocks,
                      args.formats, primary="anion", extra_cl_panels=args.cl_panels)


if __name__ == "__main__":
    main()
