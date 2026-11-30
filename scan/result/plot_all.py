#!/usr/bin/env python3
"""
Plot RDFs + coordination numbers (CN) for each ion, across one or more models.

Expected input layout (as produced by compute_rdfs.py):

    <model_dir>/<Ion>/OO.csv
    <model_dir>/<Ion>/<Ion>O.csv
    <model_dir>/<Ion>/<Ion>H.csv
    <model_dir>/<Ion>/system_info.txt

For every ion, one figure is produced with three stacked panels -- OO,
<Ion>O, <Ion>H -- each showing g(r) on the left axis (solid) and the
cumulative coordination number N(r) on a twin right axis (dashed). Pass
one model directory for a plain per-model plot, or several to overlay them
(one color per model) on the same axes.

Usage:
    # single model, every ion found under it
    python plot_rdf_cn.py /path/to/results/modelA

    # compare models, only specific ions
    python plot_rdf_cn.py /path/to/results/modelA /path/to/results/modelB \\
        --labels "Model A" "Model B" --ions Na K Cs

Output:
    <outdir>/<model_tag>/<ion>/rdf_cn_<ion>.{png,pdf}

    <model_tag> is the (sanitized) label if a single model is given, or
    "label1_vs_label2_vs_..." if several are given. <outdir> defaults to
    ./plots (a sibling of wherever you run this from, kept separate from
    the results/ tree so plots never mix with the raw CSVs, and never
    collide between a single-model run and a multi-model comparison).
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ACS single-column-style figure size
FSIZE = np.array([3.25, 2.20935])
PALETTE = [
    "#EE7733", "#0077BB", "#009988", "#EE3377",
    "#CC3311", "#33BBEE", "#BBBBBB", "#000000",
]
PALETTE = [
        '#7fc97f',
        '#beaed4',
        '#fdc086',
]


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------

def load_csv(folder: str, label: str):
    """Load a <label>.csv file, return None if missing."""
    path = os.path.join(folder, f"{label}.csv")
    if not os.path.isfile(path):
        print(f"    [SKIP] {path} not found")
        return None
    return np.loadtxt(path, delimiter=",", skiprows=1)


def load_system_info(folder: str):
    """Read system_info.txt into a dict, return None if missing."""
    path = os.path.join(folder, "system_info.txt")
    if not os.path.isfile(path):
        print(f"    [WARN] system_info.txt not found in {folder}")
        return None
    info = {}
    with open(path) as f:
        for line in f:
            key, _, val = line.partition("=")
            if not _:
                continue
            info[key.strip()] = float(val.strip())
    return info


def coordination_number(r: np.ndarray, g: np.ndarray, rho: float) -> np.ndarray:
    """N(r) = 4*pi*rho * cumulative_integral_0^r g(r') r'^2 dr'"""
    dr = r[1] - r[0]
    integrand = g * r ** 2 * dr
    return 4 * np.pi * rho * np.cumsum(integrand)


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "model"


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------

def discover_ions(model_dirs):
    """Union of subfolder names across all model_dirs that look like ion
    result folders (contain OO.csv or system_info.txt)."""
    ions = set()
    for model_dir in model_dirs:
        if not model_dir.is_dir():
            continue
        for child in model_dir.iterdir():
            if not child.is_dir():
                continue
            if (child / "OO.csv").exists() or (child / "system_info.txt").exists():
                ions.add(child.name)
    return ions


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def plot_ion_rdf_cn(ion: str, datasets: list, outdir: Path,
                     formats=("png", "pdf"), save: bool = True) -> None:
    """
    datasets: list of {"folder": str, "label": str}, one per model.
    Produces one figure per ion with 3 stacked panels: OO, <ion>O, <ion>H.
    """
    pairs = [("OO", "O"), (f"{ion}O", "O"), (f"{ion}H", "H")]

    fig, axes = plt.subplots(
        len(pairs), sharex=True,
        figsize=(1.3 * FSIZE[0], 1.3 * FSIZE[1] * len(pairs)),
        dpi=200,
    )
    if len(pairs) == 1:
        axes = [axes]

    any_data = False
    for panel_idx, (ax, (pair_label, second)) in enumerate(zip(axes, pairs)):
        axy = ax.twinx()
        rho_key = f"rho_{second}"

        for i, ds in enumerate(datasets):
            color = PALETTE[i % len(PALETTE)]
            data = load_csv(ds["folder"], pair_label)
            if data is None:
                continue
            r, g = data[:, 0], data[:, 1]
            ax.plot(r, g, color=color, lw=1.2, ls="-", alpha=0.9, label=ds["label"])
            any_data = True

            info = load_system_info(ds["folder"])
            if info is None or rho_key not in info:
                print(f"    [SKIP CN] {ds['label']} {pair_label}: "
                      f"missing system_info.txt or '{rho_key}'")
                continue
            N = coordination_number(r, g, info[rho_key])
            axy.plot(r, N, color=color, lw=1.2, ls="--", alpha=0.9)
            axy.set_ylim(0,12)
            ax.set_xlim(0,7)

        a, b = pair_label[:-1], pair_label[-1]
        ax.set_ylabel(rf"$g_{{\mathrm{{{a}{b}}}}}(r)$")
        axy.set_ylabel(rf"$N_{{\mathrm{{{a}{b}}}}}(r)$")
        ax.axhline(1, c="k", ls="dotted", lw=0.8)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        axy.minorticks_on()

        if panel_idx == 0:
            # Model-color legend (only meaningful with >1 model)
            if len(datasets) > 1:
                ax.legend(fontsize=6, loc="upper right", frameon=False)
            # Line-style legend (solid = g(r), dashed = N(r))
            from matplotlib.lines import Line2D
            style_handles = [
                Line2D([0], [0], color="k", ls="-", lw=1.2, label=r"$g(r)$"),
                Line2D([0], [0], color="k", ls="--", lw=1.2, label=r"$N(r)$"),
            ]
            axy.legend(handles=style_handles, fontsize=6, loc="upper left", frameon=False)

    if not any_data:
        print(f"  [SKIP] No data available for {ion}, skipping plot.")
        plt.close(fig)
        return

    axes[-1].set_xlabel(r"$r\,(\mathrm{Å})$")
    axes[0].set_title(ion)
    fig.align_labels()
    fig.tight_layout(h_pad=0, w_pad=0)
    fig.subplots_adjust(hspace=0)

    if save:
        outdir.mkdir(parents=True, exist_ok=True)
        for ext in formats:
            outpath = outdir / f"rdf_cn_{ion}.{ext}"
            fig.savefig(outpath, bbox_inches="tight", dpi=200, transparent=False)
            print(f"  -> Saved: {outpath}")
    else:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Plot RDF + coordination number panels (OO, IonO, IonH) per ion, "
                    "across one or more models.")
    parser.add_argument("models", nargs="+",
                         help="One or more model result directories, each containing "
                              "<ion>/ subfolders with the RDF CSVs")
    parser.add_argument("--labels", nargs="*", default=None,
                         help="Legend label per model, same order as 'models' "
                              "(default: each folder's basename)")
    parser.add_argument("--ions", nargs="*", default=None,
                         help="Restrict to these ions (default: autodiscover, "
                              "union across all given models)")
    parser.add_argument("--outdir", default="plots",
                         help="Root output folder (default: ./plots). Plots are written "
                              "to <outdir>/<model_tag>/<ion>/")
    parser.add_argument("--formats", nargs="*", default=["png", "pdf"],
                         help="Output file formats (default: png pdf)")
    parser.add_argument("--no-save", action="store_true",
                         help="Show plots interactively instead of saving")
    args = parser.parse_args()

    model_dirs = [Path(m).resolve() for m in args.models]
    for m in model_dirs:
        if not m.is_dir():
            print(f"[WARN] model directory not found: {m}")

    if args.labels:
        if len(args.labels) != len(model_dirs):
            parser.error("--labels must have the same number of entries as models")
        labels = args.labels
    else:
        labels = [m.name for m in model_dirs]

    ions = set(args.ions) if args.ions else discover_ions(model_dirs)
    if not ions:
        print("No ions found (looked for <ion>/OO.csv or <ion>/system_info.txt).")
        sys.exit(1)

    tag = sanitize(labels[0]) if len(labels) == 1 else "_vs_".join(sanitize(l) for l in labels)
    outroot = Path(args.outdir).resolve() / tag

    print(f"Models: {list(zip(labels, model_dirs))}")
    print(f"Ions ({len(ions)}): {sorted(ions)}")
    print(f"Output root: {outroot}\n")

    for ion in sorted(ions):
        print(f"Plotting {ion} ...")
        datasets = [{"folder": str(m / ion), "label": l} for m, l in zip(model_dirs, labels)]
        plot_ion_rdf_cn(ion, datasets, outroot / ion,
                         formats=args.formats, save=not args.no_save)

    print("\nDone!")


if __name__ == "__main__":
    main()
