#!/usr/bin/env python3
"""
Per-replica structure factor S(Q)/I(Q) plots -- the replica-to-replica
spread analog of plot_structure_factor_modelcompare.py, for the "simple"
scatterkit pipeline (structure_factor-simple.py). That script concatenates
all 4 replicas into one combined S(Q) but also now writes each replica's own
S(Q) independently to structure_factor_per_replica.csv (columns
replica,q,S_q,I_q,dS_q,dI_q). This script visualizes that file, to check
whether replicas agree with each other and with the combined curve --
the "simple" pipeline's counterpart to the replica-mean/std bias check that
structure_factor.py already computes inline for the Faber-Ziman pipeline.

Unlike plot_structure_factor_modelcompare.py (one figure per salt, one line
per model), here one figure is produced PER (salt, model) GROUP, since
replicas -- not models -- are what's being compared within a group. Only 2
panels are drawn (S(Q) -- X-ray, Intensity I(Q)): the simple/scatterkit
pipeline has no neutron-weighted column, so there is no neutron panel here
(unlike plot_structure_factor_modelcompare.py, which draws an empty
placeholder for it since its "full" data source sometimes has one).

Expected input layout (written by structure_factor-simple.py):
    <results_root>/<model_dir>/<salt_dir_name>/structure_factor_per_replica.csv
    <results_root>/<model_dir>/<salt_dir_name>/structure_factor.csv  (combined, optional overlay)

Usage:
    python plot_structure_factor_replicas.py runs
    python plot_structure_factor_replicas.py runs --salts CsCl1_3.0M
    python plot_structure_factor_replicas.py runs --outdir runs/plots
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PALETTE = ["#EE7733", "#0077BB", "#009988", "#EE3377", "#CC3311", "#33BBEE", "#BBBBBB", "#000000"]
FSIZE = np.array([3.25, 2.20935])  # ACS single-column base size, matching plot_structure_factor_modelcompare.py

DEFAULT_MODELS = [
    ("pet_sol-s-best_nostress", "PET-SOL"),
    ("pet_sol-s-best_nostress_D3_r20", "PET-SOL+D3"),
    ("pet-mad-1.5-s_40nn_nostress", "PET-MAD"),
]
DEFAULT_SALTS = ["NaCl1_3.0M", "CaCl2_3.0M", "CsCl1_3.0M"]


def load_per_replica(folder: Path):
    """Returns a structured array (field access by column NAME) from
    structure_factor_per_replica.csv, or None if not found."""
    path = folder / "structure_factor_per_replica.csv"
    if not path.is_file():
        print(f"    [SKIP] {path} not found")
        return None
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))


def load_combined(folder: Path):
    """Returns a structured array from the sibling combined
    structure_factor.csv, or None if not found."""
    path = folder / "structure_factor.csv"
    if not path.is_file():
        return None
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))


def plot_group(salt_dir_name, model_dir, model_label, results_root, outdir, xlim, formats):
    folder = results_root / model_dir / salt_dir_name
    data = load_per_replica(folder)
    if data is None:
        return

    replicas = sorted(int(r) for r in np.unique(data["replica"]))
    combined = load_combined(folder)

    panels = [("S_q", "S(Q) -- X-ray", True), ("I_q", "Intensity I(Q)", False)]
    fig, axes = plt.subplots(len(panels), 1, sharex=True,
                              figsize=(1.3 * FSIZE[0], 1.3 * FSIZE[1] * len(panels)),
                              dpi=200)

    for ax, (col_name, ylabel, draw_unity_line) in zip(axes, panels):
        for i, replica_id in enumerate(replicas):
            mask = data["replica"] == replica_id
            ax.plot(data["q"][mask], data[col_name][mask], color=PALETTE[i % len(PALETTE)],
                     lw=1.0, label=f"replica {replica_id}", alpha=0.85)
        if combined is not None and col_name in combined.dtype.names:
            ax.plot(combined["q"], combined[col_name], color="0.15", lw=1.6, ls="--",
                     label="combined (all replicas)", zorder=5)
        if draw_unity_line:
            ax.axhline(1, c="k", ls="dotted", lw=0.8)
        ax.set_ylabel(ylabel)
        ax.set_xlim(*xlim)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.legend(fontsize=6, loc="upper right", frameon=False)

    axes[-1].set_xlabel(r"$Q\,(\mathrm{\AA}^{-1})$")
    axes[0].set_title(f"{salt_dir_name} / {model_label}")

    fig.align_labels()
    fig.tight_layout(h_pad=0, w_pad=0)
    fig.subplots_adjust(hspace=0)

    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        outpath = outdir / f"sq_replicas_{salt_dir_name}_{model_dir}.{ext}"
        fig.savefig(outpath, bbox_inches="tight", dpi=200, transparent=False)
        print(f"  -> Saved: {outpath}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot per-replica structure factor S(Q)/I(Q) (replica-to-replica "
                    "spread) for every (salt, molarity, model) group, from "
                    "structure_factor-simple.py's structure_factor_per_replica.csv.")
    parser.add_argument("results_root", help="e.g. high-conc/3M/runs (same root "
                                              "structure_factor-simple.py wrote to)")
    parser.add_argument("--salts", nargs="+", default=None,
                         help="Salt_molarity group names (default: the three "
                              "known 3.0M salts)")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Model directory names (default: this project's 3 "
                              "standard models)")
    parser.add_argument("--labels", nargs="+", default=None,
                         help="Legend labels for --models, same order")
    parser.add_argument("--xlim", nargs=2, type=float, default=[0, 15])
    parser.add_argument("--outdir", default=None, help="Default: <results_root>/plots")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    args = parser.parse_args()

    results_root = Path(args.results_root).resolve()
    if not results_root.is_dir():
        print(f"Results root not found: {results_root}")
        sys.exit(1)

    if args.models:
        labels = args.labels or args.models
        if len(labels) != len(args.models):
            print("--labels must have the same length as --models")
            sys.exit(1)
        models = list(zip(args.models, labels))
    else:
        models = DEFAULT_MODELS

    salts = args.salts or DEFAULT_SALTS
    outdir = Path(args.outdir).resolve() if args.outdir else results_root / "plots"

    print(f"Models: {[label for _, label in models]}")
    print(f"Salts: {salts}\n")

    for salt in salts:
        for model_dir, model_label in models:
            print(f"Plotting {salt} / {model_label} ({model_dir}) ...")
            plot_group(salt, model_dir, model_label, results_root, outdir,
                       tuple(args.xlim), args.formats)


if __name__ == "__main__":
    main()
