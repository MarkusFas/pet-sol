#!/usr/bin/env python3
"""
Per-replica RDF plots -- lets you SEE whether a given (salt, model) group's
replicas agree with each other, rather than trusting only the
pooled/combined <Pair>.csv curve. Motivated by a real anomaly found this
session: the CsCl/base (PET-MAD)/Cl- shell-cutoff detector locked onto a
spurious feature (boundary at 5.45 A instead of the ~3.3 A every other
Cl- row gets) -- diagnosed so far only from the pooled curve, so it was
unknown whether this is a genuine, reproducible shape (present in all 4
replicas) or an artifact of one outlier replica getting averaged into the
pool. This script is the direct visual check for that, and for any other
group.

Reads scan.py's per-block-per-replica RDF CSVs
(<Pair>_block<N>_rep<R>.csv, columns r,g(r), raw/un-averaged -- one file
per block, several blocks per replica), averages each replica's OWN blocks
together (same r-grid, simple mean, no interpolation needed) to get one
representative curve per replica, and plots all replicas for a pair on
one axes, with the pair's pooled <Pair>.csv overlaid as a thicker dashed
reference line -- same "per-replica sanity check + pooled overlay" design
as plot_structure_factor_replicas.py (this session, same purpose for
S(Q) instead of g(r)).

One combined figure per (salt, model), stacking ion-ion, ion-counterion,
ion-O, O-O, and the anion-referenced ion-ion/ion-O panels as shared-x-axis
panels -- same panel-assembly style as plot_rdf_modelcompare.py, just with
per-replica overlay lines instead of per-model lines. Covers the 3 salts x
3 models this project's MRT/shell-summary work already does (SALT_IONS
below, mirroring mrt_water_exchange.py's mapping).

Usage:
    python plot_rdf_replicas.py 3M/results
    python plot_rdf_replicas.py 3M/results --salts CsCl1_3.0M --models pet-mad-1.5-s_40nn_nostress
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PALETTE = ["#EE7733", "#0077BB", "#009988", "#EE3377", "#CC3311", "#33BBEE", "#BBBBBB", "#000000"]
FSIZE = np.array([3.25, 2.20935])  # ACS single-column base size, matching plot_rdf_modelcompare.py

DEFAULT_MODELS = [
    ("pet_sol-s-best_nostress", "solvent (no D3)"),
    ("pet_sol-s-best_nostress_D3_r20", "solvent + D3"),
    ("pet-mad-1.5-s_40nn_nostress", "base (PET-MAD)"),
]
SALT_IONS = {
    "NaCl1_3.0M": ("Na", "Cl"),
    "CaCl2_3.0M": ("Ca", "Cl"),
    "CsCl1_3.0M": ("Cs", "Cl"),
    "NaCl1_1.0M": ("Na", "Cl"),
    "CaCl2_1.0M": ("Ca", "Cl"),
    "CsCl1_1.0M": ("Cs", "Cl"),
}

_BLOCK_RE = re.compile(r"^(?P<pair>.+)_block(?P<block>\d+)_rep(?P<rep>\d+)\.csv$")


def load_replica_curves(folder: Path, pair: str):
    """Groups <pair>_block<N>_rep<R>.csv by replica, averages each
    replica's own blocks. Returns {replica_id: (r, g)}, or {} if none found."""
    by_rep = {}
    for path in folder.glob(f"{pair}_block*_rep*.csv"):
        m = _BLOCK_RE.match(path.name)
        if not m or m.group("pair") != pair:
            continue
        rep = int(m.group("rep"))
        arr = np.loadtxt(path, delimiter=",", skiprows=1)
        by_rep.setdefault(rep, []).append(arr)

    curves = {}
    for rep, blocks in by_rep.items():
        r = blocks[0][:, 0]
        g_mean = np.mean([b[:, 1] for b in blocks], axis=0)
        curves[rep] = (r, g_mean)
    return curves


def load_pooled(folder: Path, pair: str):
    path = folder / f"{pair}.csv"
    if not path.is_file():
        return None
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    return arr[:, 0], arr[:, 1]


def plot_panel(ax, pair, curves, pooled):
    for i, rep in enumerate(sorted(curves)):
        r, g = curves[rep]
        ax.plot(r, g, color=PALETTE[i % len(PALETTE)], lw=1.2, alpha=0.85,
                 label=f"replica {rep}")
    if pooled is not None:
        r_p, g_p = pooled
        ax.plot(r_p, g_p, color="0.15", lw=1.8, ls="--", alpha=0.9,
                 label="combined (all replicas)", zorder=5)
    ax.axhline(1, c="k", ls="dotted", lw=0.8)


def plot_salt_model(salt, model_dir, model_label, results_root, outdir, xlim, formats):
    cation, anion = SALT_IONS[salt]
    folder = results_root / model_dir / salt

    panels = [
        (f"{cation}{cation}", "ion-ion", rf"$g_{{\mathrm{{{cation}{cation}}}}}(r)$"),
        (f"{cation}{anion}", "ion-counterion", rf"$g_{{\mathrm{{{cation}{anion}}}}}(r)$"),
        (f"{cation}O", "ion-O", rf"$g_{{\mathrm{{{cation}O}}}}(r)$"),
        ("OO", "O-O", r"$g_{\mathrm{OO}}(r)$"),
        (f"{anion}{anion}", "ion-ion (anion)", rf"$g_{{\mathrm{{{anion}{anion}}}}}(r)$"),
        (f"{anion}O", "ion-O (anion)", rf"$g_{{\mathrm{{{anion}O}}}}(r)$"),
    ]

    kept = []
    for pair, panel_name, ylabel in panels:
        curves = load_replica_curves(folder, pair)
        if not curves:
            print(f"  [SKIP] {salt}/{model_dir}/{pair}: no {pair}_block*_rep*.csv found in {folder}")
            continue
        pooled = load_pooled(folder, pair)
        kept.append((pair, panel_name, ylabel, curves, pooled))

    if not kept:
        print(f"  [SKIP] {salt}/{model_dir}: no RDF replica data found for any panel")
        return

    fig, axes = plt.subplots(len(kept), 1, sharex=True,
                              figsize=(1.3 * FSIZE[0], 1.3 * FSIZE[1] * len(kept)),
                              dpi=200)
    if len(kept) == 1:
        axes = [axes]

    for ax, (pair, panel_name, ylabel, curves, pooled) in zip(axes, kept):
        plot_panel(ax, pair, curves, pooled)
        ax.set_ylabel(ylabel)
        ax.set_xlim(*xlim)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.legend(fontsize=6, loc="upper right", frameon=False,
                  title=panel_name, title_fontsize=6)

    axes[-1].set_xlabel(r"$r\,(\mathrm{\AA})$")
    axes[0].set_title(f"{salt} / {model_label}")

    fig.align_labels()
    fig.tight_layout(h_pad=0, w_pad=0)
    fig.subplots_adjust(hspace=0)

    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        outpath = outdir / f"rdf_replicas_{salt}_{model_dir}.{ext}"
        fig.savefig(outpath, bbox_inches="tight", dpi=200, transparent=False)
        print(f"  -> Saved: {outpath}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Per-replica RDF panel plots (visual replica-agreement check), "
                    "one combined multi-panel figure per (salt, model) group.")
    parser.add_argument("results_root", help="e.g. 3M/results")
    parser.add_argument("--salts", nargs="+", default=list(SALT_IONS.keys()))
    parser.add_argument("--models", nargs="+", default=None,
                         help="Model directory names (default: this project's 3 standard models)")
    parser.add_argument("--labels", nargs="+", default=None,
                         help="Legend/title labels for --models, same order")
    parser.add_argument("--xlim", nargs=2, type=float, default=[1, 12.5])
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

    outdir = Path(args.outdir).resolve() if args.outdir else results_root / "plots"

    print(f"Models: {[lbl for _, lbl in models]}")
    print(f"Salts: {args.salts}\n")

    for salt in args.salts:
        if salt not in SALT_IONS:
            print(f"Unknown salt {salt}, skipping")
            continue
        for model_dir, model_label in models:
            print(f"Plotting {salt} / {model_label} ...")
            plot_salt_model(salt, model_dir, model_label, results_root, outdir,
                             tuple(args.xlim), args.formats)


if __name__ == "__main__":
    main()
