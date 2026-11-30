#!/usr/bin/env python3
"""
Per-replica RDF plots with each replica's OWN block-to-block uncertainty
shown as a shaded band -- extends plot_rdf_replicas.py (which plots each
replica's block-averaged curve as a bare line, no uncertainty) to answer a
sharper question: is a given replica's RDF feature (e.g. an extra peak not
seen in the other replicas of the same group) resolved above that replica's
own block noise, or is it consistent with just one or two noisy blocks?

Reads the same scan.py per-block-per-replica RDF CSVs
(<Pair>_block<N>_rep<R>.csv, columns r,g(r)) as plot_rdf_replicas.py, but
instead of only averaging each replica's blocks, also computes the
block-to-block std (ddof=1, same convention as scan.py's own g_std column
and this project's CLAUDE.md) *within that one replica*, and plots it as a
fill_between band around that replica's mean curve. The group's pooled
<Pair>.csv is still overlaid as a thicker dashed reference line, as in
plot_rdf_replicas.py.

Scoped to a single primary ion (--primary-ion, default Ca) and salt
(--salts, default CaCl2_3.0M only) for now -- i.e. just the ion-ion,
ion-counterion and ion-O panels for that one ion, not the full 6-panel set
plot_rdf_replicas.py produces. Extend to other ions/salts via --primary-ion
and --salts.

Usage:
    python plot_rdf_replica_blockerr.py 3M/results
    python plot_rdf_replica_blockerr.py 3M/results --primary-ion Ca --salts CaCl2_3.0M
    python plot_rdf_replica_blockerr.py 3M/results --sem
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


def load_replica_block_stats(folder: Path, pair: str):
    """Groups <pair>_block<N>_rep<R>.csv by replica. Returns
    {replica_id: (r, mean, std_or_None, n_blocks, g_blocks)} -- std is None
    (not a fabricated 0) when a replica has fewer than 2 blocks to take a
    std over. g_blocks is the list of that replica's own raw per-block g(r)
    arrays (same order as read), for plotting each block individually
    rather than only the mean/std summary."""
    by_rep = {}
    for path in folder.glob(f"{pair}_block*_rep*.csv"):
        m = _BLOCK_RE.match(path.name)
        if not m or m.group("pair") != pair:
            continue
        rep = int(m.group("rep"))
        arr = np.loadtxt(path, delimiter=",", skiprows=1)
        by_rep.setdefault(rep, []).append(arr)

    stats = {}
    for rep, blocks in by_rep.items():
        r = blocks[0][:, 0]
        g_blocks = [b[:, 1] for b in blocks]
        g_stack = np.stack(g_blocks, axis=0)
        g_mean = g_stack.mean(axis=0)
        g_std = g_stack.std(axis=0, ddof=1) if len(blocks) >= 2 else None
        stats[rep] = (r, g_mean, g_std, len(blocks), g_blocks)
    return stats


def load_pooled(folder: Path, pair: str):
    path = folder / f"{pair}.csv"
    if not path.is_file():
        return None
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    return arr[:, 0], arr[:, 1]


def plot_panel(ax, pair, stats, pooled, use_sem):
    for i, rep in enumerate(sorted(stats)):
        r, g_mean, g_std, n_blocks, g_blocks = stats[rep]
        color = PALETTE[i % len(PALETTE)]
        for g_block in g_blocks:
            ax.plot(r, g_block, color=color, lw=1.0, alpha=0.6, zorder=1)
        ax.plot(r, g_mean, color=color, lw=0.6, alpha=1.0, label=f"replica {rep}", zorder=3)
        if g_std is not None:
            band = g_std / np.sqrt(n_blocks) if use_sem else g_std
            ax.fill_between(r, g_mean - band, g_mean + band, color=color, alpha=0.2, lw=0)
        else:
            print(f"    [note] replica {rep}: only {n_blocks} block(s), no band drawn")
    if pooled is not None:
        r_p, g_p = pooled
        ax.plot(r_p, g_p, color="0.15", lw=1.8, ls="--", alpha=0.9,
                 label="combined (all replicas)", zorder=5)
    ax.axhline(1, c="k", ls="dotted", lw=0.8)


def plot_salt_model(salt, model_dir, model_label, primary_ion, results_root, outdir,
                     xlim, formats, use_sem):
    cation, anion = SALT_IONS[salt]
    if primary_ion not in (cation, anion):
        print(f"  [SKIP] {salt}: primary ion {primary_ion} is not one of ({cation}, {anion})")
        return
    other_ion = anion if primary_ion == cation else cation
    folder = results_root / model_dir / salt

    panels = [
        (f"{primary_ion}{primary_ion}", "ion-ion", rf"$g_{{\mathrm{{{primary_ion}{primary_ion}}}}}(r)$"),
        (f"{primary_ion}{other_ion}", "ion-counterion", rf"$g_{{\mathrm{{{primary_ion}{other_ion}}}}}(r)$"),
        (f"{primary_ion}O", "ion-O", rf"$g_{{\mathrm{{{primary_ion}O}}}}(r)$"),
    ]

    kept = []
    for pair, panel_name, ylabel in panels:
        stats = load_replica_block_stats(folder, pair)
        if not stats:
            print(f"  [SKIP] {salt}/{model_dir}/{pair}: no {pair}_block*_rep*.csv found in {folder}")
            continue
        pooled = load_pooled(folder, pair)
        kept.append((pair, panel_name, ylabel, stats, pooled))

    if not kept:
        print(f"  [SKIP] {salt}/{model_dir}: no RDF replica data found for any panel")
        return

    fig, axes = plt.subplots(len(kept), 1, sharex=True,
                              figsize=(1.3 * FSIZE[0], 1.3 * FSIZE[1] * len(kept)),
                              dpi=200)
    if len(kept) == 1:
        axes = [axes]

    for ax, (pair, panel_name, ylabel, stats, pooled) in zip(axes, kept):
        print(f"  Plotting {pair} ...")
        plot_panel(ax, pair, stats, pooled, use_sem)
        ax.set_ylabel(ylabel)
        ax.set_xlim(*xlim)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.legend(fontsize=6, loc="upper right", frameon=False,
                  title=panel_name, title_fontsize=6)

    band_kind = "block SEM" if use_sem else "block std (ddof=1)"
    axes[-1].set_xlabel(r"$r\,(\mathrm{\AA})$")
    axes[0].set_title(f"{salt} / {model_label}  (band = per-replica {band_kind})")

    fig.align_labels()
    fig.tight_layout(h_pad=0, w_pad=0)
    fig.subplots_adjust(hspace=0)

    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        outpath = outdir / f"rdf_replica_blockerr_{salt}_{model_dir}_{primary_ion}.{ext}"
        fig.savefig(outpath, bbox_inches="tight", dpi=200, transparent=False)
        print(f"  -> Saved: {outpath}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Per-replica RDF panel plots with each replica's own "
                    "block-to-block uncertainty shown as a shaded band, for "
                    "one primary ion at a time.")
    parser.add_argument("results_root", help="e.g. 3M/results")
    parser.add_argument("--primary-ion", default="Ca",
                         help="Ion to build ion-ion/ion-counterion/ion-O panels for "
                              "(default: Ca)")
    parser.add_argument("--salts", nargs="+", default=["CaCl2_3.0M"],
                         help="Salt_molarity group names (default: CaCl2_3.0M only)")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Model directory names (default: this project's 3 standard models)")
    parser.add_argument("--labels", nargs="+", default=None,
                         help="Legend/title labels for --models, same order")
    parser.add_argument("--sem", action="store_true",
                         help="Show each replica's block SEM (std/sqrt(n_blocks)) "
                              "instead of the raw block-to-block std")
    parser.add_argument("--xlim", nargs=2, type=float, default=[1, 8])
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

    print(f"Primary ion: {args.primary_ion}")
    print(f"Models: {[lbl for _, lbl in models]}")
    print(f"Salts: {args.salts}\n")

    for salt in args.salts:
        if salt not in SALT_IONS:
            print(f"Unknown salt {salt}, skipping")
            continue
        for model_dir, model_label in models:
            print(f"Plotting {salt} / {model_label} ...")
            plot_salt_model(salt, model_dir, model_label, args.primary_ion,
                             results_root, outdir, tuple(args.xlim), args.formats, args.sem)


if __name__ == "__main__":
    main()
