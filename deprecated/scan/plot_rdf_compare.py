#!/usr/bin/env python3
"""
Overlay ion-O RDFs from TWO models, each shown with its LLPR-committee
epistemic uncertainty band, for direct model-vs-model comparison.

Takes two result folders (one per MLIP model/variant), each expected to
contain the per-ion LLPR-reweighted RDF npz written by reweight.py
(EnsembleReweightedInterRDF's output: r, rdf_baseline, rdf_mean, rdf_std,
rdf_reweighted, validity). Two on-disk layouts are auto-detected per ion:

    <dir>/<ion>-reweight-rdf.npz          (flat, current run-rdf.sh output)
    <dir>/<ion>/<ion>O_reweighted.npz     (nested, batch-driver convention)

For each ion present in BOTH inputs, plots g(r) vs r as rdf_mean with a
shaded rdf_std band (the beta*std(h) committee/epistemic uncertainty from
Eq. 24 reweighting -- NOT the block-average uncertainty compute_rdfs.py
writes; that's a different, statistical, source of error and is
deliberately not mixed in here). One curve+band per model, overlaid.

Figures produced (all in --outdir):
    <ion>_rdf_compare.{png,pdf}      one figure per common ion
    rdf_compare_grid.{png,pdf}       small-multiples panel, all common ions

Styling matches plot-mrt-rdf.py: mpltex's ACS decorator if available
(falls back to plain matplotlib), png+pdf @ 300 dpi, alpha=0.3 grid,
frameless legend below the axes.

Usage:
    python plot_rdf_compare.py \\
        --dir-a result-reweight/PET-MAD-40nn-nostress --label-a "base" \\
        --dir-b result-reweight/PET-SOL-S-nostress     --label-b "solvent (no D3)"
"""

import argparse
import math
import string
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
fsize = (1.7575, 1.8)  # matches plot-mrt-rdf.py's height; width is that figure's width -5%
try:
    import mpltex
    HAVE_MPLTEX = True
except Exception:
    HAVE_MPLTEX = False

# --------------------------------------------------------------------------
# Plot styling constants
# --------------------------------------------------------------------------

MODEL_COLORS = ["#0077BB", "#EE7733", "#009988", "#CC3311"]
BAND_ALPHA = 0.25
LINEWIDTH = 1.2


# --------------------------------------------------------------------------
# Discovery / loading
# --------------------------------------------------------------------------

def find_ion_npz(model_dir: Path, suffix: str = "-reweight-rdf.npz"):
    """ion -> Path, trying both on-disk layouts (flat, then nested).

    suffix selects the flat-layout files: "-reweight-rdf.npz" (Eq. 24) or
    "-reweight-rdf-eq22.npz" (Eq. 22 exact).
    """
    found = {}
    for f in sorted(model_dir.glob(f"*{suffix}")):
        ion = f.name[: -len(suffix)]
        found[ion] = f
    for f in sorted(model_dir.glob("*/*O_reweighted.npz")):
        ion = f.parent.name
        found.setdefault(ion, f)
    return found


def load_reweighted_rdf(path: Path):
    """Returns (r, g_mean, g_std, validity_max) or None on load failure.

    g_std is None if the npz has no 'rdf_std' key -- plotted without a
    band rather than a fabricated zero-width one.
    """
    try:
        data = np.load(path)
    except Exception as exc:
        print(f"    [SKIP] {path}: could not load ({exc})")
        return None
    if "r" not in data or "rdf_mean" not in data:
        print(f"    [SKIP] {path}: missing 'r'/'rdf_mean' "
              f"(available keys: {list(data.keys())})")
        return None
    r = data["r"]
    g_mean = data["rdf_mean"]
    g_std = data["rdf_std"] if "rdf_std" in data else None
    validity_max = float(data["validity"].max()) if "validity" in data else None
    return r, g_mean, g_std, validity_max


def load_model_rdfs(model_dir: Path, ions=None, suffix: str = "-reweight-rdf.npz"):
    """Returns dict ion -> (r, g_mean, g_std, validity_max)."""
    ion_paths = find_ion_npz(model_dir, suffix)
    if ions:
        ion_paths = {k: v for k, v in ion_paths.items() if k in ions}
    out = {}
    for ion, path in ion_paths.items():
        loaded = load_reweighted_rdf(path)
        if loaded is None:
            continue
        r, g_mean, g_std, validity_max = loaded
        out[ion] = (r, g_mean, g_std, validity_max)
        vstr = f"  validity_max={validity_max:.3g}" if validity_max is not None else ""
        if validity_max is not None and validity_max > 1.0:
            vstr += "  [WARN: beta*std(h) > 1, Eq. 24 may be unreliable]"
        print(f"  [{ion:>3s}] loaded from {path.name}{vstr}")
    return out


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def _plot_one(ax, r, g_mean, g_std, color, label):
    ax.plot(r, g_mean, color=color, linewidth=LINEWIDTH, label=label, zorder=3)
    if g_std is not None:
        ax.fill_between(r, g_mean - g_std, g_mean + g_std,
                         color=color, alpha=BAND_ALPHA, linewidth=0, zorder=2)


def _style_axes(ax, ion):
    xlabel = r"$r$ (\AA)" if HAVE_MPLTEX else "r (A)"
    ylabel = r"$g(r)$" if HAVE_MPLTEX else "g(r)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(2,8)
    ax.set_ylim(0,3)
    # No ax.set_title: this panel is embedded in a labeled composite figure
    # (body.tex draws its own "(b)" corner label), and a title added extra
    # height that made this panel taller than the sibling MRT-vs-ratio
    # panel at the same nominal figsize.
    ax.grid(alpha=0.3)
    ax.minorticks_on()
    ax.axhline(1.0, color="k", linewidth=0.5, linestyle=":", zorder=1)


def _add_panel_label(ax, label):
    """Draw a bold (a)/(b)/(c)-style corner label in place of a per-panel
    title/caption, for assembling into a multi-panel composite figure."""
    if label:
        ax.text(0.04, 0.95, f"({label})", transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top", ha="left")


def _make_single(ion, data_a, data_b, label_a, label_b, r_max=None, panel_label=None):
    fig, ax = plt.subplots(figsize=fsize)
    for (r, g_mean, g_std, _), color, label in (
        (data_a, MODEL_COLORS[0], label_a),
        (data_b, MODEL_COLORS[1], label_b),
    ):
        if r_max is not None:
            mask = r <= r_max
            r, g_mean = r[mask], g_mean[mask]
            g_std = g_std[mask] if g_std is not None else None
        _plot_one(ax, r, g_mean, g_std, color, label)
    _style_axes(ax, ion)
    _add_panel_label(ax, panel_label)
    # Fixed corner (not loc="best") and a smaller font: "best" was picking
    # a placement that overflowed the axes/canvas at this compact figsize,
    # inflating the saved bbox_inches="tight" width beyond the sibling
    # MRT-vs-ratio panel, which has no legend.
    ax.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.5,
              borderaxespad=0.3)
    # Without this, labels/ticks can overflow the declared fsize canvas and
    # bbox_inches="tight" (at save time) expands the saved file to include
    # that overflow -- which was making this panel's saved PDF larger than
    # its nominal figsize, and larger than the sibling MRT-vs-ratio panel
    # (whose script already calls tight_layout()).
    fig.tight_layout()
    return fig


if HAVE_MPLTEX:
    make_single = mpltex.acs_decorator(_make_single)
else:
    make_single = _make_single


def _make_grid(common_ions, results_a, results_b, label_a, label_b, r_max=None,
                panel_label_start="a"):
    n = len(common_ions)
    ncols = min(4, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows),
                              squeeze=False)
    start_idx = string.ascii_lowercase.index(panel_label_start)
    panel_labels = {}
    for idx, ion in enumerate(common_ions):
        ax = axes[idx // ncols][idx % ncols]
        for data, color, label in (
            (results_a[ion], MODEL_COLORS[0], label_a),
            (results_b[ion], MODEL_COLORS[1], label_b),
        ):
            r, g_mean, g_std, _ = data
            if r_max is not None:
                mask = r <= r_max
                r, g_mean = r[mask], g_mean[mask]
                g_std = g_std[mask] if g_std is not None else None
            _plot_one(ax, r, g_mean, g_std, color, label)
        k = start_idx + idx  # beyond 'z' continue as aa, bb, ... (>26 panels)
        letter = string.ascii_lowercase[k % 26] * (k // 26 + 1)
        panel_labels[letter] = ion
        _add_panel_label(ax, letter)
        ax.grid(alpha=0.3)
        ax.axhline(1.0, color="k", linewidth=0.4, linestyle=":", zorder=1)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    if n < nrows * ncols:
        # Reuse the first empty grid cell to hold the legend, inside the
        # plot area rather than dangling below the whole figure.
        legend_ax = axes[n // ncols][n % ncols]
        legend_ax.axis("on")
        legend_ax.set_xticks([])
        legend_ax.set_yticks([])
        for spine in legend_ax.spines.values():
            spine.set_visible(False)
        legend_ax.legend(handles, labels, loc="center", frameon=True, fontsize=8)
    else:
        axes[-1][-1].legend(handles, labels, loc="lower right", frameon=True, fontsize=7)
    fig.supxlabel(r"$r$ (\AA)" if HAVE_MPLTEX else "r (A)")
    fig.supylabel(r"$g(r)$" if HAVE_MPLTEX else "g(r)")
    fig.tight_layout()
    return fig, panel_labels


if HAVE_MPLTEX:
    make_grid = mpltex.acs_decorator(_make_grid)
else:
    make_grid = _make_grid


def save_fig(fig, outdir: Path, name: str, formats):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        outpath = outdir / f"{name}.{ext}"
        fig.savefig(outpath, bbox_inches="tight", dpi=300, transparent=False)
        print(f"-> Saved: {outpath}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Overlay LLPR-reweighted ion-O RDFs from two models, "
                     "with epistemic (committee) uncertainty bands.")
    parser.add_argument("--dir-a", required=True,
                         help="First model's result folder (see module docstring "
                              "for the two accepted on-disk layouts).")
    parser.add_argument("--dir-b", required=True,
                         help="Second model's result folder.")
    parser.add_argument("--label-a", default=None,
                         help="Legend label for --dir-a (default: its folder name).")
    parser.add_argument("--label-b", default=None,
                         help="Legend label for --dir-b (default: its folder name).")
    parser.add_argument("--suffix", default="-reweight-rdf.npz",
                         help="Flat-layout npz suffix: -reweight-rdf.npz (Eq. 24, "
                              "default) or -reweight-rdf-eq22.npz (Eq. 22).")
    parser.add_argument("--ions", nargs="*", default=None,
                         help="Restrict to these ions (default: autodiscover, "
                              "intersected across both dirs).")
    parser.add_argument("--r-max", type=float, default=None,
                         help="Trim the x-axis to r <= this value (A). "
                              "Default: full range as stored in the npz.")
    parser.add_argument("--outdir", default="plots",
                         help="Output folder (default: ./plots)")
    parser.add_argument("--formats", nargs="*", default=["png", "pdf"],
                         help="Output file formats (default: png pdf)")
    parser.add_argument("--no-save", action="store_true",
                         help="Show plots interactively instead of saving")
    parser.add_argument("--no-single-plots", action="store_true",
                         help="Skip the per-ion figures (grid panel only)")
    parser.add_argument("--no-grid-plot", action="store_true",
                         help="Skip the combined small-multiples panel")
    parser.add_argument("--panel-label", default=None,
                         help="Draw a bold (X) corner label on each single-ion plot, "
                              "e.g. 'b', for assembling into a multi-panel composite "
                              "figure. Default: no label (unchanged behavior).")
    parser.add_argument("--panel-label-start", default="a",
                         help="Starting letter for the grid plot's per-ion (a)/(b)/(c)... "
                              "corner labels, so lettering can continue from wherever "
                              "other composite-figure panels left off. Default: 'a'.")
    args = parser.parse_args()

    dir_a = Path(args.dir_a).resolve()
    dir_b = Path(args.dir_b).resolve()
    if not dir_a.is_dir():
        parser.error(f"--dir-a not found: {dir_a}")
    if not dir_b.is_dir():
        parser.error(f"--dir-b not found: {dir_b}")

    label_a = args.label_a or dir_a.name
    label_b = args.label_b or dir_b.name

    print(f"Loading '{label_a}' from {dir_a}")
    results_a = load_model_rdfs(dir_a, args.ions, args.suffix)
    print(f"\nLoading '{label_b}' from {dir_b}")
    results_b = load_model_rdfs(dir_b, args.ions, args.suffix)

    common_ions = sorted(set(results_a) & set(results_b))
    only_a = sorted(set(results_a) - set(results_b))
    only_b = sorted(set(results_b) - set(results_a))
    if only_a:
        print(f"\n[NOTE] ions only in '{label_a}': {only_a}")
    if only_b:
        print(f"[NOTE] ions only in '{label_b}': {only_b}")
    if not common_ions:
        print("No ions in common between the two dirs -- nothing to plot.")
        sys.exit(1)

    print(f"\nPlotting {len(common_ions)} ion(s): {common_ions}")
    outdir = Path(args.outdir).resolve()

    for ion in ([] if args.no_single_plots else common_ions):
        fig = make_single(ion, results_a[ion], results_b[ion], label_a, label_b,
                           r_max=args.r_max, panel_label=args.panel_label)
        if not args.no_save:
            save_fig(fig, outdir, f"{ion}_rdf_compare", args.formats)
        else:
            plt.figure(fig.number)
            plt.show()
        plt.close(fig)

    if not args.no_grid_plot:
        fig, panel_labels = make_grid(common_ions, results_a, results_b, label_a, label_b,
                                       r_max=args.r_max,
                                       panel_label_start=args.panel_label_start)
        if not args.no_save:
            save_fig(fig, outdir, "rdf_compare_grid", args.formats)
            outdir.mkdir(parents=True, exist_ok=True)
            labels_path = outdir / "rdf_compare_grid_panel_labels.txt"
            with open(labels_path, "w") as f:
                for letter, ion in sorted(panel_labels.items()):
                    f.write(f"({letter}) {ion}\n")
            print(f"-> Saved: {labels_path}")
            print("Panel labels: " + ", ".join(f"({l}) {i}" for l, i in sorted(panel_labels.items())))
        else:
            plt.figure(fig.number)
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
