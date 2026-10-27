#!/usr/bin/env python3
"""
Overlay the ion-O potential of mean force W(r) = -ln g(r) (k_B T) of TWO models, each with its
LLPR-committee uncertainty band, for direct model-vs-model comparison. PMF counterpart of
plot_rdf_compare.py (same layout, arguments and output files).

Input: the simpleF files of rdf_cov_reweight_F.py (g0, g_ens, counts), <dir>/<Ion><suffix>.
Line = baseline W0 = -ln g0 (the model's own trajectory); light band = committee +- std over the
members of W_i(r) (bins with >= --min-counts pairs). Optional --blocks-dir-a/-b (scan.py result
folder of that model, as in plot_committee_members.py): dark band = sampling +- SE/g (first order).

Figures (in --outdir): <ion>_pmf_compare.{png,pdf} per common ion, pmf_compare_grid.{png,pdf}.
"""
import argparse
import math
import string
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpltex

import llpr_pmf as P

fsize = (1.7575, 1.8)  # same as plot_rdf_compare.py
MODEL_COLORS = ["#0077BB", "#EE7733"]
BAND_ALPHA = 0.25
LINEWIDTH = 1.2
YLABEL = r"$W(r)$ ($k_\mathrm{B}T$)"
QUANTITY = "w"  # --quantity: "w" = PMF W(r) (default), "g" = the RDF g(r) itself, same bands


def load(path, ion, blocks_dir, min_counts):
    d = P.load(path)
    se_g = P.load_sampling_se(blocks_dir, ion, d["r"]) if blocks_dir else None
    if QUANTITY == "g":
        d["y0"] = d["g0"]
        s = np.std(d["z"]["g_ens"], axis=1, ddof=1)
        d["sig"] = np.where(d["counts"] >= min_counts, s, np.nan)
        d["sig_s"] = se_g
        return d
    d["y0"] = d["w0"]
    d["sig"] = P.committee_sigma_w(d, min_counts)
    d["sig_s"] = P.sampling_sigma_w(d, se_g) if blocks_dir else None
    return d


def _plot_one(ax, d, color, label, r_max):
    m = d["r"] <= r_max if r_max else slice(None)
    r, w0, sig, sig_s = d["r"][m], d["y0"][m], d["sig"][m], d["sig_s"]
    ax.plot(r, w0, color=color, linewidth=LINEWIDTH, label=label, zorder=3)
    ax.fill_between(r, w0 - sig, w0 + sig, color=color, alpha=BAND_ALPHA, linewidth=0, zorder=2)
    if sig_s is not None:
        ax.fill_between(r, w0 - sig_s[m], w0 + sig_s[m], color=color, alpha=0.9, linewidth=0, zorder=4)


def _limits(ax, datas, a):
    ax.set_xlim(a.xlim[0], a.xlim[1])
    if QUANTITY == "g":
        hi = max(np.nanmax(d["g0"][(d["r"] >= a.xlim[0]) & (d["r"] <= a.xlim[1])]) for d in datas)
        ax.set_ylim(0.0, 1.08 * hi)
        return
    lims = [P.ylim_pmf(d, a.xlim[0], a.xlim[1], a.y_span) for d in datas]
    ax.set_ylim(min(l[0] for l in lims), max(l[1] for l in lims))


def _add_panel_label(ax, label):
    if label:
        ax.text(0.04, 0.95, f"({label})", transform=ax.transAxes, fontsize=9, fontweight="bold",
                va="top", ha="left")


@mpltex.acs_decorator
def make_single(ion, da, db, label_a, label_b, a):
    fig, ax = plt.subplots(figsize=fsize)
    for d, color, label in ((da, MODEL_COLORS[0], label_a), (db, MODEL_COLORS[1], label_b)):
        _plot_one(ax, d, color, label, a.r_max)
    ax.set_xlabel(r"$r$ (\AA)")
    ax.set_ylabel(YLABEL)
    _limits(ax, (da, db), a)
    ax.grid(alpha=0.3)
    ax.minorticks_on()
    ax.axhline(1.0 if QUANTITY == "g" else 0.0, color="k", linewidth=0.5, linestyle=":", zorder=1)
    _add_panel_label(ax, a.panel_label)
    ax.legend(loc="lower right", frameon=False, fontsize=6.5, handlelength=1.5, borderaxespad=0.3)
    fig.tight_layout()
    return fig


@mpltex.acs_decorator
def make_grid(ions, res_a, res_b, label_a, label_b, a):
    n = len(ions)
    ncols = min(4, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), squeeze=False)
    start = string.ascii_lowercase.index(a.panel_label_start)
    labels = {}
    for idx, ion in enumerate(ions):
        ax = axes[idx // ncols][idx % ncols]
        for d, color, label in ((res_a[ion], MODEL_COLORS[0], label_a), (res_b[ion], MODEL_COLORS[1], label_b)):
            _plot_one(ax, d, color, label, a.r_max)
        _limits(ax, (res_a[ion], res_b[ion]), a)
        k = start + idx
        letter = string.ascii_lowercase[k % 26] * (k // 26 + 1)
        labels[letter] = ion
        _add_panel_label(ax, letter)
        ax.grid(alpha=0.3)
        ax.axhline(1.0 if QUANTITY == "g" else 0.0, color="k", linewidth=0.4, linestyle=":", zorder=1)
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    handles, hl = axes[0][0].get_legend_handles_labels()
    if n < nrows * ncols:
        lax = axes[n // ncols][n % ncols]
        lax.axis("on")
        lax.set_xticks([])
        lax.set_yticks([])
        for sp in lax.spines.values():
            sp.set_visible(False)
        lax.legend(handles, hl, loc="center", frameon=True, fontsize=8)
    else:
        axes[-1][-1].legend(handles, hl, loc="lower right", frameon=True, fontsize=7)
    fig.supxlabel(r"$r$ (\AA)")
    fig.supylabel(YLABEL)
    fig.tight_layout()
    return fig, labels


def save_fig(fig, outdir, name, formats):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(outdir / f"{name}.{ext}", bbox_inches="tight", dpi=300, transparent=False)
        print(f"-> Saved: {outdir / f'{name}.{ext}'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir-a", required=True)
    p.add_argument("--dir-b", required=True)
    p.add_argument("--label-a", default=None)
    p.add_argument("--label-b", default=None)
    p.add_argument("--blocks-dir-a", default=None, help="scan.py result folder of model A (sampling band)")
    p.add_argument("--blocks-dir-b", default=None, help="scan.py result folder of model B")
    p.add_argument("--suffix", default="-reweight-rdf.npz")
    p.add_argument("--ions", nargs="*", default=None)
    p.add_argument("--r-max", type=float, default=None, help="trim the curves to r <= this value (A)")
    p.add_argument("--xlim", type=float, nargs=2, default=[2.0, 8.0])
    p.add_argument("--y-span", type=float, default=14.0, help="max y range height above the lowest PMF value (k_B T)")
    p.add_argument("--min-counts", type=float, default=1, help="committee band only in bins with >= this many pairs")
    p.add_argument("--outdir", default="plots")
    p.add_argument("--formats", nargs="*", default=["png", "pdf"])
    p.add_argument("--no-single-plots", action="store_true")
    p.add_argument("--no-grid-plot", action="store_true")
    p.add_argument("--panel-label", default=None)
    p.add_argument("--panel-label-start", default="a")
    p.add_argument("--quantity", choices=["w", "g"], default="w",
                   help="w: PMF W(r) (default); g: plot g(r) itself with the same bands (files *_rdf_compare*)")
    a = p.parse_args()
    global QUANTITY, YLABEL
    QUANTITY = a.quantity
    if QUANTITY == "g":
        YLABEL = r"$g(r)$"
    tag = "rdf" if QUANTITY == "g" else "pmf"
    if not a.suffix.startswith(("-", "_")):
        a.suffix = "-" + a.suffix
    da, db = Path(a.dir_a), Path(a.dir_b)
    label_a, label_b = a.label_a or da.name, a.label_b or db.name
    names = lambda d: {f.name[: -len(a.suffix)] for f in d.glob(f"*{a.suffix}")}
    ions = sorted((names(da) & names(db)) & set(a.ions or names(da)))
    if not ions:
        print("No ions in common between the two dirs -- nothing to plot.")
        sys.exit(1)
    res_a = {i: load(da / f"{i}{a.suffix}", i, a.blocks_dir_a, a.min_counts) for i in ions}
    res_b = {i: load(db / f"{i}{a.suffix}", i, a.blocks_dir_b, a.min_counts) for i in ions}
    outdir = Path(a.outdir)
    if not a.no_single_plots:
        for ion in ions:
            fig = make_single(ion, res_a[ion], res_b[ion], label_a, label_b, a)
            save_fig(fig, outdir, f"{ion}_{tag}_compare", a.formats)
            plt.close(fig)
    if not a.no_grid_plot:
        fig, labels = make_grid(ions, res_a, res_b, label_a, label_b, a)
        save_fig(fig, outdir, f"{tag}_compare_grid", a.formats)
        with open(outdir / f"{tag}_compare_grid_panel_labels.txt", "w") as f:
            for letter, ion in sorted(labels.items()):
                f.write(f"({letter}) {ion}\n")
        plt.close(fig)


if __name__ == "__main__":
    main()
