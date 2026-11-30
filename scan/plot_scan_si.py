#!/usr/bin/env python3
"""
Per-group and per-ion scan figures from scan/paper-data/ (export_paper_data.py).

    mrt-dF/<model>/mrt_dF_<group>     dF vs ln(<tau>/ps) for one model and one ion group, OLS fit + R^2.
                                      y error bars: LLPR committee sigma(dF); for pet-sol-d3 (no LLPR run)
                                      the sampling sigma(dF). x error bars: MRT convergence proxy.
    rdf-compare/<Ion>_rdf_compare     g(r) of PET-MAD, PET-SOL and PET-SOL + D3; light band: committee sigma,
                                      dark band: sampling SE (only the sampling band for pet-sol-d3)

Output: scan/paper-figures/...{png,pdf}
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import linregress

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotstyle as ps
import paper_data
from plot_scan_figure import load_summary, ions_both

HERE = Path(__file__).resolve().parent
MODELS = ("pet-mad", "pet-sol", "pet-sol-d3")
GROUPS = ("alkali", "alkaline_earth", "halide", "lanthanide")
# (model, ion) pairs left out of the dF vs ln<tau> plots: At for every model (left out of the paper, user request
# 2026-11-20; until then PET-MAD At was shown like every other system, user request 2026-10-26)
MRT_EXCLUDE = {(m, "At") for m in MODELS}


@ps.acs
def plot_mrt_group(rows, model, group, out):
    st = ps.MODEL_STYLE[model]
    fig, ax = plt.subplots(figsize=(2.2, 2.0))
    x = np.array([r["ln_mrt"] for r in rows])
    y = np.array([r["dF"] for r in rows])
    yerr = np.array([r["sigma_dF_committee"] if np.isfinite(r["sigma_dF_committee"]) else r["sigma_dF_sampling"]
                     for r in rows])
    xerr = np.array([r["sigma_mrt_ps"] / r["mrt_ps"] for r in rows])
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=st["color"], elinewidth=0.6, capsize=1.2, zorder=2)
    ax.scatter(x, y, s=ps.MARKER_SIZE, marker=st["marker"], c=st["color"], zorder=3, **ps.EDGE)
    for r in rows:
        ax.annotate(r["ion"], (r["ln_mrt"], r["dF"]), xytext=(3, 2), textcoords="offset points", fontsize=5)
    ax.margins(0.15)
    if len(rows) >= 3:
        fit = linregress(x, y)
        t = np.linspace(*ax.get_xlim(), 50)
        ax.plot(t, fit.intercept + fit.slope * t, color=st["color"], lw=0.8, dashes=(3, 1.5), zorder=1)
        ax.set_xlim(t[0], t[-1])
        ax.text(0.96, 0.05, f"$R^2 = {fit.rvalue**2:.2f}$", transform=ax.transAxes, fontsize=6,
                ha="right", va="bottom")
    ax.set_xlabel(r"$\ln(\langle\tau\rangle/\mathrm{ps})$")
    ax.set_ylabel(r"$\Delta F$ ($k_\mathrm{B}T$)")
    ps.save(fig, out)


@ps.acs
def plot_rdf_compare(ion, data_dir, out, r_max=8.0):
    fig, ax = plt.subplots(figsize=ps.FSIZE_SINGLE)
    r_lo = np.inf
    for m in MODELS:
        try:
            d = paper_data.load(m, ion, data_dir)
        except FileNotFoundError:
            continue
        st = ps.MODEL_STYLE[m]
        r, g = d["r"], d["g"]
        on_top = m == "pet-mad"            # thinner and above the PET-SOL lines so it stays visible where they agree
        ax.plot(r, g, color=st["color"], ls=st["ls"], lw=0.8 if on_top else 1.3, label=st["label"],
                zorder=5 if on_top else 3)
        ax.fill_between(r, g - d["g_committee"], g + d["g_committee"], color=st["color"], alpha=0.25, lw=0,
                        zorder=2)
        ax.fill_between(r, g - d["g_sampling_se"], g + d["g_sampling_se"], color=st["color"], alpha=0.6, lw=0,
                        zorder=4)
        r_lo = min(r_lo, r[np.argmax(g > 0.01)])
    ax.axhline(1, color="k", lw=0.5, ls=":", zorder=1)
    ax.set_xlim(r_lo - 0.2, r_max)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(rf"$r_\mathrm{{{ion}-O}}$ (Å)")
    ax.set_ylabel(r"$g(r)$")
    ax.legend(loc="upper right", frameon=False, fontsize=6, handlelength=1.6)
    ps.save(fig, out)


@ps.acs
def plot_mrt_group_all(summary, group, out):
    """dF vs ln(tau/ps) of all three models for one ion group, one OLS fit per model (in the model's line
    style). Markers: model shape and colour, open for PET-SOL-S + D3 (same colour as PET-SOL-S).
    y error bars: committee sigma(dF), sampling sigma(dF) for pet-sol-d3."""
    fig, ax = plt.subplots(figsize=(ps.FSIZE_SINGLE[0], 2.6), layout="constrained")
    handles = []
    for m in MODELS:
        rows = sorted((r for r in summary[m].values() if r["category"] == group
                       and np.isfinite(r["dF"]) and np.isfinite(r["ln_mrt"]) and (m, r["ion"]) not in MRT_EXCLUDE), key=lambda r: r["ion"])
        if not rows:
            continue
        st = ps.MODEL_STYLE[m]
        x = np.array([r["ln_mrt"] for r in rows])
        y = np.array([r["dF"] for r in rows])
        yerr = np.array([r["sigma_dF_committee"] if np.isfinite(r["sigma_dF_committee"])
                         else r["sigma_dF_sampling"] for r in rows])
        xerr = np.array([r["sigma_mrt_ps"] / r["mrt_ps"] for r in rows])
        open_marker = m.endswith("-d3")
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=st["marker"], ms=4.5, color=st["color"],
                    mfc="w" if open_marker else st["color"], mec=st["color"] if open_marker else "k", mew=0.7,
                    elinewidth=0.6, capsize=1.2, zorder=3)
        if len(rows) >= 3:
            fit = linregress(x, y)
            t = np.linspace(x.min() - 0.2, x.max() + 0.2, 20)
            ax.plot(t, fit.intercept + fit.slope * t, color=st["color"], ls=st["ls"], lw=0.8, zorder=2)
            lab = f"{st['label']} ($R^2 = {fit.rvalue**2:.2f}$)"
        else:
            lab = st["label"]
        handles.append(Line2D([], [], color=st["color"], ls=st["ls"], lw=0.8, marker=st["marker"], ms=4,
                              mfc="w" if open_marker else st["color"], mec=st["color"] if open_marker else "k",
                              mew=0.7, label=lab))
        if m == "pet-sol":                # ion labels once, at the PET-SOL-S points
            for r in rows:
                ax.annotate(r["ion"], (r["ln_mrt"], r["dF"]), xytext=(-3, 4), textcoords="offset points",
                            fontsize=5.5, ha="right")
    ax.margins(0.12)
    ax.set_xlabel(r"$\ln(\langle\tau\rangle/\mathrm{ps})$")
    ax.set_ylabel(r"$\Delta F$ ($k_\mathrm{B}T$)")
    ax.legend(handles=handles, loc="lower right", fontsize=5.5, handlelength=2.0, labelspacing=0.25,
              borderaxespad=0.3)
    ax.text(0.03, 0.96, ps.CATEGORY_STYLE[group]["label"], transform=ax.transAxes, ha="left", va="top",
            fontsize=7)
    ps.save(fig, out, tight=False)


@ps.acs
def plot_mrt_grid(summary, out):
    """One full-width figure: rows = ion groups, columns = models, each panel dF vs ln<tau> with its OLS fit.
    y and x shared within a row, so the three models are compared on identical scales."""
    fig, axes = plt.subplots(len(GROUPS), len(MODELS), figsize=(ps.WIDTH_DOUBLE, 8.4), sharex="row",
                             sharey="row", layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.04, wspace=0.02, hspace=0.04)
    fits = {}
    for i, group in enumerate(GROUPS):
        for j, m in enumerate(MODELS):
            ax, st = axes[i, j], ps.MODEL_STYLE[m]
            rows = sorted((r for r in summary[m].values() if r["category"] == group
                           and np.isfinite(r["dF"]) and np.isfinite(r["ln_mrt"]) and (m, r["ion"]) not in MRT_EXCLUDE), key=lambda r: r["ion"])
            x = np.array([r["ln_mrt"] for r in rows])
            y = np.array([r["dF"] for r in rows])
            yerr = np.array([r["sigma_dF_committee"] if np.isfinite(r["sigma_dF_committee"])
                             else r["sigma_dF_sampling"] for r in rows])
            xerr = np.array([r["sigma_mrt_ps"] / r["mrt_ps"] for r in rows])
            ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=st["color"], elinewidth=0.6, capsize=1.2,
                        zorder=2)
            ax.scatter(x, y, s=18, marker=st["marker"], c=st["color"], zorder=3, **ps.EDGE)
            for r in rows:            # labels below-right of the symbols (the fits run lower-left -> upper-right)
                ax.annotate(r["ion"], (r["ln_mrt"], r["dF"]), xytext=(3, -3), textcoords="offset points",
                            fontsize=5.5, ha="left", va="top")
            if len(rows) >= 3:
                fits[i, j] = linregress(x, y)
                # R^2 top left (empty for a rising fit), below the group name in the first column
                ax.text(0.04, 0.83 if j == 0 else 0.95, f"$R^2 = {fits[i, j].rvalue**2:.2f}$",
                        transform=ax.transAxes, fontsize=6.5, ha="left", va="top")
            ax.margins(0.12)
            if i == 0:
                ax.set_title(st["label"], fontsize=8)
            if j == 0:
                ax.set_ylabel(r"$\Delta F$ ($k_\mathrm{B}T$)")
                ax.text(0.04, 0.95, ps.CATEGORY_STYLE[group]["label"], transform=ax.transAxes, ha="left",
                        va="top", fontsize=7)
            if i == len(GROUPS) - 1:
                ax.set_xlabel(r"$\ln(\langle\tau\rangle/\mathrm{ps})$")
            ax.text(-0.02 if j else -0.24, 1.02, f"({'abcdefghijkl'[i * len(MODELS) + j]})",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=9, fontweight="bold")
    lims = {i: (axes[i, 0].get_xlim(), axes[i, 0].get_ylim()) for i in range(len(GROUPS))}   # data-set limits
    for (i, j), fit in fits.items():  # fit lines across the whole (row-shared) x range
        t = np.array(lims[i][0])
        axes[i, j].plot(t, fit.intercept + fit.slope * t, color="k", lw=0.7, dashes=(3, 1.5), zorder=1)
    for i, (xl, yl) in lims.items():  # keep the ranges set by the data, not by the extended lines
        axes[i, 0].set_xlim(xl)
        axes[i, 0].set_ylim(yl)
    ps.save(fig, out, tight=False)


# label offsets (points) for the uncertainty plot where the default (3, 2) collides
# (negative dx: label to the left of the point, right-aligned)
UQ_LABEL_OFFSET = {"Ba": (-2, 2), "Fr": (3, -6), "Er": (-3, -5), "Ce": (-2, 3), "Gd": (3, -2),
                   "La": (-3, -6), "Li": (3, -1), "Sm": (-3, 3), "Pm": (3, -6)}


@ps.acs
def plot_uq(summary, out):
    """Single column: PET-MAD committee sigma(dF) vs |dF_SOL - dF_MAD| (log-log), one round marker per ion,
    coloured by category and labelled; grey 1/2/3 sigma lines."""
    fig, ax = plt.subplots(figsize=(ps.FSIZE_SINGLE[0], 3.1), layout="constrained")
    xs, ys = [], []
    for ion in ions_both(summary):
        mad, sol = summary["pet-mad"][ion], summary["pet-sol"][ion]
        x, y = mad["sigma_dF_committee"], abs(sol["dF"] - mad["dF"])
        if not (x > 0 and y > 0):          # zero difference cannot be shown on a log axis
            continue
        ax.scatter(x, y, s=22, marker="o", c=ps.CATEGORY_STYLE[mad["category"]]["color"], zorder=3, **ps.EDGE)
        off = UQ_LABEL_OFFSET.get(ion, (3, 2))
        ax.annotate(ion, (x, y), xytext=off, textcoords="offset points", fontsize=5.5, zorder=4,
                    ha="right" if off[0] < 0 else "left")
        xs.append(x)
        ys.append(y)
    lo, hi = 0.7 * min(min(xs), min(ys)), 1.4 * max(max(xs), max(ys))
    t = np.geomspace(lo, hi, 2)
    lines = [ax.plot(t, k * t, color="k" if k == 1 else "0.5", lw=0.8 if k == 1 else 0.6, ls=ls, zorder=1,
                     label=f"{k}$\\sigma$")[0] for k, ls in zip((1, 2, 3), ("--", "-.", ":"))]
    cats = [Line2D([], [], ls="", marker="o", ms=4, mfc=ps.CATEGORY_STYLE[c]["color"], mec="k", mew=0.4,
                   label=ps.CATEGORY_STYLE[c]["label"]) for c in GROUPS]
    ax.add_artist(ax.legend(handles=lines, loc="lower right", fontsize=6, handlelength=1.8, labelspacing=0.2,
                            borderaxespad=0.3))
    ax.legend(handles=cats, loc="upper left", fontsize=6, handletextpad=0.2, labelspacing=0.2, borderaxespad=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_box_aspect(1)
    ax.set_xlabel(r"$\sigma_\mathrm{MAD}(\Delta F)$ ($k_\mathrm{B}T$)")
    ax.set_ylabel(r"$|\Delta F_\mathrm{SOL} - \Delta F_\mathrm{MAD}|$ ($k_\mathrm{B}T$)")
    ps.save(fig, out, tight=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "paper-data"))
    ap.add_argument("--outdir", default=str(HERE / "paper-figures"))
    args = ap.parse_args()
    data_dir, outdir = Path(args.data_dir), Path(args.outdir)
    summary = load_summary(data_dir / "scan_summary.csv")

    for m in MODELS:
        for group in GROUPS:
            rows = [r for r in summary[m].values() if r["category"] == group
                    and np.isfinite(r["dF"]) and np.isfinite(r["ln_mrt"]) and (m, r["ion"]) not in MRT_EXCLUDE]
            if rows:
                plot_mrt_group(sorted(rows, key=lambda r: r["ion"]), m, group,
                               outdir / "mrt-dF" / m / f"mrt_dF_{group}")

    plot_uq(summary, outdir / "uq_dF_sigma_vs_difference")
    plot_mrt_grid(summary, outdir / "mrt-dF" / "mrt_dF_grid")
    for group in GROUPS:
        plot_mrt_group_all(summary, group, outdir / "mrt-dF" / "all-models" / f"mrt_dF_{group}")

    ions = sorted({i for m in MODELS for i in summary.get(m, {})})
    for ion in ions:
        plot_rdf_compare(ion, data_dir, outdir / "rdf-compare" / f"{ion}_rdf_compare")


if __name__ == "__main__":
    main()
