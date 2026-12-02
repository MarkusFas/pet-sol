#!/usr/bin/env python3
"""
Combined scan figure from the data of export_paper_data.py (scan/paper-data/: per-system npz + scan_summary.csv).

    main (scan_figure):
    (a) dF vs r(argmin W), PET-MAD and PET-SOL overlaid; error bars: LLPR committee sigma(dF)
    (b) PET-MAD committee sigma(dF) vs model difference |dF_SOL - dF_MAD|, log-log, with 1/2/3 sigma lines and sigma/2, sigma/3 below the diagonal
    (c) PET-SOL dF vs ln(<tau>/ps) with an OLS fit
    older layouts (--variants): (b) Cs-O PMF of both models (light band: committee sigma, dark band: sampling
    sigma) and (c) dF vs ln(tau) [mrt], sigma vs difference [uq], or Cs-O RDF with the sigma plot as inset in (a) [rdf]
Saved at exactly 7.0 in wide (ACS textwidth), not cropped.

Ions without a finite dF in both models (Be, Mg: g_min = 0) are left out.
At is left out of the paper (EXCLUDE_IONS; user request 2026-11-20).
Output: scan/paper-figures/scan_figure_{mrt,uq}.{png,pdf}
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import linregress

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotstyle as ps
import paper_data

HERE = Path(__file__).resolve().parent
MODELS = ("pet-mad", "pet-sol")
PMF_ION = "Cs"
CATEGORIES = ("alkali", "alkaline_earth", "halide", "lanthanide")
EXCLUDE_IONS = {"At"}     # left out of all scan figures and the SI table (user request 2026-11-20)

# ion label offsets in points for panel (a), placed at the midpoint of the two models' points;
# lanthanides get one group label instead
SPLIT_LABEL_DR = 0.2   # Å
LABEL_OFFSET = { "Li": (5, 2), "Na": (5, 2), "K": (4, 4), "Rb": (2, 6), "Cs": (-3, -9),
                "Fr": (3, 5), "F": (5, 2), "Cl": (0, 6), "Br": (2, 6), "I": (-2, 6),
                "Ca": (5, 0), "Sr": (5, 1), "Ba": (5, 1), "Ra": (5, 1)}


def load_summary(path):
    """{model: {ion: row}} with float columns."""
    out = {m: {} for m in MODELS}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for k in row:
                if k not in ("model", "ion", "category"):
                    row[k] = float(row[k])
            out.setdefault(row["model"], {})[row["ion"]] = row
    return out


def load_pmf(model, ion, data_dir):
    d = paper_data.load(model, ion, data_dir)
    return d["r"], d["W"], d["W_committee"], d["W_sampling_se"]


def ions_both(summary):
    common = set(summary["pet-mad"]) & set(summary["pet-sol"])
    return sorted(i for i in common if i not in EXCLUDE_IONS
                  and all(np.isfinite(summary[m][i]["dF"]) for m in MODELS))


def scatter(ax, x, y, model, cat, xerr=None, yerr=None, s=ps.MARKER_SIZE):
    color = ps.CATEGORY_STYLE[cat]["color"]
    if xerr is not None or yerr is not None:
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=color, elinewidth=0.6,
                    capsize=1.2, zorder=2)
    ax.scatter(x, y, s=s, marker=ps.MODEL_STYLE[model]["marker"], c=color, zorder=3, **ps.EDGE)


def panel_dF_argmin(ax, summary, ions):
    for m in MODELS:
        for ion in ions:
            row = summary[m][ion]
            scatter(ax, row["r_argminF"], row["dF"], m, row["category"], yerr=row["sigma_dF_committee"])
    for ion in ions:
        if ps.category(ion) == "lanthanide":
            continue
        pts = [(summary[m][ion]["r_argminF"], summary[m][ion]["dF"]) for m in MODELS]
        if abs(pts[0][0] - pts[1][0]) > SPLIT_LABEL_DR:      # models far apart: label each point
            for x, y in pts:
                ax.annotate(ion, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7)
        else:
            ax.annotate(ion, tuple(np.mean(pts, axis=0)), xytext=LABEL_OFFSET.get(ion, (4, 3)),
                        textcoords="offset points", fontsize=7)
    ln = [summary[m][i] for m in MODELS for i in ions if ps.category(i) == "lanthanide"]
    if ln:
        ax.annotate("Ln$^{3+}$", (max(r["r_argminF"] for r in ln), np.mean([r["dF"] for r in ln])),
                    xytext=(8, 0), textcoords="offset points", fontsize=7, va="center",
                    color=ps.CATEGORY_STYLE["lanthanide"]["color"])
    ax.grid(color="0.85", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"$r(\arg\min W)$ (Å)")
    ax.set_ylabel(r"$\Delta F$ ($k_\mathrm{B}T$)")


def panel_pmf(ax, data_dir, ion=PMF_ION, xlim=(2.6, 7.0), y_pad=(0.15, 0.25), legend=True):
    lo, hi = np.inf, -np.inf
    for m in MODELS:
        r, w, s_com, s_smp = load_pmf(m, ion, data_dir)
        st = ps.MODEL_STYLE[m]
        ax.plot(r, w, color=st["color"], lw=1.0, label=st["label"], zorder=3)
        ax.fill_between(r, w - s_com, w + s_com, color=st["color"], alpha=0.25, lw=0, zorder=2)
        ax.fill_between(r, w - s_smp, w + s_smp, color=st["color"], alpha=0.9, lw=0, zorder=4)
        sel = (r >= xlim[0]) & (r <= xlim[1]) & np.isfinite(w)          # same window as llpr_pmf.ylim_pmf
        lo = min(lo, w[sel].min())
        hi = max(hi, w[sel][r[sel] >= r[sel][np.argmin(w[sel])]].max())
    ax.axhline(0, color="k", lw=0.5, ls=":", zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(lo - y_pad[0], hi + y_pad[1])    # from the well to the highest W after it (repulsive wall cut)
    ax.set_xlabel(r"$r_{\mathrm{%s-O}}$ (Å)" % ion)
    ax.set_ylabel(r"$W(r)$ ($k_\mathrm{B}T$)")
    if legend:
        ax.legend(loc="lower right", frameon=False, fontsize=6, handlelength=1.2, borderaxespad=0.2)


def panel_mrt(ax, summary, ions, models=("pet-sol",)):
    fits, xs, ys = {}, [], []
    for m in models:
        rows = [summary[m][i] for i in ions if np.isfinite(summary[m][i]["ln_mrt"])]
        for row in rows:
            scatter(ax, row["ln_mrt"], row["dF"], m, row["category"], s=16,
                    xerr=row["sigma_mrt_ps"] / row["mrt_ps"],             # sigma(ln tau)
                    yerr=row["sigma_dF_committee"])
        xs += [r["ln_mrt"] for r in rows]
        ys += [r["dF"] for r in rows]
        fits[m] = linregress([r["ln_mrt"] for r in rows], [r["dF"] for r in rows])
    xlim = (min(xs) - 0.4, max(xs) + 0.4)
    ax.set_ylim(min(ys) - 0.8, max(ys) + 1.0)
    x = np.linspace(*xlim, 50)
    for k, (m, fit) in enumerate(fits.items()):
        ax.plot(x, fit.intercept + fit.slope * x, color="k", lw=0.8, dashes=(3, 1.5), zorder=1)
        ax.text(0.96, 0.05 + 0.1 * k, f"$R^2 = {fit.rvalue**2:.2f}$", transform=ax.transAxes,
                fontsize=7, ha="right", va="bottom")
    ax.set_xlim(*xlim)
    ax.set_xlabel(r"$\ln(\langle\tau\rangle/\mathrm{ps})$")
    ax.set_ylabel(r"$\Delta F$ ($k_\mathrm{B}T$)")


def panel_uq(ax, summary, ions):
    """log-log; ions with |dF_SOL - dF_MAD| = 0 cannot be drawn on a log axis and are left out."""
    xs, ys = [], []
    for ion in ions:
        mad, sol = summary["pet-mad"][ion], summary["pet-sol"][ion]
        x, y = mad["sigma_dF_committee"], abs(sol["dF"] - mad["dF"])
        if not (x > 0 and y > 0):
            continue
        scatter(ax, x, y, "pet-mad", mad["category"], s=16)
        xs.append(x)
        ys.append(y)
    lo, hi = 0.7 * min(min(xs), min(ys)), 1.4 * max(max(xs), max(ys))
    t = np.geomspace(lo, hi, 2)
    for k, ls in zip((1, 2, 3), ("--", "-.", ":")):
        ax.plot(t, k * t, color="k" if k == 1 else "0.5", lw=0.8 if k == 1 else 0.6, ls=ls, zorder=1,
                label=f"{k}$\\sigma$" if k == 1 else f"{k}$\\sigma$, $\\sigma/{k}$")
        if k > 1:   # mirror lines below the diagonal: |dF_SOL - dF_MAD| = sigma/k
            ax.plot(t, t / k, color="0.5", lw=0.6, ls=ls, zorder=1)
    ax.legend(loc="lower right", fontsize=7, handlelength=1.8, labelspacing=0.2, borderaxespad=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"$\sigma_\mathrm{MAD}(\Delta F)$ ($k_\mathrm{B}T$)")
    ax.set_ylabel(r"$|\Delta F_\mathrm{SOL} - \Delta F_\mathrm{MAD}|$ ($k_\mathrm{B}T$)")


def panel_rdf(ax, data_dir, ion=PMF_ION, xlim=(2.6, 7.0)):
    """Cs-O g(r) of PET-MAD and PET-SOL (no D3); light band: committee sigma, dark band: sampling SE."""
    hi = 0.0
    for m in MODELS:
        d = paper_data.load(m, ion, data_dir)
        st = ps.MODEL_STYLE[m]
        r, g = d["r"], d["g"]
        on_top = m == "pet-mad"            # thinner and above PET-SOL so it stays visible where they agree
        ax.plot(r, g, color=st["color"], lw=0.8 if on_top else 1.2, label=st["label"], zorder=5 if on_top else 3)
        ax.fill_between(r, g - d["g_committee"], g + d["g_committee"], color=st["color"], alpha=0.25, lw=0,
                        zorder=2)
        ax.fill_between(r, g - d["g_sampling_se"], g + d["g_sampling_se"], color=st["color"], alpha=0.6, lw=0,
                        zorder=4)
        sel = (r >= xlim[0]) & (r <= xlim[1])
        hi = max(hi, np.nanmax(g[sel] + d["g_committee"][sel]))
    ax.axhline(1, color="0.6", lw=0.6, ls=":", zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 1.08 * hi)
    ax.set_xlabel(r"$r_{\mathrm{%s-O}}$ (Å)" % ion)
    ax.set_ylabel(r"$g(r)$")
    ax.legend(loc="upper right", frameon=False, fontsize=6, handlelength=1.2, borderaxespad=0.2)


def inset_uq(ax, summary, ions, bounds=(0.56, 0.56, 0.41, 0.41)):
    """Inset in (a): PET-MAD committee sigma(dF) vs |dF_SOL - dF_MAD| (log-log), round markers, 1/2/3 sigma."""
    ins = ax.inset_axes(bounds)
    xs, ys = [], []
    for ion in ions:
        mad, sol = summary["pet-mad"][ion], summary["pet-sol"][ion]
        x, y = mad["sigma_dF_committee"], abs(sol["dF"] - mad["dF"])
        if not (x > 0 and y > 0):
            continue
        ins.scatter(x, y, s=9, marker="o", c=ps.CATEGORY_STYLE[mad["category"]]["color"], zorder=3,
                    edgecolors="black", linewidths=0.3)
        xs.append(x)
        ys.append(y)
    lo, hi = 0.7 * min(min(xs), min(ys)), 1.4 * max(max(xs), max(ys))
    t = np.geomspace(lo, hi, 2)
    for k, ls in zip((1, 2, 3), ("--", "-.", ":")):
        ins.plot(t, k * t, color="k" if k == 1 else "0.5", lw=0.7 if k == 1 else 0.5, ls=ls, zorder=1,
                 label=f"{k}$\\sigma$")
    ins.legend(loc="lower right", fontsize=5, handlelength=1.6, labelspacing=0.1, borderaxespad=0.2,
               handletextpad=0.3)
    ins.set_xscale("log")
    ins.set_yscale("log")
    ins.set_xlim(lo, hi)
    ins.set_ylim(lo, hi)
    ins.tick_params(which="both", labelsize=5.5, pad=1)
    ins.tick_params(which="major", length=2)
    ins.tick_params(which="minor", length=1)
    ins.set_xlabel(r"$\sigma_\mathrm{MAD}(\Delta F)$ ($k_\mathrm{B}T$)", fontsize=6, labelpad=1)
    ins.set_ylabel(r"$|\Delta\Delta F|$ ($k_\mathrm{B}T$)", fontsize=6, labelpad=1)
    ins.patch.set_facecolor("white")
    ins.set_zorder(6)
    return ins


def legend(fig, ax):
    cat = [Line2D([], [], ls="", marker="o", ms=5, mfc=ps.CATEGORY_STYLE[c]["color"], mec="k", mew=0.4,
                  label=ps.CATEGORY_STYLE[c]["label"]) for c in CATEGORIES]
    mod = [Line2D([], [], ls="", marker=ps.MODEL_STYLE[m]["marker"], ms=5, mfc="0.6", mec="k", mew=0.4,
                  label=ps.MODEL_STYLE[m]["label"]) for m in MODELS]
    ax.legend(handles=cat + mod, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3,
              frameon=False, handletextpad=0.3, columnspacing=1.2)


# layout in inches on the 7.0 in ACS textwidth: square (a) on the left; (b) and (c) stacked on the right with
# the same left edge and width, top of (b) = top of (a), bottom of (c) = bottom of (a)
LAYOUT = dict(left=0.55, side_a=3.70, gap=0.68, right=0.08, bottom=1.02, top=0.12, vgap=0.55)
PANEL_LABEL = dict(fontsize=11, fontweight="bold", dx=-0.50, dy=0.0)   # offset from the axes' top-left (in)


@ps.acs
def make_figure(summary, data_dir, variant, out):
    ions = ions_both(summary)
    L = LAYOUT
    W = ps.WIDTH_DOUBLE
    H = L["bottom"] + L["side_a"] + L["top"]
    w_bc = W - L["left"] - L["side_a"] - L["gap"] - L["right"]
    h_bc = (L["side_a"] - L["vgap"]) / 2
    x_bc = L["left"] + L["side_a"] + L["gap"]
    # exactly 7.0 in wide and saved without cropping, so the 8 pt mpltex fonts stay 8 pt at \textwidth
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    ax_a = box(L["left"], L["bottom"], L["side_a"], L["side_a"])
    ax_c = box(x_bc, L["bottom"], w_bc, h_bc)
    ax_b = box(x_bc, L["bottom"] + h_bc + L["vgap"], w_bc, h_bc)
    panel_dF_argmin(ax_a, summary, ions)
    legend(fig, ax_a)
    if variant == "main":            # uncertainty plot in (b), dF vs ln(tau) in (c)
        panel_uq(ax_b, summary, ions)
        panel_mrt(ax_c, summary, ions)
        return finish(fig, (ax_a, ax_b, ax_c), out)
    panel_pmf(ax_b, data_dir, legend=variant != "rdf")      # rdf: the model legend is in (c)
    if variant == "rdf":             # uncertainty inset in (a), Cs RDF in (c)
        inset_uq(ax_a, summary, ions)
        panel_rdf(ax_c, data_dir)
    else:
        (panel_mrt if variant == "mrt" else panel_uq)(ax_c, summary, ions)
    finish(fig, (ax_a, ax_b, ax_c), out)


def finish(fig, axes, out):
    W, H = fig.get_size_inches()
    for ax, letter in zip(axes, "abc"):
        x0, y1 = ax.get_position().x0 * W, ax.get_position().y1 * H
        fig.text((x0 + PANEL_LABEL["dx"]) / W, (y1 + PANEL_LABEL["dy"]) / H, f"({letter})",
                 fontsize=PANEL_LABEL["fontsize"], fontweight=PANEL_LABEL["fontweight"], ha="left", va="top")
    ps.save(fig, out, tight=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # paper-data-cdf-raw: <tau> with the shell cutoff at the first minimum of r^2 g(r) on the raw RDF (inflection of
    # n(r), as in the methods); dF, r_max, sigma are the same as in paper-data (only the MRT columns differ)
    # -win2: sigma(dF) from the +-2-bin window of dF_sigma_window.py (everything else identical)
    ap.add_argument("--data-dir", default=str(HERE / "paper-data-cdf-raw-win2"))
    ap.add_argument("--outdir", default=str(HERE / "paper-figures"))
    ap.add_argument("--variants", nargs="+", default=["main"], choices=["main", "rdf", "mrt", "uq"],
                    help="main: sigma-vs-difference in (b), dF vs ln(tau) in (c) -> scan_figure.{png,pdf};"
                         " rdf / mrt / uq: older layouts with the Cs PMF in (b) -> scan_figure_<variant>")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    summary = load_summary(data_dir / "scan_summary.csv")
    for v in args.variants:
        make_figure(summary, data_dir, v,
                    Path(args.outdir) / ("scan_figure" if v == "main" else f"scan_figure_{v}"))


if __name__ == "__main__":
    main()
