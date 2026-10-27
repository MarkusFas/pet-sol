#!/usr/bin/env python3
"""
Density and viscosity parity plots from "Simulated Solvent Properties.csv",
each with a bar inset comparing experiment, PET-SOL-S + D3 and PET-MAD-S + D3.

CSV: one row per solvent x model (plotstyle model id); Run is the NPT folder whose
density_reweight.npz (uq-density.py) holds the LLPR committee (empty: no LLPR run).
Density error bars: LLPR model uncertainty (Eq. 24 std over the members, density_eq24_std).
Viscosity error bars: sampling uncertainty.
"""

import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotstyle as ps

HERE = Path(__file__).resolve().parent
CSV = HERE / "Simulated Solvent Properties.csv"

CLASS = {
    "Water": "polar protic", "Methanol": "polar protic", "Ethanol": "polar protic",
    "Propan-2-ol": "polar protic", "Acetic acid": "polar protic",
    "N,N-dimethylformamide": "polar", "Dimethyl sulfoxide": "polar",
    "Tetrahydrofuran": "polar", "Diethyl ether": "polar",
    "Ethylene carbonate": "polar", "Ethyl methyl carbonate": "polar",
    "Benzene": "nonpolar", "Toluene": "nonpolar", "Hexane": "nonpolar",
    "Chloroform": "nonpolar", "Tetrachloromethane": "nonpolar",
}

markers = {
    "PET-SOL-S + D3": "o",
    "PET-SOL-S no D3": "s",
    "PET-MAD-S": "D",
    "PET-MAD-S + D3": "^",
}

# CSV model name -> plotstyle model id (labels come from plotstyle.MODEL_STYLE)
MODEL_ID = {
    "PET-SOL-S + D3": "pet-sol-d3",
    "PET-SOL-S no D3": "pet-sol",
    "PET-MAD-S": "pet-mad",
    "PET-MAD-S + D3": "pet-mad-d3",
}
model_labels = {m: ps.MODEL_STYLE[i]["label"] for m, i in MODEL_ID.items()}

default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
class_colors = {
    "polar protic": default_colors[0],
    "polar": default_colors[2],
    "nonpolar": default_colors[1],
}
class_labels = {"polar protic": "Polar Protic", "polar": "Polar", "nonpolar": "Nonpolar"}

SHORT = {
    "Water": r"H$_2$O", "Acetic acid": "AcOH", "Benzene": r"C$_6$H$_6$",
    "Chloroform": r"CHCl$_3$", "Propan-2-ol": "IPA", "Dimethyl sulfoxide": "DMSO",
    "Ethylene carbonate": "EC", "Tetrachloromethane": r"CCl$_4$",
}

# labels: (solvent, model) -> offset of the text from the point, in points
DENSITY_LABELS = {
    ("Water", "PET-SOL-S + D3"): (14, 14),
    ("Chloroform", "PET-SOL-S + D3"): (-30, 14),
    ("Propan-2-ol", "PET-SOL-S + D3"): (18, -8),
    ("Dimethyl sulfoxide", "PET-SOL-S + D3"): (14, 0),
    ("Ethylene carbonate", "PET-SOL-S + D3"): (-20, 12),
    ("Tetrachloromethane", "PET-SOL-S + D3"): (-5, -15),
}
VISCOSITY_LABELS = {
    ("Water", "PET-SOL-S + D3"): (6, 24),
    ("Chloroform", "PET-SOL-S + D3"): (0, -16),
    ("Propan-2-ol", "PET-SOL-S + D3"): (-42, 12),
    ("Dimethyl sulfoxide", "PET-SOL-S + D3"): (18, -18),
    ("Ethylene carbonate", "PET-SOL-S + D3"): (-22, 8),
    ("Tetrachloromethane", "PET-SOL-S + D3"): (-4, -14),
}

# solvents with PET-MAD-S + D3 data shown in the bar insets
DENSITY_INSET = ["Water", "Acetic acid", "Benzene", "Chloroform"]
VISCOSITY_INSET = ["Water", "Acetic acid"]


def num(s):
    return float(s) if s.strip() else math.nan


def llpr_sigma(run):
    """LLPR committee std of the density (Eq. 24) of the NPT run folder; nan without a run."""
    if not run:
        return math.nan
    return float(np.load(HERE / run / "density_reweight.npz")["density_eq24_std"])


def load(path=CSV):
    model_of = {i: m for m, i in MODEL_ID.items()}
    with open(path, newline="") as f:
        return [dict(
            solvent=r["Solvent"].strip(), model=model_of[r["Model"]],
            density=num(r["Simulated density"]), density_err=llpr_sigma(r["Run"]),
            density_exp=num(r["Experimental density"]),
            viscosity=num(r["Simulated viscosity"]), viscosity_err=num(r["Viscosity uncertainty"]),
            viscosity_exp=num(r["Experimental viscosity"]),
        ) for r in csv.DictReader(f)]


def parity_limits(x, y, yerr, frac_pad):
    """Identical x/y limits including the full error-bar extent."""
    values = np.concatenate([x, y - yerr, y + yerr])
    lo, hi = values.min(), values.max()
    pad = frac_pad * (hi - lo)
    return lo - pad, hi + pad


def parity(ax, rows, prop, labels, frac_pad, legend=True, model_y=0.75):
    # only PET-SOL-S + D3 here; the other models are shown in the bar inset
    rows = [r for r in rows
            if not math.isnan(r[prop]) and r["model"] == "PET-SOL-S + D3"]
    x = np.array([r[f"{prop}_exp"] for r in rows])
    y = np.array([r[prop] for r in rows])
    yerr = np.nan_to_num([r[f"{prop}_err"] for r in rows])
    lo, hi = parity_limits(x, y, yerr, frac_pad)

    parity_handle, = ax.plot([lo, hi], [lo, hi], **ps.PARITY, zorder=1)

    for r, xi, yi, ei in zip(rows, x, y, yerr):
        color = class_colors[CLASS[r["solvent"]]]
        ax.errorbar(xi, yi, yerr=ei or None, fmt=markers[r["model"]], ms=5.3,
                    mfc=color, mec="black", mew=0.6, ecolor=color,
                    elinewidth=0.7, capsize=1.5, zorder=3)
        offset = labels.get((r["solvent"], r["model"]))
        if offset:
            ax.annotate(SHORT[r["solvent"]], (xi, yi), xytext=offset,
                        textcoords="offset points", fontsize=6.0, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=1.5, shrinkB=2.0),
                        annotation_clip=False, zorder=6)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    if legend:
        add_legends(ax, parity_handle, {r["model"] for r in rows}, model_y)


def add_legends(ax, parity_handle, models_present, model_y=0.75):
    legend_kw = dict(frameon=False, handletextpad=0.5, borderpad=0.1, labelspacing=0.35)
    class_handles = [
        ax.scatter([], [], marker="o", s=27, fc=class_colors[c], ec="black", lw=0.6,
                   label=class_labels[c])
        for c in class_labels
    ]
    ax.add_artist(ax.legend(handles=class_handles + [parity_handle], loc="upper left",
                            fontsize=6.2, **legend_kw))
    model_handles = [
        ax.scatter([], [], marker=markers[m], s=25, fc="white", ec="black", lw=0.7,
                   label=model_labels[m])
        for m in markers if m in models_present
    ]
    ax.legend(handles=model_handles, loc="upper left", bbox_to_anchor=(0.0, model_y),
              fontsize=5.5, **{**legend_kw, "labelspacing": 0.15})


def bar_inset(ax, rows, prop, solvents, ylim):
    """Grouped bars per solvent: experiment and every model with data, centred on the tick."""
    ins = ax.inset_axes([0.50, 0.06, 0.48, 0.34])
    sim = {(r["solvent"], r["model"]): r for r in rows}
    bars = [
        ("Exp.", None, dict(fc="white", ec="black")),
        (model_labels["PET-SOL-S no D3"], "PET-SOL-S no D3", dict(fc="0.6", ec="black", hatch="//////")),
        (model_labels["PET-SOL-S + D3"], "PET-SOL-S + D3", dict(fc="0.6", ec="black")),
        (model_labels["PET-MAD-S + D3"], "PET-MAD-S + D3", dict(fc="0.25", ec="black")),
    ]
    width = 0.22
    labelled = set()
    for j, s in enumerate(solvents):
        present = [b for b in bars
                   if b[1] is None or not math.isnan(sim.get((s, b[1]), {}).get(prop, math.nan))]
        for i, (label, model, style) in enumerate(present):
            if model is None:
                h, err = sim[(s, "PET-SOL-S + D3")][f"{prop}_exp"], None
            else:
                h, err = sim[(s, model)][prop], sim[(s, model)][f"{prop}_err"]
            ins.bar(j + (i - (len(present) - 1) / 2) * width, h, width, yerr=err,
                    label=None if label in labelled else label, lw=0.4,
                    error_kw=dict(elinewidth=0.5, capsize=1.0), **style)
            labelled.add(label)

    pos = np.arange(len(solvents))
    ins.set_xticks(pos, [SHORT[s] for s in solvents], fontsize=6)
    ins.set_xlim(-0.5, len(solvents) - 0.5)
    ins.tick_params(axis="y", labelsize=6, length=1.5, pad=1)
    ins.tick_params(axis="x", length=0, pad=1.5)
    ins.set_ylim(*ylim)
    ins.legend(fontsize=5.5, frameon=False, loc="upper left", handlelength=1.0,
               handleheight=0.6, handletextpad=0.3, borderpad=0.1, labelspacing=0.15)


@ps.acs
def plot(rows, prop, labels, frac_pad, inset_solvents, inset_ylim, xlabel, ylabel, out):
    fig, ax = plt.subplots(figsize=(3.25, 2.20935))
    parity(ax, rows, prop, labels, frac_pad)
    bar_inset(ax, rows, prop, inset_solvents, inset_ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout(pad=0.3)
    ps.save(fig, HERE / out)


@ps.acs
def plot_combined(rows, out="paper-figures/solvent_parity"):
    """Density (a) and viscosity (b) side by side, legend only in (a). Full textwidth (7.0 in), not cropped."""
    fig, (ax_d, ax_v) = plt.subplots(1, 2, figsize=(ps.WIDTH_DOUBLE, 3.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, wspace=0.06)
    panels = [
        (ax_d, "density", DENSITY_LABELS, 0.08, DENSITY_INSET, (0.8, 1.75),
         r"Experimental density (g cm$^{-3}$)", r"Simulated density (g cm$^{-3}$)"),
        (ax_v, "viscosity", VISCOSITY_LABELS, 0.10, VISCOSITY_INSET, (0.0, 2.1),
         r"Experimental viscosity (mPa$\cdot$s)", r"Simulated viscosity (mPa$\cdot$s)"),
    ]
    for i, (ax, prop, labels, frac_pad, inset, ylim, xlabel, ylabel) in enumerate(panels):
        parity(ax, rows, prop, labels, frac_pad, legend=i == 0, model_y=0.84)
        bar_inset(ax, rows, prop, inset, ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.text(-0.17, 1.02, f"({'ab'[i]})", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=11, fontweight="bold")
    ps.save(fig, HERE / out, tight=False)


if __name__ == "__main__":
    rows = load()
    print("Wrote:")
    plot(rows, "density", DENSITY_LABELS, 0.08, DENSITY_INSET, (0.8, 1.75),
         r"Experimental density (g cm$^{-3}$)", r"Simulated density (g cm$^{-3}$)",
         "density_parity_plot")
    plot(rows, "viscosity", VISCOSITY_LABELS, 0.10, VISCOSITY_INSET, (0.0, 2.1),
         r"Experimental viscosity (mPa$\cdot$s)", r"Simulated viscosity (mPa$\cdot$s)",
         "viscosity_parity_plot")
    plot_combined(rows)
