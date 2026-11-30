#!/usr/bin/env python3
"""
Density and viscosity parity plots from "Simulated Solvent Properties.csv",
each with a bar inset comparing experiment, PET-SOL-S + D3 and PET-MAD-S + D3.

CSV: one row per solvent x model (plotstyle model id); Run is the NPT folder whose
density_reweight.npz (uq-density.py) holds the LLPR committee (empty: no LLPR run).
Density error bars: LLPR model uncertainty (Eq. 24 std over the members, density_eq24_std).
Viscosity error bars: sampling uncertainty.
Density parity also shows MACE-POLAR-1-L (open symbols, class-coloured edge) against the experimental density of
its own reference, Batatia et al., arXiv:2602.19411 (Table VII; water read off Fig. 6 at 300 K), from
literature/macepolar1_density.csv (standalone density_parity_plot and the --exp330 figure only; the paper figure
paper-figures/solvent_parity shows the PET models only). No viscosities are reported there. (SO3LR-T-M, literature/so3lr_tauri_density.csv,
and OPLS4, literature/opls4_density.csv, are loaded via load_ref for exp330K/plot_density_three_panel.py only.)

--exp330: compare with experiment at the simulation temperature, 330 K (exp330K/exp_330K.csv, make_exp_330K.py),
instead of the room-temperature values of the CSV; solvents without a 330 K reference (EC, EMC) are dropped.
MACE-POLAR-1-L stays at its own (matched) temperatures. Output: exp330K/solvent_parity_exp330K.{png,pdf} only.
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
MACE_CSV = HERE / "literature" / "macepolar1_density.csv"
MACE = "MACE-POLAR-1-L"
SO3LR_CSV = HERE / "literature" / "so3lr_tauri_density.csv"
SO3LR = "SO3LR-T-M"
OPLS4_CSV = HERE / "literature" / "opls4_density.csv"
OPLS4 = "OPLS4"

CLASS = {
    "Water": "polar protic", "Methanol": "polar protic", "Ethanol": "polar protic",
    "Propan-2-ol": "polar protic", "Acetic acid": "polar protic",
    "N,N-dimethylformamide": "polar", "Dimethyl sulfoxide": "polar",
    "Tetrahydrofuran": "polar",
    "Ethylene carbonate": "polar", "Ethyl methyl carbonate": "polar",
    "Benzene": "nonpolar", "Toluene": "nonpolar", "Hexane": "nonpolar",
    "Chloroform": "nonpolar", "Tetrachloromethane": "nonpolar", "Diethyl ether": "nonpolar",
}

markers = {
    "PET-SOL-S + D3": "o",
    "PET-SOL-S no D3": "s",
    "PET-MAD-S": "D",
    "PET-MAD-S + D3": "^",
    MACE: "v",
}

# CSV model name -> plotstyle model id (labels come from plotstyle.MODEL_STYLE)
MODEL_ID = {
    "PET-SOL-S + D3": "pet-sol-d3",
    "PET-SOL-S no D3": "pet-sol",
    "PET-MAD-S": "pet-mad",
    "PET-MAD-S + D3": "pet-mad-d3",
}
model_labels = {m: ps.MODEL_STYLE[i]["label"] for m, i in MODEL_ID.items()}
model_labels[MACE] = f"{MACE} (Batatia et al.)"

default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
class_colors = {
    "polar protic": default_colors[0],
    "polar": default_colors[2],
    "nonpolar": default_colors[1],
}
class_labels = {"polar protic": "Polar protic", "polar": "Polar aprotic", "nonpolar": "Apolar/weakly polar"}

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
    ("Water", "PET-SOL-S + D3"): (-34, 12),   # 2026-11-30: (6, 24) overlapped DMF, (16, -16) crossed ethanol
    ("Chloroform", "PET-SOL-S + D3"): (0, -16),
    ("Propan-2-ol", "PET-SOL-S + D3"): (-42, 12),
    ("Dimethyl sulfoxide", "PET-SOL-S + D3"): (18, -18),
    ("Ethylene carbonate", "PET-SOL-S + D3"): (-22, 8),
    ("Tetrachloromethane", "PET-SOL-S + D3"): (-4, -14),
}

# solvents with PET-MAD-S + D3 data shown in the bar insets
DENSITY_INSET = ["Water", "Acetic acid", "Benzene", "Chloroform"]
VISCOSITY_INSET = ["Water", "Acetic acid", "Benzene", "Chloroform"]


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


def load_ref(path, model):
    """Literature densities of `model` with the experimental density of its own reference (same keys as load)."""
    with open(path, newline="") as f:
        lines = [l for l in f if not l.startswith("#")]
    return [dict(solvent=r["Solvent"].strip(), model=model, density=float(r[f"{model} density"]), density_err=0.0,
                 density_exp=float(r["Experimental density"])) for r in csv.DictReader(lines)]


def parity_limits(x, y, yerr, frac_pad):
    """Identical x/y limits including the full error-bar extent."""
    values = np.concatenate([x, y - yerr, y + yerr])
    lo, hi = values.min(), values.max()
    pad = frac_pad * (hi - lo)
    return lo - pad, hi + pad


def parity(ax, rows, prop, labels, frac_pad, legend=True, model_y=0.75, ref=()):
    # only PET-SOL-S + D3 here; the other models are shown in the bar inset. ref: literature points (MACE-POLAR-1-L)
    rows = [r for r in rows
            if not math.isnan(r[prop]) and r["model"] == "PET-SOL-S + D3"]
    x = np.array([r[f"{prop}_exp"] for r in rows])
    y = np.array([r[prop] for r in rows])
    yerr = np.nan_to_num([r[f"{prop}_err"] for r in rows])
    xr = np.array([r[f"{prop}_exp"] for r in ref])
    yr = np.array([r[prop] for r in ref])
    lo, hi = parity_limits(np.r_[x, xr], np.r_[y, yr], np.r_[yerr, np.zeros(len(yr))], frac_pad)

    parity_handle, = ax.plot([lo, hi], [lo, hi], **ps.PARITY, zorder=1)

    for r, xi, yi in zip(ref, xr, yr):
        ax.plot(xi, yi, markers[r["model"]], ms=5.0, mfc="white", mec=class_colors[CLASS[r["solvent"]]],
                mew=1.0, zorder=2)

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
        add_legends(ax, parity_handle, {r["model"] for r in [*rows, *ref]}, model_y)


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
    if len(model_handles) > 1:          # one model only (PET-SOL-S + D3): no model legend needed
        ax.legend(handles=model_handles, loc="upper left", bbox_to_anchor=(0.0, model_y),
                  fontsize=5.5, **{**legend_kw, "labelspacing": 0.15})


def bar_inset(ax, rows, prop, solvents, ylim, pos=(0.50, 0.06, 0.48, 0.34), legend=True, fontsize=6):
    """Grouped bars per solvent: experiment and every model with data, centred on the tick. pos: inset bounds in
    axes coordinates (default: lower right). legend=False: no legend (plot_combined(diffusion=True) draws a shared one)."""
    ins = ax.inset_axes(list(pos))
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
    ins.set_xticks(pos, [SHORT[s] for s in solvents], fontsize=fontsize)
    ins.set_xlim(-0.5, len(solvents) - 0.5)
    ins.tick_params(axis="y", labelsize=fontsize, length=1.5, pad=1)
    ins.tick_params(axis="x", length=0, pad=1.5)
    ins.set_ylim(*ylim)
    if legend:
        ins.legend(fontsize=5.5, frameon=False, loc="upper left", handlelength=1.0,
                   handleheight=0.6, handletextpad=0.3, borderpad=0.1, labelspacing=0.15)


@ps.acs
def plot(rows, prop, labels, frac_pad, inset_solvents, inset_ylim, xlabel, ylabel, out, ref=()):
    fig, ax = plt.subplots(figsize=(3.25, 2.20935))
    parity(ax, rows, prop, labels, frac_pad, ref=ref)
    bar_inset(ax, rows, prop, inset_solvents, inset_ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout(pad=0.3)
    ps.save(fig, HERE / out)


@ps.acs
def plot_combined(rows, mace, out="paper-figures/solvent_parity", diffusion=False):
    """Density (a) and viscosity (b) side by side, legend only in (a). Full textwidth (7.0 in), not cropped.
    diffusion: add (c), the self-diffusion coefficients against experiment at 330 K (diffusion_parity_plot.draw_330;
    use with the 330 K experimental densities/viscosities only)."""
    if diffusion:
        fig, (ax_d, ax_v, ax_D) = plt.subplots(1, 3, figsize=(ps.WIDTH_DOUBLE, 2.85), layout="constrained")
    else:
        fig, (ax_d, ax_v) = plt.subplots(1, 2, figsize=(ps.WIDTH_DOUBLE, 3.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, wspace=0.06)
    panels = [
        (ax_d, "density", DENSITY_LABELS, 0.08, DENSITY_INSET, (0.8, 1.75),
         r"Experimental density (g cm$^{-3}$)", r"Simulated density (g cm$^{-3}$)"),
        (ax_v, "viscosity", VISCOSITY_LABELS, 0.10, VISCOSITY_INSET, (0.0, 2.1),
         r"Experimental viscosity (mPa$\cdot$s)", r"Simulated viscosity (mPa$\cdot$s)"),
    ]
    shared = diffusion       # 3-panel figure: one legend row above the panels, insets without legends
    for i, (ax, prop, labels, frac_pad, inset, ylim, xlabel, ylabel) in enumerate(panels):
        parity(ax, rows, prop, labels, frac_pad, legend=i == 0 and not shared, model_y=0.84,
               ref=mace if prop == "density" else ())
        if shared:
            bar_inset(ax, rows, prop, inset, ylim, pos=(0.45, 0.07, 0.53, 0.30), legend=False, fontsize=5.5)
        else:
            bar_inset(ax, rows, prop, inset, ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.text(-0.17, 1.02, f"({'ab'[i]})", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=11, fontweight="bold")
    if diffusion:
        import diffusion_parity_plot as dpp
        dpp.pp = sys.modules[__name__]   # same module instance as here (class colours fixed at import time)
        dpp.draw_330(ax_D, dpp.load(), labels=DIFFUSION_LABELS, inset_pos=(0.13, 0.64, 0.50, 0.30), legends=False)
        ax_D.text(-0.17, 1.02, "(c)", transform=ax_D.transAxes, ha="left", va="bottom", fontsize=11,
                  fontweight="bold")
        shared_legend(fig, ax_d)
    ps.save(fig, HERE / out, tight=False)


def shared_legend(fig, ax):
    """One legend row above the panels: solvent classes, parity line, inset bars, kind of 330 K experimental D."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    m = dict(marker="o", ls="none", ms=5.0)
    h = [Line2D([], [], mfc=class_colors[c], mec="black", mew=0.6, label=class_labels[c], **m) for c in class_labels]
    h += [Line2D([], [], **{**ps.PARITY, "label": "Parity"})]
    h += [Patch(fc="white", ec="black", lw=0.4, label="Exp."),
          Patch(fc="0.6", ec="black", lw=0.4, hatch="//////", label=model_labels["PET-SOL-S no D3"]),
          Patch(fc="0.6", ec="black", lw=0.4, label=model_labels["PET-SOL-S + D3"]),
          Patch(fc="0.25", ec="black", lw=0.4, label=model_labels["PET-MAD-S + D3"])]
    h += [Line2D([], [], mfc="0.5", mec="black", mew=0.6, label=r"Exp. $D$ at 330 K", **m),
          Line2D([], [], mfc="white", mec="0.3", mew=1.0, label=r"Exp. $D$ scaled from 298 K", **m)]
    fig.legend(handles=h, loc="outside upper center", ncols=6, fontsize=6.5, frameon=False, handlelength=1.4,
               handleheight=0.8, columnspacing=1.2, handletextpad=0.4, labelspacing=0.3)


# panel (c) of the --exp330 figure: solvent -> label offset (points)
DIFFUSION_LABELS = {"Water": (8, -12), "Propan-2-ol": (12, -4), "Dimethyl sulfoxide": (-14, 18),
                    "Chloroform": (-30, 10), "Tetrachloromethane": (-28, 10), "Diethyl ether": (-26, 8),
                    "Hexane": (8, -12)}


def use_exp_330K(rows, path=HERE / "exp330K" / "exp_330K.csv"):
    """Replace the experimental values by those at 330 K; drop solvents without one."""
    with open(path, newline="") as f:
        ref = {r["Solvent"]: r for r in csv.DictReader(f)}
    out = []
    for r in rows:
        e = ref.get(r["solvent"], {})
        if not e.get("Experimental density"):
            continue
        out.append({**r, "density_exp": float(e["Experimental density"]),
                    "viscosity_exp": float(e["Experimental viscosity"])})
    return out


if __name__ == "__main__":
    rows = load()
    mace = load_ref(MACE_CSV, MACE)
    if "--exp330" in sys.argv:
        # main-text figure: density + viscosity, PET models only (MACE-POLAR etc. in the SI overview,
        # exp330K/plot_density_parity_models.py; diffusion=True adds the D panel, not used in the paper)
        plot_combined(use_exp_330K(rows), [], out="exp330K/solvent_parity_exp330K")   # D: SI only
        sys.exit()
    print("Wrote:")
    plot(rows, "density", DENSITY_LABELS, 0.08, DENSITY_INSET, (0.8, 1.75),
         r"Experimental density (g cm$^{-3}$)", r"Simulated density (g cm$^{-3}$)",
         "density_parity_plot", ref=mace)
    plot(rows, "viscosity", VISCOSITY_LABELS, 0.10, VISCOSITY_INSET, (0.0, 2.1),
         r"Experimental viscosity (mPa$\cdot$s)", r"Simulated viscosity (mPa$\cdot$s)",
         "viscosity_parity_plot")
    plot_combined(rows, ())      # paper figure: PET models only, no literature points
