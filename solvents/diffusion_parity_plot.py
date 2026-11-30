#!/usr/bin/env python3
"""
SI figure: parity of the solvent self-diffusion coefficients (PET-SOL-S + D3, 330 K) against experiment at 330 K,
in the style of the density/viscosity parity figure (parity_plots.py: colour = solvent class, selected labels, bar
inset with the other models for H2O, AcOH, C6H6, CHCl3).

Simulation: D_YH_simeta of self_diffusion_vs_exp.build() -- molecular centre-of-mass MSD (self_diffusion.py),
Yeh-Hummer corrected with the model's own simulated viscosity; error bar = block error of D_PBC with the viscosity
uncertainty propagated (D_YH_simeta_err).
Experiment at 330 K (literature/self_diffusion_exp.csv via build()): filled = measured near 330 K or a published fit
covering 330 K (EMC: extrapolated by 7 K, also filled); open = estimated from the 298 K value by Stokes-Einstein
scaling, D(298.15 K) (330/298.15) eta_exp(298.15 K)/eta_exp(330 K).
Bar inset: experiment, PET-SOL-S (water only), PET-SOL-S + D3 and PET-MAD-1.5-S + D3 (NVT runs, see
self_diffusion_vs_exp.NVT_MODELS).
Output: paper-figures/solvent_diffusion_parity_exp330K.{png,pdf}, 3.25 in wide, not cropped.
"""
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotstyle as ps
import parity_plots as pp
from self_diffusion_vs_exp import build

MODEL = {i: m for m, i in pp.MODEL_ID.items()}          # plotstyle id -> parity_plots model name
INSET = ["Water", "Acetic acid", "Benzene", "Chloroform"]
SHORT = {**pp.SHORT, "Diethyl ether": r"Et$_2$O", "Hexane": "Hex", "Methanol": "MeOH",
         "Tetrahydrofuran": "THF"}
LABELS = {"Water": (8, 14), "Propan-2-ol": (14, -8), "Dimethyl sulfoxide": (-12, 18), "Ethylene carbonate": (-6, -14),
          "Chloroform": (-34, 10), "Tetrachloromethane": (-28, 12), "Diethyl ether": (-12, 12), "Hexane": (-8, 14)}
LIM = (0.0, 9.0)


def load():
    return [dict(solvent=r["solvent"], model=MODEL[r["model"]], diffusion=r["D_YH_simeta"],
                 diffusion_err=r["D_YH_simeta_err"], diffusion_exp=r["D_exp_330K"], kind=r["exp_330K_kind"])
            for r in build()]


def draw_330(ax, rows, labels=LABELS, inset_pos=(0.08, 0.58, 0.47, 0.36), legends=True):
    """PET-SOL-S + D3 vs exp. at 330 K (filled: at 330 K, open: scaled from 298 K), bar inset of all models. Also
    used as panel (c) of the main-text figure (parity_plots.py --exp330), there with legends=False (no legends in
    the panel or its inset; the figure has a shared legend row)."""
    sol = [r for r in rows if r["model"] == "PET-SOL-S + D3" and np.isfinite(r["diffusion_exp"])]
    parity_h, = ax.plot(LIM, LIM, **ps.PARITY, zorder=1)
    for r in sol:
        c = pp.class_colors[pp.CLASS[r["solvent"]]]
        est = r["kind"] == "scaled"
        x, y = r["diffusion_exp"], r["diffusion"]
        ax.errorbar(x, y, yerr=r["diffusion_err"], fmt="o", ms=5.3, mfc="white" if est else c,
                    mec=c if est else "black", mew=1.0 if est else 0.6, ecolor=c, elinewidth=0.7, capsize=1.5,
                    zorder=3)
        if r["solvent"] in labels:
            ax.annotate(SHORT[r["solvent"]], (x, y), xytext=labels[r["solvent"]], textcoords="offset points",
                        fontsize=6.0, ha="left", va="center", annotation_clip=False, zorder=6,
                        arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=1.5, shrinkB=2.0))
    if legends:
        pp.bar_inset(ax, rows, "diffusion", INSET, (0.0, 8.5), pos=inset_pos)
    else:
        pp.bar_inset(ax, rows, "diffusion", INSET, (0.0, 5.0), pos=inset_pos, legend=False, fontsize=5.5)

    kw = dict(frameon=False, handletextpad=0.5, borderpad=0.1, labelspacing=0.35)
    if legends:
        cls = [ax.scatter([], [], marker="o", s=27, fc=pp.class_colors[c], ec="black", lw=0.6,
                          label=pp.class_labels[c]) for c in pp.class_labels]
        ax.add_artist(ax.legend(handles=cls + [parity_h], loc="lower right", fontsize=6.0, **kw))
        kind = [ax.scatter([], [], marker="o", s=25, fc="0.5", ec="black", lw=0.6, label="Exp. at 330 K"),
                ax.scatter([], [], marker="o", s=25, fc="white", ec="0.3", lw=1.0, label="Exp. scaled from 298 K")]
        ax.legend(handles=kind, loc="lower right", bbox_to_anchor=(1.0, 0.25), fontsize=5.5,
                  **{**kw, "labelspacing": 0.15})
    ax.set_xlim(LIM)
    ax.set_ylim(LIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Experimental $D$ (10$^{-9}$ m$^2$ s$^{-1}$)")
    ax.set_ylabel(r"Simulated $D$ (10$^{-9}$ m$^2$ s$^{-1}$)")
    return sol


@ps.acs
def main():
    rows = load()
    fig, ax = plt.subplots(figsize=(3.25, 3.1))
    sol = draw_330(ax, rows)
    fig.tight_layout(pad=0.3)
    ps.save(fig, HERE / "paper-figures" / "solvent_diffusion_parity_exp330K", tight=False)
    rel = np.array([(r["diffusion"] - r["diffusion_exp"]) / r["diffusion_exp"] * 100 for r in sol])
    print(f"PET-SOL-S + D3 vs exp. 330 K: N = {len(sol)}, MARE {np.abs(rel).mean():.1f} %, MSRE {rel.mean():+.1f} %")


MEAS_LABELS = {"Water": (-26, 10), "Dimethyl sulfoxide": (-30, 10), "Ethylene carbonate": (8, -10),
               "Hexane": (-8, 14), "Tetrachloromethane": (-30, 10), "Toluene": (-4, 14),
               "Ethyl methyl carbonate": (-22, -14)}
MEAS_LIM = (0.0, 7.0)


@ps.acs
def main_measured():
    """Only the liquids with an experimental reference at 330 K (measured, fit, EMC extrapolated by 7 K, open
    marker; no values scaled from 298 K), PET-SOL-S + D3 in the parity plot. Of the inset solvents of main() only
    water has a 330 K reference, so the bar inset (lower right, empty) shows water only: experiment, PET-SOL-S,
    PET-SOL-S + D3, PET-MAD-1.5-S + D3 (their values agree within 0.1, unresolvable as parity markers).
    Output: paper-figures/solvent_diffusion_parity_exp330K_measured.{png,pdf}, 3.25 in wide, not cropped."""
    rows = [r for r in load() if np.isfinite(r["diffusion_exp"]) and r["kind"] != "scaled"]
    sol = [r for r in rows if r["model"] == "PET-SOL-S + D3"]
    short = {**SHORT, "Toluene": "Tol", "Ethyl methyl carbonate": "EMC"}
    fig, ax = plt.subplots(figsize=(3.25, 3.1))
    parity_h, = ax.plot(MEAS_LIM, MEAS_LIM, **ps.PARITY, zorder=1)
    for r in sol:
        c = pp.class_colors[pp.CLASS[r["solvent"]]]
        extrap = r["kind"] == "extrapolated"
        x, y = r["diffusion_exp"], r["diffusion"]
        ax.errorbar(x, y, yerr=r["diffusion_err"], fmt="o", ms=5.3, mfc="none" if extrap else c,   # EMC ring on
                    mec=c if extrap else "black", mew=1.0 if extrap else 0.6, ecolor=c, elinewidth=0.7,  # top of Tol
                    capsize=1.5, zorder=4 if extrap else 3)
        ax.annotate(short[r["solvent"]], (x, y), xytext=MEAS_LABELS[r["solvent"]], textcoords="offset points",
                    fontsize=6.0, ha="left", va="center", annotation_clip=False, zorder=6,
                    arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=1.5, shrinkB=2.0))
    pp.bar_inset(ax, rows, "diffusion", ["Water"], (0.0, 9.0), pos=(0.62, 0.05, 0.36, 0.33))

    kw = dict(frameon=False, handletextpad=0.5, borderpad=0.1, labelspacing=0.35)
    cls = [ax.scatter([], [], marker="o", s=27, fc=pp.class_colors[c], ec="black", lw=0.6, label=pp.class_labels[c])
           for c in pp.class_labels]
    ax.add_artist(ax.legend(handles=cls + [parity_h], loc="upper left", fontsize=6.0, **kw))
    kind = [ax.scatter([], [], marker="o", s=25, fc="0.5", ec="black", lw=0.6, label="Exp. at 330 K"),
            ax.scatter([], [], marker="o", s=25, fc="white", ec="0.3", lw=1.0, label="Exp. extrapolated by 7 K")]
    ax.legend(handles=kind, loc="upper left", bbox_to_anchor=(0.0, 0.70), fontsize=5.5,
              **{**kw, "labelspacing": 0.15})
    ax.set_xlim(MEAS_LIM)
    ax.set_ylim(MEAS_LIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Experimental $D$ at 330 K (10$^{-9}$ m$^2$ s$^{-1}$)")
    ax.set_ylabel(r"Simulated $D$ (10$^{-9}$ m$^2$ s$^{-1}$)")
    fig.tight_layout(pad=0.3)
    ps.save(fig, HERE / "paper-figures" / "solvent_diffusion_parity_exp330K_measured", tight=False)
    for m in pp.markers:
        sub = [r for r in rows if r["model"] == m]
        if not sub:
            continue
        rel = np.array([(r["diffusion"] - r["diffusion_exp"]) / r["diffusion_exp"] * 100 for r in sub])
        print(f"{m}: N = {len(sub)} ({', '.join(r['solvent'] for r in sub)}), MARE {np.abs(rel).mean():.1f} %, "
              f"MSRE {rel.mean():+.1f} %")


R298_LABELS = {"Water": (-26, 10), "Propan-2-ol": (14, -8), "Dimethyl sulfoxide": (-30, 10),
               "Chloroform": (-34, 8), "Tetrachloromethane": (-30, 10), "Diethyl ether": (-30, 8),
               "Hexane": (-8, 14), "Ethyl methyl carbonate": (10, -30), "Toluene": (14, -10)}
R298_LIM = (0.0, 7.0)


@ps.acs
def main_298():
    """Same figure against the room-temperature experiment D_exp_298K (the simulations stay at 330 K, as in the
    density/viscosity parity figure paper-figures/solvent_parity); EC dropped (solid at 298 K). EMC: Arrhenius
    interpolation 293-303 K of Han et al. 2014. Bar inset: H2O, AcOH, C6H6, CHCl3 with all models.
    Output: paper-figures/solvent_diffusion_parity_exp298K.{png,pdf}, 3.25 in wide, not cropped."""
    rows = [{**r, "diffusion_exp": d} for r, d in zip(load(), (b["D_exp_298K"] for b in build()))
            if np.isfinite(d)]
    sol = [r for r in rows if r["model"] == "PET-SOL-S + D3"]
    short = {**SHORT, "Ethyl methyl carbonate": "EMC", "Toluene": "Tol"}
    fig, ax = plt.subplots(figsize=(3.25, 3.1))
    parity_h, = ax.plot(R298_LIM, R298_LIM, **ps.PARITY, zorder=1)
    for r in sol:
        c = pp.class_colors[pp.CLASS[r["solvent"]]]
        x, y = r["diffusion_exp"], r["diffusion"]
        ax.errorbar(x, y, yerr=r["diffusion_err"], fmt="o", ms=5.3, mfc=c, mec="black", mew=0.6, ecolor=c,
                    elinewidth=0.7, capsize=1.5, zorder=3)
        if r["solvent"] in R298_LABELS:
            ax.annotate(short[r["solvent"]], (x, y), xytext=R298_LABELS[r["solvent"]], textcoords="offset points",
                        fontsize=6.0, ha="left", va="center", annotation_clip=False, zorder=6,
                        arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=1.5, shrinkB=2.0))
    pp.bar_inset(ax, rows, "diffusion", INSET, (0.0, 7.2), pos=(0.50, 0.05, 0.48, 0.36))

    kw = dict(frameon=False, handletextpad=0.5, borderpad=0.1, labelspacing=0.35)
    cls = [ax.scatter([], [], marker="o", s=27, fc=pp.class_colors[c], ec="black", lw=0.6, label=pp.class_labels[c])
           for c in pp.class_labels]
    ax.legend(handles=cls + [parity_h], loc="upper left", fontsize=6.0, **kw)
    ax.set_xlim(R298_LIM)
    ax.set_ylim(R298_LIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Experimental $D$ at 298 K (10$^{-9}$ m$^2$ s$^{-1}$)")
    ax.set_ylabel(r"Simulated $D$ at 330 K (10$^{-9}$ m$^2$ s$^{-1}$)")
    fig.tight_layout(pad=0.3)
    ps.save(fig, HERE / "paper-figures" / "solvent_diffusion_parity_exp298K", tight=False)
    for m in pp.markers:
        sub = [r for r in rows if r["model"] == m]
        if not sub:
            continue
        rel = np.array([(r["diffusion"] - r["diffusion_exp"]) / r["diffusion_exp"] * 100 for r in sub])
        print(f"{m}: N = {len(sub)}, MARE {np.abs(rel).mean():.1f} %, MSRE {rel.mean():+.1f} %  "
              + ", ".join(f"{r['solvent']} {x:+.0f}" for r, x in zip(sub, rel)))


if __name__ == "__main__":
    main_measured() if "--measured" in sys.argv else main_298() if "--exp298" in sys.argv else main()
