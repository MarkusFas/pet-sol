#!/usr/bin/env python3
"""
Five density parity panels, same axes (file name kept from the three-panel version):
  (a) PET-SOL-S + D3 (330 K) vs experiment at room temperature ("Simulated Solvent Properties.csv"; labelled 300 K)
  (b) PET-SOL-S + D3 (330 K) vs experiment at 330 K (exp_330K.csv; EC and EMC have no 330 K reference)
  (c) MACE-POLAR-1-L vs experiment at its own simulation temperature, 298-317 K, labelled 300 K (Batatia et al., arXiv:2602.19411,
      Table VII; water from Fig. 6 at 300 K; ../literature/macepolar1_density.csv)
  (d) SO3LR-T-M (300 K) vs experiment at ~298 K, labelled 300 K (Kabylda et al., arXiv:2611.06237, Table S18;
      ../literature/so3lr_tauri_density.csv; 10 of our 16 solvents; replica standard errors <= 0.003 g/cm3, not drawn)
  (e) OPLS4 vs the same experimental densities, as quoted in Kabylda et al. Table S18 ("reference simulation data",
      temperature not stated; ../literature/opls4_density.csv; 9 of our solvents, no CCl4)
Colour = solvent class as in parity_plots.py; PET-SOL error bars = LLPR sigma. Each panel gives the mean absolute and
mean signed relative error over its solvents. Bottom (f): grouped bars of the absolute error |rho_sim - rho_exp| per
solvent, one bar per panel (a)-(e) (missing solvents left empty). 7.0 in wide, not cropped.
Output: solvent_density_three_panel.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
import plotstyle as ps
import parity_plots as pp


ORDER = ["Water", "Methanol", "Ethanol", "Propan-2-ol", "Acetic acid", "N,N-dimethylformamide", "Dimethyl sulfoxide",
         "Tetrahydrofuran", "Diethyl ether", "Ethylene carbonate", "Ethyl methyl carbonate", "Benzene", "Toluene",
         "Hexane", "Chloroform", "Tetrachloromethane"]
TICK = {"Water": r"H$_2$O", "Methanol": "MeOH", "Ethanol": "EtOH", "Propan-2-ol": "IPA", "Acetic acid": "AcOH",
        "N,N-dimethylformamide": "DMF", "Dimethyl sulfoxide": "DMSO", "Tetrahydrofuran": "THF",
        "Diethyl ether": r"Et$_2$O", "Ethylene carbonate": "EC", "Ethyl methyl carbonate": "EMC",
        "Benzene": r"C$_6$H$_6$", "Toluene": "Tol", "Hexane": "Hex", "Chloroform": r"CHCl$_3$",
        "Tetrachloromethane": r"CCl$_4$"}


SERIES = {  # panel: (label, bar style)
    "a": ("(a) PET-SOL-S + D3 vs exp. at 300 K",
          dict(fc=ps.MODEL_STYLE["pet-sol-d3"]["color"], ec="black", alpha=0.4)),
    "b": ("(b) PET-SOL-S + D3 vs exp. at 330 K", dict(fc=ps.MODEL_STYLE["pet-sol-d3"]["color"], ec="black")),
    "c": ("(c) MACE-POLAR-1-L vs exp. at 300 K", dict(fc="white", ec="0.3", hatch="//////")),
    "d": ("(d) SO3LR-T-M vs exp. at 300 K", dict(fc="0.55", ec="black")),
    "e": ("(e) OPLS4 vs exp. at 300 K", dict(fc="white", ec="0.3", hatch="....")),
}


def grouped_bars(ax, groups):
    """|rho_sim - rho_exp| per solvent in ORDER, one bar per panel; solvents missing from a panel stay empty."""
    width = 0.17
    top = 0.0
    for k, (key, rows) in enumerate(groups.items()):
        label, style = SERIES[key]
        by = {r["solvent"]: r for r in rows}
        x = [i + (k - (len(groups) - 1) / 2) * width for i, s in enumerate(ORDER) if s in by]
        h = [abs(by[s]["density"] - by[s]["density_exp"]) for s in ORDER if s in by]
        ax.bar(x, h, width, lw=0.5, label=label, zorder=2, **style)
        top = max(top, *h)
    ax.set_xticks(range(len(ORDER)), [TICK[s] for s in ORDER], fontsize=7)
    for t, s in zip(ax.get_xticklabels(), ORDER):
        t.set_color(pp.class_colors[pp.CLASS[s]])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_ylim(0, 1.3 * top)                  # headroom for the legend
    ax.grid(axis="y", color="0.85", lw=0.5, zorder=0)
    ax.set_ylabel(r"$|\rho_\mathrm{sim} - \rho_\mathrm{exp}|$ (g cm$^{-3}$)")
    ax.legend(loc="upper center", ncol=3, fontsize=6.0, frameon=False, handlelength=1.5, columnspacing=1.5,
              labelspacing=0.25)


def panel(ax, rows, marker, mfc_fill, title, lim):
    x = np.array([r["density_exp"] for r in rows])
    y = np.array([r["density"] for r in rows])
    e = np.nan_to_num([r["density_err"] for r in rows])
    ax.plot(lim, lim, **ps.PARITY, zorder=1)
    for r, xi, yi, ei in zip(rows, x, y, e):
        c = pp.class_colors[pp.CLASS[r["solvent"]]]
        ax.errorbar(xi, yi, yerr=ei or None, fmt=marker, ms=5.0, mfc=c if mfc_fill else "white", mec="black"
                    if mfc_fill else c, mew=0.6 if mfc_fill else 1.0, ecolor=c, elinewidth=0.7, capsize=1.5, zorder=3)
    rel = (y - x) / x * 100
    ax.text(0.97, 0.04, f"$N = {len(rows)}$\nMARE ${np.abs(rel).mean():.1f}\\,\\%$\nMSRE ${rel.mean():+.1f}\\,\\%$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6)
    ax.set_title(title, fontsize=6.5)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=7)
    ax.set_xlabel(r"Exp. density (g cm$^{-3}$)", fontsize=7)


@ps.acs
def main():
    rows = [r for r in pp.load() if r["model"] == "PET-SOL-S + D3" and np.isfinite(r["density"])]
    rows330 = pp.use_exp_330K(rows, HERE / "exp_330K.csv")
    mace = pp.load_ref(HERE.parent / "literature" / "macepolar1_density.csv", pp.MACE)
    so3lr = pp.load_ref(pp.SO3LR_CSV, pp.SO3LR)
    opls4 = pp.load_ref(pp.OPLS4_CSV, pp.OPLS4)
    vals = np.concatenate([[r[k] for r in group for k in ("density", "density_exp")]
                           for group in (rows, rows330, mace, so3lr, opls4)])
    pad = 0.05 * (vals.max() - vals.min())
    lim = (vals.min() - pad, vals.max() + pad)

    keys = "abcde"
    fig, ax = plt.subplot_mosaic([list(keys), ["bar"] * len(keys)], figsize=(ps.WIDTH_DOUBLE, 3.9),
                                 layout="constrained", height_ratios=(1.0, 1.05))
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.02, hspace=0.03)
    axes = [ax[k] for k in keys]
    for a in axes[1:]:
        a.sharey(axes[0])
        a.tick_params(labelleft=False)
    panel(axes[0], rows, "o", True, "PET-SOL-S + D3 (330 K)\nvs exp. at 300 K", lim)
    panel(axes[1], rows330, "o", True, "PET-SOL-S + D3 (330 K)\nvs exp. at 330 K", lim)
    panel(axes[2], mace, "v", False, "MACE-POLAR-1-L (300 K)\nvs exp. at 300 K", lim)
    panel(axes[3], so3lr, "p", False, "SO3LR-T-M (300 K)\nvs exp. at 300 K", lim)
    panel(axes[4], opls4, "s", False, "OPLS4\nvs exp. at 300 K", lim)
    axes[0].set_ylabel(r"Sim. density (g cm$^{-3}$)", fontsize=7)
    grouped_bars(ax["bar"], {"a": rows, "b": rows330, "c": mace, "d": so3lr, "e": opls4})
    ax["bar"].text(-0.045, 1.02, "(f)", transform=ax["bar"].transAxes, ha="right", va="bottom", fontsize=10,
                   fontweight="bold")
    for a, letter in zip(axes, keys):
        a.text(-0.02, 1.17, f"({letter})", transform=a.transAxes, ha="right", va="bottom", fontsize=9,
               fontweight="bold")
    handles = [axes[0].scatter([], [], marker="o", s=18, fc=pp.class_colors[c], ec="black", lw=0.6,
                               label=pp.class_labels[c].replace("/", "/\n"))
               for c in pp.class_labels]
    axes[0].legend(handles=handles, loc="upper left", fontsize=5.5, frameon=False, handletextpad=0.3,
                   borderpad=0.1, labelspacing=0.25)
    ps.save(fig, HERE / "solvent_density_three_panel", tight=False)


if __name__ == "__main__":
    main()
