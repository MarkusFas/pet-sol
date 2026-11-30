#!/usr/bin/env python3
"""
PIMD water RDFs g_OO, g_OH, g_HH of PET-MAD (without D3) and PET-SOL (with and without D3) against experiment at 298 K
(exp_data/{OO,OH,HH}.csv), from data/rdfs_<model>_<T>.csv (export_data.py). One figure: rows OO / OH / HH,
left column simulations at 300 K, right column at 330 K, axes shared per row.
5.5 x 4.3 in (SI figure), saved without cropping.
Output: figures/rdfs_pimd.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotstyle as ps

EXP_LINE = {**ps.EXPERIMENT, "label": "exp. 298 K"}    # black dotted (solid showed the digitisation kinks)
MODELS = {"mad": "pet-mad", "sol": "pet-sol", "sol-D3": "pet-sol-d3"}   # PET-MAD + D3 dropped (paper SI)
PAIRS = ("OO", "OH", "HH")
TEMPS = (300, 330)
YLIM = {"OO": (0, 3.4), "OH": (0, 2.5), "HH": (0, 1.75)}
FIGSIZE = (5.5, 4.3)        # SI figure: a bit below the 7.0 in textwidth; fonts stay 8 pt


@ps.acs
def plot(out):
    fig, axes = plt.subplots(3, 2, figsize=FIGSIZE, sharex=True, sharey="row", layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.03, hspace=0.0)
    for j, T in enumerate(TEMPS):
        for i, pair in enumerate(PAIRS):
            ax = axes[i, j]
            ref = np.loadtxt(HERE / "exp_data" / f"{pair}.csv", delimiter=",")
            ax.plot(ref[:, 0], ref[:, 1], **{**EXP_LINE, "label": None}, zorder=4)
            ax.axhline(1, color="0.6", lw=0.6, ls=":", zorder=0)
            ax.set_ylim(*YLIM[pair])
            if j == 0:
                ax.set_ylabel(rf"$g_\mathrm{{{pair}}}(r)$")
        for tag, model in MODELS.items():
            a = np.genfromtxt(HERE / "data" / f"rdfs_{tag}_{T}.csv", delimiter=",", names=True)
            st = ps.MODEL_STYLE[model]
            for i, pair in enumerate(PAIRS):
                axes[i, j].plot(a["r"], a[f"g_{pair}"], color=st["color"], ls=st["ls"], lw=1.0)
        axes[0, j].set_title(f"PIMD, {T} K", fontsize=8)
        axes[-1, j].set_xlabel("$r$ (Å)")
    axes[0, 0].set_xlim(0.5, 6)
    handles = [Line2D([], [], **EXP_LINE)] + [
        Line2D([], [], color=ps.MODEL_STYLE[m]["color"], ls=ps.MODEL_STYLE[m]["ls"], label=ps.MODEL_STYLE[m]["label"])
        for m in MODELS.values()]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=7,
               handlelength=2.2, columnspacing=1.2)
    ps.save(fig, out, tight=False)


def main():
    plot(HERE / "figures" / "rdfs_pimd")


if __name__ == "__main__":
    main()
