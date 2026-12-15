#!/usr/bin/env python3
"""
pKw per model from data/pkw.csv (export_data.py) as a horizontal dot plot: one row per model, the arrow goes
from the reweighted (uncorrected, small open circle) to the NQE-corrected value (filled marker with error
bar); experiment at 300 K and 330 K as vertical lines with a light band between them.
3.25 x 2.6 in (one ACS column), saved without cropping.
Output: figures/pkw.{png,pdf}
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotstyle as ps

# experimental pKw at 0.1 MPa, interpolated from Bandura & Lvov, J. Phys. Chem. Ref. Data 35, 15 (2006)
EXP = {300: (13.94, "--"), 330: (13.10, "-.")}
# row labels, top to bottom; FT = PET-SOL-S fine-tuned. Temperatures per model are in pkw.csv (300 K for the
# revPBE0-D3 fine-tune and MACE-polar-S, 330 K otherwise). PET-OMOL-S (in pkw.csv) is not plotted (paper note, 2026-11-30).
ORDER = ["pet-sol", "pet-sol-d3", "pet-sol-ft-r2scan", "pet-sol-ft-revpbe0", "pet-mad", "mace-polar"]
LABEL = {"pet-sol": "PET-SOL-S", "pet-sol-d3": "PET-SOL-S + D3",
         "pet-sol-ft-revpbe0": "PET-SOL-S\nFT revPBE0-D3",
         "pet-sol-ft-r2scan": "PET-SOL-S\nFT r2SCAN", "pet-mad": "PET-MAD-1.5-S", "pet-omol": "PET-OMOL-S",
         "mace-polar": "MACE-POLAR-1-S"}


@ps.acs
def plot(rows, out):
    by_model = {r["model"]: r for r in rows}
    fig, ax = plt.subplots(figsize=(ps.FSIZE_SINGLE[0], 2.6), layout="constrained")
    lo, hi = min(EXP.values())[0], max(EXP.values())[0]
    ax.axvspan(lo, hi, color="0.92", zorder=0)
    for T, (x, ls) in EXP.items():
        ax.axvline(x, color=ps.EXPERIMENT["color"], ls=ls, lw=0.8, zorder=1)
        left = x == lo                       # the two lines are 0.5 apart: label them on opposite sides
        ax.text(x + (-0.12 if left else 0.12), 1.01, f"exp. {T} K", transform=ax.get_xaxis_transform(),
                ha="right" if left else "left", va="bottom", fontsize=6.5)
    for y, model in enumerate(ORDER):
        r = by_model[model]
        color = ps.MODEL_STYLE[model]["color"]
        x0, x1, err = float(r["pk_reweighted"]), float(r["pk_corrected"]), float(r["pk_corrected_std"])
        ax.annotate("", xy=(x1, y), xytext=(x0, y), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, shrinkA=3, shrinkB=5,
                                    mutation_scale=7))
        ax.plot(x0, y, "o", ms=4, mfc="w", mec=color, mew=1.0, zorder=3)
        ax.errorbar(x1, y, xerr=err, fmt="o", ms=6, color=color, mec="k", mew=0.4, capsize=2, elinewidth=0.9,
                    zorder=4)
    ax.set_yticks(range(len(ORDER)), [LABEL[m] for m in ORDER], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(ORDER) - 0.5, -0.5)
    ax.set_xlim(7, 23)
    ax.set_xlabel(r"p$K_\mathrm{w}$")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc="w", mec="0.35", mew=1.0, label="classical"),
               plt.Line2D([], [], ls="", marker="o", ms=6, color="0.35", mec="k", mew=0.4, label="NQE-corrected")]
    ax.legend(handles=handles, loc="upper right", fontsize=6, frameon=False,
              handlelength=1.0, handletextpad=0.35, borderpad=0.2, borderaxespad=0.15, labelspacing=0.3)
    ps.save(fig, out, tight=False)


def main():
    with open(HERE / "data" / "pkw.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    plot(rows, HERE / "figures" / "pkw")


if __name__ == "__main__":
    main()
