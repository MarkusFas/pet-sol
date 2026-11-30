#!/usr/bin/env python3
"""
Parity plot of NPT densities with LLPR reweighting uncertainties
(from density_reweight.npz written by uq-density.py).

Experimental densities are taken from EXP_DENSITY (values as in
"Simulated Solvent Properties.csv"); solvents missing there are plotted
against their own simulated density (on the diagonal).

Usage:
    python plot_density_parity.py [--scheme eq24|eq24c2|eq22] [-o density_parity.png]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

MODELS = {
    "PET-SOL-D3": dict(glob="PET-SOL-S-D3/*_bulk", color="#2a78d6", marker="o"),
    "PET-MAD-D3": dict(glob="PET-MAD-D3/*_bulk", color="#eb6834", marker="s"),
}

LABELS = {
    "1,3-dioxolan-2-one": "EC",
    "N,N-dimethylformamide": "DMF",
    "acetic-acid": "acetic acid",
    "benzene": "benzene",
    "chloroform": "CHCl$_3$",
    "ethanol": "ethanol",
    "ethoxyethane": "Et$_2$O",
    "ethyl-methyl-carbonate": "EMC",
    "hexane": "hexane",
    "methanol": "methanol",
    "methylsulfinylmethane": "DMSO",
    "oxidane": "water",
    "oxidane_nond3": "water (no D3)",
    "oxolane": "THF",
    "propan-2-ol": "IPA",
    "tetrachloromethane": "CCl$_4$",
    "toluene": "toluene",
}

# crowded PET-SOL points: label placed at this (x, y) in data units below the
# diagonal, with a leader line; other PET-SOL labels sit 8 pt left of the point
LABEL_POS = {
    "benzene": (0.97, 0.855), "oxolane": (0.97, 0.835), "toluene": (0.97, 0.815),
    "methanol": (0.87, 0.785), "ethanol": (0.87, 0.765), "propan-2-ol": (0.87, 0.745),
    "oxidane_nond3": (1.06, 0.95), "ethyl-methyl-carbonate": (1.06, 0.93),
}
# isolated PET-SOL points labelled on the right (no room on the left)
LABEL_RIGHT = {"hexane", "ethoxyethane", "methylsulfinylmethane"}

# experimental densities (g/cm^3) at the simulation conditions, keyed like LABELS;
# solvents missing here are placed on the diagonal (x = simulated density)
EXP_DENSITY = {
    "1,3-dioxolan-2-one": 1.3214,
    "N,N-dimethylformamide": 0.95,
    "acetic-acid": 1.0446,
    "benzene": 0.8756,
    "chloroform": 1.484,
    "ethanol": 0.7893,
    "ethoxyethane": 0.7134,
    "ethyl-methyl-carbonate": 1.013,
    "hexane": 0.6606,
    "methanol": 0.7866,
    "methylsulfinylmethane": 1.1,
    "oxidane": 0.995,
    "oxidane_nond3": 0.995,
    "oxolane": 0.8833,
    "propan-2-ol": 0.78509,
    "tetrachloromethane": 1.594,
    "toluene": 0.86,
}

def solvent_key(folder):
    return folder.name.removesuffix("_bulk").removesuffix("-pet-mad-d3")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scheme", choices=("eq24", "eq24c2", "eq22"), default="eq24",
                   help="reweighting scheme whose member std is used as error bar")
    p.add_argument("-o", "--output", default=str(HERE / "density_parity.png"))
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    axins = ax.inset_axes([0.75, 0, 0.25, 0.25])
    lo, hi = np.inf, -np.inf
    print(MODELS)
    #[for k in EXP_density.keys() if name == "PET-MAD-D3"]
    for name, m in MODELS.items():
        rows = []
        for d in sorted(HERE.glob(m["glob"])):
            f = d / "density_reweight.npz"
            if not f.exists():
                continue
            r = np.load(f)
            key = solvent_key(d)
            rho = float(r["density_baseline"])
            rows.append((key, EXP_DENSITY.get(key, rho), rho,
                         float(r[f"density_{args.scheme}_std"])))
        if not rows:
            continue
        keys, x, y, err = map(np.array, zip(*rows))
        ax.errorbar(x, y, yerr=err, fmt=m["marker"], ms=6, color=m["color"],
                    mec="white", mew=1.0, elinewidth=1.5, capsize=3, label=name, zorder=3)
        lo, hi = min(lo, (y - err).min(), x.min()), max(hi, (y + err).max(), x.max())
        # PET-SOL labels to the left of the points, PET-MAD to the right
        side = -1 if name == "PET-SOL-D3" else 1
        for k, xi, yi in zip(keys, x, y):
            text = dict(fontsize=7, color="#444444", va="center")
            if side < 0 and k in LABEL_POS:
                ax.annotate(LABELS.get(k, k), (xi, yi), xytext=LABEL_POS[k],
                            textcoords="data", ha="left", **text,
                            arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.6,
                                            shrinkA=0, shrinkB=4))
            else:
                dx = 8 if side > 0 or k in LABEL_RIGHT else -8
                ax.annotate(LABELS.get(k, k), (xi, yi), xytext=(dx, 0),
                            textcoords="offset points", ha="left" if dx > 0 else "right",
                            **text)
        if name == "PET-MAD-D3":
            axins.bar(-0.2, x, width)
            axins
    pad = 0.05 * (hi - lo)
    lim = (lo - pad, hi + pad)
    ax.plot(lim, lim, color="#999999", lw=1, zorder=1)
    ax.set_xlim(lim)
    ax.set_xlim(0,3)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"experimental density (g cm$^{-3}$)" if EXP_DENSITY
                  else r"simulated density (g cm$^{-3}$), placeholder for experiment")
    ax.set_ylabel(r"simulated density (g cm$^{-3}$)")
    scheme = {"eq24": "Eq. 24", "eq24c2": "Eq. 24 + 2nd order", "eq22": "Eq. 22"}[args.scheme]
    ax.set_title(f"NPT densities, 330 K; error bars: LLPR ensemble std ({scheme})", fontsize=10)
    ax.grid(color="#e5e5e5", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(args.output, dpi=300)
    fig.savefig(Path(args.output).with_suffix(".pdf"))
    print(f"wrote {args.output} (+ .pdf)")


if __name__ == "__main__":
    main()
