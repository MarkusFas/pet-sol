#!/usr/bin/env python3
"""
Introduction sketch: Cs-O RDF g(r) (top) and PMF W(r) = -ln g(r) (bottom) on a shared r axis for PET-MAD-1.5-S
and PET-SOL-S (scan/paper-data-cdf-raw-win2), in the model colours with uncertainty bands (light: LLPR committee sigma,
dark: sampling SE). The two panels share the r axis with no gap.
One ACS column (3.25 in), saved without cropping.
Output: paper-figures/introduction_rdf_sketch.{svg,png}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotstyle as ps
import paper_data

HERE = Path(__file__).resolve().parent
ION, MODELS, XLIM = "Cs", ("pet-mad", "pet-sol"), (2.0, 6.0)


def band(ax, r, y, s_com, s_smp, color):
    ax.fill_between(r, y - s_com, y + s_com, color=color, alpha=0.25, lw=0, zorder=2)
    ax.fill_between(r, y - s_smp, y + s_smp, color=color, alpha=0.6, lw=0, zorder=3)


@ps.acs
def main():
    fig, (ax_g, ax_w) = plt.subplots(2, 1, figsize=(ps.FSIZE_SINGLE[0], 3.2), sharex=True,
                                     gridspec_kw=dict(hspace=0))     # panels touch, shared r axis
    fig.subplots_adjust(left=0.17, right=0.97, top=0.98, bottom=0.12)
    g_hi, w_lo = 0.0, np.inf
    for m in MODELS:
        d = paper_data.load(m, ION, data_dir=paper_data.DATA_DIR.parent / "paper-data-cdf-raw-win2")   # same g(r) as paper-data (pixel-identical figure, 2026-11-30)
        st = ps.MODEL_STYLE[m]
        on_top = m == "pet-mad"            # thinner and above PET-SOL so it stays visible where they agree
        lw, z = (0.8, 5) if on_top else (1.2, 4)
        r = d["r"]
        ax_g.plot(r, d["g"], color=st["color"], lw=lw, zorder=z, label=st["label"])
        band(ax_g, r, d["g"], d["g_committee"], d["g_sampling_se"], st["color"])
        ax_w.plot(r, d["W"], color=st["color"], lw=lw, zorder=z)
        band(ax_w, r, d["W"], d["W_committee"], d["W_sampling_se"], st["color"])
        sel = (r >= XLIM[0]) & (r <= XLIM[1])
        g_hi = max(g_hi, np.nanmax((d["g"] + d["g_committee"])[sel]))
        w_lo = min(w_lo, np.nanmin((d["W"] - d["W_committee"])[sel]))
    for ax, y0 in ((ax_g, 1), (ax_w, 0)):
        ax.axhline(y0, color="0.6", lw=0.6, ls=":", zorder=0)
    ax_g.set_ylim(0.0001, 1.08 * g_hi)   # tiny offset: keeps the 0 tick label off the shared edge
    ax_g.set_ylabel(r"$g(r)$")
    ax_g.legend(loc="upper right", frameon=False, fontsize=6, handlelength=1.2, borderaxespad=0.2)
    ax_w.set_ylim(w_lo - 0.3, 1.2)
    ax_w.set_ylabel(r"$W(r)$ ($k_\mathrm{B}T$)")
    ax_w.set_xlabel(r"$r_{\mathrm{%s-O}}$ (Å)" % ION)
    ax_w.set_xlim(*XLIM)
    out = HERE / "paper-figures" / "introduction_rdf_sketch"
    for ext in ("svg", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=600)
    plt.close(fig)
    print(f"  wrote {out}.svg / .png")


if __name__ == "__main__":
    main()
