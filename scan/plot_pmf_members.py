#!/usr/bin/env python3
"""
Every LLPR-committee member's PMF W_i(r) = -ln g_i(r) (k_B T) in ONE plot per ion, with the
sampling uncertainty. Input: the simpleF files of rdf_cov_reweight_F.py (g0, g_ens, counts, blk_*;
cumulant1 members, g_i > 0 so all members have a finite PMF wherever the baseline has pairs).

  left   W(r) of all members (thin) + baseline (black) + sampling band (orange, +- --sampling-scale
         SE/g from the scan.py blocks, only with --blocks-dir), r_lo .. r_max
  middle zoom from the first peak to --zoom-width past it
  right  absolute uncertainties vs r (log y, k_B T): committee std over the members of W_i(r)
         vs the sampling SE/g (with --blocks-dir), bins with >= --min-counts pairs

Output: <outdir>/<Ion>_pmf_members.{png,pdf}
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpltex

import llpr_pmf as P

KT = r"($k_\mathrm{B}T$)"


@mpltex.acs_decorator
def plot_ion(ion, d, label, a, se_g=None):
    r, w0, W = d["r"], d["w0"], d["W"]
    M = W.shape[0]
    se = P.sampling_sigma_w(d, se_g)
    has_se = se is not None
    sig = P.committee_sigma_w(d, a.min_counts)
    win = (r >= a.r_lo) & (r <= a.r_max) & np.isfinite(w0)
    jp = int(np.nanargmin(np.where(win, w0, np.nan)))      # PMF minimum = first peak of g
    ylo = np.nanmin(w0[win])

    fig, axs = plt.subplots(1, 3, figsize=(10.8, 2.9))
    for ax, zoom in zip(axs[:2], (False, True)):
        ax.plot(r, W.T, color="tab:blue", lw=0.6, alpha=a.alpha, zorder=2)
        if has_se:
            ax.fill_between(r, w0 - a.sampling_scale * se, w0 + a.sampling_scale * se,
                            color="darkorange", alpha=0.9, lw=0, zorder=4)
        ax.plot(r, w0, "k-", lw=1.4, zorder=3)
        ax.set_xlabel(r"r ($\mathrm{\AA}$)")
        ax.set_ylabel(rf"$W(r)$ {KT} ({ion}-O)")
        ax.grid(alpha=0.3)
        if zoom:
            x0, x1 = r[jp], min(r[jp] + a.zoom_width, r.max())
            ax.set_xlim(x0, x1)
            sel = (r >= x0) & (r <= x1) & np.isfinite(w0)
            ax.set_ylim(ylo - 0.3, np.nanmax(w0[sel]) + 1.0)
        else:
            ax.set_xlim(a.r_lo, a.r_max)
            ax.set_ylim(*P.ylim_pmf(d, a.r_lo, a.r_max, a.y_span))
    ax3 = axs[2]
    m = win & (r >= r[jp] - 0.3) & (sig > 0) & (d["counts"] >= a.min_counts)
    if has_se:
        m &= se > 0
        ax3.semilogy(r[m], se[m], color="darkorange", lw=1.4, label="sampling: SE / $g$")
    ax3.semilogy(r[m], sig[m], color="tab:blue", lw=1.4, label=r"committee: std over members")
    ax3.set_xlim(a.r_lo, a.r_max)
    ax3.set_xlabel(r"r ($\mathrm{\AA}$)")
    ax3.set_ylabel(rf"$\sigma_W$ {KT}")
    ax3.set_title(rf"bins with $\geq {a.min_counts:g}$ pairs", fontsize=8)
    ax3.grid(alpha=0.3, which="both")
    ax3.legend(fontsize=6.5, frameon=False, loc="best")
    h = [plt.Line2D([], [], color="k", lw=1.4, label="baseline (unreweighted)"),
         plt.Line2D([], [], color="tab:blue", lw=1, label=f"member ({M})"),
         ]
    if has_se:
        h.append(plt.Rectangle((0, 0), 1, 1, color="darkorange", label=rf"sampling: $\pm${a.sampling_scale:g} SE/$g$"))
    axs[0].legend(handles=h, fontsize=7, frameon=False, loc="lower right")
    axs[1].set_title("zoom: first peak to the barrier", fontsize=8)
    fig.suptitle(f"{ion}: {M} committee members, {label}, PMF", fontsize=9)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="folder with <Ion><suffix> (one model)")
    p.add_argument("--label", default=None)
    p.add_argument("--blocks-dir", default=None,
                   help="scan.py result folder of this model (<Ion>/<Ion>O.csv + blocks): adds the sampling band")
    p.add_argument("--suffix", default="-reweight-rdf.npz")
    p.add_argument("--ions", nargs="*", default=None)
    p.add_argument("--r-lo", type=float, default=1.0)
    p.add_argument("--r-max", type=float, default=6.0)
    p.add_argument("--zoom-width", type=float, default=1.8)
    p.add_argument("--y-span", type=float, default=14.0, help="max height of the left y range above the PMF minimum (k_B T)")
    p.add_argument("--alpha", type=float, default=0.35)
    p.add_argument("--sampling-scale", type=float, default=1.0)
    p.add_argument("--min-counts", type=float, default=1, help="right panel: only bins with >= this many pairs")
    p.add_argument("--outdir", required=True)
    p.add_argument("--formats", nargs="*", default=["png", "pdf"])
    a = p.parse_args()
    if not a.suffix.startswith(("-", "_")):
        a.suffix = "-" + a.suffix
    mdir = Path(a.dir)
    label = a.label or mdir.name
    ions = a.ions or sorted(f.name[: -len(a.suffix)] for f in mdir.glob(f"*{a.suffix}"))
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for ion in ions:
        d = P.load(mdir / f"{ion}{a.suffix}")
        se_g = P.load_sampling_se(a.blocks_dir, ion, d["r"]) if a.blocks_dir else None
        fig = plot_ion(ion, d, label, a, se_g)
        for ext in a.formats:
            fig.savefig(outdir / f"{ion}_pmf_members.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"-> {outdir / f'{ion}_pmf_members.png'}")


if __name__ == "__main__":
    main()
