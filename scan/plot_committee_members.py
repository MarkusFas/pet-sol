#!/usr/bin/env python3
"""
Every LLPR-committee member's reweighted g(r) in ONE plot per ion, to see the
individual curves behind the +-std band of plot_rdf_compare.py.

Input: <dir>/<Ion><suffix> npz written by reweight.py (keys r, rdf_baseline,
rdf_reweighted (M, nbins), reweighting_method, ...). Default suffix
-reweight-rdf.npz (Eq. 24); -reweight-rdf-eq22.npz for the exact Eq. 22,
-reweight-rdf-cumulant2.npz for the second-order cumulant.

Sampling uncertainty (optional, --blocks-dir): the folder of the same model written by
scan.py (<Ion>/<Ion>O.csv with the g_std column = std over its N block-averaged RDFs, and
the <Ion>O_block*.csv files). The standard error of the full-trajectory g(r) is
SE = g_std / sqrt(N), interpolated onto the r grid of the npz; it is drawn as an orange
band baseline +- --sampling-scale * SE next to the committee members, so the model
(committee) and sampling uncertainties are in the same figure. (scan.py's blocks are
random subsets of frames; the band is of the baseline RDF, not of the members.)

Three panels per ion (two without --blocks-dir):
  left   g(r) on a linear axis, all members (thin) + the baseline (black) over
         --r-lo .. --r-max; members that go negative anywhere in the window are
         drawn red (count in the legend).
  right  zoom on the first-peak flank and the first minimum, from the baseline
         peak to peak + --zoom-width, on a symlog y axis (linear below
         --linthresh, log above) so small and NEGATIVE values are both visible,
         with a dashed line at g = 0. Linear-in-h (Eq. 24) members can dip below
         0 there (see the discussion of the first-order expansion).

  third  relative uncertainties sigma/g versus r on a log axis, for bins with
         g >= --rel-gmin: committee (model) std over the members / baseline vs the
         sampling SE / baseline.

Output: <outdir>/<Ion>_members.{png,pdf}
Usage:  python plot_committee_members.py --dir llpr-result/PET-SOL-S-nostress \\
            --label PET-SOL --outdir llpr-result/plots-committee-members/eq24/PET-SOL
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpltex


def discover(model_dir, suffix):
    return sorted(p.name[: -len(suffix)] for p in model_dir.glob(f"*{suffix}"))


def load_sampling_se(blocks_dir, ion, r_target):
    """(SE on r_target, n_blocks) from scan.py's <ion>O.csv g_std column, or (None, 0)."""
    f = Path(blocks_dir) / ion / f"{ion}O.csv"
    if not f.is_file():
        return None, 0
    arr = np.loadtxt(f, delimiter=",", skiprows=1)
    if arr.shape[1] < 3:
        return None, 0
    nb = len(list((Path(blocks_dir) / ion).glob(f"{ion}O_block*.csv")))
    if nb < 2:
        return None, 0
    return np.interp(r_target, arr[:, 0], arr[:, 2] / np.sqrt(nb)), nb


@mpltex.acs_decorator
def plot_ion(ion, path, label, scheme, r_lo, r_max, zoom_width, linthresh, alpha,
             se=None, n_blocks=0, scale=1.0, rel_gmin=0.02):
    d = np.load(path)
    r, base, mem = d["r"], d["rdf_baseline"], d["rdf_reweighted"]
    M = mem.shape[0]
    win = (r >= r_lo) & (r <= r_max)
    neg = (mem[:, win] < 0).any(axis=1)
    jp = int(np.argmax(np.where(r >= r_lo, base, -np.inf)))
    r_pk = r[jp]

    ncol = 3 if se is not None else 2
    fig, axs = plt.subplots(1, ncol, figsize=(3.6 * ncol, 2.9))
    for ax, zoom in zip(axs[:2], (False, True)):
        for i in range(M):
            ax.plot(r, mem[i], color="tab:red" if neg[i] else "tab:blue",
                    lw=0.6, alpha=alpha, zorder=2)
        if se is not None:
            ax.fill_between(r, base - scale * se, base + scale * se, color="darkorange",
                            alpha=0.9, lw=0, zorder=4)
        ax.plot(r, base, "k-", lw=1.4, zorder=3)
        ax.set_xlabel(r"r ($\mathrm{\AA}$)")
        ax.set_ylabel(f"g(r) ion-O ({ion})")
        ax.grid(alpha=0.3)
        if zoom:
            x0, x1 = r_pk, min(r_pk + zoom_width, r.max())
            ax.set_xlim(x0, x1)
            sel = (r >= x0) & (r <= x1)
            lo = min(mem[:, sel].min(), 0.0)
            ax.set_yscale("symlog", linthresh=linthresh)
            ax.set_ylim(lo * 1.3 if lo < 0 else -linthresh * 0.5, base[sel].max() * 1.3)
            ax.axhline(0, color="0.4", ls="--", lw=0.8, zorder=1)
        else:
            ax.set_xlim(r_lo, r_max)
            ax.set_ylim(min(mem[:, win].min(), 0.0) * 1.05, max(mem[:, win].max(), base[win].max()) * 1.05)
            ax.axhline(0, color="0.4", ls="--", lw=0.8, zorder=1)
    handles = [plt.Line2D([], [], color="k", lw=1.4, label="baseline (unreweighted)"),
               plt.Line2D([], [], color="tab:blue", lw=1, label=f"member ({M - int(neg.sum())})"),
               plt.Line2D([], [], color="tab:red", lw=1, label=rf"member with $g<0$ in window ({int(neg.sum())})")]
    if se is not None:
        handles.append(plt.Rectangle((0, 0), 1, 1, color="darkorange",
                                     label=rf"sampling: $\pm${scale:g} SE ({n_blocks} blocks)"))
        # relative uncertainties vs r: committee (model) vs sampling
        ax3 = axs[2]
        sig_c = mem.std(axis=0, ddof=1)
        m = win & (base >= rel_gmin) & (se > 0) & (sig_c > 0)
        ax3.semilogy(r[m], sig_c[m] / base[m], color="tab:blue", lw=1.4,
                     label="committee (model): std over members / $g$")
        ax3.semilogy(r[m], se[m] / base[m], color="darkorange", lw=1.4,
                     label=f"sampling: SE ({n_blocks} blocks) / $g$")
        ax3.set_xlim(r_lo, r_max)
        ax3.set_xlabel(r"r ($\mathrm{\AA}$)")
        ax3.set_ylabel(r"relative uncertainty $\sigma/g$")
        ax3.set_title(rf"bins with $g \geq {rel_gmin:g}$", fontsize=8)
        ax3.grid(alpha=0.3, which="both")
        ax3.legend(fontsize=6.5, frameon=False, loc="best")
    axs[0].legend(handles=handles, fontsize=7, frameon=False, loc="upper right")
    axs[1].set_title("zoom: first-peak flank and minimum (symlog y)", fontsize=8)
    fig.suptitle(f"{ion}: {M} committee members, {label}, {scheme}", fontsize=9)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="directory with <Ion><suffix> npz files (one model)")
    p.add_argument("--label", default=None, help="model name for the title (default: folder name)")
    p.add_argument("--suffix", default="-reweight-rdf.npz")
    p.add_argument("--ions", nargs="*", default=None)
    p.add_argument("--r-lo", type=float, default=1.0)
    p.add_argument("--r-max", type=float, default=6.0, help="right edge of the left panel (A)")
    p.add_argument("--zoom-width", type=float, default=1.8, help="width of the zoom panel past the first peak (A)")
    p.add_argument("--linthresh", type=float, default=1e-2, help="symlog linear threshold of the zoom panel")
    p.add_argument("--alpha", type=float, default=0.35, help="member line transparency")
    p.add_argument("--blocks-dir", default=None,
                   help="scan.py result folder of this model (<Ion>/<Ion>O.csv with g_std and "
                        "<Ion>O_block*.csv): adds the sampling-uncertainty band and the third panel")
    p.add_argument("--sampling-scale", type=float, default=1.0, help="draw +- this many SE (default 1)")
    p.add_argument("--rel-gmin", type=float, default=0.02, help="third panel: only bins with g >= this")
    p.add_argument("--outdir", default="llpr-result/plots-committee-members")
    p.add_argument("--formats", nargs="*", default=["png", "pdf"])
    a = p.parse_args()
    if not a.suffix.startswith(("-", "_")):
        a.suffix = "-" + a.suffix
    mdir = Path(a.dir)
    if not mdir.is_dir():
        p.error(f"directory not found: {mdir}")
    scheme = ("Eq. 22 (exact)" if "eq22" in a.suffix else
              "2nd-order cumulant" if "cumulant2" in a.suffix else "Eq. 24 (linear)")
    label = a.label or mdir.name
    ions = a.ions or discover(mdir, a.suffix)
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    for ion in ions:
        f = mdir / f"{ion}{a.suffix}"
        if not f.is_file():
            print(f"[SKIP] {f} not found")
            continue
        se, nb = (None, 0)
        if a.blocks_dir:
            se, nb = load_sampling_se(a.blocks_dir, ion, np.load(f)["r"])
            if se is None:
                print(f"[note] {ion}: no usable blocks in {a.blocks_dir}; plotting without sampling band")
        fig = plot_ion(ion, f, label, scheme, a.r_lo, a.r_max, a.zoom_width, a.linthresh, a.alpha,
                       se=se, n_blocks=nb, scale=a.sampling_scale, rel_gmin=a.rel_gmin)
        for ext in a.formats:
            fig.savefig(outdir / f"{ion}_members.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"-> {outdir / f'{ion}_members.png'}")


if __name__ == "__main__":
    main()
