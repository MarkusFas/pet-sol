#!/usr/bin/env python3
"""
Water-water (O-O) RDF reweighted over the LLPR committee: every member's g(r) plotted
separately for Eq. 24 (linear) and Eq. 22 (exact), plus convergence diagnostics.

O-O has ~256*255/2 pairs per frame, so unlike the sparse ion-O minimum bins it should be a
well-sampled observable: member curves should be smooth bin to bin and the committee
spread a smooth function of r. This script checks that.

Inputs (written by reweight.py --sel1 8 --sel2 8, see run-reweight-oo-test.sh):
  --npz-eq24    <name>-OO-reweight-rdf.npz        (--reweighting linear)
  --npz-eq22    <name>-OO-reweight-rdf-eq22.npz   (--reweighting exact)
  --npz-blocks  optional: an Eq. 24 run made with --n-blocks B (per-block estimator sums)

Figure 1 (<outdir>/<name>_OO_members.{png,pdf}), 2 rows (Eq. 24 / Eq. 22) x 3 columns:
  col 1  every member's g(r) (thin) + baseline (black); members with g < 0 anywhere in the
         window are red; y-limits shared between the rows
  col 2  zoom on the first peak, its flank and the first minimum (symlog y), g = 0 dashed
  col 3  relative committee spread sigma_g(r)/g(r) (std over members, ddof=1) for both methods
Figure 2 (<outdir>/<name>_OO_eq24_vs_eq22.{png,pdf}): member-by-member shift
  delta g_i = g_i - g_baseline of Eq. 24 against Eq. 22 at a few r (where the linear
  approximation holds the points lie on y = x).

Printed: validity beta*std(h) (Eq. 24), Kish ESS fraction (Eq. 22), number of members with
g < 0, Pearson r / slope between the two methods and, with --npz-blocks, the half-split
convergence test: correlation of delta g_i computed from the first and the second half of
the trajectory (1 = converged, ~0 = noise). With --compare-csv, the baseline is compared
with scan.py's O-O RDF of the same run (normalization / peak check).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def first_peak(r, g, r_lo):
    m = r >= r_lo
    j = int(np.argmax(np.where(m, g, -np.inf)))
    return j


def first_min_after(r, g, j, width=1.2):
    sel = np.arange(j, np.searchsorted(r, r[j] + width))
    return int(sel[np.argmin(g[sel])])


def draw_members(ax, r, base, mem, zoom, args, neg, ylim=None, xlim=None):
    for i in range(mem.shape[0]):
        ax.plot(r, mem[i], color="tab:red" if neg[i] else "tab:blue", lw=0.6, alpha=args.alpha, zorder=2)
    ax.plot(r, base, "k-", lw=1.4, zorder=3)
    ax.axhline(0, color="0.4", ls="--", lw=0.8, zorder=1)
    ax.grid(alpha=0.3)
    ax.set_xlabel(r"r ($\mathrm{\AA}$)")
    ax.set_ylabel("g(r) O-O")
    if zoom:
        ax.set_yscale("symlog", linthresh=args.linthresh)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz-eq24", required=True)
    p.add_argument("--npz-eq22", required=True)
    p.add_argument("--npz-blocks", default=None, help="Eq. 24 run with --n-blocks (half-split test)")
    p.add_argument("--compare-csv", default=None, help="scan.py O-O csv (r,g,g_std) of the same run")
    p.add_argument("--name", default="Na")
    p.add_argument("--label", default="PET-SOL, Na water")
    p.add_argument("--r-lo", type=float, default=2.0)
    p.add_argument("--r-max", type=float, default=6.0)
    p.add_argument("--zoom-width", type=float, default=1.3, help="zoom panel: first peak .. peak + this (A)")
    p.add_argument("--linthresh", type=float, default=1e-2)
    p.add_argument("--rel-gmin", type=float, default=0.05, help="third column: only bins with g >= this")
    p.add_argument("--alpha", type=float, default=0.35)
    p.add_argument("--outdir", default="llpr-result/oo-test/plots")
    p.add_argument("--formats", nargs="*", default=["png", "pdf"])
    args = p.parse_args()

    d24, d22 = load(args.npz_eq24), load(args.npz_eq22)
    r, b24, b22 = d24["r"], d24["rdf_baseline"], d22["rdf_baseline"]
    m24, m22 = d24["rdf_reweighted"], d22["rdf_reweighted"]
    assert np.allclose(r, d22["r"]), "the two runs use different r grids"
    print(f"baseline of the two runs identical: max |diff| = {np.abs(b24 - b22).max():.2e}")
    print(f"Eq. 24: mean over members - baseline, max |.| = {np.abs(m24.mean(0) - b24).max():.2e};"
          f"  Eq. 22: min g = {m22.min():.3g}")
    win = (r >= args.r_lo) & (r <= args.r_max)
    jp = first_peak(r, b24, args.r_lo)
    jm = first_min_after(r, b24, jp)
    print(f"baseline first peak: r = {r[jp]:.3f} A, g = {b24[jp]:.3f}; first minimum: r = {r[jm]:.3f} A, g = {b24[jm]:.3f}")
    if args.compare_csv:
        c = np.loadtxt(args.compare_csv, delimiter=",", skiprows=1)
        jc = first_peak(c[:, 0], c[:, 1], args.r_lo)
        print(f"scan.py O-O (same run): peak r = {c[jc, 0]:.3f} A, g = {c[jc, 1]:.3f} "
              f"(here r = {r[jp]:.3f}, g = {b24[jp]:.3f})")

    neg24 = (m24[:, win] < 0).any(axis=1)
    neg22 = (m22[:, win] < 0).any(axis=1)
    diag24 = (f"beta*std(h) = {float(np.median(d24['validity'])):.2f} (median), "
              f"{int(neg24.sum())}/{len(neg24)} members with g<0")
    diag22 = (f"Kish ESS fraction: median {float(np.median(d22['ess_fraction'])):.1e}, "
              f"min {float(d22['ess_fraction'].min()):.1e}; {int(neg22.sum())}/{len(neg22)} members with g<0")
    print("Eq. 24:", diag24)
    print("Eq. 22:", diag22)

    # ---- figure 1
    ymax = max(m24[:, win].max(), m22[:, win].max(), b24[win].max()) * 1.05
    ymin = min(m24[:, win].min(), m22[:, win].min(), 0.0) * 1.05
    zx = (r[jp], min(r[jp] + args.zoom_width, r.max()))
    zsel = (r >= zx[0]) & (r <= zx[1])
    zlo = min(m24[:, zsel].min(), m22[:, zsel].min(), 0.0)
    zy = (zlo * 1.3 if zlo < 0 else -args.linthresh * 0.5, b24[zsel].max() * 1.3)

    fig = plt.figure(figsize=(14.0, 7.0))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1, 1, 1])
    rows = (("Eq. 24 (linear)", m24, b24, neg24, diag24), ("Eq. 22 (exact)", m22, b22, neg22, diag22))
    for row, (name, mem, base, neg, diag) in enumerate(rows):
        a0 = fig.add_subplot(gs[row, 0]); a1 = fig.add_subplot(gs[row, 1])
        draw_members(a0, r, base, mem, False, args, neg, ylim=(ymin, ymax), xlim=(args.r_lo, args.r_max))
        draw_members(a1, r, base, mem, True, args, neg, ylim=zy, xlim=zx)
        a0.set_title(f"{name}: {diag}", fontsize=8, loc="left")
        if row == 0:
            a1.set_title("zoom: first peak, flank, minimum (symlog y)", fontsize=8)
            from matplotlib.lines import Line2D
            a0.legend(handles=[Line2D([], [], color="k", lw=1.4, label="baseline"),
                               Line2D([], [], color="tab:blue", lw=1, label="member"),
                               Line2D([], [], color="tab:red", lw=1, label="member with g < 0")],
                      fontsize=7, frameon=False, loc="upper right")
    a2 = fig.add_subplot(gs[:, 2])
    for name, mem, base, col in (("Eq. 24", m24, b24, "tab:blue"), ("Eq. 22", m22, b22, "tab:orange")):
        sig = mem.std(axis=0, ddof=1)
        m = win & (base >= args.rel_gmin) & (sig > 0)
        a2.semilogy(r[m], sig[m] / base[m], color=col, lw=1.4, label=f"{name}: std over members / baseline")
    a2.set_xlim(args.r_lo, args.r_max)
    a2.set_xlabel(r"r ($\mathrm{\AA}$)")
    a2.set_ylabel(r"relative committee spread $\sigma_g/g$")
    a2.grid(alpha=0.3, which="both")
    a2.legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle(f"O-O RDF, {args.label}: all committee members, Eq. 24 vs Eq. 22", fontsize=10)
    fig.tight_layout()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    for ext in args.formats:
        fig.savefig(outdir / f"{args.name}_OO_members.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: Eq. 24 vs Eq. 22 shift per member
    pts = {"before the peak": int(np.argmin(abs(r - (r[jp] - 0.15)))),
           "first peak": jp,
           "flank (peak+0.3 A)": int(np.argmin(abs(r - (r[jp] + 0.3)))),
           "first minimum": jm}
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    print("\nEq. 24 vs Eq. 22 shift of each member, delta g_i = g_i - baseline:")
    for ax, (name, k) in zip(axs, pts.items()):
        x, y = m24[:, k] - b24[k], m22[:, k] - b22[k]
        ax.scatter(x, y, s=12, color="tab:blue", edgecolor="k", linewidth=0.3)
        lim = max(np.abs(x).max(), np.abs(y).max()) * 1.1 or 1.0
        ax.plot([-lim, lim], [-lim, lim], "--", color="0.5", lw=0.8)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel(r"Eq. 24: $\delta g_i$"); ax.set_ylabel(r"Eq. 22: $\delta g_i$")
        rho = np.corrcoef(x, y)[0, 1]; slope = (x @ y) / (x @ x)
        ax.set_title(f"{name}, r = {r[k]:.2f} A  (r = {rho:+.2f}, slope {slope:.2f})", fontsize=8)
        ax.grid(alpha=0.3)
        print(f"  {name:20s} r = {r[k]:.2f} A: Pearson r = {rho:+.3f}, slope(Eq22 on Eq24) = {slope:.2f}, "
              f"rms Eq24 {np.sqrt((x**2).mean()):.4f}, rms Eq22 {np.sqrt((y**2).mean()):.4f}")
    fig.tight_layout()
    for ext in args.formats:
        fig.savefig(outdir / f"{args.name}_OO_eq24_vs_eq22.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- convergence: half-split of the Eq. 24 corrections from the block sums
    if args.npz_blocks:
        from llpr_block_uq import curves
        db = load(args.npz_blocks)
        B = len(db["block_n"])
        half = B // 2
        g0A, GA = curves(db, range(0, half), "linear")
        g0B, GB = curves(db, range(half, B), "linear")
        g0F, GF = curves(db, range(B), "linear")
        print(f"\nblocks run vs the Eq. 24 run: max |g_i diff| = {np.abs(GF - m24).max():.2e}")
        DA, DB, DF = GA - g0A[None, :], GB - g0B[None, :], GF - g0F[None, :]
        regions = {"first peak (+-0.15 A)": (r > r[jp] - 0.15) & (r < r[jp] + 0.15),
                   "flank (peak+0.15..+0.5 A)": (r > r[jp] + 0.15) & (r < r[jp] + 0.5),
                   "first minimum (+-0.2 A)": (r > r[jm] - 0.2) & (r < r[jm] + 0.2),
                   "second shell (peak+1.2..+2.0 A)": (r > r[jp] + 1.2) & (r < r[jp] + 2.0)}
        print("half-split test of the Eq. 24 corrections (first vs second half of the trajectory):")
        for name, m in regions.items():
            c = np.corrcoef(DA[:, m].ravel(), DB[:, m].ravel())[0, 1]
            print(f"  {name:34s}: correlation {c:+.2f}   rms delta g (full) {np.sqrt((DF[:, m]**2).mean()):.4f}")


if __name__ == "__main__":
    main()
