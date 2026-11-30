"""
Shared code for plot-llpr-sigma-parity-{wmax,wmin,df}.py: sigma-parity of the first-shell PMF observables

    x = sigma_LLPR(O) of the PET-MAD committee
    y = sigma_LLPR(O) of the PET-SOL committee,   O in {W(r_max), W(r_min), dF = W(r_min) - W(r_max)} (k_B T)

sigma = std (ddof=1) over the 64 members at the FIXED bins of that model's own baseline g0
(for dF: std of the member differences), exactly as the x axis of the PMF parity plots.
Dashed line y = x (equal uncertainty); points above it: PET-SOL committee less confident.
Ions with g = 0 at a bin of the baseline or of a member of either model (Be, Mg) are left off.
Style (categories, markers) reused from plot-llpr-uncertainty-parity.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mpltex

import llpr_pmf as P
import llpr_pmf_parity as PP

pp = P.op.pp


@mpltex.acs_decorator
def make_sigma_scatter(results, key, loglog, label_x, label_y, label_points):
    fig, ax = plt.subplots(1, 1, figsize=(5.0, 3.8))
    pts = [(r["ion"], r["category"], r["sigma_mad"], r["sigma_sol"]) for r in results]
    if loglog:
        pts = [p for p in pts if p[2] > 0 and p[3] > 0]
    seen = set()
    for ion, cat, x, y in pts:
        st = pp.CATEGORY_STYLE[cat]
        ax.scatter(x, y, facecolor=st["color"], edgecolor="k", linewidth=0.4, marker=pp.MARKER,
                   s=pp.MARKER_SIZE, zorder=3)
        seen.add(cat)
        if label_points:
            ax.annotate(ion, (x, y), textcoords="offset points", xytext=(3, 2), fontsize=6)
    allv = [v for p in pts for v in p[2:]]
    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
        lo, hi = min(allv) / 1.3, max(allv) * 1.3
    else:
        lo, hi = 0.0, max(allv) * 1.1
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.plot([lo, hi], [lo, hi], ls="--", color="0.5", lw=0.8, zorder=1)
    ax.set_xlabel(label_x)
    ax.set_ylabel(label_y)
    ax.grid(alpha=0.3)
    handles = [Line2D([], [], marker=pp.MARKER, ls="", markerfacecolor=pp.CATEGORY_STYLE[c]["color"],
                      markeredgecolor="k", markersize=5, label=pp.CATEGORY_STYLE[c]["label"])
               for c in pp.CATEGORY_STYLE if c in seen]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.145), ncol=4)
    return fig


def main(key, argv=None):
    sym = PP.TEX[key]
    p = argparse.ArgumentParser(description=f"sigma-parity (PET-SOL vs PET-MAD committee sigma) of {key}.")
    p.add_argument("--dir-mad", required=True)
    p.add_argument("--dir-sol", required=True)
    p.add_argument("--suffix", default="-reweight-rdf.npz")
    p.add_argument("--outdir", required=True)
    p.add_argument("--formats", nargs="*", default=["png", "pdf"])
    p.add_argument("--label-points", action="store_true")
    a = p.parse_args(argv)

    dm, ds = Path(a.dir_mad), Path(a.dir_sol)
    results = []
    print(f"[{key}] {'ion':>3s} {'s_MAD':>8s} {'s_SOL':>8s} {'SOL/MAD':>8s}")
    for f_mad in sorted(dm.glob(f"*{a.suffix}")):
        ion = f_mad.name[: -len(a.suffix)]
        f_sol = ds / f_mad.name
        if not f_sol.is_file():
            print(f"    [SKIP] {ion}: {f_sol} not found")
            continue
        sig = {}
        for m, f in (("mad", f_mad), ("sol", f_sol)):
            d = P.load(f)
            bins = P.shell_bins(d)
            vals = P.observables_w(d, bins)[1][key] if bins else None
            sig[m] = float(np.std(vals, ddof=1)) if vals is not None and np.isfinite(vals).all() else None
        if None in sig.values():
            print(f"    [SKIP] {ion}: no first shell or g = 0 at a bin of a member, {key} infinite -> None")
            continue
        results.append({"ion": ion, "category": pp.CATEGORY_OF.get(ion, "other"),
                        "sigma_mad": sig["mad"], "sigma_sol": sig["sol"]})
        print(f"[{key}] {ion:>3s} {sig['mad']:8.3f} {sig['sol']:8.3f} {sig['sol'] / sig['mad']:8.2f}")
    if not results:
        print("No usable ions.")
        sys.exit(1)

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / f"llpr_sigma_parity_{key}.csv", "w") as fh:
        fh.write("ion,category,sigma_mad,sigma_sol\n")
        for r in results:
            fh.write(f"{r['ion']},{r['category']},{r['sigma_mad']},{r['sigma_sol']}\n")
    lx = rf"$\sigma_{{\mathrm{{LLPR}}}}({sym})$ PET-MAD {PP.KT}"
    ly = rf"$\sigma_{{\mathrm{{LLPR}}}}({sym})$ PET-SOL {PP.KT}"
    for loglog, name in ((False, f"llpr_sigma_parity_{key}"), (True, f"llpr_sigma_parity_{key}_loglog")):
        fig = make_sigma_scatter(results, key, loglog, lx, ly, a.label_points)
        pp.save_fig(fig, outdir, name, a.formats)
        plt.close(fig)
