#!/usr/bin/env python3
"""
Ion-O RDF with uncertainty bands and the three first-shell observables marked, per ion, both
models overlaid. Input: the simple-pipeline files (llpr-result/simple/<model>/<Ion>-reweight-rdf.npz,
written with --n-blocks) and the table of simple_observables.py.

  line          baseline g(r) (unreweighted trajectory average)
  light band    committee (model) uncertainty: baseline +- std over the 64 members (fill_between)
  dark band     sampling uncertainty: baseline +- leave-one-block-out jackknife se per bin
  markers       g_max (circle), g_min (square), g(r_infl) (triangle) at r_max / r_min / r_infl, with
                error bars = committee sigma at the fixed bins (the thin inner bar would be the
                sampling se, usually smaller than the marker; both are in the csv)

Left: full range, linear y. Right: zoom from the first peak to past the minimum on a symlog y axis
(linear below --linthresh) so the minimum region and negative committee bands are visible.
Output: <outdir>/<Ion>_rdf_observables.{png,pdf}
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpltex

import llpr_block_uq as bq

COLORS = ["tab:blue", "tab:orange"]
MARK = {"g_max": "o", "g_min": "s", "g_infl": "^"}
RKEY = {"g_max": "r_max", "g_min": "r_min", "g_infl": "r_infl"}
TEX = {"g_max": r"$g_{\max}$", "g_min": r"$g_{\min}$", "g_infl": r"$g(r_{\mathrm{infl}})$"}


def sampling_se(path):
    """per-bin jackknife se of the baseline over the blocks."""
    d = bq.load(path)
    B = len(d["block_n"])
    loo = np.array([bq.curves(d, [b for b in range(B) if b != c])[0] for c in range(B)])
    return np.sqrt((B - 1) / B * ((loo - loo.mean(0)) ** 2).sum(0))


@mpltex.acs_decorator
def make_figure(ion, models, rows, a):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    x0 = x1 = None
    for (label, d), col in zip(models, COLORS):
        f = Path(d) / f"{ion}{a.suffix}"
        if not f.is_file() or (label, ion) not in rows:
            continue
        z = np.load(f)
        r, g0, std = z["r"], z["rdf_baseline"], z["rdf_std"]
        se = sampling_se(f)
        row = rows[(label, ion)]
        for ax in axs:
            ax.fill_between(r, g0 - std, g0 + std, color=col, alpha=0.22, lw=0, zorder=2)
            ax.fill_between(r, g0 - se, g0 + se, color=col, alpha=0.9, lw=0, zorder=4)
            ax.plot(r, g0, color=col, lw=1.2, zorder=3, label=label)
            for k in MARK:
                if row.get(k) in ("", None):
                    continue
                ax.errorbar(float(row[RKEY[k]]), float(row[k]),
                            yerr=float(row[f"sigma_committee_{k}"] or 0), fmt=MARK[k], color=col,
                            mec="k", mew=0.5, ms=5, capsize=2, elinewidth=0.9, zorder=6)
        rp, rm = float(row["r_max"]), float(row["r_min"])
        x0 = rp if x0 is None else min(x0, rp)
        x1 = rm + 0.8 if x1 is None else max(x1, rm + 0.8)
    axs[0].set_xlim(a.r_lo, a.r_max)
    axs[1].set_xlim(x0, x1)
    axs[1].set_yscale("symlog", linthresh=a.linthresh)
    sel = (r >= x0) & (r <= x1)
    axs[1].set_ylim(-a.linthresh * 0.5, max(rows[(models[0][0], ion)]["g_max"] and float(rows[(models[0][0], ion)]["g_max"]), 1) * 1.3)
    for ax in axs:
        ax.set_xlabel(r"r ($\mathrm{\AA}$)"); ax.set_ylabel(f"g(r) ion-O ({ion})"); ax.grid(alpha=0.3)
        ax.axhline(0, color="0.5", ls="--", lw=0.7, zorder=1)
    axs[1].set_title("zoom: first-peak flank and minimum (symlog y)", fontsize=8)
    h = [plt.Line2D([], [], color=c, lw=1.5, label=m[0]) for m, c in zip(models, COLORS)]
    h += [plt.Rectangle((0, 0), 1, 1, color="0.6", alpha=0.3, label=r"committee $\pm$std (model)"),
          plt.Rectangle((0, 0), 1, 1, color="0.3", alpha=0.9, label=r"sampling $\pm$SE (jackknife)")]
    h += [plt.Line2D([], [], marker=m, ls="", mfc="0.7", mec="k", ms=5, label=rf"{TEX[k]} (error bar: committee $\sigma$)") for k, m in MARK.items()]
    axs[0].legend(handles=h, fontsize=6.5, frameon=False, loc="upper right")
    fig.suptitle(f"{ion}-O RDF, committee (Eq. 24) and sampling uncertainty", fontsize=9)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, metavar="LABEL=DIR")
    p.add_argument("--observables", required=True, help="csv from simple_observables.py")
    p.add_argument("--suffix", default="-reweight-rdf.npz")
    p.add_argument("--ions", nargs="*", default=None)
    p.add_argument("--r-lo", type=float, default=1.0)
    p.add_argument("--r-max", type=float, default=6.0)
    p.add_argument("--linthresh", type=float, default=1e-2)
    p.add_argument("--outdir", default="llpr-result/plots-rdf-observables-simple/eq24")
    p.add_argument("--formats", nargs="*", default=["png", "pdf"])
    a = p.parse_args()
    if not a.suffix.startswith(("-", "_")):
        a.suffix = "-" + a.suffix
    models = [m.split("=", 1) for m in a.model]
    rows = {(r["model"], r["ion"]): r for r in csv.DictReader(open(a.observables))}
    ions = a.ions or sorted({ion for (_, ion) in rows})
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    for ion in ions:
        fig = make_figure(ion, models, rows, a)
        for ext in a.formats:
            fig.savefig(outdir / f"{ion}_rdf_observables.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"-> {outdir / f'{ion}_rdf_observables.png'}")


if __name__ == "__main__":
    main()
