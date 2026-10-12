#!/usr/bin/env python3
"""
g_max, g_min and g(r_infl) of the ion-O RDF with their uncertainties, from the files of
rdf_cov_reweight.py written with --n-blocks (llpr-result/simple/<model>/<Ion>-reweight-rdf.npz).

Per model and ion (detection of rdf_shell.py, the same definitions as the MRT shell cutoff):
    g_max    raw g at the first peak                 (r_max)
    g_min    raw g at the first minimum after it     (r_min)
    g_infl   Gaussian-smoothed (0.08 A) g at the first inflection point after the peak,
             i.e. the MRT shell cutoff               (r_infl)
and two uncertainties of each:
    sigma_committee   model uncertainty: std (ddof=1) over the committee members of g read at the
                      FIXED bins of the baseline (peak bin, minimum bin, smoothed g at r_infl), Eq. 24
    se_sampling       sampling uncertainty of the baseline value: leave-one-block-out jackknife
                      over the B contiguous blocks (llpr_block_uq.jackknife)
    se_sigma          jackknife se of sigma_committee itself (how well the committee spread is
                      determined by the sampling)

    python simple_observables.py --model PET-MAD-1.5=llpr-result/simple/PET-MAD-40nn \\
        --model PET-SOL=llpr-result/simple/PET-SOL-S-nostress --out llpr-result/simple/observables_eq24.csv
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np

import llpr_block_uq as bq
from rdf_shell import first_shell_points, _smooth_rdf

KEYS = ("g_max", "g_min", "g_infl")


def bundle(r, g0, G):
    """values and fixed-bin committee sigmas for one set of curves (dict; missing if undefined)."""
    out = {}
    p = first_shell_points(r, g0, mode="gmin")
    if p:
        jp = int(np.argmin(np.abs(r - p["r_max"])))
        jm = int(np.argmin(np.abs(r - p["r_den"])))
        out.update(r_max=float(p["r_max"]), g_max=float(g0[jp]), sigma_g_max=float(G[:, jp].std(ddof=1)),
                   r_min=float(p["r_den"]), g_min=float(g0[jm]), sigma_g_min=float(G[:, jm].std(ddof=1)))
    q = first_shell_points(r, g0, mode="ginfl")
    if q:
        gi = np.array([np.interp(q["r_den"], r, _smooth_rdf(r, g, 0.08)) for g in G])
        out.update(r_infl=float(q["r_den"]), g_infl=float(q["g_den"]), sigma_g_infl=float(gi.std(ddof=1)))
    return out


def fmt(v, spec=".4g"):
    return "" if v is None else format(v, spec)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, metavar="LABEL=DIR",
                   help="model label and the folder with <Ion><suffix> files; repeat for several models")
    p.add_argument("--suffix", default="-reweight-rdf.npz")
    p.add_argument("--mode", default="linear", choices=["linear", "exact", "cumulant1", "cumulant2"],
                   help="estimator used to rebuild the curves from the block sums (default linear = Eq. 24)")
    p.add_argument("--ions", nargs="*", default=None)
    p.add_argument("--out", required=True, help="csv path")
    a = p.parse_args()
    if not a.suffix.startswith(("-", "_")):
        a.suffix = "-" + a.suffix
    cols = ["model", "ion", "n_blocks"]
    for k in KEYS:
        rk = {"g_max": "r_max", "g_min": "r_min", "g_infl": "r_infl"}[k]
        cols += [rk, k, f"se_sampling_{k}", f"sigma_committee_{k}", f"se_sigma_{k}"]
    rows = []
    print(f"{'model':12s} {'ion':3s} | {'g_max':>8s} {'+-samp':>8s} {'sig_comm':>8s} | {'g_min':>9s} {'+-samp':>8s} {'sig_comm':>8s} | "
          f"{'g_infl':>8s} {'+-samp':>8s} {'sig_comm':>8s} | r_max r_min r_infl")
    for spec in a.model:
        label, d = spec.split("=", 1)
        files = sorted(glob.glob(f"{d}/*{a.suffix}"))
        for f in files:
            ion = os.path.basename(f)[: -len(a.suffix)]
            if a.ions and ion not in a.ions:
                continue
            data = bq.load(f)
            full, se = bq.jackknife(data, bundle, a.mode)
            row = {"model": label, "ion": ion, "n_blocks": len(data["block_n"])}
            for k in KEYS:
                rk = {"g_max": "r_max", "g_min": "r_min", "g_infl": "r_infl"}[k]
                row.update({rk: full.get(rk), k: full.get(k), f"se_sampling_{k}": se.get(k),
                            f"sigma_committee_{k}": full.get(f"sigma_{k}"), f"se_sigma_{k}": se.get(f"sigma_{k}")})
            rows.append(row)
            g = lambda k, s: fmt(row[k], s)
            print(f"{label:12s} {ion:3s} | {g('g_max','.4f'):>8s} {g('se_sampling_g_max','.1e'):>8s} {g('sigma_committee_g_max','.1e'):>8s} | "
                  f"{g('g_min','.5f'):>9s} {g('se_sampling_g_min','.1e'):>8s} {g('sigma_committee_g_min','.1e'):>8s} | "
                  f"{g('g_infl','.4f'):>8s} {g('se_sampling_g_infl','.1e'):>8s} {g('sigma_committee_g_infl','.1e'):>8s} | "
                  f"{g('r_max','.2f')} {g('r_min','.2f')} {g('r_infl','.2f')}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(fmt(r[c], ".8g") if not isinstance(r[c], (str, int)) else str(r[c]) for c in cols) + "\n")
    print(f"\n-> {out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
