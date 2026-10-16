#!/usr/bin/env python3
"""
Bin-width / smoothing sensitivity of the first-shell observables (see run-sens-bins-smooth.sh).

For every setting folder llpr-result/sens/n<nbins>_s<smooth>/<model>/<Ion>-reweight-rdf.npz:
  raw RDF observables of the baseline g0 (llpr_observable_parity.observables, the MRT shell definition):
      g_max, g_min, r_max (sub-bin peak), r_infl, g_infl, dF = ln(g_max/g_min) (kT)
  committee sigma (std over the 64 members at the fixed baseline bins, llpr_pmf.observables_w) of W(r_max), W(r_min), dF
  roughness of g0 around the minimum: std of the second difference over +-0.4 A of r_min (noise proxy)
Writes <out>/sens_observables.csv and prints one table per ion (rows: setting, SOL and MAD side by side).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import llpr_pmf as P

OBS = ("g_max", "g_min", "r_peak", "r_infl", "g_infl")


def rows_for(folder, setting, model_tag, ion):
    f = folder / f"{ion}-reweight-rdf.npz"
    d = P.load(f)
    o = P.op.observables(d["r"], d["g0"])
    row = dict(setting=setting, model=model_tag, ion=ion, dr=float(d["r"][1] - d["r"][0]))
    if o is None:
        return row
    row.update({k: o[k] for k in OBS})
    row["dF_raw"] = float(np.log(o["g_max"] / o["g_min"])) if o["g_min"] > 0 else np.nan
    bins = P.shell_bins(d)
    base, mem = P.observables_w(d, bins)
    for k in P.KEYS:
        row[f"sigma_{k}"] = float(np.std(mem[k], ddof=1)) if np.isfinite(mem[k]).all() else np.nan
        row[f"base_{k}"] = float(base[k])
    r, g = d["r"], d["g0"]
    sel = np.abs(r - o["r_min"]) <= 0.4
    row["rough"] = float(np.std(np.diff(g[sel], 2))) if sel.sum() > 4 else np.nan
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sens", default="llpr-result/sens")
    p.add_argument("--ions", nargs="*", default=["Na", "Cl", "I", "Ca", "Dy", "Mg"])
    a = p.parse_args()
    sens = Path(a.sens)
    models = {"MAD": "PET-MAD-40nn", "SOL": "PET-SOL-S-nostress"}
    settings = sorted((d for d in sens.glob("n*_s*") if d.is_dir()),
                      key=lambda d: tuple(float(x[1:]) for x in d.name.split("_")))
    out = []
    for ion in a.ions:
        for d in settings:
            for tag, m in models.items():
                if (d / m / f"{ion}-reweight-rdf.npz").is_file():
                    out.append(rows_for(d / m, d.name, tag, ion))
    cols = ["ion", "model", "setting", "dr", *OBS, "dF_raw", *(f"base_{k}" for k in P.KEYS),
            *(f"sigma_{k}" for k in P.KEYS), "rough"]
    with open(sens / "sens_observables.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    for ion in a.ions:
        print(f"\n== {ion}   (g_max, g_min, r_peak, dF=ln(gmax/gmin) [kT], sigma(dF) [kT], roughness) ==")
        print(f"{'setting':>12s} {'mod':>3s} {'g_max':>7s} {'g_min':>7s} {'r_pk':>6s} {'dF':>6s} {'s_dF':>6s} {'rough':>8s}")
        for r in (x for x in out if x["ion"] == ion):
            f = lambda k, w=7, n=3: f"{r.get(k, np.nan):{w}.{n}f}"
            print(f"{r['setting']:>12s} {r['model']:>3s} {f('g_max')} {f('g_min')} {f('r_peak', 6)} "
                  f"{f('dF_raw', 6)} {f('sigma_dF', 6)} {f('rough', 8, 4)}")


if __name__ == "__main__":
    main()
