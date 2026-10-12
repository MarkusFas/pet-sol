#!/usr/bin/env python3
"""
g_max, g_min and g(r_infl) of the ion-O RDF per ion, for PET-MAD and PET-SOL,
with the PET-MAD LLPR committee spread of each. Peak/inflection detection is
the one used for the MRT shell cutoff (mrt-scan-inflection.py: Gaussian
smoothing sigma=0.08 A, find_peaks, first d2g/dr2 sign change after the peak).

    g_max   raw g at the smoothed-curve first peak
    g_min   raw g at the first local minimum after that peak (as in the parity plot)
    g_infl  smoothed g at the inflection point (the MRT cutoff radius r_infl)

Input: <dir>/<Ion><suffix> npz from reweight.py (rdf_mean, rdf_reweighted).
Output: <outdir>/llpr_shell_observables.csv ("None" where undetermined)
"""
import argparse
from pathlib import Path

import numpy as np

from llpr_observable_parity import observables


def committee(r, members):
    obs = [o for o in (observables(r, row) for row in members) if o]
    if len(obs) < 3:
        return None, len(obs)
    return {k: float(np.std([o[k] for o in obs], ddof=1)) for k in obs[0]}, len(obs)


def f(v):
    return "None" if v is None else f"{v:.6g}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir-mad", default="llpr-result/PET-MAD-40nn")
    p.add_argument("--dir-sol", default="llpr-result/PET-SOL-S-nostress")
    p.add_argument("--suffix", default="-reweight-rdf.npz")
    p.add_argument("--outdir", default="llpr-result/plots-eq24")
    a = p.parse_args()
    keys = ["g_max", "g_min", "g_infl", "r_infl"]
    cols = (["ion"] + [f"{k}_{m}" for m in ("mad", "sol") for k in keys]
            + [f"sigma_{k}" for k in keys] + ["max_over_min_mad", "max_over_min_sol",
               "max_over_infl_mad", "max_over_infl_sol", "n_members_ok"])
    rows = []
    for f_mad in sorted(Path(a.dir_mad).glob(f"*{a.suffix}")):
        ion = f_mad.name[: -len(a.suffix)]
        f_sol = Path(a.dir_sol) / f_mad.name
        if not f_sol.is_file():
            continue
        dm, ds = np.load(f_mad), np.load(f_sol)
        om = observables(dm["r"], dm["rdf_mean"])
        os_ = observables(ds["r"], ds["rdf_mean"])
        sig, n_ok = committee(dm["r"], dm["rdf_reweighted"])
        if om is None or os_ is None:
            print(f"[{ion}] observables None (MAD={om is None}, SOL={os_ is None})")
            continue
        rt = lambda o, d: o["g_max"] / o[d] if o[d] > 0 else None
        rows.append([ion] + [f(om[k]) for k in keys] + [f(os_[k]) for k in keys]
                    + [f(sig[k]) if sig else "None" for k in keys]
                    + [f(rt(om, "g_min")), f(rt(os_, "g_min")),
                       f(rt(om, "g_infl")), f(rt(os_, "g_infl")), str(n_ok)])
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    with open(out / "llpr_shell_observables.csv", "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(r) + "\n")
    print(f"{'ion':3s} | g_max MAD/SOL (sig) | g_min MAD/SOL (sig) | g_infl MAD/SOL (sig) | r_infl MAD/SOL | max/min SOL  max/infl MAD/SOL")
    for r in rows:
        d = dict(zip(cols, r))
        print(f"{d['ion']:3s} | {d['g_max_mad']:>7s}/{d['g_max_sol']:>7s} ({d['sigma_g_max']:>6s}) | "
              f"{d['g_min_mad']:>8s}/{d['g_min_sol']:>8s} ({d['sigma_g_min']:>7s}) | "
              f"{d['g_infl_mad']:>7s}/{d['g_infl_sol']:>7s} ({d['sigma_g_infl']:>7s}) | "
              f"{d['r_infl_mad']:>6s}/{d['r_infl_sol']:>6s} | {d['max_over_min_sol']:>8s}  "
              f"{d['max_over_infl_mad']:>7s}/{d['max_over_infl_sol']:>7s}")
    print(f"-> {out/'llpr_shell_observables.csv'}")


if __name__ == "__main__":
    main()
