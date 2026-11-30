#!/usr/bin/env python3
"""
DES (reline = ChCl:urea, ethaline = ChCl:ethylene glycol; 8 water fractions; PET-SOL-S + D3 and PET-MAD-1.5-S + D3)
shear viscosities: check of the cepstral analysis of des_viscosities_cepstral.ipynb (N. Hooven; per-run hand-chosen
f*, AIC correction factor, filter width) and the same written rule as for the bulk solvents
(../solvents/cepstral_viscosity.py: f* = 1 THz, plateau start c* on the grid of AIC correction factors, systematic error =
half the eta range for c* <= c <= 10), 2026-11-30.

Input:  DATA/<model>/<system>/water_wt_<w>/stress_offdiag_clean.dat (5.5 ns, every 4 steps = 2 fs), copied with scp from
        /capstor/scratch/cscs/nhooven/des_eg_urea/des_viscosity_clean_stresses/
Checks: uniform step spacing; box volume constant over the series (segments listed if not)
Step 1: notebook settings parsed from des_viscosities_cepstral.ipynb, eta recomputed with them (reproduction)
Step 2: the solvent rule; eta(c) grid for every run
Output: cepstral_viscosity_des.csv, cepstral_viscosity_des_grid.csv (+ stdout)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
if not hasattr(np, "trapz"):          # sportran 1.0.0rc4 calls np.trapz, removed in NumPy 2
    np.trapz = np.trapezoid
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solvents"))
import cepstral_viscosity as cv  # noqa: E402  (load, rule, C, FSTAR_THZ, DT_FS)

DATA = Path("/scratch/fasching/pet-sol/des-stress")
NB = HERE / "des_viscosities_cepstral.ipynb"
OUT = HERE / "cepstral_viscosity_des.csv"
GRID = HERE / "cepstral_viscosity_des_grid.csv"


def notebook():
    nb = json.load(open(NB))
    cur, rows = None, {}
    for c in nb["cells"]:
        src = "".join(c["source"])
        m = re.search(r"""(?:STRESS_FILE|stress_file|FILE)\s*=\s*['"]([^'"]+)['"]""", src)
        if m:
            cur = m.group(1).lstrip("./")
            rows[cur] = {}
        if cur is None:
            continue
        for k, pat in (("W", r"PSD_FILTER_W\s*=\s*([\d.]+)"), ("fstar", r"(?:FSTAR_THZ|fstar_THz)\s*=\s*([\d.]+)"),
                       ("corr", r"aic_Kmin_corrfactor\s*=\s*([\d.]+)")):
            mm = re.search(pat, src)
            if mm:
                rows[cur][k] = float(mm.group(1))
        for o in c.get("outputs", []):
            t = "".join(o.get("text", []))
            mm = re.findall(r"kappa\* =\s+([\d.eE+-]+) \+/-\s+([\d.eE+-]+)", t)
            if mm:
                rows[cur]["eta_nb"], rows[cur]["err_nb"] = float(mm[-1][0]) * 1e3, float(mm[-1][1]) * 1e3
    return rows


def eta(d, fstar, corrs, W=None):
    import sportran as st
    kw = {} if W is None else dict(PSD_FILTER_W=W)
    j = st.StressCurrent(d[:, 2:5], UNITS="metal", DT_FS=cv.DT_FS, TEMPERATURE=d[:, 5].mean(), VOLUME=d[:, 6].mean(), **kw)
    jf = j.resample(fstar_THz=fstar, freq_units="thz")
    out = []
    for c in corrs:
        jf.cepstral_analysis(aic_Kmin_corrfactor=float(c))
        out.append(dict(c=c, P=int(jf.cepf.cutoffK) + 1, eta=float(jf.kappa) * 1e3, err=float(jf.kappa_std) * 1e3))
    return out


def main():
    nb = notebook()
    rows, grid = [], []
    for key, s in nb.items():
        path = DATA / key
        if not path.exists():
            print(f"{key}: missing", flush=True)
            continue
        model, system, wt = key.split("/")[:3]
        d = cv.load(path)
        v = np.round(d[:, 6], 1)
        ch = np.where(np.diff(v) != 0)[0]
        vseg = [(round(d[0, 1], 1), v[0])] + [(round(d[i + 1, 1], 1), v[i + 1]) for i in ch]
        r_nb = eta(d, s["fstar"], [s["corr"]], s.get("W"))[0]
        g = eta(d, cv.FSTAR_THZ, cv.C)
        for x in g:
            grid.append(dict(key=key, **x))
        try:
            rr = cv.rule(pd.DataFrame([dict(key=key, **x) for x in g]))
        except ValueError:                         # no plateau on the c grid: report, value from c = 1, flagged
            e_ = [x["eta"] for x in g if x["c"] <= cv.C_SYS_MAX]
            rr = dict(c_star=0, P_star=g[0]["P"], eta=g[0]["eta"], err_stat=g[0]["err"],
                      err_sys=(max(e_) - min(e_)) / 2, err=float(np.hypot(g[0]["err"], (max(e_) - min(e_)) / 2)),
                      eta_min=min(e_), eta_max=max(e_))
        rows.append(dict(model=model, system=system, water_wt=wt.replace("water_wt_", ""), t_ns=(d[-1, 1] - d[0, 1]) / 1000,
                         n_volumes=len(vseg), volumes=" | ".join(f"{t} ps: {vv}" for t, vv in vseg),
                         fstar_nb=s["fstar"], corr_nb=s["corr"], eta_nb=s.get("eta_nb"), err_nb=s.get("err_nb"),
                         eta_repro=r_nb["eta"], err_repro=r_nb["err"], **{f"rule_{k}": v_ for k, v_ in rr.items()}))
        r = rows[-1]
        print(f"{key}: {r['t_ns']:.2f} ns, {len(vseg)} volume(s) | notebook {r['eta_nb']:.3f}±{r['err_nb']:.3f} "
              f"repro {r['eta_repro']:.3f} | rule {rr['eta']:.3f}±{rr['err']:.3f} (c*={rr['c_star']}, "
              f"range {rr['eta_min']:.3f}-{rr['eta_max']:.3f})", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
        pd.DataFrame(grid).to_csv(GRID, index=False)
    print(f"wrote {OUT.name}, {GRID.name}")


if __name__ == "__main__":
    main()
