#!/usr/bin/env python3
"""
Shear viscosities of the 22 bulk-solvent NVT runs by cepstral analysis (SporTran) of the off-diagonal stress, with one
written rule for the number of cepstral coefficients (2026-11-30; replaces the per-system hand-chosen settings of
../bulk_solvent_properties/cepstral_viscosities.ipynb, now in deprecated/).

Input:  STRESS_DIR/stress_offdiag_clean_5ns_<key>.dat -- step, time_ps, pxy, pxz, pyz (bar), T (K), V (A^3) every 4 steps
        (2 fs), 5 ns (steps 0-10 000 000); copied with scp from CSCS:
          /capstor/scratch/cscs/nhooven/viscosity_diffusivity_nvt/finished_5ns/<solvent>_bulk/stress_offdiag_clean_5ns.dat
              (PET-SOL-S + D3, PET-SOL-S [oxidane_nond3], PET-MAD-1.5-S [oxidane_pet-mad])
          /capstor/scratch/cscs/nhooven/pet-mad-d3-comparisons/viscosity_diffusivity_nvt/finished_5ns/
              <solvent>-pet-mad-d3_bulk/stress_offdiag_clean_5ns.dat   (PET-MAD-1.5-S + D3)
        With the notebook's per-system settings these files reproduce the notebook viscosities exactly (21/22); the
        notebook value of chloroform with PET-MAD-1.5-S + D3 came from 445 ps of an earlier, unfinished run.
Volume: the NVT box must be constant over the analysed series (checked). For methanol, ethanol, ethyl methyl carbonate
        and hexane (PET-SOL-S + D3) the stress files switch to another volume at 2550 ps (the continuation of these
        runs was made at a density 1-4 % off the NPT density; the first 2.55 ns are at the NPT density): only
        t < 2550 ps is used (TRUNCATE_PS). The positions of these runs have the same problem (nvt_diffusion_cscs.py).
Rule:   Green-Kubo, eta = V/(2 kB T) S(0); the log-PSD of the three components is resampled to f* = 1 THz for every
        system; the number of cepstral coefficients is P* = c x P*_AIC on the grid C = 1, 2, 3, 4, 5, 6, 8, 10, 15, 20.
        Plateau start c* = smallest grid c whose eta agrees with the next two grid points within the larger of the two
        statistical errors. eta = eta(c*); statistical error = SporTran error at c*; systematic error = half the range
        of eta over c* <= c <= 10 (covers the drift of eta with P* where there is one); reported error = both in
        quadrature.
Output: cepstral_viscosity_grid.csv (eta, error, P* for every system and c), cepstral_viscosity.csv (final values);
        --write-props writes eta and its error into "Simulated Solvent Properties.csv" (Simulated viscosity, Viscosity
        uncertainty; rounded to 3 decimals). Run in highconc-env.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
if not hasattr(np, "trapz"):          # sportran 1.0.0rc4 calls np.trapz, removed in NumPy 2
    np.trapz = np.trapezoid
import pandas as pd

HERE = Path(__file__).resolve().parent
STRESS_DIR = Path("/scratch/fasching/pet-sol/solvent-stress")
PROPS = HERE / "Simulated Solvent Properties.csv"
GRID = HERE / "cepstral_viscosity_grid.csv"
OUT = HERE / "cepstral_viscosity.csv"
DT_FS = 2.0
FSTAR_THZ = 1.0
C = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20)
C_SYS_MAX = 10
TRUNCATE_PS = {"methanol": 2550.0, "ethanol": 2550.0, "ethyl-methyl-carbonate": 2550.0, "hexane": 2550.0}
# stress-file key -> (Solvent, Model) as in "Simulated Solvent Properties.csv"
SYSTEMS = {
    "oxidane": ("Water", "pet-sol-d3"), "oxidane_nond3": ("Water", "pet-sol"), "oxidane_pet-mad": ("Water", "pet-mad"),
    "oxidane_pet_mad_d3": ("Water", "pet-mad-d3"), "methanol": ("Methanol", "pet-sol-d3"),
    "ethanol": ("Ethanol", "pet-sol-d3"), "propan-2-ol": ("Propan-2-ol", "pet-sol-d3"),
    "acetic-acid": ("Acetic acid", "pet-sol-d3"), "acetic_acid_pet_mad_d3": ("Acetic acid", "pet-mad-d3"),
    "N,N-dimethylformamide": ("N,N-dimethylformamide", "pet-sol-d3"),
    "methylsulfinylmethane": ("Dimethyl sulfoxide", "pet-sol-d3"), "oxolane": ("Tetrahydrofuran", "pet-sol-d3"),
    "ethoxyethane": ("Diethyl ether", "pet-sol-d3"), "1,3-dioxolan-2-one": ("Ethylene carbonate", "pet-sol-d3"),
    "ethyl-methyl-carbonate": ("Ethyl methyl carbonate", "pet-sol-d3"), "benzene": ("Benzene", "pet-sol-d3"),
    "benzene_pet_mad_d3": ("Benzene", "pet-mad-d3"), "toluene": ("Toluene", "pet-sol-d3"),
    "hexane": ("Hexane", "pet-sol-d3"), "chloroform": ("Chloroform", "pet-sol-d3"),
    "chloroform_pet_mad_d3": ("Chloroform", "pet-mad-d3"), "tetrachloromethane": ("Tetrachloromethane", "pet-sol-d3"),
}


def load(path):
    with open(path) as f:
        first = f.readline()
    d = np.loadtxt(path, comments="#", skiprows=0 if first[:1].isdigit() or first[:1] == "-" else 1)
    steps = d[:, 0].astype(np.int64)
    if not np.all(np.diff(steps) == steps[1] - steps[0]):
        raise ValueError(f"{path}: non-uniform step spacing")
    return d


def grid(key):
    import sportran as st
    d = load(STRESS_DIR / f"stress_offdiag_clean_5ns_{key}.dat")
    if key in TRUNCATE_PS:
        d = d[d[:, 1] < TRUNCATE_PS[key]]
    if np.ptp(d[:, 6]) > 1e-6 * d[0, 6]:
        raise ValueError(f"{key}: box volume not constant over the analysed series ({d[:, 6].min():.1f}-{d[:, 6].max():.1f} A^3)")
    j = st.StressCurrent(d[:, 2:5], UNITS="metal", DT_FS=DT_FS, TEMPERATURE=d[:, 5].mean(), VOLUME=d[:, 6].mean())
    jf = j.resample(fstar_THz=FSTAR_THZ, freq_units="thz")
    rows = []
    for c in C:
        jf.cepstral_analysis(aic_Kmin_corrfactor=float(c))
        P = int(jf.cepf.cutoffK) + 1                 # full precision (the printed log has 6 decimals in Pa s)
        k, dk = float(jf.kappa), float(jf.kappa_std)
        rows.append(dict(key=key, n_samples=len(d), t_ns=(d[-1, 0] - d[0, 0]) * 0.5e-6 + DT_FS * 1e-6, T_K=d[:, 5].mean(),
                         c=c, P=P, eta=k * 1e3, err=dk * 1e3))
    return rows


def rule(g):
    g = g.sort_values("c").reset_index(drop=True)
    e, s = g.eta.to_numpy(), g.err.to_numpy()
    i = next((i for i in range(len(g) - 2) if all(abs(e[j] - e[i]) <= max(s[i], s[j]) for j in (i + 1, i + 2))), None)
    if i is None:
        raise ValueError(f"{g.key[0]}: no plateau on the c grid")
    w = g[(g.c >= g.c[i]) & (g.c <= C_SYS_MAX)].eta
    sys_ = (w.max() - w.min()) / 2
    return dict(c_star=int(g.c[i]), P_star=int(g.P[i]), eta=e[i], err_stat=s[i], err_sys=sys_,
                err=float(np.hypot(s[i], sys_)), eta_min=w.min(), eta_max=w.max())


def write_props(t):
    with open(PROPS, newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0])
    new = {(r.solvent, r.model): r for r in t.itertuples()}
    for r in rows:
        v = new.get((r["Solvent"], r["Model"]))
        if v is not None:
            r["Simulated viscosity"], r["Viscosity uncertainty"] = f"{v.eta:.3f}", f"{v.err:.3f}"
    with open(PROPS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote viscosities of {len(new)} systems into {PROPS.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recompute", action="store_true", help="recompute the c grid even if cepstral_viscosity_grid.csv exists")
    ap.add_argument("--write-props", action="store_true", help='write the values into "Simulated Solvent Properties.csv"')
    args = ap.parse_args()
    if GRID.exists() and not args.recompute:
        g = pd.read_csv(GRID)
    else:
        g = pd.DataFrame([r for key in SYSTEMS for r in grid(key)])
        g.to_csv(GRID, index=False)
    rows = []
    for key, (solv, model) in SYSTEMS.items():
        x = g[g.key == key]
        rows.append(dict(key=key, solvent=solv, model=model, n_samples=int(x.n_samples.iloc[0]),
                         t_ns=float(x.t_ns.iloc[0]), T_K=float(x.T_K.iloc[0]), fstar_THz=FSTAR_THZ, **rule(x)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(t[["solvent", "model", "t_ns", "c_star", "P_star", "eta", "err_stat", "err_sys", "err", "eta_min", "eta_max"]]
          .round(3).to_string(index=False))
    print(f"wrote {OUT.name}, {GRID.name}")
    if args.write_props:
        write_props(t)


if __name__ == "__main__":
    main()
