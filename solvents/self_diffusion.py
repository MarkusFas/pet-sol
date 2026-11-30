#!/usr/bin/env python3
"""
Molecular self-diffusion coefficients of the bulk solvents from the NPT production trajectories (330 K, 1 bar) of
"Simulated Solvent Properties.csv" (column Run -> <Run>/npt_production_clean_box_nostress.xyz, or
npt_production_clean_box.xyz in the PET-MAD-D3 runs; extxyz, wrapped positions, cubic box, one frame per 0.05 ps,
2.5 ns; 7 ns for PET-MAD-D3 benzene and chloroform). Run in highconc-env.

  molecules   first frame: heavy atoms bonded by ASE natural cutoffs x BOND_MULT, each H attached to its nearest heavy
              atom (robust to a stretched O-H in a strong H-bond); all molecules must share one formula (checked);
              topology kept fixed (a later proton transfer only shifts one H's mass between two molecules)
  unwrapping  every STRIDE-th frame; displacements between kept frames by the minimum image in the box of the
              later frame, accumulated ("toroidal-view-preserving" unwrapping for NPT, von Buelow, Bullerjahn & Hummer,
              J. Chem. Phys. 153, 021101 (2020)); the kept-frame spacing (STRIDE x 0.05 ps) keeps atomic displacements
              far below L/2
  MSD         of the molecular centres of mass (atomic masses), relative to the centre of mass of the whole system
              (removes the barostat/thermostat drift), averaged over molecules and all time origins (FFT)
  D_PBC       slope/6 of a linear fit of MSD(t) for t in FIT_PS; alpha = slope of log MSD vs log t in the same window
              (1 = diffusive)
  error       block uncertainty: the trajectory is split into N_BLOCKS contiguous blocks, D fitted per block over
              BLOCK_FIT_PS, error = std(blocks) / sqrt(N_BLOCKS)
  D_YH        D_PBC + xi kB T / (6 pi eta L) (Yeh & Hummer, J. Phys. Chem. B 108, 15873 (2004)), xi = 2.837297,
              T = 330 K, L = mean box length, eta = the model's own simulated viscosity from the CSV (same model and
              conditions; the hydrodynamic correction belongs to the simulated fluid); D_YH_expeta uses the
              experimental viscosity at 330 K (exp330K/exp_330K.csv) instead, for comparison
Units: D in 1e-9 m^2/s (= 100 A^2/ns).
Output: self_diffusion.csv (one row per run) and self_diffusion_msd.npz (mean MSD curves).
Usage: python self_diffusion.py [--workers 6] [--stride 5]
"""
import argparse
import csv
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers
from ase.neighborlist import natural_cutoffs, neighbor_list
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
CSV = HERE / "Simulated Solvent Properties.csv"
EXP330 = HERE / "exp330K" / "exp_330K.csv"
TRJ = ("npt_production_clean_box_nostress.xyz", "npt_production_clean_box.xyz")
# run dirs with the trajectories, outside the repo since 2026-11-30 (<RUN_ROOT>/<Run>/<TRJ>); the small per-run
# npz files (density_reweight.npz, npt_energies_llpr.npz) stay in <repo>/solvents/<Run>/
RUN_ROOT = Path(os.environ.get("PETSOL_SOLVENT_RUNS", "/home/fasching/PET-SOL/solvents"))
DT_FRAME_PS = 0.05
BOND_MULT = 1.15
FIT_PS = (50.0, 500.0)                     # alpha >= 0.95 except propan-2-ol (0.88); D within ~5% for 20-1000 ps windows
N_BLOCKS = 5
BLOCK_FIT_PS = (20.0, 200.0)
T_K = 330.0
KB = 1.380649e-23
XI = 2.837297


def read_frames(path, stride):
    """Positions (n_kept, n_atoms, 3), box lengths (n_kept,), symbols, from a cubic-box extxyz, every stride-th frame."""
    pos, box, sym = [], [], None
    with open(path) as f:
        k = 0
        while True:
            line = f.readline()
            if not line:
                break
            n = int(line)
            head = f.readline()
            if k % stride == 0:
                L = float(head.split('Lattice="')[1].split()[0])
                rows = [f.readline().split() for _ in range(n)]
                if sym is None:
                    sym = [r[0] for r in rows]
                pos.append(np.array([r[1:4] for r in rows], dtype=float))
                box.append(L)
            else:
                for _ in range(n):
                    f.readline()
            k += 1
    return np.array(pos), np.array(box), sym


def molecules(sym, x0, L0):
    a = Atoms(sym, positions=x0, cell=[L0] * 3, pbc=True)
    isH = np.array([s == "H" for s in sym])
    i, j = neighbor_list("ij", a, [c * BOND_MULT for c in natural_cutoffs(a)])
    keep = ~isH[i] & ~isH[j]                                   # heavy-heavy bonds
    i, j = list(i[keep]), list(j[keep])
    if isH.any():
        heavy = np.where(~isH)[0]
        if len(heavy):
            for h in np.where(isH)[0]:                         # H -> nearest heavy atom (minimum image)
                d = x0[heavy] - x0[h]
                d -= L0 * np.round(d / L0)
                i.append(h)
                j.append(heavy[np.argmin((d ** 2).sum(1))])
        else:                                                  # no heavy atoms (not used here)
            raise ValueError("H-only system")
    n, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(len(a),) * 2), directed=False)
    formulas = {Atoms([sym[k] for k in np.where(lab == m)[0]]).get_chemical_formula() for m in range(n)}
    if len(formulas) != 1:
        raise ValueError(f"molecules differ: {sorted(formulas)}")
    return lab, n, formulas.pop()


def unwrap(pos, box):
    d = np.diff(pos, axis=0)
    Lnext = box[1:, None, None]
    d -= Lnext * np.round(d / Lnext)
    return np.concatenate([pos[:1], pos[:1] + np.cumsum(d, axis=0)])


def msd_fft(x):
    """x: (T, N, 3) -> MSD(lag) averaged over N and all origins, lags 0..T-1."""
    T = len(x)
    out = np.zeros(T)
    for dim in range(3):
        r = x[:, :, dim]
        f = np.fft.rfft(r, n=2 * T, axis=0)
        ac = np.fft.irfft(f * np.conj(f), axis=0)[:T] / (T - np.arange(T))[:, None]
        sq = r ** 2
        s = 2 * sq.sum(0)
        cum = np.empty((T, r.shape[1]))
        for m in range(T):                       # sum_{t} r(t)^2 + r(t+m)^2 over valid origins
            cum[m] = s
            s = s - sq[m] - sq[T - 1 - m]
        out += (cum / (T - np.arange(T))[:, None] - 2 * ac).mean(1)
    return out


def fit_D(t, msd, win):
    m = (t >= win[0]) & (t <= win[1])
    slope = np.polyfit(t[m], msd[m], 1)[0]
    alpha = np.polyfit(np.log(t[m]), np.log(msd[m]), 1)[0]
    return slope / 6 * 1e-20 / 1e-12 / 1e-9, alpha          # A^2/ps -> 1e-9 m^2/s


def analyse(job):
    run, stride = job
    path = next(RUN_ROOT / run / n for n in TRJ if (RUN_ROOT / run / n).exists())
    pos, box, sym = read_frames(path, stride)
    lab, nmol, formula = molecules(sym, pos[0], box[0])
    xu = unwrap(pos, box)
    m = np.array([atomic_masses[atomic_numbers[s]] for s in sym])
    M = np.bincount(lab, weights=m)
    com = np.zeros((len(xu), nmol, 3))
    for d in range(3):
        com[:, :, d] = np.stack([np.bincount(lab, weights=m * xu[t, :, d]) for t in range(len(xu))]) / M
    com -= ((com * M[None, :, None]).sum(1) / M.sum())[:, None, :]
    dt = stride * DT_FRAME_PS
    t = np.arange(len(com)) * dt
    msd = msd_fft(com)
    D, alpha = fit_D(t[1:], msd[1:], FIT_PS)
    nb = len(com) // N_BLOCKS
    Db = [fit_D(t[1:nb], msd_fft(com[b * nb:(b + 1) * nb])[1:], BLOCK_FIT_PS)[0] for b in range(N_BLOCKS)]
    return dict(run=run, formula=formula, n_mol=nmol, n_frames=len(com), t_ps=round(t[-1], 2),
                L_mean_A=box.mean(), D_PBC=D, D_PBC_err=np.std(Db, ddof=1) / math.sqrt(N_BLOCKS),
                D_blocks=" ".join(f"{v:.3f}" for v in Db), alpha=alpha), (t, msd)


def yh(L_A, eta_mPas):
    return XI * KB * T_K / (6 * math.pi * eta_mPas * 1e-3 * L_A * 1e-10) / 1e-9


def update_eta():
    """Recompute eta_sim_mPas and D_YH = D_PBC + yh(L, eta) of self_diffusion.csv for changed simulated viscosities in
    CSV (cepstral_viscosity.py), keeping the MSD results (D_PBC, L_mean_A) unchanged."""
    with open(CSV, newline="") as f:
        eta = {(r["Solvent"], r["Model"]): float(r["Simulated viscosity"]) for r in csv.DictReader(f)
               if r["Simulated viscosity"].strip()}
    path = HERE / "self_diffusion.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
        keys = list(rows[0])
    for r in rows:
        e = eta[(r["solvent"], r["model"])]
        old = r["D_YH"]
        r["eta_sim_mPas"] = f"{e:.4g}"
        r["D_YH"] = f"{float(r['D_PBC']) + yh(float(r['L_mean_A']), e):.4g}"
        print(f"{r['solvent']:24s} {r['model']:11s} eta {e:.3f}  D_YH {old} -> {r['D_YH']}")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stride", type=int, default=5, help="keep every n-th frame (0.05 ps each)")
    ap.add_argument("--eta-only", action="store_true",
                    help="no MSD: only update eta_sim_mPas and D_YH of self_diffusion.csv from the viscosities in CSV")
    args = ap.parse_args()
    if args.eta_only:
        update_eta()
        return
    with open(CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["Run"].strip()]
    with open(EXP330, newline="") as f:
        eta330 = {r["Solvent"]: float(r["Experimental viscosity"]) for r in csv.DictReader(f) if r["Experimental viscosity"]}
    jobs = [(r["Run"].strip(), args.stride) for r in rows]
    with ProcessPoolExecutor(args.workers) as ex:
        res = dict(zip([j[0] for j in jobs], ex.map(analyse, jobs)))
    out, curves = [], {}
    for r in rows:
        d, (t, msd) = res[r["Run"].strip()]
        eta = float(r["Simulated viscosity"]) if r["Simulated viscosity"].strip() else math.nan
        e330 = eta330.get(r["Solvent"], math.nan)
        out.append(dict(solvent=r["Solvent"], model=r["Model"], **d,
                        eta_sim_mPas=eta, D_YH=d["D_PBC"] + yh(d["L_mean_A"], eta),
                        eta_exp330_mPas=e330, D_YH_expeta=d["D_PBC"] + yh(d["L_mean_A"], e330)))
        curves[f"{r['Solvent']}|{r['Model']}"] = np.stack([t, msd])
    keys = list(out[0])
    with open(HERE / "self_diffusion.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for o in out:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in o.items()})
    np.savez(HERE / "self_diffusion_msd.npz", **curves)
    for o in out:
        print(f"{o['solvent']:24s} {o['model']:11s} {o['formula']:8s} N={o['n_mol']:4d} "
              f"D_PBC {o['D_PBC']:.3f} ± {o['D_PBC_err']:.3f}  alpha {o['alpha']:.2f}  D_YH {o['D_YH']:.3f}  "
              f"(exp-eta {o['D_YH_expeta']:.3f})")


if __name__ == "__main__":
    main()
