#!/usr/bin/env python3
"""
Self-diffusion coefficients of the PET-SOL-S (+ D3) bulk solvents (and PET-MAD-1.5-S water) from their 5 ns NVT
viscosity runs, run on CSCS next to the trajectories (2026-11-30). Until then these D came from the NPT density runs
(self_diffusion.py); only PET-MAD-1.5-S + D3 used its NVT runs (self_diffusion_nvt.py).

Same analysis as for PET-MAD-1.5-S + D3: self_diffusion_nvt.analyse() unchanged (keep-last cleaning of restart overlaps,
uniform timeline over exactly 10 000 000 steps = 5 ns, seam check, molecular COM MSD with self_diffusion.py, fit
50-500 ps, 5 blocks fitted 20-200 ps). This script only provides what analyse() expects:
  WORK/PET-SOL-S-D3/<solvent>_bulk/nvt_production.xyz  -> symlink to the trajectory in SRC/<solvent>_bulk/
        nvt_production_clean_5ns.xyz (cleaned by N. Hooven, extxyz) where present, else the raw nvt_production.xyz
        (benzene, diethyl ether); benzene's run continues to step 10 100 000 -> max_step 10 000 000; gaps in the timeline
        (benzene: ~1000 missing frames) and position seams are cuts of the MSD (allow_gaps=True)
  BOX   (xlo, xhi) of the constant cubic NVT box from SRC/<solvent>_bulk/deformed_to_target_density.data
Run in WORK, which must also hold self_diffusion.py and self_diffusion_nvt.py:
  python nvt_diffusion_cscs.py --workers 18 [--keep-clean]
Locally: python nvt_diffusion_cscs.py --merge (after copying nvt_diffusion_cscs.csv here), then
        python self_diffusion_nvt.py --eta-only.
Output: WORK/nvt_diffusion_cscs.csv (same columns as self_diffusion_nvt.csv without the viscosity columns, + solvent,
model); the copies WORK/.../nvt_production_clean.xyz written by analyse() are deleted unless --keep-clean.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import self_diffusion_nvt as sdn  # noqa: E402

sdn.RUN_ROOT = HERE   # on CSCS the symlinked run dirs live next to this script

SRC = Path("/capstor/scratch/cscs/nhooven/viscosity_diffusivity_nvt/finished_5ns")
# source dir -> (Solvent, Model) as in "Simulated Solvent Properties.csv"
RUNS = {
    "oxidane_bulk": ("Water", "pet-sol-d3"), "oxidane_nond3_bulk": ("Water", "pet-sol"),
    "oxidane_pet-mad_bulk": ("Water", "pet-mad"), "methanol_bulk": ("Methanol", "pet-sol-d3"),
    "ethanol_bulk": ("Ethanol", "pet-sol-d3"), "propan-2-ol_bulk": ("Propan-2-ol", "pet-sol-d3"),
    "acetic-acid_bulk": ("Acetic acid", "pet-sol-d3"), "N,N-dimethylformamide_bulk": ("N,N-dimethylformamide", "pet-sol-d3"),
    "methylsulfinylmethane_bulk": ("Dimethyl sulfoxide", "pet-sol-d3"), "oxolane_bulk": ("Tetrahydrofuran", "pet-sol-d3"),
    "ethoxyethane_bulk": ("Diethyl ether", "pet-sol-d3"), "1,3-dioxolan-2-one_bulk": ("Ethylene carbonate", "pet-sol-d3"),
    "ethyl-methyl-carbonate_bulk": ("Ethyl methyl carbonate", "pet-sol-d3"), "benzene_bulk": ("Benzene", "pet-sol-d3"),
    "toluene_bulk": ("Toluene", "pet-sol-d3"), "hexane_bulk": ("Hexane", "pet-sol-d3"),
    "chloroform_bulk": ("Chloroform", "pet-sol-d3"), "tetrachloromethane_bulk": ("Tetrachloromethane", "pet-sol-d3"),
}
MAX_STEP = 10_000_000
# continuation at another box volume from 2550 ps on (stress files: V changes; positions: 16-18 A seams at step
# 5 099 900 / 5 100 000); only the first 2.55 ns, at the NPT density, are used (as in cepstral_viscosity.py)
MAX_STEP_RUN = {"methanol_bulk": 5_099_900, "ethanol_bulk": 5_099_900, "ethyl-methyl-carbonate_bulk": 5_099_900,
                "hexane_bulk": 5_099_900}
KEYS = ["solvent", "model", "run", "formula", "n_mol", "n_frames", "t_ps", "L_A", "n_superseded", "n_junctions",
        "n_seams", "D_PBC", "D_PBC_err", "D_blocks", "alpha", "source", "D_pieces"]


def box(d):
    for line in open(SRC / d / "deformed_to_target_density.data"):
        if line.rstrip().endswith("xlo xhi"):
            lo, hi = line.split()[:2]
            return lo, hi
    raise ValueError(f"no xlo xhi in {d}")


def setup(d):
    src = SRC / d / "nvt_production_clean_5ns.xyz"
    if not src.exists():
        src = SRC / d / "nvt_production.xyz"
    run = f"PET-SOL-S-D3/{d}"
    (HERE / run).mkdir(parents=True, exist_ok=True)
    link = HERE / run / "nvt_production.xyz"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(src)
    return run, src


def job(args):
    d, keep = args
    run, src = setup(d)
    sdn.BOX[run] = box(d)
    print(f"{run}: source {src}, box {sdn.BOX[run]}", flush=True)
    try:
        res = sdn.analyse(run, False, "nvt_production.xyz", None, MAX_STEP_RUN.get(d, MAX_STEP), True)
    except Exception as e:                       # report and continue with the other runs
        print(f"{run}: FAILED {type(e).__name__}: {e}", flush=True)
        return None
    finally:
        clean = HERE / run / "nvt_production_clean.xyz"
        if not keep and clean.exists():
            clean.unlink()
    if res is None:
        return None
    res.update(solvent=RUNS[d][0], model=RUNS[d][1], source=src.name)
    print(f"{run}: D_PBC {res['D_PBC']:.3f} +- {res['D_PBC_err']:.3f}, alpha {res['alpha']:.3f}, "
          f"{res['n_frames']} frames, {res['t_ps']} ps, seams {res['n_seams']}", flush=True)
    return res


def merge():
    """Local step: put the rows of nvt_diffusion_cscs.csv (copied from CSCS) into self_diffusion_nvt.csv for the runs
    of "Simulated Solvent Properties.csv"; D_YH and its error are then set by self_diffusion_nvt.py --eta-only."""
    import self_diffusion as sd
    with open(sd.CSV, newline="") as f:
        runs = {r["Run"].strip() for r in csv.DictReader(f) if r["Run"].strip()}
    path = HERE / "self_diffusion_nvt.csv"
    with open(path, newline="") as f:
        rows = {r["run"]: r for r in csv.DictReader(f)}
        keys = list(next(iter(rows.values())))
    with open(HERE / "nvt_diffusion_cscs.csv", newline="") as f:
        new = [r for r in csv.DictReader(f) if r["run"] in runs]
    for r in new:
        rows[r["run"]] = {k: r.get(k, "") for k in keys}
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows.values())
    print(f"merged {len(new)} runs into {path.name} ({len(rows)} rows); now run self_diffusion_nvt.py --eta-only")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merge", action="store_true", help="local: merge nvt_diffusion_cscs.csv into self_diffusion_nvt.csv")
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--keep-clean", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge()
        return
    with ProcessPoolExecutor(a.workers) as ex:
        out = [r for r in ex.map(job, [(d, a.keep_clean) for d in a.runs]) if r is not None]
    path = HERE / "nvt_diffusion_cscs.csv"
    old = {}
    if path.exists():
        with open(path, newline="") as f:
            old = {r["run"]: r for r in csv.DictReader(f)}
    for r in out:
        old[r["run"]] = {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()}
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEYS, extrasaction="ignore")
        w.writeheader()
        for r in old.values():
            w.writerow(r)
    print(f"wrote {path}: {len(out)}/{len(a.runs)} runs analysed now, {len(old)} rows in total", flush=True)


if __name__ == "__main__":
    main()
