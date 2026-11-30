#!/usr/bin/env python3
"""
Evaluate a metatomic atomistic model (e.g. a PET/LLPR model) on every frame
of a trajectory and save per-frame energies (and, optionally, LLPR
uncertainties) to a small sidecar .npz file.

The sidecar stores `frame_index` (the 0-based position of each evaluated
frame in the ORIGINAL trajectory file, not renumbered after striding) and,
when available, the LAMMPS `timestep`, so you can always map a row back to
the exact frame it came from -- including when --stride skips frames.

Usage:
    python eval_trajectory_energies.py dump.lammpstrj model.pt \
        --device cuda --batch-size 64 --uncertainty

Requires: ase, torch, metatomic-ase (`pip install metatomic-ase`)
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from ase.io import iread

from metatomic.torch import ModelOutput
from metatomic_ase import MetatomicCalculator


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("trj", type=str, help="path to the trajectory file (e.g. .lammpstrj)")
    p.add_argument("model", type=str, help="path to the exported metatomic model (.pt)")
    p.add_argument(
        "-o", "--output", type=str, default=None,
        help="output .npz path (default: <trajectory-stem>_energies.npz next to the trajectory)",
    )
    p.add_argument(
        "--format", type=str, default="lammps-dump-text",
        help="ASE format string for reading the trajectory "
             "(default: lammps-dump-text; use lammps-dump-binary for binary dumps)",
    )
    p.add_argument(
        "--stride", type=int, default=1,
        help="only evaluate every N-th frame of the trajectory (default: 1, all frames). "
             "frame_index in the output still refers to the ORIGINAL frame position.",
    )
    p.add_argument(
        "--batch-size", type=int, default=32,
        help="number of frames evaluated per model call -- batching matters a lot "
             "for GPU throughput, tune to your GPU memory (default: 32)",
    )
    p.add_argument(
        "--device", type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="torch device to run the model on (default: cuda if available, else cpu)",
    )
    p.add_argument(
        "--uncertainty", action="store_true",
        help="also request the 'energy_uncertainty' output (scalar per frame; "
             "requires an LLPR-wrapped/calibrated model)",
    )
    p.add_argument(
        "--ensemble", action="store_true",
        help="also request the 'energy_ensemble' output -- per-frame committee-member "
             "energies sampled from the LLPR predictive distribution. This is what you "
             "want for propagating epistemic uncertainty into a downstream observable "
             "(e.g. an RDF) via reweighting; see the PET-MAD UQ cookbook recipe.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    traj_path = Path(args.trj)
    out_path = (
        Path(args.output) if args.output
        else traj_path.with_name(traj_path.stem + "_energies.npz")
    )

    calc = MetatomicCalculator(args.model, device=args.device)

    outputs = {"energy": ModelOutput()}
    if args.uncertainty:
        outputs["energy_uncertainty"] = ModelOutput()
    if args.ensemble:
        outputs["energy_ensemble"] = ModelOutput()

    frame_index, timestep, energies = [], [], []
    uncertainties = [] if args.uncertainty else None
    ensembles = [] if args.ensemble else None  # list of (n_members,) arrays, one per frame

    def flush(batch_atoms, batch_meta):
        if not batch_atoms:
            return
        # forces aren't requested, so no autograd through positions is needed here
        with torch.no_grad():
            results = calc.run_model(batch_atoms, outputs)

        e = results["energy"][0].values.squeeze().detach().cpu().numpy()
        energies.extend(np.atleast_1d(e).tolist())
        if args.uncertainty:
            u = results["energy_uncertainty"][0].values.squeeze().detach().cpu().numpy()
            uncertainties.extend(np.atleast_1d(u).tolist())

        if args.ensemble:
            # shape (batch_size, n_members)
            ens = results["energy_ensemble"][0].values.detach().cpu().numpy()
            ens = np.atleast_2d(ens)
            ensembles.extend(list(ens))

        for fi, ts in batch_meta:
            frame_index.append(fi)
            timestep.append(ts)

    batch_atoms, batch_meta = [], []
    reader = iread(str(traj_path), index=":100000", format=args.format)
    for i, atoms in enumerate(reader):
        if i % args.stride != 0:
            continue

        # ASE's lammps-dump reader stores the LAMMPS "ITEM: TIMESTEP" value
        # here; falls back to -1 if the reader/format doesn't provide one.
        ts = atoms.info.get("timestep", -1)

        batch_atoms.append(atoms)
        batch_meta.append((i, ts))

        if len(batch_atoms) == args.batch_size:
            flush(batch_atoms, batch_meta)
            batch_atoms, batch_meta = [], []


    flush(batch_atoms, batch_meta)  # remaining partial batch

    save_dict = dict(
        frame_index=np.array(frame_index, dtype=np.int64),
        timestep=np.array(timestep, dtype=np.int64),
        energy=np.array(energies, dtype=np.float64),
    )
    if args.uncertainty:
        save_dict["energy_uncertainty"] = np.array(uncertainties, dtype=np.float64)
    if args.ensemble:
        # (n_frames, n_members) -- still tiny next to the trajectory itself
        save_dict["energy_ensemble"] = np.array(ensembles, dtype=np.float64)

    np.savez(out_path, **save_dict)

    print(f"evaluated {len(energies)} frames from {traj_path}")
    print(f"wrote {out_path}")
    if args.uncertainty:
        u = save_dict["energy_uncertainty"]
        print(f"  energy_uncertainty: mean={u.mean():.4g}  max={u.max():.4g}  (model's native units)")
    if args.ensemble:
        ens = save_dict["energy_ensemble"]
        print(f"  energy_ensemble: shape={ens.shape}  mean std across members={ens.std(axis=1).mean():.4g}")


if __name__ == "__main__":
    main()
