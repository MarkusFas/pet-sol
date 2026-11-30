#!/usr/bin/env python3
"""
Total structure factor S(Q) computed directly from raw MD trajectories --
no pre-binned RDFs involved, unlike the Faber-Ziman/Fourier-transform method
in structure_factor.py. Follows the same simple ase + MDAnalysis + scatterkit
pattern as water/sq.py:

    ase.io.read frames -> build an in-memory MDAnalysis Universe (positions +
    per-frame box) -> scatterkit.Saxs -> S(Q), I(Q).

Expected input layout (raw LAMMPS NVT production dumps, not scan.py's RDFs):
    <runs_root>/<Salt><n>_<Molarity>M_<model_dir>_<replica>/prod-correct/positions_nvt.lammpstrj

Each (salt, molarity, model) group has 4 replicas (_0.._3); this script
concatenates all *available* replicas' frames into one combined trajectory
per group before running scatterkit.Saxs, for better statistics. A replica
missing its positions_nvt.lammpstrj (still running / not yet post-processed)
is skipped with a printed warning; a group with zero available replicas is
skipped entirely, also with a printed warning -- never fails silently.

In addition to that combined result, each *available* replica's own S(Q) is
also computed independently (scatterkit.Saxs run separately on just that
replica's frames) and written to structure_factor_per_replica.csv --
columns replica,q,S_q,I_q,dS_q,dI_q, one block of rows per replica -- so
replica-to-replica spread can be inspected downstream (see
plot_structure_factor_replicas.py). A skipped replica simply has no rows in
this file (no NaN placeholder), same convention as diffusivity.py's
diffusivity_per_replica.csv. This roughly doubles per-group runtime (one
Saxs.run() on the combined trajectory plus one more per replica, instead of
just one).

Notes on the trajectory format (LAMMPS `dump custom ... id mass type element
xu yu zu vx vy vz`), verified against the actual files and installed package
versions (ase 3.28.0, MDAnalysis 2.10.0, scatterkit 0.1.1):

  - ase.io.read(..., format="lammps-dump-text") parses the `element` column
    directly into real chemical symbols, sorted by atom id.
  - mda.Universe(...) does NOT auto-detect the .lammpstrj extension and must
    be given format="LAMMPSDUMP" explicitly. With that format its per-atom
    element order matches ASE's (both sort by atom id), which matters because
    scatterkit.Saxs reads its per-element atomic form factors straight off
    `atomgroup.elements`.
  - Coordinates are unwrapped (xu, yu, zu; can lie multiple box lengths
    outside the cell). scatterkit.Saxs re-wraps positions into the box
    itself every frame regardless (saxs.py::_single_frame), so this isn't
    required for correctness -- we still call atoms.wrap() at read time
    anyway, since it's a cheap, harmless step that keeps the raw coordinate
    array physically sensible.
  - --step/--stop subsample each replica's RAW frames at ase.io.read time
    (not the concatenated trajectory afterwards): striding at read time is
    just as cheap as reading everything (ASE doesn't pay full per-atom
    parsing cost for skipped frames) but avoids holding unused frames of a
    ~1.5-1.6 GB trajectory in memory.

Usage:
    python structure_factor-simple.py /path/to/3M/runs
    python structure_factor-simple.py runs --salts CsCl1_3.0M --step 50
"""

import argparse
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from MDAnalysis.coordinates.memory import MemoryReader
from ase.io import read
import scatterkit

N_REPLICAS = 4


def _run_saxs(frames, topology_file, qmin, qmax, dq):
    """Builds an in-memory MDAnalysis Universe from `frames` (ASE Atoms,
    already wrapped) using `topology_file` for element/topology info, runs
    scatterkit.Saxs, and returns (q, S_q, I_q, dS_q, dI_q)."""
    # Coordinates: (n_frames, n_atoms, 3)
    coordinates = np.asarray(
        [atoms.get_positions() for atoms in frames],
        dtype=np.float32,
    )

    # Box dimensions for every frame: [a, b, c, alpha, beta, gamma]
    dimensions = np.asarray(
        [atoms.cell.cellpar() for atoms in frames],
        dtype=np.float32,
    )

    u = mda.Universe(str(topology_file), format="LAMMPSDUMP")
    u.load_new(
        coordinates,
        format=MemoryReader,
        order="fac",
        dimensions=dimensions,
    )

    print("    Number of frames:", u.trajectory.n_frames)
    print("    Number of atoms:", u.atoms.n_atoms)
    print("    Box, frame 0:", u.dimensions)
    if u.trajectory.n_frames > 1:
        u.trajectory[-1]
        print("    Box, last frame:", u.dimensions)  # NVT: should match frame 0

    saxs = scatterkit.Saxs(u.atoms, qmin=qmin, qmax=qmax, dq=dq).run()
    return (
        saxs.results.scattering_vectors,
        saxs.results.structure_factors,
        saxs.results.scattering_intensities,
        saxs.results.dstructure_factors,
        saxs.results.dscattering_intensities,
    )


def process_group(job):
    model_dir = job["model_dir"]
    model_label = job["model_label"]
    salt_dir_name = job["salt_dir_name"]
    runs_root = Path(job["runs_root"])
    out_root = Path(job["out_root"])
    qmin = job["qmin"]
    qmax = job["qmax"]
    dq = job["dq"]
    step = job["step"]
    stop = job["stop"]

    print(f"{salt_dir_name} / {model_label} ({model_dir})")

    index = f"0:{stop}:{step}" if stop is not None else f"::{step}"

    replica_frames = {}
    replica_topology = {}
    for replica_id in range(N_REPLICAS):
        folder = runs_root / f"{salt_dir_name}_{model_dir}_{replica_id}"
        filename = folder / "prod-correct" / "positions_nvt.lammpstrj"
        if not filename.is_file():
            print(f"  [warn] missing {filename}, skipping replica {replica_id}")
            continue

        frames = read(str(filename), index=index, format="lammps-dump-text")
        for atoms in frames:
            atoms.wrap()
        if not frames:
            print(f"  [warn] no frames read for replica {replica_id} "
                  f"(--step/--stop too aggressive for this trajectory?), skipping")
            continue
        replica_frames[replica_id] = frames
        replica_topology[replica_id] = filename

    if not replica_frames:
        print(f"  [warn] no replicas available for {salt_dir_name}/{model_dir}, "
              "skipping group")
        return job["key"], False

    out_dir = out_root / model_dir / salt_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Combined: all available replicas' frames pooled into one trajectory.
    print("  Combined (all replicas):")
    combined_frames = [atoms for rid in sorted(replica_frames)
                        for atoms in replica_frames[rid]]
    combined_topology = replica_topology[min(replica_frames)]
    q, S_q, I_q, dS_q, dI_q = _run_saxs(combined_frames, combined_topology, qmin, qmax, dq)
    np.savetxt(
        out_dir / "structure_factor.csv",
        np.column_stack([q, S_q, I_q, dS_q, dI_q]),
        delimiter=",",
        header="q,S_q,I_q,dS_q,dI_q",
        comments="",
    )

    # Per-replica: each available replica's own S(Q), independently.
    per_replica_rows = []
    for replica_id in sorted(replica_frames):
        print(f"  Replica {replica_id}:")
        q, S_q, I_q, dS_q, dI_q = _run_saxs(
            replica_frames[replica_id], replica_topology[replica_id], qmin, qmax, dq)
        for row in zip(q, S_q, I_q, dS_q, dI_q):
            per_replica_rows.append((replica_id,) + row)

    np.savetxt(
        out_dir / "structure_factor_per_replica.csv",
        np.array(per_replica_rows),
        delimiter=",",
        header="replica,q,S_q,I_q,dS_q,dI_q",
        comments="",
        fmt=["%d"] + ["%.8e"] * 5,
    )

    return job["key"], True


def main():
    parser = argparse.ArgumentParser(
        description="Total structure factor S(Q) computed directly from raw "
                    "LAMMPS NVT trajectories via ase + MDAnalysis + scatterkit, "
                    "for every (salt, molarity, model) group.")
    parser.add_argument("runs_root", help="e.g. high-conc/3M/runs")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Model directory names (default: the three "
                              "known 3M models)")
    parser.add_argument("--labels", nargs="+", default=None,
                         help="Labels for --models, same order (default: the "
                              "directory names themselves)")
    parser.add_argument("--salts", nargs="+", default=None,
                         help="Salt_molarity group names (default: the three "
                              "known 3.0M salts)")
    parser.add_argument("--qmin", type=float, default=0.0,
                         help="Minimum Q in A^-1 (default: 0.0)")
    parser.add_argument("--qmax", type=float, default=20.0,
                         help="Maximum Q in A^-1 (default: 20.0)")
    parser.add_argument("--dq", type=float, default=0.1,
                         help="Q bin width in A^-1 (default: 0.1)")
    parser.add_argument("--step", type=int, default=10,
                         help="Frame stride when reading each replica's raw "
                              "trajectory (default: 10)")
    parser.add_argument("--stop", type=int, default=None,
                         help="Max raw-frame index to read per replica "
                              "(default: read the whole trajectory)")
    parser.add_argument("--outdir", default=None,
                         help="Default: same as runs_root (writes alongside the runs)")
    parser.add_argument("--workers", type=int, default=None,
                         help="Number of group-level worker processes "
                              "(default: min(#groups, cpu_count()-1))")
    args = parser.parse_args()

    runs_root = Path(args.runs_root).resolve()
    if not runs_root.is_dir():
        print(f"Runs root not found: {runs_root}")
        sys.exit(1)

    default_models = {
        "pet-mad-1.5-s_40nn_nostress": "PET-MAD-1.5",
        "pet_sol-s-best_nostress": "PET-SOL",
        "pet_sol-s-best_nostress_D3_r20": "PET-SOL+D3",
    }
    salts = args.salts or ["NaCl1_1.0M", "CaCl2_1.0M", "CsCl1_1.0M"]

    if args.models:
        labels = args.labels or args.models
        if len(labels) != len(args.models):
            print("--labels must have the same length as --models")
            sys.exit(1)
        models = dict(zip(args.models, labels))
    else:
        models = default_models

    out_root = Path(args.outdir).resolve() if args.outdir else runs_root

    print(f"Models: {list(models.values())}")
    print(f"Salts: {salts}")
    print(f"Q range: [{args.qmin}, {args.qmax}] A^-1, dq={args.dq}, "
          f"step={args.step}, stop={args.stop}\n")

    jobs = [
        {
            "key": (salt, model_dir),
            "model_dir": model_dir,
            "model_label": model_label,
            "salt_dir_name": salt,
            "runs_root": str(runs_root),
            "out_root": str(out_root),
            "qmin": args.qmin,
            "qmax": args.qmax,
            "dq": args.dq,
            "step": args.step,
            "stop": args.stop,
        }
        for model_dir, model_label in models.items()
        for salt in salts
    ]

    n_workers = args.workers or min(len(jobs), max(1, cpu_count() - 1))
    print(f"Launching {n_workers} worker process(es) over {len(jobs)} group(s)\n")

    with Pool(processes=n_workers) as pool:
        results = pool.map(process_group, jobs)

    succeeded = [key for key, ok in results if ok]
    failed = [key for key, ok in results if not ok]

    print(f"\nDone. Succeeded ({len(succeeded)}): {succeeded}")
    if failed:
        print(f"Failed/skipped ({len(failed)}): {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
