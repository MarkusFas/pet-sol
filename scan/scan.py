#!/usr/bin/env python3
"""
Compute ion/water RDFs with block averaging, parallelized over IONS.

Expected project layout:

    <project_root>/
        Li/prod-correct/positions.lammpstrj
        Na/prod-correct/positions.lammpstrj
        K/prod-correct/positions.lammpstrj
        ...

For each ion subfolder found under <project_root>, ONE worker process:
  - loads that ion's own trajectory
  - builds block-shuffled frame indices (block averaging)
  - computes the HH, OH, OO, <Ion>H, <Ion>O RDFs serially, one after another
  - writes CSVs to results/<Ion>/

This is the opposite parallelization strategy from a "parallelize over pairs"
script: instead of spinning up 5 processes per ion (one per RDF pair, each
reloading the same trajectory), we spin up one process per ion and let it
work through all 5 pairs itself. This scales much better when you have many
ion folders to process (each ion is fully independent), at the cost of not
parallelizing the 5 pairs of a single ion. If you only ever run this on one
ion at a time, the old approach was faster for that one case -- but for a
batch over many ions, this is the better trade-off.

Usage:
    python compute_rdfs.py /path/to/project
    python compute_rdfs.py /path/to/project --ions Na K Cs --workers 4
    python compute_rdfs.py /path/to/project --blocks 20 --nbins 400 --no-block-csv
"""

import argparse
import random
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.rdf import InterRDF

# --------------------------------------------------------------------------
# Ion / water configuration
# --------------------------------------------------------------------------

ION_CONFIG = {
    "Li": {"type":  3, "mass":  6.941,   "symbol": "Li"},
    "Na": {"type": 11, "mass": 22.990,   "symbol": "Na"},
    "K":  {"type": 19, "mass": 39.098,   "symbol": "K"},
    "Cs": {"type": 55, "mass": 132.905,  "symbol": "Cs"},
    "Cl": {"type": 17, "mass": 35.453,   "symbol": "Cl"},
    "F":  {"type":  9, "mass": 18.998,   "symbol": "F"},
    "Fr": {"type": 87, "mass": 223.000,  "symbol": "Fr"},
    "At": {"type": 85, "mass": 209.987,  "symbol": "At"},
    "Rb": {"type": 37, "mass": 85.468,   "symbol": "Rb"},
    "I":  {"type": 53, "mass": 126.904,  "symbol": "I"},
    "Br": {"type": 35, "mass": 79.904,   "symbol": "Br"},
    "Be": {"type":  4, "mass":  9.012,   "symbol": "Be"},
    "Mg": {"type": 12, "mass": 24.305,   "symbol": "Mg"},
    "Ca": {"type": 20, "mass": 40.078,   "symbol": "Ca"},
    "Sr": {"type": 38, "mass": 87.620,   "symbol": "Sr"},
    "Ba": {"type": 56, "mass": 137.327,  "symbol": "Ba"},
    "Ra": {"type": 88, "mass": 226.025,  "symbol": "Ra"},
    "La": {"type": 57, "mass": 138.905,  "symbol": "La"},
    "Ce": {"type": 58, "mass": 140.116,  "symbol": "Ce"},
    "Pr": {"type": 59, "mass": 140.908,  "symbol": "Pr"},
    "Nd": {"type": 60, "mass": 144.242,  "symbol": "Nd"},
    "Pm": {"type": 61, "mass": 145.000,  "symbol": "Pm"},
    "Sm": {"type": 62, "mass": 150.360,  "symbol": "Sm"},
    "Eu": {"type": 63, "mass": 151.964,  "symbol": "Eu"},
    "Gd": {"type": 64, "mass": 157.250,  "symbol": "Gd"},
    "Tb": {"type": 65, "mass": 158.925,  "symbol": "Tb"},
    "Dy": {"type": 66, "mass": 162.500,  "symbol": "Dy"},
    "Ho": {"type": 67, "mass": 164.930,  "symbol": "Ho"},
    "Er": {"type": 68, "mass": 167.259,  "symbol": "Er"},
    "Tm": {"type": 69, "mass": 168.934,  "symbol": "Tm"},
    "Yb": {"type": 70, "mass": 173.045,  "symbol": "Yb"},
    "Lu": {"type": 71, "mass": 174.967,  "symbol": "Lu"},
}

WATER_CONFIG = {
    "H": {"type": 1, "mass": 1.008},
    "O": {"type": 8, "mass": 15.999},
}


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------

def discover_ion_dirs(project_root: Path, traj_rel: str, requested_ions=None):
    """Find subfolders of project_root whose name is a known ion symbol and
    that contain the expected trajectory file."""
    found = {}
    requested = set(requested_ions) if requested_ions else None

    for child in sorted(project_root.iterdir()):
        if not child.is_dir():
            continue
        name = child.name
        if name not in ION_CONFIG:
            continue
        if requested is not None and name not in requested:
            continue
        traj_path = child / traj_rel
        if not traj_path.exists():
            print(f"[WARN] {name}: trajectory not found at {traj_path} -- skipping")
            continue
        found[name] = traj_path

    if requested is not None:
        missing = requested - found.keys()
        for name in sorted(missing):
            if name not in ION_CONFIG:
                print(f"[WARN] '{name}' is not a known ion, ignoring")
            else:
                print(f"[WARN] '{name}' requested but no folder/trajectory found, ignoring")

    return found


# --------------------------------------------------------------------------
# RDF computation for a single pair (runs inside a per-ion worker)
# --------------------------------------------------------------------------

def compute_pair_rdf(u, type_g1, mass_g1, type_g2, mass_g2,
                      blocks, rmax, nbins, label, out_dir, save_block_csv,
                      exclude_self=False):
    g1 = u.select_atoms(f"type {type_g1}")
    g2 = u.select_atoms(f"type {type_g2}")
    g1.masses = np.full(len(g1), mass_g1)
    g2.masses = np.full(len(g2), mass_g2)

    # When g1 and g2 are the SAME atoms (e.g. OO, HH), atom i in g1 pairs
    # with itself in g2 at r=0. MDAnalysis does not drop that automatically:
    # left in, those N self-distances all fall in the very first (tiny)
    # bin, and dividing by that bin's minuscule shell volume produces a
    # huge, unphysical spike right at r->0 that can dwarf the real peak
    # and blow up the y-axis autoscale. exclusion_block=(1,1) removes
    # exactly the i==i diagonal (atom-with-itself) and nothing else.
    exclusion_block = (1, 1) if exclude_self else None

    block_rdfs = []
    r = None
    for i, block_frames in enumerate(blocks):
        rdf = InterRDF(g1, g2, nbins=nbins, range=(0, rmax),
                        exclusion_block=exclusion_block)
        rdf.run(frames=block_frames, verbose=False)
        block_rdfs.append(rdf.results.rdf)
        r = rdf.results.bins
        if save_block_csv:
            block_data = np.column_stack((r, rdf.results.rdf))
            np.savetxt(out_dir / f"{label}_block{i}.csv", block_data,
                       delimiter=",", header="r,g(r)", comments="")

    block_rdfs = np.array(block_rdfs)
    g_mean = block_rdfs.mean(axis=0)
    g_std = block_rdfs.std(axis=0, ddof=1)
    rdf_data = np.column_stack((r, g_mean, g_std))
    outfile = out_dir / f"{label}.csv"
    np.savetxt(outfile, rdf_data, delimiter=",", header="r,g(r),g_std", comments="")
    return outfile


# --------------------------------------------------------------------------
# Per-ion worker: this is the unit of parallelism
# --------------------------------------------------------------------------

def process_ion(job):
    ion_name = job["ion_name"]
    traj_path = job["traj_path"]
    results_root = Path(job["results_root"])
    n_blocks = job["n_blocks"]
    nbins = job["nbins"]
    tstart = job["tstart"]
    seed = job["seed"]
    save_block_csv = job["save_block_csv"]

    ion = ION_CONFIG[ion_name]
    sym = ion["symbol"]
    out_dir = results_root / ion_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{ion_name}] loading {traj_path}")
    try:
        u = mda.Universe(str(traj_path), str(traj_path),
                          topology_format="LAMMPSDUMP", format="LAMMPSDUMP")
    except Exception as exc:
        print(f"[{ion_name}] ERROR loading trajectory: {exc}")
        return ion_name, False

    hydrogen = u.select_atoms(f"type {WATER_CONFIG['H']['type']}")
    oxygen = u.select_atoms(f"type {WATER_CONFIG['O']['type']}")
    ion_atoms = u.select_atoms(f"type {ion['type']}")

    if len(ion_atoms) == 0:
        print(f"[{ion_name}] ERROR: no atoms of type {ion['type']} found -- skipping")
        return ion_name, False

    rmax = u.dimensions[:3].min() / 2

    u.trajectory[0]
    volume = u.trajectory.ts.volume
    info = {
        "volume_A3": volume,
        "N_H": len(hydrogen),
        "N_O": len(oxygen),
        f"N_{sym}": len(ion_atoms),
        "rho_O": len(oxygen) / volume,
        "rho_H": len(hydrogen) / volume,
        f"rho_{sym}": len(ion_atoms) / volume,
    }
    with open(out_dir / "system_info.txt", "w") as f:
        for key, val in info.items():
            f.write(f"{key} = {val}\n")
    print(f"[{ion_name}] system_info.txt written (V={volume:.2f} A^3)")

    num_frames = len(u.trajectory)
    frame_indices = list(range(tstart, num_frames))
    # Per-ion (but reproducible) shuffle: same seed + ion name -> same blocks
    # every run, while different ions still get independent shuffles.
    rng = random.Random(f"{seed}-{ion_name}")
    rng.shuffle(frame_indices)

    block_size = len(frame_indices) // n_blocks
    if block_size == 0:
        print(f"[{ion_name}] ERROR: only {len(frame_indices)} frames available, "
              f"cannot form {n_blocks} blocks -- skipping")
        return ion_name, False
    blocks = [frame_indices[i * block_size:(i + 1) * block_size] for i in range(n_blocks)]

    # Last element marks self-pairs (same atom type on both sides) which need
    # exclusion_block to drop the spurious i==i, r=0 distances -- see the
    # comment in compute_pair_rdf.
    pairs = [
        ("HH", WATER_CONFIG["H"]["type"], WATER_CONFIG["H"]["mass"],
                WATER_CONFIG["H"]["type"], WATER_CONFIG["H"]["mass"], True),
        ("OH", WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"],
                WATER_CONFIG["H"]["type"], WATER_CONFIG["H"]["mass"], False),
        ("OO", WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"],
                WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"], True),
        (f"{sym}H", ion["type"], ion["mass"],
                WATER_CONFIG["H"]["type"], WATER_CONFIG["H"]["mass"], False),
        (f"{sym}O", ion["type"], ion["mass"],
                WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"], False),
    ]

    print(f"[{ion_name}] computing {len(pairs)} RDF pairs x {n_blocks} blocks (serially)")
    for label, t1, m1, t2, m2, excl in pairs:
        print(f"  [{ion_name}] {label} ...{' (self-pair exclusion)' if excl else ''}")
        compute_pair_rdf(u, t1, m1, t2, m2, blocks, rmax, nbins, label, out_dir, save_block_csv,
                          exclude_self=excl)

    print(f"[{ion_name}] done -> {out_dir}")
    return ion_name, True


# --------------------------------------------------------------------------
# Main: discover ions, dispatch one worker per ion
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compute ion/water RDFs with block averaging, parallelized over ions.")
    parser.add_argument("project_root",
                         help="Project directory containing one subfolder per ion")
    parser.add_argument("--file", default="prod-correct/positions.lammpstrj",
                         help="Trajectory path relative to each ion subfolder "
                              "(default: prod-correct/positions.lammpstrj)")
    parser.add_argument("--results-dir", default="results",
                         help="Output root; CSVs go to <results-dir>/<ion>/ (default: results)")
    parser.add_argument("--ions", nargs="+", default=None,
                         help="Only process these ions (default: all ion folders found)")
    parser.add_argument("--start", type=int, default=0, help="First frame to use")
    parser.add_argument("--blocks", type=int, default=10, help="Number of blocks")
    parser.add_argument("--nbins", type=int, default=200, help="Number of RDF bins")
    parser.add_argument("--workers", type=int, default=None,
                         help="Number of ion-level worker processes "
                              "(default: min(#ions, cpu_count()-1))")
    parser.add_argument("--seed", type=int, default=42,
                         help="Base RNG seed for block shuffling (default: 42)")
    parser.add_argument("--no-block-csv", action="store_true",
                         help="Skip writing per-block CSVs, only write the averaged CSV")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if not project_root.is_dir():
        print(f"Project root not found: {project_root}")
        sys.exit(1)

    results_root = Path(args.results_dir).resolve()
    results_root.mkdir(parents=True, exist_ok=True)

    ion_dirs = discover_ion_dirs(project_root, args.file, args.ions)
    if not ion_dirs:
        print("No ion folders with a trajectory file were found.")
        sys.exit(1)

    print(f"Found {len(ion_dirs)} ion(s): {', '.join(ion_dirs)}\n")

    jobs = [
        {
            "ion_name": name,
            "traj_path": path,
            "results_root": str(results_root),
            "n_blocks": args.blocks,
            "nbins": args.nbins,
            "tstart": args.start,
            "seed": args.seed,
            "save_block_csv": not args.no_block_csv,
        }
        for name, path in ion_dirs.items()
    ]

    n_workers = args.workers or min(len(jobs), max(1, cpu_count() - 1))
    print(f"Launching {n_workers} worker process(es) over {len(jobs)} ion(s) "
          f"(one process per ion)\n")

    with Pool(processes=n_workers) as pool:
        results = pool.map(process_ion, jobs)

    succeeded = [name for name, ok in results if ok]
    failed = [name for name, ok in results if not ok]

    print(f"\nDone. Succeeded ({len(succeeded)}): {succeeded}")
    if failed:
        print(f"Failed/skipped ({len(failed)}): {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
