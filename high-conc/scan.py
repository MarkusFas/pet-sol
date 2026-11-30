#!/usr/bin/env python3
"""
Compute cation/anion/water RDFs for high-concentration salt-in-water systems,
with block averaging over replicas, parallelized over (salt, molarity, model)
groups.

This is the high-concentration analog of scan/scan.py (single ion at infinite
dilution). Here each box holds a salt -- a cation AND an anion -- plus water,
e.g. CaCl2 dissolved in water at some molarity, run as 4 independently-seeded
replicas per (salt, molarity, model) combination. The pairs computed are:
cation-O, cation-H, anion-O, anion-H, cation-anion (direct ion pairing), the
two homoionic pairs cation-cation and anion-anion (self-excluded, relevant
at high concentration where like-charge ion clustering can occur), and the
three water-water pairs HH/OH/OO (self-excluded for HH/OO) -- included
(unlike the dilute-limit scan/scan.py's original single-ion rationale for
skipping them) because they're needed for a complete total structure factor
(see structure_factor.py): water dominates the total atom count, so S(Q)
without its self-terms would be missing its largest contribution.

Expected project layout (this is `3M/runs/`, NOT a flat per-salt tree):

    <project_root>/
        NaCl1_3.0M_pet_sol-s-best_nostress_0/prod-correct/positions_nvt.lammpstrj
        NaCl1_3.0M_pet_sol-s-best_nostress_1/prod-correct/positions_nvt.lammpstrj
        NaCl1_3.0M_pet_sol-s-best_nostress_2/prod-correct/positions_nvt.lammpstrj
        NaCl1_3.0M_pet_sol-s-best_nostress_3/prod-correct/positions_nvt.lammpstrj
        CaCl2_3.0M_pet_sol-s-best_nostress_D3_r20_0/prod-correct/positions_nvt.lammpstrj
        ...
        NaCl1_1.0M_pet_sol-s-best_nostress_0/   (packmol-only, no trajectory yet)
        ...

Directory names are parsed as `<Salt><replica-independent digits>_<Molarity>M_
<model>_<replica index>`, then grouped by (salt, molarity, model). A group
with zero replicas that have a trajectory yet (e.g. the whole 1.0M matrix
right now) is skipped with a printed reason, never silently dropped.

Combining replicas for statistics: 4 raw replicas is too few for a robust
`std(ddof=1)` block error estimate on their own (relative uncertainty on the
std itself is ~41% at n=4). Since RDF is an equilibrium/structural quantity
with no time-continuity requirement, frames from ALL available replicas of a
group are used: each replica's own frames are split into
`blocks_per_replica = round(--blocks / n_replicas)` CHRONOLOGICAL
(contiguous, not shuffled) blocks, and the final g(r)/g_std reported is the
mean/std(ddof=1) over the full set of `blocks_per_replica * n_replicas`
blocks pooled across replicas -- e.g. 4 replicas x 3 blocks each = 12 total
blocks, instead of just 4. This keeps each individual InterRDF.run() call
operating on a single trajectory (a structural requirement of MDAnalysis)
while still using all replica data and getting a properly-sized block
count. Blocks are deliberately left in time order (not shuffled) so that
each one still represents a temporally-localized subsample of the
trajectory -- shuffling frames before chunking would mix frames from
across the whole run into every "block", defeating block-averaging's usual
purpose of resolving how the estimate evolves/decorrelates over time
(and is also what the convergence CSVs elsewhere in this project's
pipeline assume).

For each group, ONE worker process:
  - loads all available replica trajectories
  - builds per-replica chronological (contiguous) frame-index blocks
  - computes CationH, CationO, AnionH, AnionO, CationAnion, CationCation,
    AnionAnion RDFs serially, pooling blocks across replicas
  - writes CSVs to <results-dir>/<model>/<Salt>_<Molarity>M/

Usage:
    python scan.py /path/to/3M/runs --results-dir /path/to/3M/results
    python scan.py /path/to/3M/runs --salts CaCl2 --molarities 3.0 --workers 4
    python scan.py /path/to/3M/runs --blocks 12 --nbins 400 --no-block-csv
"""

import argparse
import re
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.rdf import InterRDF

# --------------------------------------------------------------------------
# Ion / water configuration
#
# Duplicated verbatim rather than imported, matching this repo's existing
# convention (mrt-scan-inflection.py already keeps its own, differently-
# shaped ION_CONFIG rather than importing scan.py's). LAMMPS atom type ==
# atomic number Z throughout this codebase, so these "type" values are just
# each element's Z.
# --------------------------------------------------------------------------

ION_CONFIG = {
    "Li": {"type":  3, "mass":  6.941,   "symbol": "Li"},
    "Fe": {"type": 26, "mass": 55.845,   "symbol": "Fe"},
    "Na": {"type": 11, "mass": 22.990,   "symbol": "Na"},
    "K":  {"type": 19, "mass": 39.098,   "symbol": "K"},
    "Cs": {"type": 55, "mass": 132.905,  "symbol": "Cs"},
    "Cl": {"type": 17, "mass": 35.453,   "symbol": "Cl"},
    "F":  {"type":  9, "mass": 18.998,   "symbol": "F"},
    "Fr": {"type": 87, "mass": 223.000,  "symbol": "Fr"},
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
# Salt-formula parsing
# --------------------------------------------------------------------------

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_salt_formula(name: str):
    """Parse a bare binary-salt token like "CaCl2" into
    (cation, anion, anion_stoich). Expects exactly two element-symbol
    tokens; a trailing digit on the second token is the anion
    stoichiometry (cosmetic only -- RDF selects atoms by type, not count).

    Examples: "CsCl1" -> ("Cs", "Cl", 1)
              "CaCl2" -> ("Ca", "Cl", 2)
    """
    tokens = [(sym, count) for sym, count in _FORMULA_TOKEN.findall(name) if sym]
    if len(tokens) != 2:
        return None
    (cation, _cation_count), (anion, anion_count) = tokens
    return cation, anion, int(anion_count) if anion_count else 1


# --------------------------------------------------------------------------
# Replica-group discovery
# --------------------------------------------------------------------------

_DIRNAME_RE = re.compile(
    r"^(?P<salt>[A-Za-z]+\d*)_(?P<molarity>\d+\.\d+)M_(?P<model>.+)_(?P<replica>\d+)$"
)


def discover_replica_groups(runs_root: Path, traj_rel: str,
                             molarities=None, models=None, salts=None):
    """Walk runs_root and group replica directories by (salt, molarity,
    model). Returns dict[(salt, molarity, model)] -> list of
    {"replica": int, "dir": Path, "traj_path": Path}, restricted to replicas
    whose trajectory file exists, sorted by replica index. Groups with no
    existing trajectory at all (e.g. the 1.0M matrix, packmol-only so far)
    are skipped with a printed reason rather than silently dropped.
    """
    raw_groups = {}
    for child in sorted(runs_root.iterdir()):
        if not child.is_dir():
            continue
        m = _DIRNAME_RE.match(child.name)
        if not m:
            continue
        salt, molarity, model, replica = (
            m.group("salt"), m.group("molarity"), m.group("model"), m.group("replica")
        )
        if molarities is not None and molarity not in molarities:
            continue
        if models is not None and model not in models:
            continue
        if salts is not None and salt not in salts:
            continue
        if parse_salt_formula(salt) is None:
            continue

        traj_path = child / traj_rel
        key = (salt, molarity, model)
        raw_groups.setdefault(key, []).append({
            "replica": int(replica),
            "dir": child,
            "traj_path": traj_path,
            "exists": traj_path.exists(),
        })

    groups = {}
    for key, reps in raw_groups.items():
        reps.sort(key=lambda r: r["replica"])
        available = [r for r in reps if r["exists"]]
        salt, molarity, model = key
        label = f"{salt}_{molarity}M_{model}"
        if not available:
            print(f"[WARN] {label}: no replica has a trajectory at '{traj_rel}' yet "
                  f"-- skipping (found {len(reps)} replica dir(s), 0 with a trajectory)")
            continue
        if len(available) < len(reps):
            missing = [r["replica"] for r in reps if not r["exists"]]
            print(f"[WARN] {label}: {len(available)}/{len(reps)} replicas have a "
                  f"trajectory (missing replica(s) {missing}) -- proceeding with "
                  f"the available ones")
        groups[key] = available
    return groups


# --------------------------------------------------------------------------
# RDF computation for a single pair, pooling blocks across replicas
# --------------------------------------------------------------------------

def compute_pair_rdf_pooled(universes, type_g1, mass_g1, type_g2, mass_g2,
                             blocks_per_universe, rmax, nbins, label, out_dir,
                             save_block_csv, exclude_self=False):
    """universes: list of (replica_idx, mda.Universe).
    blocks_per_universe: list (same order/length as universes) of lists of
    frame-index blocks for that universe.
    """
    exclusion_block = (1, 1) if exclude_self else None

    block_rdfs = []
    r = None
    block_counter = 0
    for (replica_idx, u), blocks in zip(universes, blocks_per_universe):
        g1 = u.select_atoms(f"type {type_g1}")
        g2 = u.select_atoms(f"type {type_g2}")
        g1.masses = np.full(len(g1), mass_g1)
        g2.masses = np.full(len(g2), mass_g2)
        for block_frames in blocks:
            if not block_frames:
                continue
            rdf = InterRDF(g1, g2, nbins=nbins, range=(0, rmax),
                            exclusion_block=exclusion_block)
            rdf.run(frames=block_frames, verbose=False)
            block_rdfs.append(rdf.results.rdf)
            r = rdf.results.bins
            if save_block_csv:
                block_data = np.column_stack((r, rdf.results.rdf))
                np.savetxt(out_dir / f"{label}_block{block_counter}_rep{replica_idx}.csv",
                           block_data, delimiter=",", header="r,g(r)", comments="")
            block_counter += 1

    if block_counter < 2:
        print(f"  [{label}] ERROR: only {block_counter} usable block(s) across all "
              f"replicas -- cannot estimate g_std, skipping this pair")
        return None

    block_rdfs = np.array(block_rdfs)
    g_mean = block_rdfs.mean(axis=0)
    g_std = block_rdfs.std(axis=0, ddof=1)
    outfile = out_dir / f"{label}.csv"
    np.savetxt(outfile, np.column_stack((r, g_mean, g_std)),
               delimiter=",", header="r,g(r),g_std", comments="")
    return outfile


# --------------------------------------------------------------------------
# Per-group worker: this is the unit of parallelism
# --------------------------------------------------------------------------

def process_group(job):
    salt, molarity, model = job["key"]
    replicas = job["replicas"]
    results_root = Path(job["results_root"])
    n_blocks = job["n_blocks"]
    nbins = job["nbins"]
    tstart = job["tstart"]
    last_frames = job.get("last_frames")
    save_block_csv = job["save_block_csv"]

    label = f"{salt}_{molarity}M_{model}"
    cation, anion, _anion_stoich = parse_salt_formula(salt)
    if cation not in ION_CONFIG or anion not in ION_CONFIG:
        print(f"[{label}] ERROR: cation/anion ({cation}/{anion}) not both in "
              f"ION_CONFIG -- skipping")
        return job["key"], False
    cat = ION_CONFIG[cation]
    an = ION_CONFIG[anion]

    out_dir = results_root / model / f"{salt}_{molarity}M"
    out_dir.mkdir(parents=True, exist_ok=True)

    universes = []
    for rep in replicas:
        print(f"[{label}] loading replica {rep['replica']}: {rep['traj_path']}")
        try:
            u = mda.Universe(str(rep["traj_path"]), str(rep["traj_path"]),
                              topology_format="LAMMPSDUMP", format="LAMMPSDUMP")
        except Exception as exc:
            print(f"[{label}] ERROR loading replica {rep['replica']}: {exc} -- skipping this replica")
            continue
        universes.append((rep["replica"], u))

    if not universes:
        print(f"[{label}] ERROR: no replica trajectories could be loaded -- skipping")
        return job["key"], False

    hydrogen0 = universes[0][1].select_atoms(f"type {WATER_CONFIG['H']['type']}")
    oxygen0 = universes[0][1].select_atoms(f"type {WATER_CONFIG['O']['type']}")
    cation0 = universes[0][1].select_atoms(f"type {cat['type']}")
    anion0 = universes[0][1].select_atoms(f"type {an['type']}")
    if len(cation0) == 0:
        print(f"[{label}] ERROR: no atoms of type {cat['type']} ({cation}) found -- skipping")
        return job["key"], False
    if len(anion0) == 0:
        print(f"[{label}] ERROR: no atoms of type {an['type']} ({anion}) found -- skipping")
        return job["key"], False

    rmax = min(u.dimensions[:3].min() for _, u in universes) / 2
    #rmax = 20.0
    # system_info.txt: averaged over the replicas actually used
    vols, n_h, n_o, n_cat, n_an = [], [], [], [], []
    for _, u in universes:
        u.trajectory[0]
        vols.append(u.trajectory.ts.volume)
        n_h.append(len(u.select_atoms(f"type {WATER_CONFIG['H']['type']}")))
        n_o.append(len(u.select_atoms(f"type {WATER_CONFIG['O']['type']}")))
        n_cat.append(len(u.select_atoms(f"type {cat['type']}")))
        n_an.append(len(u.select_atoms(f"type {an['type']}")))
    vols = np.array(vols)
    info_lines = [
        f"n_replicas_used = {len(universes)}",
        f"replica_indices_used = {[r for r, _ in universes]}",
        f"volume_A3_mean = {vols.mean()}",
        f"volume_A3_std = {vols.std(ddof=1) if len(vols) > 1 else 0.0}",
        f"N_H_mean = {np.mean(n_h)}",
        f"N_O_mean = {np.mean(n_o)}",
        f"N_{cation}_mean = {np.mean(n_cat)}",
        f"N_{anion}_mean = {np.mean(n_an)}",
        f"rho_O_mean = {np.mean(np.array(n_o) / vols)}",
        f"rho_H_mean = {np.mean(np.array(n_h) / vols)}",
        f"rho_{cation}_mean = {np.mean(np.array(n_cat) / vols)}",
        f"rho_{anion}_mean = {np.mean(np.array(n_an) / vols)}",
    ]
    with open(out_dir / "system_info.txt", "w") as f:
        f.write("\n".join(info_lines) + "\n")
    print(f"[{label}] system_info.txt written ({len(universes)} replica(s), "
          f"V={vols.mean():.2f} A^3)")

    n_replicas = len(universes)
    blocks_per_replica = max(1, round(n_blocks / n_replicas))
    total_blocks = blocks_per_replica * n_replicas
    print(f"[{label}] {n_replicas} replica(s) -> {blocks_per_replica} block(s) each "
          f"= {total_blocks} total blocks")

    blocks_per_universe = []
    for replica_idx, u in universes:
        num_frames = len(u.trajectory)
        first = max(tstart, num_frames - last_frames) if last_frames else tstart
        frame_indices = list(range(first, num_frames))  # chronological, not shuffled
        block_size = len(frame_indices) // blocks_per_replica
        if block_size == 0:
            print(f"[{label}] WARNING: replica {replica_idx} has only "
                  f"{len(frame_indices)} usable frame(s) (< {blocks_per_replica} "
                  f"blocks requested) -- using a single block with all its frames")
            blocks = [frame_indices] if frame_indices else []
        else:
            blocks = [frame_indices[i * block_size:(i + 1) * block_size]
                      for i in range(blocks_per_replica)]
        blocks_per_universe.append(blocks)

    # Cross-species pairs (cation/anion/O/H distinct) plus the homoionic
    # self-pairs (cation-cation, anion-anion, and the water self-pairs H-H,
    # O-O), which need exclusion_block to drop the spurious i==i, r=0
    # self-distance. Water-water pairs (HH/OH/OO) are needed for a complete
    # total structure factor (structure_factor.py) -- water dominates the
    # total atom count, so S(Q) without its self-terms would be missing its
    # largest contribution; they're skipped in the single-ion dilute-limit
    # scan/scan.py this was adapted from, but not appropriate to skip here.
    pairs = [
        #(f"{cation}H", cat["type"], cat["mass"], WATER_CONFIG["H"]["type"], WATER_CONFIG["H"]["mass"], False),
        (f"{cation}O", cat["type"], cat["mass"], WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"], False),
        #(f"{anion}H", an["type"], an["mass"], WATER_CONFIG["H"]["type"], WATER_CONFIG["H"]["mass"], False),
        (f"{anion}O", an["type"], an["mass"], WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"], False),
        (f"{cation}{anion}", cat["type"], cat["mass"], an["type"], an["mass"], False),
        (f"{cation}{cation}", cat["type"], cat["mass"], cat["type"], cat["mass"], True),
        (f"{anion}{anion}", an["type"], an["mass"], an["type"], an["mass"], True),
        #("HH", WATER_CONFIG["H"]["type"], WATER_CONFIG["H"]["mass"],
        #       WATER_CONFIG["H"]["type"], WATER_CONFIG["H"]["mass"], True),
        #("OH", WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"],
        #       WATER_CONFIG["H"]["type"], WATER_CONFIG["H"]["mass"], False),
        #("OO", WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"],
        #       WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"], True),
    ]

    print(f"[{label}] computing {len(pairs)} RDF pairs x {total_blocks} pooled blocks")
    for pair_label, t1, m1, t2, m2, excl in pairs:
        print(f"  [{label}] {pair_label} ...")
        compute_pair_rdf_pooled(universes, t1, m1, t2, m2, blocks_per_universe,
                                 rmax, nbins, pair_label, out_dir, save_block_csv,
                                 exclude_self=excl)

    print(f"[{label}] done -> {out_dir}")
    return job["key"], True


# --------------------------------------------------------------------------
# Main: discover groups, dispatch one worker per group
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compute cation/anion/water RDFs for high-concentration salt "
                    "systems, block-averaged and combined across replicas, "
                    "parallelized over (salt, molarity, model) groups.")
    parser.add_argument("project_root",
                         help="Runs directory containing one subfolder per replica "
                              "(e.g. 3M/runs, with dirs named "
                              "<Salt>_<Molarity>M_<model>_<replica>)")
    parser.add_argument("--file", default="prod-correct/positions_nvt.lammpstrj",
                         help="Trajectory path relative to each replica subfolder "
                              "(default: prod-correct/positions_nvt.lammpstrj)")
    parser.add_argument("--results-dir", default="results",
                         help="Output root; CSVs go to "
                              "<results-dir>/<model>/<Salt>_<Molarity>M/ (default: results)")
    parser.add_argument("--salts", nargs="+", default=None,
                         help="Only process these salt tokens (e.g. NaCl1 CaCl2), "
                              "default: all found")
    parser.add_argument("--molarities", nargs="+", default=None,
                         help="Only process these molarities (e.g. 3.0), default: all found")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Only process these model names, default: all found")
    parser.add_argument("--start", type=int, default=0, help="First frame to use, per replica")
    parser.add_argument("--last-frames", type=int, default=None,
                         help="Use only the last N frames of EACH replica (applied per replica, so replicas of "
                              "different length all contribute the same trailing time window); default: all")
    parser.add_argument("--blocks", type=int, default=12,
                         help="Target total number of blocks, distributed evenly across "
                              "the available replicas of each group (default: 12)")
    parser.add_argument("--nbins", type=int, default=200, help="Number of RDF bins")
    parser.add_argument("--workers", type=int, default=None,
                         help="Number of group-level worker processes "
                              "(default: min(#groups, cpu_count()-1))")
    parser.add_argument("--no-block-csv", action="store_true",
                         help="Skip writing per-block CSVs, only write the averaged CSV")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if not project_root.is_dir():
        print(f"Project root not found: {project_root}")
        sys.exit(1)

    results_root = Path(args.results_dir).resolve()
    results_root.mkdir(parents=True, exist_ok=True)

    groups = discover_replica_groups(project_root, args.file,
                                      molarities=args.molarities,
                                      models=args.models,
                                      salts=args.salts)
    if not groups:
        print("No (salt, molarity, model) groups with at least one trajectory were found.")
        sys.exit(1)

    print(f"\nFound {len(groups)} group(s):")
    for (salt, molarity, model), reps in groups.items():
        print(f"  {salt}_{molarity}M_{model}: {len(reps)} replica(s) "
              f"{[r['replica'] for r in reps]}")
    print()

    jobs = [
        {
            "key": key,
            "replicas": reps,
            "results_root": str(results_root),
            "n_blocks": args.blocks,
            "nbins": args.nbins,
            "tstart": args.start,
            "last_frames": args.last_frames,
            "save_block_csv": not args.no_block_csv,
        }
        for key, reps in groups.items()
    ]

    n_workers = args.workers or min(len(jobs), max(1, cpu_count() - 1))
    print(f"Launching {n_workers} worker process(es) over {len(jobs)} group(s) "
          f"(one process per group)\n")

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
