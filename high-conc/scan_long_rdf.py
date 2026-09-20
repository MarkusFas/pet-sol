#!/usr/bin/env python3
"""
Compute cation/anion/water RDFs for high-concentration salt-in-water
systems, extended PAST the usual L/2 minimum-image cutoff, for cubic
(orthogonal) boxes.

This is a sibling of `scan.py` (same replica-group discovery, block
averaging, CLI, and output layout) that swaps out the RDF pair-counting
method. `scan.py` uses `MDAnalysis.analysis.rdf.InterRDF`, which finds
each pair's nearest periodic image via minimum-image convention and
normalizes counts assuming a plain spherical shell (4/3 pi (r2^3-r1^3)).
That normalization is only exact out to `rmax = box.min()/2` -- past that
point the "shell" available within a single periodic image starts being
clipped by the box's own faces, silently biasing g(r) low (not an error,
no exception, just wrong).

Method used here instead: **periodic-image tiling ("supercell
replication")**. For each frame, the `g2` selection's positions are
replicated across the neighboring periodic images (by default the 27
images with per-axis offset in {-1,0,1}, i.e. n in {-1,0,1}^3 times the
box length on that axis -- box is orthogonal so this is a plain per-axis
shift, no tilt factors). Each `g1` atom is then queried (via a plain,
non-periodic `scipy.spatial.cKDTree`) against this tiled point cloud out
to `rmax`, and the raw distances are histogrammed. Unlike minimum image,
a single real pair can contribute *more than one* distance here (its
several nearby periodic images) -- that is exactly what makes the plain
spherical-shell normalization exact again: tiling directly reconstructs
the true (locally isotropic) periodic neighbor density, so no geometric
cube/edge/corner correction term is needed anywhere in the normalization.

Default cutoff is `rmax = (sqrt(3)/2) * L` (L = the smallest box
dimension across the group's replicas) -- the cubic box's own
circumradius, which is also exactly the largest r for which 27-image
tiling (a single shell of neighbor images) is guaranteed sufficient. This
script tiles dynamically (`n_shell = ceil(rmax / L)`), so a larger
`--rmax-factor` still works, just at higher cost and -- more importantly
-- increasingly dominated by the box's own periodicity: an atom "seeing"
its own periodic image is a REAL, physical finite-size correlation
artifact of a small periodic cell (not simulation noise), and it starts
showing up as r approaches L. Treat any structure appearing near r ~= L
as a periodicity artifact of this specific box, not bulk liquid
structure, mirroring how CLAUDE.md documents other known caveats in this
project (e.g. the I- shell-definition caveat).

Correctness check built into the design: for any pair whose minimum-image
distance is < L/2, no other periodic image can also be within L/2
(shifting any one coordinate by +-L immediately pushes that image's
distance to >= L/2). So running this script with `--rmax-factor 0.5`
should reproduce `scan.py`'s numbers for the same group almost exactly.

Note: these LAMMPS dump trajectories store UNWRAPPED coordinates
("xu yu zu" -- atoms can sit many box-lengths outside the primary cell
after a long run). Both groups are wrapped into a canonical [0, L) cell
before tiling; without that step the fixed-size image shell would
silently miss the true minimum image for drifted atoms and bias g(r)
low with no error raised (confirmed by an early version of this script:
skipping the wrap gave a NaO g(r) 5-8% low vs scan.py's minimum-image
result over the same r-range).

Expected project layout: identical to scan.py (see that file's docstring)
-- `<project_root>/<Salt>_<Molarity>M_<model>_<replica>/prod-correct/
positions_nvt.lammpstrj`.

Usage:
    python scan_long_rdf.py /path/to/1M/runs --results-dir /path/to/1M/resultsnew-long
    python scan_long_rdf.py /path/to/1M/runs --salts NaCl1 --molarities 1.0
    python scan_long_rdf.py /path/to/1M/runs --rmax-factor 0.5   # sanity-check vs scan.py
"""

import argparse
import re
import sys
from itertools import product
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from scipy.spatial import cKDTree

# --------------------------------------------------------------------------
# Ion / water configuration (verbatim from scan.py, matching this repo's
# existing convention of duplicating rather than importing these tables --
# see scan.py's own comment on this)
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
# Salt-formula parsing (verbatim from scan.py)
# --------------------------------------------------------------------------

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_salt_formula(name: str):
    """Parse a bare binary-salt token like "CaCl2" into
    (cation, anion, anion_stoich)."""
    tokens = [(sym, count) for sym, count in _FORMULA_TOKEN.findall(name) if sym]
    if len(tokens) != 2:
        return None
    (cation, _cation_count), (anion, anion_count) = tokens
    return cation, anion, int(anion_count) if anion_count else 1


# --------------------------------------------------------------------------
# Replica-group discovery (verbatim from scan.py)
# --------------------------------------------------------------------------

_DIRNAME_RE = re.compile(
    r"^(?P<salt>[A-Za-z]+\d*)_(?P<molarity>\d+\.\d+)M_(?P<model>.+)_(?P<replica>\d+)$"
)


def discover_replica_groups(runs_root: Path, traj_rel: str,
                             molarities=None, models=None, salts=None):
    """Walk runs_root and group replica directories by (salt, molarity,
    model). Returns dict[(salt, molarity, model)] -> list of
    {"replica": int, "dir": Path, "traj_path": Path}, restricted to replicas
    whose trajectory file exists, sorted by replica index."""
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
# Box-shape sanity check
# --------------------------------------------------------------------------

def check_orthogonal_cubic(u, label, tol_angle=1.0, tol_length_frac=0.02):
    """Warn (never fail) if the box isn't the orthogonal, roughly-cubic
    shape this tiling method assumes. Mirrors this repo's established
    convention of printing a reason rather than failing silently."""
    Lx, Ly, Lz, alpha, beta, gamma = u.dimensions
    angles_ok = all(abs(a - 90.0) < tol_angle for a in (alpha, beta, gamma))
    lengths = np.array([Lx, Ly, Lz])
    length_ok = (lengths.max() - lengths.min()) / lengths.mean() < tol_length_frac
    if not angles_ok:
        print(f"[{label}] WARNING: box angles are not ~90deg "
              f"(alpha={alpha:.2f}, beta={beta:.2f}, gamma={gamma:.2f}) -- the "
              f"periodic-image tiling here assumes an orthogonal box; results "
              f"may not be valid")
    if not length_ok:
        print(f"[{label}] WARNING: box is not cubic (Lx={Lx:.3f}, Ly={Ly:.3f}, "
              f"Lz={Lz:.3f}) -- rmax is derived from the minimum dimension, "
              f"which is conservative but not the geometrically ideal cutoff "
              f"for a non-cubic box")
    return angles_ok and length_ok


# --------------------------------------------------------------------------
# RDF computation for a single pair via periodic-image tiling, pooling
# blocks across replicas
# --------------------------------------------------------------------------

def compute_pair_rdf_pooled_tiled(universes, type_g1, mass_g1, type_g2, mass_g2,
                                   blocks_per_universe, rmax, nbins, label, out_dir,
                                   save_block_csv, exclude_self=False):
    """universes: list of (replica_idx, mda.Universe).
    blocks_per_universe: list (same order/length as universes) of lists of
    frame-index blocks for that universe.

    Normalization matches MDAnalysis.analysis.rdf.InterRDF._conclude
    exactly (per-block: g(r) = count / (n_frames * shell_vol(r) *
    (N / mean_box_vol))), so downstream code that reads scan.py's CSVs
    can read these unchanged.
    """
    edges = np.linspace(0.0, rmax, nbins + 1)
    r = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * np.pi * np.diff(edges ** 3)

    block_rdfs = []
    block_counter = 0
    for (replica_idx, u), blocks in zip(universes, blocks_per_universe):
        g1 = u.select_atoms(f"type {type_g1}")
        g2 = u.select_atoms(f"type {type_g2}")
        g1.masses = np.full(len(g1), mass_g1)
        g2.masses = np.full(len(g2), mass_g2)
        nA, nB = len(g1), len(g2)
        N = nA * nB
        if exclude_self:
            # matches InterRDF's exclusion_block=(1,1): drop the nA
            # (atom, itself) diagonal pairs from the normalization count
            N -= nA

        for block_frames in blocks:
            if not block_frames:
                continue
            counts = np.zeros(nbins)
            vols = []
            for frame in block_frames:
                u.trajectory[frame]
                vols.append(u.trajectory.ts.volume)
                box = u.dimensions[:3]
                # Dynamic image shell: guaranteed sufficient for any rmax,
                # not just the recommended default (see module docstring).
                n_shell = max(1, int(np.ceil(rmax / box.min())))
                offsets = np.array(
                    list(product(range(-n_shell, n_shell + 1), repeat=3)),
                    dtype=float,
                )
                n_images = len(offsets)
                home_image_idx = int(np.where((offsets == 0).all(axis=1))[0][0])

                # This trajectory format stores UNWRAPPED coordinates
                # (LAMMPS "xu yu zu", confirmed by inspecting the dump
                # header) -- atoms can sit many box-lengths from the
                # primary cell after a long run. Wrap both groups into a
                # single canonical [0, L) cell first; only then is the
                # dynamic image shell above guaranteed to bracket the true
                # minimum image (tiling raw unwrapped positions would
                # silently miss neighbors and bias g(r) low).
                pos1 = np.mod(g1.positions, box)
                pos2 = np.mod(g2.positions, box)
                tiled_pos2 = (pos2[:, None, :] + (offsets * box)[None, :, :]).reshape(-1, 3)
                tree = cKDTree(tiled_pos2)
                neighbor_lists = tree.query_ball_point(pos1, r=rmax)

                for i, neighbors in enumerate(neighbor_lists):
                    if not neighbors:
                        continue
                    neighbors = np.asarray(neighbors, dtype=np.int64)
                    if exclude_self:
                        orig_atom = neighbors // n_images
                        image_idx = neighbors % n_images
                        keep = ~((orig_atom == i) & (image_idx == home_image_idx))
                        neighbors = neighbors[keep]
                        if neighbors.size == 0:
                            continue
                    d = np.linalg.norm(tiled_pos2[neighbors] - pos1[i], axis=1)
                    hist, _ = np.histogram(d, bins=edges)
                    counts += hist

            mean_vol = float(np.mean(vols))
            norm = len(block_frames) * shell_vol * (N / mean_vol)
            with np.errstate(divide="ignore", invalid="ignore"):
                g_block = np.where(norm > 0, counts / norm, 0.0)
            block_rdfs.append(g_block)
            if save_block_csv:
                block_data = np.column_stack((r, g_block))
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
    save_block_csv = job["save_block_csv"]
    rmax_factor = job["rmax_factor"]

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

    cation0 = universes[0][1].select_atoms(f"type {cat['type']}")
    anion0 = universes[0][1].select_atoms(f"type {an['type']}")
    if len(cation0) == 0:
        print(f"[{label}] ERROR: no atoms of type {cat['type']} ({cation}) found -- skipping")
        return job["key"], False
    if len(anion0) == 0:
        print(f"[{label}] ERROR: no atoms of type {an['type']} ({anion}) found -- skipping")
        return job["key"], False

    for rep_idx, u in universes:
        u.trajectory[0]
        check_orthogonal_cubic(u, f"{label} rep{rep_idx}")

    min_dim = min(u.dimensions[:3].min() for _, u in universes)
    rmax = rmax_factor * min_dim
    cubic_rmax_limit = (np.sqrt(3) / 2) * min_dim
    if rmax > cubic_rmax_limit + 1e-9:
        print(f"[{label}] WARNING: --rmax-factor {rmax_factor:.4f} gives rmax="
              f"{rmax:.3f} A, beyond the cubic box's circumradius "
              f"({cubic_rmax_limit:.3f} A, rmax_factor=sqrt(3)/2). Tiling still "
              f"handles this correctly, but structure near/above r~={min_dim:.2f} A "
              f"(the box length) reflects this box's own periodicity, not bulk "
              f"liquid structure -- see module docstring.")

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
        f"rmax_factor = {rmax_factor}",
        f"rmax_A = {rmax}",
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
          f"V={vols.mean():.2f} A^3, rmax={rmax:.3f} A)")

    n_replicas = len(universes)
    blocks_per_replica = max(1, round(n_blocks / n_replicas))
    total_blocks = blocks_per_replica * n_replicas
    print(f"[{label}] {n_replicas} replica(s) -> {blocks_per_replica} block(s) each "
          f"= {total_blocks} total blocks")

    blocks_per_universe = []
    for replica_idx, u in universes:
        num_frames = len(u.trajectory)
        frame_indices = list(range(tstart, num_frames))  # chronological, not shuffled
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

    # Same pair list/rationale as scan.py (water self-pairs included for
    # structure-factor completeness; see that file's comment).
    pairs = [
        (f"{cation}O", cat["type"], cat["mass"], WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"], False),
        (f"{anion}O", an["type"], an["mass"], WATER_CONFIG["O"]["type"], WATER_CONFIG["O"]["mass"], False),
        (f"{cation}{anion}", cat["type"], cat["mass"], an["type"], an["mass"], False),
        (f"{cation}{cation}", cat["type"], cat["mass"], cat["type"], cat["mass"], True),
        (f"{anion}{anion}", an["type"], an["mass"], an["type"], an["mass"], True),
    ]

    print(f"[{label}] computing {len(pairs)} RDF pairs x {total_blocks} pooled blocks "
          f"(rmax={rmax:.3f} A, tiled periodic images)")
    for pair_label, t1, m1, t2, m2, excl in pairs:
        print(f"  [{label}] {pair_label} ...")
        compute_pair_rdf_pooled_tiled(universes, t1, m1, t2, m2, blocks_per_universe,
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
                    "systems past the usual L/2 minimum-image cutoff, using "
                    "periodic-image tiling for cubic/orthogonal boxes.")
    parser.add_argument("project_root",
                         help="Runs directory containing one subfolder per replica "
                              "(e.g. 1M/runs, with dirs named "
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
                         help="Only process these molarities (e.g. 1.0), default: all found")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Only process these model names, default: all found")
    parser.add_argument("--start", type=int, default=0, help="First frame to use, per replica")
    parser.add_argument("--blocks", type=int, default=12,
                         help="Target total number of blocks, distributed evenly across "
                              "the available replicas of each group (default: 12)")
    parser.add_argument("--nbins", type=int, default=200, help="Number of RDF bins")
    parser.add_argument("--rmax-factor", type=float, default=np.sqrt(3) / 2,
                         help="rmax = rmax_factor * (smallest box dimension across "
                              "replicas). Default sqrt(3)/2 ~= 0.8660 is a cubic box's "
                              "circumradius fraction -- the natural upper limit for "
                              "this method with a single shell of periodic images. "
                              "Use 0.5 to reproduce scan.py's old L/2 cutoff as a "
                              "correctness check.")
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
            "save_block_csv": not args.no_block_csv,
            "rmax_factor": args.rmax_factor,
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
