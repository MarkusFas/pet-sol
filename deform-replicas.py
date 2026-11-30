#!/usr/bin/env python3
"""
deform_avg_replicas.py

Post-processes the 4 replica NpT LAMMPS runs of ONE (salt, model) group from the
highconc-final matrix (see run-remote.py) and prepares a follow-up NVT run for each
replica at a single, shared "average" volume computed across all 4 replicas.

This is the multi-replica counterpart of
/home/fasching/PET-SOL/scan/PET-SOL-S-nostress/deform.py: same read log.lammps /
find restart / write lammps-restart.in idea, but instead of each replica keeping its
own separately-estimated equilibrium volume, the 4 replicas of a group are combined
into one target volume with a proper uncertainty, and every replica is deformed onto
that *shared* target.

Intended to be run directly on the cluster, from within the directory that contains
all 36 run subdirectories (i.e. .../highconc-final/runs/), e.g.:

    cd /scratch/fasching/pet-sol/highconc-final/runs
    python3 /home/fasching/PET-SOL/ion_md/deform_avg_replicas.py \\
        --cation Na --anion Cl --anion-stoich 1 --model pet_sol-s-best_nostress \\
        --data-file /scratch/fasching/pet-sol/highconc-final/setup/NaCl1_3.0M.data

This script only reads existing run-directory files and writes lammps-restart.in /
summary / plot files back into those same directories -- it never submits a job.

For each replica directory `<run_name>_<i>/`:
  1. Parse ONLY the last thermo section of log.lammps (the last "Step ..." header
     through the following "Loop time" line) -- this is the NpT production block,
     exactly as in deform.py. No merging with earlier sections (minimization, NVT
     equilibration).
  2. Convert step -> physical time via `dt` (ps/step) relative to the start of that
     section, and average the volume (and density, see below) over the LAST
     `avg_ps` picoseconds of the section (default: last 50 ps of a 150 ps NpT run,
     i.e. after discarding the first 100 ps as equilibration -- see --drop-ps/--avg-ps).
  3. Locate that replica's restart file (prefers restart.npt.final, falls back to
     the highest-numbered restart.prod.<step>).

Across the 4 replicas' window-mean volumes V_i (i=1..4):
  target volume        = mean(V_i)
  target uncertainty   = std(V_i, ddof=1) / sqrt(4)   (SEM across replicas)
  (the raw across-replica std is also reported, for transparency)

Every replica is then deformed from ITS OWN current (last-row) volume onto this
shared target volume, and a replica-specific lammps-restart.in / volume_summary.txt
is written into that replica's own directory. A group-level summary + verification
plot are written into --runs-root.

DENSITY: if the original log.lammps's thermo_style already included a 'density'
column (LAMMPS's own native mass/volume thermo keyword), that is window-averaged
and reported exactly like volume, and is the preferred/most trustworthy source
(computed by LAMMPS itself from actual atom masses -- no assumptions needed here).
If that column is absent (e.g. thermo_style was only "step temp pe etotal press
vol", as in the original run of this matrix), pass --data-file pointing at that
group's initial LAMMPS data file (same composition for all 4 replicas) -- its
Masses and Atoms sections are parsed automatically to get the total system mass,
and the per-type breakdown is printed so you can sanity-check it. If neither a
thermo density column nor --data-file is available, density is simply omitted
(not estimated, not guessed) -- this script never fabricates a density from an
assumed mass.

If any of the 4 replicas is missing log.lammps, has no resolvable NpT thermo
section, or has no resolvable restart file (e.g. still running), this script does
NOT silently proceed with fewer replicas -- it collects every such problem and exits
after reporting all of them together.
"""

import argparse
import glob
import os
import re
import sys
from dataclasses import dataclass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import read as ase_read

# atomic numbers 1..102 as pair_coeff args (matches run-remote.py's templates:
# pair_coeff * * 1 2 3 ... 102, and deform.py)
PAIR_COEFF_LINE = "pair_coeff * * " + " ".join(str(i) for i in range(1, 103))

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No"
)

RESTART_FINAL_NAME = "restart.npt.final"
RESTART_NUMBERED_GLOB = "restart.prod.*"

# --- unit conversion for the mass-based density fallback ---
AMU_TO_G = 1.66053906660e-24     # 1 atomic mass unit, in grams (CODATA)
A3_TO_ML = 1e-24                 # 1 Angstrom^3 = 1e-24 mL (== 1e-24 cm^3)


def density_g_per_mL(mass_amu: float, volume_A3: float) -> float:
    """mass_amu: total system mass in atomic mass units (amu).
    volume_A3: box volume in Angstrom^3.
    Returns density in g/mL (== g/cm3)."""
    mass_g = mass_amu * AMU_TO_G
    volume_mL = volume_A3 * A3_TO_ML
    return mass_g / volume_mL


def total_mass_from_data_file(path, atom_style):
    """Read a LAMMPS data file via ASE and return (total_mass_amu, breakdown),
    where breakdown is {chemical_symbol: (atom_count, mass_amu_per_atom,
    subtotal_mass_amu)} -- for printing so the result can be sanity-checked
    by eye. ASE's masses come from the file's own Masses section, so this is
    accurate as long as --atom-style matches how the file was actually
    written (ASE raises on a genuine style mismatch)."""
    atoms = ase_read(path, format="lammps-data", atom_style=atom_style)
    symbols = atoms.get_chemical_symbols()
    masses = atoms.get_masses()

    breakdown = {}
    for sym, m in zip(symbols, masses):
        count, _, subtotal = breakdown.get(sym, (0, m, 0.0))
        breakdown[sym] = (count + 1, m, subtotal + m)
    breakdown = dict(sorted(breakdown.items()))

    total = float(masses.sum())
    return total, breakdown


# ============================================================================
# Parsing (log.lammps / restart discovery)
# ============================================================================

def parse_last_thermo_section(path):
    """Find the LAST "Step ..." header line in the file and read every row
    after it up to the line starting with "Loop time". Returns a dict mapping
    lower-cased column name (e.g. 'step', 'vol', 'density') to a numpy array.
    """
    with open(path) as f:
        lines = f.readlines()

    last_header_idx = None
    for i, line in enumerate(lines):
        tokens = line.split()
        if tokens and tokens[0] == "Step":
            last_header_idx = i

    if last_header_idx is None:
        raise ValueError(f"No 'Step ...' thermo header found anywhere in {path}")

    header = lines[last_header_idx].split()
    rows = []
    j = last_header_idx + 1
    while j < len(lines):
        line = lines[j]
        if line.strip().startswith("Loop time"):
            break
        t = line.split()
        if not t:
            j += 1
            continue
        try:
            vals = [float(x) for x in t]
        except ValueError:
            j += 1
            continue
        if len(vals) != len(header):
            j += 1
            continue
        rows.append(vals)
        j += 1

    if not rows:
        raise ValueError(
            f"Found the last 'Step ...' header at line {last_header_idx + 1} of {path}, "
            "but no data rows before the following 'Loop time' line."
        )

    arr = np.array(rows)
    return {header[k].lower(): arr[:, k] for k in range(len(header))}


def find_volume_key(block):
    for key in ("volume", "vol"):
        if key in block:
            return key
    raise KeyError("No 'vol'/'Volume' column in this thermo block -- "
                    "check that thermo_style includes vol")


def find_density_key(block):
    """Optional -- returns None if the thermo block has no density column,
    rather than raising (unlike find_volume_key, which is required)."""
    for key in ("density",):
        if key in block:
            return key
    return None


def find_latest_restart(replica_dir):
    """Prefer restart.npt.final (written once, at the very end of the NpT run).
    Otherwise fall back to the highest-numbered restart.prod.<step> found in the
    same directory. Raises FileNotFoundError if neither exists (e.g. the run is
    still going)."""
    final = os.path.join(replica_dir, RESTART_FINAL_NAME)
    if os.path.exists(final):
        return final

    candidates = glob.glob(os.path.join(replica_dir, RESTART_NUMBERED_GLOB))
    numbered = []
    for c in candidates:
        m = re.search(r"\.(\d+)$", os.path.basename(c))
        if m:
            numbered.append((int(m.group(1)), c))
    if not numbered:
        raise FileNotFoundError(
            f"no '{RESTART_FINAL_NAME}' and no '{RESTART_NUMBERED_GLOB}' found in {replica_dir}"
        )
    numbered.sort()
    return numbered[-1][1]


# ============================================================================
# Per-replica processing
# ============================================================================

@dataclass
class ReplicaResult:
    index: int
    directory: str
    step: np.ndarray
    vol: np.ndarray
    window_step: np.ndarray
    window_vol: np.ndarray
    window_mean: float
    window_std: float
    window_sem: float
    restart_path: str
    current_vol: float
    current_step: float
    # density (optional -- None if neither a thermo 'density' column nor
    # --system-mass-amu was available)
    density_source: str | None = None   # "thermo" or "mass_volume"
    window_density_mean: float | None = None
    window_density_std: float | None = None
    window_density_sem: float | None = None
    data_file_mass_amu: float | None = None   # this replica's OWN parsed mass,
                                                # for the cross-replica consistency check


def process_replica(index, replica_dir, dt, drop_ps, avg_ps,
                     data_filename=None, atom_style="atomic"):
    """Raises RuntimeError with a descriptive message on any problem -- never
    returns a partially-valid result."""
    log_path = os.path.join(replica_dir, "log.lammps")
    if not os.path.isdir(replica_dir):
        raise RuntimeError(f"replica {index}: directory not found: {replica_dir}")
    if not os.path.exists(log_path):
        raise RuntimeError(f"replica {index}: no log.lammps in {replica_dir}")

    try:
        block = parse_last_thermo_section(log_path)
        vkey = find_volume_key(block)
        dkey = find_density_key(block)
    except (ValueError, KeyError) as exc:
        raise RuntimeError(f"replica {index}: could not read NpT thermo section from {log_path}: {exc}")

    step = block["step"]
    vol = block[vkey]
    t = (step - step[0]) * dt
    t_start, t_end = float(t[0]), float(t[-1])
    duration = t_end - t_start

    if duration < drop_ps + avg_ps - 1e-9:
        print(
            f"WARNING replica {index}: NpT section is only {duration:.3f} ps long, "
            f"shorter than drop_ps + avg_ps = {drop_ps + avg_ps:.3f} ps -- the "
            f"'drop first {drop_ps} ps' and 'average last {avg_ps} ps' windows "
            f"overlap/do not both hold. Proceeding using only the last {avg_ps} ps "
            f"available; treat this replica's result with caution.",
            file=sys.stderr,
        )

    mask = t >= (t_end - avg_ps)
    window_step = step[mask]
    window_vol = vol[mask]
    if window_vol.size < 2:
        raise RuntimeError(
            f"replica {index}: fewer than 2 thermo rows in the last {avg_ps} ps window "
            f"of {log_path} -- cannot estimate a mean/std."
        )

    window_mean = float(np.mean(window_vol))
    window_std = float(np.std(window_vol, ddof=1))
    window_sem = window_std / np.sqrt(window_vol.size)

    # --- mass for the density fallback: read from THIS replica's own data
    # file, same directory-prepending convention as log.lammps/restart above ---
    data_file_mass_amu = None
    if data_filename is not None:
        data_path = os.path.join(replica_dir, data_filename)
        if not os.path.exists(data_path):
            raise RuntimeError(f"replica {index}: --data-filename '{data_filename}' not found in {replica_dir}")
        try:
            data_file_mass_amu, breakdown = total_mass_from_data_file(data_path, atom_style)
        except Exception as exc:
            raise RuntimeError(f"replica {index}: could not read mass from {data_path}: {exc}")
        print(f"replica {index}: parsed {data_path} -> total mass = {data_file_mass_amu:.4f} amu "
              f"({', '.join(f'{c}x {sym}' for sym, (c, m, s) in breakdown.items())})")

    # --- density: prefer LAMMPS's own thermo 'density' column if present ---
    density_source = None
    window_density_mean = window_density_std = window_density_sem = None
    if dkey is not None:
        dens = block[dkey][mask]
        window_density_mean = float(np.mean(dens))
        window_density_std = float(np.std(dens, ddof=1))
        window_density_sem = window_density_std / np.sqrt(dens.size)
        density_source = "thermo"
    elif data_file_mass_amu is not None:
        # Derive density from the SAME per-row volumes LAMMPS reported, using
        # the fixed (mass doesn't fluctuate) system mass -- not just a single
        # density-at-the-mean-volume number, so the window std/sem are still
        # meaningful (they're volume's std/sem, propagated through mass/V).
        dens = np.array([density_g_per_mL(data_file_mass_amu, v) for v in window_vol])
        window_density_mean = float(np.mean(dens))
        window_density_std = float(np.std(dens, ddof=1))
        window_density_sem = window_density_std / np.sqrt(dens.size)
        density_source = "mass_volume"
    # else: leave all three as None -- no density reported, not guessed.

    try:
        restart_path = find_latest_restart(replica_dir)
    except FileNotFoundError as exc:
        raise RuntimeError(f"replica {index}: {exc}")

    return ReplicaResult(
        index=index,
        directory=replica_dir,
        step=step,
        vol=vol,
        window_step=window_step,
        window_vol=window_vol,
        window_mean=window_mean,
        window_std=window_std,
        window_sem=window_sem,
        restart_path=restart_path,
        current_vol=float(vol[-1]),
        current_step=float(step[-1]),
        density_source=density_source,
        window_density_mean=window_density_mean,
        window_density_std=window_density_std,
        window_density_sem=window_density_sem,
        data_file_mass_amu=data_file_mass_amu,
    )


# ============================================================================
# NVT input generation (adapted from deform.py's write_input)
# ============================================================================

def write_replica_input(args, replica, scale, v_target, v_target_unc):
    restart_basename = os.path.basename(replica.restart_path)
    seed_offset = replica.index * 1000
    seed_deform = args.seed_deform + seed_offset
    seed_equil = args.seed_equil + seed_offset
    seed_prod = args.seed_prod + seed_offset

    nvt_prod_steps = int(round(args.nvt_prod_ps / args.dt))

    text = f"""# Auto-generated by deform_avg_replicas.py -- edit as needed before submitting.
#
# Restarts this replica's NpT trajectory, rescales the box to the GROUP-SHARED
# average volume (mean over all {args.n_replicas} replicas of this salt/model,
# each averaged over its last {args.avg_ps} ps after dropping the first
# {args.drop_ps} ps as equilibration), then runs a short NVT equilibration
# followed by NVT production at {args.target_temp} K (fix nve + fix temp/csvr).
#
# this replica's own window-mean volume : {replica.window_mean:.3f} +/- {replica.window_sem:.3f} A^3 (std {replica.window_std:.3f})
# shared group target volume            : {v_target:.3f} +/- {v_target_unc:.3f} A^3
# volume at this replica's restart point: {replica.current_vol:.3f} A^3
# isotropic linear scale factor          : {scale:.6f}

read_restart {restart_basename}

run_style verlet

# Re-declare the metatomic model: custom/plugin pair styles are not always
# fully restored by read_restart, so it's safest to set this explicitly.
pair_style metatomic &
    {args.model_path} &
    device {args.device}

{PAIR_COEFF_LINE}

neigh_modify one 50000 page 500000 binsize 5.5
neighbor 2.0 bin

variable dt equal {args.dt}
timestep ${{dt}}

thermo 100
thermo_style custom step temp pe etotal press vol density

# ---------------------------------------------------------------------
# Rescale the box to the group-shared target volume
# ---------------------------------------------------------------------
fix fdeform_t all temp/csvr {args.target_temp} {args.target_temp} {args.tdamp} {seed_deform}
fix fdeform_n all nve
fix fdeform all deform 1 x scale {scale:.6f} y scale {scale:.6f} z scale {scale:.6f} remap x units box
run {args.deform_steps}
unfix fdeform
unfix fdeform_n
unfix fdeform_t
write_data lammps_afterdeform.data

# ---------------------------------------------------------------------
# Short NVT equilibration at the fixed (rescaled) volume
# ---------------------------------------------------------------------
fix 1 all temp/csvr {args.target_temp} {args.target_temp} {args.tdamp} {seed_equil}
fix 2 all nve
restart {args.restart_every} restart.nvteq.*
run {args.nvt_equil_steps}
unfix 1
unfix 2
write_data lammps_nvteq.data

# ---------------------------------------------------------------------
# NVT production ({args.nvt_prod_ps} ps)
# ---------------------------------------------------------------------
dump dump_positions all custom 100 positions_nvt.lammpstrj id mass type element xu yu zu vx vy vz
dump_modify dump_positions element {ELEMENTS}
dump_modify dump_positions append yes

dump dump_vel all custom 4 velocities_nvt.bin id mass type element vx vy vz
dump_modify dump_vel element {ELEMENTS}

fix 1 all temp/csvr {args.target_temp} {args.target_temp} {args.tdamp} {seed_prod}
fix 2 all nve
restart {args.restart_every} restart.nvtprod.*
run {nvt_prod_steps}

write_data lammps_nvtprod_final.data
write_restart restart.nvtprod.final
"""
    out_path = os.path.join(replica.directory, "lammps-restart.in")
    with open(out_path, "w") as f:
        f.write(text)
    return out_path


# ============================================================================
# Main
# ============================================================================

def build_run_prefix(args):
    return f"{args.cation}{args.anion}{args.anion_stoich}_{args.molarity}M_{args.model}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-root", default=".",
                   help="directory containing the <run_name>_<replica> subdirectories (default: '.')")
    p.add_argument("--cation", required=True)
    p.add_argument("--anion", required=True)
    p.add_argument("--anion-stoich", required=True, type=int)
    p.add_argument("--molarity", default="3.0",
                   help="as it appears in the run directory name, e.g. '3.0' (default: '3.0')")
    p.add_argument("--model", required=True,
                   help="model stem as used in the run directory name, e.g. pet_sol-s-best_nostress")
    p.add_argument("--n-replicas", type=int, default=4)
    p.add_argument("--models-dir", default="/work/cosmo/fasching/mad-sol/models",
                   help="directory holding <model>.pt on this cluster (default matches run-remote.py)")
    p.add_argument("--device", default="cuda")

    p.add_argument("--drop-ps", type=float, default=100.0,
                   help="picoseconds dropped from the start of the NpT section as equilibration (default 100)")
    p.add_argument("--avg-ps", type=float, default=50.0,
                   help="picoseconds at the END of the NpT section averaged for the volume (default 50)")

    p.add_argument("--data-filename", default=None,
                   help="Filename (not full path) of the initial LAMMPS data file, "
                        "expected inside EACH replica's own directory alongside "
                        "log.lammps -- e.g. 'system.data'. Read via ASE "
                        "(ase.io.read(..., format='lammps-data')) to get total system "
                        "mass, for density = mass/volume, only used if the original "
                        "log.lammps's thermo_style did not already include a 'density' "
                        "column. Since all replicas of a group share one composition, "
                        "the parsed mass is cross-checked for agreement across all "
                        "replicas -- a mismatch aborts rather than silently averaging "
                        "over what might be inconsistent systems. Omit entirely to skip "
                        "density reporting if neither source is available.")
    p.add_argument("--atom-style", default="atomic",
                   help="LAMMPS atom_style used in --data-filename, passed straight "
                        "through to ASE's lammps-data reader (default: full)")

    p.add_argument("--target-temp", type=float, default=330.0)
    p.add_argument("--tdamp", type=float, default=0.05)
    p.add_argument("--dt", type=float, default=0.0005, help="ps/step (default 0.0005 = 0.5 fs)")
    p.add_argument("--deform-steps", type=int, default=5000)
    p.add_argument("--nvt-equil-steps", type=int, default=20000)
    p.add_argument("--nvt-prod-ps", type=float, default=500.0,
                   help="NVT production length in picoseconds (default 500 ps)")
    p.add_argument("--restart-every", type=int, default=5000)

    p.add_argument("--seed-deform", type=int, default=12345)
    p.add_argument("--seed-equil", type=int, default=23456)
    p.add_argument("--seed-prod", type=int, default=34567)

    args = p.parse_args()
    args.model_path = os.path.join(args.models_dir, f"{args.model}.pt")

    run_prefix = build_run_prefix(args)
    replica_dirs = [
        os.path.join(args.runs_root, f"{run_prefix}_{i}")
        for i in range(args.n_replicas)
    ]

    print(f"=== {run_prefix} ({args.n_replicas} replicas) ===")

    results = []
    errors = []
    for i, replica_dir in enumerate(replica_dirs):
        try:
            r = process_replica(i, replica_dir, args.dt, args.drop_ps, args.avg_ps,
                                 data_filename=args.data_filename, atom_style=args.atom_style)
            results.append(r)
            dens_str = ""
            if r.window_density_mean is not None:
                dens_str = (f"; density = {r.window_density_mean:.4f} +/- "
                            f"{r.window_density_sem:.4f} g/mL [{r.density_source}]")
            print(f"replica {i}: window mean = {r.window_mean:.3f} +/- {r.window_sem:.3f} A^3 "
                  f"(std {r.window_std:.3f}, n={r.window_vol.size}); "
                  f"restart = {os.path.basename(r.restart_path)}{dens_str}")
        except RuntimeError as exc:
            errors.append(str(exc))

    if errors:
        print(f"\n{len(errors)}/{args.n_replicas} replica(s) could not be processed for "
              f"{run_prefix} -- refusing to average fewer than {args.n_replicas} replicas:",
              file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)

    # --- cross-replica mass consistency check --- all 4 replicas of a group
    # share one composition, so their independently-parsed data-file masses
    # should agree exactly (same arithmetic on files that should be
    # composition-identical). A mismatch here is a real red flag -- e.g.
    # replica directories accidentally mixed between different salt/model
    # groups -- and is treated as fatal rather than averaged over silently.
    if args.data_filename is not None:
        masses = [r.data_file_mass_amu for r in results]
        m0 = masses[0]
        rel_diffs = [abs(m - m0) / m0 for m in masses]
        if max(rel_diffs) > 1e-6:
            print(f"\nERROR: replicas of {run_prefix} do NOT agree on system mass parsed "
                  f"from --data-filename '{args.data_filename}' -- refusing to proceed:",
                  file=sys.stderr)
            for r, m in zip(results, masses):
                print(f"  replica {r.index}: {m:.6f} amu ({r.directory})", file=sys.stderr)
            print("This usually means the replica directories don't actually share the "
                  "same composition (mixed-up groups?) -- check before rerunning.",
                  file=sys.stderr)
            sys.exit(1)
        print(f"\nmass consistency check passed: all {len(results)} replicas agree on "
              f"{m0:.4f} amu (parsed independently from each replica's own {args.data_filename})")

    replica_means = np.array([r.window_mean for r in results])
    v_target = float(np.mean(replica_means))
    v_target_std = float(np.std(replica_means, ddof=1))
    v_target_unc = v_target_std / np.sqrt(len(replica_means))

    print(f"\ncombined target volume ({len(results)} replicas): "
          f"{v_target:.3f} +/- {v_target_unc:.3f} A^3 (across-replica std {v_target_std:.3f})")

    # ---- combined target density: same "average the 4 replica means, SEM
    # across replicas" treatment as volume, using whichever source each
    # replica used (all 4 replicas of one group use the same source, since
    # it depends only on how the run was set up / whether --system-mass-amu
    # was given -- not on the replica index) ----
    v_target_density = v_target_density_std = v_target_density_unc = None
    density_source = results[0].density_source if results else None
    if density_source is not None and all(r.window_density_mean is not None for r in results):
        dens_means = np.array([r.window_density_mean for r in results])
        v_target_density = float(np.mean(dens_means))
        v_target_density_std = float(np.std(dens_means, ddof=1))
        v_target_density_unc = v_target_density_std / np.sqrt(len(dens_means))
        print(f"combined target density ({len(results)} replicas): "
              f"{v_target_density:.4f} +/- {v_target_density_unc:.4f} g/mL "
              f"(across-replica std {v_target_density_std:.4f}) [{density_source}]")
    else:
        print("combined target density: not computed (no thermo 'density' column and "
              "no --data-file given)")

    # ---- per-replica lammps-restart.in + volume_summary.txt ----
    for r in results:
        scale = (v_target / r.current_vol) ** (1.0 / 3.0)
        out_in = write_replica_input(args, r, scale, v_target, v_target_unc)

        summary_path = os.path.join(r.directory, "volume_summary.txt")
        with open(summary_path, "w") as f:
            f.write(
                "replica_index {}\n"
                "this_replica_window_mean_volume_A3 {:.6f}\n"
                "this_replica_window_std_A3 {:.6f}\n"
                "this_replica_window_sem_A3 {:.6f}\n"
                "this_replica_window_n_points {}\n"
                "group_target_volume_A3 {:.6f}\n"
                "group_target_uncertainty_sem_A3 {:.6f}\n"
                "group_target_std_across_replicas_A3 {:.6f}\n"
                "group_n_replicas {}\n"
                "restart_file {}\n"
                "last_logged_step {}\n"
                "volume_at_restart_A3 {:.6f}\n"
                "isotropic_scale_factor {:.6f}\n"
                "drop_ps {}\n"
                "avg_ps {}\n".format(
                    r.index, r.window_mean, r.window_std, r.window_sem, r.window_vol.size,
                    v_target, v_target_unc, v_target_std, len(results),
                    os.path.basename(r.restart_path), r.current_step, r.current_vol, scale,
                    args.drop_ps, args.avg_ps,
                )
            )
            if r.window_density_mean is not None:
                f.write(
                    "density_source {}\n"
                    "this_replica_window_mean_density_g_per_mL {:.6f}\n"
                    "this_replica_window_std_density_g_per_mL {:.6f}\n"
                    "this_replica_window_sem_density_g_per_mL {:.6f}\n".format(
                        r.density_source, r.window_density_mean,
                        r.window_density_std, r.window_density_sem,
                    )
                )
                if v_target_density is not None:
                    f.write(
                        "group_target_density_g_per_mL {:.6f}\n"
                        "group_target_density_uncertainty_sem_g_per_mL {:.6f}\n"
                        "group_target_density_std_across_replicas_g_per_mL {:.6f}\n".format(
                            v_target_density, v_target_density_unc, v_target_density_std,
                        )
                    )
        print(f"replica {r.index}: wrote {out_in} and {summary_path} "
              f"(scale factor {scale:.6f})")

    # ---- group-level summary ----
    group_summary_path = os.path.join(args.runs_root, f"{run_prefix}_volume_summary.txt")
    with open(group_summary_path, "w") as f:
        f.write(f"# group: {run_prefix}\n")
        f.write(f"# drop_ps={args.drop_ps} avg_ps={args.avg_ps} dt={args.dt}\n")
        for r in results:
            f.write(f"replica_{r.index}_window_mean_volume_A3 {r.window_mean:.6f}\n")
            f.write(f"replica_{r.index}_window_std_A3 {r.window_std:.6f}\n")
            f.write(f"replica_{r.index}_window_sem_A3 {r.window_sem:.6f}\n")
            if r.window_density_mean is not None:
                f.write(f"replica_{r.index}_window_mean_density_g_per_mL {r.window_density_mean:.6f}\n")
                f.write(f"replica_{r.index}_window_sem_density_g_per_mL {r.window_density_sem:.6f}\n")
        f.write(f"combined_target_volume_A3 {v_target:.6f}\n")
        f.write(f"combined_target_uncertainty_sem_A3 {v_target_unc:.6f}\n")
        f.write(f"combined_std_across_replicas_A3 {v_target_std:.6f}\n")
        if v_target_density is not None:
            f.write(f"density_source {density_source}\n")
            f.write(f"combined_target_density_g_per_mL {v_target_density:.6f}\n")
            f.write(f"combined_target_density_uncertainty_sem_g_per_mL {v_target_density_unc:.6f}\n")
            f.write(f"combined_target_density_std_across_replicas_g_per_mL {v_target_density_std:.6f}\n")
    print(f"\nwrote group summary -> {group_summary_path}")

    # ---- group-level verification plot ----
    ncols = 2
    nrows = int(np.ceil(len(results) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    for r in results:
        ax = axes[r.index // ncols][r.index % ncols]
        ax.plot(r.step, r.vol, lw=0.8, color="tab:blue")
        ax.axvspan(r.window_step[0], r.window_step[-1], color="tab:orange", alpha=0.15,
                   label=f"avg. window (last {args.avg_ps:g} ps)")
        ax.axhline(r.window_mean, color="tab:green", ls=":",
                   label=f"replica mean = {r.window_mean:.1f}")
        ax.axhline(v_target, color="tab:red", ls="--",
                   label=f"group target = {v_target:.1f}")
        ax.axhspan(v_target - v_target_unc, v_target + v_target_unc, color="tab:red", alpha=0.1)
        ax.set_title(f"replica {r.index}")
        ax.set_xlabel("step")
        ax.set_ylabel(r"volume [$\mathrm{\AA}^3$]")
        ax.legend(fontsize=7)
    for j in range(len(results), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    title = (f"{run_prefix}: target = {v_target:.2f} +/- {v_target_unc:.2f} "
             f"$\\mathrm{{\\AA}}^3$ (std {v_target_std:.2f})")
    if v_target_density is not None:
        title += (f"\ndensity target = {v_target_density:.4f} +/- {v_target_density_unc:.4f} g/mL "
                  f"(std {v_target_density_std:.4f}) [{density_source}]")
    fig.suptitle(title)
    fig.tight_layout()
    plot_path = os.path.join(args.runs_root, f"{run_prefix}_volume_check.png")
    fig.savefig(plot_path, dpi=150)
    print(f"wrote group verification plot -> {plot_path}")


if __name__ == "__main__":
    main()
