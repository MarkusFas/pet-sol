#!/usr/bin/env python3
"""
Cross-check of diffusivity.py's cepstral self-diffusion estimate against the
true, natively-dumped LAMMPS velocities in `prod-correct/velocities_nvt.bin`
(binary `dump custom ... id mass type element vx vy vz`, every 4 steps x
0.5 fs = 2 fs), instead of the 50 fs (100 steps) cadence of the vx/vy/vz
columns already carried by `positions_nvt.lammpstrj` that diffusivity.py
uses. diffusivity.py's own module docstring already flags 50 fs as a
"project standard structural-dump cadence, not a dedicated high-frequency
velocity dump" -- this script is the direct test of whether that under-
resolves the cepstral estimate.

IMPORTANT CAVEAT ON WINDOW LENGTH: `velocities_nvt.bin` is NOT append-mode
across LAMMPS restarts the way `positions_nvt.lammpstrj` is -- every
requeue/restart of a replica's `prod-correct` run reopens (overwrites) this
file, so what is on disk today is only the *last* restart segment, not the
full production trajectory. Per-replica coverage as of this writing ranges
from ~4 ps to ~44 ps (vs. up to ~143 ps for the position dump used
elsewhere in this project) -- see the printed per-replica `available_ps`.
This means a naive "hi-res D vs. the Section 2 combined D" comparison would
conflate two different effects (sampling rate AND window length/location).
To isolate the sampling-rate question specifically, this script instead
builds its own matched-window comparison from the SAME underlying 2 fs
velocity data: (a) the native 2 fs series, and (b) every 25th frame of that
same series (2 fs x 25 = 50 fs), covering the *identical* physical time
window and atoms. Any D difference between (a) and (b) is attributable to
sampling rate/aliasing alone, not to trajectory length or location.

Binary format notes (reverse-engineered from the file directly, not from
LAMMPS docs, since the "element" keyword's binary encoding is undocumented
behavior): LAMMPS cannot write a string column in a binary dump, so
`element` here is silently written as the atomic number (a float) --
identical to `type` in this project's dumps, since atom types are set equal
to atomic number (Na=11, Cl=17, Ca=20, Cs=55, O=8, H=1, confirmed against
`ION_CONFIG`/`WATER_O_TYPE` in diffusivity.py). ASE's own
`ase.io.lammpsrun.read_lammps_dump_binary` assumes `element` is a string
(`dtype('U10')`) and would misparse this file, so a bespoke binary parser is
used here rather than ASE. The per-atom columns are `id mass type element
vx vy vz` (confirmed via this format's self-describing embedded column
string, LAMMPS binary dump revision 2); raw velocities are in LAMMPS metal
units (Angstrom/ps) and are converted to Angstrom/fs by x1e-3 -- verified
directly against `diffusivity.py`'s ASE-based Angstrom/fs conversion of the
same physical atom/frame from `positions_nvt.lammpstrj` (agreement to all
printed digits).

Reuses `diffusivity.py`'s `compute_replica_D` (same sportran
`GenericCurrent` cepstral call), `combine_replicas` (same inverse-variance
combination across replicas) and `discover_replica_groups`/
`parse_salt_formula`/`ION_CONFIG`/`WATER_O_TYPE`/`FACTOR_BY_UNIT` verbatim,
so results are numerically comparable to Section 2's methodology --
importing rather than duplicating deliberately, unlike this project's usual
per-script self-containment convention, precisely because being the *same*
code for the cepstral step is the point of a cross-check.

Usage:
    python diffusivity_velocity_bin.py /path/to/high-conc/runs \
        --results-dir 1M/results --molarities 1.0
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diffusivity import (
    compute_replica_D, combine_replicas, discover_replica_groups,
    parse_salt_formula, ION_CONFIG, WATER_O_TYPE, FACTOR_BY_UNIT, DEFAULT_UNIT,
)

NATIVE_DT_FS = 2.0          # 4 steps x 0.5 fs
SUBSAMPLE_STRIDE = 25       # 25 x 2 fs = 50 fs, matching diffusivity.py's --frame-dt-fs
MATCHED_DT_FS = NATIVE_DT_FS * SUBSAMPLE_STRIDE

RAW_VEL_TO_ANGSTROM_PER_FS = 1.0e-3  # LAMMPS metal units: A/ps -> A/fs


# --------------------------------------------------------------------------
# Binary dump parsing (LAMMPS "dump custom ... file.bin", revision-2 format)
# --------------------------------------------------------------------------

def _read_scalar(fd, fmt):
    n = struct.calcsize(fmt)
    b = fd.read(n)
    if len(b) != n:
        raise EOFError
    return struct.unpack(fmt, b)[0]


def _read_frame_header(fd):
    """Returns (timestep, n_atoms, size_one, colnames). Raises EOFError at
    end of file. Only the pre-29Oct2020 old format (no magic string) and the
    revision>=2 new format (used by every file in this project) are
    handled; anything else raises ValueError rather than silently
    mis-parsing."""
    ntimestep = _read_scalar(fd, "=q")
    magic_string = None
    revision = 1
    if ntimestep < 0:
        magic_len = -ntimestep
        magic_string = fd.read(magic_len)
        _read_scalar(fd, "=i")  # endianness flag (host-endian assumed)
        revision = _read_scalar(fd, "=i")
        ntimestep = _read_scalar(fd, "=q")

    n_atoms = _read_scalar(fd, "=q")
    triclinic = _read_scalar(fd, "=i")
    fd.read(struct.calcsize("=6i"))  # boundary flags
    if triclinic == 0:
        fd.read(struct.calcsize("=6d"))
    elif triclinic == 1:
        fd.read(struct.calcsize("=6d"))
        fd.read(struct.calcsize("=3d"))
    else:
        raise ValueError(f"unsupported/unhandled triclinic flag {triclinic}")

    size_one = _read_scalar(fd, "=i")
    colnames = None
    if magic_string is not None and revision > 1:
        units_len = _read_scalar(fd, "=i")
        if units_len > 0:
            fd.read(units_len)
        flag = fd.read(1)
        if flag != b"\x00":
            fd.read(8)
        cols_len = _read_scalar(fd, "=i")
        colnames = fd.read(cols_len).decode().split()

    nchunk = _read_scalar(fd, "=i")
    if nchunk != 1:
        raise ValueError(f"unhandled nchunk={nchunk} (expected 1 for every "
                          f"file in this project)")
    return ntimestep, n_atoms, size_one, colnames


def read_species_velocities_bin(path, species_symbols):
    """species_symbols: dict species_name -> element symbol (e.g. {"cation":
    "Na", "anion": "Cl", "water": "O"}). Streams the binary dump frame by
    frame, slicing out only the requested species' vx/vy/vz per frame
    (rather than retaining every atom's full row for every frame) to keep
    peak memory to O(n_species_atoms x n_frames) instead of O(n_atoms_total
    x n_frames).

    Returns (dict species_name -> (vel array (nfr, nsel, 3) in Angstrom/fs,
    nsel), nfr, available_ps). A species with zero matching atoms gets
    (None, 0).
    """
    per_species_frames = {name: [] for name in species_symbols}
    ts_first = None
    ts_last = None
    nfr = 0

    with open(path, "rb") as fd:
        while True:
            try:
                ts, n_atoms, size_one, colnames = _read_frame_header(fd)
            except EOFError:
                break
            if colnames is None:
                raise ValueError(f"{path}: binary dump has no embedded "
                                  f"column-name string (old pre-rev2 format) "
                                  f"-- cannot identify columns safely")
            n_data = _read_scalar(fd, "=i")
            if n_data != n_atoms * size_one:
                raise ValueError(f"{path}: chunk size {n_data} != "
                                  f"n_atoms*size_one ({n_atoms}*{size_one})")
            raw = fd.read(n_data * 8)
            if len(raw) != n_data * 8:
                raise EOFError
            arr = np.frombuffer(raw, dtype="<f8").reshape(n_atoms, size_one)

            id_idx = colnames.index("id")
            order = np.argsort(arr[:, id_idx])
            arr = arr[order]

            if ts_first is None:
                ts_first = ts
                elem_idx = colnames.index("element")
                z = arr[:, elem_idx]
                vx_idx, vy_idx, vz_idx = (colnames.index(c) for c in ("vx", "vy", "vz"))
                sel_by_species = {}
                for name, sym in species_symbols.items():
                    target_z = ION_CONFIG.get(sym) if sym != "O" else WATER_O_TYPE
                    if target_z is None:
                        sel_by_species[name] = np.array([], dtype=int)
                        continue
                    sel_by_species[name] = np.where(z == target_z)[0]
            ts_last = ts

            for name, sel in sel_by_species.items():
                if sel.size == 0:
                    continue
                per_species_frames[name].append(
                    arr[sel][:, (vx_idx, vy_idx, vz_idx)] * RAW_VEL_TO_ANGSTROM_PER_FS)
            nfr += 1

    available_ps = (ts_last - ts_first) * 0.0005 if nfr > 1 else 0.0

    out = {}
    for name, frames in per_species_frames.items():
        if not frames:
            out[name] = (None, 0)
            continue
        vel = np.stack(frames, axis=0)  # (nfr, nsel, 3)
        out[name] = (vel, vel.shape[1])
    return out, nfr, available_ps


# --------------------------------------------------------------------------
# Per-group processing
# --------------------------------------------------------------------------

def process_group(key, replicas, results_root, unit, min_frames_native):
    salt, molarity, model = key
    label = f"{salt}_{molarity}M_{model}"
    cation, anion, _ = parse_salt_formula(salt)
    species_symbols = {"cation": cation, "anion": anion, "water": "O"}

    out_dir = results_root / model / f"{salt}_{molarity}M"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_species_native = {name: [] for name in species_symbols}
    per_species_matched = {name: [] for name in species_symbols}

    for rep in replicas:
        replica_idx = rep["replica"]
        bin_path = rep["dir"] / "prod-correct" / "velocities_nvt.bin"
        if not bin_path.exists():
            print(f"[{label}] replica {replica_idx}: no velocities_nvt.bin "
                  f"-- skipping (not every replica/restart segment has one)")
            continue
        print(f"[{label}] replica {replica_idx}: reading {bin_path}")
        try:
            vel_by_species, nfr, available_ps = read_species_velocities_bin(
                bin_path, species_symbols)
        except Exception as exc:
            print(f"[{label}] replica {replica_idx}: ERROR reading {bin_path}: "
                  f"{exc} -- skipping")
            continue

        if nfr < min_frames_native:
            print(f"[{label}] replica {replica_idx}: only {nfr} native-cadence "
                  f"frames ({available_ps:.2f} ps) -- below --min-frames-native "
                  f"{min_frames_native}, skipping this replica entirely")
            continue

        for name, sym in species_symbols.items():
            vel, nsel = vel_by_species[name]
            if vel is None:
                print(f"[{label}] replica {replica_idx}: no atoms of species "
                      f"'{name}' ({sym}) found in binary dump -- skipping")
                continue

            nfr_matched = vel.shape[0] // SUBSAMPLE_STRIDE
            if nfr_matched < 10:
                print(f"[{label}] replica {replica_idx} species {name}: "
                      f"matched-window subsample too short ({nfr_matched} "
                      f"frames) -- skipping this species/replica")
                continue
            vel_matched = vel[:nfr_matched * SUBSAMPLE_STRIDE:SUBSAMPLE_STRIDE]

            r_native = compute_replica_D(vel, NATIVE_DT_FS, unit=unit)
            r_matched = compute_replica_D(vel_matched, MATCHED_DT_FS, unit=unit)

            r_native.update({"replica": replica_idx, "species_symbol": sym,
                              "available_ps": available_ps, "too_short": False})
            r_matched.update({"replica": replica_idx, "species_symbol": sym,
                               "available_ps": nfr_matched * MATCHED_DT_FS / 1000.0,
                               "too_short": False})

            per_species_native[name].append(r_native)
            per_species_matched[name].append(r_matched)

            print(f"[{label}] replica {replica_idx} {name} ({sym}): "
                  f"available={available_ps:.2f} ps, "
                  f"D_cepstral[2fs, n={vel.shape[0]}]="
                  f"{r_native['D_cepstral']}, "
                  f"D_cepstral[50fs-matched, n={nfr_matched}]="
                  f"{r_matched['D_cepstral']}")

    import csv

    def write_csvs(per_species, tag):
        per_replica_rows = []
        for name, rows in per_species.items():
            for r in rows:
                per_replica_rows.append({
                    "species": name, "symbol": r["species_symbol"], "replica": r["replica"],
                    "n_frames": r["n_frames"], "n_atoms": r["n_atoms"],
                    "available_ps": r["available_ps"],
                    f"D_cepstral_{unit}": r["D_cepstral"], f"D_cepstral_err_{unit}": r["D_cepstral_err"],
                    f"D_vacf_{unit}": r.get("D_vacf"), "D_vacf_physical": r.get("D_vacf_physical"),
                })
        if per_replica_rows:
            path = out_dir / f"diffusivity_velbin_{tag}_per_replica.csv"
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(per_replica_rows[0].keys()))
                w.writeheader()
                w.writerows(per_replica_rows)

        summary_rows = []
        for name, rows in per_species.items():
            if not rows:
                empty = combine_replicas([])
                empty["species"] = name
                empty["symbol"] = species_symbols[name]
                empty["unit"] = unit
                summary_rows.append(empty)
                continue
            combined = combine_replicas(rows)
            combined["species"] = name
            combined["symbol"] = species_symbols[name]
            combined["unit"] = unit
            summary_rows.append(combined)
        fieldnames = ["species", "symbol", "unit",
                      "n_replicas_used_cepstral", "replica_indices_used_cepstral",
                      "D_cepstral_combined", "D_cepstral_combined_err",
                      "D_cepstral_replica_mean", "D_cepstral_replica_std",
                      "cepstral_inconsistent_across_replicas",
                      "D_vacf_mean", "D_vacf_std", "n_vacf_physical"]
        path = out_dir / f"diffusivity_velbin_{tag}_summary.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(summary_rows)
        return {row["species"]: row for row in summary_rows}

    native_summary = write_csvs(per_species_native, "native2fs")
    matched_summary = write_csvs(per_species_matched, "matched50fs")
    print(f"[{label}] done -> {out_dir}")
    return key, native_summary, matched_summary


def main():
    parser = argparse.ArgumentParser(
        description="Cross-check diffusivity.py's cepstral D against native "
                    "2 fs LAMMPS-dumped velocities (velocities_nvt.bin), "
                    "isolating the sampling-rate effect via a matched-window "
                    "50 fs subsample of the same data.")
    parser.add_argument("project_root")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--salts", nargs="+", default=None)
    parser.add_argument("--molarities", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--min-frames-native", type=int, default=250,
                         help="Minimum native (2 fs) frames required to attempt "
                              "cepstral analysis on a replica (default: 250, "
                              "i.e. 0.5 ps -- purely a crash guard, not a "
                              "convergence claim)")
    parser.add_argument("--unit", default=DEFAULT_UNIT, choices=list(FACTOR_BY_UNIT))
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    results_root = Path(args.results_dir).resolve()
    results_root.mkdir(parents=True, exist_ok=True)

    groups = discover_replica_groups(project_root, "prod-correct/positions_nvt.lammpstrj",
                                      molarities=args.molarities, models=args.models,
                                      salts=args.salts)
    if not groups:
        print("No (salt, molarity, model) groups found.")
        sys.exit(1)

    print(f"Found {len(groups)} group(s)\n")
    all_results = []
    for key, reps in groups.items():
        all_results.append(process_group(key, reps, results_root, args.unit,
                                          args.min_frames_native))

    print(f"\nDone. Processed {len(all_results)} group(s).")


if __name__ == "__main__":
    main()
