#!/usr/bin/env python3
"""
Verify that each replica of every (salt, molarity, model) group was actually
run from a distinct configuration/seed -- not duplicated data.

Three independent RNG streams need to differ across replicas for them to be
statistically independent: packmol's initial packing seed, LAMMPS's
initial-velocity seed, and LAMMPS's thermostat-noise seed. This walks
`3M/runs/`, parses those three values out of each replica's `packmol.inp`
and `in.lammps`, and asserts all values are pairwise distinct within each
group. Prints a PASS/FAIL table; never silently assumes independence.

Usage:
    python check_replica_seeds.py /path/to/3M/runs
"""

import argparse
import re
import sys
from pathlib import Path

_DIRNAME_RE = re.compile(
    r"^(?P<salt>[A-Za-z]+\d*)_(?P<molarity>\d+\.\d+)M_(?P<model>.+)_(?P<replica>\d+)$"
)

_PACKMOL_SEED_RE = re.compile(r"^\s*seed\s+(-?\d+)", re.MULTILINE)
_VELOCITY_SEED_RE = re.compile(r"^\s*velocity\s+\S+\s+create\s+\S+\s+(\d+)", re.MULTILINE)
_THERMOSTAT_SEED_RE = re.compile(r"^\s*fix\s+\S+\s+\S+\s+temp/csvr\s+\S+\s+\S+\s+\S+\s+(\d+)", re.MULTILINE)


def extract_seeds(replica_dir: Path):
    """Returns dict with packmol_seed, velocity_seed, thermostat_seed (any
    may be None if the file/pattern wasn't found -- reported, not hidden)."""
    seeds = {"packmol_seed": None, "velocity_seed": None, "thermostat_seed": None}

    packmol_inp = replica_dir / "packmol.inp"
    if packmol_inp.exists():
        m = _PACKMOL_SEED_RE.search(packmol_inp.read_text())
        if m:
            seeds["packmol_seed"] = int(m.group(1))

    in_lammps = replica_dir / "in.lammps"
    if in_lammps.exists():
        text = in_lammps.read_text()
        m = _VELOCITY_SEED_RE.search(text)
        if m:
            seeds["velocity_seed"] = int(m.group(1))
        m = _THERMOSTAT_SEED_RE.search(text)
        if m:
            seeds["thermostat_seed"] = int(m.group(1))

    return seeds


def discover_all_replica_dirs(runs_root: Path):
    """Groups ALL replica directories (regardless of whether a trajectory
    exists yet) by (salt, molarity, model) -- this check is about
    seed/config independence, which is meaningful even for the 1.0M
    matrix that hasn't been run yet."""
    groups = {}
    for child in sorted(runs_root.iterdir()):
        if not child.is_dir():
            continue
        m = _DIRNAME_RE.match(child.name)
        if not m:
            continue
        key = (m.group("salt"), m.group("molarity"), m.group("model"))
        groups.setdefault(key, []).append({"replica": int(m.group("replica")), "dir": child})
    for reps in groups.values():
        reps.sort(key=lambda r: r["replica"])
    return groups


def check_group(key, reps):
    salt, molarity, model = key
    label = f"{salt}_{molarity}M_{model}"

    rows = []
    for rep in reps:
        seeds = extract_seeds(rep["dir"])
        rows.append({"replica": rep["replica"], **seeds})

    problems = []
    for field in ("packmol_seed", "velocity_seed", "thermostat_seed"):
        values = [r[field] for r in rows]
        missing = [r["replica"] for r, v in zip(rows, values) if v is None]
        if missing:
            problems.append(f"{field} missing for replica(s) {missing}")
            continue
        if len(set(values)) != len(values):
            dupes = [v for v in values if values.count(v) > 1]
            problems.append(f"{field} NOT all distinct: {values} (duplicated: {sorted(set(dupes))})")

    status = "PASS" if not problems else "FAIL"
    print(f"[{status}] {label} ({len(reps)} replica(s))")
    for r in rows:
        print(f"    replica {r['replica']}: packmol_seed={r['packmol_seed']} "
              f"velocity_seed={r['velocity_seed']} thermostat_seed={r['thermostat_seed']}")
    for p in problems:
        print(f"    PROBLEM: {p}")

    return status == "PASS"


def main():
    parser = argparse.ArgumentParser(
        description="Verify each replica of every (salt, molarity, model) group used "
                    "a distinct packmol/velocity-init/thermostat seed.")
    parser.add_argument("project_root", help="Runs directory (e.g. 3M/runs)")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if not project_root.is_dir():
        print(f"Project root not found: {project_root}")
        sys.exit(1)

    groups = discover_all_replica_dirs(project_root)
    if not groups:
        print("No replica directories found (expected names like "
              "<Salt>_<Molarity>M_<model>_<replica>).")
        sys.exit(1)

    print(f"Found {len(groups)} group(s)\n")
    results = [check_group(key, reps) for key, reps in groups.items()]

    n_pass = sum(results)
    n_fail = len(results) - n_pass
    print(f"\n{n_pass}/{len(results)} group(s) PASS, {n_fail} FAIL")
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
