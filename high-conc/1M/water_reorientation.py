#!/usr/bin/env python3
"""
Water O-H bond-vector reorientational correlation function C2(t) =
<P2(cos theta(t))>, P2(x) = (3x^2-1)/2, bulk vs. first-shell-of-any-ion,
for the high-concentration salt systems -- the dynamical complement to
hbond-final.py's H-bond correlation functions, using the SAME shell-cutoff
convention (mrt_water_exchange.determine_shell_cutoff) and the same
pool-numerator-and-denominator-before-dividing (Luzar-Chandler-style)
ensemble estimator, generalized from a boolean H-bond indicator to a
continuous P2 projection.

Shell definition: a water molecule is "in shell" at frame t if its oxygen
is within cutoff of EITHER the cation or the anion (first-shell cutoffs
from determine_shell_cutoff, same as hbond-final.py); otherwise "bulk".
In addition, cation_shell / anion_shell (oxygen within the cutoff of the
cation / anion at the origin, as hbond-final.py) are written so the two ions
can be told apart; "shell" and "bulk" are unchanged. --shell-cutoff minimum
uses the first RDF minimum instead of the first inflection (whole first shell).

Compute-cost note (see this script's own development): a naive O(T^2)
per-molecule correlation (T ~ 20000 frames/replica) is infeasible. This
uses (a) --step to subsample frames for the trajectory itself, (b)
--origin-stride to subsample which frames serve as time origins t0
(consecutive origins are highly redundant given the fine native frame
spacing), and (c) --max-lag-ps to bound the lag axis to a range wide
enough to capture the decay (bulk water reorientation tau ~ 2-3 ps; ion-
shell water is slower but still expected to decay within ~10-20 ps) rather
than the full trajectory -- turning an infeasible O(T^2) problem into a
bounded, fully-vectorized-per-lag O(max_lag * n_origins * n_molecules)
one. Both O-H bonds of each water molecule are pooled as independent
reorientation traces (doubles the effective sample size).

Usage:
    python water_reorientation.py ../runs --results-dir resultsnew --rdf-cutoff-dir resultsnew
    python water_reorientation.py ../runs --salts NaCl1 --molarities 1.0 --step 2 --origin-stride 10 --max-lag-ps 15
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mrt_water_exchange as mwe

FRAME_DT = 0.05  # ps between consecutive saved trajectory frames (100 steps x 0.5 fs) -- same as hbond-final.py
ION_ATOM_TYPE = {"Na": 11, "Ca": 20, "Cs": 55, "Cl": 17, "Mg": 12}
O_TYPE, H_TYPE = 8, 1
POPULATIONS = ("shell", "bulk", "cation_shell", "anion_shell")

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_salt_formula(name: str):
    tokens = [(sym, count) for sym, count in _FORMULA_TOKEN.findall(name) if sym]
    if len(tokens) != 2:
        return None
    (cation, _), (anion, anion_count) = tokens
    return cation, anion, int(anion_count) if anion_count else 1


_DIRNAME_RE = re.compile(r"^(?P<salt>[A-Za-z]+\d*)_(?P<molarity>\d+\.\d+)M_(?P<model>.+)_(?P<replica>\d+)$")


def discover_replica_groups(runs_root: Path, traj_rel: str, molarities=None, models=None, salts=None):
    raw_groups = {}
    for child in sorted(runs_root.iterdir()):
        if not child.is_dir():
            continue
        m = _DIRNAME_RE.match(child.name)
        if not m:
            continue
        salt, molarity, model, replica = m.group("salt"), m.group("molarity"), m.group("model"), m.group("replica")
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
            "replica": int(replica), "dir": child, "traj_path": traj_path, "exists": traj_path.exists(),
        })
    groups = {}
    for key, reps in raw_groups.items():
        reps.sort(key=lambda r: r["replica"])
        available = [r for r in reps if r["exists"]]
        if not available:
            continue
        groups[key] = available
    return groups


def biexp(t, A, tau1, B, tau2):
    return A * np.exp(-t / tau1) + B * np.exp(-t / tau2)


def fit_lifetime(t, C, label):
    valid = np.isfinite(C) & (t > 0)
    if valid.sum() < 5:
        print(f"  [{label}] fit skipped -- fewer than 5 finite C(t) points")
        return None, None, None
    try:
        p0 = [0.7, 1.0, 0.3, 5.0]
        bounds = ([0, 0.01, 0, 0.01], [1, 200, 1, 500])
        popt, _ = curve_fit(biexp, t[valid], C[valid], p0=p0, bounds=bounds, maxfev=30000)
        A, tau1, B, tau2 = popt
        tau_slow = max(tau1, tau2)
        tau_mean = A * tau1 + B * tau2
        return popt, tau_slow, tau_mean
    except Exception as exc:
        print(f"  [{label}] fit failed -- {exc}")
        return None, None, None


def _fit_cols(popt, prefix=""):
    """A, tau1, B, tau2 of the bi-exponential fit as csv columns (None if the fit failed)."""
    keys = ("fit_A", "fit_tau1_ps", "fit_B", "fit_tau2_ps")
    return {prefix + k: (None if popt is None else float(v)) for k, v in zip(keys, popt if popt is not None else [None] * 4)}


def compute_replica_c2_num_den(traj_path, step, origin_stride, max_lag, shell_cuts):
    """Returns {population: (num, den)} raw pooled sums for this replica,
    population in POPULATIONS. shell_cuts: {"cation": (type, cutoff), "anion": (type, cutoff)}."""
    u = mda.Universe(str(traj_path), str(traj_path),
                      topology_format="LAMMPSDUMP", format="LAMMPSDUMP", dt=FRAME_DT)

    oxygens = u.select_atoms(f"type {O_TYPE}")
    n_water = len(oxygens)
    # each water's two bonded hydrogens, by proximity at frame 0 (LAMMPS atom
    # order/indices are stable across the trajectory -- same assumption
    # hbond-final.py already relies on for its frame-to-molecule mapping)
    u.trajectory[0]
    hydrogens = u.select_atoms(f"type {H_TYPE}")
    h_pos0 = hydrogens.positions
    o_pos0 = oxygens.positions
    box0 = u.dimensions[:3]
    # nearest 2 H's per O (minimum-image aware), giving each water's own 2 H indices
    h_idx_per_o = []
    for o in o_pos0:
        d = h_pos0 - o
        d -= box0 * np.round(d / box0)
        dist2 = (d ** 2).sum(axis=1)
        nearest2 = np.argsort(dist2)[:2]
        h_idx_per_o.append(hydrogens.indices[nearest2])
    h_idx_per_o = np.array(h_idx_per_o)  # (n_water, 2)

    frame_indices = list(range(0, u.trajectory.n_frames, step))
    T = len(frame_indices)
    U = np.empty((T, n_water, 2, 3), dtype=np.float64)
    shell_mask = np.zeros((T, n_water), dtype=np.bool_)
    cat_mask = np.zeros((T, n_water), dtype=np.bool_)
    an_mask = np.zeros((T, n_water), dtype=np.bool_)

    cat_type, cat_cut = shell_cuts["cation"]
    an_type, an_cut = shell_cuts["anion"]
    o_compact = {idx: i for i, idx in enumerate(oxygens.indices)}

    for fidx, ts_idx in enumerate(frame_indices):
        u.trajectory[ts_idx]
        box = u.dimensions[:3]
        o_pos = oxygens.positions
        all_h_pos = u.atoms.positions[h_idx_per_o.reshape(-1)].reshape(n_water, 2, 3)
        d = all_h_pos - o_pos[:, None, :]
        d -= box * np.round(d / box)
        norm = np.linalg.norm(d, axis=-1, keepdims=True)
        U[fidx] = d / np.where(norm > 1e-9, norm, 1.0)

        near_cat = u.select_atoms(f"type {O_TYPE} and around {cat_cut} type {cat_type}")
        near_an = u.select_atoms(f"type {O_TYPE} and around {an_cut} type {an_type}")
        cat_mask[fidx, [o_compact[i] for i in near_cat.indices]] = True
        an_mask[fidx, [o_compact[i] for i in near_an.indices]] = True
    shell_mask = cat_mask | an_mask

    bulk_mask = ~shell_mask
    U2 = U.reshape(T, n_water * 2, 3)  # each O-H bond is its own independent trace
    mask2 = {pop: np.repeat(m, 2, axis=1) for pop, m in
             zip(POPULATIONS, (shell_mask, bulk_mask, cat_mask, an_mask))}

    origins = np.arange(0, T - max_lag, origin_stride)
    num = {pop: np.zeros(max_lag) for pop in POPULATIONS}
    den = {pop: np.zeros(max_lag) for pop in POPULATIONS}
    for lag in range(max_lag):
        dot = np.sum(U2[origins] * U2[origins + lag], axis=-1)  # (n_origins, n_traces)
        P2 = 1.5 * dot ** 2 - 0.5
        for pop in POPULATIONS:
            m0 = mask2[pop][origins]  # membership AT THE ORIGIN
            den[pop][lag] = m0.sum()
            num[pop][lag] = np.sum(P2 * m0)

    return {pop: (num[pop], den[pop]) for pop in POPULATIONS}, n_water


def process_group(job):
    salt, molarity, model = job["key"]
    replicas = job["replicas"]
    results_root = Path(job["results_root"])
    rdf_cutoff_dir = job["rdf_cutoff_dir"]
    step = job["step"]
    origin_stride = job["origin_stride"]
    max_lag = job["max_lag"]
    cutoff_args = job["cutoff_args"]

    label = f"{salt}_{molarity}M_{model}"
    parsed = parse_salt_formula(salt)
    cation, anion = (parsed[0], parsed[1]) if parsed else (None, None)
    if cation not in ION_ATOM_TYPE or anion not in ION_ATOM_TYPE:
        print(f"[WARN] {label}: no atom-type entry for {cation!r}/{anion!r} -- skipping")
        return job["key"], False

    salt_dir_name = f"{salt}_{molarity}M"
    cat_cut, cat_src, cat_detail = mwe.determine_shell_cutoff(rdf_cutoff_dir, model, salt_dir_name, cation, cutoff_args)
    an_cut, an_src, an_detail = mwe.determine_shell_cutoff(rdf_cutoff_dir, model, salt_dir_name, anion, cutoff_args)
    print(f"[{label}] {cation} shell cutoff = {cat_cut:.2f} A (source={cat_src}: {cat_detail})")
    print(f"[{label}] {anion} shell cutoff = {an_cut:.2f} A (source={an_src}: {an_detail})")
    shell_cuts = {"cation": (ION_ATOM_TYPE[cation], cat_cut), "anion": (ION_ATOM_TYPE[anion], an_cut)}

    out_dir = results_root / model / salt_dir_name / "reorientation"
    out_dir.mkdir(parents=True, exist_ok=True)

    dt_lag = step * FRAME_DT
    t = np.arange(max_lag) * dt_lag

    pooled_num = {pop: np.zeros(max_lag) for pop in POPULATIONS}
    pooled_den = {pop: np.zeros(max_lag) for pop in POPULATIONS}
    per_replica_tau = {pop: [] for pop in POPULATIONS}
    per_replica_rows = []
    n_replicas_used = 0

    for rep in replicas:
        print(f"[{label}] replica {rep['replica']}: {rep['traj_path']}")
        try:
            nd, n_water = compute_replica_c2_num_den(rep["traj_path"], step, origin_stride, max_lag, shell_cuts)
        except Exception as exc:
            print(f"[{label}] replica {rep['replica']} FAILED: {exc}")
            continue
        n_replicas_used += 1
        for pop in POPULATIONS:
            num, den = nd[pop]
            pooled_num[pop] += num
            pooled_den[pop] += den
            with np.errstate(invalid="ignore", divide="ignore"):
                C_rep = np.where(den > 0, num / den, np.nan)
            popt_rep, tau_slow_rep, tau_mean_rep = fit_lifetime(t, C_rep, f"{label} rep{rep['replica']} {pop}")
            if tau_slow_rep is not None:
                per_replica_tau[pop].append(tau_slow_rep)
            np.savetxt(out_dir / f"C2_{pop}_rep{rep['replica']}.dat", np.column_stack((t, C_rep, num, den)),
                       header="t(ps) C2(t) num den", comments="")
            per_replica_rows.append({"model": model, "salt": salt_dir_name, "population": pop,
                                     "replica": rep["replica"], "n_pairs": float(den[0]),
                                     "tau_slow_ps": tau_slow_rep, "tau_mean_ps": tau_mean_rep,
                                     **_fit_cols(popt_rep)})

    if n_replicas_used == 0:
        print(f"[SKIP] {label}: no replica processed successfully")
        return job["key"], False

    rows = []
    for pop in POPULATIONS:
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.where(pooled_den[pop] > 0, pooled_num[pop] / pooled_den[pop], np.nan)
        popt, tau_slow, tau_mean = fit_lifetime(t, C, f"{label} {pop} (pooled)")
        vals = np.array(per_replica_tau[pop])
        tau_slow_sem = float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size >= 2 else None
        np.savetxt(out_dir / f"C2_{pop}.dat", np.column_stack((t, C)), header="t(ps) C2(t)", comments="")
        rows.append({
            "model": model, "salt": salt_dir_name, "population": pop,
            "n_replicas_used": n_replicas_used, "n_pairs_pooled": float(pooled_den[pop][0]),
            "tau_slow_ps": tau_slow, "tau_mean_ps": tau_mean, "tau_slow_replica_sem": tau_slow_sem,
            **_fit_cols(popt),
        })
        print(f"[{label}] {pop}: tau_slow={tau_slow if tau_slow is None else f'{tau_slow:.3f}'} ps "
              f"+/- {tau_slow_sem if tau_slow_sem is None else f'{tau_slow_sem:.3f}'} "
              f"(tau_mean={tau_mean if tau_mean is None else f'{tau_mean:.3f}'} ps, n_reps={n_replicas_used})")

    with open(out_dir / "reorientation_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    if per_replica_rows:
        with open(out_dir / "reorientation_per_replica.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_replica_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_replica_rows)
    print(f"  -> {out_dir}/reorientation_summary.csv")
    return job["key"], True


def main():
    parser = argparse.ArgumentParser(
        description="Water O-H reorientational correlation function C2(t), bulk vs. "
                    "first-shell-of-any-ion, pooled across replicas (Luzar-Chandler-style "
                    "ensemble estimator generalized to a continuous P2 projection).")
    parser.add_argument("project_root", help="e.g. 1M/runs")
    parser.add_argument("--file", default="prod-correct/positions_nvt.lammpstrj")
    parser.add_argument("--results-dir", default="resultsnew")
    parser.add_argument("--rdf-cutoff-dir", required=True)
    parser.add_argument("--salts", nargs="+", default=None)
    parser.add_argument("--molarities", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--step", type=int, default=2, help="Frame subsampling stride for the trajectory itself")
    parser.add_argument("--origin-stride", type=int, default=10, help="Time-origin subsampling stride")
    parser.add_argument("--max-lag-ps", type=float, default=15.0)
    parser.add_argument("--shell-cutoff", choices=["inflection", "minimum"], default="inflection",
                        help="Shell boundary from the ion-O RDF: first inflection after the first peak "
                             "(default) or the first minimum (whole first shell)")
    parser.add_argument("--rdf-cutoff-r-min", type=float, default=1.0)
    parser.add_argument("--rdf-cutoff-min-height", type=float, default=1.05)
    parser.add_argument("--rdf-cutoff-prominence", type=float, default=0.05)
    parser.add_argument("--rdf-cutoff-smooth-sigma", type=float, default=0.08)
    parser.add_argument("--rdf-cutoff-max", type=float, default=5.5)
    parser.add_argument("--rdf-cutoff-max-width", type=float, default=3.0)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if not project_root.is_dir():
        print(f"Project root not found: {project_root}")
        sys.exit(1)
    results_root = Path(args.results_dir).resolve()

    groups = discover_replica_groups(project_root, args.file, molarities=args.molarities,
                                      models=args.models, salts=args.salts)
    if not groups:
        print("No groups found.")
        sys.exit(1)

    dt_lag = args.step * FRAME_DT
    max_lag = max(2, int(round(args.max_lag_ps / dt_lag)))
    print(f"Found {len(groups)} group(s); dt_lag={dt_lag:.3f} ps, max_lag={max_lag} steps "
          f"({max_lag * dt_lag:.2f} ps), origin_stride={args.origin_stride}\n")

    succeeded, failed = [], []
    for key, reps in groups.items():
        job = {
            "key": key, "replicas": reps, "results_root": str(results_root),
            "rdf_cutoff_dir": args.rdf_cutoff_dir, "step": args.step,
            "origin_stride": args.origin_stride, "max_lag": max_lag, "cutoff_args": args,
        }
        k, ok = process_group(job)
        (succeeded if ok else failed).append(k)

    print(f"\nDone. Succeeded ({len(succeeded)}): {succeeded}")
    if failed:
        print(f"Failed ({len(failed)}): {failed}")


if __name__ == "__main__":
    main()
