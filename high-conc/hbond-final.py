#!/usr/bin/env python3
"""
Water-water hydrogen-bond correlation function (intermittent and/or
continuous), comparing ion-proximal water against bulk water, for the
high-concentration salt systems, combined across replicas.

Rewrite of the earlier "shell-only" prototype. That version restricted
the MDAnalysis donor/acceptor *selection itself* to each ion's hydration
shell (`around <cutoff> type <Z>`, re-evaluated every frame) -- which had
two problems: (1) there was no bulk-water control to compare against, so
"is the ion actually perturbing anything" couldn't be answered from the
output alone, and (2) because the selection is dynamic, a pair's boolean
bonded trace went to 0 the instant *either* water drifted outside the
shell even if the O-H...O geometry was intact -- conflating shell-
membership exchange (fast, boundary-crossing noise) with genuine H-bond
breaking, and requiring *both* donor and acceptor in-shell simultaneously
threw away most of the potential pair population. Both directly hurt
signal-to-noise for exactly the population (rare, ion-proximal water)
this analysis cares about.

This version:
  - Runs ONE full-system water-water HydrogenBondAnalysis per replica
    (unrestricted donors/acceptors), so a pair's bonded/not-bonded trace
    h(t) reflects only the H-bond geometry, never shell membership.
  - Separately computes each pair's per-frame ion-proximity membership
    (cation-shell / anion-shell / bulk, using RDF-inflection-derived
    cutoffs -- see determine_shell_cutoff, imported from
    mrt_water_exchange.py rather than duplicated a third time) and uses
    that purely to bucket pairs into populations.
  - Computes each population's correlation function as a pooled ensemble
    average -- sum h(t0)*m(t0)*h(t0+tau) and h(t0)*m(t0) over ALL pairs
    and time origins, divide once -- rather than averaging per-pair
    already-normalized curves with equal weight. This is the standard
    Luzar-Chandler estimator and is the main fix for small-population
    noise: it naturally weights by how much data each pair/origin
    actually contributed instead of treating a pair bonded twice the same
    as one bonded 2000 times.

References: Luzar & Chandler, Nature 379, 55 (1996) (intermittent vs.
continuous H-bond correlation function formalism); Chowdhuri & Chandra,
J. Chem. Phys. 125, 144512 (2006) and J. Phys. Chem. B 110, 9674 (2006)
(ion-water and shell-water-water vs. bulk-water-water H-bond dynamics in
alkali-halide solutions, same comparison this script makes); Impey,
Madden & McDonald, J. Phys. Chem. 87, 5071 (1983).

Directory/replica discovery (parse_salt_formula, discover_replica_groups)
is duplicated verbatim from scan.py/diffusivity.py, matching this repo's
established convention for that piece; the RDF-cutoff detection is
instead imported from mrt_water_exchange.py (same directory, same
algorithm/defaults) since duplicating that a third time would just be
more places for the inflection-point logic to drift out of sync.

Loading: same self-referential
`mda.Universe(traj, traj, topology_format="LAMMPSDUMP", format="LAMMPSDUMP")`
pattern as scan.py.

Combining replicas: pools each population's raw numerator/denominator
sums across replicas before the final divide (proper pooling, consistent
with the per-pair pooling above) for the primary reported curve/tau. Each
replica's own pooled curve is also fit individually, purely as a
diagnostic so a real replica-to-replica spread can be reported (SEM,
ddof=1, None if <2 replicas -- never a fabricated error bar).

A convergence diagnostic (hbond_convergence.csv) recomputes tau restricted
to increasing fractions of the analyzed trajectory, mirroring the MRT
scripts' *_convergence.csv -- diagnostic only; hbond_summary.csv's
reported tau always comes from the full trajectory.

Usage:
    python hbond-final.py /path/to/3M/runs --results-dir /path/to/3M/results
    python hbond-final.py /path/to/1M/runs --results-dir /path/to/1M/results-hbond \\
        --rdf-cutoff-dir /path/to/1M/results
    python hbond-final.py /path/to/3M/runs --salts CaCl2 --molarities 3.0 --acf-mode both
"""

import argparse
import csv
import re
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
from scipy.optimize import curve_fit
from scipy.signal import correlate
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import mrt_water_exchange as mwe

FRAME_DT = 0.05   # ps between consecutive saved trajectory frames (100 steps x 0.5 fs)

# LAMMPS atom type == atomic number Z (see scan.py).
ION_ATOM_TYPE = {"Na": 11, "Ca": 20, "Cs": 55, "Cl": 17}

POPULATIONS = ("cation_shell", "anion_shell", "bulk")

# --------------------------------------------------------------------------
# Salt-formula parsing / replica-group discovery (duplicated from scan.py)
# --------------------------------------------------------------------------

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_salt_formula(name: str):
    tokens = [(sym, count) for sym, count in _FORMULA_TOKEN.findall(name) if sym]
    if len(tokens) != 2:
        return None
    (cation, _cation_count), (anion, anion_count) = tokens
    return cation, anion, int(anion_count) if anion_count else 1


_DIRNAME_RE = re.compile(
    r"^(?P<salt>[A-Za-z]+\d*)_(?P<molarity>\d+\.\d+)M_(?P<model>.+)_(?P<replica>\d+)$"
)


def discover_replica_groups(runs_root: Path, traj_rel: str,
                             molarities=None, models=None, salts=None):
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
# Pooled population H-bond correlation function
# --------------------------------------------------------------------------

def _run_lengths(h):
    """run[i] = number of consecutive True values in h starting at i,
    vectorized as a reversed forward-run-ending scan (validated against
    the direct backward-scan definition on synthetic data)."""
    n = len(h)
    h_rev = h[::-1].astype(bool)
    c = np.arange(n)
    reset_at = np.where(~h_rev, c, -1)
    run_end_rev = c - np.maximum.accumulate(reset_at)
    return run_end_rev[::-1]


def pair_num_den(h, m, max_lag, mode):
    """Raw (unnormalized) numerator/denominator contribution of a single
    pair to a population's pooled correlation function.

    hm(t0) = h(t0) * m(t0) -- "bonded AND in this population" at the
    origin t0. num[lag] = sum_t0 hm(t0) * indicator(lag), den[lag] =
    sum_t0 hm(t0) (restricted to valid origins for that lag). Pooling
    num/den across pairs *before* dividing (rather than normalizing each
    pair's own curve first) is what makes this the standard ensemble
    estimator instead of a per-pair average.

    Vectorized via cumulative sums rather than a Python loop over lags
    (both forms validated to agree on synthetic data -- see the
    intermittent/continuous formulas' derivation in the plan): den(lag)
    is a plain running sum of hm, num(lag) for "intermittent" is the
    cross-correlation of h against hm, and num(lag) for "continuous" is
    a reverse-cumulative histogram of hm binned by each origin's
    run-length of consecutive bonded frames.
    """
    h = h.astype(np.float64)
    m = m.astype(np.float64)
    hm = h * m
    n = len(h)
    num = np.zeros(max_lag)
    den = np.zeros(max_lag)
    if hm.sum() < 1e-9:
        return num, den

    n_lag = min(max_lag, n)
    cs = np.concatenate(([0.0], np.cumsum(hm)))
    den[:n_lag] = cs[n - np.arange(n_lag)]

    if mode == "intermittent":
        c_full = correlate(h, hm, mode="full")
        num[:n_lag] = c_full[n - 1: n - 1 + n_lag]
    elif mode == "continuous":
        run = _run_lengths(h)
        bucket = np.bincount(run, weights=hm, minlength=n + 1)
        rev_cumsum = np.cumsum(bucket[::-1])[::-1]
        num[:n_lag] = rev_cumsum[1: n_lag + 1]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return num, den


def pooled_correlation(pairs_num_den, max_lag):
    """Sum per-pair (num, den) contributions and divide once. Returns
    (C, den_total) -- den_total[0] is (proportional to) the number of
    bonded-and-in-population origins pooled into this curve, useful as a
    per-population sample-size diagnostic."""
    num_total = np.zeros(max_lag)
    den_total = np.zeros(max_lag)
    for num, den in pairs_num_den:
        num_total += num
        den_total += den
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.where(den_total > 0, num_total / den_total, np.nan)
    return C, num_total, den_total


def biexp(t, A, tau1, B, tau2):
    return A * np.exp(-t / tau1) + B * np.exp(-t / tau2)


def fit_lifetime(t, C, label):
    valid = np.isfinite(C)
    if valid.sum() < 5:
        print(f"  [{label}] fit skipped -- fewer than 5 finite C(t) points")
        return None, None, None
    try:
        p0 = [0.7, 0.5, 0.3, 5.0]
        bounds = ([0, 0.01, 0, 0.01], [1, 200, 1, 2000])
        popt, _ = curve_fit(biexp, t[valid], C[valid], p0=p0, bounds=bounds, maxfev=30000)
        A, tau1, B, tau2 = popt
        tau_slow = max(tau1, tau2)
        tau_mean = A * tau1 + B * tau2
        return popt, tau_slow, tau_mean
    except Exception as exc:
        print(f"  [{label}] fit failed -- {exc}")
        return None, None, None


# --------------------------------------------------------------------------
# Per-replica H-bond detection + population tagging
# --------------------------------------------------------------------------

def compute_replica_pair_data(traj_path, step, label, ion_cuts):
    """Returns per-pair (h, m_cation_shell, m_anion_shell, m_bulk) boolean
    traces plus n_frames_sub, for one replica -- H-bond geometry and ion-
    proximity membership computed independently, then combined here."""
    u = mda.Universe(str(traj_path), str(traj_path),
                      topology_format="LAMMPSDUMP", format="LAMMPSDUMP",
                      dt=FRAME_DT)

    hbond = HydrogenBondAnalysis(
        universe=u,
        donors_sel="type 8",
        hydrogens_sel="type 1",
        acceptors_sel="type 8",
        d_h_cutoff=1.2,
        d_a_cutoff=3.5,
        d_h_a_angle_cutoff=150.0,
    )
    hbond.run(step=step, verbose=False)

    results = hbond.results.hbonds
    n_frames_sub = len(range(0, u.trajectory.n_frames, step))
    if results.shape[0] == 0:
        return {}, n_frames_sub

    unique_frames = np.unique(results[:, 0].astype(int))
    frame_to_idx = {f: i for i, f in enumerate(unique_frames)}

    all_pairs = sorted(set(zip(results[:, 1].astype(int), results[:, 3].astype(int))))
    h_arrays = {p: np.zeros(n_frames_sub, dtype=np.bool_) for p in all_pairs}
    for row in results:
        fidx = frame_to_idx.get(int(row[0]))
        if fidx is None or fidx >= n_frames_sub:
            continue
        h_arrays[(int(row[1]), int(row[3]))][fidx] = True

    water_o = u.select_atoms("type 8")
    o_compact = {idx: i for i, idx in enumerate(water_o.indices)}
    n_water = len(water_o)

    cat_type, cat_cut = ion_cuts["cation"]
    an_type, an_cut = ion_cuts["anion"]
    cat_shell = np.zeros((n_frames_sub, n_water), dtype=np.bool_)
    an_shell = np.zeros((n_frames_sub, n_water), dtype=np.bool_)

    for fidx, ts_idx in enumerate(range(0, u.trajectory.n_frames, step)):
        u.trajectory[ts_idx]
        cat_sel = u.select_atoms(f"type 8 and around {cat_cut} type {cat_type}")
        an_sel = u.select_atoms(f"type 8 and around {an_cut} type {an_type}")
        cat_shell[fidx, [o_compact[i] for i in cat_sel.indices]] = True
        an_shell[fidx, [o_compact[i] for i in an_sel.indices]] = True

    pair_data = {}
    for (di, ai), h in h_arrays.items():
        dci, aci = o_compact[di], o_compact[ai]
        m_cat = cat_shell[:, dci] | cat_shell[:, aci]
        m_an = an_shell[:, dci] | an_shell[:, aci]
        m_bulk = ~(m_cat | m_an)
        pair_data[(di, ai)] = {"h": h, "cation_shell": m_cat, "anion_shell": m_an, "bulk": m_bulk}

    return pair_data, n_frames_sub


# --------------------------------------------------------------------------
# Per-group worker
# --------------------------------------------------------------------------

def process_group(job):
    salt, molarity, model = job["key"]
    replicas = job["replicas"]
    results_root = Path(job["results_root"])
    rdf_cutoff_dir = Path(job["rdf_cutoff_dir"])
    step = job["step"]
    max_lag = job["max_lag"]
    acf_modes = job["acf_modes"]
    fractions = job["fractions"]
    args_ns = job["cutoff_args"]

    label = f"{salt}_{molarity}M_{model}"

    parsed = parse_salt_formula(salt)
    cation, anion = (parsed[0], parsed[1]) if parsed else (None, None)
    if cation not in ION_ATOM_TYPE or anion not in ION_ATOM_TYPE:
        print(f"[WARN] {label}: no atom-type entry for {cation!r}/{anion!r} -- skipping group")
        return job["key"], False

    salt_dir_name = f"{salt}_{molarity}M"
    cat_cut, cat_src, cat_detail = mwe.determine_shell_cutoff(
        rdf_cutoff_dir, model, salt_dir_name, cation, args_ns)
    an_cut, an_src, an_detail = mwe.determine_shell_cutoff(
        rdf_cutoff_dir, model, salt_dir_name, anion, args_ns)
    print(f"[{label}] {cation} shell cutoff = {cat_cut:.2f} A (source={cat_src}: {cat_detail})")
    print(f"[{label}] {anion} shell cutoff = {an_cut:.2f} A (source={an_src}: {an_detail})")

    ion_cuts = {
        "cation": (ION_ATOM_TYPE[cation], cat_cut),
        "anion": (ION_ATOM_TYPE[anion], an_cut),
    }
    cutoff_info = {
        "cation_shell": (cation, cat_cut, cat_src, cat_detail),
        "anion_shell": (anion, an_cut, an_src, an_detail),
        "bulk": (None, None, None, "outside both ions' first-shell cutoffs"),
    }

    out_dir = results_root / model / salt_dir_name / "hbond"
    out_dir.mkdir(parents=True, exist_ok=True)

    dt_lag = step * FRAME_DT
    t = np.arange(max_lag) * dt_lag

    # replica_data[mode][population] -> list of per-replica dicts
    replica_curves = {mode: {pop: [] for pop in POPULATIONS} for mode in acf_modes}
    replica_raw = {}  # replica_idx -> (pair_data, n_frames_sub)

    for rep in replicas:
        replica_idx = rep["replica"]
        print(f"[{label}] replica {replica_idx}: {rep['traj_path']}")
        try:
            pair_data, n_frames_sub = compute_replica_pair_data(
                rep["traj_path"], step, f"{label} rep{replica_idx}", ion_cuts)
        except Exception as exc:
            print(f"[{label}] replica {replica_idx}: ERROR: {exc} -- skipping")
            continue
        if not pair_data:
            print(f"[{label}] replica {replica_idx}: no H-bond pairs detected -- skipping")
            continue
        replica_raw[replica_idx] = (pair_data, n_frames_sub)

        for mode in acf_modes:
            for pop in POPULATIONS:
                pairs_num_den = [
                    pair_num_den(d["h"], d[pop], max_lag, mode) for d in pair_data.values()
                ]
                C, num_total, den_total = pooled_correlation(pairs_num_den, max_lag)
                n_pairs_pooled = int(sum(1 for num, den in pairs_num_den if den.sum() > 0))
                popt, tau_slow, tau_mean = fit_lifetime(t, C, f"{label} rep{replica_idx} {pop} {mode}")
                replica_curves[mode][pop].append({
                    "replica": replica_idx, "C": C, "num": num_total, "den": den_total,
                    "n_pairs_pooled": n_pairs_pooled, "tau_slow": tau_slow, "tau_mean": tau_mean,
                })
                np.savetxt(out_dir / f"HBL_{pop}_{mode}_rep{replica_idx}.dat",
                           np.column_stack((t, C)), header="t(ps) C(t)", comments="# ")

    if not replica_raw:
        print(f"[{label}] ERROR: no replica produced usable H-bond data -- skipping")
        return job["key"], False

    summary_rows = []
    per_replica_rows = []
    convergence_rows = []

    for mode in acf_modes:
        fig, ax = plt.subplots(figsize=(7, 5))
        colors = {"cation_shell": "firebrick", "anion_shell": "seagreen", "bulk": "steelblue"}

        for pop in POPULATIONS:
            reps_for_pop = replica_curves[mode][pop]
            if not reps_for_pop:
                continue

            # Pool raw num/den across replicas, divide once -- primary curve.
            num_grand = np.sum([r["num"] for r in reps_for_pop], axis=0)
            den_grand = np.sum([r["den"] for r in reps_for_pop], axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                C_avg = np.where(den_grand > 0, num_grand / den_grand, np.nan)
            popt_avg, tau_slow_avg, tau_mean_avg = fit_lifetime(t, C_avg, f"{label} {pop} {mode} average")

            np.savetxt(out_dir / f"HBL_{pop}_{mode}_average.dat",
                       np.column_stack((t, C_avg)), header="t(ps) C(t)", comments="# ")

            ax.plot(t, C_avg, color=colors[pop], lw=2, label=f"{pop} (n_rep={len(reps_for_pop)})")
            if popt_avg is not None:
                ax.plot(t, biexp(t, *popt_avg), color=colors[pop], lw=1.2, ls="--", alpha=0.75,
                        label=f"  fit  tau_slow={tau_slow_avg:.2f} ps  tau_mean={tau_mean_avg:.2f} ps")

            # Per-replica diagnostic spread (already fit above, at compute time).
            taus_slow = [r["tau_slow"] for r in reps_for_pop if r["tau_slow"] is not None]
            taus_mean = [r["tau_mean"] for r in reps_for_pop if r["tau_mean"] is not None]

            ion, cutoff_A, cutoff_src, cutoff_detail = cutoff_info[pop]
            summary_rows.append({
                "salt": salt, "molarity": molarity, "model": model,
                "population": pop, "mode": mode, "ion": ion,
                "cutoff_A": cutoff_A, "cutoff_source": cutoff_src, "cutoff_detail": cutoff_detail,
                "n_replicas_used": len(reps_for_pop),
                "replica_indices_used": [r["replica"] for r in reps_for_pop],
                "n_pairs_pooled": int(sum(r["n_pairs_pooled"] for r in reps_for_pop)),
                "tau_slow": tau_slow_avg,
                "tau_mean": tau_mean_avg,
                "tau_slow_replica_sem": (float(np.std(taus_slow, ddof=1)) / np.sqrt(len(taus_slow))
                                         if len(taus_slow) >= 2 else None),
                "tau_mean_replica_sem": (float(np.std(taus_mean, ddof=1)) / np.sqrt(len(taus_mean))
                                         if len(taus_mean) >= 2 else None),
            })

            for r in reps_for_pop:
                per_replica_rows.append({
                    "replica": r["replica"], "population": pop, "mode": mode,
                    "n_pairs_pooled": r["n_pairs_pooled"],
                    "tau_slow": r["tau_slow"], "tau_mean": r["tau_mean"],
                })

            # Convergence diagnostic: recompute the grand pooled curve
            # restricting time origins to increasing trajectory fractions.
            for fraction in fractions:
                pairs_num_den_frac = []
                for replica_idx, (pair_data, n_frames_sub) in replica_raw.items():
                    n_origins = max(1, int(round(n_frames_sub * fraction)))
                    for d in pair_data.values():
                        h_trunc = d["h"][:n_origins]
                        m_trunc = d[pop][:n_origins]
                        pairs_num_den_frac.append(pair_num_den(h_trunc, m_trunc, max_lag, mode))
                C_frac, _, _ = pooled_correlation(pairs_num_den_frac, max_lag)
                _, tau_slow_frac, tau_mean_frac = fit_lifetime(
                    t, C_frac, f"{label} {pop} {mode} frac={fraction}")
                convergence_rows.append({
                    "population": pop, "mode": mode, "fraction": fraction,
                    "tau_slow": tau_slow_frac, "tau_mean": tau_mean_frac,
                })

        ax.set_xlabel("Time lag (ps)", fontsize=12)
        ylabel = "C(t)" if mode == "intermittent" else "S(t)"
        ax.set_ylabel(f"{ylabel} -- {mode} water-water H-bond correlation", fontsize=11)
        ax.set_title(f"H-bond correlation -- {label}", fontsize=11)
        ax.legend(fontsize=8)
        ax.set_xlim(0, t[-1])
        ax.set_ylim(-0.05, 1.05)
        plt.tight_layout()
        plt.savefig(out_dir / f"hbond_comparison_{mode}.png", dpi=150)
        plt.close(fig)

    with open(out_dir / "hbond_summary.csv", "w", newline="") as f:
        fieldnames = list(summary_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(out_dir / "hbond_per_replica.csv", "w", newline="") as f:
        fieldnames = ["replica", "population", "mode", "n_pairs_pooled", "tau_slow", "tau_mean"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_replica_rows)

    with open(out_dir / "hbond_convergence.csv", "w", newline="") as f:
        fieldnames = ["population", "mode", "fraction", "tau_slow", "tau_mean"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(convergence_rows)

    bulk_row = next((r for r in summary_rows if r["population"] == "bulk" and r["mode"] == acf_modes[0]), None)
    print(f"[{label}] done -- {len(summary_rows)} summary row(s) -> {out_dir}"
          + (f"  (bulk tau_slow={bulk_row['tau_slow']})" if bulk_row else ""))
    return job["key"], True


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Water-water H-bond correlation function (ion-shell vs. bulk) for "
                    "high-concentration salt systems, combined across replicas.")
    parser.add_argument("project_root",
                         help="Runs directory containing one subfolder per replica "
                              "(e.g. 3M/runs)")
    parser.add_argument("--file", default="prod-correct/positions_nvt.lammpstrj",
                         help="Trajectory path relative to each replica subfolder")
    parser.add_argument("--results-dir", default="results",
                         help="Output root; files go to "
                              "<results-dir>/<model>/<Salt>_<Molarity>M/hbond/")
    parser.add_argument("--rdf-cutoff-dir", default=None,
                         help="Root containing <model>/<Salt>_<Molarity>M/<Ion>O.csv RDF "
                              "files used to derive shell cutoffs (as written by scan.py). "
                              "Defaults to --results-dir if not given.")
    parser.add_argument("--salts", nargs="+", default=None)
    parser.add_argument("--molarities", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--step", type=int, default=10,
                         help="Use every Nth frame for the HBond analysis (default: 10, "
                              "i.e. 0.5 ps between analyzed frames at this project's "
                              "50 fs dump spacing)")
    parser.add_argument("--max-lag", type=int, default=200,
                         help="Number of lag steps in the ACF (default: 200, "
                              "i.e. 100 ps at the default --step)")
    parser.add_argument("--acf-mode", choices=["intermittent", "continuous", "both"],
                         default="intermittent",
                         help="Which H-bond correlation function(s) to compute (default: "
                              "intermittent only, matching the original script's behavior)")
    parser.add_argument("--convergence-fractions", type=float, nargs="+",
                         default=[0.25, 0.5, 0.75, 1.0],
                         help="Trajectory fractions for the convergence diagnostic "
                              "(hbond_convergence.csv); the reported hbond_summary.csv tau "
                              "always uses fraction=1.0 regardless of this list")
    # RDF-cutoff detection tuning -- same names/defaults as mrt_water_exchange.py so the
    # same args namespace can be passed straight into determine_shell_cutoff.
    parser.add_argument("--rdf-cutoff-r-min", type=float, default=1.0)
    parser.add_argument("--rdf-cutoff-min-height", type=float, default=1.05)
    parser.add_argument("--rdf-cutoff-prominence", type=float, default=0.05)
    parser.add_argument("--rdf-cutoff-smooth-sigma", type=float, default=0.08)
    parser.add_argument("--rdf-cutoff-max", type=float, default=5.5)
    parser.add_argument("--rdf-cutoff-max-width", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=None,
                         help="Number of group-level worker processes")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if not project_root.is_dir():
        print(f"Project root not found: {project_root}")
        sys.exit(1)

    results_root = Path(args.results_dir).resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    rdf_cutoff_dir = Path(args.rdf_cutoff_dir).resolve() if args.rdf_cutoff_dir else results_root

    if 1.0 not in args.convergence_fractions:
        args.convergence_fractions = list(args.convergence_fractions) + [1.0]

    acf_modes = ["intermittent", "continuous"] if args.acf_mode == "both" else [args.acf_mode]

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
    print(f"RDF cutoff dir: {rdf_cutoff_dir}")
    print(f"ACF mode(s): {acf_modes}\n")

    jobs = [
        {
            "key": key,
            "replicas": reps,
            "results_root": str(results_root),
            "rdf_cutoff_dir": str(rdf_cutoff_dir),
            "step": args.step,
            "max_lag": args.max_lag,
            "acf_modes": acf_modes,
            "fractions": args.convergence_fractions,
            "cutoff_args": args,
        }
        for key, reps in groups.items()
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
