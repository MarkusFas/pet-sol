#!/usr/bin/env python3
"""
Parallel ion mean-residence-time (MRT) driver.

Walks <project_root> looking for trajectory files named --traj-file
(default: positions.lammpstrj). Directories are expected to follow the
layout  <model>/<ion>/.../<traj-file>  (the ion can sit at any depth
under the model folder -- whatever directory name matches an entry in
ION_CONFIG is taken as the ion). Every trajectory found becomes one
job; jobs are dispatched to a process pool (one trajectory per
worker), and each worker runs the same IMM/MRT pipeline as the
original single-folder script.

Outputs go to  <results_dir>/<ion>/ -- one set of files per job, each
written ONLY by the worker that produced it (no file is ever opened by
more than one process, so this is safe under arbitrary parallelism):
    <tag>_mrt_summary.csv      one-row CSV: scalar MRT values + fit params
    <tag>_convergence.csv      two columns: time_ps, mrt_ps
    <tag>_imm.png               IMM survival + fits (figure)
    <tag>_convergence.png       MRT convergence check (figure)
    <tag>_log.txt                full stdout/stderr for that job
plus a convenience aggregate at <results_dir>/mrt_results.csv, built
by the main process ONCE after all workers finish (by concatenating
the per-job summaries already on disk) -- it is never written to
concurrently. The plotting script reads the per-ion summary CSVs
directly, so it works even if you skip regenerating this aggregate.

Example (run overnight, resume-safe):
    nohup python run_mrt_parallel.py /path/to/root \\
        --workers 16 --skip-existing \\
        > mrt_overnight.log 2>&1 &

IMPORTANT -- thread oversubscription: each worker process below also
imports NumPy/SciPy, which by default spawn a BLAS thread PER CPU CORE
inside every single process, independent of --workers. That means
--workers N on a C-core machine can spin up N*C threads rather than N,
which is enough to thrash a shared machine's process/thread limits
(and on Linux, pile up load average via processes stuck waiting for
CPU or blocked I/O). multiprocessing.Pool already provides all the
parallelism this script needs, so BLAS threading per worker is capped
to 1 below -- before NumPy/SciPy are imported, and only where you
haven't already set your own value, so `OMP_NUM_THREADS=4 python
run_mrt_parallel.py ...` still overrides this if you deliberately want
more.
"""

import os

# Must happen before numpy/scipy are imported anywhere below -- these
# libraries read the thread-count env vars once at import time.
# multiprocessing.Pool is our only parallelism; letting every worker
# process ALSO grab a full set of BLAS threads is what turns a modest
# --workers count into thousands of live threads. setdefault() means
# an explicit `export OMP_NUM_THREADS=4` before launching still wins.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import contextlib
import sys
import traceback
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
import tqdm
from ase.io import read
from vesin import ase_neighbor_list
from scipy.optimize import curve_fit
from scipy.integrate import trapezoid
from scipy.special import gamma as gfn

import matplotlib
matplotlib.use("Agg")  # headless -- required for worker processes
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Ion -> ion-O coordination-shell cutoff (Angstrom)
# --------------------------------------------------------------------------
ION_CONFIG = {
    "Li": 2.7, "Na": 3.2, "K": 3.5, "Rb": 3.7, "Cs": 4.0, "Fr": 4.0,
    "F": 3.2, "Cl": 3.7, "Br": 4.0, "I": 4.8,
    "Be": 2.0, "Mg": 2.8, "Ca": 3.2, "Sr": 3.3, "Ba": 3.6, "Ra": 3.7,
    "La": 3.4, "Ce": 3.3, "Pr": 3.3, "Nd": 3.4, "Pm": 3.3, "Sm": 3.3,
    "Eu": 3.3, "Gd": 3.3, "Tb": 3.3, "Dy": 3.2, "Ho": 3.2, "Er": 3.2,
    "Tm": 3.2, "Yb": 3.2, "Lu": 3.0,
}


# ==========================================================================
# Core IMM / MRT machinery -- unchanged logic from the original script
# ==========================================================================

def get_permanent_leaves(h_atom, tstar):
    """Start frames of zero-runs of length >= tstar for one atom."""
    T = len(h_atom)
    leaves = []
    i = 0
    while i < T:
        if h_atom[i] == 0:
            start = i
            while i < T and h_atom[i] == 0:
                i += 1
            if i - start >= tstar:
                leaves.append(start)
        else:
            i += 1
    return np.array(leaves, dtype=int)


def compute_imm(h, tstar, t_values, show_progress=True):
    """IMM survival count n(t) for all lag times in t_values."""
    T, N = h.shape
    h = h.astype(np.int8)
    t_values = np.asarray(t_values, dtype=int)
    n_out = np.zeros(len(t_values), dtype=float)

    all_leaves = [get_permanent_leaves(h[:, i], tstar) for i in range(N)]

    iterator = tqdm.tqdm(t_values, desc="lag times") if show_progress else t_values
    for ti, t in enumerate(iterator):
        t = int(t)
        if t >= T:
            continue
        origins = np.arange(T - t)
        total = 0

        for i in range(N):
            ha = h[:, i]
            alive = ha[origins].astype(bool) & ha[origins + t].astype(bool)
            if not alive.any():
                continue

            leaves = all_leaves[i]
            if len(leaves) == 0:
                total += alive.sum()
            else:
                valid_origins = origins[alive]
                idx = np.searchsorted(leaves, valid_origins)
                safe_idx = np.clip(idx, 0, len(leaves) - 1)
                first_leave = np.where(idx < len(leaves), leaves[safe_idx], T)
                total += (first_leave >= valid_origins + t).sum()

        n_out[ti] = total / N

    return n_out


def biexp(t, A, tau1, tau2):
    return A * np.exp(-t / tau1) + (1 - A) * np.exp(-t / tau2)


def stretched(t, tau, beta):
    return np.exp(-((t / tau) ** beta))


def postprocess_imm(t_ps, n, label, outfile):
    """Normalize n(t), fit bi-exp + KWW, plot, return MRT + fit dict."""
    S = n / n[0]

    print(f"\n── IMM results: {label} ─────────────────────────────")

    mrt_direct = trapezoid(S, t_ps)
    print(f"  Direct integral MRT : {mrt_direct:.2f} ps")

    fits = {}

    try:
        p0 = [0.5, t_ps[len(t_ps) // 10], t_ps[len(t_ps) // 2]]
        popt, _ = curve_fit(biexp, t_ps, S, p0=p0,
                             bounds=([0, 0, 0], [1, np.inf, np.inf]),
                             maxfev=50000)
        A, t1, t2 = popt
        if t1 > t2:
            t1, t2, A = t2, t1, 1 - A
        mrt_bi = A * t1 + (1 - A) * t2
        fits["bi"] = (A, t1, t2, mrt_bi)
        print(f"  Bi-exp  A={A:.3f}  tau1={t1:.2f} ps  tau2={t2:.2f} ps  "
              f"<tau>={mrt_bi:.2f} ps")
    except Exception as e:
        print(f"  Bi-exp fit failed: {e}")

    try:
        popt, _ = curve_fit(stretched, t_ps, S,
                             p0=[t_ps[len(t_ps) // 2], 0.8],
                             bounds=([0, 0.1], [np.inf, 1.0]),
                             maxfev=20000)
        tau_s, beta = popt
        mrt_kww = (tau_s / beta) * gfn(1.0 / beta)
        fits["kww"] = (tau_s, beta, mrt_kww)
        print(f"  KWW     tau={tau_s:.2f} ps  beta={beta:.3f}  <tau>={mrt_kww:.2f} ps")
    except Exception as e:
        print(f"  KWW fit failed: {e}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, yscale in zip(axes, ["linear", "log"]):
        ax.plot(t_ps, S, "k.", ms=3, alpha=0.7, label="S(t) IMM")
        if "bi" in fits:
            A, t1, t2, _ = fits["bi"]
            ax.plot(t_ps, biexp(t_ps, A, t1, t2), lw=1.8,
                    label=f"Bi-exp t1={t1:.1f}, t2={t2:.1f} ps")
        if "kww" in fits:
            tau_s, beta, _ = fits["kww"]
            ax.plot(t_ps, stretched(t_ps, tau_s, beta), "--", lw=1.8,
                    label=f"KWW tau={tau_s:.1f} ps beta={beta:.2f}")
        ax.axhline(1 / np.e, color="grey", ls=":", lw=1)
        ax.set_xlabel("tau (ps)")
        ax.set_ylabel("S(tau)")
        ax.set_yscale(yscale)
        if yscale == "log":
            ax.set_ylim(1e-3, 1.2)
        ax.legend(fontsize=8)
        ax.set_title(f"{label} ({yscale})")
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.close(fig)
    print(f"  Saved: {outfile}")

    return mrt_direct, fits


def intermittent_correction(h, t_star_steps):
    h = h.copy()
    N = len(h)
    i = 0
    while i < N:
        if h[i] == 0:
            start = i
            while i < N and h[i] == 0:
                i += 1
            end = i
            if end - start <= t_star_steps:
                h[start:end] = 1
        else:
            i += 1
    return h


def get_binary(structures, cutoff, ion_symbol, t_star_steps, inter=True):
    h_trj = []
    for atoms in structures:
        symbols = np.array(atoms.get_chemical_symbols())
        i, j, S, d = ase_neighbor_list("ijSd", atoms, cutoff=cutoff)
        i_ionO = np.where((symbols[i] == ion_symbol) & (symbols[j] == "O"))[0]

        i_O = np.where(symbols == "O")[0]
        h = np.zeros(len(atoms))
        h[j[i_ionO]] = 1
        h = h[i_O]
        h_trj.append(h)
    h_trj = np.array(h_trj)
    if not inter:
        return h_trj
    for i, h in enumerate(h_trj.T):
        h_trj[:, i] = intermittent_correction(h, t_star_steps)
    return h_trj


def plot_convergence_imm(structures, cutoff, ion_symbol, dt, t_star_steps,
                          n_points, outfile):
    n_frames = len(structures)
    steps_conv = np.linspace(100, n_frames, n_points, dtype=int)
    steps_conv = np.unique(np.clip(steps_conv, 2, n_frames))
    mrt_conv = []

    for n in steps_conv:
        h_sub = get_binary(structures[:n], cutoff, ion_symbol, t_star_steps, inter=False)
        steps = np.linspace(1, max(h_sub.shape[0] - 1, 1), 200, dtype=int)
        n_imm = compute_imm(h_sub, tstar=t_star_steps, t_values=steps, show_progress=False)
        t_ps = steps * dt
        if n_imm[0] > 0:
            S = n_imm / n_imm[0]
            mrt_conv.append(trapezoid(S, t_ps))
        else:
            mrt_conv.append(np.nan)

    time_ps = steps_conv * dt
    mrt_conv = np.array(mrt_conv, dtype=float)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(time_ps, mrt_conv, "o-", lw=1.5)
    ax.set_xlabel("total time used (ps)")
    ax.set_ylabel("MRT (ps)")
    ax.set_title(f"MRT convergence -- {ion_symbol}")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.close(fig)
    print(f"  -> Saved: {outfile}")

    return time_ps, mrt_conv


# ==========================================================================
# Per-job output files (each job writes only its OWN files -- no shared
# file is ever opened by more than one worker, so this is safe under
# arbitrary parallelism / process interleaving)
# ==========================================================================

SUMMARY_FIELDS = [
    "tag", "model", "ion", "traj_path", "n_frames", "dt_ps", "t_star_steps",
    "mrt_imm", "mrt_bi", "tau1", "tau2", "A", "mrt_kww", "tau_kww", "beta_kww",
    "status",
]


def write_summary_csv(path, row):
    """Single-row CSV with a fixed column order; missing keys -> blank."""
    full_row = {k: row.get(k, "") for k in SUMMARY_FIELDS}
    pd.DataFrame([full_row], columns=SUMMARY_FIELDS).to_csv(path, index=False)


def write_convergence_csv(path, time_ps, mrt_ps):
    np.savetxt(path, np.column_stack((time_ps, mrt_ps)),
               delimiter=",", header="time_ps,mrt_ps", comments="")


# ==========================================================================
# Discovery: find <model>/<ion>/.../<traj-file>
# ==========================================================================

def find_ion_symbol(rel_parts, requested_ions=None):
    """Scan path components (deepest first) for a token matching a known
    ion symbol -- same substring convention as the original script."""
    keys = requested_ions if requested_ions else list(ION_CONFIG.keys())
    for part in reversed(rel_parts):
        for key in keys:
            if key.lower() == part.lower() or key.lower() in part.lower():
                return key
    return None


def discover_jobs(project_root, traj_filename, requested_ions=None):
    """Recursively find every traj_filename under project_root and tag
    it with (model, ion) inferred from its path."""
    jobs = []
    project_root = Path(project_root)
    for dirpath, _, filenames in os.walk(project_root):
        if traj_filename not in filenames:
            continue
        traj_path = Path(dirpath) / traj_filename
        rel_dir = Path(dirpath).relative_to(project_root)
        rel_parts = rel_dir.parts
        if not rel_parts:
            print(f"[SKIP] {traj_path}: sits directly in project_root, no model/ion in path")
            continue

        ion_symbol = find_ion_symbol(rel_parts, requested_ions)
        if ion_symbol is None:
            print(f"[SKIP] {traj_path}: no recognized ion in path {rel_parts}")
            continue

        model_name = rel_parts[0]
        # use the full relative path (minus root) as a unique, readable tag
        tag = "_".join(rel_parts)
        jobs.append({
            "model": model_name,
            "ion": ion_symbol,
            "traj_path": str(traj_path),
            "rel_dir": str(rel_dir),
            "tag": tag,
        })
    return jobs


# ==========================================================================
# Per-job worker (runs in its own process)
# ==========================================================================

def process_job(job_params):
    job = job_params["job"]
    a = job_params["args"]

    model = job["model"]
    ion = job["ion"]
    tag = job["tag"]
    traj_path = job["traj_path"]
    cutoff = ION_CONFIG[ion]

    out_dir = Path(a["results_dir"]) / ion
    out_dir.mkdir(parents=True, exist_ok=True)

    imm_png = out_dir / f"{tag}_imm.png"
    conv_png = out_dir / f"{tag}_convergence.png"
    conv_csv = out_dir / f"{tag}_convergence.csv"
    summary_csv = out_dir / f"{tag}_mrt_summary.csv"
    log_path = out_dir / f"{tag}_log.txt"

    # Every path written by this job is unique to (ion, tag), so two
    # workers never touch the same file -- safe to run fully in parallel.
    if a["skip_existing"] and summary_csv.exists():
        try:
            prev = pd.read_csv(summary_csv).iloc[0].to_dict()
            prev["status"] = str(prev.get("status", "")) + " (skipped, reused existing)"
            return prev
        except Exception:
            pass  # fall through and recompute if the existing file is unreadable

    result = {"model": model, "ion": ion, "tag": tag, "traj_path": traj_path}

    with open(log_path, "w") as logf, contextlib.redirect_stdout(logf):
        try:
            print(f"=== {tag} (ion={ion}, cutoff={cutoff} A) ===")
            print(f"traj: {traj_path}")

            structures = read(traj_path, index=f"::{a['skip']}")
            n_frames = len(structures)
            print(f"loaded {n_frames} frames after ::{a['skip']} subsampling")

            if n_frames < 20:
                raise RuntimeError(f"only {n_frames} frames after subsampling -- too few")

            DT = a["dt"] * a["skip"]
            t_star_steps = max(1, a["tstar_raw_frames"] // a["skip"])

            h = get_binary(structures, cutoff, ion, t_star_steps, inter=False)
            steps = np.linspace(1, h.shape[0] - 1, a["n_lag_points"], dtype=int)
            n = compute_imm(h, tstar=t_star_steps, t_values=steps, show_progress=False)
            t_ps = steps * DT

            mrt, fits = postprocess_imm(t_ps, n, label=tag, outfile=str(imm_png))

            conv_time_ps, conv_mrt_ps = plot_convergence_imm(
                structures, cutoff, ion, DT, t_star_steps,
                n_points=a["n_conv_points"], outfile=str(conv_png))
            write_convergence_csv(conv_csv, conv_time_ps, conv_mrt_ps)

            result.update({
                "n_frames": n_frames,
                "dt_ps": DT,
                "t_star_steps": t_star_steps,
                "mrt_imm": round(mrt, 4),
                "status": "ok",
            })
            if "bi" in fits:
                A, t1, t2, mrt_bi = fits["bi"]
                result.update({"mrt_bi": round(mrt_bi, 4), "tau1": round(t1, 4),
                                "tau2": round(t2, 4), "A": round(A, 4)})
            if "kww" in fits:
                tau_s, beta, mrt_kww = fits["kww"]
                result.update({"mrt_kww": round(mrt_kww, 4), "tau_kww": round(tau_s, 4),
                                "beta_kww": round(beta, 4)})

            print("=== done ===")
        except Exception as exc:
            print(f"ERROR: {exc}")
            traceback.print_exc()
            result["status"] = f"failed: {exc}"

    # Written once, by this worker only, to a file no other job ever
    # touches -- this is the record the plotting script reads.
    write_summary_csv(summary_csv, result)

    return result


# ==========================================================================
# Main
# ==========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compute ion mean residence times (MRT/IMM), parallelized "
                     "over every <model>/<ion>/.../<traj-file> found under project_root.")
    parser.add_argument("project_root",
                         help="Root directory to search recursively for trajectories")
    parser.add_argument("--traj-file", default="positions.lammpstrj",
                         help="Trajectory filename to look for (default: positions.lammpstrj)")
    parser.add_argument("--results-dir", default="MRT_result",
                         help="Output root; results go to <results-dir>/<ion>/ (default: MRT_result)")
    parser.add_argument("--ions", nargs="+", default=None,
                         help="Only process these ions (default: all recognized ion folders found)")
    parser.add_argument("--workers", type=int, default=None,
                         help="Number of worker processes (default: min(n_jobs, cpu_count()-1))")
    parser.add_argument("--dt", type=float, default=0.05,
                         help="Raw MD timestep between saved frames, in ps (default: 0.05)")
    parser.add_argument("--skip", type=int, default=10,
                         help="Subsample every N-th frame from the raw trajectory (default: 10)")
    parser.add_argument("--tstar-raw-frames", type=int, default=20,
                         help="Gap-tolerance threshold in RAW frames, matches the original "
                              "'t_star_steps = 20 // SKIP' convention (default: 20, i.e. ~1 ps)")
    parser.add_argument("--n-lag-points", type=int, default=1000,
                         help="Number of lag-time points for the IMM curve (default: 1000)")
    parser.add_argument("--n-conv-points", type=int, default=10,
                         help="Number of points in the MRT convergence plot (default: 10)")
    parser.add_argument("--skip-existing", action="store_true",
                         help="Skip recomputation if <tag>_mrt_summary.csv already exists "
                              "for a job, reusing its stored values (resume-safe reruns)")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if not project_root.is_dir():
        print(f"Project root not found: {project_root}")
        sys.exit(1)

    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    jobs = discover_jobs(project_root, args.traj_file, args.ions)
    if not jobs:
        print("No matching trajectories found.")
        sys.exit(1)

    print(f"Found {len(jobs)} trajectory job(s) across "
          f"{len({j['ion'] for j in jobs})} ion(s):")
    for j in jobs:
        print(f"  [{j['ion']}] {j['rel_dir']}")

    a = vars(args)
    job_params = [{"job": j, "args": a} for j in jobs]

    n_workers = args.workers or min(len(job_params), max(1, cpu_count() - 1))
    print(f"\nLaunching {n_workers} worker process(es) over {len(job_params)} job(s)\n")

    all_results = []
    with Pool(processes=n_workers) as pool:
        for res in tqdm.tqdm(pool.imap_unordered(process_job, job_params),
                              total=len(job_params), desc="jobs"):
            all_results.append(res)
            status = res.get("status", "?")
            print(f"  [{res['ion']}] {res['tag']}: {status}")

    df = pd.DataFrame(all_results)
    csv_out = results_dir / "mrt_results.csv"
    df.to_csv(csv_out, index=False)

    ok = df[df["status"] == "ok"] if "status" in df else df.iloc[0:0]
    failed = df[df["status"].astype(str).str.startswith("failed")] if "status" in df else df.iloc[0:0]

    print(f"\nDone. {len(ok)}/{len(df)} succeeded.")
    if len(failed):
        print(f"Failed ({len(failed)}):")
        for _, row in failed.iterrows():
            print(f"  [{row['ion']}] {row['tag']}: {row['status']}")
    print(f"\nAggregated CSV: {csv_out}")
    print(f"Per-ion summaries: {results_dir}/<ion>/<tag>_mrt_summary.csv")
    print(f"Per-ion convergence data: {results_dir}/<ion>/<tag>_convergence.csv")
    print(f"Per-ion plots/logs under: {results_dir}/<ion>/")

    if len(failed):
        sys.exit(1)


if __name__ == "__main__":
    main()
