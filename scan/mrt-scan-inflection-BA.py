import argparse
import contextlib
import os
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
from scipy.signal import find_peaks

"""
Block-averaging (BA) variant of mrt-scan-inflection.py: gives each ion's MRT
a second, independent uncertainty estimate by splitting its trajectory into
--blocks (default 5) CONTIGUOUS time chunks and recomputing mrt_imm/mrt_bi/
mrt_kww independently in each. The REPORTED POINT ESTIMATE is always the
WHOLE-trajectory value (identical algorithm/data to mrt-scan-inflection.py,
computed fresh here rather than copied from its output, so it's guaranteed
consistent with whatever trajectory length is on disk right now) -- the
blocks are used ONLY to derive the uncertainty on that point estimate, as
the standard error of the mean across blocks (SEM = std(ddof=1)/sqrt
(n_blocks_ok)), the standard block-averaging uncertainty convention for MD
observables (Flyvbjerg & Petersen 1989; Allen & Tildesley). The per-block
values themselves are never averaged into the reported mrt_imm/mrt_bi/
mrt_kww, since each individual block estimate is more biased than the
whole-trajectory one (see the CAVEAT below). This is unrelated to scan.py's
RDF block scheme, which shuffles frame order before chunking -- not valid
here, since MRT depends on the temporal correlation between frames at a lag
t, which shuffling would destroy. Blocks here are contiguous slices of the
(already subsampled) frame sequence.

CAVEAT (always read this before trusting the numbers): splitting one
trajectory into short contiguous blocks systematically censors any exchange
event that would have lasted longer than a single block's own duration --
you simply cannot observe a residence time longer than the block it's
measured in. For slow-exchanging ions (multivalent cations, lanthanides)
each block's own estimate is a likely underestimate, and the resulting SEM
an under-statement of the true uncertainty. Treat this SEM as a cheap
complementary diagnostic, not a replacement for the convergence-tail-proxy
error already used elsewhere (mrt-scan-inflection.py / plot-mrt-rdf.py's
default --mrt-err-source=convergence fallback).

Does not touch mrt-scan-inflection.py, its output, or its plots. Writes a
separate <tag>_BA_mrt_summary.csv per ion (note the "_BA" in the filename)
with a plotting-script-compatible "mrt_imm_sem" column, so
scan/plot-mrt-rdf.py's existing --mrt-err-source=auto/column logic picks it
up automatically when pointed at this script's --results-dir -- no changes
needed there. No per-block plots and no convergence-curve step are produced
(out of scope for this script; see mrt-scan-inflection.py for those).

Usage:
    python mrt-scan-inflection-BA.py PET-SOL-S-nostress \\
        --traj-file cleaned-trj.xyz --results-dir result-mrt-2ps-BA/PET-SOL-S-nostress \\
        --tstar-raw-frames 40 --rdf-cutoff-dir result/PET-SOL-S-nostress --blocks 5
"""

# --------------------------------------------------------------------------
# Ion -> ion-O coordination-shell cutoff (Angstrom) -- FALLBACK only, used
# whenever an RDF-derived cutoff is unavailable or fails its sanity check
# (see determine_shell_cutoff below). Duplicated verbatim from
# mrt-scan-inflection.py, matching this repo's existing per-script
# ION_CONFIG-duplication convention (see CLAUDE.md).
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
# RDF-derived shell cutoff -- identical to mrt-scan-inflection.py
# ==========================================================================

def _smooth_rdf(r, g, sigma_A):
    """Gaussian-smooth g(r) with physically appropriate boundary handling:
    zero-padded at r=0 (g(r) is genuinely zero there -- a Dirichlet
    boundary), edge-padded at the r_max end (an artificial minimum-image
    cutoff, not a physical boundary -- Neumann/flat extension). sigma_A
    is the smoothing bandwidth in Angstrom; sigma=0 skips smoothing.
    """
    if sigma_A <= 0:
        return g
    from scipy.ndimage import gaussian_filter1d
    bin_width = r[1] - r[0]
    sigma_pts = max(sigma_A / bin_width, 1e-6)
    pad = int(np.ceil(sigma_pts * 4))
    g_left = np.zeros(pad)
    g_right = np.full(pad, g[-1])
    g_padded = np.concatenate([g_left, g, g_right])
    g_smooth_padded = gaussian_filter1d(g_padded, sigma=sigma_pts, mode="nearest")
    return g_smooth_padded[pad:-pad]


def _first_inflection_after_peak(r_s, g_s, imax):
    """First inflection point after the peak at index imax -- the steepest-
    descent point on the peak's trailing edge. See mrt-scan-inflection.py
    for the full rationale (matches Agnew et al. 2025's MB-nrg halide RDF
    convention; needs no prominence threshold, unlike minimum-hunting).
    Returns (index, r_value) or (None, None) if no sign change is found.
    """
    g_tail = g_s[imax:]
    r_tail = r_s[imax:]
    if len(g_tail) < 5:
        return None, None
    d2 = np.gradient(np.gradient(g_tail, r_tail), r_tail)
    sign = np.sign(d2)
    for i in range(2, len(sign) - 1):
        if sign[i] < 0 and sign[i + 1] > 0:
            d2a, d2b = d2[i], d2[i + 1]
            ra, rb = r_tail[i], r_tail[i + 1]
            frac = -d2a / (d2b - d2a)
            r_cross = ra + frac * (rb - ra)
            return imax + i, r_cross
    return None, None


def determine_shell_cutoff(rdf_root, ion, fallback_cutoff, r_min=1.0,
                            min_height=1.05, prominence=0.05, smooth_sigma_A=0.08,
                            max_cutoff_A=5.5, max_shell_width_A=3.0,
                            method="inflection"):
    """Determine the ion-O coordination-shell cutoff from <rdf_root>/<ion>/<ion>O.csv.
    Identical logic to mrt-scan-inflection.py -- see that file for the full
    docstring. Returns (cutoff, source, detail); source is "rdf" or
    "fallback", detail is a human-readable string always printed into the
    per-job log so a bad/rejected detection is never silent.
    """
    if not rdf_root:
        return fallback_cutoff, "fallback", "no --rdf-cutoff-dir given"

    csv_path = Path(rdf_root) / ion / f"{ion}O.csv"
    if not csv_path.is_file():
        return fallback_cutoff, "fallback", f"RDF file not found: {csv_path}"

    try:
        arr = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    except Exception as e:
        return fallback_cutoff, "fallback", f"could not read {csv_path}: {e}"

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    r, g = arr[:, 0], arr[:, 1]
    g_smooth = _smooth_rdf(r, g, smooth_sigma_A)

    mask = r >= r_min
    r_s, g_s = r[mask], g_smooth[mask]
    if len(r_s) < 3:
        return fallback_cutoff, "fallback", f"too few RDF points above r_min={r_min}"

    peaks, _ = find_peaks(g_s, height=min_height, prominence=prominence)
    if len(peaks) == 0:
        return fallback_cutoff, "fallback", "no clear first peak found in (smoothed) RDF"
    imax = peaks[0]
    r_peak = r_s[imax]

    if method == "inflection":
        _, r_candidate = _first_inflection_after_peak(r_s, g_s, imax)
        if r_candidate is None:
            return fallback_cutoff, "fallback", (
                f"no inflection point found after the peak at r={r_peak:.2f} A "
                f"(curve still concave-down through the end of the data)")
    elif method == "minimum":
        mins, _ = find_peaks(-g_s[imax:], prominence=prominence)
        if len(mins) == 0:
            return fallback_cutoff, "fallback", (
                f"no clear minimum found after the peak at r={r_peak:.2f} A "
                f"(RDF may be too shallow/flat here -- see sanity checks)")
        imin = imax + mins[0]
        r_candidate = r_s[imin]
    else:
        raise ValueError(f"unknown method: {method!r} (expected 'inflection' or 'minimum')")

    shell_width = r_candidate - r_peak
    if r_candidate > max_cutoff_A:
        return fallback_cutoff, "fallback", (
            f"detected {method} at r={r_candidate:.2f} A exceeds sanity ceiling "
            f"({max_cutoff_A} A) -- likely a second-shell feature, not the first "
            f"shell boundary; falling back to ION_CONFIG={fallback_cutoff}")
    if shell_width > max_shell_width_A:
        return fallback_cutoff, "fallback", (
            f"first-shell width r_min-r_max={shell_width:.2f} A exceeds sanity "
            f"ceiling ({max_shell_width_A} A) -- implausibly wide shell; "
            f"falling back to ION_CONFIG={fallback_cutoff}")

    return float(r_candidate), "rdf", (
        f"RDF-derived cutoff r={r_candidate:.3f} A (peak at r={r_peak:.3f} A, "
        f"width={shell_width:.2f} A)")


# ==========================================================================
# Core IMM / MRT machinery -- identical to mrt-scan-inflection.py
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
    return np.array(h_trj)


# ==========================================================================
# Block-averaged MRT: split h into --blocks contiguous chunks, compute
# mrt_imm/mrt_bi/mrt_kww independently per chunk, return per-estimator
# mean/SEM/raw-block-std/n_ok. A chunk failing (too few frames, a bad fit,
# or any other error) is dropped with a printed [WARN] and does not abort
# the job -- consistent with this project's "never fail silently, never
# fabricate a value" convention (see CLAUDE.md).
# ==========================================================================

def _mrt_estimates(t_ps, S, label=""):
    """mrt_imm (direct integral) + bi-exp/KWW fits for one survival curve
    S(t_ps). Returns dict with whatever succeeded ("imm" always present if
    S is valid; "bi"/"kww" only on a successful fit). Shared by both the
    whole-trajectory point estimate and each block's estimate below, so the
    two use identical math (mrt-scan-inflection.py's postprocess_imm, minus
    the plotting)."""
    out = {"imm": float(trapezoid(S, t_ps))}

    try:
        p0 = [0.5, t_ps[len(t_ps) // 10], t_ps[len(t_ps) // 2]]
        popt, _ = curve_fit(biexp, t_ps, S, p0=p0,
                             bounds=([0, 0, 0], [1, np.inf, np.inf]), maxfev=50000)
        A, t1, t2 = popt
        if t1 > t2:
            t1, t2, A = t2, t1, 1 - A
        out["bi"] = float(A * t1 + (1 - A) * t2)
    except Exception as e:
        print(f"  [WARN] {label}bi-exp fit failed ({e})")

    try:
        popt, _ = curve_fit(stretched, t_ps, S,
                             p0=[t_ps[len(t_ps) // 2], 0.8],
                             bounds=([0, 0.1], [np.inf, 1.0]), maxfev=20000)
        tau_s, beta = popt
        out["kww"] = float((tau_s / beta) * gfn(1.0 / beta))
    except Exception as e:
        print(f"  [WARN] {label}KWW fit failed ({e})")

    return out


def compute_full_mrt(h, t_star_steps, DT, n_lag_points):
    """Point estimate from the WHOLE (un-split) trajectory -- identical
    algorithm and data to mrt-scan-inflection.py's process_job, so this is
    the same number that script would report. This is what gets reported
    as mrt_imm/mrt_bi/mrt_kww; compute_block_mrt below only supplies the
    uncertainty, never the point estimate itself."""
    steps = np.linspace(1, h.shape[0] - 1, n_lag_points, dtype=int)
    n = compute_imm(h, tstar=t_star_steps, t_values=steps, show_progress=False)
    S = n / n[0]
    t_ps = steps * DT
    return _mrt_estimates(t_ps, S)


def compute_block_mrt(h, t_star_steps, DT, n_blocks, n_lag_points):
    """Block-to-block spread ONLY -- used for mean/SEM/std as the
    uncertainty on compute_full_mrt's point estimate, never as the point
    estimate itself (block estimates are individually more biased than the
    full-trajectory one -- see the module docstring's censoring caveat)."""
    T = h.shape[0]
    edges = np.linspace(0, T, n_blocks + 1, dtype=int)

    vals = {"imm": [], "bi": [], "kww": []}

    for b in range(n_blocks):
        h_b = h[edges[b]:edges[b + 1]]
        Tb = h_b.shape[0]
        if Tb < 20:
            print(f"  [WARN] block {b}: only {Tb} frames -- too few, skipping block")
            continue

        try:
            n_lag_b = min(n_lag_points, Tb - 1)
            steps_b = np.linspace(1, Tb - 1, n_lag_b, dtype=int)
            n_b = compute_imm(h_b, tstar=t_star_steps, t_values=steps_b, show_progress=False)
            if n_b[0] <= 0:
                print(f"  [WARN] block {b}: n(t) is zero at the first lag, cannot "
                      f"normalize the survival curve -- skipping block")
                continue
            S_b = n_b / n_b[0]
            t_ps_b = steps_b * DT
        except Exception as e:
            print(f"  [WARN] block {b}: IMM computation failed ({e}) -- skipping block")
            continue

        est = _mrt_estimates(t_ps_b, S_b, label=f"block {b}: ")
        for name, key in (("mrt_imm", "imm"), ("mrt_bi", "bi"), ("mrt_kww", "kww")):
            if key in est:
                vals[key].append(est[key])

    stats = {}
    for name, key in (("mrt_imm", "imm"), ("mrt_bi", "bi"), ("mrt_kww", "kww")):
        v = vals[key]
        n_ok = len(v)
        if n_ok < 2:
            stats[name] = (None, None, n_ok)
            continue
        arr = np.asarray(v, dtype=float)
        block_std = float(arr.std(ddof=1))
        sem = block_std / np.sqrt(n_ok)
        stats[name] = (sem, block_std, n_ok)
    return stats


# ==========================================================================
# Per-job output (each job writes only its OWN files, safe under arbitrary
# parallelism, same as mrt-scan-inflection.py). No plots are produced here.
# ==========================================================================

SUMMARY_FIELDS_BA = [
    "tag", "model", "ion", "traj_path", "n_frames", "n_blocks",
    "dt_ps", "t_star_steps", "cutoff_A", "cutoff_source",
    "mrt_imm", "mrt_imm_sem", "mrt_imm_block_std", "mrt_imm_n_ok",
    "mrt_bi", "mrt_bi_sem", "mrt_bi_block_std", "mrt_bi_n_ok",
    "mrt_kww", "mrt_kww_sem", "mrt_kww_block_std", "mrt_kww_n_ok",
    "status",
]


def write_summary_csv_ba(path, row):
    """Single-row CSV with a fixed column order; missing keys -> blank."""
    full_row = {k: row.get(k, "") for k in SUMMARY_FIELDS_BA}
    pd.DataFrame([full_row], columns=SUMMARY_FIELDS_BA).to_csv(path, index=False)


# ==========================================================================
# Discovery: find <model>/<ion>/.../<traj-file> -- identical to
# mrt-scan-inflection.py
# ==========================================================================

def find_ion_symbol(rel_parts, requested_ions=None):
    keys = requested_ions if requested_ions else list(ION_CONFIG.keys())
    for part in reversed(rel_parts):
        for key in keys:
            if key.lower() == part.lower() or key.lower() in part.lower():
                return key
    return None


def discover_jobs(project_root, traj_filename, requested_ions=None):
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

    cutoff, cutoff_source, cutoff_detail = determine_shell_cutoff(
        a.get("rdf_cutoff_dir"), ion, ION_CONFIG[ion],
        r_min=a.get("rdf_cutoff_r_min", 1.0),
        min_height=a.get("rdf_cutoff_min_height", 1.05),
        prominence=a.get("rdf_cutoff_prominence", 0.05),
        smooth_sigma_A=a.get("rdf_cutoff_smooth_sigma", 0.08),
        max_cutoff_A=a.get("rdf_cutoff_max", 5.5),
        max_shell_width_A=a.get("rdf_cutoff_max_width", 3.0),
        method=a.get("rdf_cutoff_method", "inflection"),
    )

    out_dir = Path(a["results_dir"]) / ion
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = out_dir / f"{tag}_BA_mrt_summary.csv"
    log_path = out_dir / f"{tag}_BA_log.txt"

    if a["skip_existing"] and summary_csv.exists():
        try:
            prev = pd.read_csv(summary_csv).iloc[0].to_dict()
            prev["status"] = str(prev.get("status", "")) + " (skipped, reused existing)"
            return prev
        except Exception:
            pass  # fall through and recompute if the existing file is unreadable

    result = {"model": model, "ion": ion, "tag": tag, "traj_path": traj_path,
              "n_blocks": a["blocks"],
              "cutoff_A": round(cutoff, 3), "cutoff_source": cutoff_source}

    with open(log_path, "w") as logf, contextlib.redirect_stdout(logf):
        try:
            print(f"=== {tag} BLOCK-AVERAGED (ion={ion}, cutoff={cutoff:.3f} A "
                  f"[{cutoff_source}], blocks={a['blocks']}) ===")
            print(f"  cutoff detail: {cutoff_detail}")
            print(f"traj: {traj_path}")

            structures = read(traj_path, index=f"::{a['skip']}")
            n_frames = len(structures)
            print(f"loaded {n_frames} frames after ::{a['skip']} subsampling")

            if n_frames < 20 * a["blocks"]:
                raise RuntimeError(f"only {n_frames} frames after subsampling -- too few "
                                    f"to split into {a['blocks']} usable blocks")

            DT = a["dt"] * a["skip"]
            t_star_steps = max(1, a["tstar_raw_frames"] // a["skip"])

            h = get_binary(structures, cutoff, ion, t_star_steps, inter=False)

            # Point estimate: the WHOLE trajectory, same as mrt-scan-inflection.py
            # would report. Blocks below supply only the uncertainty on it.
            full = compute_full_mrt(h, t_star_steps, DT, a["n_lag_points"])
            stats = compute_block_mrt(h, t_star_steps, DT, a["blocks"], a["n_lag_points"])

            result.update({"n_frames": n_frames, "dt_ps": DT, "t_star_steps": t_star_steps})
            for name, key in (("mrt_imm", "imm"), ("mrt_bi", "bi"), ("mrt_kww", "kww")):
                sem, block_std, n_ok = stats[name]
                result[name] = round(full[key], 4) if key in full else ""
                result[f"{name}_sem"] = round(sem, 4) if sem is not None else ""
                result[f"{name}_block_std"] = round(block_std, 4) if block_std is not None else ""
                result[f"{name}_n_ok"] = n_ok
                print(f"  {name}: whole_traj={result[name]}  sem(BA)={result[f'{name}_sem']}  "
                      f"block_std(BA)={result[f'{name}_block_std']}  n_ok={n_ok}/{a['blocks']}")

            if "imm" not in full:
                result["status"] = "failed: whole-trajectory mrt_imm could not be computed"
            else:
                result["status"] = "ok"
                if stats["mrt_imm"][2] < 2:
                    print(f"  [NOTE] mrt_imm_sem unavailable: fewer than 2 usable blocks "
                          f"(n_ok={stats['mrt_imm'][2]}/{a['blocks']})")

            print("=== done ===")
        except Exception as exc:
            print(f"ERROR: {exc}")
            traceback.print_exc()
            result["status"] = f"failed: {exc}"

    write_summary_csv_ba(summary_csv, result)
    return result


# ==========================================================================
# Main
# ==========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Block-averaging (BA) variant of mrt-scan-inflection.py: reports the "
                     "same whole-trajectory MRT point estimate, with an added SEM computed "
                     "from --blocks contiguous chunks. Does not modify mrt-scan-inflection.py.")
    parser.add_argument("project_root",
                         help="Root directory to search recursively for trajectories")
    parser.add_argument("--traj-file", default="positions.lammpstrj",
                         help="Trajectory filename to look for (default: positions.lammpstrj)")
    parser.add_argument("--results-dir", default="MRT_result_BA",
                         help="Output root; results go to <results-dir>/<ion>/ "
                              "(default: MRT_result_BA)")
    parser.add_argument("--ions", nargs="+", default=None,
                         help="Only process these ions (default: all recognized ion folders found)")
    parser.add_argument("--blocks", type=int, default=5,
                         help="Number of contiguous time blocks to split each trajectory "
                              "into for the block-averaging uncertainty estimate (default: 5)")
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
                         help="Number of lag-time points for the IMM curve, per block -- "
                              "capped to each block's own frame count if smaller (default: 1000)")
    parser.add_argument("--skip-existing", action="store_true",
                         help="Skip recomputation if <tag>_BA_mrt_summary.csv already exists "
                              "for a job, reusing its stored values (resume-safe reruns)")
    parser.add_argument("--rdf-cutoff-dir", default=None,
                         help="Root of an RDF results folder (layout <ion>/<ion>O.csv). If "
                              "given, the ion-O shell cutoff is taken from that ion's RDF "
                              "(see --rdf-cutoff-method) instead of the hardcoded ION_CONFIG "
                              "table, with a sanity-checked fallback to ION_CONFIG.")
    parser.add_argument("--rdf-cutoff-method", default="inflection",
                         choices=["inflection", "minimum"],
                         help="How to locate the shell boundary on the RDF (default: inflection).")
    parser.add_argument("--rdf-cutoff-r-min", type=float, default=1.0,
                         help="Ignore r below this (A) when searching the RDF (default: 1.0)")
    parser.add_argument("--rdf-cutoff-min-height", type=float, default=1.05,
                         help="Minimum g(r) height to count as the first peak (default: 1.05)")
    parser.add_argument("--rdf-cutoff-prominence", type=float, default=0.05,
                         help="Minimum peak/valley prominence for scipy.find_peaks (default: 0.05)")
    parser.add_argument("--rdf-cutoff-smooth-sigma", type=float, default=0.08,
                         help="Gaussian smoothing bandwidth (A) applied to the RDF before "
                              "peak/minimum detection (default: 0.08)")
    parser.add_argument("--rdf-cutoff-max", type=float, default=5.5,
                         help="Sanity ceiling (A): a detected minimum beyond this is rejected "
                              "(default: 5.5)")
    parser.add_argument("--rdf-cutoff-max-width", type=float, default=3.0,
                         help="Sanity ceiling (A) on (minimum position - peak position) "
                              "(default: 3.0)")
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
          f"{len({j['ion'] for j in jobs})} ion(s), {args.blocks} blocks each:")
    for j in jobs:
        print(f"  [{j['ion']}] {j['rel_dir']}")

    if args.rdf_cutoff_dir:
        print(f"\nUsing RDF-derived shell cutoffs from: {args.rdf_cutoff_dir}")
    else:
        print("\nUsing hardcoded ION_CONFIG shell cutoffs (no --rdf-cutoff-dir given)")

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
            print(f"  [{res['ion']}] {res['tag']}: {status}  "
                  f"mrt_imm={res.get('mrt_imm', '?')}+/-{res.get('mrt_imm_sem', '?')}")

    df = pd.DataFrame(all_results)
    csv_out = results_dir / "mrt_results_BA.csv"
    df.to_csv(csv_out, index=False)

    ok = df[df["status"] == "ok"] if "status" in df else df.iloc[0:0]
    failed = df[df["status"].astype(str).str.startswith("failed")] if "status" in df else df.iloc[0:0]

    print(f"\nDone. {len(ok)}/{len(df)} succeeded.")
    if len(failed):
        print(f"Failed ({len(failed)}):")
        for _, row in failed.iterrows():
            print(f"  [{row['ion']}] {row['tag']}: {row['status']}")
    print(f"\nAggregated CSV: {csv_out}")
    print(f"Per-ion summaries: {results_dir}/<ion>/<tag>_BA_mrt_summary.csv")

    if len(failed):
        sys.exit(1)


if __name__ == "__main__":
    main()
