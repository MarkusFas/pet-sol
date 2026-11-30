#!/usr/bin/env python3
"""
Mean residence time (MRT) of water around the salt ions (cation and anion)
in the high-concentration systems -- the same intermittent/IMM
(Impey-Madden-McDonald-style) survival-function approach with a
permanent-departure (stable-states) correction as the ion-scan project's
scan/mrt-scan-inflection.py (see repo CLAUDE.md), adapted for two things
that differ here:

  - Raw LAMMPS dump trajectories (positions_nvt.lammpstrj, id mass type
    element xu yu zu vx vy vz), same format high-conc's other scripts
    already read via ase.io.read(..., format="lammps-dump-text") -- not
    scan's cleaned-trj.xyz (itself just a renamed LAMMPS dump, per that
    script's own docstring).

  - MANY ions of the same species per box (e.g. 99 Na+ in a 3.0 M NaCl
    box), not scan's one-ion-per-box setup. scan/mrt-scan-inflection.py's
    get_binary ORs together "in shell of *some* ion of this species" across
    every ion instance -- fine with exactly one ion, but WRONG here: in a
    dense solution a water molecule can hop between different cations
    almost continuously, so that OR'd signal barely ever drops to zero and
    would silently report a far-too-long, meaningless "MRT". This script
    instead tracks each SAMPLED ION INSTANCE separately (its own water-O
    occupancy vector, its own IMM survival function, its own mrt_imm/
    mrt_bi/mrt_kww), then reports the mean +/- SEM over instances -- the
    physically correct per-ion residence time, at the cost of doing the
    per-ion-scan-style IMM computation --max-ions-per-species times per
    replica instead of once. To keep this tractable, only a random subset
    of the available ion instances is tracked per replica (default 15 of
    the ~50-99 available per species) -- an unbiased subsample (fixed seed
    for reproducibility), not an approximation of the physics itself: each
    tracked instance still gets the exact same per-ion IMM calculation
    scan.py's own single-ion boxes used.

Shell cutoff: the exact inflection-point method from
scan/mrt-scan-inflection.py (_smooth_rdf, _first_inflection_after_peak,
determine_shell_cutoff -- ported verbatim, same defaults), reading this
project's own <results_root>/<model>/<salt>/<Ion>O.csv (written by
scan.py, columns r,g(r),g_std) instead of scan's per-ion RDF layout. Same
ION_CONFIG hardcoded fallback (restricted to the 4 ions used here: Na, Ca,
Cs, Cl) if the RDF-derived cutoff is unavailable or fails its sanity check.

IMM survival function: get_permanent_leaves/compute_imm/postprocess_imm
ported verbatim from scan/mrt-scan-inflection.py (same permanent-departure
tstar logic, same trapezoid direct-integral mrt_imm as primary estimator,
same bi-exponential/KWW fits as secondary cross-checks with no formal
error -- their curve_fit covariance is computed and discarded, exactly as
upstream). Unlike scan.py, mrt_bi/mrt_kww/tau*/beta* here still come with
NO formal error, but mrt_imm now has a genuine, principled error bar: the
SEM across independently-sampled ion instances (pooled over all 4
replicas) -- not scan's non-convergence proxy (std of a convergence
curve's tail), since here there IS a real independent-sample axis (the ion
instances) that scan's single-ion boxes never had.

Usage:
    python mrt_water_exchange.py 3M/runs --results-root 3M/results
    python mrt_water_exchange.py 3M/runs --salts NaCl1_3.0M --species cation \\
        --max-ions-per-species 3 --skip 50 --n-lag-points 30 --stop 2000
"""

import argparse
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read
from scipy.optimize import curve_fit
from scipy.integrate import trapezoid
from scipy.special import gamma as gamma_fn
import vesin

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── salt -> (cation symbol, anion symbol) ──────────────────────────────────
SALT_IONS = {
    "NaCl1_3.0M": ("Na", "Cl"),
    "CaCl2_3.0M": ("Ca", "Cl"),
    "CsCl1_3.0M": ("Cs", "Cl"),
    "NaCl1_1.0M": ("Na", "Cl"),
    "CaCl2_1.0M": ("Ca", "Cl"),
    "CsCl1_1.0M": ("Cs", "Cl"),
    "MgCl2_1.0M": ("Mg", "Cl"),
}
DEFAULT_MODELS = [
    "pet_sol-s-best_nostress",
    "pet_sol-s-best_nostress_D3_r20",
    "pet-mad-1.5-s_40nn_nostress",
]

# ── ION_CONFIG fallback, vendored verbatim (relevant subset) from
# scan/mrt-scan-inflection.py / scan/make_shell_summary_table.py ──────────
ION_CONFIG = {"Na": 3.2, "Ca": 3.2, "Cs": 4.0, "Cl": 3.7, "Mg": 2.8}  # Mg: fallback as mrt-scan-inflection.py

N_REPLICAS = 4


# ============================================================================
# Shell-cutoff detection -- ported verbatim from
# scan/mrt-scan-inflection.py (same algorithm/defaults make_shell_summary_table.py
# vendors too), just re-pointed at this project's RDF CSV layout.
# ============================================================================

def _smooth_rdf(r, g, sigma_A):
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


def _first_minimum_after_peak(r_s, g_s, imax):
    """First local minimum of the smoothed RDF after the first peak, refined to the vertex of a
    parabola through the minimum bin and its two neighbours."""
    dg = np.diff(g_s[imax:])
    for i in range(1, len(dg)):
        if dg[i - 1] < 0 <= dg[i]:
            j = imax + i
            y0, y1, y2 = g_s[j - 1], g_s[j], g_s[j + 1]
            curv = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / curv if curv > 0 else 0.0
            return j, r_s[j] + off * (r_s[j + 1] - r_s[j])
    return None, None


def determine_shell_cutoff(results_root, model_dir, salt_dir_name, ion, args):
    """Returns (cutoff_A, source, detail). source is 'rdf' or 'fallback'.
    args.shell_cutoff (optional, default 'inflection'): 'inflection' = first inflection of g(r) after the first
    peak; 'minimum' = first minimum after the peak; 'cdf_inflection' = inflection of the running coordination
    number n(r) = 4 pi rho int g r^2 dr, i.e. the first minimum of r^2 g(r) after the peak with at least
    args.rdf_cutoff_prominence depth in units of r_peak^2 (scan/mrt-scan-inflection.py --rdf-cutoff-method
    cdf_inflection; used with --rdf-cutoff-smooth-sigma 0, i.e. on the raw RDF, for the paper MRTs)."""
    from scipy.signal import find_peaks
    fallback = ION_CONFIG[ion]
    csv_path = Path(results_root) / model_dir / salt_dir_name / f"{ion}O.csv"
    if not csv_path.is_file():
        return fallback, "fallback", f"{csv_path} not found"
    try:
        arr = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    except Exception as exc:
        return fallback, "fallback", f"failed to read {csv_path}: {exc}"
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    r, g = arr[:, 0], arr[:, 1]
    g_s = _smooth_rdf(r, g, args.rdf_cutoff_smooth_sigma)
    mask = r >= args.rdf_cutoff_r_min
    r_s, g_s = r[mask], g_s[mask]
    if len(r_s) < 3:
        return fallback, "fallback", "too few RDF points above r_min"

    peaks, _ = find_peaks(g_s, height=args.rdf_cutoff_min_height,
                           prominence=args.rdf_cutoff_prominence)
    if len(peaks) == 0:
        return fallback, "fallback", "no clear first peak found in (smoothed) RDF"
    imax = peaks[0]
    r_peak = r_s[imax]

    kind = getattr(args, "shell_cutoff", "inflection")
    if kind == "cdf_inflection":
        y = g_s * r_s ** 2 / r_peak ** 2
        mins, _ = find_peaks(-y[imax:], prominence=args.rdf_cutoff_prominence)
        r_candidate = r_s[imax + mins[0]] if len(mins) else None
    else:
        find = _first_minimum_after_peak if kind == "minimum" else _first_inflection_after_peak
        _, r_candidate = find(r_s, g_s, imax)
    if r_candidate is None:
        return fallback, "fallback", f"no {kind} found after the first peak"
    if r_candidate > args.rdf_cutoff_max:
        return fallback, "fallback", (f"{kind} at r={r_candidate:.2f} A exceeds "
                                       f"sanity ceiling {args.rdf_cutoff_max} A "
                                       "(likely a second-shell feature)")
    shell_width = r_candidate - r_peak
    if shell_width > args.rdf_cutoff_max_width:
        return fallback, "fallback", (f"shell width {shell_width:.2f} A exceeds "
                                       f"sanity ceiling {args.rdf_cutoff_max_width} A")
    return float(r_candidate), "rdf", f"peak={r_peak:.2f} A, boundary={r_candidate:.2f} A ({kind})"


# ============================================================================
# IMM survival function -- ported verbatim from scan/mrt-scan-inflection.py
# ============================================================================

def get_permanent_leaves(h_atom, tstar):
    """Start-frame indices of zero-runs of length >= tstar in a single
    atom's binary occupancy trace."""
    is_zero = h_atom == 0
    leaves = []
    i = 0
    n = len(is_zero)
    while i < n:
        if is_zero[i]:
            j = i
            while j < n and is_zero[j]:
                j += 1
            if j - i >= tstar:
                leaves.append(i)
            i = j
        else:
            i += 1
    return np.array(leaves, dtype=int)


def compute_imm(h, tstar, t_values):
    """h: (n_frames, N) binary occupancy. Returns n_out (len(t_values),)."""
    T, N = h.shape
    all_leaves = [get_permanent_leaves(h[:, i], tstar) for i in range(N)]
    n_out = np.zeros(len(t_values))
    for ti, t in enumerate(t_values):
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
                first_leave = np.where(idx < len(leaves), leaves[np.clip(idx, 0, len(leaves) - 1)], T)
                total += (first_leave >= valid_origins + t).sum()
        n_out[ti] = total / N
    return n_out


def _biexp(t, A, tau1, tau2):
    return A * np.exp(-t / tau1) + (1 - A) * np.exp(-t / tau2)


def _stretched(t, tau, beta):
    return np.exp(-(t / tau) ** beta)


S_CUT = 0.01  # survival level below which S(t) is treated as decayed


def make_lag_grid(n_frames, dense_steps=20, ratio=1.06, max_frac=1.0 / 3.0,
                   max_lag_steps=None):
    """Integer lag grid (in subsampled frames): t=0, every step up to
    `dense_steps`, then geometric with the given ratio out to
    min(max_frac * n_frames, max_lag_steps). A linear grid with a fixed number
    of points over the whole trajectory (the previous behaviour) is ~20 ps
    wide at 2.5 ns, wider than the whole S(t) decay of Na+/Cs+/Cl-, so the
    trapezoid MRT then measures the grid spacing, not the residence time."""
    t_max = int(max_frac * n_frames)
    if max_lag_steps is not None:
        t_max = min(t_max, int(max_lag_steps))
    t_max = max(t_max, dense_steps + 1)
    dense = np.arange(0, min(dense_steps, t_max) + 1)
    geo, t = [], float(dense[-1])
    while t < t_max:
        t = max(t * ratio, t + 1.0)
        geo.append(int(round(t)))
    return np.unique(np.concatenate([dense, np.array(geo, dtype=int)]).clip(max=t_max))


def postprocess_imm(n_imm, t_ps):
    """Returns (result, S): result is a dict with mrt_imm (always, if
    n_imm[0] > 0) and mrt_bi/mrt_kww (+ their parameters) where the fit
    succeeds -- never fabricated; S is the normalized survival curve, or
    None if n_imm[0] <= 0 (never occupied -- nothing to fit).

    n_imm[0] must be the t=0 value (the occupancy count) so S(0)=1. S(t) is
    integrated only up to the first lag where it falls below S_CUT (beyond
    that it is noise); the remaining tail is added analytically as
    S(t_cut)*tau_tail, with tau_tail from the log-slope of S between S=0.1 (or
    the first point) and the cut. If S never reaches S_CUT the curve is used as
    is and result['not_decayed']=True."""
    result = {}
    if n_imm[0] <= 0:
        return result, None
    S = n_imm / n_imm[0]
    below = np.where(S < S_CUT)[0]
    if len(below) == 0:
        result["not_decayed"] = True
        i_cut = len(S) - 1
    else:
        result["not_decayed"] = False
        i_cut = int(below[0])
    # keep a few points past the cut so the fits see the full tail
    i_fit = min(len(S), i_cut + 1 + max(3, i_cut // 4))
    S, t_ps = S[:i_fit], t_ps[:i_fit]
    i_int = min(i_cut, len(S) - 1)
    mrt = float(trapezoid(S[:i_int + 1], t_ps[:i_int + 1]))
    tail = 0.0
    if S[i_int] > 0:
        j = np.where(S[:i_int + 1] <= 0.1)[0]
        j = int(j[0]) if len(j) else 0
        if i_int > j and S[j] > S[i_int] > 0:
            tau_tail = (t_ps[i_int] - t_ps[j]) / np.log(S[j] / S[i_int])
            tail = float(S[i_int] * tau_tail)
    result["mrt_imm"] = mrt + tail
    result["tail_frac"] = tail / result["mrt_imm"] if result["mrt_imm"] > 0 else 0.0

    try:
        popt, _ = curve_fit(_biexp, t_ps, S,
                             p0=[0.5, t_ps[max(1, len(t_ps) // 10)], t_ps[len(t_ps) // 2]],
                             bounds=([0, 0, 0], [1, np.inf, np.inf]), maxfev=50000)
        A, tau1, tau2 = popt
        if tau1 > tau2:
            tau1, tau2, A = tau2, tau1, 1 - A
        result["tau1"], result["tau2"], result["A"] = float(tau1), float(tau2), float(A)
        result["mrt_bi"] = float(A * tau1 + (1 - A) * tau2)
    except Exception:
        pass

    try:
        popt, _ = curve_fit(_stretched, t_ps, S,
                             p0=[t_ps[len(t_ps) // 2], 0.8],
                             bounds=([0, 0.1], [np.inf, 1.0]), maxfev=20000)
        tau, beta = popt
        result["tau_kww"], result["beta_kww"] = float(tau), float(beta)
        result["mrt_kww"] = float((tau / beta) * gamma_fn(1.0 / beta))
    except Exception:
        pass

    return result, S


# ============================================================================
# Trajectory -> per-instance occupancy arrays
# ============================================================================

def build_instance_occupancy(traj_path, ion_symbol, cutoff, step, stop, max_ions,
                              rng):
    """Reads the trajectory once, builds a dense (n_frames, n_O) PER-WATER
    occupancy array for each of up to `max_ions` randomly-sampled ion
    instances -- occ[ion_idx][f, k] = True iff water oxygen k is within
    `cutoff` of THIS specific ion instance at frame f (i.e. the same shape/
    meaning as scan/mrt-scan-inflection.py's single-ion h array, just one
    per tracked instance here). All tracked instances are filled in a
    single pass over frames (one neighbor-list call per frame, bucketed to
    every tracked instance + the specific water it saw) rather than
    re-reading the trajectory per instance.

    Returns (dict instance_atom_id -> (n_frames, n_O) bool array, n_frames,
    n_O_total, sampled_instance_ids)."""
    index = f"0:{stop}:{step}" if stop is not None else f"::{step}"
    frames = read(str(traj_path), index=index, format="lammps-dump-text")
    if not isinstance(frames, list):
        frames = [frames]
    n_frames = len(frames)
    symbols = np.array(frames[0].get_chemical_symbols())
    O_indices = np.where(symbols == "O")[0]
    ion_indices_all = np.where(symbols == ion_symbol)[0]
    n_O = len(O_indices)

    n_sample = min(max_ions, len(ion_indices_all))
    sampled = np.sort(rng.choice(ion_indices_all, size=n_sample, replace=False))
    sampled_set = set(int(x) for x in sampled)

    occ = {int(idx): np.zeros((n_frames, n_O), dtype=bool) for idx in sampled}

    for f, atoms in enumerate(frames):
        i, j, _, _ = vesin.ase_neighbor_list("ijSd", atoms, cutoff=cutoff)
        mask = (symbols[i] == ion_symbol) & (symbols[j] == "O")
        i_ion, j_O = i[mask], j[mask]
        if i_ion.size == 0:
            continue
        o_pos = np.searchsorted(O_indices, j_O)
        for ion_idx, opos in zip(i_ion, o_pos):
            ion_idx = int(ion_idx)
            if ion_idx in sampled_set:
                occ[ion_idx][f, opos] = True

    return occ, n_frames, n_O, sampled


# ============================================================================
# One (salt, model, species) job: pool sampled instances across all
# available replicas, run per-instance IMM, aggregate.
# ============================================================================

def process_job(job):
    salt = job["salt"]
    model_dir = job["model_dir"]
    species = job["species"]
    ion_symbol = job["ion_symbol"]
    runs_root = Path(job["runs_root"])
    results_root = Path(job["results_root"])
    args = job["args"]

    label = f"{salt}/{model_dir}/{species}({ion_symbol})"
    print(f"[{label}] starting")

    cutoff, cutoff_source, cutoff_detail = determine_shell_cutoff(
        Path(args.rdf_cutoff_dir) if getattr(args, "rdf_cutoff_dir", None) else results_root,
        model_dir, salt, ion_symbol, args)
    print(f"[{label}] cutoff = {cutoff:.3f} A (source={cutoff_source}: {cutoff_detail})")

    dt_sub_ps = args.dt * args.skip
    tstar_steps = max(1, args.tstar_raw_frames // args.skip)

    instance_rows = []
    S_curves = []  # for the aggregate diagnostic plot
    rng = np.random.default_rng(args.seed)

    for replica_id in range(N_REPLICAS):
        traj_path = runs_root / f"{salt}_{model_dir}_{replica_id}" / Path(args.file)
        if not traj_path.is_file():
            print(f"[{label}] replica {replica_id}: missing {traj_path}, skipping")
            continue
        try:
            occ, n_frames, n_O, sampled = build_instance_occupancy(
                traj_path, ion_symbol, cutoff, args.skip, args.stop,
                args.max_ions_per_species, rng)
        except Exception as exc:
            print(f"[{label}] replica {replica_id}: failed to read/process: {exc}")
            continue

        if args.lag_grid == "linear":  # legacy behaviour, kept for comparison only
            n_lag = min(args.n_lag_points, n_frames - 2)
            if n_lag < 5:
                print(f"[{label}] replica {replica_id}: too few frames ({n_frames}), skipping")
                continue
            max_lag_steps = n_frames - 1
            if args.max_lag_ps is not None:
                max_lag_steps = min(max_lag_steps, int(round(args.max_lag_ps / dt_sub_ps)))
                max_lag_steps = max(max_lag_steps, 5)
            t_values = np.unique(np.concatenate([[0], np.linspace(1, max_lag_steps, n_lag, dtype=int)]))
        else:
            if n_frames < 60:
                print(f"[{label}] replica {replica_id}: too few frames ({n_frames}), skipping")
                continue
            max_lag_steps = (int(round(args.max_lag_ps / dt_sub_ps))
                              if args.max_lag_ps is not None else None)
            t_values = make_lag_grid(n_frames, dense_steps=args.lag_dense_steps,
                                      ratio=args.lag_ratio, max_lag_steps=max_lag_steps)
        t_ps = t_values * dt_sub_ps

        for inst_id in sampled:
            h_full = occ[int(inst_id)]  # (n_frames, n_O) -- one water-oxygen occupancy
                                         # trace per column, exactly scan's single-ion h shape
            # Waters that never once entered this instance's shell contribute
            # nothing (compute_imm's alive.any() check already skips them) --
            # drop them up front rather than paying get_permanent_leaves's
            # per-column scan on ~n_O mostly-empty columns for every one of
            # the (n_replicas x max_ions_per_species) instances in this job.
            visited = h_full.any(axis=0)
            h = h_full[:, visited]
            if h.shape[1] == 0:
                instance_rows.append(dict(
                    replica=replica_id, atom_index=int(inst_id), n_frames=n_frames,
                    occupancy_frac=0.0, mrt_imm=None, mrt_bi=None, tau1=None,
                    tau2=None, A=None, mrt_kww=None, tau_kww=None, beta_kww=None,
                    status="no_shell_occupancy"))
                continue
            n_imm = compute_imm(h, tstar_steps, t_values)
            result, S = postprocess_imm(n_imm, t_ps)
            if "mrt_imm" not in result:
                instance_rows.append(dict(
                    replica=replica_id, atom_index=int(inst_id), n_frames=n_frames,
                    occupancy_frac=float(occ[int(inst_id)].mean()),
                    mrt_imm=None, mrt_bi=None, tau1=None, tau2=None, A=None,
                    mrt_kww=None, tau_kww=None, beta_kww=None, status="no_shell_occupancy"))
                continue
            instance_rows.append(dict(
                replica=replica_id, atom_index=int(inst_id), n_frames=n_frames,
                occupancy_frac=float(occ[int(inst_id)].mean()),
                mrt_imm=result.get("mrt_imm"), mrt_bi=result.get("mrt_bi"),
                tau1=result.get("tau1"), tau2=result.get("tau2"), A=result.get("A"),
                mrt_kww=result.get("mrt_kww"), tau_kww=result.get("tau_kww"),
                beta_kww=result.get("beta_kww"), status="ok",
                not_decayed=result.get("not_decayed"), tail_frac=result.get("tail_frac")))
            # S is truncated to the fit range in postprocess_imm, so pair it
            # with the matching prefix of the lag grid
            S_curves.append((t_ps[:len(S)], S, replica_id, int(inst_id)))
        print(f"[{label}] replica {replica_id}: {len(sampled)} instance(s), "
              f"n_frames={n_frames}, tstar_steps={tstar_steps}, dt_sub={dt_sub_ps:.3f} ps")

    df = pd.DataFrame(instance_rows)
    out_dir = results_root / model_dir / salt
    out_dir.mkdir(parents=True, exist_ok=True)
    per_instance_path = out_dir / f"mrt_{ion_symbol}_per_instance.csv"
    df.to_csv(per_instance_path, index=False)

    ok = df[df["status"] == "ok"]
    n_ok = len(ok)
    if n_ok >= 2:
        mrt_mean = float(ok["mrt_imm"].mean())
        mrt_sem = float(ok["mrt_imm"].std(ddof=1) / np.sqrt(n_ok))
        mrt_median = float(ok["mrt_imm"].median())
    elif n_ok == 1:
        mrt_mean, mrt_sem = float(ok["mrt_imm"].iloc[0]), None
        mrt_median = mrt_mean
    else:
        mrt_mean, mrt_sem, mrt_median = None, None, None
    # A single very-long-residence instance (a real rare-event outlier, not
    # a bug -- see module docstring's per-instance design) can dominate the
    # mean/SEM of a small (n~15-60) instance sample; the median is reported
    # alongside as a robustness cross-check, and a large mean-vs-median gap
    # is flagged rather than silently trusted.
    if mrt_mean is not None and mrt_median is not None and mrt_median > 0:
        if abs(mrt_mean - mrt_median) / mrt_median > 0.3:
            print(f"[{label}] WARNING: mean ({mrt_mean:.2f} ps) and median "
                  f"({mrt_median:.2f} ps) diverge by >30% -- likely one or more "
                  f"outlier instances dominating the mean; see per-instance CSV")

    bi_ok = ok["mrt_bi"].dropna()
    kww_ok = ok["mrt_kww"].dropna()

    summary = dict(
        salt=salt, model=model_dir, species=species, ion=ion_symbol,
        cutoff_A=cutoff, cutoff_source=cutoff_source,
        n_replicas_used=int(ok["replica"].nunique()) if n_ok else 0,
        n_instances_used=n_ok, n_instances_total=len(df),
        mrt_imm_mean=mrt_mean, mrt_imm_sem=mrt_sem, mrt_imm_median=mrt_median,
        mrt_bi_mean=float(bi_ok.mean()) if len(bi_ok) else None,
        mrt_kww_mean=float(kww_ok.mean()) if len(kww_ok) else None,
        dt_sub_ps=dt_sub_ps, tstar_steps=tstar_steps,
        n_not_decayed=int(ok["not_decayed"].fillna(False).astype(bool).sum()) if n_ok else 0,
        mean_tail_frac=float(ok["tail_frac"].mean()) if n_ok else None,
        lag_grid=args.lag_grid,
    )
    summary_path = out_dir / f"mrt_{ion_symbol}_summary.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    print(f"[{label}] -> {per_instance_path} ({len(df)} rows), {summary_path}")
    if mrt_mean is not None:
        sem_str = f"{mrt_sem:.3f}" if mrt_sem is not None else "n/a"
        print(f"[{label}] mrt_imm = {mrt_mean:.3f} +/- {sem_str} ps "
              f"({n_ok} usable instance(s))")
    else:
        print(f"[{label}] WARNING: no usable instance -- mrt_imm unavailable")

    # Survival curves: every instance's S(t) interpolated onto the longest lag
    # grid (nan beyond its own range), saved as npz; the mean +/- std across
    # instances (what the diagnostic plot shows) as csv.
    if S_curves:
        t_common = max(S_curves, key=lambda c: len(c[0]))[0]
        S_interp = np.array([np.interp(t_common, t, S, right=np.nan) for t, S, _, _ in S_curves])
        with np.errstate(invalid="ignore"):
            S_mean = np.nanmean(S_interp, axis=0)
            S_std = np.nanstd(S_interp, axis=0)
        n_valid = np.isfinite(S_interp).sum(axis=0)
        np.savez(out_dir / f"mrt_{ion_symbol}_survival_per_instance.npz", t_ps=t_common, S=S_interp,
                 replica=np.array([c[2] for c in S_curves]), atom_index=np.array([c[3] for c in S_curves]))
        pd.DataFrame(dict(t_ps=t_common, S_mean=S_mean, S_std=S_std, n_instances=n_valid)).to_csv(
            out_dir / f"mrt_{ion_symbol}_survival.csv", index=False)
        try:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(t_common, S_mean, color="tab:blue", lw=1.5, label="mean S(t)")
            ax.fill_between(t_common, S_mean - S_std, S_mean + S_std, color="tab:blue", alpha=0.2)
            ax.axhline(1 / np.e, color="grey", ls=":", lw=1, label="1/e")
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_xlabel("Lag time (ps)")
            ax.set_ylabel("Intermittent survival S(t)")
            ax.set_title(f"{salt} / {model_dir} / {ion_symbol}-O\n"
                          f"MRT(imm) = {mrt_mean:.2f} ps (n={n_ok} instances)" if mrt_mean else
                          f"{salt} / {model_dir} / {ion_symbol}-O")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out_dir / f"mrt_{ion_symbol}_survival.png", dpi=150)
            plt.close(fig)
        except Exception as exc:
            print(f"[{label}] WARNING: diagnostic plot failed: {exc}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Mean residence time of water around the salt ions (IMM/"
                    "permanent-departure survival function, per-ion-instance, "
                    "for high-concentration systems).")
    parser.add_argument("runs_root", help="e.g. 3M/runs")
    parser.add_argument("--results-root", default=None,
                         help="Root for RDF-cutoff lookup and output (default: "
                              "<runs_root's parent>/results)")
    parser.add_argument("--salts", nargs="+", default=list(SALT_IONS.keys()))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--species", nargs="+", default=["cation", "anion"],
                         choices=["cation", "anion"])
    parser.add_argument("--max-ions-per-species", type=int, default=15,
                         help="Random subsample of ion instances tracked per "
                              "replica (default: 15; pooled across 4 replicas "
                              "-> up to 60 independent instance estimates per group)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dt", type=float, default=0.05,
                         help="Raw MD dump spacing in ps (default: 0.05, this "
                              "project's standard 50 fs dump cadence)")
    parser.add_argument("--skip", type=int, default=10,
                         help="Frame stride (matches scan/mrt-scan-inflection.py's "
                              "own default) -- effective spacing = dt*skip")
    parser.add_argument("--stop", type=int, default=None,
                         help="Max raw-frame index to read per replica (default: whole trajectory)")
    parser.add_argument("--tstar-raw-frames", type=int, default=40,
                         help="Permanent-departure gap tolerance, in RAW frames "
                              "(default: 40 -> 2 ps at the default dt/skip, matching "
                              "scan's own production run-mrt.sh)")
    parser.add_argument("--file", default="prod-correct/positions_nvt.lammpstrj",
                         help="Trajectory path relative to each replica dir (use "
                              "cleaned-trj.xyz for the restart-deduplicated, continuous file)")
    parser.add_argument("--lag-grid", choices=["geometric", "linear"], default="geometric",
                         help="geometric (default): t=0, every step up to --lag-dense-steps, "
                              "then geometric spacing out to T/3 (or --max-lag-ps); S(t) is "
                              "integrated up to where it drops below 1%% and the tail added "
                              "analytically. linear: legacy grid (--n-lag-points evenly spaced "
                              "lags over the whole trajectory) -- biases mrt_imm for any ion "
                              "whose S(t) decays faster than the grid spacing; comparison only")
    parser.add_argument("--lag-dense-steps", type=int, default=20)
    parser.add_argument("--lag-ratio", type=float, default=1.06)
    parser.add_argument("--n-lag-points", type=int, default=120,
                         help="Only used with --lag-grid linear")
    parser.add_argument("--max-lag-ps", type=float, default=None,
                         help="Cap the IMM lag-time grid at this many ps. Default: "
                              "None, spanning the whole available trajectory "
                              "(matching scan/mrt-scan-inflection.py's own default) "
                              "-- cost is dominated by n_lag_points x n_O, not the "
                              "lag range itself (confirmed this session: ~free to widen), "
                              "and truncating too early measurably biases mrt_imm low "
                              "for slower-exchanging ions (e.g. Ca2+ here: 52 ps at a "
                              "100 ps cap vs 66 ps at 300 ps, still rising)")
    parser.add_argument("--shell-cutoff", choices=["inflection", "minimum", "cdf_inflection"],
                        default="inflection", help="shell boundary (see determine_shell_cutoff)")
    parser.add_argument("--rdf-cutoff-dir", default=None,
                        help="results root holding <model>/<salt>/<Ion>O.csv for the cutoff (default: --results-root)")
    parser.add_argument("--rdf-cutoff-r-min", type=float, default=1.0)
    parser.add_argument("--rdf-cutoff-min-height", type=float, default=1.05)
    parser.add_argument("--rdf-cutoff-prominence", type=float, default=0.05)
    parser.add_argument("--rdf-cutoff-smooth-sigma", type=float, default=0.08)
    parser.add_argument("--rdf-cutoff-max", type=float, default=5.5)
    parser.add_argument("--rdf-cutoff-max-width", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    runs_root = Path(args.runs_root).resolve()
    results_root = Path(args.results_root).resolve() if args.results_root else runs_root.parent / "results"
    if not runs_root.is_dir():
        print(f"Runs root not found: {runs_root}")
        sys.exit(1)

    jobs = []
    for salt in args.salts:
        if salt not in SALT_IONS:
            print(f"Unknown salt {salt}, skipping")
            continue
        cation, anion = SALT_IONS[salt]
        for model_dir in args.models:
            for species in args.species:
                ion_symbol = cation if species == "cation" else anion
                jobs.append(dict(salt=salt, model_dir=model_dir, species=species,
                                  ion_symbol=ion_symbol, runs_root=str(runs_root),
                                  results_root=str(results_root), args=args))

    print(f"Runs root: {runs_root}")
    print(f"Results root: {results_root}")
    print(f"{len(jobs)} job(s): salts={args.salts}, models={args.models}, species={args.species}")
    print(f"max_ions_per_species={args.max_ions_per_species}, skip={args.skip}, "
          f"n_lag_points={args.n_lag_points}, max_lag_ps={args.max_lag_ps}, "
          f"tstar_raw_frames={args.tstar_raw_frames}\n")

    n_workers = args.workers or min(len(jobs), max(1, cpu_count() - 1))
    print(f"Launching {n_workers} worker process(es) over {len(jobs)} job(s)\n")

    with Pool(processes=n_workers) as pool:
        results = pool.map(process_job, jobs)

    ok = [r for r in results if r.get("mrt_imm_mean") is not None]
    print(f"\nDone. {len(ok)}/{len(jobs)} job(s) produced a usable mrt_imm.")


if __name__ == "__main__":
    main()
