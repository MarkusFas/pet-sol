#!/usr/bin/env python3
"""
Compute cation and anion mean residence times (MRT/IMM) for high-concentration
salt-in-water systems, parallelized over every discovered trajectory.

This is the high-concentration analog of scan/mrt-scan-inflection.py (single
ion at infinite dilution). Each discovered trajectory here holds a salt -- a
cation AND an anion -- in water, e.g. CaCl2. The IMM/permanent-departure
survival-function machinery is identical to the single-ion script (see that
file's docstring/CLAUDE.md for the underlying method); the only change is
that it now runs TWICE per trajectory, once for the cation's water-residence
time and once for the anion's, since residence time is inherently a
per-species quantity. No cation-anion pairing lifetime is computed here.

Expected project layout (recursively discovered, same convention as the
single-ion script):

    <project_root>/<model>/<Salt>/.../positions.lammpstrj

where <Salt> is a bare binary-salt formula like "CaCl2", "LaCl3", "NaCl" --
same style as the existing FeCl0..FeCl4 directories.

Usage:
    python mrt-scan-inflection.py /path/to/project --traj-file positions.lammpstrj
    python mrt-scan-inflection.py /path/to/project --rdf-cutoff-dir /path/to/rdf/results
"""

import argparse
import contextlib
import os
import re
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

import matplotlib
matplotlib.use("Agg")  # headless -- required for worker processes
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Ion -> ion-O coordination-shell cutoff (Angstrom) -- used as the FALLBACK
# whenever an RDF-derived cutoff is unavailable or fails its sanity check
# (see determine_shell_cutoff below). Duplicated verbatim from
# scan/mrt-scan-inflection.py -- covers every ion in the currently-planned
# salt set (Na, Ca, La, Mg, Cl, plus Cs/K/Br). Add a new entry here (and to
# high-conc/scan.py's ION_CONFIG) before using a cation/anion not yet listed.
# --------------------------------------------------------------------------
ION_CONFIG = {
    "Fe": 2.6,
    "Li": 2.7, "Na": 3.2, "K": 3.5, "Rb": 3.7, "Cs": 4.0, "Fr": 4.0,
    "F": 3.2, "Cl": 3.7, "Br": 4.0, "I": 4.8,
    "Be": 2.0, "Mg": 2.8, "Ca": 3.2, "Sr": 3.3, "Ba": 3.6, "Ra": 3.7,
    "La": 3.4, "Ce": 3.3, "Pr": 3.3, "Nd": 3.4, "Pm": 3.3, "Sm": 3.3,
    "Eu": 3.3, "Gd": 3.3, "Tb": 3.3, "Dy": 3.2, "Ho": 3.2, "Er": 3.2,
    "Tm": 3.2, "Yb": 3.2, "Lu": 3.0,
}


# --------------------------------------------------------------------------
# Salt-formula parsing -- same convention as high-conc/scan.py
# --------------------------------------------------------------------------

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_salt_formula(name: str):
    """Parse a bare binary-salt name like "CaCl2" into (cation, anion,
    anion_stoich). Returns None if it doesn't parse into exactly two
    element-symbol tokens."""
    tokens = [(sym, count) for sym, count in _FORMULA_TOKEN.findall(name) if sym]
    if len(tokens) != 2:
        return None
    (cation, _cation_count), (anion, anion_count) = tokens
    return cation, anion, int(anion_count) if anion_count else 1


# ==========================================================================
# RDF-derived shell cutoff, with smoothing and a sanity-checked fallback to
# the hardcoded ION_CONFIG value. Enabled with --rdf-cutoff-dir. Unchanged
# logic from scan/mrt-scan-inflection.py; only the RDF-file path convention
# changes (see determine_shell_cutoff's docstring).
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
    """Find the first inflection point after the peak at index imax --
    i.e. the first point past the peak where the (smoothed) RDF's
    curvature flips from concave-down (g''<0, still just past the max)
    to concave-up (g''>0, flattening out toward the minimum/bulk). This
    is the steepest-descent point on the peak's trailing edge.

    Unlike hunting for a local minimum, this needs no prominence
    threshold and no clear turnaround at all -- it only needs a sign
    change in the second derivative, which exists even when the true
    minimum is too shallow/broad to be detected as a distinct peak
    (e.g. I-). Matches the convention used in Agnew et al. 2025 (the
    MB-nrg halide paper): shell "boundary" sits at a roughly constant
    offset past the peak across ions of very different g(r) shapes,
    which is the signature of an inflection-point definition rather
    than a literal-minimum one.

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


def determine_shell_cutoff(rdf_root, salt, ion, fallback_cutoff, r_min=1.0,
                            min_height=1.05, prominence=0.05, smooth_sigma_A=0.08,
                            max_cutoff_A=5.5, max_shell_width_A=3.0,
                            method="inflection"):
    """Determine the ion-O coordination-shell cutoff from
    <rdf_root>/<salt>/<ion>O.csv (same layout high-conc/scan.py writes:
    columns r,g(r)[,g_std]) -- note the extra <salt> level compared to the
    single-ion script's <rdf_root>/<ion>/<ion>O.csv, since a given ion
    symbol (e.g. Cl) can appear under several different salts.

    method="inflection" (default): the shell boundary is the first
    inflection point after the first peak. method="minimum": the older,
    more failure-prone first-local-minimum convention. See
    scan/mrt-scan-inflection.py for the full rationale -- unchanged here.

    Returns (cutoff, source, detail), source one of "rdf"/"fallback".
    """
    if not rdf_root:
        return fallback_cutoff, "fallback", "no --rdf-cutoff-dir given"

    csv_path = Path(rdf_root) / salt / f"{ion}O.csv"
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
# Core IMM / MRT machinery -- unchanged logic from scan/mrt-scan-inflection.py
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
    "tag", "model", "salt", "ion", "role", "traj_path", "n_frames", "dt_ps", "t_star_steps",
    "cutoff_A", "cutoff_source",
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
# Discovery: find <model>/<Salt>/.../<traj-file>
# ==========================================================================

def find_salt_in_path(rel_parts, requested_salts=None):
    """Scan path components (deepest first) for one that parses as a
    binary salt formula (cation, anion both in ION_CONFIG). If
    requested_salts is given, only accept a component whose literal name
    is in that set."""
    for part in reversed(rel_parts):
        if requested_salts is not None and part not in requested_salts:
            continue
        parsed = parse_salt_formula(part)
        if parsed is None:
            continue
        cation, anion, anion_stoich = parsed
        if cation in ION_CONFIG and anion in ION_CONFIG:
            return part, cation, anion, anion_stoich
    return None


def discover_jobs(project_root, traj_filename, requested_salts=None):
    """Recursively find every traj_filename under project_root and tag
    it with (model, salt, cation, anion) inferred from its path."""
    jobs = []
    project_root = Path(project_root)
    for dirpath, _, filenames in os.walk(project_root):
        if traj_filename not in filenames:
            continue
        traj_path = Path(dirpath) / traj_filename
        rel_dir = Path(dirpath).relative_to(project_root)
        rel_parts = rel_dir.parts
        if not rel_parts:
            print(f"[SKIP] {traj_path}: sits directly in project_root, no model/salt in path")
            continue

        found = find_salt_in_path(rel_parts, requested_salts)
        if found is None:
            print(f"[SKIP] {traj_path}: no recognized salt formula in path {rel_parts}")
            continue
        salt_name, cation, anion, anion_stoich = found

        model_name = rel_parts[0]
        tag = "_".join(rel_parts)
        jobs.append({
            "model": model_name,
            "salt": salt_name,
            "cation": cation,
            "anion": anion,
            "traj_path": str(traj_path),
            "rel_dir": str(rel_dir),
            "tag": tag,
        })
    return jobs


# ==========================================================================
# Per-job worker (runs in its own process). Unlike the single-ion script,
# each job here runs the whole IMM pipeline TWICE -- once for the cation's
# water-residence time, once for the anion's -- since MRT is inherently a
# per-species quantity. Returns a list of two result dicts (long format:
# one row per species, matching how high-conc/scan.py writes one CSV per
# species rather than one per salt).
# ==========================================================================

def _run_one_species(a, model, salt, ion, role, tag, traj_path, out_dir,
                      structures, DT):
    cutoff, cutoff_source, cutoff_detail = determine_shell_cutoff(
        a.get("rdf_cutoff_dir"), salt, ion, ION_CONFIG[ion],
        r_min=a.get("rdf_cutoff_r_min", 1.0),
        min_height=a.get("rdf_cutoff_min_height", 1.05),
        prominence=a.get("rdf_cutoff_prominence", 0.05),
        smooth_sigma_A=a.get("rdf_cutoff_smooth_sigma", 0.08),
        max_cutoff_A=a.get("rdf_cutoff_max", 5.5),
        max_shell_width_A=a.get("rdf_cutoff_max_width", 3.0),
        method=a.get("rdf_cutoff_method", "inflection"),
    )

    species_tag = f"{tag}_{ion}"
    imm_png = out_dir / f"{species_tag}_imm.png"
    conv_png = out_dir / f"{species_tag}_convergence.png"
    conv_csv = out_dir / f"{species_tag}_convergence.csv"
    summary_csv = out_dir / f"{species_tag}_mrt_summary.csv"

    result = {"model": model, "salt": salt, "ion": ion, "role": role, "tag": species_tag,
              "traj_path": traj_path, "cutoff_A": round(cutoff, 3), "cutoff_source": cutoff_source}

    if a["skip_existing"] and summary_csv.exists():
        try:
            prev = pd.read_csv(summary_csv).iloc[0].to_dict()
            prev["status"] = str(prev.get("status", "")) + " (skipped, reused existing)"
            return prev
        except Exception:
            pass  # fall through and recompute if the existing file is unreadable

    try:
        print(f"=== {species_tag} (ion={ion}, role={role}, "
              f"cutoff={cutoff:.3f} A [{cutoff_source}]) ===")
        print(f"  cutoff detail: {cutoff_detail}")

        t_star_steps = max(1, a["tstar_raw_frames"] // a["skip"])

        h = get_binary(structures, cutoff, ion, t_star_steps, inter=False)
        steps = np.linspace(1, h.shape[0] - 1, a["n_lag_points"], dtype=int)
        n = compute_imm(h, tstar=t_star_steps, t_values=steps, show_progress=False)
        t_ps = steps * DT

        mrt, fits = postprocess_imm(t_ps, n, label=species_tag, outfile=str(imm_png))

        conv_time_ps, conv_mrt_ps = plot_convergence_imm(
            structures, cutoff, ion, DT, t_star_steps,
            n_points=a["n_conv_points"], outfile=str(conv_png))
        write_convergence_csv(conv_csv, conv_time_ps, conv_mrt_ps)

        result.update({
            "n_frames": len(structures),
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

        print(f"=== done ({species_tag}) ===")
    except Exception as exc:
        print(f"ERROR ({species_tag}): {exc}")
        traceback.print_exc()
        result["status"] = f"failed: {exc}"

    write_summary_csv(summary_csv, result)
    return result


def process_job(job_params):
    job = job_params["job"]
    a = job_params["args"]

    model = job["model"]
    salt = job["salt"]
    cation = job["cation"]
    anion = job["anion"]
    tag = job["tag"]
    traj_path = job["traj_path"]

    out_dir = Path(a["results_dir"]) / salt
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{tag}_log.txt"

    results = []
    with open(log_path, "w") as logf, contextlib.redirect_stdout(logf):
        try:
            print(f"traj: {traj_path}")
            structures = read(traj_path, index=f"::{a['skip']}")
            n_frames = len(structures)
            print(f"loaded {n_frames} frames after ::{a['skip']} subsampling")

            if n_frames < 20:
                raise RuntimeError(f"only {n_frames} frames after subsampling -- too few")

            DT = a["dt"] * a["skip"]

            for ion, role in ((cation, "cation"), (anion, "anion")):
                results.append(_run_one_species(a, model, salt, ion, role, tag,
                                                 traj_path, out_dir, structures, DT))
        except Exception as exc:
            print(f"ERROR loading/subsampling {traj_path}: {exc}")
            traceback.print_exc()
            for ion, role in ((cation, "cation"), (anion, "anion")):
                fail_row = {"model": model, "salt": salt, "ion": ion, "role": role,
                            "tag": f"{tag}_{ion}", "traj_path": traj_path,
                            "status": f"failed: {exc}"}
                write_summary_csv(out_dir / f"{tag}_{ion}_mrt_summary.csv", fail_row)
                results.append(fail_row)

    return results


# ==========================================================================
# Main
# ==========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compute cation/anion mean residence times (MRT/IMM) for "
                     "high-concentration salt systems, parallelized over every "
                     "<model>/<Salt>/.../<traj-file> found under project_root.")
    parser.add_argument("project_root",
                         help="Root directory to search recursively for trajectories")
    parser.add_argument("--traj-file", default="positions.lammpstrj",
                         help="Trajectory filename to look for (default: positions.lammpstrj)")
    parser.add_argument("--results-dir", default="MRT_result",
                         help="Output root; results go to <results-dir>/<Salt>/ (default: MRT_result)")
    parser.add_argument("--salts", nargs="+", default=None,
                         help="Only process these salts (default: all recognized salt folders found)")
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
                         help="Skip recomputation if <tag>_<ion>_mrt_summary.csv already exists "
                              "for a job/species, reusing its stored values (resume-safe reruns)")
    parser.add_argument("--rdf-cutoff-dir", default=None,
                         help="Root of an RDF results folder (layout <salt>/<ion>O.csv, as "
                              "written by high-conc/scan.py). If given, each ion's shell cutoff "
                              "is taken from its own RDF (see --rdf-cutoff-method) instead of "
                              "the hardcoded ION_CONFIG table -- with a sanity-checked fallback "
                              "to ION_CONFIG if the detection looks implausible. Omit to keep "
                              "the hardcoded-cutoff behavior unchanged.")
    parser.add_argument("--rdf-cutoff-method", default="inflection",
                         choices=["inflection", "minimum"],
                         help="How to locate the shell boundary on the RDF (default: inflection). "
                              "See scan/mrt-scan-inflection.py for the full rationale.")
    parser.add_argument("--rdf-cutoff-r-min", type=float, default=1.0,
                         help="Ignore r below this (A) when searching the RDF for the first "
                              "peak/minimum (default: 1.0)")
    parser.add_argument("--rdf-cutoff-min-height", type=float, default=1.05,
                         help="Minimum g(r) height to count as the first peak (default: 1.05)")
    parser.add_argument("--rdf-cutoff-prominence", type=float, default=0.05,
                         help="Minimum peak/valley prominence for scipy.find_peaks (default: 0.05)")
    parser.add_argument("--rdf-cutoff-smooth-sigma", type=float, default=0.08,
                         help="Gaussian smoothing bandwidth (A) applied to the RDF before "
                              "peak/minimum detection (default: 0.08, 0 disables smoothing)")
    parser.add_argument("--rdf-cutoff-max", type=float, default=5.5,
                         help="Sanity ceiling (A): a detected minimum beyond this is rejected "
                              "as implausible and the ION_CONFIG fallback is used (default: 5.5)")
    parser.add_argument("--rdf-cutoff-max-width", type=float, default=3.0,
                         help="Sanity ceiling (A) on (minimum position - peak position): a "
                              "first shell wider than this is rejected and the ION_CONFIG "
                              "fallback is used instead (default: 3.0)")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if not project_root.is_dir():
        print(f"Project root not found: {project_root}")
        sys.exit(1)

    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    jobs = discover_jobs(project_root, args.traj_file, args.salts)
    if not jobs:
        print("No matching trajectories found.")
        sys.exit(1)

    print(f"Found {len(jobs)} trajectory job(s) across "
          f"{len({j['salt'] for j in jobs})} salt(s):")
    for j in jobs:
        print(f"  [{j['salt']} = {j['cation']}+{j['anion']}] {j['rel_dir']}")

    if args.rdf_cutoff_dir:
        print(f"\nUsing RDF-derived shell cutoffs from: {args.rdf_cutoff_dir}")
        print("  (falls back to the hardcoded ION_CONFIG cutoff per-ion if the "
              "detection fails a sanity check -- see each job's log)")
    else:
        print("\nUsing hardcoded ION_CONFIG shell cutoffs (no --rdf-cutoff-dir given)")

    a = vars(args)
    job_params = [{"job": j, "args": a} for j in jobs]

    n_workers = args.workers or min(len(job_params), max(1, cpu_count() - 1))
    print(f"\nLaunching {n_workers} worker process(es) over {len(job_params)} job(s) "
          f"(each job computes cation + anion MRT)\n")

    all_results = []
    with Pool(processes=n_workers) as pool:
        for res_pair in tqdm.tqdm(pool.imap_unordered(process_job, job_params),
                                   total=len(job_params), desc="jobs"):
            for res in res_pair:
                all_results.append(res)
                status = res.get("status", "?")
                cutoff_note = f" cutoff={res.get('cutoff_A', '?')}A[{res.get('cutoff_source', '?')}]"
                print(f"  [{res['salt']}:{res['ion']}({res['role']})] {res['tag']}: {status}{cutoff_note}")

    df = pd.DataFrame(all_results)
    csv_out = results_dir / "mrt_results.csv"
    df.to_csv(csv_out, index=False)

    ok = df[df["status"] == "ok"] if "status" in df else df.iloc[0:0]
    failed = df[df["status"].astype(str).str.startswith("failed")] if "status" in df else df.iloc[0:0]

    print(f"\nDone. {len(ok)}/{len(df)} succeeded.")
    if len(failed):
        print(f"Failed ({len(failed)}):")
        for _, row in failed.iterrows():
            print(f"  [{row['salt']}:{row['ion']}] {row['tag']}: {row['status']}")
    print(f"\nAggregated CSV: {csv_out}")
    print(f"Per-salt summaries: {results_dir}/<Salt>/<tag>_<ion>_mrt_summary.csv")
    print(f"Per-salt convergence data: {results_dir}/<Salt>/<tag>_<ion>_convergence.csv")
    print(f"Per-salt plots/logs under: {results_dir}/<Salt>/")

    if len(failed):
        sys.exit(1)


if __name__ == "__main__":
    main()
