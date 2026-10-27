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

import matplotlib
matplotlib.use("Agg")  # headless -- required for worker processes
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Ion -> ion-O coordination-shell cutoff (Angstrom) -- used as the FALLBACK
# whenever an RDF-derived cutoff is unavailable or fails its sanity check
# (see determine_shell_cutoff below). These are unchanged from before.
# --------------------------------------------------------------------------
ION_CONFIG = {
    "Li": 2.7, "Na": 3.2, "K": 3.5, "Rb": 3.7, "Cs": 4.0, "Fr": 4.0,
    "F": 3.2, "Cl": 3.7, "Br": 4.0, "I": 4.8, "At": 5.0,
    "Be": 2.0, "Mg": 2.8, "Ca": 3.2, "Sr": 3.3, "Ba": 3.6, "Ra": 3.7,
    "La": 3.4, "Ce": 3.3, "Pr": 3.3, "Nd": 3.4, "Pm": 3.3, "Sm": 3.3,
    "Eu": 3.3, "Gd": 3.3, "Tb": 3.3, "Dy": 3.2, "Ho": 3.2, "Er": 3.2,
    "Tm": 3.2, "Yb": 3.2, "Lu": 3.0,
}


# ==========================================================================
# NEW: RDF-derived shell cutoff, with smoothing and a sanity-checked
# fallback to the hardcoded ION_CONFIG value. Enabled with --rdf-cutoff-dir.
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

    Returns (index, r_value) or (None, None) if no sign change is found
    (e.g. the curve is still monotonically concave-down all the way to
    the end of the data, or already past the inflection at the peak
    itself -- both indicate too little data past the peak to tell).
    """
    g_tail = g_s[imax:]
    r_tail = r_s[imax:]
    if len(g_tail) < 5:
        return None, None
    d2 = np.gradient(np.gradient(g_tail, r_tail), r_tail)
    sign = np.sign(d2)
    # first index after the peak bin itself where sign flips from - to +.
    # Starts at 1, not 2: for very narrow peaks (Be) the flip can sit one bin
    # after the peak, and skipping it jumped to the second shell (3.9 A)
    for i in range(1, len(sign) - 1):
        if sign[i] < 0 and sign[i + 1] > 0:
            # linear interpolation between i and i+1 for the exact
            # zero-crossing of d2, rather than snapping to the grid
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
    """Determine the ion-O coordination-shell cutoff from <rdf_root>/<ion>/<ion>O.csv
    (same layout compute_rdfs.py writes: columns r,g(r)[,g_std]).

    method="inflection" (default): the shell boundary is the first
    inflection point after the first peak (steepest-descent point on
    the peak's trailing edge). This is the convention used in Agnew et
    al. 2025's MB-nrg halide RDF table, and is far more robust than
    minimum-hunting for shallow/broad-valleyed ions (I- especially) --
    it needs no prominence threshold to clear, since it looks for a
    curvature sign change rather than a distinct local minimum.

    method="minimum": the older convention -- the first local minimum
    after the first peak. Kept available since it's also a standard
    convention in the literature, but more failure-prone for shallow
    minima; use --rdf-cutoff-method minimum to select it.

    method="cdf_inflection": the inflection point of the running
    coordination number n(r) = 4 pi rho int g r^2 dr after the first
    peak, i.e. the first local minimum of r^2 g(r) (smoothed RDF). This is
    the first-shell boundary of Savoj et al., JPCB 128, 1953 (2024) and
    Agnew et al., JPCB 129, 6584 (2025) (MB-nrg alkali/halide tables): it
    coincides with the first minimum of g(r) for deep minima and stays
    inside it for shallow ones (Cs+, Br-, I-).

    Returns (cutoff, source, detail) where source is one of:
      "rdf"      -- RDF-derived cutoff, passed all sanity checks
      "fallback" -- rdf_root not given, file missing, no clean
                    peak/inflection/minimum found, or the detection
                    failed a sanity check (too far out, or an
                    implausibly wide first shell) -- ION_CONFIG's
                    fallback_cutoff is used instead
    detail is a short human-readable string explaining what happened,
    printed into the per-job log so a bad detection is never silent.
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
    elif method == "cdf_inflection":
        # first minimum of r^2 g(r) after the peak with at least `prominence` depth (scaled by r_peak^2, i.e.
        # in units of g at the peak position), so bin noise on the raw RDF (--rdf-cutoff-smooth-sigma 0)
        # does not register as the shell boundary
        y = g_s * r_s ** 2 / r_peak ** 2
        mins, _ = find_peaks(-y[imax:], prominence=prominence)
        if len(mins) == 0:
            return fallback_cutoff, "fallback", (
                f"no minimum of r^2 g(r) (inflection of n(r)) found after the peak at r={r_peak:.2f} A")
        r_candidate = r_s[imax + mins[0]]
    elif method == "minimum":
        mins, _ = find_peaks(-g_s[imax:], prominence=prominence)
        if len(mins) == 0:
            return fallback_cutoff, "fallback", (
                f"no clear minimum found after the peak at r={r_peak:.2f} A "
                f"(RDF may be too shallow/flat here -- see sanity checks)")
        imin = imax + mins[0]
        r_candidate = r_s[imin]
    else:
        raise ValueError(f"unknown method: {method!r} (expected 'inflection', 'cdf_inflection' or 'minimum')")

    # Sanity checks -- reject and fall back rather than silently accept an
    # implausible detection (e.g. a second-shell feature mistaken for the
    # first minimum when the true minimum is too shallow/broad to clear
    # the prominence threshold, as happens for I- under some potentials).
    # Far less likely to trigger under method="inflection", but kept as
    # a safety net regardless of method.
    shell_width = r_candidate - r_peak
    if method == "inflection":
        mins, _ = find_peaks(-g_s[imax:], prominence=prominence)
        if len(mins) and r_candidate > r_s[imax + mins[0]]:
            return fallback_cutoff, "fallback", (
                f"detected inflection at r={r_candidate:.2f} A lies past the first minimum "
                f"(r={r_s[imax + mins[0]]:.2f} A), so it is not the first-shell boundary; "
                f"falling back to ION_CONFIG={fallback_cutoff}")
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

        # average over the T - t time origins (not over the N waters): n(t) is the mean number of shell
        # waters per origin that survive to t, so n(0) = <n_first> (IMM). Dividing by N instead left a
        # spurious (T - t)/T factor in n(t)/n(0) that shortened long MRTs (Be/Mg, and every ion in blocks)
        n_out[ti] = total / len(origins)

    return n_out


def lag_grid(T, n_points):
    """Lag times (in frames) for the survival function: 0 plus n_points log-spaced lags from 1 to T-1
    (deduplicated). Log spacing resolves the first few ps for every ion: with a linear grid over the whole
    trajectory the spacing was 3-6 ps, comparable to the MRT of the fast ions, so their integral was set by
    the grid. Lag 0 gives S(0) = 1, the lower end of the MRT integral."""
    lags = np.geomspace(1, max(T - 1, 1), n_points).astype(int)
    return np.unique(np.concatenate([[0], lags]))


def tau_1e(t_ps, C):
    """First time at which C(t) = n(t)/n(0) drops to 1/e (Agnew et al., JPCB 2025, as tau_first),
    interpolated linearly in ln C between the bracketing lags; nan if C never reaches 1/e."""
    below = np.nonzero(C <= np.exp(-1))[0]
    if len(below) == 0 or below[0] == 0:
        return np.nan
    i = below[0]
    l0, l1 = np.log(C[i - 1]), np.log(max(C[i], 1e-300))
    return float(t_ps[i - 1] + (-1 - l0) / (l1 - l0) * (t_ps[i] - t_ps[i - 1]))


def _sem(vals):
    vals = np.asarray([v for v in vals if np.isfinite(v)], float)
    if len(vals) < 2:
        return np.nan, np.nan, len(vals)
    std = float(np.std(vals, ddof=1))
    return std / np.sqrt(len(vals)), std, len(vals)


def block_imm(h, t_star_steps, DT, n_blocks, n_lag_points):
    """IMM n(t) on n_blocks contiguous blocks (as mrt-scan-inflection-BA.py) and the block statistics
    {"integral": (sem, std, n_ok), "tau_1e": (sem, std, n_ok)} plus the per-block (lags, n) curves.
    Blocks censor residences longer than a block, so for ions whose MRT approaches the block length the
    SEM is only indicative (and tau_1e may not be reached within a block)."""
    edges = np.linspace(0, h.shape[0], n_blocks + 1, dtype=int)
    integ, t1e, curves = [], [], []
    for b in range(n_blocks):
        h_b = h[edges[b]:edges[b + 1]]
        if h_b.shape[0] < 20:
            continue
        steps_b = lag_grid(h_b.shape[0], n_lag_points)
        n_b = compute_imm(h_b, tstar=t_star_steps, t_values=steps_b, show_progress=False)
        curves.append((steps_b, n_b))
        if n_b[0] > 0:
            integ.append(trapezoid(n_b / n_b[0], steps_b * DT))
            t1e.append(tau_1e(steps_b * DT, n_b / n_b[0]))
    return {"integral": _sem(integ), "tau_1e": _sem(t1e)}, curves


def save_imm_npz(path, h, steps, n, DT, t_star_steps, cutoff, curves):
    """Raw IMM data for re-analysis without the trajectory: per-water in-shell occupancy h (frames x
    waters, bit-packed along frames: np.unpackbits(h_packed, axis=0, count=n_frames)), the whole-trajectory
    n(t) on its lag grid and the per-block n(t)."""
    np.savez_compressed(
        path, h_packed=np.packbits(h.astype(bool), axis=0), n_frames=h.shape[0], n_waters=h.shape[1],
        dt_ps=DT, t_star_steps=t_star_steps, cutoff_A=cutoff, lags=steps, n=n,
        block_lags=np.array([c[0] for c in curves], dtype=object),
        block_n=np.array([c[1] for c in curves], dtype=object))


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
        steps = lag_grid(h_sub.shape[0], 200)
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
    "cutoff_A", "cutoff_source",
    "mrt_imm", "mrt_bi", "tau1", "tau2", "A", "mrt_kww", "tau_kww", "beta_kww",
    "status", "time_ps", "lag_grid", "n_blocks", "mrt_imm_sem", "mrt_imm_block_std", "mrt_imm_n_ok",
    "tau_1e", "tau_1e_sem", "tau_1e_block_std", "tau_1e_n_ok",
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

    result = {"model": model, "ion": ion, "tag": tag, "traj_path": traj_path,
              "cutoff_A": round(cutoff, 3), "cutoff_source": cutoff_source}

    with open(log_path, "w") as logf, contextlib.redirect_stdout(logf):
        try:
            print(f"=== {tag} (ion={ion}, cutoff={cutoff:.3f} A [{cutoff_source}]) ===")
            print(f"  cutoff detail: {cutoff_detail}")
            print(f"traj: {traj_path}")

            DT = a["dt"] * a["skip"]
            stop = "" if a["max_time_ps"] is None else int(round(a["max_time_ps"] / a["dt"]))
            structures = read(traj_path, index=f":{stop}:{a['skip']}")
            n_frames = len(structures)
            print(f"loaded {n_frames} frames after :{stop}:{a['skip']} slicing ({n_frames * DT:.1f} ps)")
            if a["max_time_ps"] is not None and n_frames * DT < a["max_time_ps"] - DT:
                raise RuntimeError(f"trajectory has only {n_frames * DT:.1f} ps < --max-time-ps {a['max_time_ps']}")

            if n_frames < 20:
                raise RuntimeError(f"only {n_frames} frames after subsampling -- too few")

            t_star_steps = max(1, a["tstar_raw_frames"] // a["skip"])

            h = get_binary(structures, cutoff, ion, t_star_steps, inter=False)
            steps = lag_grid(h.shape[0], a["n_lag_points"])
            n = compute_imm(h, tstar=t_star_steps, t_values=steps, show_progress=False)
            t_ps = steps * DT

            mrt, fits = postprocess_imm(t_ps, n, label=tag, outfile=str(imm_png))

            conv_time_ps, conv_mrt_ps = plot_convergence_imm(
                structures, cutoff, ion, DT, t_star_steps,
                n_points=a["n_conv_points"], outfile=str(conv_png))
            write_convergence_csv(conv_csv, conv_time_ps, conv_mrt_ps)

            stats, curves = block_imm(h, t_star_steps, DT, a["blocks"], a["n_lag_points"])
            sem, bstd, n_ok = stats["integral"]
            t1e = tau_1e(t_ps, n / n[0])
            t1e_sem, t1e_std, t1e_ok = stats["tau_1e"]
            save_imm_npz(out_dir / f"{tag}_imm.npz", h, steps, n, DT, t_star_steps, cutoff, curves)
            print(f"  tau(C=1/e) = {t1e:.3f} ps  block SEM={t1e_sem:.3f} ({t1e_ok} blocks)")
            print(f"  block integral MRT ({a['blocks']} blocks): SEM={sem:.3f} ps  std={bstd:.3f} ps  n_ok={n_ok}")
            result.update({
                "tau_1e": round(t1e, 4), "tau_1e_sem": round(t1e_sem, 4),
                "tau_1e_block_std": round(t1e_std, 4), "tau_1e_n_ok": t1e_ok,
                "n_frames": n_frames,
                "dt_ps": DT,
                "t_star_steps": t_star_steps,
                "mrt_imm": round(mrt, 4),
                "status": "ok",
                "time_ps": round(n_frames * DT, 2),
                "lag_grid": "log",
                "n_blocks": a["blocks"],
                "mrt_imm_sem": round(sem, 4),
                "mrt_imm_block_std": round(bstd, 4),
                "mrt_imm_n_ok": n_ok,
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
    parser.add_argument("--max-time-ps", type=float, default=None,
                        help="use only the first MAX_TIME_PS of each trajectory (raw frames x --dt), e.g. 5000")
    parser.add_argument("--blocks", type=int, default=5,
                        help="contiguous blocks for the MRT SEM (default: 5)")
    parser.add_argument("--n-conv-points", type=int, default=10,
                         help="Number of points in the MRT convergence plot (default: 10)")
    parser.add_argument("--skip-existing", action="store_true",
                         help="Skip recomputation if <tag>_mrt_summary.csv already exists "
                              "for a job, reusing its stored values (resume-safe reruns)")
    parser.add_argument("--rdf-cutoff-dir", default=None,
                         help="Root of an RDF results folder (layout <ion>/<ion>O.csv, as "
                              "written by compute_rdfs.py). If given, the ion-O shell cutoff "
                              "is taken from that ion's RDF (see --rdf-cutoff-method) instead "
                              "of the hardcoded ION_CONFIG table -- with a sanity-checked "
                              "fallback to ION_CONFIG if the detection looks implausible. "
                              "Omit to keep the original hardcoded-cutoff behavior unchanged.")
    parser.add_argument("--rdf-cutoff-method", default="inflection",
                         choices=["inflection", "cdf_inflection", "minimum"],
                         help="How to locate the shell boundary on the RDF (default: "
                              "inflection). 'inflection' uses the first inflection point "
                              "(steepest-descent point) after the first peak -- matches the "
                              "convention in Agnew et al. 2025's MB-nrg halide RDF table, and "
                              "needs no prominence threshold to clear, so it stays robust for "
                              "shallow/broad minima (I- especially). 'minimum' uses the older "
                              "first-local-minimum convention, kept available but more "
                              "failure-prone for shallow valleys. 'cdf_inflection' uses the "
                              "inflection of the running coordination number n(r) (first "
                              "minimum of r^2 g(r)), the shell boundary of Savoj et al. 2024 / "
                              "Agnew et al. 2025.")
    parser.add_argument("--rdf-cutoff-r-min", type=float, default=1.0,
                         help="Ignore r below this (A) when searching the RDF for the first "
                              "peak/minimum (default: 1.0)")
    parser.add_argument("--rdf-cutoff-min-height", type=float, default=1.05,
                         help="Minimum g(r) height to count as the first peak (default: 1.05)")
    parser.add_argument("--rdf-cutoff-prominence", type=float, default=0.05,
                         help="Minimum peak/valley prominence for scipy.find_peaks (default: 0.05)")
    parser.add_argument("--rdf-cutoff-smooth-sigma", type=float, default=0.08,
                         help="Gaussian smoothing bandwidth (A) applied to the RDF before "
                              "peak/minimum detection; helps avoid picking up shot noise as a "
                              "spurious minimum for shallow/broad valleys. 0 disables smoothing "
                              "(default: 0.08)")
    parser.add_argument("--rdf-cutoff-max", type=float, default=5.5,
                         help="Sanity ceiling (A): a detected minimum beyond this is rejected "
                              "as implausible (likely a second-shell feature) and the ION_CONFIG "
                              "fallback is used instead (default: 5.5)")
    parser.add_argument("--rdf-cutoff-max-width", type=float, default=3.0,
                         help="Sanity ceiling (A) on (minimum position - peak position): a "
                              "first shell wider than this is rejected as implausible and the "
                              "ION_CONFIG fallback is used instead (default: 3.0)")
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

    if args.rdf_cutoff_dir:
        print(f"\nUsing RDF-derived shell cutoffs from: {args.rdf_cutoff_dir}")
        print("  (falls back to the hardcoded ION_CONFIG cutoff per-ion if the "
              "detection fails a sanity check -- see each job's log)")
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
            cutoff_note = f" cutoff={res.get('cutoff_A', '?')}A[{res.get('cutoff_source', '?')}]"
            print(f"  [{res['ion']}] {res['tag']}: {status}{cutoff_note}")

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
