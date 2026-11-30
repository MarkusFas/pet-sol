#!/usr/bin/env python3
"""
Self-diffusion coefficients (cation, anion, water-O) for high-concentration
salt systems, via sportran's cepstral analysis of the velocity power spectral
density, combined across replicas.

This generalizes the original prototype (hardcoded to a single element `Cs`
and a nonexistent `velocities_withpos.lammpstrj` file) to loop over the
cation, anion, and water-O (as a tracer for water self-diffusion -- no
molecular topology/bonds are available in these dumps to build a true
per-molecule center of mass) for every replica of every (salt, molarity,
model) group found under the runs directory, using the actual
`prod-correct/positions_nvt.lammpstrj` files (which already carry velocities
alongside positions, so no separate velocity dump is needed).

Trajectory reading and unit handling (ASE `read(..., units='metal')`, then
`* ase_units.fs` to get velocities in Angstrom/fs) is kept exactly as in the
original script -- this conversion is what the FACTOR table below assumes,
and re-deriving it from raw LAMMPS metal-unit (Angstrom/ps) velocities would
risk a silent, hard-to-catch unit bug for no real benefit.

IMPORTANT CAVEAT: the velocity dump spacing here is 50 fs (100 timesteps of
0.5 fs), the project's standard structural-dump cadence, not a dedicated
high-frequency velocity dump. Cepstral analysis is attempted anyway, but the
resulting Nyquist frequency (~10 THz) means fast/high-frequency dynamics are
under-resolved -- only the low-frequency diffusive plateau that the cepstral
method estimates is expected to be reliable. This is not hidden: report the
result, not a silently-degraded one.

Also computed: an independent MSD/Einstein-relation estimate per species per
replica, via MDAnalysis's `EinsteinMSD` (FFT algorithm, needs `tidynamics`)
on the same dump's unwrapped positions, with D from a linear fit
(`scipy.stats.linregress`) to an absolute window of the MSD curve
(`--msd-fit-start-ps`/`--msd-fit-end-ps`, default 20-250 ps: past the
ballistic/cage regime, and short enough relative to the trajectory that a
~10-ion MSD is still well averaged; the legacy 10-50% fractional window,
`--msd-fit-*-frac` with `--msd-fit-end-ps 0`, put the fit at 250-1250 ps of a
2.5 ns replica where relative MSD noise reaches ~20-50%). Replicas are also
POOLED: their ion-averaged MSD curves are averaged, fitted once
(`D_msd_pooled`), and the uncertainty is the SEM over the per-replica D
values (`D_msd_pooled_sem`) -- the pooled curve is written to
`msd_pooled_<species>_<symbol>.csv`. The older inverse-variance combination
(`D_msd_combined`) is kept for comparison only; its weights come from the
naive stderr below and understate the real spread and a log-log-slope sanity check that the fit window is actually in
the diffusive regime (slope ~1; flagged, not silently trusted, otherwise).
IMPORTANT: `linregress`'s stderr on the fitted slope assumes independent
residuals, but successive MSD(t) points are highly autocorrelated (they
share most of the underlying displacement data) -- this makes
`D_msd_err_naive` an optimistic *lower bound*, unlike `D_cepstral_err`'s
proper periodogram-based error. Both methods are reported side by side
deliberately, as an honest cross-check, rather than picking one.

Combining replicas: both cepstral analysis and the MSD fit need one
continuous time series, so each runs once per replica (with its own,
differently-trustworthy formal error), then the (up to 4) replica-level D
values are combined via inverse-variance weighting, separately for each
method. The plain (unweighted) replica-to-replica std is also reported as a
consistency check for each method -- if it's much larger than the weighted
combined error, that signals real non-convergence/model-form disagreement,
not just estimator noise, and both numbers are kept rather than collapsing
to one (potentially fabricated-looking) figure. Replicas shorter than
`--min-ps` are excluded from the cepstral fit/combination with a printed
reason (relevant to the short CsCl D3 replicas, currently ~37 ps); MSD
replicas failing the diffusive-regime check are separately excluded from the
MSD combination only.

Expected project layout: same replica-group layout as scan.py (this file's
`discover_replica_groups`/`parse_salt_formula`/directory-name regex are
duplicated verbatim from scan.py, matching this repo's established
convention of keeping each analysis script self-contained rather than
importing shared config/helpers).

A diagnostic PNG (linear + log-log MSD vs. lag time, fit window shaded, fit
line overlaid, D/R^2/log-log-slope/regime_ok annotated) is written per
(species, replica) under `<out_dir>/msd_plots/` by default -- disable with
`--no-msd-plots` for speed on large batch runs.

Usage:
    python diffusivity.py /path/to/3M/runs --results-dir /path/to/3M/results
    python diffusivity.py /path/to/3M/runs --salts CaCl2 --molarities 3.0
"""

# Non-interactive backend, set before any pyplot import. Must take effect
# independently in every multiprocessing.Pool worker (fork inherits this
# already-run import; spawn re-imports the module fresh in each child).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse
import re
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
from ase.io import read
from ase import units as ase_units
from scipy.stats import linregress

import MDAnalysis as mda
from MDAnalysis.analysis.msd import EinsteinMSD

# sportran (as of 1.0.0rc4) still calls the numpy<2.0 `np.trapz` alias,
# removed in numpy 2.0 in favor of `np.trapezoid`. Shim it here rather than
# patching the installed third-party package or downgrading numpy globally.
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

import sportran as st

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
# Unit conversion (velocities are converted to Angstrom/fs by ASE's
# units='metal' + `* ase_units.fs`, matching the original script)
# --------------------------------------------------------------------------

FACTOR_BY_UNIT = {'cm^2/s': 0.1, 'm^2/s': 1e-5, 'A^2/ps': 1e3, 'A^2/fs': 1.0}
DEFAULT_UNIT = 'cm^2/s'

# MSD is fit in Angstrom^2/ps (unwrapped positions are already in Angstrom,
# lag times in ps) -- a different base unit than the velocity-based
# FACTOR_BY_UNIT above, so kept as its own table rather than reused.
FACTOR_MSD_BY_UNIT = {'cm^2/s': 1e-4, 'm^2/s': 1e-8, 'A^2/ps': 1.0, 'A^2/fs': 1e-3}

# LAMMPS atom type == atomic number Z, duplicated from scan.py (matching
# this repo's established convention) -- needed here only for MDAnalysis
# `type N` selections feeding EinsteinMSD.
ION_CONFIG = {
    "Li": 3, "Fe": 26, "Na": 11, "K": 19, "Cs": 55, "Cl": 17, "F": 9, "Fr": 87,
    "Rb": 37, "I": 53, "Br": 35, "Be": 4, "Mg": 12, "Ca": 20, "Sr": 38, "Ba": 56,
    "Ra": 88, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63,
    "Gd": 64, "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71,
}
WATER_O_TYPE = 8


# --------------------------------------------------------------------------
# Velocity loading: one ASE read per replica, all species sliced out at once
# --------------------------------------------------------------------------

def load_all_species_velocities(traj_path, species_symbols, start=0):
    """species_symbols: dict species_name -> element symbol, e.g.
    {"cation": "Cs", "anion": "Cl", "water": "O"}.

    Returns (dict species_name -> (vel array (nfr, nsel, 3) in A/fs, nsel),
    nfr). A species with zero matching atoms gets (None, 0).
    """
    frames = read(str(traj_path), index=f"{start}:", format="lammps-dump-text", units="metal")
    if not isinstance(frames, list):
        frames = [frames]
    symbols = np.array(frames[0].get_chemical_symbols())
    nfr = len(frames)

    out = {}
    for name, sym in species_symbols.items():
        sel = np.where(symbols == sym)[0]
        if sel.size == 0:
            out[name] = (None, 0)
            continue
        vel = np.empty((nfr, sel.size, 3))
        for i, at in enumerate(frames):
            vel[i] = at.get_velocities()[sel] * ase_units.fs
        out[name] = (vel, sel.size)
    return out, nfr


# --------------------------------------------------------------------------
# Per-replica MSD/Einstein-relation diffusivity (independent cross-check
# against the cepstral method, computed from the same dump's positions)
# --------------------------------------------------------------------------

def compute_replica_msd_D(u, atom_type, frame_dt_ps, fit_start_frac, fit_end_frac,
                           unit=DEFAULT_UNIT, regime_tol=0.3, plot_info=None,
                           fit_start_ps=None, fit_end_ps=None):
    """u: an already-loaded MDAnalysis Universe for this replica (reused
    across species to avoid re-parsing the trajectory 3x). Fits D from the
    slope of MSD(t) = 6*D*t + const over the window
    [fit_start_frac, fit_end_frac] of the available lag-time range, and
    flags (rather than silently trusts) fits whose local log-log slope
    isn't close to 1 (the diffusive-regime signature).

    If `plot_info` is given, also writes a 2-panel linear/log-log MSD
    diagnostic PNG to `plot_info['path']`, annotated with D, R^2, log-log
    slope, and regime_ok. A plotting failure is caught internally and
    recorded in `result['msd_plot_error']` -- it never affects the numeric
    D_msd result.

    Fit window: if fit_start_ps/fit_end_ps are given (default from the CLI:
    20-250 ps) the window is that absolute lag range, otherwise the
    fit_*_frac fractions of the available lag range (legacy 10-50 %, which on a
    2.5 ns replica means 250-1250 ps where a ~10-ion MSD is poorly averaged).
    The averaged per-ion MSD curve is returned as result['_msd_curve'] (not
    written to the per-replica CSV) so replicas can be pooled."""
    result = {"D_msd": None, "D_msd_err_naive": None,
              "msd_loglog_slope": None, "msd_regime_ok": False,
              "msd_r_squared": None}
    try:
        sel = u.select_atoms(f"type {atom_type}")
        if len(sel) == 0:
            result["msd_error"] = f"no atoms of type {atom_type}"
            return result

        msd_analysis = EinsteinMSD(u, select=f"type {atom_type}", msd_type="xyz", fft=True)
        msd_analysis.run(verbose=False)
        msd = msd_analysis.results.timeseries
        nfr = len(msd)
        lag_ps = np.arange(nfr) * frame_dt_ps

        if fit_start_ps is not None and fit_end_ps is not None and fit_end_ps > 0:
            i0 = max(1, int(round(fit_start_ps / frame_dt_ps)))
            i1 = min(nfr - 1, max(i0 + 3, int(round(fit_end_ps / frame_dt_ps))))
        else:
            i0 = max(1, int(fit_start_frac * nfr))
            i1 = min(nfr - 1, max(i0 + 3, int(fit_end_frac * nfr)))
        result["msd_fit_window_ps"] = (float(lag_ps[i0]), float(lag_ps[i1]))
        result["_msd_curve"] = np.asarray(msd, dtype=float)
        if i1 <= i0 + 2:
            result["msd_error"] = "trajectory too short for the requested fit window"
            return result

        with np.errstate(divide="ignore", invalid="ignore"):
            loglog_slope, loglog_intercept = np.polyfit(
                np.log(lag_ps[i0:i1]), np.log(msd[i0:i1]), 1)
        result["msd_loglog_slope"] = float(loglog_slope)
        result["msd_loglog_intercept"] = float(loglog_intercept)
        result["msd_regime_ok"] = bool(abs(loglog_slope - 1.0) < regime_tol)
        if not result["msd_regime_ok"]:
            print(f"    WARNING: MSD log-log slope = {loglog_slope:.3f} (expect ~1.0 in "
                  f"the diffusive regime) over fit window [{lag_ps[i0]:.1f}, {lag_ps[i1]:.1f}] "
                  f"ps -- flagging this replica's MSD fit as unreliable")

        fit = linregress(lag_ps[i0:i1], msd[i0:i1])
        factor = FACTOR_MSD_BY_UNIT[unit]
        result["D_msd"] = float(fit.slope / 6.0 * factor)
        # linregress's stderr assumes independent residuals; successive
        # MSD(t) points share most of their underlying displacement data, so
        # this is an optimistic lower bound, not a proper formal error --
        # see module docstring.
        result["D_msd_err_naive"] = float(fit.stderr / 6.0 * factor)
        result["msd_r_squared"] = float(fit.rvalue ** 2)
        result["msd_fit_slope_A2_per_ps"] = float(fit.slope)
        result["msd_fit_intercept_A2"] = float(fit.intercept)

        if plot_info is not None:
            try:
                _save_msd_diagnostic_plot(
                    lag_ps, msd, i0, i1, fit, loglog_slope, loglog_intercept,
                    result["D_msd"], result["msd_r_squared"], result["msd_regime_ok"],
                    unit, plot_info)
            except Exception as exc:
                result["msd_plot_error"] = str(exc)
                print(f"    WARNING: failed to write MSD diagnostic plot for "
                      f"{plot_info['species']} ({plot_info['symbol']}) "
                      f"replica {plot_info['replica']}: {exc}")
    except Exception as exc:
        result["msd_error"] = str(exc)
    return result


def _save_msd_diagnostic_plot(lag_ps, msd, i0, i1, fit, loglog_slope, loglog_intercept,
                               D_msd, r_squared, regime_ok, unit, plot_info):
    """Writes a 2-panel (linear + log-log) MSD-vs-lag-time diagnostic PNG to
    plot_info['path'], letting a human visually check the same linearity/
    diffusive-regime claim that msd_regime_ok/msd_loglog_slope/msd_r_squared
    check numerically. Raises on failure -- the caller (compute_replica_msd_D)
    is responsible for catching and logging so a plotting failure never
    affects the numeric D_msd result."""
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left panel: full MSD(t) on linear axes, fit window shaded, fit line
    # overlaid (solid over the window, dashed extrapolated guide across the
    # full range).
    ax_lin.plot(lag_ps, msd, color="0.35", lw=1, label="MSD(t)")
    ax_lin.axvspan(lag_ps[i0], lag_ps[i1 - 1], color="tab:blue", alpha=0.15,
                   label="fit window")
    ax_lin.plot(lag_ps[i0:i1], msd[i0:i1], color="tab:blue", lw=2)
    ax_lin.plot(lag_ps[i0:i1], fit.intercept + fit.slope * lag_ps[i0:i1],
                color="tab:red", lw=1.5, label="linear fit")
    ax_lin.plot(lag_ps, fit.intercept + fit.slope * lag_ps,
                color="tab:red", lw=1, ls="--", alpha=0.5, label="fit (extrapolated)")
    ax_lin.set_xlabel("Lag time (ps)")
    ax_lin.set_ylabel(r"MSD ($\mathrm{\AA}^2$)")
    ax_lin.legend(fontsize=7, loc="lower right")

    # Right panel: same data, log-log, to visually check the slope~1
    # diffusive-regime claim (ballistic slope=2 at short t is typically
    # visible before the window; noise/plateau slope often visible after).
    with np.errstate(divide="ignore", invalid="ignore"):
        ax_log.loglog(lag_ps[1:], msd[1:], color="0.35", lw=1)
        ax_log.axvspan(lag_ps[i0], lag_ps[i1 - 1], color="tab:blue", alpha=0.15)
        ax_log.loglog(lag_ps[i0:i1], msd[i0:i1], color="tab:blue", lw=2)
        loglog_fit_curve = np.exp(loglog_intercept) * lag_ps[i0:i1] ** loglog_slope
        ax_log.loglog(lag_ps[i0:i1], loglog_fit_curve, color="tab:red", lw=1.5,
                       label=f"local slope = {loglog_slope:.2f}")
        ref_slope1 = msd[i0] * (lag_ps[i0:i1] / lag_ps[i0]) ** 1.0
        ax_log.loglog(lag_ps[i0:i1], ref_slope1, color="tab:green", lw=1, ls="--",
                       alpha=0.7, label="slope = 1 (diffusive)")
    ax_log.set_xlabel("Lag time (ps, log scale)")
    ax_log.set_ylabel(r"MSD ($\mathrm{\AA}^2$, log scale)")
    ax_log.legend(fontsize=7, loc="lower right")

    annotation = (
        f"D = {D_msd:.4g} {unit}\n"
        f"R$^2$ = {r_squared:.4f}\n"
        f"log-log slope = {loglog_slope:.3f}\n"
        f"regime_ok = {regime_ok}\n"
        f"fit window = [{lag_ps[i0]:.1f}, {lag_ps[i1 - 1]:.1f}] ps"
    )
    ax_lin.text(0.02, 0.98, annotation, transform=ax_lin.transAxes, va="top",
                ha="left", fontsize=8,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="0.6"))

    fig.suptitle(f"{plot_info['label']} | {plot_info['species']} "
                 f"({plot_info['symbol']}) | replica {plot_info['replica']} | "
                 f"MSD diagnostic", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    plot_info["path"].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_info["path"], dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Per-replica diffusivity: cepstral analysis (primary) + VACF (cross-check)
# --------------------------------------------------------------------------

def compute_replica_D(vel, frame_dt_fs, unit=DEFAULT_UNIT):
    """vel: (nframes, natoms, 3) array in Angstrom/fs, all atoms treated as
    independent realizations of the same single-particle diffusion process
    (the same trick the original script used for a single species' several
    ions -- stack their velocity components as a multi-channel 'current' so
    sportran's spectral estimator averages over all of them)."""
    nfr, natoms, _ = vel.shape
    factor = FACTOR_BY_UNIT[unit]
    traj = vel.reshape(nfr, 3 * natoms)

    result = {
        "n_frames": nfr, "n_atoms": natoms,
        "D_cepstral": None, "D_cepstral_err": None,
        "D_vacf": None,
    }

    j = st.GenericCurrent(traj, DT_FS=frame_dt_fs, KAPPA_SCALE=factor,
                           PSD_FILTER_W=0.1, FREQ_UNITS="THz")
    try:
        j.cepstral_analysis()
        result["D_cepstral"] = float(j.kappa)
        result["D_cepstral_err"] = float(j.kappa_std)
    except Exception as exc:
        result["cepstral_error"] = str(exc)

    try:
        j.compute_acf(NLAGS=min(nfr, 4000))
        gk = np.concatenate([[0.0], np.cumsum(0.5 * (j.acfm[1:] + j.acfm[:-1])) * frame_dt_fs])
        d_vacf = float(gk[-1] * factor)
        result["D_vacf"] = d_vacf
        # A negative D from a Green-Kubo VACF integral is unphysical -- a
        # known symptom of integrating the running integral out to the full
        # trajectory length (noise-dominated at large lags for a short
        # trajectory/few atoms) rather than a modest fraction of it. Flag
        # rather than silently pass along a nonsensical cross-check value.
        result["D_vacf_physical"] = d_vacf > 0
        if d_vacf <= 0:
            print(f"    WARNING: VACF cross-check gave an unphysical D_vacf={d_vacf:.4g} "
                  f"(<=0) -- likely noise-dominated Green-Kubo tail at this trajectory "
                  f"length; treat the cepstral result as primary, this cross-check as unreliable here")
    except Exception as exc:
        result["vacf_error"] = str(exc)

    return result


def _weighted_combine(values, errors):
    """Inverse-variance-weighted combination. Returns (combined, combined_err),
    or (None, None) if given nothing to combine."""
    if len(values) == 0:
        return None, None
    values = np.asarray(values, dtype=float)
    errors = np.asarray(errors, dtype=float)
    weights = 1.0 / errors**2
    combined = float(np.sum(weights * values) / np.sum(weights))
    combined_err = float(1.0 / np.sqrt(np.sum(weights)))
    return combined, combined_err


def _combine_one_method(usable, value_key, err_key, prefix, summary):
    """Fills `summary` in place with <prefix>_combined/_combined_err/
    _replica_mean/_replica_std/_inconsistent keys from the replicas in
    `usable`. Never fabricates an error: leaves None where one can't be
    formed (e.g. < 2 usable replicas)."""
    summary[f"n_replicas_used_{prefix}"] = len(usable)
    summary[f"replica_indices_used_{prefix}"] = [r["replica"] for r in usable]
    if not usable:
        return

    D = np.array([r[value_key] for r in usable])
    err = np.array([r[err_key] for r in usable])
    combined, combined_err = _weighted_combine(D, err)
    summary[f"D_{prefix}_combined"] = combined
    summary[f"D_{prefix}_combined_err"] = combined_err
    summary[f"D_{prefix}_replica_mean"] = float(D.mean())
    if len(D) >= 2:
        replica_std = float(D.std(ddof=1))
        summary[f"D_{prefix}_replica_std"] = replica_std
        # Flag (not silently smooth over) if replica-to-replica scatter
        # dwarfs the formal weighted error -- a sign of real
        # non-convergence/model-form disagreement, not just estimator noise.
        summary[f"{prefix}_inconsistent_across_replicas"] = bool(replica_std > 3 * combined_err)


def pooled_msd_fit(rows, frame_dt_ps, unit, fit_start_ps, fit_end_ps, fit_start_frac,
                    fit_end_frac, curve_path=None):
    """Pooled-replica MSD estimate for one species: average the per-replica
    (ion-averaged) MSD curves (4 replicas x ~10 ions = ~40 ions for the ions),
    fit the same lag window once, and take the uncertainty as the SEM over
    the per-replica D values (ddof=1, same window) -- NOT the regression
    stderr of a single autocorrelated curve (Maginn et al., LiveCoMS 1, 6324,
    2018: errors from independent replicas/intervals). Returns a dict with
    D_msd_pooled, D_msd_pooled_sem, msd_fit_window_ps and n_replicas_pooled;
    None values where it cannot be formed."""
    out = {"D_msd_pooled": None, "D_msd_pooled_sem": None,
           "msd_fit_window_ps": None, "n_replicas_pooled": 0}
    use = [r for r in rows if not r.get("too_short") and r.get("_msd_curve") is not None
           and r.get("msd_regime_ok") and r.get("D_msd") is not None]
    out["n_replicas_pooled"] = len(use)
    if not use:
        return out
    n = min(len(r["_msd_curve"]) for r in use)
    curve = np.mean([r["_msd_curve"][:n] for r in use], axis=0)
    lag_ps = np.arange(n) * frame_dt_ps
    if fit_start_ps is not None and fit_end_ps is not None and fit_end_ps > 0:
        i0 = max(1, int(round(fit_start_ps / frame_dt_ps)))
        i1 = min(n - 1, max(i0 + 3, int(round(fit_end_ps / frame_dt_ps))))
    else:
        i0 = max(1, int(fit_start_frac * n))
        i1 = min(n - 1, max(i0 + 3, int(fit_end_frac * n)))
    if i1 <= i0 + 2:
        return out
    fit = linregress(lag_ps[i0:i1], curve[i0:i1])
    out["D_msd_pooled"] = float(fit.slope / 6.0 * FACTOR_MSD_BY_UNIT[unit])
    out["msd_fit_window_ps"] = f"{lag_ps[i0]:.0f}-{lag_ps[i1]:.0f}"
    if len(use) >= 2:
        d = np.array([r["D_msd"] for r in use], dtype=float)
        out["D_msd_pooled_sem"] = float(d.std(ddof=1) / np.sqrt(len(d)))
    if curve_path is not None:
        sem = (np.std([r["_msd_curve"][:n] for r in use], axis=0, ddof=1) / np.sqrt(len(use))
               if len(use) >= 2 else np.full(n, np.nan))
        import csv
        with open(curve_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["lag_ps", "msd_A2_mean", "msd_A2_sem_over_replicas"])
            for k in range(n):
                w.writerow([f"{lag_ps[k]:.4f}", f"{curve[k]:.6g}", f"{sem[k]:.6g}"])
    return out


def combine_replicas(per_replica):
    """per_replica: list of per-replica result dicts (see compute_replica_D /
    compute_replica_msd_D). Returns a summary dict combining the cepstral and
    MSD estimates independently (each may use a different subset of
    replicas, since a replica can fail one method's regime/length check
    without failing the other's), plus the VACF cross-check mean."""
    summary = {
        "n_replicas_used_cepstral": 0, "replica_indices_used_cepstral": [],
        "D_cepstral_combined": None, "D_cepstral_combined_err": None,
        "D_cepstral_replica_mean": None, "D_cepstral_replica_std": None,
        "cepstral_inconsistent_across_replicas": None,
        "n_replicas_used_msd": 0, "replica_indices_used_msd": [],
        "D_msd_combined": None, "D_msd_combined_err": None,
        "D_msd_replica_mean": None, "D_msd_replica_std": None,
        "msd_inconsistent_across_replicas": None,
        "D_vacf_mean": None, "D_vacf_std": None, "n_vacf_physical": 0,
    }

    usable_cepstral = [r for r in per_replica if not r.get("too_short")
                       and r.get("D_cepstral") is not None and r.get("D_cepstral_err")]
    _combine_one_method(usable_cepstral, "D_cepstral", "D_cepstral_err", "cepstral", summary)

    usable_msd = [r for r in per_replica if not r.get("too_short")
                  and r.get("msd_regime_ok") and r.get("D_msd") is not None
                  and r.get("D_msd_err_naive")]
    _combine_one_method(usable_msd, "D_msd", "D_msd_err_naive", "msd", summary)

    # Only average VACF cross-check values flagged physical (D > 0); an
    # unphysical (negative) Green-Kubo tail is noise, not signal, and
    # averaging it in would just dilute the honest cross-check with garbage.
    vacf_vals = np.array([r["D_vacf"] for r in per_replica
                           if r.get("D_vacf") is not None and r.get("D_vacf_physical")])
    summary["n_vacf_physical"] = int(vacf_vals.size)
    if vacf_vals.size >= 1:
        summary["D_vacf_mean"] = float(vacf_vals.mean())
        if vacf_vals.size >= 2:
            summary["D_vacf_std"] = float(vacf_vals.std(ddof=1))

    return summary


# --------------------------------------------------------------------------
# Per-group worker
# --------------------------------------------------------------------------

def process_group(job):
    salt, molarity, model = job["key"]
    replicas = job["replicas"]
    results_root = Path(job["results_root"])
    tstart = job["tstart"]
    frame_dt_fs = job["frame_dt_fs"]
    min_ps = job["min_ps"]
    unit = job["unit"]

    label = f"{salt}_{molarity}M_{model}"
    cation, anion, _ = parse_salt_formula(salt)
    species_symbols = {"cation": cation, "anion": anion, "water": "O"}
    species_types = {"cation": ION_CONFIG.get(cation), "anion": ION_CONFIG.get(anion),
                      "water": WATER_O_TYPE}
    frame_dt_ps = frame_dt_fs / 1000.0

    out_dir = results_root / model / f"{salt}_{molarity}M"
    out_dir.mkdir(parents=True, exist_ok=True)
    msd_plots_dir = out_dir / "msd_plots"
    if job["msd_plots"]:
        msd_plots_dir.mkdir(parents=True, exist_ok=True)

    per_species_per_replica = {name: [] for name in species_symbols}

    for rep in replicas:
        replica_idx = rep["replica"]
        print(f"[{label}] replica {replica_idx}: reading {rep['traj_path']}")
        try:
            vel_by_species, nfr = load_all_species_velocities(
                rep["traj_path"], species_symbols, start=tstart)
        except Exception as exc:
            print(f"[{label}] replica {replica_idx}: ERROR reading trajectory (ASE/velocities): "
                  f"{exc} -- skipping")
            continue

        u_msd = None
        try:
            u_msd = mda.Universe(str(rep["traj_path"]), str(rep["traj_path"]),
                                  topology_format="LAMMPSDUMP", format="LAMMPSDUMP")
        except Exception as exc:
            print(f"[{label}] replica {replica_idx}: ERROR reading trajectory (MDAnalysis/MSD): "
                  f"{exc} -- MSD will be skipped for this replica")

        available_ps = nfr * frame_dt_fs / 1000.0
        too_short = available_ps < min_ps
        if too_short:
            print(f"[{label}] replica {replica_idx}: only {available_ps:.1f} ps available "
                  f"(< --min-ps {min_ps}) -- diffusivity fit will be flagged unreliable")

        for name, sym in species_symbols.items():
            vel, nsel = vel_by_species[name]
            if vel is None:
                print(f"[{label}] replica {replica_idx}: no atoms of species "
                      f"'{name}' ({sym}) found -- skipping")
                continue
            result = compute_replica_D(vel, frame_dt_fs, unit=unit)

            if u_msd is not None and species_types[name] is not None:
                plot_info = None
                if job["msd_plots"]:
                    plot_info = {
                        "path": msd_plots_dir / f"{name}_{sym}_rep{replica_idx}.png",
                        "label": label, "species": name, "symbol": sym,
                        "replica": replica_idx,
                    }
                msd_result = compute_replica_msd_D(
                    u_msd, species_types[name], frame_dt_ps,
                    job["msd_fit_start_frac"], job["msd_fit_end_frac"],
                    unit=unit, regime_tol=job["msd_regime_tol"], plot_info=plot_info,
                    fit_start_ps=job["msd_fit_start_ps"], fit_end_ps=job["msd_fit_end_ps"])
                result.update(msd_result)
            else:
                result.update({"D_msd": None, "D_msd_err_naive": None,
                                "msd_loglog_slope": None, "msd_regime_ok": False,
                                "msd_error": "MSD universe unavailable or unknown atom type"})

            result["replica"] = replica_idx
            result["species_symbol"] = sym
            result["available_ps"] = available_ps
            result["too_short"] = too_short
            per_species_per_replica[name].append(result)
            # every replica's MSD(t), also those later excluded from pooling
            if result.get("_msd_curve") is not None:
                curve = result["_msd_curve"]
                np.savetxt(out_dir / f"msd_{name}_{sym}_rep{replica_idx}.csv",
                           np.column_stack([np.arange(len(curve)) * frame_dt_ps, curve]),
                           delimiter=",", header="lag_ps,msd_A2", comments="")

    # Per-replica CSV
    per_replica_rows = []
    for name, rows in per_species_per_replica.items():
        for r in rows:
            per_replica_rows.append({
                "species": name, "symbol": r["species_symbol"], "replica": r["replica"],
                "n_frames": r["n_frames"], "n_atoms": r["n_atoms"],
                "available_ps": r["available_ps"], "too_short": r["too_short"],
                f"D_cepstral_{unit}": r["D_cepstral"], f"D_cepstral_err_{unit}": r["D_cepstral_err"],
                f"D_vacf_{unit}": r["D_vacf"], "D_vacf_physical": r.get("D_vacf_physical"),
                f"D_msd_{unit}": r.get("D_msd"), f"D_msd_err_naive_{unit}": r.get("D_msd_err_naive"),
                "msd_loglog_slope": r.get("msd_loglog_slope"), "msd_regime_ok": r.get("msd_regime_ok"),
                "msd_r_squared": r.get("msd_r_squared"),
                "msd_fit_slope_A2_per_ps": r.get("msd_fit_slope_A2_per_ps"),
                "msd_fit_intercept_A2": r.get("msd_fit_intercept_A2"),
                "msd_loglog_intercept": r.get("msd_loglog_intercept"),
                "msd_fit_window_ps": r.get("msd_fit_window_ps"),
            })
    if per_replica_rows:
        import csv
        per_replica_path = out_dir / "diffusivity_per_replica.csv"
        fieldnames = list(per_replica_rows[0].keys())
        with open(per_replica_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_replica_rows)

    # Combined summary CSV
    summary_rows = []
    for name, rows in per_species_per_replica.items():
        if not rows:
            print(f"[{label}] species '{name}' ({species_symbols[name]}): no usable "
                  f"replicas -- reporting None rather than fabricating a value")
            empty = combine_replicas([])
            empty.update({"D_msd_pooled": None, "D_msd_pooled_sem": None,
                          "msd_fit_window_ps": None, "n_replicas_pooled": 0})
            empty["species"] = name
            empty["symbol"] = species_symbols[name]
            empty["unit"] = unit
            summary_rows.append(empty)
            continue
        combined = combine_replicas(rows)
        combined.update(pooled_msd_fit(
            rows, frame_dt_ps, unit, job["msd_fit_start_ps"], job["msd_fit_end_ps"],
            job["msd_fit_start_frac"], job["msd_fit_end_frac"],
            curve_path=out_dir / f"msd_pooled_{name}_{species_symbols[name]}.csv"))
        combined["species"] = name
        combined["symbol"] = species_symbols[name]
        combined["unit"] = unit
        summary_rows.append(combined)
        print(f"[{label}] {name} ({species_symbols[name]}): "
              f"D_cepstral = {combined['D_cepstral_combined']} +/- {combined['D_cepstral_combined_err']} "
              f"{unit} (n={combined['n_replicas_used_cepstral']}, "
              f"replica_std={combined['D_cepstral_replica_std']}, "
              f"inconsistent={combined['cepstral_inconsistent_across_replicas']}); "
              f"D_msd = {combined['D_msd_combined']} +/- {combined['D_msd_combined_err']} "
              f"{unit} (n={combined['n_replicas_used_msd']}, "
              f"replica_std={combined['D_msd_replica_std']}, "
              f"inconsistent={combined['msd_inconsistent_across_replicas']}); "
              f"D_msd_pooled = {combined['D_msd_pooled']} +/- {combined['D_msd_pooled_sem']} {unit} "
              f"(window {combined['msd_fit_window_ps']} ps, n={combined['n_replicas_pooled']})")

    import csv
    summary_path = out_dir / "diffusivity_summary.csv"
    fieldnames = ["species", "symbol", "unit",
                  "n_replicas_used_cepstral", "replica_indices_used_cepstral",
                  "D_cepstral_combined", "D_cepstral_combined_err",
                  "D_cepstral_replica_mean", "D_cepstral_replica_std",
                  "cepstral_inconsistent_across_replicas",
                  "n_replicas_used_msd", "replica_indices_used_msd",
                  "D_msd_combined", "D_msd_combined_err",
                  "D_msd_replica_mean", "D_msd_replica_std",
                  "msd_inconsistent_across_replicas",
                  "D_vacf_mean", "D_vacf_std", "n_vacf_physical",
                  "D_msd_pooled", "D_msd_pooled_sem", "msd_fit_window_ps", "n_replicas_pooled"]
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"[{label}] done -> {out_dir}")
    return job["key"], True


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Self-diffusion coefficients (cation, anion, water-O) for "
                    "high-concentration salt systems via sportran cepstral analysis, "
                    "combined across replicas.")
    parser.add_argument("project_root",
                         help="Runs directory containing one subfolder per replica "
                              "(e.g. 3M/runs)")
    parser.add_argument("--file", default="prod-correct/positions_nvt.lammpstrj",
                         help="Trajectory path relative to each replica subfolder")
    parser.add_argument("--results-dir", default="results",
                         help="Output root; CSVs go to "
                              "<results-dir>/<model>/<Salt>_<Molarity>M/")
    parser.add_argument("--salts", nargs="+", default=None)
    parser.add_argument("--molarities", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--start", type=int, default=0,
                         help="First frame to use, per replica (default: 0)")
    parser.add_argument("--frame-dt-fs", type=float, default=50.0,
                         help="Time spacing between saved frames, in fs (default: 50.0, "
                              "matching this project's dump every 100 steps x 0.5 fs)")
    parser.add_argument("--min-ps", type=float, default=100.0,
                         help="Minimum available trajectory length (ps) for a replica's "
                              "cepstral fit to be trusted/included in the combined estimate "
                              "(default: 100.0)")
    parser.add_argument("--msd-fit-start-ps", type=float, default=20.0,
                         help="Start of the MSD fit window in ps (default 20: past the ballistic/"
                              "cage regime). With --msd-fit-end-ps this takes precedence over "
                              "the legacy --msd-fit-*-frac window.")
    parser.add_argument("--msd-fit-end-ps", type=float, default=250.0,
                         help="End of the MSD fit window in ps (default 250, i.e. t/T <= 0.1 on a "
                              "2.5 ns replica where a ~10-ion MSD is still well averaged). "
                              "Set <= 0 to use the legacy fractional window.")
    parser.add_argument("--msd-fit-start-frac", type=float, default=0.1,
                         help="Start of the MSD linear-fit window, as a fraction of the "
                              "available lag-time range (default: 0.1)")
    parser.add_argument("--msd-fit-end-frac", type=float, default=0.5,
                         help="End of the MSD linear-fit window, as a fraction of the "
                              "available lag-time range (default: 0.5)")
    parser.add_argument("--msd-regime-tol", type=float, default=0.3,
                         help="Max allowed |log-log slope - 1| over the MSD fit window "
                              "before that replica's MSD fit is flagged unreliable and "
                              "excluded from the combined MSD estimate (default: 0.3)")
    parser.add_argument("--no-msd-plots", dest="msd_plots", action="store_false", default=True,
                         help="Disable per-replica/species MSD diagnostic PNGs written "
                              "under <out_dir>/msd_plots/ (enabled by default; disable "
                              "for speed on large batch runs)")
    parser.add_argument("--unit", default=DEFAULT_UNIT, choices=list(FACTOR_BY_UNIT),
                         help=f"Output diffusivity unit (default: {DEFAULT_UNIT})")
    parser.add_argument("--workers", type=int, default=None,
                         help="Number of group-level worker processes")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if not project_root.is_dir():
        print(f"Project root not found: {project_root}")
        sys.exit(1)

    results_root = Path(args.results_dir).resolve()
    results_root.mkdir(parents=True, exist_ok=True)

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
    print()

    jobs = [
        {
            "key": key,
            "replicas": reps,
            "results_root": str(results_root),
            "tstart": args.start,
            "frame_dt_fs": args.frame_dt_fs,
            "min_ps": args.min_ps,
            "unit": args.unit,
            "msd_fit_start_ps": args.msd_fit_start_ps,
            "msd_fit_end_ps": args.msd_fit_end_ps,
            "msd_fit_start_frac": args.msd_fit_start_frac,
            "msd_fit_end_frac": args.msd_fit_end_frac,
            "msd_regime_tol": args.msd_regime_tol,
            "msd_plots": args.msd_plots,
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
