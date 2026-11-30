import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kbkit.kbi.integrator import KBIntegrator

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
_MOLARITY_SUFFIX = re.compile(r"_[\d.]+M$")
_MOLARITY_EXTRACT = re.compile(r"_([\d.]+)M$")
_BLOCK_RE = re.compile(r"^(?P<pair>.+)_block(?P<block>\d+)_rep(?P<rep>\d+)\.csv$")

ANGSTROM_TO_NM = 0.1
A3_TO_NM3 = 1e-3
N_A = 6.02214076e23  # 1/mol

# ── molarity -> molality conversion (see module docstring addition below) ──
AMU_TO_G = 1.66053906660e-24
A3_TO_ML = 1e-24
ION_MOLAR_MASS_G_PER_MOL = {
    "H": 1.008, "O": 15.999, "Na": 22.990, "Cl": 35.453,
    "Ca": 40.078, "Cs": 132.905, "S": 32.06, "Mg": 24.305,
}


def solution_density_g_per_mL(info: dict, cation: str, anion: str) -> float:
    """Total solution mass density (g/mL) from a system_info.txt dict's
    N_<element>_mean / volume_A3_mean entries. Requires N_H_mean, N_O_mean
    (water), N_<cation>_mean, N_<anion>_mean, volume_A3_mean all present;
    raises KeyError naming exactly what's missing rather than guessing.
    """
    required = [f"N_{cation}_mean", f"N_{anion}_mean", "N_H_mean", "N_O_mean", "volume_A3_mean"]
    missing = [k for k in required if info.get(k) is None]
    if missing:
        raise KeyError(f"system_info.txt missing {missing} -- cannot compute solution density")
    for el in (cation, anion, "H", "O"):
        if el not in ION_MOLAR_MASS_G_PER_MOL:
            raise KeyError(f"No molar mass on file for '{el}' in ION_MOLAR_MASS_G_PER_MOL")

    mass_amu = (info[f"N_{cation}_mean"] * ION_MOLAR_MASS_G_PER_MOL[cation]
                + info[f"N_{anion}_mean"] * ION_MOLAR_MASS_G_PER_MOL[anion]
                + info["N_H_mean"] * ION_MOLAR_MASS_G_PER_MOL["H"]
                + info["N_O_mean"] * ION_MOLAR_MASS_G_PER_MOL["O"])
    mass_g = mass_amu * AMU_TO_G
    volume_mL = info["volume_A3_mean"] * A3_TO_ML
    return mass_g / volume_mL


def estimate_dlnrho_dlnc(c_rho_pairs):
    """Given >=2 (molarity, density_g_per_mL) points for the SAME salt+model
    at different concentrations, estimate d(ln rho)/d(ln c) by a linear fit
    in log-log space (reduces to the simple two-point slope for exactly 2
    points). Returns (slope, n_points_used). Raises ValueError if fewer
    than 2 usable (finite, positive) points are given -- never guesses a
    derivative from a single point.
    """
    pts = [(c, r) for c, r in c_rho_pairs if c is not None and r is not None and c > 0 and r > 0]
    if len(pts) < 2:
        raise ValueError(f"need >=2 (c, rho) points to estimate d(ln rho)/d(ln c), got {len(pts)}")
    ln_c = np.log([p[0] for p in pts])
    ln_rho = np.log([p[1] for p in pts])
    slope, intercept = np.polyfit(ln_c, ln_rho, 1)
    return float(slope), len(pts)


def molarity_to_molality_factor(dlnrho_dlnc: float) -> float:
    """Gamma_m = Gamma_c * this factor. See e.g. the standard KBI-literature
    density-Jacobian correction for converting a molarity-scale (simulation-
    native) activity derivative to the molality-scale convention most
    experimental tables (e.g. Partanen 2012) actually use."""
    return 1.0 / (1.0 + dlnrho_dlnc)

# ── diagnostic-plot config (ported from the naive KBI script) ──────────────
PLATEAU_FRAC = 0.25  # width of the flattest-window search, as a fraction of the R range

# ── g(r) tail-normalization config (Falkner, Montero de Hijes, Dellago,
# Schwierz -- arXiv:2606.20105, SI Section 4, eq. S2) ──────────────────────
NORM_F_MIN, NORM_F_MAX, NORM_F_NGRID = 0.95, 1.05, 101


def optimize_normalization_factor(r_A, g, r_tail_min_A, r_tail_max_A,
                                   f_min=NORM_F_MIN, f_max=NORM_F_MAX, n_grid=NORM_F_NGRID):
    """Falkner et al.'s g(r) tail-normalization: grid-search a multiplicative
    scale factor f such that g_scaled(r) = f * g(r), and pick the f that
    MINIMIZES THE VARIANCE of the resulting naive running KBI over
    [r_tail_min_A, r_tail_max_A] -- rather than the more standard approach
    of estimating f from a simple tail-average of g(r), which is less
    robust for noisy NNP-derived RDFs (their stated motivation, and ours).

    Returns (f_best, variance_at_f_best, f_grid, variance_grid) -- the grid
    and variances returned too so the search itself can be plotted/checked,
    not just the single chosen value.
    """
    mask_tail = (r_A >= r_tail_min_A) & (r_A <= r_tail_max_A)
    if mask_tail.sum() < 4:
        # not enough points in the requested tail window to estimate a
        # variance at all -- refuse to guess, return f=1 (no rescaling)
        return 1.0, np.nan, np.array([1.0]), np.array([np.nan])

    f_grid = np.linspace(f_min, f_max, n_grid)
    var_grid = np.empty(n_grid)
    R_eval_tail = r_A[mask_tail]
    for i, f in enumerate(f_grid):
        g_scaled = f * g
        G_tail = kbi_naive(r_A, g_scaled, R_eval_tail)
        valid = ~np.isnan(G_tail)
        var_grid[i] = np.var(G_tail[valid]) if valid.sum() >= 2 else np.nan

    if np.all(np.isnan(var_grid)):
        return 1.0, np.nan, f_grid, var_grid
    best_idx = np.nanargmin(var_grid)
    return float(f_grid[best_idx]), float(var_grid[best_idx]), f_grid, var_grid


def parse_salt_formula(salt_token: str):
    tokens = [(sym, count) for sym, count in _FORMULA_TOKEN.findall(salt_token) if sym]
    if len(tokens) != 2:
        return None
    (cation, _), (anion, _) = tokens
    return cation, anion


def load_system_info(folder: Path):
    path = folder / "system_info.txt"
    if not path.is_file():
        return None
    info = {}
    with open(path) as f:
        for line in f:
            key, _, val = line.partition("=")
            if not _:
                continue
            try:
                info[key.strip()] = float(val.strip().strip("[]").split(",")[0])
            except ValueError:
                pass
    return info


def load_rdf_csv(path: Path):
    if not path.is_file():
        return None
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    r_A, g = data[:-1, 0], data[:-1, 1]  # drop the last (noisiest) bin
    return r_A, g


def compute_kbi_nm3(r_A, g, n_ref, box_volume_A3, delta, weight_type, errors="warn",
                     return_integrator=False):
    """r_A in Angstrom, box_volume_A3 in Angstrom^3 (our project's native
    units) -- converted to kbkit's expected nm/nm^3 here. Returns G in
    nm^3/molecule, or None if the integrator raised. If return_integrator
    is True, returns (G_or_None, integrator_or_None) instead, so callers
    that need the live KBIntegrator object (e.g. for kbkit's own plotting
    methods) don't have to reconstruct it themselves."""
    r_nm = r_A * ANGSTROM_TO_NM
    box_volume_nm3 = box_volume_A3 * A3_TO_NM3
    try:
        integrator = KBIntegrator(
            r=r_nm, gr=g, n_ref=n_ref, box_volume=box_volume_nm3, delta=delta,
            weight_type=weight_type, errors=errors, force=(errors != "raise"),
        )
        kbi = float(integrator.kbi)
        return (kbi, integrator) if return_integrator else kbi
    except Exception as exc:
        print(f"    KBIntegrator failed ({weight_type}): {exc}")
        return (None, None) if return_integrator else None


def dlngamma_dlnc(G_pp, G_nn, G_pn, G_pO, G_nO, xc, xa, rho_ion_nm3):
    """Kirkwood-Buff activity derivative of a binary salt, ions treated as one
    indistinguishable component c (Kusalik & Patey 1987; Weerasinghe & Smith
    2003; Duignan, Zhang, Pagotto & Gould, arXiv:2310.12535, Sec. 5.4):

        Gamma = 1 + d ln gamma_+-/d ln c = 1 / (1 + rho_c (G_cc - G_co)),
        G_cc = xc^2 G_++ + xa^2 G_-- + 2 xc xa G_+-,  G_co = xc G_+O + xa G_-O,

    with xc, xa the ION fractions (1/2, 1/2 for 1:1; 1/3, 2/3 for 2:1) and
    rho_c = rho_+ + rho_- the TOTAL ION number density (Duignan et al.: "rho
    is the ion density"). Derivation: the ion-number fluctuation
    <dN_c^2>/V = rho_c + rho_c^2 G_cc with N_c = N_+ + N_- gives exactly this
    G_cc; the conjugate potential is mu_c = mu_salt/nu = kT ln(m gamma_+-) +
    const, so the binary KB relation d(beta mu_c)/d ln rho_c =
    1/(1 + rho_c (G_cc - G_co)) is Gamma itself. All G's in nm^3/molecule,
    rho_ion in ions/nm^3.

    FIX 2026-11-16: earlier versions passed the SALT (cation) density instead
    of rho_+ + rho_-, i.e. a correction term too small by nu = 2 (1:1) or
    3 (2:1). That pulled Gamma towards 1 and caused most of the apparent
    25-29 % CaCl2/MgCl2 underestimate. Backups of the pre-fix scripts:
    1M/rerun-MgCl2-2026-11-16/pre-rhofix/.
    """
    G_cc = xc**2 * G_pp + xa**2 * G_nn + 2 * xc * xa * G_pn
    G_co = xc * G_pO + xa * G_nO
    return 1.0 / (1.0 + rho_ion_nm3 * (G_cc - G_co))


# ── diagnostic plotting (ported from the naive KBI script, plus a
# reference line for kbkit's finite-size-corrected value) ──────────────────

def kbi_naive(r_A, g, R_values_A):
    """Uncorrected running KBI, in A^3/molecule (r_A/R_values_A in Angstrom
    -- NOT nm; kept in the same units as the loaded RDF so this overlays
    directly on the g(r)-vs-r panel without a separate unit conversion).
    Purely a visual/diagnostic aid -- the reported G in activity_coefficient.csv
    still comes from kbkit's finite-size-corrected compute_kbi_nm3, not this."""
    integrand = r_A ** 2 * (g - 1.0)
    G = np.full(len(R_values_A), np.nan)
    for k, R in enumerate(R_values_A):
        mask = r_A <= R
        if mask.sum() < 4:
            continue
        G[k] = 4.0 * np.pi * np.trapezoid(integrand[mask], r_A[mask])
    return G


def estimate_plateau(R_values, G, frac=PLATEAU_FRAC):
    """Flattest-window search over the naive running integral -- a simple,
    visual convergence check, not a substitute for kbkit's own finite-size
    correction (which is what's actually reported as G_*_nm3)."""
    valid = ~np.isnan(G)
    if valid.sum() < 8:
        return np.nan, np.nan, (np.nan, np.nan)
    Rv, Gv = R_values[valid], G[valid]
    width = max(5, int(frac * len(Gv)))

    best_std, best_mean, best_range = np.inf, np.nan, (np.nan, np.nan)
    for start in range(0, len(Gv) - width):
        window = Gv[start:start + width]
        s = np.std(window)
        if s < best_std:
            best_std, best_mean = s, np.mean(window)
            best_range = (Rv[start], Rv[start + width - 1])
    return float(best_mean), float(best_std), best_range


# ── Kruger-et-al.-style linear-extrapolation diagnostic ────────────────────
# Standard check in the finite-size-KBI literature (Kruger 2013, Dawass,
# Simon 2020, the same lineage kbkit itself is built on): run the corrected
# integral at a SERIES of increasing r-cutoffs (truncating the actual input
# RDF each time, not reusing a cached answer -- see run_convergence_series's
# docstring for how this also directly tests whether kbkit is really
# consuming fresh input data), then plot G(r_cutoff) against 1/r_cutoff.
# A properly-behaving correction should look roughly LINEAR in this
# transformed view, extrapolating to a finite value as 1/r_cutoff -> 0.

def run_convergence_series(r_A, g, n_ref, box_volume_A3, delta, weight_type,
                            n_cutoffs=12, r_cutoff_min_frac=0.4):
    """Re-run KBIntegrator at n_cutoffs increasing r-cutoffs, truncating the
    ACTUAL (r_A, g) arrays passed in before each call -- this is a direct,
    empirical test of whether the integrator is really processing the data
    given to it: if G(r_cutoff) doesn't change as the truncated input
    genuinely shrinks, that's concrete evidence something is cached/stale
    rather than a theoretical argument about why it "should" be fine.
    Returns (r_cutoffs, G_A3_per_molecule) with NaN for any cutoff kbkit
    couldn't handle (too few points, etc.) -- not silently dropped.
    """
    rmax_full = r_A.max() * 0.95
    r_cutoffs = np.linspace(r_cutoff_min_frac * rmax_full, rmax_full, n_cutoffs)
    G_vals = np.full(n_cutoffs, np.nan)
    for i, rc in enumerate(r_cutoffs):
        mask = r_A <= rc
        if mask.sum() < 8:
            continue
        g_kbi = compute_kbi_nm3(r_A[mask], g[mask], n_ref, box_volume_A3, delta,
                                 weight_type, errors="ignore")
        if g_kbi is not None:
            G_vals[i] = g_kbi * 1000.0  # nm^3 -> A^3
    return r_cutoffs, G_vals


def plot_kbi_diagnostic(r_A, g, R_values_A, G_naive, plateau, plateau_std, plateau_range,
                         label, G_corrected_by_weight, conv_series_by_weight, outfile,
                         f_norm=None, block_traces=None):
    """Three-panel diagnostic:
      1) g(r)
      2) naive running integral G(R), with the flattest-window plateau shaded
         and EVERY requested weight_type's finite-size-corrected value (at
         full r-range) overlaid as a reference line
      3) Kruger-style linear-extrapolation check: G(r_cutoff) vs 1/r_cutoff,
         one series per weight_type, re-computed from the actual truncated
         input data at each cutoff (see run_convergence_series) -- look for
         roughly linear behavior, and check the full-range value from panel
         2 lands near this series' own extrapolated trend.
      4) TIME-convergence check (separate from panels 2/3, which only probe
         SPATIAL/R convergence of the single pooled g(r)): each available
         block's own naive running integral, colour-coded by block index
         (early -> late). Scattered-but-overlapping traces = sampling
         noise, fine. Traces that systematically shift with block index =
         the underlying g(r) itself hasn't converged over the trajectory --
         a real problem no amount of R-cutoff analysis on the pooled curve
         can catch, since pooling averages over exactly this drift.

    block_traces: optional list of (block_label, R_values_A, G_naive_block)
    tuples, one per available time-block, in chronological block order.
    """
    fig, axes = plt.subplots(1, 4, figsize=(21, 4))
    if f_norm is not None:
        fig.suptitle(f"g(r) tail-normalization factor applied: f = {f_norm:.4f} "
                     f"(Falkner et al. method, grid-searched over [{NORM_F_MIN}, {NORM_F_MAX}])",
                     fontsize=9)

    axes[0].plot(r_A, g, lw=1.2)
    axes[0].axhline(1.0, color="grey", ls=":", lw=1)
    axes[0].set_xlabel("r (A)")
    axes[0].set_ylabel("g(r)")
    axes[0].set_title(f"RDF: {label}")

    axes[1].plot(R_values_A, G_naive, "k-", lw=1.4, label="naive running integral (uncorrected)")
    if not np.isnan(plateau):
        axes[1].axvspan(plateau_range[0], plateau_range[1], color="tab:blue", alpha=0.15,
                         label=f"naive plateau: {plateau:.2f} $\\pm$ {plateau_std:.2f} A$^3$")
        axes[1].axhline(plateau, color="tab:blue", ls="-", lw=1)
    colors = {"u2": "tab:red", "geometric": "tab:purple", "u0": "tab:orange",
              "u1": "tab:brown", "none": "tab:gray"}
    for wt, G_corr in G_corrected_by_weight.items():
        if G_corr is not None and not np.isnan(G_corr):
            axes[1].axhline(G_corr, color=colors.get(wt, "black"), ls="--", lw=1.5,
                             label=f"kbkit [{wt}]: {G_corr:.2f} A$^3$")
    axes[1].set_xlabel("R (A)")
    axes[1].set_ylabel("G(R) (A$^3$/molecule)")
    axes[1].set_title(f"KBI: {label} -- naive vs. corrected")
    axes[1].legend(fontsize=6)

    for wt, (r_cutoffs, G_vals) in conv_series_by_weight.items():
        valid = ~np.isnan(G_vals)
        inv_r = 1.0 / r_cutoffs
        axes[2].plot(inv_r[valid], G_vals[valid], "o-", ms=3, lw=1,
                     color=colors.get(wt, "black"), label=f"[{wt}]")
        if valid.sum() >= 2:
            fit = np.polyfit(inv_r[valid], G_vals[valid], 1)
            x_fit = np.linspace(0, inv_r[valid].max(), 50)
            axes[2].plot(x_fit, np.polyval(fit, x_fit), ":", lw=1,
                         color=colors.get(wt, "black"), alpha=0.6)
            axes[2].plot(0, fit[1], "*", ms=10, color=colors.get(wt, "black"),
                         label=f"[{wt}] extrap: {fit[1]:.2f}")
    axes[2].set_xlabel("1 / r_cutoff (A$^{-1}$)")
    axes[2].set_ylabel("G(r_cutoff) (A$^3$/molecule)")
    axes[2].set_title("Kruger-style linear extrapolation check")
    axes[2].legend(fontsize=6)

    # --- panel 4: TIME-convergence check (see docstring) ---
    if block_traces:
        n_blocks = len(block_traces)
        cmap = plt.cm.coolwarm
        for i, (blabel, R_b, G_b) in enumerate(block_traces):
            color = cmap(i / max(1, n_blocks - 1))
            axes[3].plot(R_b, G_b, lw=1.0, color=color, alpha=0.8,
                         label=blabel if n_blocks <= 8 else None)
        axes[3].plot(R_values_A, G_naive, "k--", lw=1.5, label="pooled (all blocks)")
        axes[3].set_xlabel("R (A)")
        axes[3].set_ylabel("G(R) (A$^3$/molecule)")
        axes[3].set_title(f"Time-convergence check: {n_blocks} blocks\n"
                          "(blue=early, red=late -- drift with colour = not time-converged)")
        if n_blocks <= 8:
            axes[3].legend(fontsize=5)
    else:
        axes[3].text(0.5, 0.5, "no per-block files found\n(time-convergence check unavailable)",
                     ha="center", va="center", transform=axes[3].transAxes, fontsize=9)
        axes[3].set_title("Time-convergence check")

    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.close(fig)


def save_kbi_data(out_dir, fname, r_A, g, f_norm, R_eval, G_naive, plateau, plateau_std, prange,
                  G_corrected_by_weight, conv_series_by_weight, block_traces):
    """Everything plot_kbi_diagnostic shows, as data files next to kbi_<pair>.png:
      kbi_<pair>_gnorm.csv        r, g (as loaded), f_norm * g (what the KBIs use)
      kbi_<pair>_running.csv      R, naive running integral G(R) (A^3)
      kbi_<pair>_convergence.csv  weight_type, r_cutoff, 1/r_cutoff, G(r_cutoff) (A^3)
      kbi_<pair>_values.csv       f_norm, naive plateau (+std, window), per weight_type the
                                  corrected G and the linear 1/r_cutoff fit (slope, intercept)
      kbi_<pair>_blocks.npz       per-block naive running integrals (labels, R, G)"""
    g_raw = g / f_norm if f_norm else g
    np.savetxt(out_dir / f"kbi_{fname}_gnorm.csv", np.column_stack([r_A, g_raw, g]),
               delimiter=",", header="r_A,g_loaded,g_normalized", comments="")
    np.savetxt(out_dir / f"kbi_{fname}_running.csv", np.column_stack([R_eval, G_naive]),
               delimiter=",", header="R_A,G_naive_A3", comments="")
    values = {"pair": fname, "f_norm": f_norm, "plateau_A3": plateau, "plateau_std_A3": plateau_std,
              "plateau_R_lo_A": prange[0], "plateau_R_hi_A": prange[1]}
    with open(out_dir / f"kbi_{fname}_convergence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["weight_type", "r_cutoff_A", "inv_r_cutoff", "G_A3"])
        for wt, (r_cut, G_vals) in conv_series_by_weight.items():
            for rc, Gv in zip(r_cut, G_vals):
                w.writerow([wt, rc, 1.0 / rc, Gv])
            valid = ~np.isnan(G_vals)
            slope, icpt = (np.polyfit(1.0 / r_cut[valid], G_vals[valid], 1) if valid.sum() >= 2
                           else (np.nan, np.nan))
            values[f"G_{wt}_A3"] = G_corrected_by_weight.get(wt)
            values[f"extrap_{wt}_slope"] = slope
            values[f"extrap_{wt}_intercept_A3"] = icpt
    with open(out_dir / f"kbi_{fname}_values.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(values.keys()))
        w.writeheader()
        w.writerow(values)
    if block_traces:
        np.savez(out_dir / f"kbi_{fname}_blocks.npz", labels=np.array([b[0] for b in block_traces]),
                 R_A=np.array([b[1] for b in block_traces]), G_naive_A3=np.array([b[2] for b in block_traces]))


def process_group(model_dir: str, model_label: str, salt_dir_name: str,
                   results_root: Path, weight_types: list, out_root: Path,
                   normalize_tail: bool = True, norm_tail_frac: float = 0.3):
    folder = results_root / model_dir / salt_dir_name
    label = f"{model_label}/{salt_dir_name}"

    info = load_system_info(folder)
    if info is None:
        print(f"[SKIP] {label}: system_info.txt not found at {folder}")
        return None

    salt_formula = _MOLARITY_SUFFIX.sub("", salt_dir_name)
    parsed = parse_salt_formula(salt_formula)
    if parsed is None:
        print(f"[SKIP] {label}: could not parse salt formula from '{salt_formula}'")
        return None
    cation, anion = parsed

    N_cation = info.get(f"N_{cation}_mean")
    N_anion = info.get(f"N_{anion}_mean")
    N_O = info.get("N_O_mean")
    V_A3 = info.get("volume_A3_mean")
    if None in (N_cation, N_anion, N_O, V_A3):
        print(f"[SKIP] {label}: system_info.txt missing N_{cation}_mean/N_{anion}_mean/N_O_mean/volume_A3_mean")
        return None

    xc = N_cation / (N_cation + N_anion)
    xa = N_anion / (N_cation + N_anion)
    rho_ion_nm3 = (N_cation + N_anion) / (V_A3 * A3_TO_NM3)  # TOTAL ion density rho_+ + rho_- (see dlngamma_dlnc)
    c_molar = N_cation / (N_A * V_A3 * A3_TO_NM3 * 1e-24)  # nm^3 -> L

    pair_names = {
        "pp": f"{cation}{cation}", "nn": f"{anion}{anion}", "pn": f"{cation}{anion}",
        "pO": f"{cation}O", "nO": f"{anion}O",
    }
    delta_map = {"pp": 1, "nn": 1, "pn": 0, "pO": 0, "nO": 0}
    nref_map = {"pp": N_cation, "nn": N_anion, "pn": N_anion, "pO": N_O, "nO": N_O}

    out_dir = out_root / model_dir / salt_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Block-file discovery, moved up front (was previously only done after
    # the main loop, for the SEM calculation) -- now ALSO used during the
    # main loop below to build the time-convergence diagnostic panel, since
    # each block represents a distinct TIME segment of the trajectory, not
    # just a resampling of the same pooled data.
    block_files = {key: {} for key in pair_names}
    for path in folder.glob("*_block*_rep*.csv"):
        m = _BLOCK_RE.match(path.name)
        if not m:
            continue
        pair, block, rep = m.group("pair"), m.group("block"), m.group("rep")
        for key, fname in pair_names.items():
            if pair == fname:
                block_files[key][(block, rep)] = path

    # Main (full-statistics, all-replica-pooled) point estimate for EVERY
    # requested weight_type (was: one hardcoded weight_type) + diagnostic
    # plot per pair. G_main is now keyed [weight_type][pair_key].
    G_main = {wt: {} for wt in weight_types}
    f_norm_by_pair = {}  # remembered per pair, reused for that pair's per-block estimates below
    missing = []
    for key, fname in pair_names.items():
        loaded = load_rdf_csv(folder / f"{fname}.csv")
        if loaded is None:
            missing.append(fname)
            continue
        r_A, g = loaded

        # --- g(r) tail-normalization (Falkner et al., arXiv:2606.20105 SI
        # eq. S2): grid-search a scale factor f minimizing the naive KBI's
        # variance over the tail, computed ONCE from this pooled/main RDF
        # -- independent of weight_type, so computed once per pair and
        # reused across every requested weight_type below and for this
        # pair's per-block estimates. Off by default only if
        # --no-normalize-tail is passed.
        f_norm = 1.0
        if normalize_tail:
            r_tail_min = r_A.max() * (1.0 - norm_tail_frac)
            r_tail_max = r_A.max() * 0.95
            f_norm, var_best, f_grid, var_grid = optimize_normalization_factor(
                r_A, g, r_tail_min, r_tail_max)
            if not np.isnan(var_best):
                print(f"    [{fname}] tail-normalization: f={f_norm:.4f} "
                      f"(min variance {var_best:.4g} over r in [{r_tail_min:.2f},{r_tail_max:.2f}] A)")
            else:
                print(f"    [{fname}] tail-normalization: skipped (not enough points in tail window)")
        f_norm_by_pair[key] = f_norm
        g = f_norm * g  # apply BEFORE anything downstream sees this g

        for wt in weight_types:
            G_main[wt][key] = compute_kbi_nm3(r_A, g, nref_map[key], V_A3, delta_map[key], wt)

        # --- direct, empirical check that this is really consuming the
        # actual loaded RDF for THIS group (not a stale/cached answer):
        # a content fingerprint of the exact array handed to KBIntegrator,
        # printed right at the call site, so it can be diffed against the
        # RDF plotted in the left panel or against another group's fingerprint.
        print(f"    [{fname}] input fingerprint: n={len(r_A)}, "
              f"r=[{r_A[0]:.3f},{r_A[-1]:.3f}], g_sum={g.sum():.6f}, weight_types={weight_types}")

        # --- diagnostic plot data: every requested weight type (plus
        # 'geometric' always included as a reference, even if not
        # explicitly requested), and the Kruger-style linear-extrapolation
        # series for each ---
        rmax = r_A.max() * 0.95  # keep away from the very last (noisiest) bin
        R_eval = np.linspace(r_A[r_A > 0].min(), rmax, 200)
        G_naive_A3 = kbi_naive(r_A, g, R_eval)
        plateau, plateau_std, prange = estimate_plateau(R_eval, G_naive_A3)

        weight_types_to_plot = sorted(set(weight_types) | {"geometric"})
        G_corrected_by_weight = {}
        conv_series_by_weight = {}
        for wt in weight_types_to_plot:
            g_kbi = G_main[wt][key] if wt in weight_types else compute_kbi_nm3(
                r_A, g, nref_map[key], V_A3, delta_map[key], wt, errors="ignore")
            G_corrected_by_weight[wt] = g_kbi * 1000.0 if g_kbi is not None else None
            conv_series_by_weight[wt] = run_convergence_series(
                r_A, g, nref_map[key], V_A3, delta_map[key], wt)

        plot_outfile = out_dir / f"kbi_{fname}.png"

        # --- time-convergence panel data: this pair's own block files,
        # each block's naive running integral computed from THAT block's
        # RDF alone (same f_norm applied, for consistency with the main
        # calculation), sorted in chronological block order so the plot's
        # colour gradient (early->late) is meaningful, not arbitrary.
        block_traces = None
        if block_files.get(key):
            traces = []
            for (block, rep), bpath in sorted(block_files[key].items(),
                                               key=lambda kv: (int(kv[0][0]), int(kv[0][1]))):
                bloaded = load_rdf_csv(bpath)
                if bloaded is None:
                    continue
                r_b, g_b = bloaded
                g_b = f_norm * g_b
                R_b = np.linspace(r_b[r_b > 0].min(), r_b.max() * 0.95, 200)
                G_b = kbi_naive(r_b, g_b, R_b)
                traces.append((f"block{block}_rep{rep}", R_b, G_b))
            if traces:
                block_traces = traces

        save_kbi_data(out_dir, fname, r_A, g, f_norm, R_eval, G_naive_A3, plateau, plateau_std, prange,
                      G_corrected_by_weight, conv_series_by_weight, block_traces)
        plot_kbi_diagnostic(r_A, g, R_eval, G_naive_A3, plateau, plateau_std, prange,
                             fname, G_corrected_by_weight, conv_series_by_weight, plot_outfile,
                             f_norm=f_norm, block_traces=block_traces)

        # --- kbkit's own plot_kbi_compare_extrapolation, in addition to
        # the hand-rolled diagnostic above: a single figure per pair with
        # ALL requested weight_types' G(L) curves overlaid (left panel) plus
        # the shared geometric linearized-extrapolation fit (right panel).
        # Needs a live KBIntegrator instance built with weight_type="geometric"
        # (running_kbi_map covers every weight_type regardless of the
        # constructor's own weight_type; add_lkbi/add_lkbi_fit/
        # geometric_extrapolation_result are always geometric-based) --
        # see kbkit's own KBIAnalysisPlotter.plot_rkbis for this convention.
        _, geometric_integrator = compute_kbi_nm3(
            r_A, g, nref_map[key], V_A3, delta_map[key], "geometric",
            errors="ignore", return_integrator=True)
        extrap_outfile = out_dir / f"kbi_extrapolation_{fname}.png"
        if geometric_integrator is None:
            print(f"    [{fname}] plot_kbi_compare_extrapolation skipped: "
                  f"geometric KBIntegrator unavailable")
        else:
            try:
                geometric_integrator.plot_kbi_compare_extrapolation(
                    weight_types=weight_types_to_plot, add_kbi_value=True,
                    filepath=extrap_outfile)
            except Exception as exc:
                print(f"    [{fname}] plot_kbi_compare_extrapolation failed: {exc}")

    if missing or any(G_main[wt].get(k) is None for wt in weight_types for k in pair_names):
        bad = missing or [f"{wt}/{k}" for wt in weight_types for k in pair_names
                           if G_main[wt].get(k) is None]
        print(f"[SKIP] {label}: missing/failed pair(s) {bad}")
        return None

    dlng_main = {
        wt: dlngamma_dlnc(G_main[wt]["pp"], G_main[wt]["nn"], G_main[wt]["pn"],
                           G_main[wt]["pO"], G_main[wt]["nO"], xc, xa, rho_ion_nm3)
        for wt in weight_types
    }

    # Per-block point estimates, for a Duignan-et-al.-style SEM -- now
    # computed for EVERY requested weight_type, not just one.
    # (block_files was already discovered up front, before the main loop)
    common_keys = set(block_files["pp"])
    for key in pair_names:
        common_keys &= set(block_files[key])

    block_values = {wt: [] for wt in weight_types}
    # Same per-block point estimates as block_values above, but ALSO kept
    # grouped by replica (the "rep" half of each (block, rep) key) rather
    # than pooled across all replicas -- used below to report a per-replica
    # mean/SEM (over that replica's own blocks only), alongside the existing
    # all-replicas-pooled block_mean/block_sem.
    block_values_by_replica = {wt: {} for wt in weight_types}
    for bk in sorted(common_keys):
        # load each pair's block RDF once, reused across all weight_types
        # for this block (only the KBI integrator call itself differs)
        g_by_pair = {}
        ok = True
        for key in pair_names:
            loaded = load_rdf_csv(block_files[key][bk])
            if loaded is None:
                ok = False
                break
            r_A, g = loaded
            g_by_pair[key] = (r_A, f_norm_by_pair.get(key, 1.0) * g)
        if not ok:
            continue
        _, rep = bk
        for wt in weight_types:
            G_block = {}
            ok_wt = True
            for key in pair_names:
                r_A, g = g_by_pair[key]
                G_block[key] = compute_kbi_nm3(r_A, g, nref_map[key], V_A3, delta_map[key],
                                                wt, errors="ignore")
                if G_block[key] is None:
                    ok_wt = False
                    break
            if not ok_wt:
                continue
            val = dlngamma_dlnc(G_block["pp"], G_block["nn"], G_block["pn"],
                                 G_block["pO"], G_block["nO"], xc, xa, rho_ion_nm3)
            block_values[wt].append(val)
            block_values_by_replica[wt].setdefault(rep, []).append(val)

    block_mean, block_sem, n_blocks_used = {}, {}, {}
    for wt in weight_types:
        vals = np.array(block_values[wt])
        n_blocks_used[wt] = vals.size
        if vals.size >= 2:
            block_mean[wt] = float(vals.mean())
            block_sem[wt] = float(vals.std(ddof=1) / np.sqrt(vals.size))
        else:
            block_mean[wt], block_sem[wt] = None, None
            print(f"[WARN] {label} [{wt}]: fewer than 2 usable common per-block estimates "
                  f"({vals.size}) -- reporting the main point estimate with no error bar")

    out_path = out_dir / "activity_coefficient.csv"
    with open(out_path, "w", newline="") as f:
        fieldnames = ["model", "salt", "cation", "anion", "weight_type", "concentration_M",
                      "G_cation_cation_nm3", "G_anion_anion_nm3", "G_cation_anion_nm3",
                      "G_cation_O_nm3", "G_anion_O_nm3",
                      "f_norm_pp", "f_norm_nn", "f_norm_pn", "f_norm_pO", "f_norm_nO",
                      "dlngamma_dlnc_main", "dlngamma_dlnc_block_mean", "dlngamma_dlnc_block_sem",
                      "n_blocks_used"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for wt in weight_types:
            row = {
                "model": model_label, "salt": salt_dir_name, "cation": cation, "anion": anion,
                "weight_type": wt, "concentration_M": c_molar,
                "G_cation_cation_nm3": G_main[wt]["pp"], "G_anion_anion_nm3": G_main[wt]["nn"],
                "G_cation_anion_nm3": G_main[wt]["pn"], "G_cation_O_nm3": G_main[wt]["pO"],
                "G_anion_O_nm3": G_main[wt]["nO"],
                "f_norm_pp": f_norm_by_pair.get("pp"), "f_norm_nn": f_norm_by_pair.get("nn"),
                "f_norm_pn": f_norm_by_pair.get("pn"), "f_norm_pO": f_norm_by_pair.get("pO"),
                "f_norm_nO": f_norm_by_pair.get("nO"),
                "dlngamma_dlnc_main": dlng_main[wt],
                "dlngamma_dlnc_block_mean": block_mean[wt], "dlngamma_dlnc_block_sem": block_sem[wt],
                "n_blocks_used": n_blocks_used[wt],
            }
            writer.writerow(row)
            print(f"[{label}] weight_type={wt}: c={c_molar:.3f} M, "
                  f"d(ln gamma)/d(ln c) = {dlng_main[wt]:.4f} (main), "
                  f"{block_mean[wt] if block_mean[wt] is None else f'{block_mean[wt]:.4f}'} "
                  f"+/- {block_sem[wt] if block_sem[wt] is None else f'{block_sem[wt]:.4f}'} "
                  f"({n_blocks_used[wt]} blocks)")

    print(f"  -> {out_path} [{len(weight_types)} weight_type row(s), "
          f"+ {len(pair_names)} kbi_*.png diagnostic plots, "
          f"+ {len(pair_names)} kbi_extrapolation_*.png plots]")

    # Per-replica breakdown: for each weight_type, the mean/SEM of
    # dlngamma_dlnc over just THAT replica's own blocks (block_values_by_replica,
    # built alongside the all-replicas-pooled block_values above). A replica
    # with only 1 usable block gets a mean and no SEM (None), same
    # not-enough-samples convention as block_mean/block_sem above -- never a
    # fabricated error bar.
    per_replica_path = out_dir / "activity_coefficient_per_replica.csv"
    with open(per_replica_path, "w", newline="") as f:
        fieldnames = ["model", "salt", "cation", "anion", "weight_type", "replica",
                      "dlngamma_dlnc_replica_mean", "dlngamma_dlnc_replica_sem", "n_blocks_used"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        n_rows = 0
        for wt in weight_types:
            for rep in sorted(block_values_by_replica[wt], key=int):
                vals = np.array(block_values_by_replica[wt][rep])
                n = vals.size
                mean = float(vals.mean())
                sem = float(vals.std(ddof=1) / np.sqrt(n)) if n >= 2 else None
                writer.writerow({
                    "model": model_label, "salt": salt_dir_name, "cation": cation, "anion": anion,
                    "weight_type": wt, "replica": int(rep),
                    "dlngamma_dlnc_replica_mean": mean,
                    "dlngamma_dlnc_replica_sem": sem,
                    "n_blocks_used": n,
                })
                n_rows += 1
                print(f"[{label}] weight_type={wt} replica={rep}: "
                      f"d(ln gamma)/d(ln c) = {mean:.4f} "
                      f"+/- {sem if sem is None else f'{sem:.4f}'} ({n} blocks)")
    print(f"  -> {per_replica_path} [{n_rows} row(s)]")

    return out_path


def apply_molality_correction(written, results_root: Path):
    """Post-processing pass: for every (model, salt-formula) combination
    that has 2+ different concentrations among the groups just written,
    estimate d(ln rho)/d(ln c) from their own simulated densities (via
    system_info.txt) and add molality-corrected columns to each of those
    groups' activity_coefficient.csv files. Groups with only one available
    concentration are left as-is (molarity-only), with a printed note --
    never silently skipped without saying so.
    """
    # group written CSVs by (model_dir, cation, anion)
    entries = []  # (model_dir, salt_dir_name, cation, anion, molarity, csv_path)
    for csv_path in written:
        salt_dir_name = csv_path.parent.name
        model_dir = csv_path.parent.parent.name
        salt_formula = _MOLARITY_SUFFIX.sub("", salt_dir_name)
        parsed = parse_salt_formula(salt_formula)
        m = _MOLARITY_EXTRACT.search(salt_dir_name)
        if parsed is None or m is None:
            continue
        cation, anion = parsed
        molarity = float(m.group(1))
        entries.append((model_dir, salt_dir_name, cation, anion, molarity, csv_path))

    groups = {}
    for model_dir, salt_dir_name, cation, anion, molarity, csv_path in entries:
        groups.setdefault((model_dir, cation, anion), []).append(
            (salt_dir_name, molarity, csv_path))

    for (model_dir, cation, anion), members in groups.items():
        label = f"{model_dir}/{cation}{anion}"
        if len(members) < 2:
            print(f"[{label}] only {len(members)} concentration(s) available -- "
                  f"molality correction SKIPPED (need >=2 to estimate d(ln rho)/d(ln c))")
            continue

        c_rho_pairs = []
        for salt_dir_name, molarity, csv_path in members:
            info = load_system_info(results_root / model_dir / salt_dir_name)
            if info is None:
                continue
            try:
                rho = solution_density_g_per_mL(info, cation, anion)
                c_rho_pairs.append((molarity, rho))
            except KeyError as exc:
                print(f"[{label}] {salt_dir_name}: {exc}")

        try:
            slope, n_pts = estimate_dlnrho_dlnc(c_rho_pairs)
        except ValueError as exc:
            print(f"[{label}] molality correction SKIPPED: {exc}")
            continue

        factor = molarity_to_molality_factor(slope)
        print(f"[{label}] d(ln rho)/d(ln c) = {slope:.4f} (from {n_pts} concentrations: "
              f"{sorted(c for c, _ in c_rho_pairs)}) -> molality factor = {factor:.4f}")

        for salt_dir_name, molarity, csv_path in members:
            with open(csv_path, newline="") as f:
                rows = list(csv.DictReader(f))
            fieldnames = list(rows[0].keys()) if rows else []
            for extra in ("dlngamma_dlnc_main_molality", "dlngamma_dlnc_block_mean_molality",
                          "dlngamma_dlnc_block_sem_molality", "molarity_to_molality_factor"):
                if extra not in fieldnames:
                    fieldnames.append(extra)
            for row in rows:
                row["molarity_to_molality_factor"] = factor
                row["dlngamma_dlnc_main_molality"] = float(row["dlngamma_dlnc_main"]) * factor
                bm = row.get("dlngamma_dlnc_block_mean")
                bs = row.get("dlngamma_dlnc_block_sem")
                row["dlngamma_dlnc_block_mean_molality"] = float(bm) * factor if bm not in (None, "") else ""
                row["dlngamma_dlnc_block_sem_molality"] = float(bs) * factor if bs not in (None, "") else ""
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        print(f"[{label}] updated {len(members)} CSV(s) with molality-corrected columns")


def main():
    parser = argparse.ArgumentParser(
        description="Salt activity-coefficient derivative d(ln gamma)/d(ln c) from "
                    "finite-size-corrected KBIs (kbkit), for high-concentration salt systems. "
                    "Also saves a per-pair diagnostic plot (naive running integral vs. "
                    "kbkit's finite-size-corrected value) and a replica-broken-out "
                    "activity_coefficient_per_replica.csv (mean/SEM over each replica's own "
                    "blocks, not pooled across replicas) alongside each activity_coefficient.csv.")
    parser.add_argument("results_root", help="e.g. high-conc/3M/results")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Model directory names (default: auto-discover all "
                              "found directly under results_root)")
    parser.add_argument("--labels", nargs="+", default=None,
                         help="Labels for --models, same order (default: directory names)")
    parser.add_argument("--salts", nargs="+", default=None,
                         help="Salt_molarity group names (default: auto-discover all "
                              "found under the first model's directory)")
    parser.add_argument("--weight-type", nargs="+", default=["u2"],
                         choices=["none", "u0", "u1", "u2", "geometric"],
                         help="kbkit finite-size-correction weight function(s). Pass multiple "
                              "to get a full activity-coefficient row (main estimate + block "
                              "SEM) for EACH one, e.g. --weight-type u1 u2 geometric, rather "
                              "than only the single weight_type used for the CSV output before "
                              "(default: u2)")
    parser.add_argument("--no-normalize-tail", action="store_true",
                         help="Disable the Falkner-et-al. g(r) tail-normalization step "
                              "(default: enabled). See module docstring for the method.")
    parser.add_argument("--norm-tail-frac", type=float, default=0.3,
                         help="Fraction of the RDF's r-range (from the outer 95%% point "
                              "inward) used as the tail-normalization variance-minimization "
                              "window (default: 0.3, i.e. the outer 30%%-to-95%% region)")
    parser.add_argument("--outdir", default=None,
                         help="Default: same as results_root (writes alongside the RDFs)")
    parser.add_argument("--no-molality-correction", action="store_true",
                         help="Skip the molarity->molality density-Jacobian correction pass "
                              "(default: applied automatically whenever 2+ concentrations of "
                              "the same salt+model were processed in this run)")
    args = parser.parse_args()

    results_root = Path(args.results_root).resolve()
    if not results_root.is_dir():
        print(f"Results root not found: {results_root}")
        sys.exit(1)

    if args.models:
        model_dirs = args.models
    else:
        model_dirs = sorted(p.name for p in results_root.iterdir()
                             if p.is_dir() and p.name != "plots")
        if not model_dirs:
            print(f"No model directories auto-discovered under {results_root}")
            sys.exit(1)
    labels = args.labels or model_dirs
    if len(labels) != len(model_dirs):
        print("--labels must have the same length as --models")
        sys.exit(1)
    models = list(zip(model_dirs, labels))

    if args.salts:
        salts = args.salts
    else:
        first_model_dir = results_root / models[0][0]
        salts = sorted(p.name for p in first_model_dir.iterdir() if p.is_dir()) \
            if first_model_dir.is_dir() else []
        if not salts:
            print(f"No salt groups auto-discovered under {first_model_dir}")
            sys.exit(1)

    out_root = Path(args.outdir).resolve() if args.outdir else results_root

    print(f"Models: {[label for _, label in models]}")
    print(f"Salts: {salts}")
    print(f"Weight type: {args.weight_type}\n")

    written = []
    for model_dir, model_label in models:
        for salt in salts:
            out = process_group(model_dir, model_label, salt, results_root, args.weight_type, out_root,
                                 normalize_tail=not args.no_normalize_tail,
                                 norm_tail_frac=args.norm_tail_frac)
            if out is not None:
                written.append(out)

    if written and not args.no_molality_correction:
        print("\n--- molarity -> molality correction pass ---")
        apply_molality_correction(written, results_root)

    print(f"\nDone. Wrote {len(written)} activity_coefficient.csv file(s).")


if __name__ == "__main__":
    main()
