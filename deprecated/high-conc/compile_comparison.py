#!/usr/bin/env python3
"""
Compile MD activity-coefficient-derivative (KB thermodynamic factor) and
self-diffusion results across the three 3.0 M salt systems (NaCl, CaCl2,
CsCl) and three MLIP model variants, and evaluate matching experimental
reference values (Pitzer-equation thermodynamic factor at the exact
simulated molality; infinite-dilution self-diffusion coefficients from
limiting ionic conductivities) for comparison.

Run once to regenerate results/comparison_activity.csv and
results/comparison_diffusivity.csv, which the LaTeX summary page reads.
"""
import csv
import glob
import math
import os
from pathlib import Path

from activity_coefficients import (
    ION_MOLAR_MASS_G_PER_MOL, load_system_info, solution_density_g_per_mL,
)

RESULTS = "/home/fasching/PET-SOL/high-conc/3M/results"
RUNS = "/home/fasching/PET-SOL/high-conc/3M/runs"
OUT = RESULTS

# --- molarity -> molality correction for Gamma (thermodynamic factor) ---
# activity_coefficients.py's own apply_molality_correction() needs >=2
# simulated concentrations of the SAME salt+model to fit d(ln rho)/d(ln c)
# -- every group here has exactly one (3.0 M), so that path never fires.
# This is an orthogonal method for the data we actually have: a pure-water
# (c=0) density point per model, plus the single simulated (c, rho) point,
# joined by a LINEAR rho(c) ansatz between them.
#
# Exact molarity(c)<->molality(m) Jacobian (re-derived from scratch this
# session, verified symbolically with sympy, from c = 1000*m*rho/(1000+m*Ms)):
#   Gamma_m = Gamma_c * (1 - w) / (1 - d ln(rho)/d ln(c))
# where w = c*Ms/(1000*rho) is the solute MASS FRACTION (Ms = salt molar
# mass, g/mol). This is NOT simply "Gamma_c * (1 + d ln rho/d ln c)" -- that
# drops the w term, which is comparable to or larger than d ln rho/d ln c
# at these concentrations (w ~ 0.15-0.37 here) and can flip the sign of the
# net correction.
#
# Under the linear-rho(c) ansatz between (0, rho_water) and (c_sim, rho_sim),
# d ln(rho)/d ln(c) at c_sim has the closed form 1 - rho_water/rho_sim, so
# the whole thing collapses to:
#   Gamma_m/Gamma_c = (1 - w) * rho_sim / rho_water
#
# rho_water (g/mL): recomputed THIS SESSION directly from the mean NPT box
# volume of the current pure-water trajectories under
# /home/fasching/PET-SOL/water/<model>/npt_production_clean_box_nostress.xyz
# (333 H2O each; confirmed flat/no equilibration drift over the full
# trajectory) -- NOT from water/results/system_info.txt, which predates
# (and disagrees with) the current trajectory files.
RHO_WATER_G_ML = {
    "pet_sol-s-best_nostress": 0.9893,        # 40001 frames, mean V=10070.1 A^3
    "pet_sol-s-best_nostress_D3_r20": 1.1067,  # 50001 frames, mean V=9002.2 A^3
    "pet-mad-1.5-s_40nn_nostress": None,       # no pure-water run exists for
                                                # this exact (no-D3 base) model
                                                # anywhere in the repo; only a
                                                # PET-MAD+D3 water box exists,
                                                # a different variant.
}


def molality_correction_factor(c_sim, rho_sim, salt_molar_mass, rho_water):
    """Gamma_m/Gamma_c under the linear-rho(c) ansatz; see module docstring
    above for the derivation. Returns None if rho_water is unavailable,
    per this project's convention of reporting None rather than a
    fabricated value."""
    if rho_water is None:
        return None
    w = c_sim * salt_molar_mass / (1000.0 * rho_sim)
    return (1.0 - w) * rho_sim / rho_water

MODELS = [
    "pet_sol-s-best_nostress",
    "pet_sol-s-best_nostress_D3_r20",
    "pet-mad-1.5-s_40nn_nostress",
]
MODEL_LABEL = {
    "pet_sol-s-best_nostress": "solvent (no D3)",
    "pet_sol-s-best_nostress_D3_r20": "solvent + D3",
    "pet-mad-1.5-s_40nn_nostress": "base (PET-MAD)",
}
SALTS = ["NaCl1_3.0M", "CaCl2_3.0M", "CsCl1_3.0M"]
SALT_LABEL = {"NaCl1_3.0M": "NaCl", "CaCl2_3.0M": "CaCl$_2$", "CsCl1_3.0M": "CsCl"}
CATION = {"NaCl1_3.0M": "Na", "CaCl2_3.0M": "Ca", "CsCl1_3.0M": "Cs"}
ANION_COUNT = {"NaCl1_3.0M": 1, "CaCl2_3.0M": 2, "CsCl1_3.0M": 1}  # all Cl-
SALT_MOLAR_MASS = {
    salt: ION_MOLAR_MASS_G_PER_MOL[CATION[salt]] + n * ION_MOLAR_MASS_G_PER_MOL["Cl"]
    for salt, n in ANION_COUNT.items()
}
M_WATER = 18.0153  # g/mol

# --- Pitzer (1991) ion-interaction parameters, 25 C, molal scale ---
# Source: Pitzer & Mayorga, J. Phys. Chem. 1973, 77, 2300 (1-1 and 2-1
# electrolytes) as reproduced in Pitzer's own 1991 review chapter
# (Activity Coefficients in Electrolyte Solutions, 2nd ed., CRC Press,
# Table 2). Standard b=1.2, alpha=2.0, A_phi=0.392 kg^0.5 mol^-0.5.
A_PHI = 0.392
B_PITZER = 1.2
ALPHA = 2.0
PITZER_PARAMS = {
    # salt: (z_cation, z_anion, nu_cation, nu_anion, beta0, beta1, Cphi)
    "NaCl1_3.0M": (1, -1, 1, 1, 0.0765, 0.2664, 0.00127),
    "CaCl2_3.0M": (2, -1, 1, 2, 0.3159, 1.614, -0.00034),
    "CsCl1_3.0M": (1, -1, 1, 1, 0.0300, 0.0558, 0.00038),
}

# --- Infinite-dilution self-diffusion coefficients, 25 C, x1e-5 cm^2/s ---
# From limiting ionic equivalent conductivities via the Nernst-Einstein
# relation (Robinson & Stokes, "Electrolyte Solutions", 2nd ed. 1959,
# Table 6.3; reproduced in the CRC Handbook). Pure-water self-diffusion
# from Mills, J. Phys. Chem. 1973, 77, 685. Kept for context (see the
# report's caveat on the direction of the concentration effect) but no
# longer used as the primary "experiment" reference -- see D_exp_conc below.
D0 = {"Na": 1.334, "Ca": 0.792, "Cs": 2.056, "Cl": 2.032, "O": 2.299}

# --- Concentration-matched self-diffusion coefficients, 25 C, x1e-5 cm^2/s ---
# Unlike D0 above, these are measured AT (or very near) the actual simulated
# concentration, not at infinite dilution. Ion values are radioactive-tracer
# self-diffusion coefficients from J. H. Wang's "Tracer-diffusion in Liquids"
# series (concentration in mol/L, matching this project's c_sim, not molality):
#   Na+ in NaCl(aq),  c=3.000 mol/L:  Wang, J. Am. Chem. Soc. 74, 1611 (1952) ("...II")
#   Cl- in NaCl(aq),  c=3.000 mol/L:  Wang, J. Am. Chem. Soc. 74, 1612 (1952) ("...III")
#   Ca2+/Cl- in CaCl2(aq), c=2.68 and 4.02 mol/L (linearly interpolated to each
#     replica group's actual c_sim below): Wang, J. Am. Chem. Soc. 75, 1769
#     (1953) ("...IV"), correction J. Am. Chem. Soc. 75(24), 6361 (1953)
#   Cs+ in CsCl(aq), c~3 mol/L: Chakrabarti, Appl. Radiat. Isot. 45, 927 (1994)
#     -- Cl- in CsCl(aq) was not located in this source; reported as None
#     rather than guessed, per this project's no-fabrication convention.
# Water self-diffusion, c~3 mol/L, from tracer/diaphragm-cell measurements
# (Wang, J. Phys. Chem. 58, 686, 1954; Tanaka, J. Chem. Soc. Faraday Trans. 1,
# 71, 1127, 1975) -- the two sources were not individually distinguished per
# value when this was compiled.
WANG_NACL_ION = {"Na": 1.02, "Cl": 1.44}  # at c = 3.000 mol/L
CACL2_ION_BRACKET = {  # c (mol/L) -> {symbol: D}, Wang 1953
    2.68: {"Ca": 0.405, "Cl": 0.907},
    4.02: {"Ca": 0.225, "Cl": 0.447},
}
CSCL_ION = {"Cs": 1.738}  # Chakrabarti 1994; Cl- not found
WATER_EXP_CONC = {"NaCl1_3.0M": 1.87, "CaCl2_3.0M": 1.07, "CsCl1_3.0M": 2.51}

# --- Yeh-Hummer finite-size correction for self-diffusion (Yeh & Hummer,
# J. Phys. Chem. B 108, 15873, 2004): D_0 = D_PBC + k_B*T*xi/(6*pi*eta*L),
# xi = 2.837297 for a cubic box under tin-foil (Ewald) boundary conditions.
# eta below is PURE-SOLVENT (water) viscosity, mPa*s, transcribed from
# ~/PET-SOL/PET-SOL/body.tex's Table "simulated_solvent_properties" (the
# PET-SOL paper's own solvent scan) -- NOT the viscosity of these 3M salt
# SOLUTIONS themselves, which was never separately computed in this project
# and would be higher (ions increase viscosity), making the true correction
# for these systems somewhat SMALLER than what pure-water eta gives here.
# All three of this project's model variants happen to have a reported
# value: "base (PET-MAD)" here is PET-MAD-S with no D3 (the paper's
# "Water (PET-MAD-S)" row) -- it is "PET-MAD-S + D3" that is unreported
# ("- +- -" in the paper table), a different variant this project doesn't use.
XI_YEH_HUMMER = 2.837297
K_B = 1.380649e-23  # J/K
T_SIM_K = 330.0  # K -- confirmed from these runs' own lammps-restart.in
                 # (fix ... temp/csvr 330.0 330.0), not assumed
VISCOSITY_MPAS = {
    "pet_sol-s-best_nostress": (0.75, 0.07),          # paper: "Water (PET-SOL-S no D3)"
    "pet_sol-s-best_nostress_D3_r20": (0.68, 0.01),    # paper: "Water" (table default = PET-SOL-S + D3)
    "pet-mad-1.5-s_40nn_nostress": (0.70, 0.05),       # paper: "Water (PET-MAD-S)"
}


def yeh_hummer_correction_1e5cm2s(volume_A3, eta_mpas, eta_mpas_sem):
    """Returns (dD, dD_err) in units of 1e-5 cm^2/s (this report's D unit),
    for a cubic box of the given mean simulated volume (A^3). None if any
    input is unavailable -- never fabricated."""
    if volume_A3 is None or eta_mpas is None:
        return None, None
    L_m = (volume_A3 ** (1.0 / 3.0)) * 1e-10
    eta_pas = eta_mpas * 1e-3
    dD_m2s = K_B * T_SIM_K * XI_YEH_HUMMER / (6.0 * math.pi * eta_pas * L_m)
    dD_1e5cm2s = dD_m2s * 1e4 * 1e5
    dD_err = dD_1e5cm2s * (eta_mpas_sem / eta_mpas) if eta_mpas_sem is not None else None
    return dD_1e5cm2s, dD_err


# --- EXPERIMENTAL (not model-water) solution viscosity, for an alternative
# Yeh-Hummer correction -- estimated via the extended Jones-Dole equation,
# eta/eta_water = 1 + A*sqrt(c) + B*c (c in mol/L), evaluated at each
# group's own simulated concentration and at eta_water(330 K), NOT the
# model's own simulated pure-water viscosity used in VISCOSITY_MPAS above.
# A/B are 25 C literature coefficients (Jones-Dole is a dilute/moderate-c
# expansion; using it out to 3 M is itself an approximation -- see caveats
# below), assumed T-independent between 25 C and 330 K (not verified).
# NaCl, CsCl A/B: Ostroff/Jonas/... "High-precision viscosity measurements:
#   I. Aqueous solutions of alkali chlorides", J. Solution Chem. -- A/B for
#   Li/Na/K/Rb/CsCl at 25 C.
# CaCl2 B: ion-additive B-coefficients, Ca2+ = 0.284, Cl- = -0.005 dm3/mol
#   (standard tabulated values, e.g. Marcus, "Ion Properties"); the A
#   coefficient for CaCl2 (2:1 electrolyte) is NOT independently sourced
#   here -- 0.02 is an order-of-magnitude placeholder (the Falkenhagen A
#   term is small relative to B*c at these concentrations regardless of its
#   exact value, so this does not materially change the result).
# eta_water(330 K): ~0.489 mPa*s, interpolated from standard water-viscosity
# tables (IAPWS-type; not independently refit here).
ETA_WATER_330K_MPAS = 0.489
JONES_DOLE_AB = {
    "NaCl1_3.0M": (0.0062, 0.0802),
    "CsCl1_3.0M": (0.0062, -0.0511),
    "CaCl2_3.0M": (0.02, 0.284 + 2 * (-0.005)),
}


def experimental_solution_viscosity_mpas(salt, c_sim):
    """Jones-Dole estimate of this salt SOLUTION's own viscosity (mPa*s) at
    c_sim (mol/L) and T=330 K -- see module comment above for sourcing/
    caveats. Returns None (never fabricated) if c_sim or a Jones-Dole A/B
    pair for this salt is unavailable."""
    if c_sim is None or salt not in JONES_DOLE_AB:
        return None
    A, B = JONES_DOLE_AB[salt]
    eta_r = 1.0 + A * math.sqrt(c_sim) + B * c_sim
    return eta_r * ETA_WATER_330K_MPAS


def cacl2_ion_interp(symbol, c_sim):
    (c0, d0map), (c1, d1map) = sorted(CACL2_ION_BRACKET.items())
    d0, d1 = d0map[symbol], d1map[symbol]
    t = (c_sim - c0) / (c1 - c0)
    return d0 + t * (d1 - d0)


def d_exp_conc(salt, symbol, c_sim):
    """Concentration-matched (not infinite-dilution) experimental self-diffusion
    coefficient, x1e-5 cm^2/s. Returns None -- never fabricates -- when no
    source was found for that salt/species combination."""
    if symbol == "O":
        return WATER_EXP_CONC.get(salt)
    if salt == "NaCl1_3.0M":
        return WANG_NACL_ION.get(symbol)
    if salt == "CaCl2_3.0M":
        if symbol in CACL2_ION_BRACKET[2.68] and c_sim is not None:
            return cacl2_ion_interp(symbol, c_sim)
        return None
    if salt == "CsCl1_3.0M":
        return CSCL_ION.get(symbol)
    return None


def ln_gamma_pm(m, z_c, z_a, nu_c, nu_a, b0, b1, cphi):
    nu = nu_c + nu_a
    zprod = abs(z_c * z_a)
    I = 0.5 * m * (nu_c * z_c**2 + nu_a * z_a**2)
    sqrtI = math.sqrt(I)
    f_gamma = -A_PHI * (sqrtI / (1 + B_PITZER * sqrtI) + (2.0 / B_PITZER) * math.log(1 + B_PITZER * sqrtI))
    x = ALPHA * sqrtI
    B_gamma = 2 * b0 + (2 * b1 / (ALPHA**2 * I)) * (1 - (1 + x - 0.5 * x**2) * math.exp(-x))
    C_gamma = 1.5 * cphi
    return zprod * f_gamma + m * (2 * nu_c * nu_a / nu) * B_gamma + m**2 * (2 * (nu_c * nu_a) ** 1.5 / nu) * C_gamma


def thermodynamic_factor(m, params, h=1e-4):
    # Gamma = d ln(a_+-)/d ln(m) = 1 + d ln(gamma_+-)/d ln(m), central finite diff in ln(m)
    lnm = math.log(m)
    g_hi = ln_gamma_pm(math.exp(lnm + h), *params)
    g_lo = ln_gamma_pm(math.exp(lnm - h), *params)
    dlng_dlnm = (g_hi - g_lo) / (2 * h)
    return 1.0 + dlng_dlnm


def packmol_counts(path):
    counts = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("number"):
                counts.append(int(line.split()[1]))
    # order in file: water, cation, anion(, anion again for 2:1 not needed)
    return counts


def molality(salt, model):
    rep0 = glob.glob(os.path.join(RUNS, f"{salt}_{model}_0", "packmol.inp"))
    if not rep0:
        return None
    n_water, n_cation, n_anion = packmol_counts(rep0[0])
    if salt.startswith("CaCl2"):
        n_salt = n_cation  # formula units = N(Ca)
    else:
        n_salt = n_cation
    kg_water = n_water * M_WATER / 1000.0
    return n_salt / kg_water


def read_csv_row(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main():
    activity_rows = []
    c_sim_by_group = {}
    volume_by_group = {}
    for salt in SALTS:
        for model in MODELS:
            m = molality(salt, model)
            f = os.path.join(RESULTS, model, salt, "activity_coefficient.csv")
            rows = read_csv_row(f)
            if not rows:
                continue
            params = PITZER_PARAMS[salt]
            gamma_exp = thermodynamic_factor(m, params) if m else None

            info = load_system_info(Path(RESULTS) / model / salt)
            rho_sim = solution_density_g_per_mL(info, CATION[salt], "Cl") if info else None
            rho_water = RHO_WATER_G_ML.get(model)
            volume_by_group[(salt, model)] = info.get("volume_A3_mean") if info else None

            # activity_coefficient.csv holds one row per kbkit finite-size
            # correction (weight_type: u0/u1/u2/geometric) -- emit ALL of
            # them, not just the first, so the correction used is explicit
            # rather than an arbitrary row-order pick.
            for r in rows:
                c_sim = float(r["concentration_M"])
                c_sim_by_group[(salt, model)] = c_sim
                factor = (molality_correction_factor(c_sim, rho_sim, SALT_MOLAR_MASS[salt], rho_water)
                          if rho_sim is not None else None)
                gamma_md_mean = float(r["dlngamma_dlnc_block_mean"])
                gamma_md_sem = float(r["dlngamma_dlnc_block_sem"])
                activity_rows.append({
                    "salt": SALT_LABEL[salt],
                    "model": MODEL_LABEL[model],
                    "weight_type": r["weight_type"],
                    "c_M_sim": c_sim,
                    "m_molal": m,
                    "gamma_md_mean": gamma_md_mean,
                    "gamma_md_sem": gamma_md_sem,
                    "gamma_exp": gamma_exp,
                    "molarity_to_molality_factor": factor,
                    "gamma_md_molality_mean": gamma_md_mean * factor if factor is not None else None,
                    "gamma_md_molality_sem": gamma_md_sem * factor if factor is not None else None,
                })

    with open(os.path.join(OUT, "comparison_activity.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(activity_rows[0].keys()))
        w.writeheader()
        w.writerows(activity_rows)

    diff_rows = []
    for salt in SALTS:
        for model in MODELS:
            f = os.path.join(RESULTS, model, salt, "diffusivity_summary.csv")
            rows = read_csv_row(f)
            if not rows:
                continue
            c_sim = c_sim_by_group.get((salt, model))
            volume_A3 = volume_by_group.get((salt, model))
            eta_mpas, eta_mpas_sem = VISCOSITY_MPAS.get(model, (None, None))
            dD_YH, dD_YH_err = yeh_hummer_correction_1e5cm2s(volume_A3, eta_mpas, eta_mpas_sem)
            eta_exp_mpas = experimental_solution_viscosity_mpas(salt, c_sim)
            dD_YH_exp, _ = yeh_hummer_correction_1e5cm2s(volume_A3, eta_exp_mpas, None)
            for r in rows:
                symbol = r["symbol"]
                d0 = D0.get(symbol)
                dc = r["D_cepstral_combined"]
                dc_err = r["D_cepstral_combined_err"]
                dm = r["D_msd_combined"]
                dm_err = r["D_msd_combined_err"]
                dc_val = float(dc) * 1e5 if dc not in ("", None) else None
                dc_err_val = float(dc_err) * 1e5 if dc_err not in ("", None) else None
                dm_val = float(dm) * 1e5 if dm not in ("", None) else None
                dm_err_val = float(dm_err) * 1e5 if dm_err not in ("", None) else None
                dc_yh_val = dc_val + dD_YH if (dc_val is not None and dD_YH is not None) else None
                dm_yh_val = dm_val + dD_YH if (dm_val is not None and dD_YH is not None) else None
                dm_yh_err_val = (math.sqrt(dm_err_val**2 + dD_YH_err**2)
                                  if (dm_err_val is not None and dD_YH_err is not None) else None)
                # experimental-solution-viscosity-corrected MSD/cepstral: the
                # correction itself has no propagated SEM (Jones-Dole is a
                # deterministic estimate here, not a measured value with its
                # own error bar -- see experimental_solution_viscosity_mpas
                # docstring/module comment), so the reported error is just
                # D_msd/D_cepstral's own combined-replica error, unchanged.
                dm_yh_exp_val = dm_val + dD_YH_exp if (dm_val is not None and dD_YH_exp is not None) else None
                dc_yh_exp_val = dc_val + dD_YH_exp if (dc_val is not None and dD_YH_exp is not None) else None
                diff_rows.append({
                    "salt": SALT_LABEL[salt],
                    "model": MODEL_LABEL[model],
                    "species": r["species"],
                    "symbol": symbol,
                    "D_cepstral": dc_val,
                    "D_cepstral_err": dc_err_val,
                    "D_msd": dm_val,
                    "D_msd_err": dm_err_val,
                    "D0_exp": d0,
                    "D_exp_conc": d_exp_conc(salt, symbol, c_sim),
                    "n_replicas_cepstral": r["n_replicas_used_cepstral"],
                    "L_box_A": volume_A3 ** (1.0 / 3.0) if volume_A3 is not None else None,
                    "eta_mpas": eta_mpas,
                    "eta_mpas_sem": eta_mpas_sem,
                    "D_YH_correction": dD_YH,
                    "D_YH_correction_err": dD_YH_err,
                    "D_cepstral_YH": dc_yh_val,
                    "D_msd_YH": dm_yh_val,
                    "D_msd_YH_err": dm_yh_err_val,
                    "eta_exp_mpas": eta_exp_mpas,
                    "D_YH_correction_expvisc": dD_YH_exp,
                    "D_cepstral_YH_expvisc": dc_yh_exp_val,
                    "D_msd_YH_expvisc": dm_yh_exp_val,
                    "D_msd_YH_expvisc_err": dm_err_val,
                })

    with open(os.path.join(OUT, "comparison_diffusivity.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(diff_rows[0].keys()))
        w.writeheader()
        w.writerows(diff_rows)

    print(f"wrote {len(activity_rows)} activity rows, {len(diff_rows)} diffusivity rows")


if __name__ == "__main__":
    main()
