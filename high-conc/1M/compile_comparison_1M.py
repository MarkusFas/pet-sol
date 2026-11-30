#!/usr/bin/env python3
"""
Compile MD activity-coefficient-derivative (KB thermodynamic factor) and
self-diffusion results across the three 1.0 M salt systems (NaCl, CaCl2,
CsCl) and three MLIP model variants, and evaluate matching experimental
reference values (Pitzer-equation thermodynamic factor at the exact
simulated molality; infinite-dilution self-diffusion coefficients from
limiting ionic conductivities) for comparison.

This is the 1.0 M analog of ../compile_comparison.py (which is hardcoded to
3M/results and 3M/runs) -- duplicated rather than parameterized, matching
this repo's established convention of keeping each analysis/report script
self-contained (see scan.py's module docstring). Everything concentration-
INdependent (Pitzer params per salt, D0 infinite-dilution references, pure-
water density/viscosity per model, the Yeh-Hummer formula) is carried over
unchanged. What is NOT carried over: 3M's WANG_NACL_ION / CACL2_ION_BRACKET
/ CSCL_ION / WATER_EXP_CONC concentration-MATCHED tracer-diffusion
references -- those are specific literature values read off at ~3 mol/L
(Wang 1952/1953; Chakrabarti 1994) and are not valid to reuse for ~1 mol/L
without going back to the same papers' lower-concentration data points,
which was not done in this preliminary pass. D_exp_conc is therefore always
None here; only the infinite-dilution D0 is shown as an (explicitly
labelled) qualitative anchor, per this project's no-fabrication convention.

Run once to regenerate results/comparison_activity.csv and
results/comparison_diffusivity.csv, which the LaTeX summary page reads.
"""
import csv
import glob
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from activity_coefficients import (
    ION_MOLAR_MASS_G_PER_MOL, load_system_info, solution_density_g_per_mL,
)

RESULTS = "/home/fasching/PET-SOL/high-conc/1M/resultsnew"
RUNS = "/home/fasching/PET-SOL/high-conc/1M/runs"  # 1M runs (high-conc/runs is the old, unused matrix)
OUT = RESULTS

# --- molarity -> molality correction for Gamma (thermodynamic factor) ---
# Identical method/derivation as ../compile_comparison.py -- see that
# file's module docstring for the full derivation. Re-summarized here:
#   Gamma_m/Gamma_c = (1 - w) * rho_sim / rho_water
# under a linear rho(c) ansatz between (0, rho_water) and (c_sim, rho_sim),
# w = c*Ms/(1000*rho_sim) the solute mass fraction.
RHO_WATER_G_ML = {
    "pet_sol-s-best_nostress": 0.9893,
    "pet_sol-s-best_nostress_D3_r20": 1.1067,
    "pet-mad-1.5-s_40nn_nostress": 0.9982,   # pure-water NPT density, pet-sol/solvents table (Water, PET-MAD-S)
}


def molality_correction_factor(c_sim, rho_sim, salt_molar_mass, rho_water):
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
SALTS = ["NaCl1_1.0M", "CaCl2_1.0M", "CsCl1_1.0M", "MgCl2_1.0M"]
SALT_LABEL = {"NaCl1_1.0M": "NaCl", "CaCl2_1.0M": "CaCl$_2$", "CsCl1_1.0M": "CsCl", "MgCl2_1.0M": "MgCl$_2$"}
CATION = {"NaCl1_1.0M": "Na", "CaCl2_1.0M": "Ca", "CsCl1_1.0M": "Cs", "MgCl2_1.0M": "Mg"}
ANION_COUNT = {"NaCl1_1.0M": 1, "CaCl2_1.0M": 2, "CsCl1_1.0M": 1, "MgCl2_1.0M": 2}  # all Cl-
SALT_MOLAR_MASS = {
    salt: ION_MOLAR_MASS_G_PER_MOL[CATION[salt]] + n * ION_MOLAR_MASS_G_PER_MOL["Cl"]
    for salt, n in ANION_COUNT.items()
}
M_WATER = 18.0153  # g/mol

# --- Pitzer (1991) ion-interaction parameters, 25 C, molal scale -- same
# salts, same parameters as 3M (concentration-independent inputs to the
# model; the model itself is evaluated below at each group's own simulated
# molality, whatever that is). See ../compile_comparison.py for the source.
A_PHI = 0.392
B_PITZER = 1.2
ALPHA = 2.0
PITZER_PARAMS = {
    "NaCl1_1.0M": (1, -1, 1, 1, 0.0765, 0.2664, 0.00127),
    "CaCl2_1.0M": (2, -1, 1, 2, 0.3159, 1.614, -0.00034),
    "CsCl1_1.0M": (1, -1, 1, 1, 0.0300, 0.0558, 0.00038),
    "MgCl2_1.0M": (2, -1, 1, 2, 0.35235, 1.6815, 0.00519),   # Pitzer & Mayorga, J. Phys. Chem. 77, 2300 (1973)
}

# --- Infinite-dilution self-diffusion coefficients, 25 C, x1e-5 cm^2/s ---
# Same source as 3M (Robinson & Stokes Table 6.3 / CRC Handbook; water from
# Mills 1973). Shown as a qualitative anchor only -- see module docstring on
# why no concentration-matched (~1M) D_exp is given here.
D0 = {"Na": 1.334, "Ca": 0.792, "Cs": 2.056, "Cl": 2.032, "O": 2.299, "Mg": 0.706}  # Mg: CRC Handbook

# --- Yeh-Hummer finite-size correction for self-diffusion (Yeh & Hummer,
# J. Phys. Chem. B 108, 15873, 2004) -- identical formula/inputs as 3M; see
# ../compile_comparison.py for the full derivation and viscosity-source
# caveat (pure-SOLVENT viscosity, not this solution's own, which would be
# somewhat higher).
XI_YEH_HUMMER = 2.837297
K_B = 1.380649e-23  # J/K
T_SIM_K = 330.0  # K -- confirmed from these 1.0M runs' own lammps-restart.in
                 # (fix ... temp/csvr 330.0 330.0), same as 3M
VISCOSITY_MPAS = {   # pure-water viscosity of each model, pet-sol/solvents/cepstral_viscosity.py (2026-11-30;
                     # was 0.75+-0.07, 0.68+-0.01, 0.70+-0.05 from the hand-tuned notebook)
    "pet_sol-s-best_nostress": (0.673, 0.042),
    "pet_sol-s-best_nostress_D3_r20": (0.680, 0.025),
    "pet-mad-1.5-s_40nn_nostress": (0.698, 0.031),
}


def yeh_hummer_correction_1e5cm2s(volume_A3, eta_mpas, eta_mpas_sem):
    if volume_A3 is None or eta_mpas is None:
        return None, None
    L_m = (volume_A3 ** (1.0 / 3.0)) * 1e-10
    eta_pas = eta_mpas * 1e-3
    dD_m2s = K_B * T_SIM_K * XI_YEH_HUMMER / (6.0 * math.pi * eta_pas * L_m)
    dD_1e5cm2s = dD_m2s * 1e4 * 1e5
    dD_err = dD_1e5cm2s * (eta_mpas_sem / eta_mpas) if eta_mpas_sem is not None else None
    return dD_1e5cm2s, dD_err


# --- EXPERIMENTAL (not model-water) solution viscosity -- identical
# Jones-Dole method/sourcing/caveats as ../compile_comparison.py; see that
# file's module comment for the full derivation and citations.
ETA_WATER_330K_MPAS = 0.489
JONES_DOLE_AB = {
    "NaCl1_1.0M": (0.0062, 0.0802),
    "CsCl1_1.0M": (0.0062, -0.0511),
    "CaCl2_1.0M": (0.02, 0.284 + 2 * (-0.005)),
    "MgCl2_1.0M": (0.02, 0.385 + 2 * (-0.005)),   # B(Mg2+) = 0.385 (Jenkins & Marcus 1995); A as CaCl2 (not independently sourced)
}


def experimental_solution_viscosity_mpas(salt, c_sim):
    if c_sim is None or salt not in JONES_DOLE_AB:
        return None
    A, B = JONES_DOLE_AB[salt]
    eta_r = 1.0 + A * math.sqrt(c_sim) + B * c_sim
    return eta_r * ETA_WATER_330K_MPAS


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
    return counts


def _counts_from_trajectory(rundir, cation):
    """(n_O, n_cation) from the first frame of the run's production LAMMPS dump (needs an 'element'
    column) or, failing that, of its cleaned extxyz. All O in these boxes are water O."""
    for path in (os.path.join(rundir, "prod-correct", "positions_nvt.lammpstrj"),
                 os.path.join(rundir, "cleaned-trj.xyz")):   # cleaned-trj.xyz is a LAMMPS dump, despite its name
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            first = next(fh)
            if first.startswith("ITEM:"):
                head = [first] + [next(fh) for _ in range(8)]
                n = int(head[3])
                iel = head[8].split()[2:].index("element")
                el = [next(fh).split()[iel] for _ in range(n)]
            else:                                            # plain/extended xyz
                n = int(first); next(fh)
                el = [next(fh).split()[0] for _ in range(n)]
        return el.count("O"), el.count(cation)
    return None


def molality(salt, model):
    rep0 = glob.glob(os.path.join(RUNS, f"{salt}_{model}_0", "packmol.inp"))
    if not rep0:
        # Runs present only as trajectories (MgCl2 D3 copied back 2026-11-16 with prod-correct/ only;
        # CaCl2 PET-MAD rep0 without packmol.inp): count O and cations in the first frame instead.
        counts = _counts_from_trajectory(os.path.join(RUNS, f"{salt}_{model}_0"), CATION[salt])
        if counts is None or counts[0] == 0:
            return None
        return counts[1] / (counts[0] * M_WATER / 1000.0)
    counts = packmol_counts(rep0[0])
    if len(counts) == 3:
        n_water, n_cation, n_anion = counts
    else:
        # Hydrated-complex setups (e.g. MgCl2 2026-11: Mg(H2O)6 + Cl packed first, then free water) list
        # only [n_free_water, 1] in packmol.inp; count atoms in the packed box instead.
        xyz = os.path.join(os.path.dirname(rep0[0]), "solvated.xyz")
        if not os.path.exists(xyz):
            return None
        with open(xyz) as fh:
            el = [ln.split()[0] for ln in fh.readlines()[2:] if ln.strip()]
        n_water, n_cation = el.count("O"), el.count(CATION[salt])
    n_salt = n_cation
    kg_water = n_water * M_WATER / 1000.0
    return n_salt / kg_water


def read_csv_row(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main():
    import argparse
    global RESULTS, OUT
    ap = argparse.ArgumentParser(description="Compile 1M Gamma / D vs. experiment")
    ap.add_argument("--results", default=RESULTS, help=f"1M results dir (default {RESULTS})")
    a = ap.parse_args()
    RESULTS = OUT = str(Path(a.results).resolve())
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
            volume_A3 = volume_by_group.get((salt, model))
            c_sim = c_sim_by_group.get((salt, model))
            eta_mpas, eta_mpas_sem = VISCOSITY_MPAS.get(model, (None, None))
            dD_YH, dD_YH_err = yeh_hummer_correction_1e5cm2s(volume_A3, eta_mpas, eta_mpas_sem)
            eta_exp_mpas = experimental_solution_viscosity_mpas(salt, c_sim)
            dD_YH_exp, _ = yeh_hummer_correction_1e5cm2s(volume_A3, eta_exp_mpas, None)
            for r in rows:
                symbol = r["symbol"]
                d0 = D0.get(symbol)
                dc = r["D_cepstral_combined"]
                dc_err = r["D_cepstral_combined_err"]
                # Pooled-replica MSD (fit window from diffusivity.py, error = SEM over
                # replicas) is preferred; fall back to the legacy inverse-variance
                # combination only for result files written before it existed.
                if r.get("D_msd_pooled") not in ("", None):
                    dm, dm_err = r["D_msd_pooled"], r.get("D_msd_pooled_sem")
                else:
                    dm, dm_err = r["D_msd_combined"], r["D_msd_combined_err"]
                dm_legacy = r["D_msd_combined"]
                dm_legacy_val = float(dm_legacy) * 1e5 if dm_legacy not in ("", None) else None
                dc_val = float(dc) * 1e5 if dc not in ("", None) else None
                dc_err_val = float(dc_err) * 1e5 if dc_err not in ("", None) else None
                dm_val = float(dm) * 1e5 if dm not in ("", None) else None
                dm_err_val = float(dm_err) * 1e5 if dm_err not in ("", None) else None
                dc_yh_val = dc_val + dD_YH if (dc_val is not None and dD_YH is not None) else None
                dm_yh_val = dm_val + dD_YH if (dm_val is not None and dD_YH is not None) else None
                dm_yh_err_val = (math.sqrt(dm_err_val**2 + dD_YH_err**2)
                                  if (dm_err_val is not None and dD_YH_err is not None) else None)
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
                    "D_msd_ivw_legacy": dm_legacy_val,
                    "msd_fit_window_ps": r.get("msd_fit_window_ps"),
                    "D0_exp": d0,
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
