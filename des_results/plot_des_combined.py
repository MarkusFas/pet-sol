#!/usr/bin/env python3
"""
DES density and viscosity vs water mole fraction x_w, from "DES Simulated Properties.csv" (MLIP runs at 330 K):
column (a) ethaline (ChCl + ethylene glycol), column (b) reline (ChCl + urea); in each column density on top
and viscosity (log axis) below, sharing x_w. Colour = model (PET-SOL-S + D3, PET-MAD-1.5-S + D3), black dotted
= experiment, grey = classical GAFF with scaled charges (Celebi, Vlugt, Moultos, J. Phys. Chem. B 2019,
SI Tables S14-S19, parsed into literature/celebi2019_gaff_aqueous_des.csv; x_w converted from the tabulated water
mass fraction with the DES counted as three molecules, 1 ChCl + 2 HBD, as for the MLIP compositions), dashed
grey = OPLS-DES and CGenFF for aqueous ethaline at 298 K (Bittner et al., J. Chem. Theory Comput. 2021, Figs. 3a and
5a, digitised into literature/bittner2021_ethaline_oplsdes_cgenff.csv; 298 K variant only).

Two reference-temperature variants (the MLIP runs are at 330 K in both):
    des_density_viscosity_298K  experiment: ethaline at 298 K (the values of the CSV), reline at 303.15 K from
                                Yadav et al., J. Chem. Eng. Data 2014 (via the Celebi SI, x_w converted as above);
                                GAFF at 303.15 K, its lowest T
    des_density_viscosity_333K  experiment (Yadav et al., via the Celebi SI) and GAFF both at 333.15 K;
                                no experimental ethaline viscosity is tabulated there
    des_density_viscosity_330K  experiment at the simulation temperature, 330 K: Yadav et al. (via the Celebi SI)
                                interpolated between 313.15 and 333.15 K (density linear, viscosity linear in
                                ln eta) for reline (density, viscosity) and ethaline (density); ethaline viscosity
                                only for neat ethaline and x_w = 0.24 (Lapena et al., Fluid Phase Equilib. 2019,
                                Table 2, interpolated between 328.15 and 330.65 K; exp330K/plot_ethaline_330K.py),
                                open squares, with the 298 K ethaline viscosity of the CSV drawn faint for
                                orientation; GAFF at 333.15 K (closest tabulated temperature); no Bittner et al.
7.0 in wide (ACS textwidth), each column roughly square, saved without cropping.
Output: paper-figures/des_density_viscosity_{298K,333K}.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotstyle as ps

CSV_FILE = HERE / "DES Simulated Properties.csv"
GAFF_FILE = HERE / "literature" / "celebi2019_gaff_aqueous_des.csv"
BITTNER_FILE = HERE / "literature" / "bittner2021_ethaline_oplsdes_cgenff.csv"
OUT = HERE / "paper-figures"

SYSTEMS = {"chcl_ethylene_glycol": "Ethaline (ChCl + EG)", "chcl_urea": "Reline (ChCl + urea)"}
MODELS = {"pet_sol": "pet-sol-d3", "pet-mad": "pet-mad-d3"}      # CSV model substring -> plotstyle id
PROPS = {  # MLIP column, MLIP uncertainty, CSV experiment column, GAFF column, GAFF error, literature exp, label
    "density": ("Density (g/cm3)", "Density Uncertainty SEM (g/cm3)", "Experimental density (g/cm3)",
                "density_gaff_g_cm3", None, "density_exp_g_cm3", r"Density (g cm$^{-3}$)"),
    "viscosity": ("Viscosity (mPa*s)", "Viscosity Uncertainty (mPa*s)", "Experimental (mPa*s)",
                  "viscosity_gaff_mPa_s", "viscosity_gaff_err_mPa_s", "viscosity_exp_mPa_s",
                  r"Viscosity (mPa$\cdot$s)"),
}
VARIANTS = {  # name: (GAFF T, experiment source per system, experiment label, Bittner et al.)
    # "csv": experiment columns of CSV_FILE; "literature": Yadav et al. via the Celebi SI at the GAFF temperature
    "298K": (303.15, {"chcl_ethylene_glycol": "csv", "chcl_urea": "literature"},
             "Experiment (ethaline 298 K, reline 303 K)", True),
    "333K": (333.15, {"chcl_ethylene_glycol": "literature", "chcl_urea": "literature"},
             "Experiment, 333 K", False),
    "330K": (333.15, {"chcl_ethylene_glycol": "interp330", "chcl_urea": "interp330"},
             "Experiment, 330 K (Yadav et al.)", False),
}
T_EXP = 330.0
FAINT = dict(color="0.7", ls=":", lw=1.0, marker="o", ms=2.5)          # experiment at 298 K, for orientation
LAPENA_STYLE = dict(ls="none", marker="s", ms=4.5, mfc="white", mec="black", mew=1.0)


def exp_330K(gaff_all, system):
    """Yadav et al. (Celebi SI) interpolated to T_EXP between 313.15 and 333.15 K: density linear, viscosity
    linear in ln eta; columns x_w, density_exp_g_cm3, viscosity_exp_mPa_s (nan where not tabulated)."""
    g = gaff_all[gaff_all["system"] == system]
    lo, hi = (g[g["T_K"] == t].set_index("x_w").sort_index() for t in (313.15, 333.15))
    f = (T_EXP - 313.15) / (333.15 - 313.15)
    out = pd.DataFrame(index=lo.index)
    out["density_exp_g_cm3"] = lo["density_exp_g_cm3"] + f * (hi["density_exp_g_cm3"] - lo["density_exp_g_cm3"])
    out["viscosity_exp_mPa_s"] = np.exp(np.log(lo["viscosity_exp_mPa_s"])
                                        + f * (np.log(hi["viscosity_exp_mPa_s"]) - np.log(lo["viscosity_exp_mPa_s"])))
    return out.reset_index()
GAFF = dict(color="0.45", marker="D", ms=3.2, lw=1.0)
BITTNER = {"OPLS-DES": dict(color="0.55", marker="s", ms=3.0, lw=0.8, ls="--"),
           "CGenFF": dict(color="0.55", marker="v", ms=3.5, lw=0.8, ls="--")}
BITTNER_COL = {"density": "density_g_cm3", "viscosity": "viscosity_mPa_s"}


def model_key(name):
    name = str(name).strip('" ').lower()
    return next((key for key in MODELS if key in name), None)


def draw(ax, sdf, gdf, bdf, prop, exp_source):
    """Plot experiment, GAFF, Bittner et al. and both MLIPs for one property; return all plotted values
    (for the limits)."""
    col, err, exp_csv, gcol, gerr, gexp, label = PROPS[prop]
    if isinstance(exp_source, pd.DataFrame):                     # experiment interpolated to 330 K
        e = exp_source[exp_source["x_w"] <= 0.93]
        ex, ey = e["x_w"], e[gexp]
    elif exp_source == "csv":
        exp = sdf.groupby("Xw", as_index=False)[exp_csv].mean().sort_values("Xw")
        ex, ey = exp["Xw"], exp[exp_csv]
    else:
        ex, ey = gdf["x_w"], gdf[gexp]
    vals = [ey.dropna()]
    if ey.notna().any():
        ax.plot(ex, ey, marker="o", ms=3.5, **{**ps.EXPERIMENT, "label": None}, zorder=4)
    ax.errorbar(gdf["x_w"], gdf[gcol], yerr=None if gerr is None else gdf[gerr], capsize=1.5, elinewidth=0.6,
                zorder=2, **GAFF)
    vals.append(gdf[gcol])
    for ff, st in BITTNER.items():
        b = bdf[bdf["force_field"] == ff].dropna(subset=[BITTNER_COL[prop]])
        if len(b):
            ax.plot(b["x_w"], b[BITTNER_COL[prop]], zorder=2, **st)
            vals.append(b[BITTNER_COL[prop]])
    for key, mid in MODELS.items():
        mdf = sdf[sdf["model_key"] == key].sort_values("Xw")
        st = ps.MODEL_STYLE[mid]
        ax.errorbar(mdf["Xw"], mdf[col], yerr=mdf[err], color=st["color"], lw=1.1, marker=st["marker"], ms=4,
                    capsize=1.8, elinewidth=0.7, zorder=3)
        vals += [mdf[col] - mdf[err], mdf[col] + mdf[err]]
    ax.set_ylabel(label)
    return pd.concat(vals)


@ps.acs
def make(df, gaff, bittner, variant):
    T_gaff, exp_source, exp_label, show_bittner = VARIANTS[variant]
    fig, axes = plt.subplots(2, 2, figsize=(ps.WIDTH_DOUBLE, 3.9), sharex="col", layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.02, wspace=0.12, hspace=0.0)
    for j, ((system, title), letter) in enumerate(zip(SYSTEMS.items(), "ab")):
        sdf = df[df["System"] == system]
        gdf = gaff[(gaff["system"] == system) & (gaff["T_K"] == T_gaff) & (gaff["x_w"] <= 0.93)].sort_values("x_w")
        bdf = bittner[(bittner["system"] == system) & show_bittner]
        ax_d, ax_v = axes[0, j], axes[1, j]
        src = exp_330K(gaff, system) if exp_source[system] == "interp330" else exp_source[system]
        d = draw(ax_d, sdf, gdf, bdf, "density", src)
        v = draw(ax_v, sdf, gdf, bdf, "viscosity", src)
        if variant == "330K" and system == "chcl_ethylene_glycol":   # sparse 330 K viscosities
            lap = pd.read_csv(HERE / "exp330K" / "ethaline_exp_330K.csv").query("source == 'Lapena 2019'")
            ax_v.plot(lap["x_w"], lap["viscosity"], zorder=5, **LAPENA_STYLE)
            e298 = sdf.groupby("Xw", as_index=False)["Experimental (mPa*s)"].mean().sort_values("Xw")
            ax_v.plot(e298["Xw"], e298["Experimental (mPa*s)"], zorder=1, **FAINT)
            v = pd.concat([v, lap["viscosity"], e298["Experimental (mPa*s)"]])
        pad = 0.07 * (d.max() - d.min())                  # mpltex sets zero margins; keep the points off the frame
        ax_d.set_ylim(d.min() - pad, d.max() + 2.2 * pad)  # extra room on top for the system name
        ax_v.set_yscale("log")
        ax_v.set_ylim(v[v > 0].min() / 1.4, v.max() * 1.4)
        ax_v.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))     # plain 1, 2, 5, 10, ... labels
        ax_v.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax_v.yaxis.set_minor_formatter(NullFormatter())
        ax_v.set_xlim(-0.03, 0.93)
        ax_v.set_xlabel(r"$x_\mathrm{w}$")
        ax_d.text(0.97, 0.94, title, transform=ax_d.transAxes, ha="right", va="top", fontsize=7)
        ax_d.text(-0.2, 1.0, f"({letter})", transform=ax_d.transAxes, ha="left", va="bottom",
                  fontsize=11, fontweight="bold")
    for ax in axes.flat:
        ax.yaxis.set_label_coords(-0.14, 0.5)    # same label offset in all four panels
    handles = [Line2D([], [], color=ps.MODEL_STYLE[m]["color"], marker=ps.MODEL_STYLE[m]["marker"], ms=4,
                      label=ps.MODEL_STYLE[m]["label"] + ", 330 K") for m in MODELS.values()]
    handles += [Line2D([], [], label=f"GAFF, {T_gaff:.0f} K (Celebi et al.)", **GAFF),
                *([Line2D([], [], label=f"{ff}, 298 K (Bittner et al.)", **st) for ff, st in BITTNER.items()]
                  if show_bittner else []),
                Line2D([], [], marker="o", ms=3.5, **{**ps.EXPERIMENT, "label": exp_label})]
    if variant == "330K":
        handles += [Line2D([], [], label="Experiment, 330 K (Lapeña et al.)", **LAPENA_STYLE),
                    Line2D([], [], label="Experiment, 298 K (ethaline viscosity)", **FAINT)]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7,
               handlelength=2.2, columnspacing=1.2)
    ps.save(fig, OUT / f"des_density_viscosity_{variant}", tight=False)


def main():
    df = pd.read_csv(CSV_FILE)
    df["model_key"] = df["Model"].map(model_key)
    gaff = pd.read_csv(GAFF_FILE)
    bittner = pd.read_csv(BITTNER_FILE, comment="#")
    for variant in VARIANTS:
        make(df, gaff, bittner, variant)


if __name__ == "__main__":
    main()
