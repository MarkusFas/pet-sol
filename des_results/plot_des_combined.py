#!/usr/bin/env python3
"""
DES density and viscosity vs water mole fraction x_w, from "DES Simulated Properties.csv" (MLIP runs at 330 K):
column (a) ethaline (ChCl + ethylene glycol), column (b) reline (ChCl + urea); in each column density on top
and viscosity (log axis) below, sharing x_w. Colour = model (PET-SOL-S + D3, PET-MAD-1.5-S + D3), black dotted
= experiment, grey = classical GAFF with scaled charges (Celebi, Vlugt, Moultos, J. Phys. Chem. B 2019,
SI Tables S12-S19, parsed into literature/celebi2019_gaff_aqueous_des.csv), open grey square = OPLS-DES for
the neat DES (Doherty & Acevedo, J. Phys. Chem. B 2018, Tables 2-3; literature/doherty2018_oplsdes.csv).

Two reference-temperature variants (the MLIP runs are at 330 K in both):
    des_density_viscosity_298K  experiment at 298 K (the values of the CSV); GAFF at 303.15 K, its lowest T
    des_density_viscosity_333K  experiment (Yadav et al., via the Celebi SI) and GAFF both at 333.15 K;
                                no experimental ethaline viscosity is tabulated there
7.0 in wide (ACS textwidth), each column roughly square, saved without cropping.
Output: paper-figures/des_density_viscosity_{298K,333K}.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotstyle as ps

CSV_FILE = HERE / "DES Simulated Properties.csv"
GAFF_FILE = HERE / "literature" / "celebi2019_gaff_aqueous_des.csv"
OPLS_FILE = HERE / "literature" / "doherty2018_oplsdes.csv"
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
VARIANTS = {  # name: (GAFF temperature, OPLS-DES temperature, experiment source, experiment label)
    "298K": (303.15, 298.15, "csv", "Experiment, 298 K"),
    "333K": (333.15, 333.15, "literature", "Experiment, 333 K"),
}
GAFF = dict(color="0.45", marker="D", ms=3.2, lw=1.0)
OPLS = dict(color="0.2", marker="s", ms=4.5, mfc="w", mew=1.0, ls="none")
OPLS_COL = {"density": "density_oplsdes_g_cm3", "viscosity": "viscosity_oplsdes_mPa_s"}


def model_key(name):
    name = str(name).strip('" ').lower()
    return next((key for key in MODELS if key in name), None)


def draw(ax, sdf, gdf, odf, prop, exp_source):
    """Plot experiment, GAFF and both MLIPs for one property; return all plotted values (for the limits)."""
    col, err, exp_csv, gcol, gerr, gexp, label = PROPS[prop]
    if exp_source == "csv":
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
    o = odf[OPLS_COL[prop]].dropna()
    if len(o):
        ax.plot(odf.loc[o.index, "x_w"], o, zorder=5, **OPLS)
        vals.append(o)
    for key, mid in MODELS.items():
        mdf = sdf[sdf["model_key"] == key].sort_values("Xw")
        st = ps.MODEL_STYLE[mid]
        ax.errorbar(mdf["Xw"], mdf[col], yerr=mdf[err], color=st["color"], lw=1.1, marker=st["marker"], ms=4,
                    capsize=1.8, elinewidth=0.7, zorder=3)
        vals += [mdf[col] - mdf[err], mdf[col] + mdf[err]]
    ax.set_ylabel(label)
    return pd.concat(vals)


@ps.acs
def make(df, gaff, opls, variant):
    T_gaff, T_opls, exp_source, exp_label = VARIANTS[variant]
    fig, axes = plt.subplots(2, 2, figsize=(ps.WIDTH_DOUBLE, 3.9), sharex="col", layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.02, wspace=0.12, hspace=0.0)
    for j, ((system, title), letter) in enumerate(zip(SYSTEMS.items(), "ab")):
        sdf = df[df["System"] == system]
        gdf = gaff[(gaff["system"] == system) & (gaff["T_K"] == T_gaff) & (gaff["x_w"] <= 0.93)].sort_values("x_w")
        odf = opls[(opls["system"] == system) & (opls["T_K"] == T_opls)]
        ax_d, ax_v = axes[0, j], axes[1, j]
        d = draw(ax_d, sdf, gdf, odf, "density", exp_source)
        v = draw(ax_v, sdf, gdf, odf, "viscosity", exp_source)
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
                Line2D([], [], label=f"OPLS-DES, {T_opls:.0f} K (Doherty et al.)", **OPLS),
                Line2D([], [], marker="o", ms=3.5, **{**ps.EXPERIMENT, "label": exp_label})]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7,
               handlelength=2.2, columnspacing=1.2)
    ps.save(fig, OUT / f"des_density_viscosity_{variant}", tight=False)


def main():
    df = pd.read_csv(CSV_FILE)
    df["model_key"] = df["Model"].map(model_key)
    gaff = pd.read_csv(GAFF_FILE)
    opls = pd.read_csv(OPLS_FILE, comment="#")
    for variant in VARIANTS:
        make(df, gaff, opls, variant)


if __name__ == "__main__":
    main()
