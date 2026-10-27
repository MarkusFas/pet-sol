#!/usr/bin/env python3
"""
DES viscosity vs water mole fraction x_w, one figure per system, from "DES Simulated Properties.csv":
PET-SOL-S + D3 and PET-MAD-1.5-S + D3 with their viscosity uncertainty, experiment as the black dotted
line. Log viscosity axis (the viscosity spans almost three decades from pure DES to x_w = 0.9).
3.25 in wide (one ACS column), saved without cropping.
Output: viscosity_plots/<system>_viscosity_vs_xw.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotstyle as ps

CSV_FILE = HERE / "DES Simulated Properties.csv"
OUTPUT_DIR = HERE / "viscosity_plots"

SYSTEMS = {"chcl_urea": "ChCl + urea (reline)", "chcl_ethylene_glycol": "ChCl + ethylene glycol (ethaline)"}
# CSV model substring -> shared plotstyle entry (both runs use D3)
MODELS = {"pet_sol": "pet-sol-d3", "pet-mad": "pet-mad-d3"}


def model_key(name):
    name = str(name).strip('" ').lower()
    return next((key for key in MODELS if key in name), None)


@ps.acs
def plot(sdf, title, out):
    fig, ax = plt.subplots(figsize=(ps.FSIZE_SINGLE[0], 2.5), layout="constrained")
    exp = sdf.groupby("Xw", as_index=False)["Experimental (mPa*s)"].mean().sort_values("Xw")
    ax.plot(exp["Xw"], exp["Experimental (mPa*s)"], marker="o", markersize=3.5, **ps.EXPERIMENT, zorder=4)
    for key, mid in MODELS.items():
        mdf = sdf[sdf["model_key"] == key].sort_values("Xw")
        if mdf.empty:
            continue
        st = ps.MODEL_STYLE[mid]
        ax.errorbar(mdf["Xw"], mdf["Viscosity (mPa*s)"], yerr=mdf["Viscosity Uncertainty (mPa*s)"],
                    marker=st["marker"], markersize=4, linewidth=1.2, capsize=2, elinewidth=0.8,
                    color=st["color"], label=st["label"], zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(-0.03, 0.93)
    ax.set_xlabel(r"$x_\mathrm{w}$")
    ax.set_ylabel(r"Viscosity (mPa$\cdot$s)")
    ax.text(0.97, 0.97, title, transform=ax.transAxes, ha="right", va="top", fontsize=7)
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    ps.save(fig, out, tight=False)


def main():
    df = pd.read_csv(CSV_FILE)
    df["model_key"] = df["Model"].map(model_key)
    for system, title in SYSTEMS.items():
        sdf = df[df["System"] == system]
        if sdf.empty:
            print(f"[skip] no rows for {system}")
            continue
        plot(sdf, title, OUTPUT_DIR / f"{system}_viscosity_vs_xw")


if __name__ == "__main__":
    main()
