#!/usr/bin/env python3
"""
Ethaline (ChCl:EG 1:2) + water: density and viscosity vs water mole fraction x_w, MLIPs at 330 K
("DES Simulated Properties.csv") compared with experiment at the same temperature, 330 K.

Experiment at 330 K:
  density, all x_w  Yadav et al., Thermochim. Acta 2015 (doi 10.1016/j.tca.2014.11.028), as tabulated in the Celebi
                    et al. 2019 SI (../literature/celebi2019_gaff_aqueous_des.csv, x_w with the DES as 3 molecules),
                    linear in T between 313.15 and 333.15 K
  density, viscosity  Lapena et al., Fluid Phase Equilib. 2019 (doi 10.1016/j.fluid.2019.03.018), Table 2:
                    neat ethaline and ChCl:EG:water 1:1.98:0.95 (x_w = 0.95/3.93 = 0.242), measured at 328.15 and
                    330.65 K, interpolated to 330 K (density linear, viscosity linear in ln eta); U(eta) = 1 %
No measured viscosities at 330 K were found for higher water contents.
Also shown, faint: experiment at 298 K from the CSV (as in the paper figure), for reference.
7.0 in wide, saved uncropped. Output: ethaline_density_viscosity_330K.{png,pdf}, ethaline_exp_330K.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import plotstyle as ps

T = 330.0
MODELS = {"pet_sol": "pet-sol-d3", "pet-mad": "pet-mad-d3"}
# Lapena et al. 2019, Table 2: T/K -> (rho/(kg m-3), eta/(mPa s))
LAPENA = {0.0: {328.15: (1098.93, 14.25), 330.65: (1097.53, 13.30)},
          0.95 / 3.93: {328.15: (1095.16, 10.30), 330.65: (1093.76, 9.627)}}


def lapena():
    rows = []
    for xw, d in LAPENA.items():
        (t0, (r0, e0)), (t1, (r1, e1)) = sorted(d.items())
        f = (T - t0) / (t1 - t0)
        rows.append(dict(source="Lapena 2019", x_w=xw, density=(r0 + f * (r1 - r0)) / 1000,
                         viscosity=float(np.exp(np.log(e0) + f * (np.log(e1) - np.log(e0))))))
    return pd.DataFrame(rows)


def yadav():
    g = pd.read_csv(HERE.parent / "literature" / "celebi2019_gaff_aqueous_des.csv")
    g = g[g["system"] == "chcl_ethylene_glycol"].pivot(index="x_w", columns="T_K", values="density_exp_g_cm3")
    f = (T - 313.15) / (333.15 - 313.15)
    return pd.DataFrame(dict(source="Yadav 2015", x_w=g.index, density=(g[313.15] + f * (g[333.15] - g[313.15])).values,
                             viscosity=np.nan))


@ps.acs
def main():
    sim = pd.read_csv(HERE.parent / "DES Simulated Properties.csv")
    sim = sim[sim["System"] == "chcl_ethylene_glycol"]
    sim["key"] = sim["Model"].map(lambda m: next(k for k in MODELS if k in m))
    exp = pd.concat([yadav(), lapena()], ignore_index=True)
    exp.to_csv(HERE / "ethaline_exp_330K.csv", index=False, float_format="%.5g")
    exp298 = sim.groupby("Xw", as_index=False)[["Experimental density (g/cm3)", "Experimental (mPa*s)"]].mean()

    fig, (ax_d, ax_v) = plt.subplots(1, 2, figsize=(ps.WIDTH_DOUBLE, 2.8), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, wspace=0.08)
    for ax, col, err, ecol, e298 in ((ax_d, "Density (g/cm3)", "Density Uncertainty SEM (g/cm3)", "density",
                                      "Experimental density (g/cm3)"),
                                     (ax_v, "Viscosity (mPa*s)", "Viscosity Uncertainty (mPa*s)", "viscosity",
                                      "Experimental (mPa*s)")):
        ax.plot(exp298["Xw"], exp298[e298], color="0.7", ls=":", lw=1.0, marker="o", ms=2.5,
                label="Experiment, 298 K", zorder=1)
        y = exp[exp["source"] == "Yadav 2015"].dropna(subset=[ecol])
        if len(y):
            ax.plot(y["x_w"], y[ecol], color="black", ls=":", lw=1.0, marker="o", ms=3.5,
                    label="Experiment, 330 K (Yadav et al.)", zorder=4)
        l = exp[exp["source"] == "Lapena 2019"]
        ax.plot(l["x_w"], l[ecol], ls="none", marker="s", ms=5, mfc="white", mec="black", mew=1.0,
                label="Experiment, 330 K (Lapeña et al.)", zorder=5)
        for key, mid in MODELS.items():
            m = sim[sim["key"] == key].drop_duplicates("Xw").sort_values("Xw")
            st = ps.MODEL_STYLE[mid]
            ax.errorbar(m["Xw"], m[col], yerr=m[err], color=st["color"], marker=st["marker"], ms=4, lw=1.1,
                        capsize=1.8, elinewidth=0.7, label=st["label"] + ", 330 K", zorder=3)
        ax.set_xlabel(r"$x_\mathrm{w}$")
        ax.set_xlim(-0.03, 0.98)
    ax_d.set_ylabel(r"Density (g cm$^{-3}$)")
    ax_v.set_ylabel(r"Viscosity (mPa$\cdot$s)")
    ax_v.set_yscale("log")
    ax_v.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax_v.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax_v.yaxis.set_minor_formatter(NullFormatter())
    for ax, letter in zip((ax_d, ax_v), "ab"):
        ax.text(-0.16, 1.0, f"({letter})", transform=ax.transAxes, ha="left", va="bottom", fontsize=11,
                fontweight="bold")
    h, lab = ax_d.get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3, frameon=False, fontsize=7, handlelength=2.2)
    ps.save(fig, HERE / "ethaline_density_viscosity_330K", tight=False)
    print(exp.to_string(index=False))


if __name__ == "__main__":
    main()
