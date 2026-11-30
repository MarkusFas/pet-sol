#!/usr/bin/env python3
"""
Simulated molecular self-diffusion coefficients (self_diffusion.csv, 330 K NPT) against experiment.

Experiment: literature/self_diffusion_exp.csv (sources per value there)
  D_298K      room-temperature values (Kabylda et al. Table S19 for 10 solvents; Baba et al. 2022 PFG-NMR for
              propan-2-ol, diethyl ether and chloroform; Harris et al. 2015 for toluene; Han et al. 2014 for EMC);
              none for ethylene carbonate (solid at 298 K)
  D_330K      measured near 330 K (interpolated between points bracketing 330 K: DMSO, toluene, EC), a published fit
              covering 330 K (water: Holz 2000 Speedy-Angell; hexane; CCl4), or extrapolated (EMC, 7 K beyond its
              data). Where empty: the 298 K value scaled with Stokes-Einstein,
              D(330) = D(298.15) * (330 / 298.15) * eta_exp(298) / eta_exp(330), eta from exp330K/exp_330K.csv
              (on water this scaling gives 4.63 instead of 4.49, +3 %); diethyl ether: saturated liquid at 330 K.
Simulation (from self_diffusion.csv)
  D_PBC        raw, in the simulation box (error: block std / sqrt(5))
  D_YH_simeta  Yeh-Hummer corrected with the model's own simulated viscosity; D_YH_simeta_err = block error of
               D_PBC and the viscosity uncertainty ("Simulated Solvent Properties.csv") propagated to first order,
               sigma = hypot(D_PBC_err, (D_YH - D_PBC) sigma_eta / eta)
  D_YH_expeta  Yeh-Hummer corrected with the experimental viscosity at 330 K (none for EC, EMC)
Output: self_diffusion_vs_exp.csv and self_diffusion_parity[_298K][_loglog].{png,pdf} (3.25 in wide, uncropped);
_298K: against the room-temperature experiment D_exp_298K instead (the simulations stay at 330 K).
Parity plot: filled = D_YH_expeta, open = D_YH_simeta, joined by a thin line; error bars = D_PBC_err; in the 330 K
plots, solvent labels with * mark experimental values scaled from 298 K by T/eta. R^2 of PET-SOL-S + D3 against the
parity line y = x (log plots: in log10 space), over the solvents with both values.
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plotstyle as ps

T = 330.0
EXP_CSV = HERE / "literature" / "self_diffusion_exp.csv"
MODEL_STYLE = {   # self_diffusion.csv model id -> marker (colours/labels from plotstyle)
    "pet-sol-d3": "o",
    "pet-sol": "s",
    "pet-mad-d3": "^",
}
SHORT = {"Water": r"H$_2$O", "Methanol": "MeOH", "Ethanol": "EtOH", "Propan-2-ol": "IPA", "Acetic acid": "AcOH",
         "N,N-dimethylformamide": "DMF", "Dimethyl sulfoxide": "DMSO", "Tetrahydrofuran": "THF",
         "Diethyl ether": r"Et$_2$O", "Ethylene carbonate": "EC", "Ethyl methyl carbonate": "EMC",
         "Benzene": r"C$_6$H$_6$", "Toluene": "toluene", "Hexane": "hexane", "Chloroform": r"CHCl$_3$",
         "Tetrachloromethane": r"CCl$_4$"}
# label offset (points) from the filled PET-SOL-S + D3 marker (open marker where there is no filled one), with a
# leader line; DEFAULT_OFF below the diagonal, per-plot overrides keyed by (experimental temperature, log axes)
DEFAULT_OFF = (10, -10)
LABEL_OFF = {
    (330, False): {"Methanol": (18, -10), "Tetrahydrofuran": (12, 12), "Water": (14, 6), "Ethanol": (-14, 12),
                   "Acetic acid": (16, -6), "Dimethyl sulfoxide": (-12, 10), "Tetrachloromethane": (-14, 10),
                   "Ethylene carbonate": (-14, 6), "Propan-2-ol": (14, -4), "Chloroform": (-14, 8),
                   "Toluene": (16, -2), "Benzene": (14, -16), "Ethyl methyl carbonate": (-22, 10),
                   "Diethyl ether": (-10, 12), "Hexane": (12, -12)},
    (330, True): {"Methanol": (18, -10), "Tetrahydrofuran": (12, 12), "Water": (14, 6), "Ethanol": (-14, 12),
                   "Acetic acid": (16, -6), "Dimethyl sulfoxide": (-12, 10), "Tetrachloromethane": (-14, 10),
                   "Ethylene carbonate": (-14, 6), "Propan-2-ol": (14, -4), "Chloroform": (-14, 8),
                   "Toluene": (16, -2), "Benzene": (14, -16), "Ethyl methyl carbonate": (-22, 10),
                   "Diethyl ether": (-10, 12), "Hexane": (12, -12)},
    (298, False): {"Methanol": (-16, -2), "Tetrahydrofuran": (14, 8), "Water": (14, -12), "Ethanol": (-10, 14),
                   "Acetic acid": (14, -12), "Dimethyl sulfoxide": (14, -10), "Tetrachloromethane": (-14, 10),
                   "Propan-2-ol": (-10, -10), "Chloroform": (-16, 10), "Toluene": (14, -6), "Benzene": (14, -16),
                   "Ethyl methyl carbonate": (-14, 12), "Diethyl ether": (12, -12), "Hexane": (12, -12),
                   "N,N-dimethylformamide": (14, -12)},
    (298, True): {"Methanol": (-16, -2), "Tetrahydrofuran": (14, 8), "Water": (14, -12), "Ethanol": (-10, 14),
                   "Acetic acid": (14, -12), "Dimethyl sulfoxide": (14, -10), "Tetrachloromethane": (-14, 10),
                   "Propan-2-ol": (-10, -10), "Chloroform": (-16, 10), "Toluene": (14, -6), "Benzene": (14, -16),
                   "Ethyl methyl carbonate": (-14, 12), "Diethyl ether": (12, -12), "Hexane": (12, -12),
                   "N,N-dimethylformamide": (14, -12)},
}
LIM = {(330, False): (0.0, 9.0), (330, True): (0.5, 10.0), (298, False): (0.0, 7.0), (298, True): (0.4, 8.0)}


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


def num(s):
    return float(s) if s.strip() else math.nan


# PET-MAD-1.5-S + D3: its NPT trajectory files are concatenated restarts with 1-4 discontinuities each (bias of
# D_PBC up to 3 %), so its D comes from the cleaned NVT viscosity runs instead (self_diffusion_nvt.py ->
# self_diffusion_nvt.csv; a run without an NVT row is left out, never filled from NPT). Included in the paper table
# and the SI figures again (user 2026-11-21); EXCLUDE_MODELS can drop a model from all diffusion results.
# Since 2026-11-30 all models use the NVT viscosity runs (PET-SOL-S [+ D3]: nvt_diffusion_cscs.py on CSCS, merged into
# self_diffusion_nvt.csv), as stated in the paper; self_diffusion.csv (NPT) only supplies the row list and NPT values.
EXCLUDE_MODELS = set()
NVT_MODELS = {"pet-mad-d3", "pet-sol-d3", "pet-sol", "pet-mad"}   # pet-mad: water only, NVT run without an NPT row


def build(exclude=EXCLUDE_MODELS):
    import self_diffusion as sd
    nvt_csv = HERE / "self_diffusion_nvt.csv"
    nvt = {r["run"]: r for r in read(nvt_csv)} if nvt_csv.is_file() else {}
    exp = {r["Solvent"]: r for r in read(EXP_CSV)}
    eta = {r["Solvent"]: (num(r["viscosity_298K"]), num(r["Experimental viscosity"]))
           for r in read(HERE / "exp330K" / "exp_330K.csv")}
    seta = {(r["Solvent"], r["Model"]): (num(r["Simulated viscosity"]), num(r["Viscosity uncertainty"]))
            for r in read(HERE / "Simulated Solvent Properties.csv")}
    rows = []
    base = read(HERE / "self_diffusion.csv")
    have = {(r["solvent"], r["model"]) for r in base}
    for run, v in nvt.items():                     # NVT runs without an NPT row (PET-MAD-1.5-S water)
        if (v["solvent"], v["model"]) not in have and v.get("D_YH"):
            base.append(dict(solvent=v["solvent"], model=v["model"], run=run))
    for r in base:
        if r["model"] in exclude:
            continue
        source = "NPT"
        if r["model"] in NVT_MODELS:
            if r["run"] not in nvt:
                continue
            v = nvt[r["run"]]
            e330_eta = {x["Solvent"]: num(x["Experimental viscosity"])
                        for x in read(HERE / "exp330K" / "exp_330K.csv")}.get(r["solvent"], math.nan)
            r = {**r, "D_PBC": v["D_PBC"], "D_PBC_err": v["D_PBC_err"], "D_YH": v["D_YH"],
                 "D_YH_expeta": str(float(v["D_PBC"]) + sd.yh(float(v["L_A"]), e330_eta))}
            source = "NVT"
        s = r["solvent"]
        e = exp[s]
        d298, d330, kind, src = num(e["D_298K"]), num(e["D_330K"]), e["D_330K_kind"], e["source_330K"]
        if math.isnan(d330) and not math.isnan(d298):
            e298, e330 = eta.get(s, (math.nan, math.nan))
            d330, kind, src = d298 * (T / 298.15) * e298 / e330, "scaled", "298 K value scaled by T/eta"
        out = dict(solvent=s, model=r["model"], D_source=source, D_PBC=float(r["D_PBC"]), D_PBC_err=float(r["D_PBC_err"]),
                   D_YH_simeta=float(r["D_YH"]), D_YH_expeta=num(r["D_YH_expeta"]),
                   # first-order propagation of the model-viscosity uncertainty: dD_YH ~ 1/eta, so
                   # sigma(dD_YH) = dD_YH sigma_eta/eta, added in quadrature to the block error of D_PBC
                   D_YH_simeta_err=math.hypot(float(r["D_PBC_err"]), (float(r["D_YH"]) - float(r["D_PBC"]))
                                              * seta[(s, r["model"])][1] / seta[(s, r["model"])][0]),
                   D_exp_298K=d298, D_exp_330K=d330, exp_330K_kind=kind, exp_330K_source=src,
                   exp_298K_source=e["source_298K"])
        for k in ("D_PBC", "D_YH_simeta", "D_YH_expeta"):
            out[f"dev_{k}_pct"] = 100 * (out[k] / d330 - 1)
        rows.append(out)
    return rows


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"  wrote {path}")


def r2_parity(x, y, log=False):
    """R^2 of the parity line y = x with experiment x as reference: 1 - sum (y - x)^2 / sum (x - mean x)^2
    (log: in log10 space); over the finite pairs; returns (R^2, n)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if log:
        x, y = np.log10(x), np.log10(y)
    return 1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2), int(ok.sum())


@ps.acs
def plot(rows, stem, texp=330, log=False):
    """texp: temperature of the experimental reference (330: at the simulation temperature; 298: room temperature,
    the simulations stay at 330 K)."""
    fig, ax = plt.subplots(figsize=(ps.FSIZE_SINGLE[0], 3.0), layout="constrained")
    lim = LIM[texp, log]
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.plot(lim, lim, **{k: v for k, v in ps.PARITY.items() if k != "label"}, zorder=1)
    for model, marker in MODEL_STYLE.items():
        sub = [r for r in rows if r["model"] == model and np.isfinite(r[f"D_exp_{texp}K"])]
        color = ps.MODEL_STYLE[model]["color"]
        x = np.array([r[f"D_exp_{texp}K"] for r in sub])
        y_exp = np.array([r["D_YH_expeta"] for r in sub])
        y_sim = np.array([r["D_YH_simeta"] for r in sub])
        err = np.array([r["D_PBC_err"] for r in sub])
        has = np.isfinite(y_exp)
        ax.vlines(x[has], y_sim[has], y_exp[has], color=color, lw=0.6, zorder=2)
        ax.plot(x, y_sim, marker, ms=4, mfc="w", mec=color, mew=0.9, zorder=3)
        ax.errorbar(x[has], y_exp[has], yerr=err[has], fmt=marker, ms=5, color=color, mec="k", mew=0.4,
                    elinewidth=0.8, capsize=1.5, zorder=4, label=ps.MODEL_STYLE[model]["label"])
        if model == "pet-sol-d3":
            (r2e, ne), (r2s, ns) = r2_parity(x, y_exp, log), r2_parity(x, y_sim, log)
            note = "\n* exp. scaled from 298 K by $T/\\eta$" if texp == 330 else ""
            ax.text(0.97, 0.03, f"{ps.MODEL_STYLE[model]['label']}, $R^2$ vs. $y=x$:\n"
                    f"{r2e:.2f} (exp. $\\eta$, n = {ne}), {r2s:.2f} (model $\\eta$, n = {ns}){note}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5, linespacing=1.4)
            for r, xi, ye, ys in zip(sub, x, y_exp, y_sim):
                lab = SHORT.get(r["solvent"], r["solvent"]) + ("*" if texp == 330 and r["exp_330K_kind"] == "scaled"
                                                               else "")
                dx, dy = LABEL_OFF[texp, log].get(r["solvent"], DEFAULT_OFF)
                ax.annotate(lab, (xi, ye if np.isfinite(ye) else ys), xytext=(dx, dy), textcoords="offset points",
                            fontsize=6, ha="left" if dx > 0 else "right", va="center", color="0.25", zorder=5,
                            arrowprops=dict(arrowstyle="-", color="0.6", lw=0.4, shrinkA=1, shrinkB=3))
    handles, labels = ax.get_legend_handles_labels()
    handles += [plt.Line2D([], [], ls="", marker="o", ms=5, color="0.5", mec="k", mew=0.4),
                plt.Line2D([], [], ls="", marker="o", ms=4, mfc="w", mec="0.5", mew=0.9)]
    labels += [r"YH, exp. $\eta$", r"YH, model $\eta$"]
    ax.legend(handles, labels, loc="upper left", fontsize=6, frameon=False, handletextpad=0.3,
              borderaxespad=0.2, labelspacing=0.3)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    if log:
        ticks = [0.5, 1, 2, 5]
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_locator(plt.FixedLocator(ticks))
            a.set_major_formatter(plt.FixedFormatter([f"{t:g}" for t in ticks]))
            a.set_minor_formatter(plt.NullFormatter())
    ax.set_aspect("equal")
    ax.set_xlabel(rf"$D_\mathrm{{exp}}$ ({texp} K) / $10^{{-9}}$ m$^2$ s$^{{-1}}$")
    ax.set_ylabel(r"$D_\mathrm{sim}$ (330 K) / $10^{-9}$ m$^2$ s$^{-1}$")
    ps.save(fig, stem, tight=False)


def main():
    rows = build()
    write_csv(rows, HERE / "self_diffusion_vs_exp.csv")
    for model in MODEL_STYLE:
        sub = [r for r in rows if r["model"] == model and np.isfinite(r["D_exp_330K"])]
        mape = {k: np.nanmean([abs(r[f"dev_{k}_pct"]) for r in sub]) for k in ("D_PBC", "D_YH_simeta", "D_YH_expeta")}
        print(f"  {model:11s} n={len(sub):2d}  mean |dev| % (vs 330 K): "
              + "  ".join(f"{k} {v:.1f}" for k, v in mape.items()))
    sub = [r for r in rows if r["model"] == "pet-sol-d3"]
    for texp in (330, 298):
        for log in (False, True):
            x = [r[f"D_exp_{texp}K"] for r in sub]
            print(f"  pet-sol-d3 exp {texp} K {'log' if log else 'lin'}  R2 vs y=x (n): "
                  + "  ".join("{} {:.3f} ({})".format(k, *r2_parity(x, [r[k] for r in sub], log))
                              for k in ("D_YH_expeta", "D_YH_simeta", "D_PBC")))
            stem = "self_diffusion_parity" + ("_298K" if texp == 298 else "") + ("_loglog" if log else "")
            plot(rows, HERE / stem, texp, log)


if __name__ == "__main__":
    main()
