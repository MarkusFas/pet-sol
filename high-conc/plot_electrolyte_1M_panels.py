#!/usr/bin/env python3
"""
Paper figure below tab:high-conc-summary: 1 M electrolyte observables, one row of five panels (full width,
7.0 in), x = salt (NaCl, CaCl2, CsCl), one marker per model (plotstyle.MODEL_STYLE; PET-SOL-S + D3 drawn open),
experiment as a dashed segment over each salt:
  (a) D_cation / D_water of the same simulation (removes the 330 K vs 298 K and water-mobility offset):
      D_msd_YH_expvisc as the table, replica SEMs propagated. Exp.: experimental_diffusivity_1M.csv.
  (b) Gamma = d ln a / d ln m (KBI, u2, molality scale as the table), block SEM. Exp.: Pitzer at the
      simulated molality, mean over the models.
  (c) cation-O first-peak position r_max (three-bin parabolic vertex of the pooled RDF), SEM over the 12 block
      RDFs (4 replicas x 3). Exp.: EXP_STRUCTURE (X-ray scattering / absorption).
  (d) contact-ion-pair coordination number: Cl- per cation within the first minimum of the cation-Cl RDF,
      4 pi rho_Cl int_0^rmin g r^2 dr; SEM over the 12 block RDFs at the same rmin.
  (e) water reorientation tau_mean(cation shell) / tau_mean(bulk) of C2(t), shell = first minimum of the
      cation-O RDF (results-v3-shellmin), replica means, SEM propagated; dotted line = 1. PET-MAD-1.5-S NaCl
      replica 1 excluded (plot_electrolyte_paper.EXCLUDE_REORIENTATION, autoionized H3O+/OH- pair).
structure() and EXP_STRUCTURE are shared with make_high_conc_table.py (r_max and CN columns).

Input: /home/fasching/PET-SOL/high-conc/1M/results-v3 and results-v3-shellmin (read-only).
Output: paper-figures/electrolyte_1M_panels.{png,pdf} + electrolyte_1M_panels.csv (plotted values).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_electrolyte_paper import (EXCLUDE_REORIENTATION, EXP_D_CSV, EXP_HALF, EXP_STYLE, DX, MODELS, OPEN, R,
                                    SALTS, cn_min, peak, ps, ratio, rho_O)

R_SHELLMIN = R.parent / "results-v3-shellmin"
OUT = Path(__file__).resolve().parent / "paper-figures" / "electrolyte_1M_panels"
PANELS = [  # key, y label, reference line at 1
    ("D_ratio", r"$D_\mathrm{cation}/D_\mathrm{water}$", False),
    ("Gamma", r"$\Gamma = \partial\ln a_\pm/\partial\ln m$", False),
    ("r_max", r"cation--O $r_\mathrm{max}$ (\AA)", False),
    ("CN_CIP", r"CIP: Cl$^-$ per cation", False),
    ("reor_ratio", r"$\tau_\mathrm{reor}^\mathrm{cation\,shell}/\tau_\mathrm{reor}^\mathrm{bulk}$", True),
]
# experimental cation-O distance (A) and coordination number per salt dir: (r, CN, bibkey)
EXP_STRUCTURE = {"CaCl2_1.0M": (2.46, 8, "jalilehvand_hydration_2001"),
                 "CsCl1_1.0M": (3.07, 8, "mahler_study_2012"),
                 "NaCl1_1.0M": (2.43, 6, "mahler_study_2012")}


def structure(mdir, sd, cat):
    """(r_max, SEM, CN, SEM) of the cation-O RDF: pooled RDF, SEM over the block RDFs."""
    d = R / mdir / sd
    r_exp = EXP_STRUCTURE[sd][0]
    rho = rho_O(mdir, sd)
    files = sorted(d.glob(f"{cat}O_block*_rep*.csv"))
    sem = lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
    rb = [peak(f, r_exp - 0.6, r_exp + 0.8) for f in files]
    cb = [cn_min(f, rho, r_exp) for f in files]
    return (peak(d / f"{cat}O.csv", r_exp - 0.6, r_exp + 0.8), sem(rb), cn_min(d / f"{cat}O.csv", rho, r_exp), sem(cb))


def reorientation_cation_ratio(mdir, sd):
    """tau_mean cation shell / bulk from the replica means (excluded replicas dropped), SEM over replicas."""
    t = pd.read_csv(R_SHELLMIN / mdir / sd / "reorientation" / "reorientation_per_replica.csv")
    t = t[~t.replica.isin(EXCLUDE_REORIENTATION.get((mdir, sd), set()))]
    sh, bu = (t[t.population == p].tau_mean_ps for p in ("cation_shell", "bulk"))
    sem = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    return ratio(sh.mean(), sem(sh), bu.mean(), sem(bu))


def cn_cip(mdir, sd, cat):
    """Cl- per cation to the first minimum after the contact peak of the cation-Cl RDF, block SEM."""
    d = R / mdir / sd
    rho = next(float(l.split("=")[1]) for l in open(d / "system_info.txt") if l.startswith("rho_Cl_mean"))
    r, g = np.loadtxt(d / f"{cat}Cl.csv", delimiter=",", skiprows=1)[:, :2].T
    gs = np.convolve(g, [0.25, 0.5, 0.25], mode="same")
    ip = np.argmax(np.where(r < 4.0, gs, -np.inf))           # contact peak (2.8 A Na/Ca, 3.55 A Cs)
    j = ip + 1
    while j < len(r) - 2 and not (gs[j] <= gs[j - 1] and gs[j] < gs[j + 1]):
        j += 1
    cn = lambda gg: 4 * np.pi * rho * np.sum((gg * r ** 2)[: j + 1]) * (r[1] - r[0])
    blocks = [cn(np.loadtxt(b, delimiter=",", skiprows=1)[:, 1]) for b in sorted(d.glob(f"{cat}Cl_block*_rep*.csv"))]
    return cn(g), np.std(blocks, ddof=1) / np.sqrt(len(blocks))


def collect():
    """Long table: panel, salt, model id, value, err, exp."""
    dif = pd.read_csv(R / "comparison_diffusivity.csv")
    act = pd.read_csv(R / "comparison_activity.csv")
    act = act[act.weight_type == "u2"]
    dexp = pd.read_csv(EXP_D_CSV).set_index(["salt", "species"]).D_exp
    rows = []
    for sd, slab, _, cat, *_ in SALTS:
        for mdir, mlab, mid in MODELS:
            add = lambda panel, v, e, x: rows.append(dict(panel=panel, salt=sd, model=mid, value=v, err=e, exp=x))
            d = dif[(dif.salt == slab) & (dif.model == mlab)].set_index("species")
            add("D_ratio", *ratio(d.D_msd_YH_expvisc["cation"], d.D_msd_YH_expvisc_err["cation"],
                                  d.D_msd_YH_expvisc["water"], d.D_msd_YH_expvisc_err["water"]),
                dexp[sd, "cation"] / dexp[sd, "water"])
            a = act[(act.salt == slab) & (act.model == mlab)].iloc[0]
            add("Gamma", a.gamma_md_molality_mean, a.gamma_md_molality_sem, act[act.salt == slab].gamma_exp.mean())
            rm, srm, _, _ = structure(mdir, sd, cat)
            add("r_max", rm, srm, EXP_STRUCTURE[sd][0])
            add("CN_CIP", *cn_cip(mdir, sd, cat), np.nan)
            add("reor_ratio", *reorientation_cation_ratio(mdir, sd), np.nan)
    return pd.DataFrame(rows)


@ps.acs
def make(df):
    fig, axes = plt.subplots(1, len(PANELS), figsize=(ps.WIDTH_DOUBLE, 2.0))
    for k, (ax, (key, ylabel, one)) in enumerate(zip(axes, PANELS)):
        d = df[df.panel == key]
        for i, (sd, *_rest) in enumerate(SALTS):
            exp = d[d.salt == sd].exp.iloc[0]
            if np.isfinite(exp):
                ax.plot([i - EXP_HALF, i + EXP_HALF], [exp, exp], **EXP_STYLE, zorder=1)
            for j, (_, _, mid) in enumerate(MODELS):
                row = d[(d.salt == sd) & (d.model == mid)].iloc[0]
                st = ps.MODEL_STYLE[mid]
                ax.errorbar(i + (j - 1) * DX, row.value, yerr=row.err, fmt=st["marker"], ms=4.5, color=st["color"],
                            mfc="white" if mid in OPEN else st["color"],
                            mec=st["color"] if mid in OPEN else "black", mew=0.8 if mid in OPEN else 0.4,
                            elinewidth=0.8, capsize=1.5, zorder=3)
        if one:
            ax.axhline(1.0, color="0.5", ls=":", lw=0.8, zorder=0)
        if key == "Gamma":
            ax.set_ylim(0.8, 1.45)                           # keeps the CaCl2 Pitzer line (1.39) inside
        if key == "r_max":
            ax.set_ylim(2.2, 3.3)
        if key == "reor_ratio":
            ax.set_ylim(0.8, 2.15)
        ax.set_xticks(range(len(SALTS)))
        ax.set_xticklabels([s[2] for s in SALTS], fontsize=6.5)
        ax.set_xlim(-0.6, len(SALTS) - 0.4)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_ylabel(ylabel)
        ps.panel_label(ax, "abcde"[k], x=-0.36, y=1.08)
    handles = [Line2D([], [], ls="", marker=ps.MODEL_STYLE[mid]["marker"], ms=4.5, color=ps.MODEL_STYLE[mid]["color"],
                      mfc="white" if mid in OPEN else ps.MODEL_STYLE[mid]["color"],
                      mec=ps.MODEL_STYLE[mid]["color"] if mid in OPEN else "black",
                      mew=0.8 if mid in OPEN else 0.4, label=ps.MODEL_STYLE[mid]["label"]) for _, _, mid in MODELS]
    handles.append(Line2D([], [], **EXP_STYLE, label="Experiment"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.6)
    return fig


def main():
    df = collect()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT.with_suffix(".csv"), index=False)
    print(f"  wrote {OUT.with_suffix('.csv')}")
    ps.save(make(df), OUT, tight=False)


if __name__ == "__main__":
    main()
