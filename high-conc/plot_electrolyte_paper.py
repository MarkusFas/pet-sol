#!/usr/bin/env python3
"""
Paper figure: 1 M electrolyte observables, three models vs. experiment (full width, 7.0 in).

Nine panels, x = salt (NaCl, CaCl2, CsCl), one marker per model (plotstyle.MODEL_STYLE; PET-SOL-S + D3
drawn open), experiment as a dashed segment over each salt:
  (a-c) self-diffusion D of cation / anion / water: pooled MSD (20-250 ps), Yeh-Hummer corrected with the
        model's own pure-water viscosity (as the paper table), replica and viscosity SEM. Exp.: ~1 M tracer/NMR values from experimental_diffusivity_1M.csv (shared with the table).
  (d)   Gamma = d ln a / d ln c (KBI, u2 weights, block mean +- SEM). Exp.: Pitzer at the simulated molality.
  (e)   first-shell cation-O peak position (parabolic interpolation of the max bin).
        Exp. (LAXS): Na+ 2.43, Cs+ 3.07 (Mahler & Persson 2012); Ca2+ 2.46 (Jalilehvand et al. 2001).
  (f)   cation-O coordination number to the first minimum, rho_O of the 1 M box (system_info.txt).
        Exp. (LAXS): Na+ 6, Cs+ 8 (Mahler & Persson 2012); Ca2+ 8 (Jalilehvand et al. 2001).
  (g)   water reorientation tau_mean(first shell) / tau_mean(bulk) of C2(t): replica means of
        reorientation_per_replica.csv, SEM propagated from the replica SEMs; dotted line = 1 (no experiment).
        PET-MAD-1.5-S NaCl replica 1 is excluded (EXCLUDE_REORIENTATION): it holds an autoionized H3O+/OH- pair
        from the first production frame on, which breaks the frame-0 H->O assignment (C2 does not decay).
  (h)   intermittent H-bond relaxation tau_mean(cation shell) / tau_mean(bulk) (hbond/hbond_summary.csv,
        amplitude-weighted mean of the biexponential fit), replica SEM propagated; dotted line = 1.
  (i)   water-exchange MRT around the cation (IMM, geometric lag grid, n(r)-inflection shell cutoff from
        results-v3-mrt-cdf), mean +- SEM over ion instances;
        simulation only, log axis.

Input: /home/fasching/PET-SOL/high-conc/1M/results-v3 (read-only).
Output: paper-figures/electrolyte_observables_1M.{png,pdf} + electrolyte_observables_1M.csv (plotted values).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotstyle as ps  # noqa: E402

R = Path("/home/fasching/PET-SOL/high-conc/1M/results-v3")
OUT = Path(__file__).resolve().parent / "paper-figures" / "electrolyte_observables_1M"
EXP_D_CSV = Path(__file__).resolve().parent / "experimental_diffusivity_1M.csv"
R_MRT = R.parent / "results-v3-mrt-cdf"   # MRT with the n(r)-inflection shell cutoff (1M/run-mrt-cdf.sh)

# model dir, comparison-csv label, plotstyle id
MODELS = [("pet_sol-s-best_nostress", "solvent (no D3)", "pet-sol"),
          ("pet_sol-s-best_nostress_D3_r20", "solvent + D3", "pet-sol-d3"),
          ("pet-mad-1.5-s_40nn_nostress", "base (PET-MAD)", "pet-mad")]
OPEN = set()                                 # models drawn with an open marker (none since PET-SOL-S + D3 is green)
# salt dir, comparison-csv label, x tick label, cation, LAXS r_peak, LAXS CN
SALTS = [("NaCl1_1.0M", "NaCl", "NaCl", "Na", 2.43, 6),
         ("CaCl2_1.0M", "CaCl$_2$", r"CaCl$_2$", "Ca", 2.46, 8),
         ("CsCl1_1.0M", "CsCl", "CsCl", "Cs", 3.07, 8)]
DX = 0.22                                    # model offset within a salt
EXP_HALF = 0.38                              # half width of the experiment segment
EXP_STYLE = dict(color="black", ls="--", lw=1.0)
# replicas left out of the reorientation analysis: (model dir, salt dir) -> replica ids
EXCLUDE_REORIENTATION = {("pet-mad-1.5-s_40nn_nostress", "NaCl1_1.0M"): {1},    # H3O+/OH- pair in the box
                         ("pet-mad-1.5-s_40nn_nostress", "CaCl2_1.0M"): {0}}    # same (2026-11-17: 1 H3O+ + 1 OH- in
                         # frame 0 of cleaned-trj.xyz; tau_reor of every population ~13 ps vs ~2.4 ps bulk in reps 1-3)


def peak(f, lo, hi):
    d = np.loadtxt(f, delimiter=",", skiprows=1)
    r, g = d[:, 0], d[:, 1]
    m = (r >= lo) & (r <= hi)
    i = np.where(m)[0][np.argmax(g[m])]
    y0, y1, y2 = g[i - 1], g[i], g[i + 1]
    den = y0 - 2 * y1 + y2
    return r[i] + (0.5 * (y0 - y2) / den if den else 0) * (r[1] - r[0])


def cn_min(f, rho, pk):
    d = np.loadtxt(f, delimiter=",", skiprows=1)
    r, g = d[:, 0], d[:, 1]
    gs = np.convolve(g, [0.25, 0.5, 0.25], mode="same")
    ip = np.where((r >= pk - 0.6) & (r <= pk + 0.8))[0]
    ip = ip[np.argmax(g[ip])]
    j = ip + 1
    while j < len(r) - 2 and not (gs[j] <= gs[j - 1] and gs[j] < gs[j + 1]):
        j += 1
    N = 4 * np.pi * rho * np.cumsum(g * r ** 2) * (r[1] - r[0])
    return N[j]


def rho_O(model_dir, salt_dir):
    for line in open(R / model_dir / salt_dir / "system_info.txt"):
        if line.startswith("rho_O_mean"):
            return float(line.split("=")[1])


def ratio(a, sa, b, sb):
    """a/b with the relative errors added in quadrature."""
    return a / b, a / b * np.hypot(sa / a, sb / b)


def reorientation_ratio(mdir, sd):
    """tau_mean shell/bulk from the replica means (excluded replicas dropped), SEM over replicas."""
    t = pd.read_csv(R / mdir / sd / "reorientation" / "reorientation_per_replica.csv")
    t = t[~t.replica.isin(EXCLUDE_REORIENTATION.get((mdir, sd), set()))]
    sh, bu = (t[t.population == p].tau_mean_ps for p in ("shell", "bulk"))
    sem = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    return ratio(sh.mean(), sem(sh), bu.mean(), sem(bu))


def hbond_ratio(mdir, sd):
    """intermittent HB tau_mean cation shell / bulk, replica SEMs propagated."""
    h = pd.read_csv(R / mdir / sd / "hbond" / "hbond_summary.csv")
    h = h[h["mode"] == "intermittent"].set_index("population")
    return ratio(h.loc["cation_shell", "tau_mean"], h.loc["cation_shell", "tau_mean_replica_sem"],
                 h.loc["bulk", "tau_mean"], h.loc["bulk", "tau_mean_replica_sem"])


def collect():
    """Long table: panel, salt, model id, value, err, exp."""
    dif = pd.read_csv(R / "comparison_diffusivity.csv")
    act = pd.read_csv(R / "comparison_activity.csv")
    act = act[act.weight_type == "u2"]
    dexp = pd.read_csv(EXP_D_CSV).set_index(["salt", "species"]).D_exp
    rows = []
    for sd, slab, _, cat, r_exp, cn_exp in SALTS:
        for mdir, mlab, mid in MODELS:
            add = lambda panel, v, e, x: rows.append(dict(panel=panel, salt=sd, model=mid, value=v, err=e, exp=x))
            for sp in ("cation", "anion", "water"):
                d = dif[(dif.salt == slab) & (dif.species == sp) & (dif.model == mlab)].iloc[0]
                add(f"D_{sp}", d.D_msd_YH, d.D_msd_YH_err, dexp[sd, sp])
            a = act[(act.salt == slab) & (act.model == mlab)].iloc[0]
            add("Gamma", a.gamma_md_mean, a.gamma_md_sem, act[act.salt == slab].gamma_exp.mean())
            rdf = R / mdir / sd / f"{cat}O.csv"
            add("r_peak", peak(rdf, r_exp - 0.6, r_exp + 0.8), np.nan, r_exp)
            add("CN", cn_min(rdf, rho_O(mdir, sd), r_exp), np.nan, cn_exp)
            add("tau_ratio", *reorientation_ratio(mdir, sd), np.nan)
            add("hb_ratio", *hbond_ratio(mdir, sd), np.nan)
            m = pd.read_csv(R_MRT / mdir / sd / f"mrt_{cat}_summary.csv").iloc[0]
            add("MRT", m.mrt_imm_mean, m.mrt_imm_sem, np.nan)
    return pd.DataFrame(rows)


PANELS = [  # key, y label, x ticks show ions?
    ("D_cation", r"$D_\mathrm{cation}$ ($10^{-5}$ cm$^2$/s)", False),
    ("D_anion", r"$D_\mathrm{Cl^-}$ ($10^{-5}$ cm$^2$/s)", False),
    ("D_water", r"$D_\mathrm{water}$ ($10^{-5}$ cm$^2$/s)", False),
    ("Gamma", r"$\Gamma = \partial\ln a/\partial\ln c$", False),
    ("r_peak", r"first-shell peak (\AA)", True),
    ("CN", r"coordination number", True),
    ("tau_ratio", r"$\tau_\mathrm{reor}^\mathrm{shell}/\tau_\mathrm{reor}^\mathrm{bulk}$", False),
    ("hb_ratio", r"$\tau_\mathrm{HB}^\mathrm{shell}/\tau_\mathrm{HB}^\mathrm{bulk}$", False),
    ("MRT", r"water MRT, first shell (ps)", True),
]
ION_LABEL = {"Na": r"Na$^+$", "Ca": r"Ca$^{2+}$", "Cs": r"Cs$^+$"}


@ps.acs
def make(df):
    fig, axes = plt.subplots(3, 3, figsize=(ps.WIDTH_DOUBLE, 5.6))
    for k, (ax, (key, ylabel, ions)) in enumerate(zip(axes.flat, PANELS)):
        d = df[df.panel == key]
        for i, (sd, *_rest) in enumerate(SALTS):
            exp = d[d.salt == sd].exp.iloc[0]
            if np.isfinite(exp):
                ax.plot([i - EXP_HALF, i + EXP_HALF], [exp, exp], **EXP_STYLE, zorder=1)
            for j, (_, _, mid) in enumerate(MODELS):
                row = d[(d.salt == sd) & (d.model == mid)].iloc[0]
                st = ps.MODEL_STYLE[mid]
                ax.errorbar(i + (j - 1) * DX, row.value, yerr=None if np.isnan(row.err) else row.err,
                            fmt=st["marker"], ms=4.5, color=st["color"], mfc="white" if mid in OPEN else st["color"],
                            mec=st["color"] if mid in OPEN else "black", mew=0.8 if mid in OPEN else 0.4,
                            elinewidth=0.8, capsize=1.5, zorder=3)
        if key in ("tau_ratio", "hb_ratio"):
            ax.axhline(1.0, color="0.5", ls=":", lw=0.8, zorder=0)
        if key == "MRT":
            ax.set_yscale("log")
        ax.set_xticks(range(len(SALTS)))
        ax.set_xticklabels([ION_LABEL[s[3]] if ions else s[2] for s in SALTS])
        ax.set_xlim(-0.6, len(SALTS) - 0.4)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_ylabel(ylabel)
        ps.panel_label(ax, "abcdefghi"[k], x=-0.24, y=1.10)
    handles = [Line2D([], [], ls="", marker=ps.MODEL_STYLE[mid]["marker"], ms=4.5, color=ps.MODEL_STYLE[mid]["color"],
                      mfc="white" if mid in OPEN else ps.MODEL_STYLE[mid]["color"],
                      mec=ps.MODEL_STYLE[mid]["color"] if mid in OPEN else "black",
                      mew=0.8 if mid in OPEN else 0.4, label=ps.MODEL_STYLE[mid]["label"]) for _, _, mid in MODELS]
    handles.append(Line2D([], [], **EXP_STYLE, label="Experiment"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.8, h_pad=1.4)
    return fig


def main():
    df = collect()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT.with_suffix(".csv"), index=False)
    print(f"  wrote {OUT.with_suffix('.csv')}")
    ps.save(make(df), OUT, tight=False)


if __name__ == "__main__":
    main()
