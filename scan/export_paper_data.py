#!/usr/bin/env python3
"""
Export the scan data behind the paper figure (scan/paper-data/).

Baseline g(r) is the LLPR baseline g0 of the simpleF files (llpr-result/simpleF/<model>/<Ion>-reweight-rdf.npz),
so curves, dF and the committee uncertainties all refer to the same RDF.

    <model>/<Ion>.npz   r (nb,; grid differs per model, half the box length / 200), g (nb,) baseline, g_members (M, nb) LLPR members, counts (nb,) baseline pair
                        counts, g_sampling_se (nb,) = g_std / sqrt(n_blocks) of result/<model>/<Ion>/<Ion>O.csv,
                        metadata model, ion, category, n_blocks, reweighting_method, beta,
                        paper-table scalars (nan where undefined):
                          r_max, r_min         first peak of g (= argmin F; three-bin parabolic vertex) / first minimum after it (bin centre, A)
                          r_max_sigma_committee, r_min_sigma_committee   std over the LLPR members of their own peak / minimum
                          dF, dF_sigma_committee, dF_sigma_sampling      W(r_min) - W(r_max) (k_B T)
                          mrt_ps, mrt_sigma_ps, mrt_cutoff_A             first-shell MRT <tau> = int C(t) dt, its shell cutoff
                          mrt_tau_1e_ps, mrt_tau_1e_sigma_ps             tau at C(t) = 1/e, for comparison
                          cn, cn_sigma_committee, cn_sigma_sampling      first-shell coordination number (to r_min)
                          cn_mrt_shell, cn_mrt_shell_sigma_committee,     the same, integrated to mrt_cutoff_A
                          cn_mrt_shell_sigma_sampling                     (the MRT shell)
    scan_summary.csv    diagnostics, one row per model x ion: model, ion, category, r_argminF, r_min, dF,
                        sigma_dF_committee, sigma_dF_sampling, mrt_ps, sigma_mrt_ps, ln_mrt, mrt_cutoff_A,
                        cn, cn_sigma_committee, cn_sigma_sampling, cn_mrt_shell, mrt_tau_1e_ps

Ions without an LLPR (simpleF) file fall back to the scan.py RDF: g_members has shape (0, nb), counts are nan,
and sigma_dF_committee is nan. The PMF W = -ln g is not stored; paper_data.load() derives W, W_members and W_sampling_se from the npz.
dF = W(r_min) - W(r_max) = ln(g_max / g_min) at the first peak / first minimum of g0 (rdf_shell, mode gmin);
its committee sigma is read at those fixed bins (as plot-mrt-dF.py). r_argminF = r_max.
MRT: mrt_imm of result-mrt-5ns/<model>/<Ion>/<Ion>_mrt_summary.csv (run-mrt-5ns.sh: first 5 ns of every
trajectory, log-spaced lag grid): the mean residence time <tau> = int C(t) dt of the IMM C(t) = n(t)/<n_first>
(t* = 2 ps); sigma = SEM over 5 contiguous 1 ns blocks. tau at C(t) = 1/e (Agnew et al., JPCB 2025) is kept
as mrt_tau_1e_ps. mrt_cutoff_A = cutoff_A of that summary
(inflection point after the first RDF peak, mrt-scan-inflection.py).
CN = 4 pi rho_O int_0^rc g r^2 dr with rc = r_min (first minimum: the conventional first-shell CN);
cn_mrt_shell uses rc = mrt_cutoff_A instead (the MRT shell, as make_shell_summary_table.py; the inflection
point lies on the falling flank of the peak, so this is only part of the shell). rho_O from
result/<model>/<Ion>/system_info.txt. g is a histogram, so N is
accumulated bin by bin and interpolated at rc between bin edges. sigma_committee: std (ddof=1) over the LLPR
members (bins with < CN_MIN_COUNTS baseline pairs held at g0); sigma_sampling: std over the scan.py block RDFs <Ion>O_block*.csv / sqrt(n_blocks).
"""
import argparse
import os
import csv
from pathlib import Path

import numpy as np

import llpr_pmf as lp
from rdf_shell import first_shell_points

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotstyle as ps

HERE = Path(__file__).resolve().parent
# LLPR reweighting results live next to the scan trajectories, outside the repo (since 2026-11-30)
LLPR_RESULT = Path(os.environ.get("PETSOL_SCAN_RUNS", "/home/fasching/PET-SOL/scan")) / "llpr-result"
MRT_DIR = "result-mrt-5ns"     # run-mrt-5ns.sh: first 5 ns, log lag grid, 5-block SEM

# model id (plotstyle) -> (simpleF folder, scan.py RDF folder, MRT folder). Ions without a simpleF file
# (e.g. PET-SOL-S + D3 while its LLPR run, run-llpr-sol-d3.sh, is incomplete) fall back to the scan.py RDF:
# g_members is then empty (0, nb) and counts are nan
MODELS = {
    "pet-mad": ("PET-MAD-40nn", "PET-MAD-40nn-nostress", "PET-MAD-40nn-nostress"),
    "pet-sol": ("PET-SOL-S-nostress", "PET-SOL-S-nostress", "PET-SOL-S-nostress"),
    "pet-sol-d3": ("PET-SOL-S-D3-nostress", "PET-SOL-S-D3-nostress", "PET-SOL-S-D3-nostress"),
}


def mrt(mrt_dir, ion):
    """dict(mrt, sigma, tau_1e, tau_1e_sigma, cutoff) in ps / A from <Ion>_mrt_summary.csv:
    mrt = mrt_imm (integral of C(t), the paper convention), tau_1e = time at C(t) = 1/e, sigmas = 5-block SEMs. Values nan if missing or the
    status is not ok; cutoff nan only if there is no summary."""
    out = dict(mrt=np.nan, sigma=np.nan, tau_1e=np.nan, tau_1e_sigma=np.nan, cutoff=np.nan)
    f = mrt_dir / ion / f"{ion}_mrt_summary.csv"
    if not f.is_file():
        return out
    with open(f, newline="") as fh:
        row = next(csv.DictReader(fh))
    num = lambda k: float(row[k]) if row.get(k, "") not in ("", None) else np.nan
    out["cutoff"] = num("cutoff_A")
    if row["status"].startswith("ok"):
        out.update(mrt=num("mrt_imm"), sigma=num("mrt_imm_sem"), tau_1e=num("tau_1e"),
                   tau_1e_sigma=num("tau_1e_sem"))
    return out


def rho_O(rdf_dir, ion):
    with open(rdf_dir / ion / "system_info.txt") as fh:
        return next(float(v) for k, _, v in (line.partition("=") for line in fh) if k.strip() == "rho_O")


def coordination_number(r, g, rho, rc):
    """4 pi rho int_0^rc g r^2 dr for g (..., nb) on bin centres r; nan if rc is nan."""
    if not np.isfinite(rc):
        return np.full(np.shape(g)[:-1], np.nan)
    dr = r[1] - r[0]
    n_edges = np.concatenate([np.zeros(np.shape(g)[:-1] + (1,)),
                              np.cumsum(4 * np.pi * rho * g * r ** 2 * dr, axis=-1)], axis=-1)
    edges = np.concatenate([r - dr / 2, [r[-1] + dr / 2]])
    k = np.searchsorted(edges, rc) - 1                     # rc lies in bin k
    frac = (rc - edges[k]) / dr
    return n_edges[..., k] + frac * (n_edges[..., k + 1] - n_edges[..., k])


CN_MIN_COUNTS = 10   # bins with fewer baseline pairs keep the baseline g for every member (a 1-count bin can
                     # reweight to g ~ 1e4 under cumulant1, e.g. Be, which would dominate the CN spread)


def cn_stats(d, G, rdf_dir, ion, rc):
    """(cn of g0, committee sigma, sampling sigma)."""
    rho = rho_O(rdf_dir, ion)
    cn = float(coordination_number(d["r"], d["g0"], rho, rc))
    G = np.where((d["counts"] >= CN_MIN_COUNTS)[:, None], G, d["g0"][:, None])
    s_com = float(np.std(coordination_number(d["r"], G.T, rho, rc), ddof=1)) if G.shape[1] > 1 else np.nan
    blocks = sorted((rdf_dir / ion).glob(f"{ion}O_block*.csv"))
    if len(blocks) > 1:
        cns = [coordination_number(*np.loadtxt(b, delimiter=",", skiprows=1).T, rho, rc) for b in blocks]
        s_smp = float(np.std(cns, ddof=1) / np.sqrt(len(cns)))
    else:
        s_smp = np.nan
    return cn, s_com, s_smp


def shell(d, G, se_g, args):
    """(r_max, r_min, dF, sigma_dF committee, sigma_dF sampling, sigma_r_max committee, sigma_r_min committee)
    from g0; nan where undefined. r_max is refined by the three-bin parabola, r_min is a bin centre
    (no shell, or g_min = 0 -> dF infinite). Sampling: first-order sqrt((SE_max/g_max)^2 + (SE_min/g_min)^2)."""
    r = d["r"]
    p = first_shell_points(r, d["g0"], mode="gmin", r_min=args.r_min,
                           min_height=args.min_height, prominence=args.prominence)
    if p is None:
        return (np.nan,) * 7
    i, j = int(np.argmin(np.abs(r - p["r_max"]))), int(np.argmin(np.abs(r - p["r_den"])))
    r_max = vertex(r, d["g0"], i)
    s_rmax = s_rmin = np.nan
    if G.shape[1] > 1:      # each member's own peak (vertex) / minimum (bin centre) within +-POS_WINDOW bins
        a, b = window(r, i), window(r, j)
        s_rmax = float(np.std([vertex(r, g, a[np.argmax(g[a])]) for g in G.T], ddof=1))
        if p["g_den"] > 0:  # g_min = 0: the minimum is a flat zero region without a position
            s_rmin = float(np.std([r[b[np.argmin(g[b])]] for g in G.T], ddof=1))
    if p["g_den"] <= 0:
        return r_max, p["r_den"], np.nan, np.nan, np.nan, s_rmax, s_rmin
    dF = float(np.log(p["g_max"] / p["g_den"]))
    sig = (float(np.std(np.log(G[i]) - np.log(G[j]), ddof=1))
           if G.shape[1] > 1 and (G[i] > 0).all() and (G[j] > 0).all() else np.nan)
    smp = float(np.hypot(se_g[i] / d["g0"][i], se_g[j] / d["g0"][j])) if se_g is not None else np.nan
    return r_max, p["r_den"], dF, sig, smp, s_rmax, s_rmin


POS_WINDOW = 3   # bins searched around the baseline extremum for each member's own extremum


def window(r, k):
    return np.arange(max(k - POS_WINDOW, 1), min(k + POS_WINDOW + 1, len(r) - 1))


def vertex(r, g, k):
    """Peak position refined by the parabola through bins k-1, k, k+1."""
    den = g[k - 1] - 2 * g[k] + g[k + 1]
    return float(r[k] + 0.5 * (g[k - 1] - g[k + 1]) / den * (r[1] - r[0])) if den < 0 else float(r[k])


def systems(llpr, rdf, suffix):
    """Yield (ion, dict(r, g0, g_ens (nb, M), counts), metadata) per ion: from the simpleF file if it exists,
    else from the scan.py RDF (no members, counts unknown). Ions: union of both sources."""
    simple = LLPR_RESULT / "simpleF" / llpr
    have = {f.name.removesuffix(suffix): f for f in simple.glob(f"*{suffix}")} if simple.is_dir() else {}
    rdf_dirs = {p.name: p for p in (HERE / "result" / rdf).iterdir() if (p / f"{p.name}O.csv").is_file()}
    for ion in sorted(set(have) | set(rdf_dirs)):
        if ion in have:
            z = np.load(have[ion])
            yield (ion, dict(r=z["r"], g0=z["g0"], g_ens=z["g_ens"], counts=z["counts"]),
                   dict(reweighting_method=z["reweighting_method"], beta=z["beta"]))
        else:
            a = np.loadtxt(rdf_dirs[ion] / f"{ion}O.csv", delimiter=",", skiprows=1)
            yield (ion, dict(r=a[:, 0], g0=a[:, 1], g_ens=np.empty((len(a), 0)), counts=np.full(len(a), np.nan)),
                   dict(reweighting_method="none", beta=np.nan))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=str(HERE / "paper-data"))
    ap.add_argument("--mrt-dir", default=MRT_DIR,
                    help="MRT results (relative to scan/), e.g. result-mrt-5ns-cdf for the n(r)-inflection shell")
    ap.add_argument("--suffix", default="-reweight-rdf.npz")
    ap.add_argument("--r-min", type=float, default=1.0)
    ap.add_argument("--min-height", type=float, default=1.05)
    ap.add_argument("--prominence", type=float, default=0.05)
    args = ap.parse_args()
    out = Path(args.outdir)

    rows = []
    for model, (llpr, rdf, mrt_name) in MODELS.items():
        for ion, d, meta in systems(llpr, rdf, args.suffix):
            G = d["g_ens"]                                        # (nbins, members)
            rdf_dir = HERE / "result" / rdf
            se_g = lp.load_sampling_se(rdf_dir, ion, d["r"])
            n_blocks = len(list((rdf_dir / ion).glob(f"{ion}O_block*.csv")))
            r_max, r_min, dF, sdF, sdF_smp, s_rmax, s_rmin = shell(d, G, se_g, args)
            mr = mrt(HERE / args.mrt_dir / mrt_name, ion)
            tau, stau, rc = mr["mrt"], mr["sigma"], mr["cutoff"]
            cn, scn, scn_smp = cn_stats(d, G, rdf_dir, ion, r_min)
            cn_m, scn_m, scn_m_smp = cn_stats(d, G, rdf_dir, ion, rc)

            (out / model).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out / model / f"{ion}.npz", r=d["r"], g=d["g0"], g_members=G.T, counts=d["counts"],
                g_sampling_se=np.full_like(d["r"], np.nan) if se_g is None else se_g,
                model=model, ion=ion, category=ps.category(ion), n_blocks=n_blocks, **meta,
                r_max=r_max, r_min=r_min, r_max_sigma_committee=s_rmax, r_min_sigma_committee=s_rmin, dF=dF, dF_sigma_committee=sdF, dF_sigma_sampling=sdF_smp,
                mrt_ps=tau, mrt_sigma_ps=stau, mrt_cutoff_A=rc,
                mrt_tau_1e_ps=mr["tau_1e"], mrt_tau_1e_sigma_ps=mr["tau_1e_sigma"],
                cn=cn, cn_sigma_committee=scn, cn_sigma_sampling=scn_smp,
                cn_mrt_shell=cn_m, cn_mrt_shell_sigma_committee=scn_m, cn_mrt_shell_sigma_sampling=scn_m_smp)

            rows.append(dict(model=model, ion=ion, category=ps.category(ion), r_argminF=r_max, r_min=r_min,
                             dF=dF, sigma_dF_committee=sdF, sigma_dF_sampling=sdF_smp, mrt_ps=tau, sigma_mrt_ps=stau,
                             ln_mrt=np.log(tau) if tau > 0 else np.nan, mrt_cutoff_A=rc,
                             cn=cn, cn_sigma_committee=scn, cn_sigma_sampling=scn_smp, cn_mrt_shell=cn_m,
                             mrt_tau_1e_ps=mr["tau_1e"]))
            print(f"  {model:10s} {ion:>3s}  r_max={r_max:.3f}  dF={dF:.3f} +- {sdF:.3f}  MRT={tau:.2f} ps"
                  f"  CN={cn:.2f} +- {scn:.2f} (smp {scn_smp:.3f})  rc={rc:.3f} CN_mrt={cn_m:.2f}")

    with open(out / "scan_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"wrote {out}/<model>/<Ion>.npz and scan_summary.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
