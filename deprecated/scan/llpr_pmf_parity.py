"""
Shared code for plot-llpr-parity-{wmax,wmin,df}.py: parity of the first-shell PMF observables

    w_max   W(r_max)                  PMF at the first RDF peak            (k_B T)
    w_min   W(r_min)                  PMF at the first minimum (barrier top) (k_B T)
    dF      W(r_min) - W(r_max)       barrier = ln(g_max / g_min)           (k_B T)

    x = std_ddof1(O over the committee members) of the model chosen by --sigma-from, read at the
        fixed bins of that model's baseline (for dF the std of the member differences, i.e. with
        the covariance of the two PMF points)
    y = |O(PET-SOL) - O(PET-MAD)|, each from its own baseline g0 (rdf_cov_reweight_F.py, g0)

W is already a log, so both axes are ABSOLUTE in k_B T (a W difference is the relative g error,
and W(r_max) is ~0 or negative, so dividing by the PET-MAD value would be meaningless). Dashed
y = x and the 1/2/3 sigma lines as in the other parity plots. Ions with g = 0 at either bin in
the baseline or in any member (e.g. Be, Mg: W(r_min) infinite) are left off, never set to zero.
Style/legend reused from plot-llpr-uncertainty-parity.py (make_scatter).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import llpr_pmf as P

pp = P.op.pp

TEX = {"w_max": r"W(r_{\max})", "w_min": r"W(r_{\min})", "dF": r"\Delta F^{\ddagger}"}
KT = r"($k_\mathrm{B}T$)"


def main(key, argv=None):
    sym = TEX[key]
    p = argparse.ArgumentParser(description=f"Parity of the PMF observable {key}.")
    p.add_argument("--dir-mad", required=True)
    p.add_argument("--dir-sol", required=True)
    p.add_argument("--label-mad", default="PET-MAD-1.5")
    p.add_argument("--label-sol", default="PET-SOL")
    p.add_argument("--suffix", default="-reweight-rdf.npz")
    p.add_argument("--sigma-from", choices=["mad", "sol"], default="mad",
                   help="whose committee gives sigma (default mad)")
    p.add_argument("--limits-from", default=None, metavar="CSV",
                   help="csv of an earlier run (e.g. the PET-MAD one): its points set the axis limits")
    p.add_argument("--outdir", required=True)
    p.add_argument("--formats", nargs="*", default=["png", "pdf"])
    p.add_argument("--label-points", action="store_true")
    a = p.parse_args(argv)
    sigma_label = a.label_sol if a.sigma_from == "sol" else a.label_mad

    dm, ds = Path(a.dir_mad), Path(a.dir_sol)
    results = []
    print(f"[{key}] {'ion':>3s} {'O_MAD':>8s} {'O_SOL':>8s} {'|dO|':>8s} {'sigma':>8s}")
    for f_mad in sorted(dm.glob(f"*{a.suffix}")):
        ion = f_mad.name[: -len(a.suffix)]
        f_sol = ds / f_mad.name
        if not f_sol.is_file():
            print(f"    [SKIP] {ion}: {f_sol} not found")
            continue
        d = {"mad": P.load(f_mad), "sol": P.load(f_sol)}
        bins = {m: P.shell_bins(d[m]) for m in d}
        if None in bins.values():
            print(f"    [SKIP] {ion}: no first peak/minimum in the baseline -> None")
            continue
        base, mem = {}, {}
        for m in d:
            base[m], mem[m] = P.observables_w(d[m], bins[m])
        s = a.sigma_from
        ok = np.isfinite([base["mad"][key], base["sol"][key]]).all() and np.isfinite(mem[s][key]).all()
        if not ok:
            print(f"    [SKIP] {ion}: g = 0 at a bin of the baseline or of a member, {key} infinite -> None")
            continue
        sig = float(np.std(mem[s][key], ddof=1))
        delta = abs(base["sol"][key] - base["mad"][key])
        results.append({"ion": ion, "category": pp.CATEGORY_OF.get(ion, "other"),
                        "mad": base["mad"][key], "sol": base["sol"][key],
                        f"delta_{key}": delta, f"sigma_{key}": sig,
                        "n_members_ok": len(mem[s][key]), "ess_low": False})
        print(f"[{key}] {ion:>3s} {base['mad'][key]:8.3f} {base['sol'][key]:8.3f} {delta:8.3f} {sig:8.3f}")
    if not results:
        print("No usable ions.")
        sys.exit(1)

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cols = ["ion", "category", "mad", "sol", f"delta_{key}", f"sigma_{key}", "n_members_ok"]
    csv = outdir / f"llpr_parity_{key}.csv"
    with open(csv, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in results:
            fh.write(",".join(str(r[c]) for c in cols) + "\n")
    print(f"-> Saved: {csv}")

    pp.PANELS = ((key, rf"$|\Delta {sym}|$ {KT}", rf"$\sigma_{{\mathrm{{LLPR}}}}({sym})$ {KT}"),)
    for loglog, name in ((False, f"llpr_parity_{key}"), (True, f"llpr_parity_{key}_loglog")):
        fig = pp.make_scatter(results, label_points=a.label_points, loglog=loglog,
                              label_mad=a.label_mad, label_sol=a.label_sol, label_sigma=sigma_label,
                              ref_pts=pp.load_ref_pts(a.limits_from, key) if a.limits_from else None)
        pp.save_fig(fig, outdir, name, a.formats)
        pp.plt.close(fig)
