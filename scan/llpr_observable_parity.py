"""
Shared code for plot-llpr-parity-{gmax,gmin,ginfl}.py.

Scatter of relative errors for one first-shell RDF observable O in
{g_max, g_min, g(r_infl)} (detection identical to the MRT shell cutoff in
mrt-scan-inflection.py, see observables()):

    x = std_ddof1(O over the PET-MAD committee members) / O(PET-MAD)   uncertainty
    y = |O(PET-SOL) - O(PET-MAD)| / O(PET-MAD)                         difference (rdf_mean)

Both axes are divided by the PET-MAD value of O: sigma belongs to PET-MAD, and the same
denominator on both axes keeps the dashed y = x line meaning |difference| = uncertainty.

Default input is Eq. 24 (-reweight-rdf.npz); --suffix -reweight-rdf-eq22.npz
selects the exact Eq. 22 files. Ions where the uncertainty or the relative
error cannot be determined (<3 committee members with a detection, or
O(PET-MAD) <= 0, e.g. g_min = 0 for Be/Mg) are left off, never set to zero.
Style/palette is reused from plot-llpr-uncertainty-parity.py.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent


def _load(fname, modname):
    spec = importlib.util.spec_from_file_location(modname, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mrt = _load("mrt-scan-inflection.py", "mrt_infl")
pp = _load("plot-llpr-uncertainty-parity.py", "llpr_parity")

OBS = {
    "g_max":  r"g_{\max}",
    "g_min":  r"g_{\min}",
    "g_infl": r"g(r_{\mathrm{infl}})",
    "r_peak": r"r_{\max}",
}
# observables that are lengths: plotted as absolute errors in Angstrom, not divided by the PET-MAD value
ABSOLUTE = {"r_peak"}


def observables(r, g, r_min=1.0, min_height=1.05, prominence=0.05, sigma=0.08):
    """dict(g_max, g_min, g_infl, r_infl) or None.

    Peak/inflection are found on the Gaussian-smoothed g (sigma=0.08 A) exactly
    as in the MRT cutoff; g_max and g_min are read from the raw g (g_min = first
    local minimum after the peak), g_infl from the smoothed curve at r_infl.
    """
    gs = mrt._smooth_rdf(r, g, sigma)
    m = r >= r_min
    r_s, g_raw, g_sm = r[m], g[m], gs[m]
    peaks, _ = find_peaks(g_sm, height=min_height, prominence=prominence)
    if len(peaks) == 0:
        return None
    i = peaks[0]
    _, r_inf = mrt._first_inflection_after_peak(r_s, g_sm, i)
    mins, _ = find_peaks(-g_raw[i:], prominence=prominence)
    if r_inf is None or len(mins) == 0:
        return None
    j = i + mins[0]
    # first-peak position with sub-bin resolution: vertex of the parabola through the three
    # smoothed points around the peak bin (the plain argmax is quantized to the bin width)
    r_peak = float(r_s[i])
    if 0 < i < len(g_sm) - 1:
        curv = g_sm[i - 1] - 2 * g_sm[i] + g_sm[i + 1]
        if curv < 0:
            r_peak += 0.5 * (g_sm[i - 1] - g_sm[i + 1]) / curv * (r_s[i + 1] - r_s[i])
    return dict(g_max=float(g_raw[i]), g_min=float(g_raw[j]), r_infl=float(r_inf),
                g_infl=float(np.interp(r_inf, r_s, g_sm)),
                r_max=float(r_s[i]), r_min=float(r_s[j]), r_peak=r_peak)


def committee_sigma(r, members, key, min_members=3):
    vals = [o[key] for o in (observables(r, row) for row in members) if o]
    if len(vals) < min_members:
        return None, len(vals)
    return float(np.std(vals, ddof=1)), len(vals)


def fixed_bin_sigma(r, base_curve, members, key, sigma=0.08):
    """sigma(O) over the members with O read at FIXED positions taken from the baseline curve:
    g_max at the baseline's peak bin, g_min at its first-minimum bin, g_infl = smoothed g at its
    inflection radius. No member runs its own detection, so none is dropped or can pick a
    different minimum. Returns (sigma, n_members) or (None, 0) if the baseline has no first shell."""
    o = observables(r, base_curve)
    if o is None:
        return None, 0
    if key == "g_max":
        vals = members[:, int(np.argmin(np.abs(r - o["r_max"])))]
    elif key == "g_min":
        vals = members[:, int(np.argmin(np.abs(r - o["r_min"])))]
    elif key == "g_infl":
        vals = np.array([np.interp(o["r_infl"], r, mrt._smooth_rdf(r, g, sigma)) for g in members])
    else:
        raise ValueError(key)
    return float(np.std(vals, ddof=1)), len(vals)


def main(key, argv=None):
    sym = OBS[key]
    absolute = key in ABSOLUTE
    p = argparse.ArgumentParser(
        description=f"Relative-error scatter: LLPR sigma vs |PET-SOL - PET-MAD| for {key}.")
    p.add_argument("--dir-mad", default="llpr-result/PET-MAD-40nn")
    p.add_argument("--dir-sol", default="llpr-result/PET-SOL-S-nostress")
    p.add_argument("--label-mad", default="PET-MAD-1.5")
    p.add_argument("--label-sol", default="PET-SOL")
    p.add_argument("--suffix", default="-reweight-rdf.npz",
                   help="npz suffix: -reweight-rdf.npz (Eq. 24, default) or "
                        "-reweight-rdf-eq22.npz (Eq. 22)")
    p.add_argument("--sigma-from", choices=["mad", "sol"], default="mad",
                   help="whose LLPR committee gives sigma (default: mad). The "
                        "relative errors are always normalized by O(PET-MAD).")
    p.add_argument("--limits-from", default=None, metavar="CSV",
                   help="csv of an earlier run (e.g. the PET-MAD one): its points set the axis limits")
    p.add_argument("--sigma-method", choices=["members", "fixed"], default="members",
                   help="how the committee sigma is obtained: 'members' = every member's own "
                        "peak/minimum detection (old method); 'fixed' = std over the members at "
                        "the baseline's fixed bins (no member dropped or hijacked)")
    p.add_argument("--outdir", default=None,
                   help="default: llpr-result/plots-eq24/<key> (plots-eq22 for "
                        "Eq. 22; '-petsol' appended with --sigma-from sol, '-fixedbin' with "
                        "--sigma-method fixed)")
    p.add_argument("--formats", nargs="*", default=["png", "pdf"])
    p.add_argument("--min-members", type=int, default=3)
    p.add_argument("--label-points", action="store_true")
    a = p.parse_args(argv)
    if not a.suffix.startswith(("-", "_")):
        a.suffix = "-" + a.suffix
    scheme = "eq22" if "eq22" in a.suffix else "eq24"
    tag = "-petsol" if a.sigma_from == "sol" else ""
    fb = "-fixedbin" if a.sigma_method == "fixed" else ""
    outdir = Path(a.outdir or f"llpr-result/plots-{scheme}{tag}{fb}/{key}")
    sigma_label = a.label_sol if a.sigma_from == "sol" else a.label_mad

    dm, ds = Path(a.dir_mad), Path(a.dir_sol)
    for d in (dm, ds):
        if not d.is_dir():
            p.error(f"directory not found: {d}")

    results = []
    print(f"[{key}, {scheme}] {'ion':>3s} {'O_MAD':>10s} {'O_SOL':>10s} "
          f"{'|dO|/norm':>11s} {'sigma/norm':>11s} {'n_ok':>4s}")
    for f_mad in sorted(dm.glob(f"*{a.suffix}")):
        ion = f_mad.name[: -len(a.suffix)]
        f_sol = ds / f_mad.name
        if not f_sol.is_file():
            print(f"    [SKIP] {ion}: {f_sol} not found")
            continue
        nm, ns = np.load(f_mad), np.load(f_sol)
        om, os_ = observables(nm["r"], nm["rdf_mean"]), observables(ns["r"], ns["rdf_mean"])
        if om is None or os_ is None:
            print(f"    [SKIP] {ion}: no first peak/inflection/minimum in rdf_mean "
                  f"({'PET-MAD' if om is None else 'PET-SOL'}) -> None")
            continue
        if om[key] <= 0:
            print(f"    [SKIP] {ion}: {key}(PET-MAD) = {om[key]:g} <= 0, relative error undefined -> None")
            continue
        src = ns if a.sigma_from == "sol" else nm
        if a.sigma_method == "fixed" and not absolute:
            sig, n_ok = fixed_bin_sigma(src["r"], src["rdf_mean"], src["rdf_reweighted"], key)
        else:
            sig, n_ok = committee_sigma(src["r"], src["rdf_reweighted"], key, a.min_members)
        if sig is None:
            print(f"    [SKIP] {ion}: only {n_ok} committee members with a detection -> sigma = None")
            continue
        norm = 1.0 if absolute else om[key]     # lengths: absolute error in Angstrom
        d_rel = abs(os_[key] - om[key]) / norm
        s_rel = sig / norm
        results.append({"ion": ion, "category": pp.CATEGORY_OF.get(ion, "other"),
                        "mad": om[key], "sol": os_[key],
                        f"delta_{key}": d_rel, f"sigma_{key}": s_rel,
                        "n_members_ok": n_ok, "ess_low": False})
        print(f"[{key}, {scheme}] {ion:>3s} {om[key]:10.4g} {os_[key]:10.4g} "
              f"{d_rel:11.4f} {s_rel:11.4f} {n_ok:4d}")
    if not results:
        print("No usable ions.")
        sys.exit(1)

    outdir.mkdir(parents=True, exist_ok=True)
    csv = outdir / f"llpr_parity_{key}.csv"
    cols = ["ion", "category", "mad", "sol", f"delta_{key}", f"sigma_{key}", "n_members_ok"]
    with open(csv, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in results:
            fh.write(",".join(str(r[c]) for c in cols) + "\n")
    print(f"-> Saved: {csv}")

    # reuse make_scatter from the ratio script, with a single panel for `key`
    if absolute:
        panel = (rf"$|\Delta {sym}|\,(\mathrm{{\AA}})$", rf"$\sigma_{{\mathrm{{LLPR}}}}({sym})\,(\mathrm{{\AA}})$")
    else:
        panel = (rf"$|\Delta {sym}|\,/\,({sym})_{{\mathrm{{MAD}}}}$",
                 rf"$\sigma_{{\mathrm{{LLPR}}}}({sym})\,/\,({sym})_{{\mathrm{{MAD}}}}$")
    pp.PANELS = ((key,) + panel,)
    for loglog, name in ((False, f"llpr_parity_{key}"), (True, f"llpr_parity_{key}_loglog")):
        fig = pp.make_scatter(results, label_points=a.label_points, loglog=loglog,
                              label_mad=a.label_mad, label_sol=a.label_sol,
                              label_sigma=sigma_label,
                              ref_pts=pp.load_ref_pts(a.limits_from, key) if a.limits_from else None)
        pp.save_fig(fig, outdir, name, a.formats)
        pp.plt.close(fig)
