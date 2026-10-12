#!/usr/bin/env python3
"""
Scatter plot: LLPR committee uncertainty of PET-MAD vs the actual
difference between PET-SOL and PET-MAD for g_max / g_min (peak-to-first-
minimum ratio of the ion-O RDF, used as a proxy for first-shell dynamics).
(The argmax g(r) panel was dropped: r_max is quantized to the bin width.
r_max values are still written to the CSV.)

One point per ion, colored by ion category (same palette as
result/plot-gmaxgmin-argmax.py).

    x = sigma_LLPR(obs) / obs(PET-MAD)                 committee uncertainty
    y = |obs(PET-SOL) - obs(PET-MAD)| / obs(PET-MAD)   model difference, on the
                                                       reweighted expectation
                                                       value (rdf_mean)

Both axes are relative errors, normalized by the PET-MAD value of the same
observable (sigma belongs to PET-MAD) (the absolute values are still written to the CSV). The grey lines are
|error| = 1, 2 and 3 sigma (y = x, 2x, 3x; error = |PET-SOL - PET-MAD|, sigma = committee
uncertainty): a point above the 2 sigma line has an error more than twice its stated
uncertainty. For a calibrated Gaussian uncertainty about 68%, 95% and 99.7% of the points lie
below the 1, 2 and 3 sigma line.

--sigma-method selects how sigma_LLPR(g_max/g_min) is obtained:
  members  (default) each committee member's own curve goes through peak/minimum
           detection, std (ddof=1) of the member ratios. Members with
           g_min <= 0 (ratio undefined) are dropped -> sigma biased low, and a
           member can pick a spurious minimum on the first-peak flank.
  delta    first-order (delta-method) propagation at FIXED bins, the baseline
           (rdf_mean) peak bin and first-minimum bin: with R = g_max/g_min,
           sigma_R^2 = grad(R)^T Sigma grad(R), grad = (1/g_min, -g_max/g_min^2),
           Sigma = 2x2 covariance of (g(r_peak), g(r_min)) over the members.
           No member is dropped or hijacked and the g_max-g_min correlation is
           included. Reliable while sigma(g_min)/g_min <~ 0.3; beyond that R is
           strongly skewed and sigma_R/R is a local sensitivity (read it as a
           factor exp(+-sigma_R/R)).

Input: <model_dir>/<Ion><suffix> npz files written by reweight.py
(keys: r, rdf_mean, rdf_reweighted, ess_fraction, ...). Default suffix is
the exact (Eq. 22) results, "-reweight-rdf-eq22.npz"; pass
--suffix -reweight-rdf.npz for the Eq. 24 (linear) ones.

The Eq. 22 effective sample size is often tiny (ess_fraction << 1), meaning
a handful of frames dominate the importance weights. With --mark-low-ess,
ions whose median ess_fraction (min over the two models) is below --min-ess
are drawn as hollow markers (default: off, so the figure matches the other
g_max/g_min plots).

An uncertainty that cannot be determined (fewer than --min-members committee
members with a detectable first shell) is reported as None and the ion is
left off the plot -- never replaced by zero.

Usage:
    python plot-llpr-uncertainty-parity.py \\
        --dir-mad llpr-result/PET-MAD-40nn \\
        --dir-sol llpr-result/PET-SOL-S-nostress --label-points

Output:
    <outdir>/llpr_uncertainty_scatter.{png,pdf}
    <outdir>/llpr_uncertainty_scatter_loglog.{png,pdf}
    <outdir>/llpr_uncertainty_scatter.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.signal import find_peaks
import mpltex

# --------------------------------------------------------------------------
# Ion -> category table (same as result/plot-gmaxgmin-argmax.py)
# --------------------------------------------------------------------------

ALKALI = {"Li", "Na", "K", "Rb", "Cs", "Fr"}
ALKALINE_EARTH = {"Be", "Mg", "Ca", "Sr", "Ba", "Ra"}
HALIDE = {"F", "Cl", "Br", "I", "At"}
LANTHANIDE = {
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
}

CATEGORY_OF = {}
for sym in ALKALI:
    CATEGORY_OF[sym] = "alkali"
for sym in ALKALINE_EARTH:
    CATEGORY_OF[sym] = "alkaline_earth"
for sym in HALIDE:
    CATEGORY_OF[sym] = "halide"
for sym in LANTHANIDE:
    CATEGORY_OF[sym] = "lanthanide"

CATEGORY_STYLE = {
    "alkali":         {"color": "#0077BB", "label": "Alkali"},
    "alkaline_earth": {"color": "#EE7733", "label": "Alkaline earth"},
    "halide":         {"color": "#009988", "label": "Halide"},
    "lanthanide":     {"color": "#CC3311", "label": "Lanthanide"},
    "other":          {"color": "#888888", "label": "Other"},
}
MARKER = "o"
MARKER_SIZE = 30


# --------------------------------------------------------------------------
# Peak finding (same as result/plot-gmaxgmin-argmax.py)
# --------------------------------------------------------------------------

def first_shell_peak_and_min(r, g, r_min=1.0, min_height=1.05, prominence=0.05):
    """Return (r_max, g_max, r_first_min, g_first_min) or None."""
    mask = r >= r_min
    r_s, g_s = r[mask], g[mask]
    if len(r_s) < 3:
        return None

    peaks, _ = find_peaks(g_s, height=min_height, prominence=prominence)
    if len(peaks) == 0:
        return None
    imax = peaks[0]

    mins, _ = find_peaks(-g_s[imax:], prominence=prominence)
    if len(mins) == 0:
        return None
    imin = imax + mins[0]

    return r_s[imax], g_s[imax], r_s[imin], g_s[imin]


def observables(r, g, **kw):
    """(r_max, g_max/g_min) or None."""
    peak = first_shell_peak_and_min(r, g, **kw)
    if peak is None:
        return None
    r_max, g_max, _, g_fmin = peak
    if g_fmin <= 0:
        return None
    return r_max, g_max / g_fmin


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def discover_ions(model_dir: Path, suffix: str):
    """Ion symbols from <Ion><suffix> files (suffix includes the leading '-')."""
    return sorted(p.name[: -len(suffix)] for p in model_dir.glob(f"*{suffix}"))


def load_npz(model_dir: Path, ion: str, suffix: str):
    path = model_dir / f"{ion}{suffix}"
    if not path.is_file():
        print(f"    [SKIP] {path} not found")
        return None
    d = np.load(path)
    for key in ("r", "rdf_mean", "rdf_reweighted"):
        if key not in d.files:
            print(f"    [SKIP] {path}: missing '{key}'")
            return None
    ess = np.asarray(d["ess_fraction"]) if "ess_fraction" in d.files else None
    return {"r": d["r"], "mean": d["rdf_mean"], "members": d["rdf_reweighted"],
            "ess_fraction": ess}


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

PANELS = (
    # key in the result dicts, label of the model difference (y), label of the uncertainty (x)
    ("ratio_rel", r"$|\Delta(g_{\max}/g_{\min})|\,/\,(g_{\max}/g_{\min})_{\mathrm{MAD}}$",
     r"$\sigma_{\mathrm{LLPR}}(g_{\max}/g_{\min})\,/\,(g_{\max}/g_{\min})_{\mathrm{MAD}}$"),
)


@mpltex.acs_decorator
def load_ref_pts(csv_path, key):
    """(sigma, delta) points of an earlier run's CSV (columns sigma_<key>, delta_<key>); their
    range sets the axis limits of the current plot (--limits-from)."""
    rows = list(csv.DictReader(open(csv_path)))
    return [(float(r[f"sigma_{key}"]), float(r[f"delta_{key}"])) for r in rows
            if r[f"sigma_{key}"] not in ("", "None")]


def make_scatter(results, label_points=False, loglog=False, min_ess=0.01,
                 mark_low_ess=False, label_mad="PET-MAD", label_sol="PET-SOL",
                 label_sigma=None, ref_pts=None):
    fig, ax0 = plt.subplots(1, 1, figsize=(5.0, 3.8))
    axes = [ax0]
    seen = set()
    for ax, (key, dlabel, slabel) in zip(axes, PANELS):
        # x = uncertainty (sigma), y = model difference (delta)
        pts = [(r["ion"], r["category"], r[f"sigma_{key}"], r[f"delta_{key}"],
                r["ess_low"]) for r in results
               if r[f"sigma_{key}"] is not None]
        if loglog:
            n_drop = sum(1 for p in pts if p[2] <= 0 or p[3] <= 0)
            if n_drop:
                print(f"  [{key}, loglog] {n_drop} point(s) with zero sigma/delta "
                      f"not shown on log axes")
            pts = [p for p in pts if p[2] > 0 and p[3] > 0]

        for ion, cat, dx, sy, ess_low in pts:
            style = CATEGORY_STYLE[cat]
            face = "none" if (mark_low_ess and ess_low) else style["color"]
            label = style["label"] if cat not in seen else None
            seen.add(cat)
            ax.scatter(dx, sy, facecolor=face, edgecolor=style["color"] if ess_low else "k",
                       linewidth=0.9 if ess_low else 0.4, marker=MARKER,
                       s=MARKER_SIZE, label=label, zorder=3)
            if label_points:
                ax.annotate(ion, (dx, sy), textcoords="offset points",
                            xytext=(3, 2), fontsize=6)

        xs = [p[2] for p in pts]
        ys = [p[3] for p in pts]
        if ref_pts is not None:          # axis limits taken from another run's points
            ref = [(x, y) for x, y in ref_pts if not loglog or (x > 0 and y > 0)]
            xs, ys = [p[0] for p in ref], [p[1] for p in ref]
        if xs:
            if loglog:
                ax.set_xscale("log")
                ax.set_yscale("log")
                xpad = (max(xs) / min(xs)) ** 0.1 or 1.5
                ypad = (max(ys) / min(ys)) ** 0.1 or 1.5
                ax.set_xlim(min(xs) / xpad, max(xs) * xpad)
                ax.set_ylim(min(ys) / ypad, max(ys) * ypad)
            else:
                ax.set_xlim(0.0, max(xs) * 1.1 or 1.0)
                ax.set_ylim(0.0, max(ys) * 1.1 or 1.0)
        if xs:
            # grey lines |error| = k * sigma for k = 1, 2, 3 across the whole x range (error =
            # y, uncertainty sigma = x); axis limits are kept as set above
            xl, yl = ax.get_xlim(), ax.get_ylim()
            xx = np.array([xl[0], xl[1]])
            for k, ls in ((1, "--"), (2, "-."), (3, ":")):
                ax.plot(xx, k * xx, ls=ls, color="0.5", lw=0.8, zorder=1)
            ax.set_xlim(xl)
            ax.set_ylim(yl)
        ax.set_xlabel(slabel)# + f"\n[{label_sigma or label_mad}]")
        ax.set_ylabel(dlabel)# + f"\n({label_sol} vs {label_mad})")
        ax.grid(alpha=0.3, which="major" if loglog else "major", axis='y')
        ax.grid(alpha=0.3, which="major" if loglog else "major", axis='x')

    handles = [Line2D([], [], marker=MARKER, ls="", markerfacecolor=CATEGORY_STYLE[c]["color"],
                      markeredgecolor="k", markersize=5, label=CATEGORY_STYLE[c]["label"])
               for c in CATEGORY_STYLE if c in seen]
    handlessigma = [Line2D([], [], color="0.5", lw=0.8, ls=ls, label=lab) for ls, lab in
                (("--", r"$1\,\sigma$"), ("-.", r"$2\,\sigma$"), (":", r"$3\,\sigma$"))]
    handles2 = []
    if mark_low_ess:
        handles.append(Line2D([], [], marker=MARKER, ls="", markerfacecolor="none",
                              markeredgecolor="0.3", markersize=5,
                              label=f"ESS fraction < {min_ess:g}"))
    # element legend attached to the axes just below the x label (anchor in axes coordinates; the
    # figure is cropped to its content by bbox_inches="tight", so no bottom margin is reserved)
    sigma_legend = ax.legend(handles=handlessigma, frameon=False, loc="upper right", ncol=1)
    ax.add_artist(sigma_legend)            # inside the axes (an added artist is clipped to the axes)
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.145), ncol=4)
    return fig


def save_fig(fig, outdir: Path, name: str, formats):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        outpath = outdir / f"{name}.{ext}"
        fig.savefig(outpath, bbox_inches="tight", dpi=300, transparent=False)
        print(f"-> Saved: {outpath}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def delta_sigma_ratio(r, mean_curve, members, **kw):
    """First-order sigma of g_max/g_min at fixed bins (see module docstring).
    Returns (sigma_R, corr(g_max, g_min), rel_sigma_gmax, rel_sigma_gmin) or None if the
    baseline curve has no clear first peak/minimum or g_min <= 0 (R undefined)."""
    pk = first_shell_peak_and_min(r, mean_curve, **kw)
    if pk is None:
        return None
    jp = int(np.argmin(np.abs(r - pk[0])))
    jm = int(np.argmin(np.abs(r - pk[2])))
    gx, gn = mean_curve[jp], mean_curve[jm]
    if gn <= 0:
        return None
    S = np.cov(np.vstack([members[:, jp], members[:, jm]]))
    grad = np.array([1.0 / gn, -gx / gn ** 2])
    sig = float(np.sqrt(grad @ S @ grad))
    corr = float(S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])) if S[0, 0] > 0 and S[1, 1] > 0 else float("nan")
    return sig, corr, float(np.sqrt(S[0, 0]) / gx), float(np.sqrt(S[1, 1]) / gn)


def committee_sigma(r, members, min_members, **kw):
    """(sigma_ratio, sigma_rmax, n_ok); sigma is None if < min_members ok."""
    ratios, rmaxs = [], []
    for row in members:
        obs = observables(r, row, **kw)
        if obs is None:
            continue
        rmaxs.append(obs[0])
        ratios.append(obs[1])
    n_ok = len(ratios)
    if n_ok < min_members:
        return None, None, n_ok
    return float(np.std(ratios, ddof=1)), float(np.std(rmaxs, ddof=1)), n_ok


def fmt(v, spec=".4f"):
    return "None" if v is None else format(v, spec)


def main():
    parser = argparse.ArgumentParser(
        description="Parity plot: PET-MAD LLPR uncertainty vs |PET-SOL - PET-MAD| "
                    "for g_max/g_min and argmax g(r).")
    parser.add_argument("--dir-mad", required=True,
                        help="Directory with PET-MAD <Ion><suffix> npz files")
    parser.add_argument("--dir-sol", required=True,
                        help="Directory with PET-SOL <Ion><suffix> npz files")
    parser.add_argument("--label-mad", default="PET-MAD")
    parser.add_argument("--label-sol", default="PET-SOL")
    parser.add_argument("--suffix", default="-reweight-rdf-eq22.npz",
                        help="npz filename suffix after the ion symbol "
                             "(default: -reweight-rdf-eq22.npz; use "
                             "-reweight-rdf.npz for Eq. 24)")
    parser.add_argument("--ions", nargs="*", default=None,
                        help="Restrict to these ions (default: autodiscover in --dir-mad)")
    parser.add_argument("--extra-category", action="append", default=[],
                        metavar="SYMBOL:CATEGORY",
                        help="Add/override an ion's category, e.g. Y:lanthanide")
    parser.add_argument("--r-min", type=float, default=1.0)
    parser.add_argument("--min-height", type=float, default=1.05)
    parser.add_argument("--prominence", type=float, default=0.05)
    parser.add_argument("--sigma-method", choices=["members", "delta"], default="members",
                        help="how sigma(g_max/g_min) is computed: per-member std (default) or "
                             "fixed-bin first-order propagation with covariance (see docstring)")
    parser.add_argument("--sigma-from", choices=["mad", "sol"], default="mad",
                        help="whose committee gives sigma (default mad); everything else, including "
                             "the PET-MAD normalisation, is unchanged")
    parser.add_argument("--limits-from", default=None, metavar="CSV",
                        help="csv of an earlier run (e.g. the PET-MAD one): its points set the axis limits")
    parser.add_argument("--min-members", type=int, default=3,
                        help="Min committee members with a detectable first shell "
                             "needed to report a sigma (default: 3)")
    parser.add_argument("--min-ess", type=float, default=0.01,
                        help="Ions with median ess_fraction below this (either model) "
                             "get hollow markers (default: 0.01)")
    parser.add_argument("--outdir", default="llpr-result/plots")
    parser.add_argument("--formats", nargs="*", default=["png", "pdf"])
    parser.add_argument("--label-points", action="store_true",
                        help="Annotate each point with its ion symbol")
    parser.add_argument("--mark-low-ess", action="store_true",
                        help="Draw ions with median ess_fraction < --min-ess as "
                             "hollow markers (default: off)")
    args = parser.parse_args()

    # "--suffix reweight-rdf.npz" (no leading dash) would otherwise leave a
    # trailing '-' on every discovered ion name ("Ba-") and break the
    # category lookup (all points grey).
    if not args.suffix.startswith(("-", "_")):
        args.suffix = "-" + args.suffix

    category_of = dict(CATEGORY_OF)
    for spec in args.extra_category:
        if ":" not in spec:
            parser.error(f"--extra-category must be SYMBOL:CATEGORY, got '{spec}'")
        sym, cat = spec.split(":", 1)
        if cat not in CATEGORY_STYLE:
            parser.error(f"Unknown category '{cat}'")
        category_of[sym] = cat

    dir_mad, dir_sol = Path(args.dir_mad), Path(args.dir_sol)
    for d in (dir_mad, dir_sol):
        if not d.is_dir():
            parser.error(f"directory not found: {d}")

    ions = args.ions if args.ions else discover_ions(dir_mad, args.suffix)
    if not ions:
        print(f"No ions found (looked for <ion>{args.suffix} in {dir_mad}).")
        sys.exit(1)

    pk = dict(r_min=args.r_min, min_height=args.min_height, prominence=args.prominence)
    results = []
    print(f"{'ion':>3s} {'category':>14s} | {'ratio_MAD':>9s} {'ratio_SOL':>9s} "
          f"{'|d_ratio|':>9s} {'sig_ratio':>9s} | {'rmax_MAD':>8s} {'rmax_SOL':>8s} "
          f"{'|d_rmax|':>8s} {'sig_rmax':>8s} | {'n_ok':>4s} {'ess_med':>8s}")
    for ion in sorted(ions):
        mad = load_npz(dir_mad, ion, args.suffix)
        sol = load_npz(dir_sol, ion, args.suffix)
        if mad is None or sol is None:
            continue

        obs_mad = observables(mad["r"], mad["mean"], **pk)
        obs_sol = observables(sol["r"], sol["mean"], **pk)
        if obs_mad is None or obs_sol is None:
            print(f"    [SKIP] {ion}: no clear first peak/minimum in rdf_mean "
                  f"({'PET-MAD' if obs_mad is None else 'PET-SOL'})")
            continue

        src = sol if args.sigma_from == "sol" else mad
        sig_ratio, sig_rmax, n_ok = committee_sigma(
            src["r"], src["members"], args.min_members, **pk)
        corr = float("nan")
        if args.sigma_method == "delta":
            d = delta_sigma_ratio(src["r"], src["mean"], src["members"], **pk)
            if d is None:
                print(f"    [SKIP] {ion}: no clear first peak/minimum or g_min <= 0 in the PET-MAD "
                      f"baseline -> sigma(g_max/g_min) = None")
                continue
            sig_ratio, corr = d[0], d[1]
            n_ok = len(src["members"])          # all members enter the covariance
        elif sig_ratio is None:
            print(f"    [SKIP] {ion}: only {n_ok}/{len(src['members'])} committee "
                  f"members have a detectable first shell -> sigma = None")
            continue

        ess_meds = [float(np.median(m["ess_fraction"])) for m in (mad, sol)
                    if m["ess_fraction"] is not None]
        ess_med = min(ess_meds) if ess_meds else None
        ess_low = (args.mark_low_ess and ess_med is not None
                   and ess_med < args.min_ess)

        rmax_mad, ratio_mad = obs_mad
        rmax_sol, ratio_sol = obs_sol
        cat = category_of.get(ion, "other")
        results.append({
            "ion": ion, "category": cat,
            "ratio_mad": ratio_mad, "ratio_sol": ratio_sol,
            "delta_ratio": abs(ratio_sol - ratio_mad), "sigma_ratio": sig_ratio,
            "rmax_mad": rmax_mad, "rmax_sol": rmax_sol,
            "delta_rmax": abs(rmax_sol - rmax_mad), "sigma_rmax": sig_rmax,
            # relative errors: both normalized by the PET-MAD observable
            "delta_ratio_rel": abs(ratio_sol - ratio_mad) / ratio_mad,
            "sigma_ratio_rel": sig_ratio / ratio_mad,
            "delta_rmax_rel": abs(rmax_sol - rmax_mad) / rmax_mad,
            "sigma_rmax_rel": sig_rmax / rmax_mad if sig_rmax is not None else None,
            "corr_gmax_gmin": corr, "sigma_method": args.sigma_method,
            "n_members_ok": n_ok, "ess_med": ess_med, "ess_low": ess_low,
        })
        print(f"{ion:>3s} {cat:>14s} | {ratio_mad:9.3f} {ratio_sol:9.3f} "
              f"{abs(ratio_sol - ratio_mad):9.3f} {sig_ratio:9.3f} | "
              f"{rmax_mad:8.3f} {rmax_sol:8.3f} {abs(rmax_sol - rmax_mad):8.3f} "
              f"{sig_rmax:8.3f} | {n_ok:4d} {fmt(ess_med, '.1e'):>8s}"
              f"{'  (low ESS)' if ess_low else ''}")

    if not results:
        print("No usable ions.")
        sys.exit(1)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "llpr_uncertainty_scatter.csv"
    cols = ["ion", "category", "ratio_mad", "ratio_sol", "delta_ratio", "sigma_ratio",
            "rmax_mad", "rmax_sol", "delta_rmax", "sigma_rmax",
            "delta_ratio_rel", "sigma_ratio_rel", "delta_rmax_rel", "sigma_rmax_rel",
            "corr_gmax_gmin", "sigma_method",
            "n_members_ok", "ess_med"]
    with open(csv_path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in results:
            f.write(",".join(str(r[c]) for c in cols) + "\n")
    print(f"-> Saved: {csv_path}")

    n_low = sum(1 for r in results
                if r["ess_med"] is not None and r["ess_med"] < args.min_ess)
    if n_low:
        print(f"NOTE: {n_low}/{len(results)} ions have median ess_fraction < "
              f"{args.min_ess:g}: their committee sigma is dominated by few "
              f"frames and may be noisy"
              f"{' (hollow markers)' if args.mark_low_ess else ' (use --mark-low-ess to flag)'}.")

    for loglog, name in ((False, "llpr_uncertainty_scatter"),
                         (True, "llpr_uncertainty_scatter_loglog")):
        fig = make_scatter(results, label_points=args.label_points, loglog=loglog,
                           min_ess=args.min_ess, mark_low_ess=args.mark_low_ess, label_mad=args.label_mad,
                           label_sol=args.label_sol,
                           ref_pts=load_ref_pts(args.limits_from, "ratio_rel") if args.limits_from else None)
        plt.tight_layout()
        save_fig(fig, outdir, name, args.formats)

        plt.close(fig)


if __name__ == "__main__":
    main()
