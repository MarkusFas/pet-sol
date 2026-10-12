#!/usr/bin/env python3
"""
Model uncertainty (LLPR committee, Eq. 24) vs sampling uncertainty (block averaging) of the
first-shell RDF observables, for each model, in one plot per observable.

Per model, ion and observable O (g_max, g_min = g at the first minimum, g_infl = g at the MRT
shell cutoff = first inflection point, R_gmin = g_max/g_min, R_ginfl = g_max/g_infl):

  sampling   scan.py results <dir>/<Ion>/<Ion>O.csv + <Ion>O_block0..N-1.csv (N block-averaged
             RDFs). Leave-one-block-out jackknife: O is evaluated on the mean RDF of the other
             N-1 blocks, se = sqrt((N-1)/N * sum_b (O_(-b) - mean)^2). This is the error of the
             full-trajectory value, ratios included (their covariance is automatic).
  model      the PET committee (LLPR) spread from <llpr-dir>/<Ion><suffix>, default the Eq. 24
             (linear reweighting) files: std (ddof=1) over the 64 members' reweighted g(r),
             evaluated at FIXED bins (the baseline's peak bin, first-minimum bin, or the
             inflection radius for g_infl) so a member cannot pick a different minimum; for
             the ratios the first-order propagation sigma_R^2 = grad(R)^T Sigma grad(R) with
             the covariance of the two values over the members.

--committee-method members  uses the old extraction instead: each member's own peak / minimum /
inflection detection, sigma = std over the members (ratios: std of the member ratios, members with
g_min <= 0 dropped).

Plot (marker shape = model, colour = ion category): x = sampling se / |O|, y = committee
sigma / |O|. The solid line is y = x (model uncertainty = sampling uncertainty); points above
it have a model uncertainty larger than the sampling noise, the dotted line is y = 10 x.
Output: <outdir>/model_vs_sampling_<obs>{,_loglog}.{png,pdf}, model_vs_sampling.csv.

Caveats: the committee sigma still contains some sampling noise of the covariance estimate
(see the noise tests), so it overstates the pure model uncertainty somewhat; scan.py's blocks
are random subsets of frames (spread within 0.7-1.4x of contiguous blocks for Na, Cl, Li).
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mpltex

from rdf_shell import first_shell_points, _smooth_rdf
from llpr_block_uq import fixed_bin_ratio_sigma

QUANTITIES = ("g_max", "g_min", "g_infl", "R_gmin", "R_ginfl")
LABEL = {"g_max": r"$g_{\max}$", "g_min": r"$g_{\min}$", "g_infl": r"$g(r_{\mathrm{infl}})$",
         "R_gmin": r"$g_{\max}/g_{\min}$", "R_ginfl": r"$g_{\max}/g(r_{\mathrm{infl}})$"}

ALKALI = {"Li", "Na", "K", "Rb", "Cs", "Fr"}
ALKALINE_EARTH = {"Be", "Mg", "Ca", "Sr", "Ba", "Ra"}
HALIDE = {"F", "Cl", "Br", "I", "At"}
LANTHANIDE = {"La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"}
CATEGORY = {}
for _s, _c in ((ALKALI, "alkali"), (ALKALINE_EARTH, "alkaline_earth"), (HALIDE, "halide"), (LANTHANIDE, "lanthanide")):
    for _i in _s:
        CATEGORY[_i] = _c
STYLE = {"alkali": ("#0077BB", "Alkali"), "alkaline_earth": ("#EE7733", "Alkaline earth"),
         "halide": ("#009988", "Halide"), "lanthanide": ("#CC3311", "Lanthanide"), "other": ("#888888", "Other")}


def observables(r, g):
    """dict of the five quantities (None where undefined) for one RDF."""
    out = dict.fromkeys(QUANTITIES)
    p = first_shell_points(r, g, mode="gmin")
    if p:
        out["g_max"], out["g_min"] = p["g_max"], p["g_den"]
        out["R_gmin"] = p["g_max"] / p["g_den"] if p["g_den"] > 0 else None
    q = first_shell_points(r, g, mode="ginfl")
    if q:
        out["g_infl"] = q["g_den"]
        out["R_ginfl"] = q["g_max"] / q["g_den"] if q["g_den"] > 0 else None
    return out


def ion_stats(model_dir, ion, min_blocks=5):
    """{quantity: (value, se)}: value from the full RDF, se = leave-one-block-out jackknife
    standard error of that value, se = sqrt((B-1)/B * sum_b (O_(-b) - mean(O_(-b)))^2), where
    O_(-b) is O evaluated on the mean RDF of the other B-1 blocks. For ratios this is the
    right error of the full-trajectory ratio; the std of per-block ratios / sqrt(B) is not
    (the mean of block ratios differs from the ratio of the means when g_min varies a lot
    between blocks, e.g. Dy: 10237 vs 4299). se is None if a leave-one-out value is undefined."""
    full = np.loadtxt(model_dir / ion / f"{ion}O.csv", delimiter=",", skiprows=1)
    r = full[:, 0]
    val = observables(r, full[:, 1])
    files = sorted((model_dir / ion).glob(f"{ion}O_block*.csv"))
    B = len(files)
    res = {k: (val[k], None) for k in QUANTITIES}
    if B < min_blocks:
        return res, B
    blocks = np.array([np.loadtxt(f, delimiter=",", skiprows=1)[:, 1] for f in files])
    tot = blocks.sum(0)
    loo = [observables(r, (tot - blocks[b]) / (B - 1)) for b in range(B)]
    for k in QUANTITIES:
        v = np.array([x[k] if x[k] is not None else np.nan for x in loo], dtype=float)
        if np.isfinite(v).all():
            res[k] = (val[k], float(np.sqrt((B - 1) / B * np.sum((v - v.mean()) ** 2))))
    return res, B


def committee_stats(llpr_dir, ion, suffix):
    """{quantity: (baseline value, committee sigma)} at fixed bins, from the Eq. 24 npz."""
    f = Path(llpr_dir) / f"{ion}{suffix}"
    if not f.is_file():
        return None
    z = np.load(f)
    r, g0, G = z["r"], z["rdf_baseline"], z["rdf_reweighted"]
    res = dict.fromkeys(QUANTITIES)
    p = first_shell_points(r, g0, mode="gmin")
    if p:
        jp = int(np.argmin(np.abs(r - p["r_max"]))); jm = int(np.argmin(np.abs(r - p["r_den"])))
        res["g_max"] = (float(g0[jp]), float(G[:, jp].std(ddof=1)))
        res["g_min"] = (float(g0[jm]), float(G[:, jm].std(ddof=1)))
        fb = fixed_bin_ratio_sigma(r, g0, G, "gmin")
        res["R_gmin"] = (fb[0], fb[1]) if fb else None
    q = first_shell_points(r, g0, mode="ginfl")
    if q:
        gi = np.array([np.interp(q["r_den"], r, _smooth_rdf(r, g, 0.08)) for g in G])
        res["g_infl"] = (float(q["g_den"]), float(gi.std(ddof=1)))
        fb = fixed_bin_ratio_sigma(r, g0, G, "ginfl")
        res["R_ginfl"] = (fb[0], fb[1]) if fb else None
    return res


def committee_stats_members(llpr_dir, ion, suffix, min_members=3):
    """Old method: every member's OWN peak / minimum / inflection detection on its curve; sigma
    = std (ddof=1) over the members' values. For ratios the std of the member ratios, members
    with a denominator <= 0 dropped (so sigma is biased low there). Value = baseline value."""
    f = Path(llpr_dir) / f"{ion}{suffix}"
    if not f.is_file():
        return None
    z = np.load(f)
    r, g0, G = z["r"], z["rdf_baseline"], z["rdf_reweighted"]
    res = dict.fromkeys(QUANTITIES)
    for mode, den, rkey in (("gmin", "g_min", "R_gmin"), ("ginfl", "g_infl", "R_ginfl")):
        b = first_shell_points(r, g0, mode=mode)
        if not b:
            continue
        mem = [m for m in (first_shell_points(r, g, mode=mode) for g in G) if m]
        if len(mem) < min_members:
            continue
        if mode == "gmin":
            res["g_max"] = (float(b["g_max"]), float(np.std([m["g_max"] for m in mem], ddof=1)))
        res[den] = (float(b["g_den"]), float(np.std([m["g_den"] for m in mem], ddof=1)))
        pos = [m for m in mem if m["g_den"] > 0]
        if b["g_den"] > 0 and len(pos) >= min_members:
            res[rkey] = (float(b["g_max"] / b["g_den"]),
                         float(np.std([m["g_max"] / m["g_den"] for m in pos], ddof=1)))
    return res


MODEL_MARKERS = ["o", "^"]


@mpltex.acs_decorator
def scatter(rows, key, labels, outdir, formats, loglog, label_points=True, method_label="fixed bins"):
    pts = [(r["ion"], r["category"], r["model"], r[f"relS_{key}"], r[f"relC_{key}"]) for r in rows
           if r.get(f"relS_{key}") is not None and r.get(f"relC_{key}") is not None]
    if loglog:
        pts = [p for p in pts if p[3] > 0 and p[4] > 0]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    seen = set()
    for ion, cat, model, x, y in pts:
        ax.scatter(x, y, color=STYLE[cat][0], marker=MODEL_MARKERS[labels.index(model)], s=30,
                   edgecolor="k", linewidth=0.4, zorder=3)
        seen.add(cat)
        if label_points and model == labels[0]:
            ax.annotate(ion, (x, y), textcoords="offset points", xytext=(3, 2), fontsize=6)
    xs = np.array([p[3] for p in pts]); ys = np.array([p[4] for p in pts])
    if loglog:
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(xs.min() / 1.5, xs.max() * 1.5); ax.set_ylim(ys.min() / 1.5, ys.max() * 1.5)
    else:
        ax.set_xlim(0, xs.max() * 1.1); ax.set_ylim(0, ys.max() * 1.1)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    xx = np.array([max(xl[0], 1e-9), xl[1]])
    ax.plot(xx, xx, "-", color="0.4", lw=0.9, zorder=1)
    ax.plot(xx, 10 * xx, ":", color="0.4", lw=0.9, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xlabel(r"sampling uncertainty $\sigma_{\mathrm{sampling}}/|O|$ (block averaging)")
    ax.set_ylabel(r"model uncertainty $\sigma_{\mathrm{committee}}/|O|$" + f"\n(Eq. 24, {method_label})")
    ax.grid(alpha=0.3, which="both" if loglog else "major")
    h = [Line2D([], [], marker="o", ls="", markerfacecolor=STYLE[c][0], markeredgecolor="k", markersize=5, label=STYLE[c][1])
         for c in STYLE if c in seen]
    h += [Line2D([], [], marker=MODEL_MARKERS[i], ls="", markerfacecolor="0.6", markeredgecolor="k", markersize=5, label=l)
          for i, l in enumerate(labels)]
    h += [Line2D([], [], color="0.4", lw=0.9, label="model = sampling"),
          Line2D([], [], color="0.4", lw=0.9, ls=":", label=r"model = 10 $\times$ sampling")]
    ax.legend(handles=h, fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1)
    ax.set_title(f"O = {LABEL[key]}", fontsize=9)
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(outdir / f"model_vs_sampling_{key}{'_loglog' if loglog else ''}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir-a", required=True, help="model A: scan.py result folder (<Ion>/<Ion>O.csv + blocks)")
    p.add_argument("--dir-b", required=True, help="model B: scan.py result folder")
    p.add_argument("--llpr-dir-a", required=True, help="model A: folder with <Ion><suffix> (reweight.py output)")
    p.add_argument("--llpr-dir-b", required=True, help="model B: folder with <Ion><suffix>")
    p.add_argument("--label-a", default="A"); p.add_argument("--label-b", default="B")
    p.add_argument("--suffix", default="-reweight-rdf.npz", help="-reweight-rdf.npz = Eq. 24 (default)")
    p.add_argument("--committee-method", choices=["fixed", "members"], default="fixed",
                   help="how the committee sigma of an observable is obtained: 'fixed' = std over members "
                        "at the baseline's fixed bins (ratios: first-order propagation with covariance); "
                        "'members' = each member's own peak/minimum detection (old method, members with "
                        "g_min <= 0 dropped for ratios)")
    p.add_argument("--ions", nargs="*", default=None)
    p.add_argument("--outdir", default="plots-model-vs-sampling")
    p.add_argument("--formats", nargs="*", default=["png", "pdf"])
    p.add_argument("--no-labels", action="store_true")
    a = p.parse_args()
    if not a.suffix.startswith(("-", "_")):
        a.suffix = "-" + a.suffix
    models = [(a.label_a, Path(a.dir_a), Path(a.llpr_dir_a)), (a.label_b, Path(a.dir_b), Path(a.llpr_dir_b))]
    ions = a.ions or sorted(c.name for c in models[0][1].iterdir() if c.is_dir() and (c / f"{c.name}O.csv").exists())
    rows = []
    print(f"{'model':10s} {'ion':3s} {'obs':8s} | {'value':>10s} {'sampling se':>11s} | {'committee sigma':>15s} | {'sigma/se':>8s}")
    for label, sdir, ldir in models:
        for ion in ions:
            if not (sdir / ion / f"{ion}O.csv").exists():
                continue
            samp, _ = ion_stats(sdir, ion)
            comm = (committee_stats if a.committee_method == "fixed" else committee_stats_members)(ldir, ion, a.suffix)
            if comm is None:
                continue
            row = {"model": label, "ion": ion, "category": CATEGORY.get(ion, "other")}
            for k in QUANTITIES:
                (vs, se), c = samp[k], comm[k]
                row.update({f"valS_{k}": vs, f"se_{k}": se, f"valC_{k}": c[0] if c else None, f"sigma_{k}": c[1] if c else None})
                ok = vs is not None and se is not None and c is not None and vs != 0 and c[0] != 0
                row[f"relS_{k}"] = se / abs(vs) if ok else None
                row[f"relC_{k}"] = c[1] / abs(c[0]) if ok else None
                row[f"ratio_{k}"] = c[1] / se if ok and se > 0 else None
                fm = lambda v, s=".4g": "None" if v is None else format(v, s)
                print(f"{label:10s} {ion:3s} {k:8s} | {fm(vs):>10s} {fm(se,'.2e'):>11s} | {fm(c[1] if c else None,'.2e'):>15s} | {fm(row[f'ratio_{k}'],'.1f'):>8s}")
            rows.append(row)
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(outdir / "model_vs_sampling.csv", "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join("" if r[c] is None else str(r[c]) for c in cols) + "\n")
    print("\nsummary: committee sigma / sampling se")
    for label, _, _ in models:
        for k in QUANTITIES:
            v = np.array([r[f"ratio_{k}"] for r in rows if r["model"] == label and r[f"ratio_{k}"] is not None])
            if len(v):
                print(f"  {label:10s} {k:8s}: median {np.median(v):6.1f}, min {v.min():6.2f}, max {v.max():8.1f}; "
                      f"model > sampling for {int((v > 1).sum())}/{len(v)} ions")
    labels = [m[0] for m in models]
    for k in QUANTITIES:
        for loglog in (False, True):
            scatter(rows, k, labels, outdir, a.formats, loglog, label_points=not a.no_labels,
                    method_label="fixed bins" if a.committee_method == "fixed" else "own detection per member")
    print(f"-> {outdir}/model_vs_sampling*.{{png,pdf}}, model_vs_sampling.csv")


if __name__ == "__main__":
    main()
