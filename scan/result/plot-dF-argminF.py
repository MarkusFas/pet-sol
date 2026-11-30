#!/usr/bin/env python3
"""
dF-based copy of plot-gmaxgmin-argmax.py: scatter of the first-shell barrier dF = W(r_min) - W(r_max) = ln(g_max / g_min)
(k_B T) vs r(argmin F) = the position of the first RDF peak (argmin of W = -ln g is argmax of g).
No error bars. Everything else (input layout <model_dir>/<Ion>/<Ion>O.csv, ion categories, options,
ACS style, linear + log-log figures) is unchanged from the g_max/g_min script; the original docstring follows.

--ratio-def {gmin,ginfl}: barrier top at the first minimum (default) or at the first inflection point
(dF_infl = ln[g_max / g(r_infl)]). Output files: dF_argminF_scatter*.{png,pdf} (dF_inflF_... for ginfl).
Ions with g(r_min) <= 0 (Be, Mg) are skipped with a message (dF infinite), never set to a value.

--- original docstring ---
Scatter plot of peak sharpness (g_max / g_min) vs peak position (argmax g(r))
for the first coordination shell of every ion, colored by ion category.

Expected input layout (as produced by compute_rdfs.py):

    <model_dir>/<Ion>/<Ion>O.csv
    <model_dir>/<Ion>/system_info.txt   (optional, not needed here)

For each ion folder found under <model_dir>, this script loads <Ion>O.csv,
finds the first RDF peak (the first coordination shell) and the first
minimum after it, and plots:

    x = r at the peak            (argmax g(r), i.e. first-shell distance)
    y = g_max / g_min            (how sharp/well-defined the first shell is)

All points are plotted as circles; only color encodes ion category (alkali,
alkaline earth, halide, lanthanide). Ions not in the built-in table can be
added with --extra-category SYMBOL:CATEGORY, or will show up as "other"
(grey).

Two figures are produced: a linear-linear one and a log-log one (same
data, log-log helps if r_max/ratio span a wide dynamic range).

Styling uses mpltex's ACS decorator (`pip install mpltex`), which sets
journal-appropriate fonts, line widths, and figure size via
matplotlib.rc_context -- it requires a working LaTeX installation (it sets
text.usetex=True with the siunitx/helvet packages). If your LaTeX
installation doesn't have those packages, drop the mpltex import/decorator
and things still work with plain matplotlib defaults.

--ratio-def {gmin,ginfl} chooses the denominator of the sharpness ratio: g at the first
minimum (gmin, default) or g at the first inflection point after the peak = the MRT
shell cutoff (ginfl). With ginfl the y axis is g_max/g(r_infl) and the output files
are named gmax_ginfl_scatter*.{png,pdf} (the g_min files are never overwritten).

Usage:
    python plot_gmax_gmin_scatter.py /path/to/results/modelA
    python plot_gmax_gmin_scatter.py /path/to/results/modelA --ions Na K Cs Mg
    python plot_gmax_gmin_scatter.py /path/to/results/modelA \\
        --extra-category Y:lanthanide --extra-category Zn:transition_metal

Output:
    <outdir>/gmax_gmin_scatter.{png,pdf}
    <outdir>/gmax_gmin_scatter_loglog.{png,pdf}
    (outdir defaults to ./plots)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import mpltex

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # rdf_shell.py lives in scan/
from rdf_shell import first_shell_points

# axis label / file tag of the barrier for each --ratio-def
RATIO_LABELS = {
    "gmin":  {"ratio_tex": r"$\Delta F$ ($k_\mathrm{B}T$)", "den": "g_min", "tag": "dF_argminF"},
    "ginfl": {"ratio_tex": r"$\ln[g_{\max}/g(r_{\mathrm{infl}})]$ ($k_\mathrm{B}T$)", "den": "g_infl", "tag": "dF_inflF"},
}

# --------------------------------------------------------------------------
# Ion -> category table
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

# All categories share the same marker (circle) -- color is the only
# encoding now.
CATEGORY_STYLE = {
    "alkali":         {"color": "#0077BB", "label": "Alkali"},
    "alkaline_earth": {"color": "#EE7733", "label": "Alkaline earth"},
    "halide":         {"color": "#009988", "label": "Halide"},
    "lanthanide":     {"color": "#CC3311", "label": "Lanthanide"},
    "other":          {"color": "#888888", "label": "Other"},
}
MARKER = "o"
MARKER_SIZE = 30  # was 55


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------

def load_csv(path: Path):
    if not path.is_file():
        print(f"    [SKIP] {path} not found")
        return None
    return np.loadtxt(path, delimiter=",", skiprows=1)


def discover_ions(model_dir: Path):
    """Ion folder names under model_dir that contain <Ion>O.csv."""
    ions = []
    for child in sorted(model_dir.iterdir()):
        if child.is_dir() and (child / f"{child.name}O.csv").exists():
            ions.append(child.name)
    return ions


# --------------------------------------------------------------------------
# Peak finding
# --------------------------------------------------------------------------

def first_shell_peak_and_min(r: np.ndarray, g: np.ndarray, r_min: float = 1.0,
                              min_height: float = 1.05, prominence: float = 0.05):
    """
    Find the first RDF peak (first coordination shell max) at r >= r_min,
    and the first minimum after it.

    Returns (r_max, g_max, r_first_min, g_first_min) or None if not found.
    """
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


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

@mpltex.acs_decorator
def make_scatter(results, label_points=False, loglog=False, ylabel=RATIO_LABELS["gmin"]["ratio_tex"]):
    fig, ax = plt.subplots()
    seen_categories = set()
    for res in results:
        style = CATEGORY_STYLE[res["category"]]
        label = style["label"] if res["category"] not in seen_categories else None
        seen_categories.add(res["category"])
        ax.scatter(res["r_max"], res["dF"], color=style["color"],
                   marker=MARKER, s=MARKER_SIZE, edgecolor="k", linewidth=0.4,
                   label=label, zorder=3)
        if label_points:
            ax.annotate(res["ion"], (res["r_max"], res["dF"]),
                        textcoords="offset points", xytext=(3, 2), fontsize=6)

    xs = [r["r_max"] for r in results]
    ys = [r["dF"] for r in results]

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
        # ACS style's round-numbers autolimit mode rounds log axes to whole
        # decades, which wastes most of the plot -- set data-driven limits
        # with a little multiplicative padding instead.
        xpad = (max(xs) / min(xs)) ** 0.2
        ypad = (max(ys) / min(ys)) ** 0.2
        ax.set_xlim(min(xs) / xpad, max(xs) * xpad)
        ax.set_ylim(min(ys) / ypad, max(ys) * ypad)
    else:
        dx = (max(xs) - min(xs)) * 0.12 or 0.1
        dy = (max(ys) - min(ys)) * 0.12 or 0.1
        ax.set_xlim(min(xs) - dx, max(xs) + dx)
        ax.set_ylim(min(ys) - dy, max(ys) + dy)

    ax.set_xlabel(r"$r(\arg\min F)\,(\mathrm{\AA})$")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, which="both" if loglog else "major")
    if not loglog:
        ax.minorticks_on()

    # Put the legend below the axes (not "best": with dense data the
    # auto-placed legend box tends to sit right on top of points).
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7)
    fig.tight_layout()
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

def main():
    parser = argparse.ArgumentParser(
        description="Scatter g_max/g_min vs argmax(g(r)) for the first shell "
                    "of <Ion>O RDFs, colored by ion category.")
    parser.add_argument("model", help="Model result directory containing <ion>/ subfolders")
    parser.add_argument("--ions", nargs="*", default=None,
                         help="Restrict to these ions (default: autodiscover)")
    parser.add_argument("--extra-category", action="append", default=[],
                         metavar="SYMBOL:CATEGORY",
                         help="Add/override an ion's category, e.g. Y:lanthanide. "
                              "Repeatable. Category must be one of: "
                              + ", ".join(k for k in CATEGORY_STYLE if k != "other"))
    parser.add_argument("--r-min", type=float, default=1.0,
                         help="Ignore r below this when searching for the first peak "
                              "(avoids spurious peaks near r=0). Default: 1.0 A")
    parser.add_argument("--min-height", type=float, default=1.05,
                         help="Minimum g(r) height to be considered a real peak. Default: 1.05")
    parser.add_argument("--prominence", type=float, default=0.05,
                         help="Minimum peak/valley prominence passed to scipy.find_peaks. "
                              "Default: 0.05")
    parser.add_argument("--ratio-def", choices=["gmin", "ginfl"], default="gmin",
                         help="denominator of the sharpness ratio: g at the first minimum "
                              "(gmin, default) or at the first inflection point (ginfl)")
    parser.add_argument("--outdir", default="plots",
                         help="Output folder (default: ./plots)")
    parser.add_argument("--formats", nargs="*", default=["png", "pdf"],
                         help="Output file formats (default: png pdf)")
    parser.add_argument("--no-save", action="store_true",
                         help="Show plot interactively instead of saving")
    parser.add_argument("--label-points", action="store_true",
                         help="Annotate each point with its ion symbol")
    args = parser.parse_args()
    ylabel = RATIO_LABELS[args.ratio_def]["ratio_tex"]
    tag = RATIO_LABELS[args.ratio_def]["tag"]

    category_of = dict(CATEGORY_OF)
    for spec in args.extra_category:
        if ":" not in spec:
            parser.error(f"--extra-category must be SYMBOL:CATEGORY, got '{spec}'")
        sym, cat = spec.split(":", 1)
        if cat not in CATEGORY_STYLE:
            parser.error(f"Unknown category '{cat}' in --extra-category (valid: "
                         + ", ".join(k for k in CATEGORY_STYLE if k != "other") + ")")
        category_of[sym] = cat

    model_dir = Path(args.model).resolve()
    if not model_dir.is_dir():
        parser.error(f"model directory not found: {model_dir}")

    ions = args.ions if args.ions else discover_ions(model_dir)
    if not ions:
        print("No ions found (looked for <ion>/<ion>O.csv).")
        sys.exit(1)

    results = []  # list of dicts: ion, category, r_max, ratio
    for ion in sorted(ions):
        csv_path = model_dir / ion / f"{ion}O.csv"
        data = load_csv(csv_path)
        if data is None:
            continue
        r, g = data[:, 0], data[:, 1]
        peak = first_shell_points(r, g, mode=args.ratio_def, r_min=args.r_min,
                                  min_height=args.min_height, prominence=args.prominence)
        if peak is None:
            print(f"    [SKIP] {ion}: no clear first peak/{'minimum' if args.ratio_def == 'gmin' else 'inflection point'} found")
            continue
        r_max, g_max = peak["r_max"], peak["g_max"]
        r_fmin, g_fmin = peak["r_den"], peak["g_den"]
        if g_fmin <= 0:
            print(f"    [SKIP] {ion}: {RATIO_LABELS[args.ratio_def]['den']} <= 0, dF infinite")
            continue
        cat = category_of.get(ion, "other")
        results.append({
            "ion": ion, "category": cat,
            "r_max": r_max, "g_max": g_max,
            "r_fmin": r_fmin, "g_fmin": g_fmin,
            "dF": np.log(g_max / g_fmin),
        })
        print(f"  {ion:>3s} [{cat:>14s}]  r_max={r_max:.3f}  g_max={g_max:.3f}  "
              f"r_min={r_fmin:.3f}  g_min={g_fmin:.3f}  dF={np.log(g_max / g_fmin):.3f}")

    if not results:
        print("No usable peaks found for any ion.")
        sys.exit(1)

    outdir = Path(args.outdir).resolve()

    fig_lin = make_scatter(results, label_points=args.label_points, loglog=False, ylabel=ylabel)
    if not args.no_save:
        save_fig(fig_lin, outdir, f"{tag}_scatter", args.formats)
    else:
        plt.figure(fig_lin.number)
        plt.show()
    plt.close(fig_lin)

    fig_log = make_scatter(results, label_points=args.label_points, loglog=True, ylabel=ylabel)
    if not args.no_save:
        save_fig(fig_log, outdir, f"{tag}_scatter_loglog", args.formats)
    else:
        plt.figure(fig_log.number)
        plt.show()
    plt.close(fig_log)


if __name__ == "__main__":
    main()
