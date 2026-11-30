#!/usr/bin/env python3
"""
dF-based copy of plot-gmaxgmin-argmax-compare.py: scatter of the first-shell barrier dF = W(r_min) - W(r_max) = ln(g_max / g_min)
(k_B T) vs r(argmin F) = the position of the first RDF peak (argmin of W = -ln g is argmax of g).
No error bars. Everything else (input layout <model_dir>/<Ion>/<Ion>O.csv, ion categories, options,
ACS style, linear + log-log figures) is unchanged from the g_max/g_min script; the original docstring follows.

--ratio-def {gmin,ginfl}: barrier top at the first minimum (default) or at the first inflection point
(dF_infl = ln[g_max / g(r_infl)]). Output files: dF_argminF_scatter*.{png,pdf} (dF_inflF_... for ginfl).
Ions with g(r_min) <= 0 (Be, Mg) are skipped with a message (dF infinite), never set to a value.

--- original docstring ---
Scatter plot of peak sharpness (g_max / g_min) vs peak position (argmax g(r))
for the first coordination shell of every ion, comparing TWO models.

Color encodes ion category (alkali, alkaline earth, halide, lanthanide).
Marker SHAPE encodes which model the point came from (model 1 vs model 2).

Expected input layout for each model directory (as produced by
compute_rdfs.py):
    <model_dir>/<Ion>/<Ion>O.csv
    <model_dir>/<Ion>/system_info.txt   (optional, not needed here)

For each ion folder found under each model directory, this script loads
<Ion>O.csv, finds the first RDF peak (the first coordination shell) and the
first minimum after it, and plots:
    x = r at the peak            (argmax g(r), i.e. first-shell distance)
    y = g_max / g_min            (how sharp/well-defined the first shell is)

Point labeling: since the two models' points for the same ion are expected
to sit close together (near-overlapping), only ONE model's points are
annotated with the ion symbol by default -- the other model's points are
identified by proximity, avoiding doubled-up, cluttered near-duplicate
text labels. Control which model gets labeled with --label-model
{1,2,both}; "both" restores the old dual-labeled behavior.

Ions not in the built-in table can be added with
--extra-category SYMBOL:CATEGORY, or will show up as "other" (grey).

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
    python plot_gmax_gmin_scatter.py /path/to/results/modelA /path/to/results/modelB
    python plot_gmax_gmin_scatter.py modelA modelB --labels "MACE" "Nequip"
    python plot_gmax_gmin_scatter.py modelA modelB --ions Na K Cs Mg
    python plot_gmax_gmin_scatter.py modelA modelB --label-points --label-model 2
    python plot_gmax_gmin_scatter.py modelA modelB \\
        --extra-category Y:lanthanide --extra-category Zn:transition_metal

Output:
    <outdir>/gmax_gmin_scatter_compare.{png,pdf}
    <outdir>/gmax_gmin_scatter_compare_loglog.{png,pdf}
    (outdir defaults to ./plots)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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

# Color encodes category (same table as before).
CATEGORY_STYLE = {
    "alkali":         {"color": "#0077BB", "label": "Alkali"},
    "alkaline_earth": {"color": "#EE7733", "label": "Alkaline earth"},
    "halide":         {"color": "#009988", "label": "Halide"},
    "lanthanide":     {"color": "#CC3311", "label": "Lanthanide"},
    "other":          {"color": "#888888", "label": "Other"},
}

# Marker SHAPE encodes which model a point came from. Cycled if more than
# two models are ever passed (currently the CLI takes exactly two).
MODEL_MARKERS = ["o", "^", "s", "D", "P", "X"]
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
# Per-model data collection
# --------------------------------------------------------------------------
def collect_results(model_dir: Path, model_label: str, ions_filter, category_of,
                     r_min, min_height, prominence, ratio_def="gmin"):
    ions = ions_filter if ions_filter else discover_ions(model_dir)
    if not ions:
        print(f"No ions found under {model_dir} (looked for <ion>/<ion>O.csv).")
        return []

    print(f"\n== {model_label} ({model_dir}) ==")
    results = []
    for ion in sorted(ions):
        csv_path = model_dir / ion / f"{ion}O.csv"
        data = load_csv(csv_path)
        if data is None:
            continue
        r, g = data[:, 0], data[:, 1]
        peak = first_shell_points(r, g, mode=ratio_def, r_min=r_min,
                                  min_height=min_height, prominence=prominence)
        if peak is None:
            print(f"    [SKIP] {ion}: no clear first peak/{'minimum' if ratio_def == 'gmin' else 'inflection point'} found")
            continue
        r_max, g_max = peak["r_max"], peak["g_max"]
        r_fmin, g_fmin = peak["r_den"], peak["g_den"]
        if g_fmin <= 0:
            print(f"    [SKIP] {ion}: {RATIO_LABELS[ratio_def]['den']} <= 0, dF infinite")
            continue
        cat = category_of.get(ion, "other")
        results.append({
            "ion": ion, "category": cat, "model": model_label,
            "r_max": r_max, "g_max": g_max,
            "r_fmin": r_fmin, "g_fmin": g_fmin,
            "dF": np.log(g_max / g_fmin),
        })
        print(f"  {ion:>3s} [{cat:>14s}]  r_max={r_max:.3f}  g_max={g_max:.3f}  "
              f"r_min={r_fmin:.3f}  g_min={g_fmin:.3f}  dF={np.log(g_max / g_fmin):.3f}")
    return results


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------


@mpltex.acs_decorator
def make_scatter(results, model_labels, label_points=False, label_model="1", loglog=False,
                  panel_label=None, ylabel=RATIO_LABELS["gmin"]["ratio_tex"]):
    """
    Both models on ONE set of axes -- color encodes ion category, marker
    shape encodes model. The legend is a single vertically-stacked column
    (category swatches, then model marker shapes) placed outside the axes
    to the right, rather than the old horizontal multi-column strip below
    the axes -- a wide multi-column legend row was inflating the saved
    figure's bbox_inches="tight" width well past the square axes; a single
    stacked column only adds its own (narrow) width once, to one side.

    label_model selects which model's points get an ion-symbol text label
    when label_points=True:
      "1"    -- only model_labels[0]'s points are labeled (default)
      "2"    -- only model_labels[1]'s points are labeled
      "both" -- label every point (with "(model)" appended to disambiguate)
    """
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    # Force the axes BOX to be square (not the data-unit aspect ratio --
    # x is Angstrom, y is a dimensionless ratio, so equating data units
    # would badly distort the plot).
    ax.set_box_aspect(1)

    marker_of_model = {label: MODEL_MARKERS[i % len(MODEL_MARKERS)]
                        for i, label in enumerate(model_labels)}

    if label_model == "both":
        labeled_models = set(model_labels)
    elif label_model in ("1", "2"):
        idx = int(label_model) - 1
        if idx >= len(model_labels):
            raise ValueError(f"--label-model {label_model} but only "
                              f"{len(model_labels)} model(s) were provided")
        labeled_models = {model_labels[idx]}
    else:
        raise ValueError(f"label_model must be '1', '2', or 'both', got {label_model!r}")

    seen_categories = set()
    for res in results:
        style = CATEGORY_STYLE[res["category"]]
        marker = marker_of_model[res["model"]]
        ax.scatter(res["r_max"], res["dF"], color=style["color"],
                   marker=marker, s=MARKER_SIZE, edgecolor="k", linewidth=0.4,
                   zorder=3)
        seen_categories.add(res["category"])
        if label_points and res["model"] in labeled_models:
            tag = res["ion"]
            if label_model == "both" and len(model_labels) > 1:
                tag += f" ({res['model']})"
            ax.annotate(tag, (res["r_max"], res["dF"]),
                        textcoords="offset points", xytext=(3, 2), fontsize=6)

    xs = [r["r_max"] for r in results]
    ys = [r["dF"] for r in results]

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
        # ACS style's round-numbers autolimit mode rounds log axes to whole
        # decades, which wastes most of the plot -- set data-driven limits
        # with a little multiplicative padding instead.
        xpad = (max(xs) / min(xs)) ** 0.1
        ypad = (max(ys) / min(ys)) ** 0.1
        ax.set_xlim(min(xs) / xpad, max(xs) * xpad)
        ax.set_ylim(min(ys) / ypad, max(ys) * ypad)
    else:
        dx = (max(xs) - min(xs)) * 0.06 or 0.05
        dy = (max(ys) - min(ys)) * 0.06 or 0.05
        ax.set_xlim(min(xs) - dx, max(xs) + dx)
        ax.set_ylim(min(ys) - dy, max(ys) + dy)

    ax.set_xlabel(r"$r(\arg\min F)\,(\mathrm{\AA})$")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, which="both" if loglog else "major")
    if not loglog:
        ax.minorticks_on()

    category_handles = [
        Line2D([0], [0], marker="o", linestyle="none",
               markerfacecolor=CATEGORY_STYLE[cat]["color"],
               markeredgecolor="k", markeredgewidth=0.4,
               markersize=6, label=CATEGORY_STYLE[cat]["label"])
        for cat in CATEGORY_STYLE if cat in seen_categories
    ]
    model_handles = [
        Line2D([0], [0], marker=marker_of_model[label], linestyle="none",
               markerfacecolor="0.5", markeredgecolor="k",
               markeredgewidth=0.4, markersize=6, label=label)
        for label in model_labels
    ]

    # One legend below the axes, wrapped into exactly 2 rows (matplotlib
    # fills row-major): ncol = ceil(n_handles / 2) puts the first half of
    # the entries in row 1 and the rest in row 2, rather than one wide row
    # (which was inflating the saved figure's width) or the previous
    # attempt at a single tall stacked column to the side.
    handles = category_handles + model_handles
    ncol = -(-len(handles) // 2)  # ceil(len(handles) / 2)
    ax.legend(handles=handles, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), ncol=ncol,
              fontsize=7, handletextpad=0.6, columnspacing=1.0)
    # bbox_inches="tight" at save time (see save_fig) trims the extra
    # canvas height the bottom legend needs -- no fig.tight_layout() call
    # here, since that fights with the fixed square box_aspect above.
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
                    "of <Ion>O RDFs from TWO models, colored by ion category "
                    "and distinguished by marker shape per model.")
    parser.add_argument("model1", help="First model's result directory containing <ion>/ subfolders")
    parser.add_argument("model2", help="Second model's result directory containing <ion>/ subfolders")
    parser.add_argument("--labels", nargs=2, metavar=("LABEL1", "LABEL2"),
                         default=None,
                         help="Legend labels for model1/model2 (default: their folder names)")
    parser.add_argument("--ions", nargs="*", default=None,
                         help="Restrict to these ions (default: autodiscover per model)")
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
    parser.add_argument("--outdir", default="plots",
                         help="Output folder (default: ./plots)")
    parser.add_argument("--formats", nargs="*", default=["png", "pdf"],
                         help="Output file formats (default: png pdf)")
    parser.add_argument("--no-save", action="store_true",
                         help="Show plot interactively instead of saving")
    parser.add_argument("--label-points", action="store_true",
                         help="Annotate points with their ion symbol (which model's "
                              "points get labeled is controlled by --label-model)")
    parser.add_argument("--label-model", default="1", choices=["1", "2", "both"],
                         help="Which model's points to annotate when --label-points is "
                              "set: '1' (default) or '2' labels only that model -- since "
                              "the two models' points for the same ion sit close together, "
                              "one label per pair is enough to read the plot without "
                              "cluttered near-duplicate text. 'both' restores labeling "
                              "every point (with a '(model)' suffix to disambiguate).")
    parser.add_argument("--ratio-def", choices=["gmin", "ginfl"], default="gmin",
                         help="denominator of the sharpness ratio: g at the first minimum "
                              "(gmin, default) or at the first inflection point (ginfl)")
    parser.add_argument("--panel-label", default=None,
                         help="Draw a bold (X) corner label on the loglog plot, e.g. 'a', "
                              "for assembling into a multi-panel composite figure. "
                              "Default: no label (unchanged behavior).")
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

    model_dirs = [Path(args.model1).resolve(), Path(args.model2).resolve()]
    for md in model_dirs:
        if not md.is_dir():
            parser.error(f"model directory not found: {md}")

    model_labels = list(args.labels) if args.labels else [md.name for md in model_dirs]
    if model_labels[0] == model_labels[1]:
        parser.error("model1 and model2 resolve to the same label; pass --labels to disambiguate")

    all_results = []
    for md, label in zip(model_dirs, model_labels):
        all_results.extend(collect_results(
            md, label, args.ions, category_of,
            r_min=args.r_min, min_height=args.min_height, prominence=args.prominence,
            ratio_def=args.ratio_def,
        ))

    if not all_results:
        print("No usable peaks found for any ion in either model.")
        sys.exit(1)

    outdir = Path(args.outdir).resolve()

    fig_lin = make_scatter(all_results, model_labels, label_points=args.label_points,
                            label_model=args.label_model, loglog=False, ylabel=ylabel)
    if not args.no_save:
        save_fig(fig_lin, outdir, f"{tag}_scatter_compare", args.formats)
    else:
        plt.figure(fig_lin.number)
        plt.show()
    plt.close(fig_lin)

    fig_log = make_scatter(all_results, model_labels, label_points=args.label_points,
                            label_model=args.label_model, loglog=True,
                            panel_label=args.panel_label, ylabel=ylabel)
    if not args.no_save:
        save_fig(fig_log, outdir, f"{tag}_scatter_compare_loglog", args.formats)
    else:
        plt.figure(fig_log.number)
        plt.show()
    plt.close(fig_log)


if __name__ == "__main__":
    main()
