#!/usr/bin/env python3
"""
dF-based copy of plot-mrt-rdf.py: first-shell barrier dF = W(r_min) - W(r_max) = ln(g_max / g_min) (k_B T)
vs ln(MRT / ps), coloured by ion category. MRT ~ exp(dF), so the points should follow a line of slope ~1.

Differences to the g_max/g_min script (everything else, incl. options, per-category plots, linear fit
with R^2 and the MRT error lookup, is unchanged; the original docstring follows below):
  x = ln(MRT/ps) on a linear axis; its error bar is the MRT error propagated to the log,
      sigma(ln MRT) = sigma(MRT) / MRT   (MRT error as in the original: --mrt-err-source)
  y = dF = ln(g_max/g_min) from <rdf-dir>/<ion>/<ion>O.csv (--ratio-def ginfl: ln[g_max/g(r_infl)])
  y error bar, --dF-err-source:
      committee (default)  std (ddof=1) over the LLPR committee members of W(r_min) - W(r_max) at the
                           bins of the baseline's first peak and first minimum, from
                           <--llpr-dir>/<Ion><--llpr-suffix> (rdf_cov_reweight_F.py files, g0 / g_ens);
                           only for --ratio-def gmin
      sampling             first-order propagation of the scan.py block SE (g_std/sqrt(--rdf-n-blocks)):
                           sigma(dF) = sqrt((sg_max/g_max)^2 + (sg_min/g_min)^2)
      none                 no y error bar
  No log-log variants (x is already a log). Output files: mrt_vs_dF*.{png,pdf} (mrt_vs_dF_ginfl* for ginfl).
Ions with g(r_min) <= 0 (Be, Mg) have no finite dF and are skipped with a message.

--- original docstring ---

Scatter plot of ion mean residence time (MRT) vs. first-shell RDF
sharpness (g_max / g_min, or g_max / g(r_infl) with --ratio-def ginfl),
colored by ion category.

--ratio-def {gmin,ginfl}   which denominator the sharpness ratio uses:
    gmin   (default)  g at the first minimum after the first peak
    ginfl             g at the first inflection point after the peak = the MRT
                      shell cutoff (smoothed curve, see rdf_shell.py). Output files
                      then get a "_ginfl" infix (mrt_vs_ratio_ginfl*.png) so the
                      g_min plots are never overwritten.

Takes TWO separate result folders as input:

    --rdf-dir   an RDF results folder, layout:  <ion>/<ion>O.csv
                (as produced by the compute_rdfs.py / RDF scan script)
    --mrt-dir   an MRT results folder, layout:  <ion>/<tag>_mrt_summary.csv
                (as produced by run_mrt_parallel.py -- each job writes its
                own one-row summary CSV, so this works regardless of how
                the MRT computation was parallelized)

For each ion present in BOTH inputs, this script:
    1. loads <ion>O.csv, finds the first coordination-shell peak and the
       following minimum -> ratio = g_max / g_min
    2. reads that ion's MRT from its *_mrt_summary.csv (one row per ion
       is expected since there's a single model per output folder -- if
       duplicates are found the first successful one is used and a
       warning printed)
    3. plots  x = MRT (ps),  y = g_max/g_min ratio

Error bars (optional, auto-detected from what the upstream scripts
actually write -- nothing here requires touching those scripts):
    - RDF side: compute_rdfs.py block-averages over --blocks blocks and
      writes "r,g(r),g_std" -- that 3rd column (std over blocks) is read
      as the uncertainty on g(r) and propagated into an uncertainty on
      the ratio g_max/g_min. Pass --rdf-n-blocks (the same number you
      used for --blocks) to convert that block std into a standard error
      of the mean (std/sqrt(n_blocks)) instead of using the raw block
      std; without it, the raw block std is used as-is.
    - MRT side: run_mrt_parallel.py's *_mrt_summary.csv has NO built-in
      uncertainty column (no block averaging, and the bi-exp/KWW fit
      covariance is computed but discarded). If a "<mrt_col>_std" /
      "_stderr" / "_err" / "_sem" column ever shows up there, it's used.
      Otherwise, for --mrt-col mrt_imm only, this script falls back to a
      proxy from the existing <tag>_convergence.csv file: the std of the
      last --conv-tail-points MRT-vs-more-data points, i.e. how much the
      direct-integral MRT estimate is still moving as more trajectory is
      used. This is a convergence proxy, NOT a formal statistical error
      -- it says nothing for mrt_bi/mrt_kww, since the convergence curve
      only re-evaluates the direct integral, not the fits. Control with
      --mrt-err-source {auto,column,convergence,none} (default auto).
    Points/sides without a detected uncertainty are simply plotted with
    no error bar on that axis (no crash, no fake zeros).

Figures produced (all in --outdir):
    mrt_vs_ratio.{png,pdf}                     linear-linear, no error bars
    mrt_vs_ratio_errorbars.{png,pdf}            linear-linear, with error bars
    mrt_vs_ratio_<category>.{png,pdf}           one per ion category present,
                                                 always ion-labeled

Styling uses mpltex's ACS decorator if available (falls back to plain
matplotlib automatically if the import fails or LaTeX isn't set up).

Usage:
    python plot_mrt_vs_ratio.py --rdf-dir results-rdf/PET-SOL-S-D3-nostress \\
                                 --mrt-dir result-mrt/PET-SOL-S-D3-nostress

    python plot_mrt_vs_ratio.py --rdf-dir results-rdf/modelA --mrt-dir result-mrt/modelA \\
        --mrt-col mrt_kww --label-points
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import linregress
from rdf_shell import first_shell_points

# y label / denominator name for each --ratio-def
RATIO_LABELS = {
    "gmin":  {"ratio_tex": r"$\Delta F$ ($k_\mathrm{B}T$)", "ratio_plain": "dF = ln(g_max/g_min) (kT)", "den": "g_min"},
    "ginfl": {"ratio_tex": r"$\ln[g_{\max}/g(r_{\mathrm{infl}})]$ ($k_\mathrm{B}T$)", "ratio_plain": "ln(g_max/g_infl) (kT)", "den": "g_infl"},
}
fsize = (1.85, 1.71)  # height is 1.8 (matched to plot_rdf_compare.py) minus 5%
try:
    import mpltex
    HAVE_MPLTEX = True
except Exception:
    HAVE_MPLTEX = False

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

CATEGORY_STYLE = {
    "alkali":         {"color": "#0077BB", "label": "Alkali"},
    "alkaline_earth": {"color": "#EE7733", "label": "Alkaline earth"},
    "halide":         {"color": "#009988", "label": "Halide"},
    "lanthanide":     {"color": "#CC3311", "label": "Lanthanide"},
    "other":          {"color": "#888888", "label": "Other"},
}
MARKER = "o"
MARKER_SIZE = 20

# Suffixes checked (in order) when looking for an uncertainty column
# for a given MRT column name in the *_mrt_summary.csv file.
MRT_ERR_SUFFIXES = ("_std", "_stderr", "_err", "_sem")


# --------------------------------------------------------------------------
# RDF side: load <ion>O.csv, find first peak/minimum -> ratio (+ error)
# --------------------------------------------------------------------------

def load_rdf_csv(path: Path):
    """Load an <ion>O.csv file.

    Returns (r, g, g_err) as numpy arrays, where g_err is None if the
    file only has 2 columns (r, g). If it has a 3rd column, that column
    is treated as the uncertainty on g(r).
    """
    if not path.is_file():
        print(f"    [SKIP] {path} not found")
        return None
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    r, g = arr[:, 0], arr[:, 1]
    g_err = arr[:, 2] if arr.shape[1] >= 3 else None
    return r, g, g_err


def discover_ions_rdf(rdf_dir: Path):
    """Ion folder names under rdf_dir that contain <Ion>O.csv."""
    ions = []
    for child in sorted(rdf_dir.iterdir()):
        if child.is_dir() and (child / f"{child.name}O.csv").exists():
            ions.append(child.name)
    return ions


def first_shell_peak_and_min(r, g, g_err=None, r_min: float = 1.0,
                              min_height: float = 1.05, prominence: float = 0.05):
    """Return (r_max, g_max, g_max_err, r_first_min, g_first_min, g_min_err)
    or None. g_max_err/g_min_err are None if g_err was not supplied."""
    mask = r >= r_min
    r_s, g_s = r[mask], g[mask]
    ge_s = g_err[mask] if g_err is not None else None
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

    g_max_err = ge_s[imax] if ge_s is not None else None
    g_min_err = ge_s[imin] if ge_s is not None else None
    return r_s[imax], g_s[imax], g_max_err, r_s[imin], g_s[imin], g_min_err


def ratio_error(g_max, g_max_err, g_min, g_min_err):
    """sigma(dF) of dF = ln(g_max/g_min) from the SE of the two values (first-order propagation,
    independent): sqrt((sg_max/g_max)^2 + (sg_min/g_min)^2) = sigma(ratio)/ratio."""
    if g_max_err is None or g_min_err is None:
        return None
    return float(np.sqrt((g_max_err / g_max) ** 2 + (g_min_err / g_min) ** 2))


def committee_sigma_dF(path, ratio_def, r_min, min_height, prominence):
    """std (ddof=1) over the committee members of W(r_min) - W(r_max), W = -ln g, read at the bins of
    the baseline's first peak / first minimum (same detection as the plotted dF). None if undefined."""
    if ratio_def != "gmin" or not path.is_file():
        return None
    z = np.load(path)
    r, g0, G = z["r"], z["g0"], z["g_ens"]            # G: (nbins, members)
    p = first_shell_points(r, g0, mode="gmin", r_min=r_min, min_height=min_height, prominence=prominence)
    if p is None:
        return None
    i, j = int(np.argmin(np.abs(r - p["r_max"]))), int(np.argmin(np.abs(r - p["r_den"])))
    if not (G[i] > 0).all() or not (G[j] > 0).all():
        return None
    return float(np.std(np.log(G[i]) - np.log(G[j]), ddof=1))   # W(r_min)-W(r_max) = ln g_max - ln g_min


def load_rdf_ratios(rdf_dir: Path, ions, r_min, min_height, prominence, rdf_n_blocks=None,
                    ratio_def="gmin", dF_err_source="committee", llpr_dir=None, llpr_suffix="-reweight-rdf.npz"):
    """Returns (ratios, ratio_errs): dicts ion -> value. ratio_errs[ion]
    is None where no uncertainty could be computed.

    g_std in <ion>O.csv (written by compute_rdfs.py) is the std over the
    --blocks block estimates. If rdf_n_blocks is given, it's converted to
    a standard error of the mean (std/sqrt(n)) before propagating into
    the ratio uncertainty; otherwise the raw block std is used as-is.
    """
    ratios = {}
    ratio_errs = {}
    for ion in sorted(ions):
        csv_path = rdf_dir / ion / f"{ion}O.csv"
        loaded = load_rdf_csv(csv_path)
        if loaded is None:
            continue
        r, g, g_err = loaded
        if g_err is not None and rdf_n_blocks:
            g_err = g_err / np.sqrt(rdf_n_blocks)
        peak = first_shell_points(r, g, mode=ratio_def, g_err=g_err, r_min=r_min,
                                  min_height=min_height, prominence=prominence)
        if peak is None:
            print(f"    [SKIP] {ion}: no clear first peak/{'minimum' if ratio_def == 'gmin' else 'inflection point'} found in RDF")
            continue
        r_max, g_max, g_max_err = peak["r_max"], peak["g_max"], peak["g_max_err"]
        r_den, g_den, g_den_err = peak["r_den"], peak["g_den"], peak["g_den_err"]
        den = RATIO_LABELS[ratio_def]["den"]
        if g_den <= 0:
            print(f"    [SKIP] {ion}: {den} <= 0, dF infinite")
            continue
        ratio = np.log(g_max / g_den)
        err = ratio_error(g_max, g_max_err, g_den, g_den_err) if dF_err_source == "sampling" else None
        if dF_err_source == "committee":
            err = committee_sigma_dF(llpr_dir / f"{ion}{llpr_suffix}", ratio_def, r_min, min_height, prominence)
        ratios[ion] = ratio
        ratio_errs[ion] = err
        err_str = f"  dF_err={err:.3f}" if err is not None else ""
        print(f"  [RDF] {ion:>3s}  r_max={r_max:.3f}  g_max={g_max:.3f}  "
              f"r_den={r_den:.3f}  {den}={g_den:.3f}  dF={ratio:.3f}{err_str}")
    return ratios, ratio_errs


# --------------------------------------------------------------------------
# MRT side: read the per-ion *_mrt_summary.csv files written by
# run_mrt_parallel.py (one small file per job -- no shared/aggregate
# file needs to be read, so this is unaffected by how the computation
# was parallelized)
# --------------------------------------------------------------------------

def find_mrt_error_col(df_columns, mrt_col):
    for suffix in MRT_ERR_SUFFIXES:
        cand = mrt_col + suffix
        if cand in df_columns:
            return cand
    return None


def summary_tag(summary_path: Path):
    """<tag>_mrt_summary.csv -> tag (matches run_mrt_parallel.py's naming)."""
    suffix = "_mrt_summary"
    stem = summary_path.stem
    return stem[: -len(suffix)] if stem.endswith(suffix) else stem


def mrt_convergence_error(summary_path: Path, mrt_col: str, n_tail: int):
    """Proxy MRT uncertainty from the sibling <tag>_convergence.csv that
    run_mrt_parallel.py already writes (time_ps, mrt_ps -- the
    direct-integral MRT recomputed with increasing amounts of
    trajectory). Only meaningful for mrt_col == 'mrt_imm': the
    convergence curve re-evaluates the direct integral only, not the
    bi-exp/KWW fits. Returns the std over the last n_tail points as a
    "how much is this still moving" proxy, or None if unavailable.
    This is NOT a formal statistical error bar.
    """
    if mrt_col != "mrt_imm":
        return None
    conv_path = summary_path.parent / f"{summary_tag(summary_path)}_convergence.csv"
    if not conv_path.is_file():
        return None
    try:
        conv = pd.read_csv(conv_path)
    except Exception:
        return None
    if "mrt_ps" not in conv.columns:
        return None
    tail = conv["mrt_ps"].dropna().tail(max(2, n_tail))
    if len(tail) < 2:
        return None
    return float(tail.std(ddof=1))


def load_mrt_values(mrt_dir: Path, mrt_col: str, ions=None,
                     mrt_err_source="auto", conv_tail_points=3):
    """Scan <mrt_dir>/<ion>/*_mrt_summary.csv. One file per job; with a
    single model per output folder there's normally exactly one summary
    file per ion. If more than one is found (e.g. several trajectory
    subfolders matched the same ion), the first successful one is used
    and a warning is printed.

    Returns (values, errs): dicts ion -> value. errs[ion] is None if no
    uncertainty could be determined. mrt_err_source controls how errs are
    found: "column" only looks for "<mrt_col>_std/_stderr/_err/_sem" in
    the summary CSV (currently never present -- run_mrt_parallel.py
    doesn't write one); "convergence" only uses the convergence-curve
    tail-std proxy (mrt_imm only); "auto" (default) tries column then
    convergence; "none" disables error lookup entirely.
    """
    values = {}
    errs = {}
    if not mrt_dir.is_dir():
        print(f"--mrt-dir not found: {mrt_dir}")
        sys.exit(1)

    ion_dirs = sorted(d for d in mrt_dir.iterdir() if d.is_dir())
    if ions:
        ion_dirs = [d for d in ion_dirs if d.name in ions]

    for ion_dir in ion_dirs:
        ion = ion_dir.name
        summary_files = sorted(ion_dir.glob("*_mrt_summary.csv"))
        if not summary_files:
            continue

        usable = []
        for f in summary_files:
            try:
                df = pd.read_csv(f)
            except Exception as e:
                print(f"  [WARN] could not read {f.name}: {e}")
                continue
            if df.empty:
                continue
            row = df.iloc[0]
            status = str(row.get("status", ""))
            if not status.startswith("ok"):
                print(f"  [SKIP] {f.name}: status={status}")
                continue
            if mrt_col not in df.columns or pd.isna(row[mrt_col]):
                print(f"  [SKIP] {f.name}: no value for '{mrt_col}'")
                continue

            err_val, err_src = None, None
            if mrt_err_source in ("auto", "column"):
                err_col = find_mrt_error_col(df.columns, mrt_col)
                if err_col and pd.notna(row[err_col]):
                    err_val, err_src = float(row[err_col]), f"column:{err_col}"
            if err_val is None and mrt_err_source in ("auto", "convergence"):
                conv_err = mrt_convergence_error(f, mrt_col, conv_tail_points)
                if conv_err is not None:
                    err_val, err_src = conv_err, f"convergence(tail={conv_tail_points})"

            usable.append((f.stem, float(row[mrt_col]), err_val, err_src))

        if not usable:
            continue
        if len(usable) > 1:
            tags = ", ".join(t for t, _, _, _ in usable)
            print(f"  [WARN] {ion}: {len(usable)} summary files found ({tags}) -- using the first")

        tag, val, err_val, err_src = usable[0]
        values[ion] = val
        errs[ion] = err_val
        err_str = f"  err={err_val:.3f} ps [{err_src}]" if err_val is not None else ""
        print(f"  [MRT] {ion:>3s}  {mrt_col}={val:.3f} ps{err_str}  (from {tag}.csv)")

    if not values:
        print(f"No usable *_mrt_summary.csv files found under {mrt_dir}/<ion>/")
        sys.exit(1)

    return values, errs


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def _axis_limits(ax, xs, ys, loglog):
    # "loglog" now means y-axis log, x-axis linear (semilogy) -- x is kept
    # linear regardless, per request.
    dx = (max(xs) - min(xs)) * 0.12 or 0.1
    ax.set_xlim(min(xs) - dx, max(xs) + dx)
    if loglog:
        ax.set_yscale("log")
        ypad = (max(ys) / min(ys)) ** 0.2
        ax.set_ylim(min(ys) / ypad, max(ys) * ypad)
    else:
        dy = (max(ys) - min(ys)) * 0.12 or 0.1
        ax.set_ylim(min(ys) - dy, max(ys) + dy)


RATIO_DEF = "gmin"        # set from --ratio-def in main(); selects y label and file names


def _out_prefix():
    return "mrt_vs_dF" if RATIO_DEF == "gmin" else "mrt_vs_dF_ginfl"


def _style_axes(ax, loglog, mrt_col):
    ax.set_xlabel(r"$\ln(\langle\tau\rangle/\mathrm{ps})$" if HAVE_MPLTEX else f"ln(MRT/ps) ({mrt_col})")
    lab = RATIO_LABELS[RATIO_DEF]
    ax.set_ylabel(lab["ratio_tex"] if HAVE_MPLTEX else lab["ratio_plain"])
    ax.grid(alpha=0.3, which="both" if loglog else "major")
    ax.minorticks_on()


def _add_linear_fit(ax, xs, ys, draw_line=True):
    """Ordinary-least-squares fit of ratio (y) vs. MRT (x), with R^2
    annotated in the lower-right corner (the panel label, if any, occupies
    the upper-left), and (if draw_line) the fit drawn as a dashed line
    behind the data points (zorder=2 vs. the points' zorder=3). The fit
    itself is always computed on the raw (linear-scale) values regardless
    of the axes' scale. On log-log axes a linear fit renders as a curve,
    not a straight segment, so the line is sampled densely (not just its
    two endpoints) and any portion where the fit goes <= 0 -- unplottable
    on a log axis -- is masked out (NaN) rather than left to matplotlib to
    join across the gap, which produced a bogus near-vertical artifact.
    Returns (slope, intercept, r_squared) for logging."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    fit = linregress(xs, ys)
    if draw_line:
        # Span the axes' current x-limits (edge to edge), not just the data
        # range, so the fit line runs across the whole plot.
        x_line = np.linspace(*ax.get_xlim(), 200)
        y_line = fit.intercept + fit.slope * x_line
        #y_line[y_line <= 0] = np.nan
        # Custom (short) dash pattern rather than the default "--" linestyle:
        # at this figure's small size the default dash period is long enough
        # that the line's endpoints can land in a gap, making it visually
        # look like the line stops short of the axes edge even though the
        # underlying data spans the full xlim (verified) -- a denser pattern
        # makes a dash reliably land at both ends.
        ax.plot(x_line, y_line, "k", lw=0.9, dashes=(3, 1.5), zorder=2)
    ax.text(0.96, 0.05, f"$R^2 = {fit.rvalue**2:.2f}$", transform=ax.transAxes,
            fontsize=8, va="bottom", ha="right")
    return fit.slope, fit.intercept, fit.rvalue ** 2


def _add_panel_label(ax, label):
    """Draw a bold (a)/(b)/(c)-style corner label in place of a per-panel
    title/caption, for assembling into a multi-panel composite figure."""
    if label:
        ax.text(0.04, 0.95, f"({label})", transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top", ha="left")


def _make_scatter(results, label_points, loglog, mrt_col, show_errorbars=False,
                   panel_label=None, outdir='.', name='test', formats=[],
                   show_fit=False, xlim=None, ylim=None):
    fig, ax = plt.subplots(figsize=fsize)
    seen_categories = set()
    for res in results:
        style = CATEGORY_STYLE[res["category"]]
        label = style["label"] if res["category"] not in seen_categories else None
        seen_categories.add(res["category"])

        if show_errorbars:
            xerr = res.get("mrt_err")
            yerr = res.get("dF_err")
            ax.errorbar(res["mrt"], res["dF"], xerr=xerr, yerr=yerr,
                        fmt=MARKER, color=style["color"], ecolor=style["color"],
                        markeredgecolor="k", markeredgewidth=0.4,
                        markersize=np.sqrt(MARKER_SIZE), elinewidth=0.8,
                        capsize=2, label=label, zorder=3)
        else:
            ax.scatter(res["mrt"], res["dF"], color=style["color"],
                       marker=MARKER, s=MARKER_SIZE, edgecolor="k", linewidth=0.4,
                       label=label, zorder=3)

        if label_points:
            ax.annotate(res["ion"], (res["mrt"], res["dF"]),
                        textcoords="offset points", xytext=(3, 2), fontsize=6)

    xs = [r["mrt"] for r in results]
    ys = [r["dF"] for r in results]
    _axis_limits(ax, xs, ys, loglog)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    _style_axes(ax, loglog, mrt_col)
    if show_fit and not loglog:
        slope, intercept, r2 = _add_linear_fit(ax, xs, ys)
        print(f"    [fit] {name}: dF = {slope:.4g}*ln(MRT/ps) + {intercept:.4g}  (R^2 = {r2:.4f})")
    _add_panel_label(ax, panel_label)

    handles, labels = ax.get_legend_handles_labels()
    if any(labels):
        pass
        #ax.legend(handles, labels, loc="best", frameon=False, fontsize=7)
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        outpath = outdir / f"{name}.{ext}"
        fig.savefig(outpath, bbox_inches="tight", dpi=300, transparent=False)
        print(f"-> Saved: {outpath}")
    return fig


if HAVE_MPLTEX:
    make_scatter = mpltex.acs_decorator(_make_scatter)
else:
    make_scatter = _make_scatter


def save_fig(fig, outdir: Path, name: str, formats):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        outpath = outdir / f"{name}.{ext}"
        fig.savefig(outpath, bbox_inches="tight", dpi=300, transparent=False)
        print(f"-> Saved: {outpath}")


def make_and_save(results, outdir, name, formats, mrt_col, label_points=False,
                   loglog=False, show_errorbars=False, no_save=False, panel_label=None,
                   show_fit=False, xlim=None, ylim=None):
    fig = make_scatter(results, label_points=label_points, loglog=loglog,
                        mrt_col=mrt_col, show_errorbars=show_errorbars,
                        panel_label=panel_label, outdir=outdir, name=name,
                       formats=formats, show_fit=show_fit, xlim=xlim, ylim=ylim)
    if not no_save:
        pass
        #save_fig(fig, outdir, name, formats)
    else:
        plt.figure(fig.number)
        plt.show()
    plt.close(fig)


def make_category_plots(results, outdir, formats, mrt_col, loglog=False, no_save=False,
                        show_errorbars=True):
    """One figure per ion category present in `results`, always with ion
    labels on (regardless of the global --label-points flag). Error bars
    are drawn per point wherever ratio_err/mrt_err were found for that
    ion (same graceful per-point fallback as the combined error-bar
    plot); points lacking an uncertainty are simply drawn without one."""
    by_cat = {}
    for res in results:
        by_cat.setdefault(res["category"], []).append(res)

    for cat, cat_results in sorted(by_cat.items()):
        if not cat_results:
            continue
        name = f"{_out_prefix()}_{cat}" + ("_loglog" if loglog else "")
        n_derr = sum(1 for r in cat_results if r.get("dF_err") is not None)
        n_merr = sum(1 for r in cat_results if r.get("mrt_err") is not None)
        print(f"\nPlotting category '{cat}' ({len(cat_results)} ion(s)): "
              f"{[r['ion'] for r in cat_results]}"
              f"  [{n_derr}/{len(cat_results)} dF err, {n_merr}/{len(cat_results)} mrt err]")
        make_and_save(cat_results, outdir, name, formats, mrt_col,
                      label_points=True, loglog=loglog, show_errorbars=show_errorbars,
                      no_save=no_save, show_fit=True)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Scatter MRT vs g_max/g_min (first RDF shell), colored by ion category.")
    parser.add_argument("--rdf-dir", required=True,
                         help="RDF results folder, layout <ion>/<ion>O.csv")
    parser.add_argument("--mrt-dir", required=True,
                         help="MRT results folder, layout <ion>/<tag>_mrt_summary.csv "
                              "(as produced by run_mrt_parallel.py)")
    parser.add_argument("--ions", nargs="*", default=None,
                         help="Restrict to these ions (default: autodiscover from --rdf-dir, "
                              "intersected with ions found in --mrt-dir)")
    parser.add_argument("--mrt-col", default="mrt_imm",
                         choices=["mrt_imm", "mrt_bi", "mrt_kww"],
                         help="Which MRT column to use from mrt_results.csv (default: mrt_imm)")
    parser.add_argument("--extra-category", action="append", default=[],
                         metavar="SYMBOL:CATEGORY",
                         help="Add/override an ion's category, e.g. Y:lanthanide. Repeatable.")
    parser.add_argument("--r-min", type=float, default=1.0,
                         help="Ignore r below this when searching for the first RDF peak. "
                              "Default: 1.0 A")
    parser.add_argument("--min-height", type=float, default=1.05,
                         help="Minimum g(r) height to count as a real peak. Default: 1.05")
    parser.add_argument("--prominence", type=float, default=0.05,
                         help="Minimum peak/valley prominence for scipy.find_peaks. Default: 0.05")
    parser.add_argument("--outdir", default="plots",
                         help="Output folder (default: ./plots)")
    parser.add_argument("--formats", nargs="*", default=["png", "pdf"],
                         help="Output file formats (default: png pdf)")
    parser.add_argument("--no-save", action="store_true",
                         help="Show plots interactively instead of saving")
    parser.add_argument("--label-points", action="store_true",
                         help="Annotate each point with its ion symbol (main combined plots only; "
                              "per-category plots are always labeled)")
    parser.add_argument("--no-errorbar-plot", action="store_true",
                         help="Skip the extra plot(s) with error bars")
    parser.add_argument("--no-category-plots", action="store_true",
                         help="Skip the extra per-ion-category plot(s)")
    parser.add_argument("--rdf-n-blocks", type=int, default=None,
                         help="Number of blocks used when running compute_rdfs.py (its --blocks). "
                              "If given, converts the g_std column (block std) into a standard "
                              "error of the mean before propagating it into the ratio error. "
                              "Default: use the raw block std as-is.")
    parser.add_argument("--ratio-def", choices=["gmin", "ginfl"], default="gmin",
                         help="denominator of the sharpness ratio: g at the first minimum "
                              "(gmin, default) or g at the first inflection point = the MRT shell "
                              "cutoff (ginfl; output files get a '_ginfl' infix)")
    parser.add_argument("--dF-err-source", default="committee", choices=["committee", "sampling", "none"],
                         help="y error bar of dF: LLPR committee sigma (default, needs --llpr-dir), "
                              "scan.py block SE propagated (sampling) or none")
    parser.add_argument("--llpr-dir", default=None,
                         help="folder of the rdf_cov_reweight_F.py files <Ion><--llpr-suffix> (one model)")
    parser.add_argument("--llpr-suffix", default="-reweight-rdf.npz")
    parser.add_argument("--mrt-err-source", default="auto",
                         choices=["auto", "column", "convergence", "none"],
                         help="Where to get the MRT uncertainty from (default: auto = try an "
                              "explicit <mrt_col>_std/_err column first, then fall back to the "
                              "convergence-curve proxy for --mrt-col mrt_imm)")
    parser.add_argument("--conv-tail-points", type=int, default=3,
                         help="Number of trailing points of <tag>_convergence.csv used for the "
                              "convergence-based MRT uncertainty proxy (default: 3)")
    parser.add_argument("--panel-label", default=None,
                         help="Draw a bold (X) corner label on the combined plot(s), "
                              "e.g. 'a', for assembling into a multi-panel composite figure. "
                              "Default: no label (unchanged behavior).")
    args = parser.parse_args()
    global RATIO_DEF
    RATIO_DEF = args.ratio_def
    if args.dF_err_source == "committee":
        if args.llpr_dir is None or not Path(args.llpr_dir).is_dir():
            parser.error("--dF-err-source committee needs --llpr-dir (folder of the simpleF npz files)")
        if args.ratio_def != "gmin":
            parser.error("committee error is only implemented for --ratio-def gmin (use --dF-err-source sampling)")

    category_of = dict(CATEGORY_OF)
    for spec in args.extra_category:
        if ":" not in spec:
            parser.error(f"--extra-category must be SYMBOL:CATEGORY, got '{spec}'")
        sym, cat = spec.split(":", 1)
        if cat not in CATEGORY_STYLE:
            parser.error(f"Unknown category '{cat}' (valid: "
                         + ", ".join(k for k in CATEGORY_STYLE if k != "other") + ")")
        category_of[sym] = cat

    rdf_dir = Path(args.rdf_dir).resolve()
    mrt_dir = Path(args.mrt_dir).resolve()
    if not rdf_dir.is_dir():
        parser.error(f"--rdf-dir not found: {rdf_dir}")
    if not mrt_dir.is_dir():
        parser.error(f"--mrt-dir not found: {mrt_dir}")

    ions_rdf = args.ions if args.ions else discover_ions_rdf(rdf_dir)
    if not ions_rdf:
        print(f"No ions found under {rdf_dir} (looked for <ion>/<ion>O.csv).")
        sys.exit(1)

    print("Loading RDF first-shell ratios...")
    ratios, dF_errs = load_rdf_ratios(rdf_dir, ions_rdf, args.r_min, args.min_height,
                                          args.prominence, rdf_n_blocks=args.rdf_n_blocks,
                                          ratio_def=args.ratio_def, dF_err_source=args.dF_err_source,
                                          llpr_dir=Path(args.llpr_dir) if args.llpr_dir else None,
                                          llpr_suffix=args.llpr_suffix)

    print("\nLoading MRT values...")
    mrt_values, mrt_errs = load_mrt_values(mrt_dir, args.mrt_col, args.ions,
                                            mrt_err_source=args.mrt_err_source,
                                            conv_tail_points=args.conv_tail_points)

    common_ions = sorted(set(ratios) & set(mrt_values))
    only_rdf = sorted(set(ratios) - set(mrt_values))
    only_mrt = sorted(set(mrt_values) - set(ratios))
    if only_rdf:
        print(f"\n[NOTE] ions with an RDF dF but no MRT match: {only_rdf}")
    if only_mrt:
        print(f"[NOTE] ions with an MRT value but no RDF match: {only_mrt}")
    if not common_ions:
        print("No ions in common between RDF and MRT results -- nothing to plot.")
        sys.exit(1)

    results = []
    for ion in common_ions:
        cat = category_of.get(ion, "other")
        results.append({
            "ion": ion, "category": cat,
            "dF": ratios[ion], "dF_err": dF_errs.get(ion),
            "mrt": np.log(mrt_values[ion]),
            "mrt_err": mrt_errs[ion] / mrt_values[ion] if mrt_errs.get(ion) is not None else None,
        })

    n_with_dF_err = sum(1 for r in results if r["dF_err"] is not None)
    n_with_mrt_err = sum(1 for r in results if r["mrt_err"] is not None)
    print(f"\nPlotting {len(results)} ion(s): {[r['ion'] for r in results]}")
    print(f"  ({n_with_dF_err}/{len(results)} have a dF uncertainty, "
          f"{n_with_mrt_err}/{len(results)} have an MRT uncertainty)")

    outdir = Path(args.outdir).resolve()

    # Original combined plots (no error bars)
    make_and_save(results, outdir, _out_prefix(), args.formats, args.mrt_col,
                  label_points=args.label_points, loglog=False, no_save=args.no_save,
                  show_fit=True, panel_label=args.panel_label)

    # (a) Combined plots with error bars
    if not args.no_errorbar_plot:
        if n_with_dF_err == 0 and n_with_mrt_err == 0:
            print("\n[NOTE] No uncertainty columns detected on either axis "
                  "-- skipping error-bar plots (nothing to draw).")
        else:
            make_and_save(results, outdir, _out_prefix() + "_errorbars", args.formats, args.mrt_col,
                          label_points=args.label_points, loglog=False,
                          show_errorbars=True, no_save=args.no_save, show_fit=True,
                          panel_label=args.panel_label)

    # (b) One plot per ion category, always ion-labeled, with error bars
    # wherever available (controlled by the same --no-errorbar-plot flag
    # used for the combined error-bar plots above)
    if not args.no_category_plots:
        cat_show_err = not args.no_errorbar_plot and (n_with_dF_err > 0 or n_with_mrt_err > 0)
        make_category_plots(results, outdir, args.formats, args.mrt_col,
                            loglog=False, no_save=args.no_save,
                            show_errorbars=cat_show_err)

    # (c) Combined linear plot restricted to alkali/alkaline-earth/halide
    # (excludes lanthanides): those three categories cover a much narrower
    # ratio range than the lanthanides, so on their own the linear-fit/R^2
    # (which only makes sense on linear axes -- see the log-log plots
    # above) is actually legible instead of being dominated by the
    # lanthanides' much larger values.
    non_lanthanide = [r for r in results if r["category"] in
                       ("alkali", "alkaline_earth", "halide")]
    if non_lanthanide:
        show_err = not args.no_errorbar_plot and (n_with_dF_err > 0 or n_with_mrt_err > 0)
        make_and_save(non_lanthanide, outdir, _out_prefix() + "_no_lanthanide", args.formats,
                      args.mrt_col, label_points=args.label_points, loglog=False,
                      show_errorbars=show_err, no_save=args.no_save, show_fit=True)


if __name__ == "__main__":
    main()
