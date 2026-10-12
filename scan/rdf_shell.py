"""
First-shell peak / denominator detection shared by the ratio plots
(plot-mrt-rdf.py, result/plot-gmaxgmin-argmax*.py).

    mode "gmin"   denominator g(r) at the first local minimum after the first peak
                  (raw g, scipy find_peaks with a prominence threshold)
    mode "ginfl"  denominator g(r) at the first inflection point after the first
                  peak, i.e. the MRT shell cutoff of mrt-scan-inflection.py:
                  g is Gaussian-smoothed (sigma = 0.08 A), the first peak is found
                  on the smoothed curve, the inflection is the first sign change
                  of d2g/dr2 after it. g_max is the raw g at that peak bin and
                  g_den the smoothed g at r_infl (linear interpolation).

The two helpers of the MRT script (_smooth_rdf, _first_inflection_after_peak) are
loaded straight from mrt-scan-inflection.py (only those function definitions are
executed, so none of that script's imports/side effects), keeping a single source
of truth for the cutoff definition.
"""
import ast
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

_MRT = Path(__file__).resolve().with_name("mrt-scan-inflection.py")


def _load_mrt_helpers():
    tree = ast.parse(_MRT.read_text())
    wanted = {"_smooth_rdf", "_first_inflection_after_peak"}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    if {n.name for n in body} != wanted:
        raise RuntimeError(f"could not find {wanted} in {_MRT}")
    ns = {"np": np}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(_MRT), "exec"), ns)
    return ns["_smooth_rdf"], ns["_first_inflection_after_peak"]


_smooth_rdf, _first_inflection_after_peak = _load_mrt_helpers()

LABELS = {
    "gmin": {"ratio_tex": r"$g_{\max}/g_{\min}$", "ratio_plain": "g_max / g_min",
             "den": "g_min", "tag": "gmax_gmin"},
    "ginfl": {"ratio_tex": r"$g_{\max}/g(r_{\mathrm{infl}})$", "ratio_plain": "g_max / g(r_infl)",
              "den": "g_infl", "tag": "gmax_ginfl"},
}


def first_shell_points(r, g, mode="gmin", g_err=None, r_min=1.0, min_height=1.05,
                       prominence=0.05, smooth_sigma=0.08):
    """dict(r_max, g_max, g_max_err, r_den, g_den, g_den_err) or None.
    *_err are None if g_err is None. r_den is r at the first minimum ("gmin") or
    at the inflection point ("ginfl")."""
    if mode not in LABELS:
        raise ValueError(f"mode must be one of {list(LABELS)}, got {mode!r}")
    m = r >= r_min
    r_s, g_s = r[m], g[m]
    ge_s = g_err[m] if g_err is not None else None
    if len(r_s) < 3:
        return None
    if mode == "gmin":
        peaks, _ = find_peaks(g_s, height=min_height, prominence=prominence)
        if len(peaks) == 0:
            return None
        imax = peaks[0]
        mins, _ = find_peaks(-g_s[imax:], prominence=prominence)
        if len(mins) == 0:
            return None
        iden = imax + mins[0]
        return dict(r_max=r_s[imax], g_max=g_s[imax],
                    g_max_err=ge_s[imax] if ge_s is not None else None,
                    r_den=r_s[iden], g_den=g_s[iden],
                    g_den_err=ge_s[iden] if ge_s is not None else None)
    # ginfl
    gs = _smooth_rdf(r, g, smooth_sigma)[m]
    peaks, _ = find_peaks(gs, height=min_height, prominence=prominence)
    if len(peaks) == 0:
        return None
    imax = peaks[0]
    _, r_inf = _first_inflection_after_peak(r_s, gs, imax)
    if r_inf is None:
        return None
    return dict(r_max=r_s[imax], g_max=g_s[imax],
                g_max_err=ge_s[imax] if ge_s is not None else None,
                r_den=float(r_inf), g_den=float(np.interp(r_inf, r_s, gs)),
                g_den_err=float(np.interp(r_inf, r_s, ge_s)) if ge_s is not None else None)
