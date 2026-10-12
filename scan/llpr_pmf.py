"""
Shared helpers for the PMF plots (plot-llpr-parity-{wmax,wmin,df}.py, plot_pmf_compare.py,
plot_pmf_members.py). Input: the simpleF files of rdf_cov_reweight_F.py (keys r, g0, g_ens (nb,M),
counts).

    W(r) = -ln g(r)         potential of mean force in units of k_B T  (nan where g = 0)

With --method cumulant1 the member curves are g_i = g0 exp(-beta dW_i) > 0, so every member has a
finite PMF wherever the baseline has counts; the member shift is W_i - W_0 = -ln(g_i / g0).

First-shell PMF observables, read at FIXED bins taken from the baseline g0 (detection of
llpr_observable_parity.observables, the same as the MRT shell cutoff):
    w_max  W(r_max)            well at the first RDF peak
    w_min  W(r_min)            top of the barrier at the first RDF minimum
    dF     W(r_min) - W(r_max) = ln(g_max / g_min) = barrier in k_B T (MRT ~ exp(dF))
"""
import numpy as np

import llpr_observable_parity as op

KEYS = ("w_max", "w_min", "dF")


def pmf(g):
    g = np.asarray(g, float)
    return np.where(g > 0, -np.log(np.where(g > 0, g, 1.0)), np.nan)


def load(path):
    z = np.load(path)
    return dict(r=z["r"], g0=z["g0"], w0=pmf(z["g0"]), W=pmf(z["g_ens"].T),
                counts=z["counts"], z=z)


def committee_sigma_w(d, min_counts=1):
    """std (ddof=1) over the members of W_i(r); nan in bins with fewer than min_counts pairs."""
    s = np.nanstd(d["W"], axis=0, ddof=1)
    return np.where(d["counts"] >= min_counts, s, np.nan)


def shell_bins(d):
    """(i_max, i_min) bin indices of the first peak and first minimum of the baseline, or None."""
    o = op.observables(d["r"], d["g0"])
    if o is None:
        return None
    r = d["r"]
    return int(np.argmin(np.abs(r - o["r_max"]))), int(np.argmin(np.abs(r - o["r_min"])))


def observables_w(d, bins):
    """(baseline values, member values (M,)) of each key in KEYS at the fixed bins."""
    i, j = bins
    base = {"w_max": d["w0"][i], "w_min": d["w0"][j]}
    mem = {"w_max": d["W"][:, i], "w_min": d["W"][:, j]}
    base["dF"], mem["dF"] = base["w_min"] - base["w_max"], mem["w_min"] - mem["w_max"]
    return base, mem


def load_sampling_se(blocks_dir, ion, r_target):
    """scan.py sampling SE of g on r_target (g_std column of <ion>O.csv over its N block RDFs / sqrt(N)),
    or None. Same definition as plot_committee_members.load_sampling_se."""
    from pathlib import Path
    f = Path(blocks_dir) / ion / f"{ion}O.csv"
    nb = len(list((Path(blocks_dir) / ion).glob(f"{ion}O_block*.csv")))
    if not f.is_file() or nb < 2:
        return None
    arr = np.loadtxt(f, delimiter=",", skiprows=1)
    return np.interp(r_target, arr[:, 0], arr[:, 2] / np.sqrt(nb)) if arr.shape[1] >= 3 else None


def sampling_sigma_w(d, se_g):
    """first-order sigma_W = SE(g) / g of the baseline (nan where g = 0 or no SE)."""
    if se_g is None:
        return None
    return np.where(d["g0"] > 0, se_g / np.where(d["g0"] > 0, d["g0"], 1.0), np.nan)


def ylim_pmf(d, r_lo, r_hi, y_span):
    """(lo, hi) of the PMF window: from the well minus a margin to the highest finite W after the well, capped at y_span."""
    sel = (d["r"] >= r_lo) & (d["r"] <= r_hi) & np.isfinite(d["w0"])
    w, r = d["w0"][sel], d["r"][sel]
    lo = w.min()
    hi = w[r >= r[np.argmin(w)]].max()
    return lo - 0.5, min(hi, lo + y_span) + 0.5
