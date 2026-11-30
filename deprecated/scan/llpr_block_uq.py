#!/usr/bin/env python3
"""
Sampling uncertainty (block averaging / leave-one-block-out jackknife) for the
LLPR-reweighted first-shell observables.

Needs <Ion><suffix> npz files written by `reweight.py --n-blocks B`: besides the usual
curves they hold the raw estimator sums of B CONTIGUOUS blocks of the analysed frames
(block_n/a/h/h2/ah/ah2/w/w2/wa, h_shift, beta). Because the sums are additive, every
estimator (linear Eq. 24, cumulant1/2, exact Eq. 22) can be recomputed on any union of
blocks, in particular on the B leave-one-block-out sets; for a statistic theta the
jackknife standard error is

    se(theta) = sqrt( (B-1)/B * sum_b (theta_(-b) - mean_b theta_(-b))^2 ).

It captures the finite-sampling noise of the baseline observables (the mean-level
error), of the committee spread sigma_LLPR(O) (members' own peak/minimum detection, or
the fixed-bin first-order propagation for ratios), and of ratios of these.

    python llpr_block_uq.py --dir llpr-result/PET-SOL-S-nostress --suffix=-reweight-rdf.npz

writes a per-ion table (value, jackknife se) to --out. The parity plot reads the same
functions (plot-llpr-uncertainty-parity.py --blocks).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rdf_shell import first_shell_points  # noqa: E402

KEYS_SUMS = ("n", "a", "h", "h2", "ah", "ah2", "w", "w2", "wa")


def load(path):
    d = np.load(path)
    if "block_n" not in d.files:
        raise ValueError(f"{path} has no block sums; run reweight.py with --n-blocks B")
    return {k: d[k] for k in d.files}


def curves(d, idx, mode="linear", min_counts=500):
    """(g0 (K,), G (M,K)) from the blocks `idx` (list of block numbers)."""
    idx = list(idx)
    S = {k: d[f"block_{k}"][idx].sum(0) for k in KEYS_SUMS}
    beta = float(d["beta"])
    n = S["n"]
    ma = S["a"] / n
    mh = S["h"] / n
    A_tot = d["block_a"].sum(0)
    n_tot = d["block_n"].sum()
    norm = np.where(A_tot > 0, d["rdf_baseline"] * n_tot / np.where(A_tot > 0, A_tot, 1.0), 0.0)
    g0 = ma * norm
    ma1 = np.where(ma > 0, ma, 1.0)
    if mode == "linear":
        cov = S["ah"] / n - np.outer(mh, ma)
        fac = np.where(ma > 0, 1 - beta * cov / ma1, 1.0)
    elif mode == "exact":
        fac = np.where(ma > 0, (S["wa"] / S["w"][:, None]) / ma1, 1.0)
    elif mode in ("cumulant1", "cumulant2"):
        sa = S["a"]
        sa1 = np.where(sa > 0, sa, 1.0)
        m1 = S["ah"] / sa1
        cond = m1 - mh[:, None]
        lr = -beta * cond
        if mode == "cumulant2":
            var_c = S["ah2"] / sa1 - m1 ** 2
            var_h = S["h2"] / n - mh ** 2
            lr = lr + 0.5 * beta ** 2 * (var_c - var_h[:, None])
        fac = np.where(sa >= min_counts, np.exp(lr), 1.0)
    else:
        raise ValueError(mode)
    return g0, g0[None, :] * fac


def _shell(r, g, mode):
    p = first_shell_points(r, g, mode=mode)
    return p


def fixed_bin_ratio_sigma(r, g0, G, mode):
    """First-order sigma of R = g_max / g_den at the baseline's peak bin and denominator
    position (fixed for all members), with the covariance of the two values over the
    members. mode "gmin": g_den = g at the first minimum bin; "ginfl": smoothed g at the
    inflection radius. Returns (R, sigma_R) or None if undefined (g_den <= 0)."""
    p = first_shell_points(r, g0, mode=mode)
    if p is None:
        return None
    jp = int(np.argmin(np.abs(r - p["r_max"])))
    if mode == "gmin":
        jm = int(np.argmin(np.abs(r - p["r_den"])))
        gx, gn = g0[jp], g0[jm]
        gd = G[:, jm]
    else:
        from rdf_shell import _smooth_rdf
        gx = g0[jp]
        gn = p["g_den"]
        gd = np.array([np.interp(p["r_den"], r, _smooth_rdf(r, g, 0.08)) for g in G])
    if gn <= 0:
        return None
    S = np.cov(np.vstack([G[:, jp], gd]))
    grad = np.array([1.0 / gn, -gx / gn ** 2])
    return gx / gn, float(np.sqrt(grad @ S @ grad))


def observables_bundle(r, g0, G):
    """Scalars for one set of curves; None entries where undefined."""
    out = {}
    for mode, den in (("gmin", "g_min"), ("ginfl", "g_infl")):
        p = first_shell_points(r, g0, mode=mode)
        if p is None:
            continue
        out["g_max"] = p["g_max"]
        out[den] = p["g_den"]
        out[f"R_{mode}"] = p["g_max"] / p["g_den"] if p["g_den"] > 0 else None
        mem = [first_shell_points(r, g, mode=mode) for g in G]
        mem = [m for m in mem if m]
        if len(mem) >= 3:
            out[f"sigma_{den}"] = float(np.std([m["g_den"] for m in mem], ddof=1))
            out["sigma_g_max_" + mode] = float(np.std([m["g_max"] for m in mem], ddof=1))
        fb = fixed_bin_ratio_sigma(r, g0, G, mode)
        out[f"sigma_R_{mode}"] = fb[1] if fb else None
    return out


def jackknife(d, fn, mode="linear", min_counts=500):
    """(full, se): full = fn(all blocks) and the leave-one-block-out jackknife se, for a
    function fn(r, g0, G) -> dict of scalars."""
    r = d["r"]
    B = len(d["block_n"])
    full = fn(r, *curves(d, range(B), mode, min_counts))
    loo = [fn(r, *curves(d, [b for b in range(B) if b != c], mode, min_counts)) for c in range(B)]
    se = {}
    for k in full:
        v = np.array([x.get(k) if x.get(k) is not None else np.nan for x in loo], dtype=float)
        se[k] = float(np.sqrt((B - 1) / B * np.sum((v - np.nanmean(v)) ** 2))) if np.isfinite(v).all() else None
    return full, se


def parity_uq(path_mad, path_sol, ratio="gmin", mode="linear"):
    """Sampling errors for the ratio parity point of one ion (relative to R_SOL):
         x = sigma_R(MAD members, fixed bins) / R_SOL      y = |R_SOL - R_MAD| / R_SOL
    Returns dict(x, y, x_se, y_se, R_mad, R_sol, ...) or None when undefined."""
    dm, ds = load(path_mad), load(path_sol)
    key_R, key_s = f"R_{ratio}", f"sigma_R_{ratio}"
    fm, sem = jackknife(dm, lambda r, g0, G: observables_bundle(r, g0, G), mode)
    fs, ses = jackknife(ds, lambda r, g0, G: observables_bundle(r, g0, G), mode)
    Rm, Rs, sg = fm.get(key_R), fs.get(key_R), fm.get(key_s)
    if None in (Rm, Rs, sg) or sem.get(key_R) is None or ses.get(key_R) is None or sem.get(key_s) is None:
        return None
    x, y = sg / Rs, abs(Rs - Rm) / Rs
    x_se = x * np.hypot(sem[key_s] / sg, ses[key_R] / Rs)
    y_se = np.hypot(sem[key_R] / Rs, Rm * ses[key_R] / Rs ** 2)
    return dict(x=x, y=y, x_se=float(x_se), y_se=float(y_se), R_mad=Rm, R_sol=Rs,
                R_mad_se=sem[key_R], R_sol_se=ses[key_R], sigma_R=sg, sigma_R_se=sem[key_s])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True)
    p.add_argument("--suffix", default="-reweight-rdf.npz")
    p.add_argument("--mode", default="linear", choices=["linear", "exact", "cumulant1", "cumulant2"])
    p.add_argument("--ions", nargs="*", default=None)
    p.add_argument("--out", default=None, help="csv path (default: <dir>/block_uq_<mode>.csv)")
    a = p.parse_args()
    if not a.suffix.startswith(("-", "_")):
        a.suffix = "-" + a.suffix
    mdir = Path(a.dir)
    ions = a.ions or sorted(f.name[: -len(a.suffix)] for f in mdir.glob(f"*{a.suffix}"))
    rows = []
    for ion in ions:
        try:
            d = load(mdir / f"{ion}{a.suffix}")
        except Exception as e:                       # noqa: BLE001
            print(f"[SKIP] {ion}: {e}")
            continue
        full, se = jackknife(d, observables_bundle, a.mode)
        B = len(d["block_n"])
        print(f"\n{ion}  ({B} blocks, mode {a.mode})")
        for k in sorted(full):
            v, e = full[k], se[k]
            print(f"   {k:18s} {('None' if v is None else f'{v:.5g}'):>12s}  +- {('None' if e is None else f'{e:.3g}')}")
            rows.append((ion, k, v, e))
    out = Path(a.out) if a.out else mdir / f"block_uq_{a.mode}.csv"
    with open(out, "w") as f:
        f.write("ion,quantity,value,jackknife_se\n")
        for ion, k, v, e in rows:
            f.write(f"{ion},{k},{'' if v is None else v},{'' if e is None else e}\n")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
