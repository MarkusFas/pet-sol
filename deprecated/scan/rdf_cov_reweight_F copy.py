#!/usr/bin/env python
"""Reweight g(r) of a sampling potential V to each committee member V_k.

ΔV_{t,k} = E_{t,k} - Vbar_t, with Vbar = stored `energy` or the committee mean.
Per frame t and r-bin b: n_t(b) = number of ion-partner pairs.
Expected pairs per frame under member k:
  exact     : sum_t n_t(b) w_tk / sum_t w_tk,           w = exp(-beta dV)
  linear    : c0 - beta * Cov_t(n_t(b), dV_tk)          (can go negative)
  cumulant1 : c0 * exp(-beta (k1_k(b) - kbar_k))
  cumulant2 : cumulant1 * exp(+beta^2/2 (k2_k(b) - kbar2_k))
with k_n(b) the pair-weighted cumulants of dV in bin b, kbar the frame-averaged ones.
"""
import argparse
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

KB = 8.617333262e-5  # eV/K


# ---------------------------------------------------------------- dump reader
def read_dump(path, start, stop, stride):
    """Yield (timestep, box_lengths, column_names, rows) for selected frames."""
    with open(path) as f:
        i = -1
        while True:
            if not f.readline():                       # ITEM: TIMESTEP
                return
            step = int(f.readline())
            f.readline(); nat = int(f.readline())      # ITEM: NUMBER OF ATOMS
            f.readline()                               # ITEM: BOX BOUNDS
            lohi = np.array([f.readline().split()[:2] for _ in range(3)], float)
            cols = f.readline().split()[2:]            # ITEM: ATOMS <cols>
            i += 1
            if stop is not None and i >= stop:
                return
            if i < start or (i - start) % stride:
                for _ in range(nat):
                    f.readline()
                continue
            rows = [f.readline().split() for _ in range(nat)]
            yield step, lohi[:, 1] - lohi[:, 0], cols, rows


# ------------------------------------------------------------ pair histograms
def pair_counts(a):
    n, steps, vols, edges = [], [], [], None
    same = a.ion == a.partner
    for step, box, cols, rows in read_dump(a.dump, a.start, a.stop, a.stride):
        ci = cols.index("element") if "element" in cols else cols.index("type")
        ix = [cols.index(c) for c in (("xu", "yu", "zu") if "xu" in cols else ("x", "y", "z"))]
        sp = np.array([r[ci] for r in rows])
        pos = np.array([[r[k] for k in ix] for r in rows], float)
        pi, pp = pos[sp == a.ion], pos[sp == a.partner]
        if edges is None:
            rmax = a.rmax if a.rmax is not None else box.min() / 2
            edges = np.linspace(0.0, rmax, a.nbins + 1)
            n_ion, n_par = len(pi), len(pp)
        cnt = np.zeros(a.nbins)
        for k in range(0, len(pi), 256):               # chunk over ions to limit memory
            d = pi[k:k + 256, None, :] - pp[None, :, :]
            d -= box * np.round(d / box)               # minimum image (orthorhombic)
            r = np.sqrt((d * d).sum(-1)).ravel()
            if same:
                r = r[r > 1e-8]                        # drop self pairs
            cnt += np.histogram(r, bins=edges)[0]
        n.append(cnt); steps.append(step); vols.append(np.prod(box))
    return np.array(n), np.array(steps), edges, n_ion, n_par, np.mean(vols)


# ----------------------------------------------------------------- reweighting
def smooth(x, sig):
    return gaussian_filter1d(x, sig, axis=0, mode="nearest") if sig > 0 else x


def reweight(n, dV, beta, method, min_counts, sig):
    """n: (F, nb) pair counts; dV: (F, M). Returns c0 (nb,), c (nb, M) = pairs per frame."""
    F = len(n)
    nf = n.astype(float)
    Nb = nf.sum(0)
    Nbs = smooth(Nb, sig)
    c0 = Nbs / F
    kbar = dV.mean(0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if method == "exact":
            w = np.exp(-beta * (dV - dV.min(0)))       # per-member shift cancels in the ratio
            c = smooth(nf.T @ w, sig) / w.sum(0)
        elif method == "linear":
            S1 = smooth(nf.T @ dV, sig)
            c = c0[:, None] - beta * (S1 / F - c0[:, None] * kbar)
        else:
            Nsafe = np.maximum(Nbs, 1e-12)[:, None]
            k1 = smooth(nf.T @ dV, sig) / Nsafe
            expo = -beta * (k1 - kbar)
            if method == "cumulant2":
                k2 = smooth(nf.T @ dV**2, sig) / Nsafe - k1**2
                expo += 0.5 * beta**2 * (k2 - dV.var(0))
            c = c0[:, None] * np.exp(expo)
    low = Nb < min_counts
    c[low] = c0[low, None]                             # sparse bins stay at baseline
    return c0, c

def cache_ok(path, key):
    if not Path(path).exists():
        return False
    h = np.load(path)
    return "key" in h.files and str(h["key"]) == key
# ------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True, help="LAMMPS dump (orthorhombic, id/element-or-type/xu yu zu columns)")
    p.add_argument("--npz", required=True, help="npz with energy_ensemble (F,M), energy (F,) [, frame_index, timestep]")
    p.add_argument("--ion", required=True, help="element symbol of group 1, e.g. Na")
    p.add_argument("--partner", default="O", help="element symbol of group 2 (default O)")
    p.add_argument("--temperature", type=float, required=True, help="K (energies in eV)")
    p.add_argument("--nbins", type=int, default=200)
    p.add_argument("--rmax", type=float, default=None, help="default: box.min()/2 of the first frame")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--method", choices=["linear", "exact", "cumulant1", "cumulant2"], default="cumulant1")
    p.add_argument("--min-counts", type=float, default=1, help="bins with fewer pairs stay at baseline")
    p.add_argument("--ref", choices=["energy", "mean"], default="energy",
                   help="reference potential Vbar: stored `energy` (default) or the per-frame ensemble mean (i-PI)")
    p.add_argument("--smooth", type=float, default=0.0, help="Gaussian smoothing of the counts in Angstrom")
    p.add_argument("--n-blocks", type=int, default=0, help="also save contiguous block sums")
    p.add_argument("--out", required=True, help="output npz")
    p.add_argument("--cache", default=None, help="histogram cache (default <out>_hist.npz)")
    p.add_argument("--rebin", action="store_true", help="recompute the histograms even if the cache exists")
    a = p.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    a.cache = a.cache or str(out.with_suffix("")) + "_hist.npz"

    # 1. pair counts per frame (cached)
    key = repr((a.dump, a.ion, a.partner, a.nbins, a.rmax, a.start, a.stop, a.stride))
    if cache_ok(a.cache, key) and not a.rebin:
        h = np.load(a.cache)
        n, steps, edges = h["n"], h["steps"], h["edges"]
        n_ion, n_par, vol = int(h["n_ion"]), int(h["n_par"]), float(h["vol"])
    else:
        n, steps, edges, n_ion, n_par, vol = pair_counts(a)
        np.savez(a.cache, key=key, n=n, steps=steps, edges=edges, n_ion=n_ion, n_par=n_par, vol=vol)
    F, nb = n.shape

    # 2. dV per frame and member, aligned to the dump frames by timestep
    d = np.load(a.npz)
    lut = {int(t): i for i, t in enumerate(d["timestep"])}
    keep = np.array([int(s) in lut for s in steps])
    if not keep.all():
        print(f"warning: dropping {(~keep).sum()} of {len(keep)} dump frames without energies")
        n, steps = n[keep], steps[keep]
    rows = np.array([lut[int(s)] for s in steps])
    F = len(n)
    E = d["energy_ensemble"][rows]
    Vb = d["energy"][rows] if a.ref == "energy" else E.mean(1)
    dV = E - Vb[:, None]
    dV = dV - dV.mean(0)                               # constant offset cancels, better precision
    beta = 1.0 / (KB * a.temperature)

    # 3. reweight
    dr = edges[1] - edges[0]
    c0, c = reweight(n, dV, beta, a.method, a.min_counts, a.smooth / dr)
    shell = 4.0 / 3.0 * np.pi * (edges[1:]**3 - edges[:-1]**3)
    rho_par = (n_par - (a.ion == a.partner)) / vol
    norm = 1.0 / (n_ion * rho_par * shell)
    g0, g_ens = c0 * norm, c * norm[:, None]           # (nb,), (nb, M)

    # PMF per member (additive correction), zero fixed in the tail
    W0, W, dW = pmf_reweight(n, dV, beta, a.method, a.min_counts, sg, norm)
    rref = a.pmf_ref_r if a.pmf_ref_r is not None else 0.8 * edges[-1]
    tail = r >= rref
    W0 = W0 - np.nanmean(W0[tail])
    W = W - np.nanmean(W[tail], axis=0)
    
    # committee statistics (what plot_rdf_compare / parity plot read)
    rdf_mean = g_ens.mean(1)
    rdf_std = g_ens.std(1, ddof=1)

    # validity: beta * committee std of the pair-conditional dV, per bin (Eq. 24 is fine if < 1)
    nf = n.astype(float)
    sg = a.smooth / dr
    Nb_s = smooth(nf.sum(0), sg)
    h = smooth(nf.T @ dV, sg) / np.maximum(Nb_s, 1e-12)[:, None] - dV.mean(0)   # (nb, M)
    validity = beta * h.std(1, ddof=1)                                          # (nb,)

    # ESS fraction of the exact (Eq. 22) frame weights, per member
    w = np.exp(-beta * (dV - dV.min(0)))                                        # (F, M)
    ess_fraction = w.sum(0)**2 / (w**2).sum(0) / F                              # (M,)


    # 4. optional block sums for a later block bootstrap
    blocks = {}
    if a.n_blocks > 0:
        parts = np.array_split(np.arange(F), a.n_blocks)
        nf = n.astype(float)
        blocks = dict(
            blk_N=np.array([nf[i].sum(0) for i in parts]),             # (B, nb)
            blk_S1=np.array([nf[i].T @ dV[i] for i in parts]),         # (B, nb, M)
            blk_S2=np.array([nf[i].T @ dV[i]**2 for i in parts]),      # (B, nb, M)
            blk_dV1=np.array([dV[i].sum(0) for i in parts]),           # (B, M)
            blk_dV2=np.array([(dV[i]**2).sum(0) for i in parts]),      # (B, M)
            blk_F=np.array([len(i) for i in parts]))

    np.savez(out,
            r=0.5 * (edges[1:] + edges[:-1]),
            rdf_baseline=g0,
            rdf_reweighted=g_ens.T,            # (M, nb)
            rdf_mean=rdf_mean,
            rdf_std=rdf_std,
            validity=validity,
            ess_fraction=ess_fraction,
            reweighting_method=a.method,
            pmf_baseline=W0,                      # (nb,)   eV
            pmf_reweighted=W.T,                   # (M, nb) eV, NaN where undefined
            pmf_mean=np.nanmean(W, axis=1),
            pmf_std=np.nanstd(W, axis=1, ddof=1),
            dpmf=dW.T, 
            # extras
            g0=g0, g_ens=g_ens, counts=n.sum(0), beta=beta, **blocks)
    print(f"{F} frames, {dV.shape[1]} members, {nb} bins -> {out}")


if __name__ == "__main__":
    main()