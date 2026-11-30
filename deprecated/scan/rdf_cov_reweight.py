#!/usr/bin/env python3
"""
Committee-reweighted RDF with plain numpy: per-frame pair histograms + covariance (Eq. 24).

No MDAnalysis / InterRDF / AnalysisBase. Two stages:

 1. BIN      stream the LAMMPS dump, per frame compute the minimum-image distances of all
             (--ion, --partner) pairs and np.histogram them into `--nbins` bins up to --rmax.
             The per-frame histogram matrix A (frames x bins) is cached (<out>_hist.npz), so
             this slow stage (~4 min / 100k frames) is done once.
 2. REWEIGHT pure numpy, seconds:

        h_k,i  = V_i(q_k) - Vbar(q_k)          Vbar = stored `energy` (--ref energy) or the
                                               per-frame ensemble mean (--ref mean, i-PI convention)
        <a>_i  = <a> - beta * Cov_k(a_k, h_k,i)            Eq. 24 (default, --method linear)
        <a>_i  = sum_k w_k,i a_k / sum_k w_k,i, w = exp(-beta h)   Eq. 22 (--method exact)
        <a>_i  = <a> exp[-beta (<h>_a - <h>) + beta^2/2 (Var_a(h) - Var(h))]
                                               2nd-order cumulant (--method cumulant2), always >= 0;
               <.>_a = average over the frames weighted by the counts of the bin. Bins with fewer than
               --min-counts pairs in total are left at the baseline (their conditional moments of h
               come from a few frames and exp() of them is unstable).
        g_i(r) = <a>_i * norm(r),   norm = V / (N1 * N2 * 4 pi/3 (r_hi^3 - r_lo^3))

    committee mean / std (ddof=1) over the members, validity = beta*std_k(h).
    --smooth S applies a Gaussian of S Angstrom to the counts first (linear in a, hence
    identical to smoothing every g_i(r)).

Output npz keeps the key names of reweight.py (r, rdf_baseline, rdf_mean, rdf_std,
rdf_reweighted, reweighting_method, validity, ess, ess_fraction and, with --n-blocks B, the
block_* sums used by llpr_block_uq.py), so the existing plotting scripts work unchanged.

Alignment checks of the (recomputed) energies against the frames (all optional, printed):
  * the dump step of every row is compared with the npz `timestep` (hard error on mismatch),
  * --verify-model MODEL.pt re-evaluates --n-verify random frames spread over the whole
    trajectory and compares with the stored `energy` and the ensemble mean,
  * per-block correlation of the energy fluctuation with a cheap structural proxy (mean
    intramolecular O-H bond length; needs the water atoms ordered O,H,H) -- a block whose
    energies are misaligned with its frames shows correlation ~0.

Usage:
    python rdf_cov_reweight.py --dump PET-SOL-S-nostress/Na/cleaned-trj.xyz \\
        --npz PET-SOL-S-nostress/Na/cleaned-trj_energies.npz --ion Na --partner O \\
        --temperature 330 --out llpr-result/simple/PET-SOL-S-nostress/Na-reweight-rdf.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reweight_to_model import iter_frames, pick_device  # noqa: E402  (dump parser, CUDA fallback)

KB_EV = 8.617333262e-5          # eV/K, energies of the npz are in eV


# --------------------------------------------------------------------------
# Stage 1: per-frame histograms
# --------------------------------------------------------------------------

def pair_counts(el, pos, box, ion, partner, edges):
    """Histogram of the minimum-image distances between all `ion` and `partner` atoms."""
    m1, m2 = el == ion, el == partner
    d = pos[m2][None, :, :] - pos[m1][:, None, :]            # (N1, N2, 3)
    d -= box * np.round(d / box)
    r = np.sqrt((d * d).sum(-1))
    if ion == partner:                                        # drop the i == j self distances
        r = r[~np.eye(r.shape[0], dtype=bool)]
    return np.histogram(r.ravel(), bins=edges)[0]


def oh_proxy(el, pos, box):
    """mean intramolecular O-H distance, assuming each O is followed by its two H atoms."""
    iO = np.where(el == "O")[0]
    if len(iO) == 0 or iO.max() + 2 >= len(el) or not (el[iO + 1] == "H").all() or not (el[iO + 2] == "H").all():
        return np.nan
    out = 0.0
    for k in (1, 2):
        d = pos[iO + k] - pos[iO]
        d -= box * np.round(d / box)
        out += np.sqrt((d * d).sum(-1)).mean()
    return out / 2


def rows_of(npz):
    """dict frame -> row of the energy arrays (frame_index if present, else row i = frame i)."""
    if "frame_index" in npz.files:
        return {int(f): i for i, f in enumerate(npz["frame_index"])}
    return {i: i for i in range(len(npz["energy"]))}


def bin_and_verify(a, npz, rows):
    """One pass over the dump: histograms (+ proxy) of the wanted frames and, optionally,
    fresh model energies of a few random frames. Returns (hist dict, verify list)."""
    wanted = [f for f in sorted(rows) if f >= a.start and (a.stop is None or f < a.stop)
              and (f - a.start) % a.stride == 0]
    wset = set(wanted)
    rng = np.random.default_rng(0)
    vset = set()
    if a.verify_model:
        vset = set(int(f) for f in rng.choice(wanted, size=min(a.n_verify, len(wanted)), replace=False))
    need_hist = not Path(a.cache).is_file() or a.rebin
    todo = (wset if need_hist else set()) | vset
    if not todo:
        return None, []
    calc = None
    if vset:
        import torch
        from metatomic.torch.ase_calculator import MetatomicCalculator
        torch.set_num_threads(a.threads)
        calc = MetatomicCalculator(a.verify_model, device=pick_device(a.device), non_conservative=False)
    H = dict(frames=[], steps=[], A=[], proxy=[], vol=[])
    meta = {}
    ver = []
    last = max(todo)
    for f, step, el, pos, box in iter_frames(a.dump, 0, last + 1, lambda f: f in todo):
        if "timestep" in npz.files and f in rows and int(npz["timestep"][rows[f]]) != step:
            raise SystemExit(f"timestep mismatch at frame {f}: dump {step} vs npz {npz['timestep'][rows[f]]}")
        if not meta:
            rmax = a.rmax or float(box.min() / 2)
            meta = dict(rmax=rmax, edges=np.linspace(0, rmax, a.nbins + 1), n1=int((el == a.ion).sum()),
                        n2=int((el == a.partner).sum()), n_atoms=len(el))
            print(f"[bin] {len(el)} atoms, {meta['n1']} {a.ion} x {meta['n2']} {a.partner}, "
                  f"rmax = {rmax:.4f} A, {a.nbins} bins")
        if need_hist and f in wset:
            H["frames"].append(f); H["steps"].append(step); H["vol"].append(float(np.prod(box)))
            H["A"].append(pair_counts(el, pos, box, a.ion, a.partner, meta["edges"]))
            H["proxy"].append(oh_proxy(el, pos, box))
        if f in vset:
            from ase import Atoms
            atoms = Atoms(el, positions=pos, cell=box, pbc=True); atoms.wrap(); atoms.calc = calc
            e = atoms.get_potential_energy()
            row = rows[f]
            ver.append((f, step, e, float(npz["energy"][row]), float(npz["energy_ensemble"][row].mean())))
    if need_hist:
        np.savez(a.cache, frames=np.array(H["frames"]), steps=np.array(H["steps"]), A=np.array(H["A"], dtype=np.int32),
                 proxy=np.array(H["proxy"]), vol=np.array(H["vol"]), **{k: v for k, v in meta.items()})
        print(f"[bin] wrote {a.cache} ({len(H['frames'])} frames)")
    return meta, ver


# --------------------------------------------------------------------------
# Stage 2: reweighting
# --------------------------------------------------------------------------

def reweight(A, E, Eref, beta, edges, n1, n2, vol, same, method="linear", smooth_bins=0.0, n_blocks=0,
             min_counts=500):
    """A: (F,K) counts, E: (F,M) member energies, Eref: (F,). Returns dict of results."""
    A = A.astype(float)
    if smooth_bins > 0:
        A = gaussian_filter1d(A, smooth_bins, axis=1, mode="nearest")
    F, K = A.shape
    shell = 4 * np.pi / 3 * (edges[1:] ** 3 - edges[:-1] ** 3)
    norm = vol / (n1 * (n2 - 1 if same else n2) * shell)
    ma = A.mean(0)
    h = E - Eref[:, None]                                    # (F, M)
    hc = h - h.mean(0)
    x = -beta * hc
    w = np.exp(x - x.max(0))                                 # stabilized weights, in (0, 1]
    ess = w.sum(0) ** 2 / (w ** 2).sum(0)
    if method == "linear":
        counts = ma[None, :] - beta * (hc.T @ (A - ma)) / F     # Eq. 24
    elif method == "exact":
        counts = (w.T @ A) / w.sum(0)[:, None]                  # Eq. 22
    elif method == "cumulant2":
        sa = A.sum(0)
        sa1 = np.where(sa > 0, sa, 1.0)
        m1 = (hc.T @ A) / sa1                                   # <h>_a - <h>
        var_a = ((hc ** 2).T @ A) / sa1 - m1 ** 2               # Var_a(h)
        log_ratio = -beta * m1 + 0.5 * beta ** 2 * (var_a - (hc ** 2).mean(0)[:, None])
        counts = np.where(sa >= min_counts, ma * np.exp(log_ratio), ma)
    else:
        raise ValueError(method)
    G = counts * norm
    out = dict(rdf_baseline=ma * norm, rdf_reweighted=G, rdf_mean=G.mean(0), rdf_std=G.std(0, ddof=1),
               reweighting_method=method, validity=beta * hc.std(0), ess=ess, ess_fraction=ess / F)
    if n_blocks:
        h0 = h[0]; hs = h - h0
        blocks = np.array_split(np.arange(F), n_blocks)
        S = {k: [] for k in ("n", "a", "h", "h2", "ah", "ah2", "w", "w2", "wa")}
        for b in blocks:
            S["n"].append(len(b)); S["a"].append(A[b].sum(0)); S["h"].append(hs[b].sum(0)); S["h2"].append((hs[b] ** 2).sum(0))
            S["ah"].append(hs[b].T @ A[b]); S["ah2"].append((hs[b] ** 2).T @ A[b])
            S["w"].append(w[b].sum(0)); S["w2"].append((w[b] ** 2).sum(0)); S["wa"].append(w[b].T @ A[b])
        for k, v in S.items():
            out[f"block_{k}"] = np.array(v, dtype=float)
        out["h_shift"] = h0; out["beta"] = beta
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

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
    p.add_argument("--method", choices=["linear", "exact", "cumulant2"], default="linear",
                   help="linear = Eq. 24, exact = Eq. 22, cumulant2 = second-order cumulant expansion")
    p.add_argument("--min-counts", type=float, default=500, help="cumulant2: bins with fewer pairs stay at baseline")
    p.add_argument("--ref", choices=["energy", "mean"], default="energy",
                   help="reference potential Vbar: stored `energy` (default) or the per-frame ensemble mean (i-PI)")
    p.add_argument("--smooth", type=float, default=0.0, help="Gaussian smoothing of the counts in Angstrom")
    p.add_argument("--n-blocks", type=int, default=0, help="also save contiguous block sums (llpr_block_uq.py)")
    p.add_argument("--out", required=True, help="output npz")
    p.add_argument("--cache", default=None, help="histogram cache (default <out>_hist.npz)")
    p.add_argument("--rebin", action="store_true", help="recompute the histograms even if the cache exists")
    p.add_argument("--verify-model", default=None, help="model.pt: re-evaluate --n-verify random frames and compare energies")
    p.add_argument("--n-verify", type=int, default=20)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    a.cache = a.cache or str(out.with_suffix("")) + "_hist.npz"

    npz = np.load(a.npz)
    rows = rows_of(npz)
    meta, ver = bin_and_verify(a, npz, rows)
    if ver:
        d = np.array([[v[2] - v[3], v[2] - v[4]] for v in ver])
        print(f"\n[verify] fresh model energy vs stored, {len(ver)} random frames (frame, step, E_new, d_energy, d_ensemble_mean):")
        for v in sorted(ver):
            print(f"   {v[0]:7d} {v[1]:9d} {v[2]:12.4f} {v[2]-v[3]:+10.2e} {v[2]-v[4]:+10.2e}")
        print(f"[verify] max |E_new - energy| = {abs(d[:, 0]).max():.2e} eV, max |E_new - mean(ensemble)| = {abs(d[:, 1]).max():.2e} eV"
              f"  ({'ALIGNED' if abs(d).max() < 5e-3 else 'MISMATCH -> energies do not belong to these frames'})")
    c = np.load(a.cache)
    frames = c["frames"]
    rr = np.array([rows[int(f)] for f in frames])
    E, Eref = npz["energy_ensemble"][rr].astype(float), npz["energy"][rr].astype(float)
    if a.ref == "mean":
        Eref = E.mean(1)
    edges = c["edges"]
    beta = 1.0 / (KB_EV * a.temperature)
    res = reweight(c["A"], E, Eref, beta, edges, int(c["n1"]), int(c["n2"]), float(np.mean(c["vol"])),
                   same=a.ion == a.partner, method=a.method, smooth_bins=a.smooth / (edges[1] - edges[0]),
                   n_blocks=a.n_blocks, min_counts=a.min_counts)
    np.savez(out, r=0.5 * (edges[1:] + edges[:-1]), **res)
    hc = (E - Eref[:, None]); hc = hc - hc.mean(0)
    print(f"\n[reweight] {len(frames)} frames, {E.shape[1]} members, method {a.method}, T = {a.temperature:g} K")
    print(f"[reweight] beta*std(h) per member: median {np.median(res['validity']):.2f} (max {res['validity'].max():.2f}); "
          f"ESS fraction (Eq. 22) median {np.median(res['ess_fraction']):.2e}")
    # alignment proxy: per-block correlation of the energy fluctuation with the structural proxy
    proxy = c["proxy"] if "proxy" in c.files else None
    if proxy is not None and np.isfinite(proxy).all():
        e0 = Eref - Eref.mean()
        cor = []
        for b in np.array_split(np.arange(len(frames)), 10):
            cor.append(np.corrcoef(e0[b], proxy[b])[0, 1])
        print("[align] corr(energy, mean O-H bond length) per tenth of the trajectory: "
              + " ".join(f"{x:+.2f}" for x in cor))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
