#!/usr/bin/env python3
"""
Cross-model reweighting test (item 8): reweight the trajectory of model SRC to
the potential of model TGT and compare the *predicted* TGT ion-O RDF with the
*actual* RDF of TGT's own trajectory.

    h_k = V_TGT(q_k) - V_SRC(q_k)      q_k: frames of the SRC trajectory
    V_SRC = `energy` stored in the SRC cleaned-trj_energies.npz (it is the potential
            that drove that MD, see verification below), V_TGT = single-point
            energy of the TGT LLPR model's base `energy` output (evaluated here).

Estimators (single "member" = TGT), all from per-frame ion-O pair histograms a_k:
    linear     Eq. 24:   <a> - beta Cov(a,h)
    cumulant1  exp[-beta (<h>_a - <h>)]
    cumulant2  exp[-beta (<h>_a - <h>) + beta^2/2 (Var_a(h) - Var(h))]
    exact      Eq. 22:   <a e^{-beta h}> / <e^{-beta h}>
Predicted g(r) = g_SRC(r) [full trajectory] * ratio(r) [from the evaluated frames].

Expected: the shift of g_max / g_min / g(r_infl) agrees in sign (and roughly in
size) with the actual SRC->TGT difference where beta*std(h) is small. Printed
diagnostics: std(h)*beta, Kish ESS, and std(h) relative to the SRC LLPR
committee's frame-to-frame std (is the committee spread of the right size?).

Needs per frame a single-point energy of the TGT model (CPU: ~5 s/frame for 769
atoms; the P2000 GPUs here are not supported by this torch build), so only every
--stride-th frame is evaluated (default 200 = 10 ps apart, ~independent frames
-> bootstrap errors are meaningful). Evaluation is cached/resumable in
<cache-dir>/xeval_<src>_<ion>_<tgt>.npz.

Usage: python cross_model_reweight.py --ion Na --src mad --tgt sol [--stride 200]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llpr_observable_parity import observables  # noqa: E402

KB_EV = 8.617333262e-5
Z = {"Li": 3, "Be": 4, "F": 9, "Na": 11, "Mg": 12, "Cl": 17, "K": 19, "Ca": 20, "Sr": 38,
     "Br": 35, "Rb": 37, "Cs": 55, "Ba": 56, "I": 53, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60,
     "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68,
     "Tm": 69, "Yb": 70, "Lu": 71, "Ra": 88}
TRJ_DIR = {"mad": HERE / "PET-MAD-40nn/petmad", "sol": HERE / "PET-SOL-S-nostress"}
MODEL = {"mad": "/home/fasching/PET-SOL/models/llpr/pet-mad-1.5-s_40nn_nostress/pet-mad-1.5-s_40nn_nostress-llpr.pt",
         "sol": "/home/fasching/PET-SOL/models/llpr/pet-sol-s-best_nostress/pet_sol-s-best_nostress-llpr.pt"}
LLPR_DIR = {"mad": HERE / "llpr-result/PET-MAD-40nn", "sol": HERE / "llpr-result/PET-SOL-S-nostress"}
KEYS = ("g_max", "g_min", "g_infl")
NB = 200


def iter_frames(path, n_max, keep):
    """Yield (frame, step, element[N], positions[N,3], box[3]) for frames where keep(f)."""
    with open(path) as fh:
        f = 0
        while f < n_max:
            if not fh.readline():
                return
            step = int(fh.readline()); fh.readline(); n = int(fh.readline()); fh.readline()
            b = [fh.readline().split() for _ in range(3)]; fh.readline()
            if keep(f):
                rows = [fh.readline().split() for _ in range(n)]
                rows.sort(key=lambda x: int(x[0]))
                el = np.array([x[3] for x in rows])
                pos = np.array([[float(x[4]), float(x[5]), float(x[6])] for x in rows])
                box = np.array([float(x[1]) - float(x[0]) for x in b])
                yield f, step, el, pos, box
            else:
                for _ in range(n):
                    fh.readline()
            f += 1


def pair_hist(el, pos, box, ion, rmax):
    from MDAnalysis.lib.distances import capped_distance
    _, d = capped_distance(pos[el == ion], pos[el == "O"], rmax,
                           box=np.array([*box, 90, 90, 90], dtype=np.float32),
                           return_distances=True)
    return np.histogram(d, bins=np.linspace(0, rmax, NB + 1))[0]


def full_hist(model, ion, cache, n_frames):
    """Per-frame ion-O histogram of the first n_frames frames (cached)."""
    path = cache / f"hist_{model}_{ion}.npz"
    if path.is_file():
        return np.load(path)
    print(f"[hist] building {path.name} (reads the whole trajectory, ~4 min)", flush=True)
    A = np.zeros((n_frames, NB), dtype=np.int16); rmax = vol = n1 = n2 = None
    for f, step, el, pos, box in iter_frames(TRJ_DIR[model] / ion / "cleaned-trj.xyz", n_frames, lambda f: True):
        if rmax is None:
            rmax = box.min() / 2; vol = box.prod(); n1 = int((el == ion).sum()); n2 = int((el == "O").sum())
        A[f] = pair_hist(el, pos, box, ion, rmax)
    np.savez(path, A=A, edges=np.linspace(0, rmax, NB + 1), vol=vol, n1=n1, n2=n2)
    return np.load(path)


def evaluate(a, cache):
    """Single-point TGT energies (+ histograms) for every a.stride-th SRC frame (resumable)."""
    npz = np.load(TRJ_DIR[a.src] / a.ion / "cleaned-trj_energies.npz")
    n_all = len(npz["frame_index"])
    assert np.array_equal(npz["frame_index"], np.arange(n_all)), "frame_index is not arange"
    want = np.arange(a.start, min(n_all, a.stop or n_all), a.stride)
    out = cache / f"xeval_{a.src}_{a.ion}_{a.tgt}.npz"
    done = {}
    if out.is_file():
        d = np.load(out)
        done = {int(f): (int(s), float(e), h) for f, s, e, h in zip(d["frames"], d["steps"], d["E_tgt"], d["hist"])}
    todo = [f for f in want if int(f) not in done]
    print(f"[eval] {len(want)} frames wanted, {len(done)} cached, {len(todo)} to evaluate", flush=True)
    if todo:
        import torch
        from ase import Atoms
        from metatomic.torch.ase_calculator import MetatomicCalculator
        torch.set_num_threads(a.threads)
        calc = MetatomicCalculator(MODEL[a.tgt], device=a.device, non_conservative=False)
        calc_src = None
        todo_set = set(int(f) for f in todo)
        rmax = None; t0 = time.time(); n_new = 0
        for f, step, el, pos, box in iter_frames(TRJ_DIR[a.src] / a.ion / "cleaned-trj.xyz",
                                                 max(todo_set) + 1, lambda f: f in todo_set):
            assert step == int(npz["timestep"][f]), f"timestep mismatch at frame {f}: {step} vs {npz['timestep'][f]}"
            atoms = Atoms(el, positions=pos, cell=box, pbc=True); atoms.wrap()
            if calc_src is None and a.verify_src:
                calc_src = MetatomicCalculator(MODEL[a.src], device=a.device, non_conservative=False)
                atoms.calc = calc_src
                e_chk = atoms.get_potential_energy()
                print(f"[verify] E_src(model) = {e_chk:.4f} vs stored `energy` = {npz['energy'][f]:.4f} "
                      f"(diff {e_chk - npz['energy'][f]:+.1e} eV)", flush=True)
                assert abs(e_chk - npz["energy"][f]) < 5e-3, "src model does not reproduce the stored energy"
            atoms.calc = calc
            e_t = atoms.get_potential_energy()
            if rmax is None:
                rmax = np.load(cache / f"hist_{a.src}_{a.ion}.npz")["edges"][-1]
            done[int(f)] = (step, e_t, pair_hist(el, pos, box, a.ion, rmax))
            n_new += 1
            if n_new % 20 == 0 or n_new == len(todo):
                fr = sorted(done)
                np.savez(out, frames=np.array(fr), steps=np.array([done[x][0] for x in fr]),
                         E_tgt=np.array([done[x][1] for x in fr]), hist=np.array([done[x][2] for x in fr]))
                print(f"[eval] {n_new}/{len(todo)}  {(time.time()-t0)/n_new:.1f} s/frame", flush=True)
    fr = np.array(sorted(done))
    return (fr, np.array([done[x][1] for x in fr]), np.array([done[x][2] for x in fr], dtype=float),
            npz["energy"][fr], npz)


def estimators(A, h, beta, min_counts):
    n = len(A); ma = A.mean(0); sa = A.sum(0)
    ok = sa >= min_counts
    hc = h - h.mean()
    sa1 = np.where(sa > 0, sa, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lin = np.where(ma > 0, 1 - beta * (hc @ (A - ma)) / n / np.where(ma > 0, ma, 1), 1.0)
    cm = (hc @ A) / sa1
    var_c = ((hc ** 2) @ A) / sa1 - cm ** 2
    var_h = (hc ** 2).mean()
    l1 = -beta * cm
    l2 = l1 + 0.5 * beta ** 2 * (var_c - var_h)
    x = -beta * hc; w = np.exp(x - x.max())
    ex = (w @ A) / w.sum() / np.where(ma > 0, ma, 1)
    one = np.ones_like(ma)
    return {"linear": np.where(ok, lin, one), "cumulant1": np.where(ok, np.exp(l1), one),
            "cumulant2": np.where(ok, np.exp(l2), one), "exact": np.where(ok, ex, one)}


def obs_arr(r, g):
    o = observables(r, g)
    return np.array([o[k] if o else np.nan for k in KEYS])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ion", required=True)
    p.add_argument("--src", choices=["mad", "sol"], default="mad", help="trajectory that is reweighted")
    p.add_argument("--tgt", choices=["mad", "sol"], default="sol", help="potential reweighted to")
    p.add_argument("--stride", type=int, default=200)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None)
    p.add_argument("--temperature", type=float, default=330.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--min-counts", type=float, default=30,
                   help="bins with fewer pairs than this in the evaluated frames keep ratio 1")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--no-verify-src", dest="verify_src", action="store_false")
    p.add_argument("--cache-dir", default=str(HERE / "llpr-result/cross-model/cache"))
    p.add_argument("--outdir", default=str(HERE / "llpr-result/cross-model"))
    a = p.parse_args()
    assert a.src != a.tgt
    cache, outdir = Path(a.cache_dir), Path(a.outdir)
    cache.mkdir(parents=True, exist_ok=True); outdir.mkdir(parents=True, exist_ok=True)
    beta = 1.0 / (KB_EV * a.temperature)
    n_all = len(np.load(TRJ_DIR[a.src] / a.ion / "cleaned-trj_energies.npz")["frame_index"])

    Hs = full_hist(a.src, a.ion, cache, n_all)       # full-trajectory histograms (baseline)
    Ht = full_hist(a.tgt, a.ion, cache, n_all)
    fr, E_tgt, A, E_src, npz_src = evaluate(a, cache)
    h = E_tgt - E_src
    edges = Hs["edges"]; r = 0.5 * (edges[1:] + edges[:-1])
    norm = {m: 1 / (int(H["n1"]) * (int(H["n2"]) / float(H["vol"])) * 4 * np.pi / 3 * (edges[1:] ** 3 - edges[:-1] ** 3))
            for m, H in ((a.src, Hs), (a.tgt, Ht))}
    g_src = Hs["A"].astype(float).mean(0) * norm[a.src]
    g_tgt = Ht["A"].astype(float).mean(0) * norm[a.tgt]

    # ---- h diagnostics
    hc = h - h.mean()
    Hcom = npz_src["energy_ensemble"][fr] - npz_src["energy"][fr][:, None]
    com_std = np.median((Hcom - Hcom.mean(0)).std(0))
    x = -beta * hc; w = np.exp(x - x.max())
    print(f"\n=== {a.ion}: reweight {a.src.upper()} trajectory -> {a.tgt.upper()} potential, "
          f"{len(fr)} frames (stride {a.stride}) ===")
    print(f"mean(h) = {h.mean():+.4f} eV (constant offset, cancels)   std(h) = {hc.std(ddof=1):.4f} eV   "
          f"beta*std(h) = {beta*hc.std(ddof=1):.2f}")
    print(f"Kish ESS fraction (exact) = {w.sum()**2/(w**2).sum()/len(w):.3g}   "
          f"skew = {((hc/hc.std())**3).mean():+.2f}  ex.kurt = {((hc/hc.std())**4).mean()-3:+.2f}")
    print(f"SRC LLPR committee frame-to-frame std(h) (median over members) = {com_std:.4f} eV  "
          f"->  std(h_TGT)/std(h_committee) = {hc.std(ddof=1)/com_std:.2f}")

    # ---- predictions + bootstrap
    est = estimators(A, h, beta, a.min_counts)
    pred = {k: obs_arr(r, g_src * v) for k, v in est.items()}
    rng = np.random.default_rng(1)
    boot = {k: [] for k in est}
    for _ in range(a.n_boot):
        idx = rng.integers(0, len(A), len(A))
        e = estimators(A[idx], h[idx], beta, a.min_counts)
        for k in e:
            boot[k].append(obs_arr(r, g_src * e[k]))
    boot_sd = {k: np.nanstd(np.array(v), axis=0, ddof=1) for k, v in boot.items()}
    base, actual = obs_arr(r, g_src), obs_arr(r, g_tgt)
    # sampling noise of the actual difference: 5 contiguous blocks of both full trajectories
    blocks = np.array_split(np.arange(n_all), 5)
    dblk = np.array([obs_arr(r, Ht["A"][b].astype(float).mean(0) * norm[a.tgt]) -
                     obs_arr(r, Hs["A"][b].astype(float).mean(0) * norm[a.src]) for b in blocks])
    d_sd = np.nanstd(dblk, axis=0, ddof=1) / np.sqrt(len(blocks))
    # committee spread (Eq. 24 file of the SRC model) for context
    sig_llpr = [np.nan] * 3
    f_llpr = LLPR_DIR[a.src] / f"{a.ion}-reweight-rdf.npz"
    if f_llpr.is_file():
        mem = np.load(f_llpr)
        rr = mem["r"]
        vals = np.array([obs_arr(rr, g) for g in mem["rdf_reweighted"]])
        sig_llpr = np.nanstd(vals, axis=0, ddof=1)

    print(f"\n{'observable':>9s} | {'SRC':>9s} {'TGT actual':>10s} {'+-blk':>6s} | actual shift | predicted shift (+- bootstrap): "
          f"{'linear':>16s} {'cumulant1':>16s} {'cumulant2':>16s} {'exact':>16s} | LLPR sigma(SRC)")
    rows = {}
    for i, k in enumerate(KEYS):
        cells = " ".join(f"{pred[m][i]-base[i]:+8.4f}+-{boot_sd[m][i]:6.4f}" for m in ("linear", "cumulant1", "cumulant2", "exact"))
        print(f"{k:>9s} | {base[i]:9.4f} {actual[i]:10.4f} {d_sd[i]:6.4f} | {actual[i]-base[i]:+12.4f} | {cells} | {sig_llpr[i]:.4f}")
        rows[k] = {"src": float(base[i]), "tgt_actual": float(actual[i]), "actual_shift_sd_blocks": float(d_sd[i]),
                   "committee_sigma": None if np.isnan(sig_llpr[i]) else float(sig_llpr[i]),
                   "pred": {m: float(pred[m][i]) for m in pred}, "pred_sd_boot": {m: float(boot_sd[m][i]) for m in pred}}
    res = {"ion": a.ion, "src": a.src, "tgt": a.tgt, "n_frames": int(len(fr)), "stride": a.stride,
           "mean_h": float(h.mean()), "std_h": float(hc.std(ddof=1)), "beta_std_h": float(beta * hc.std(ddof=1)),
           "committee_std_h": float(com_std), "obs": rows}
    tag = f"{a.ion}_{a.src}_to_{a.tgt}"
    (outdir / f"cross_{tag}.json").write_text(json.dumps(res, indent=1))
    np.savez(outdir / f"cross_{tag}_curves.npz", r=r, g_src=g_src, g_tgt=g_tgt,
             **{f"pred_{k}": g_src * v for k, v in est.items()})

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    m = (r > 1.2) & (r < 6.0)
    for ax, logy in zip(axs, (False, True)):
        ax.plot(r[m], g_src[m], "k-", lw=1.4, label=f"{a.src.upper()} (sampled)")
        ax.plot(r[m], g_tgt[m], "r-", lw=1.4, label=f"{a.tgt.upper()} actual")
        for kname, c in (("linear", "tab:blue"), ("cumulant1", "tab:green"), ("exact", "tab:orange")):
            ax.plot(r[m], (g_src * est[kname])[m], "--", color=c, lw=1.1, label=f"-> {a.tgt.upper()} predicted ({kname})")
        ax.set_xlabel("r (Å)"); ax.set_ylabel(f"g(r) ion–O ({a.ion})")
        if logy:
            ax.set_yscale("log"); ax.set_ylim(max(1e-3, g_src[m].min() * 0.5), g_src[m].max() * 1.5)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"{a.ion}: {a.src.upper()} → {a.tgt.upper()}, {len(fr)} frames, β·std(h) = {beta*hc.std(ddof=1):.2f}", fontsize=9)
    fig.savefig(outdir / f"cross_{tag}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"\n-> {outdir}/cross_{tag}.{{json,png}}, _curves.npz")


if __name__ == "__main__":
    main()
