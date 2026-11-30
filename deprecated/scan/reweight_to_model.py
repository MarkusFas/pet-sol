#!/usr/bin/env python3
"""
Reweight a trajectory to the potential of another model and predict the RDF.

Given a LAMMPS dump trajectory (generated with some reference potential V_ref)
and a target metatomic model (.pt), this evaluates V_tgt(q) on every
--stride-th frame and reweights the trajectory's pair distribution from V_ref
to V_tgt, with h_k = V_tgt(q_k) - V_ref(q_k):

    linear     Eq. 24 (Imbalzano et al. 2021):  <a> - beta Cov(a, h)
    cumulant1  <a> exp[-beta (<h>_a - <h>)]
    cumulant2  <a> exp[-beta (<h>_a - <h>) + beta^2/2 (Var_a(h) - Var(h))]
    exact      Eq. 22:  <a e^{-beta h}> / <e^{-beta h}>

(a = per-frame pair histogram; <.>_a = average over frames weighted by the bin
counts). Which estimator to trust depends on beta*std(h), printed at the end:
Eq. 24 / cumulant2 are only accurate for beta*std(h) <~ 1.5, Eq. 22 needs a
usable ESS (also printed); cumulant1 never gives negative g.

THE REFERENCE POTENTIAL (one of the two is required)
    --ref-npz FILE    npz with the per-frame energy that drove the MD
                      (--ref-key, default "energy"; if the file has a
                      "frame_index" array, rows are matched to dump frames by it;
                      if it has "timestep" it is checked against the dump)
    --ref-model FILE  the model that generated the trajectory; it is then
                      evaluated on the same frames (twice the cost, but needs no
                      stored energies). Given both, they are cross-checked.

Energies are taken in eV (metatomic default) and temperature in K.

TRAJECTORY: LAMMPS text dump, orthorhombic, columns found from the "ITEM: ATOMS"
header (needs id, an element or type column, and xu/yu/zu or x/y/z). Atom
species come from an `element` column, otherwise from `type` interpreted as the
atomic number (--types-are-atomic-numbers, default) .

RDF: pairs --sel1 (element symbol(s), comma separated) x --sel2, 200 bins up to
box.min()/2 of the first frame (--nbins/--rmax). Optional --actual-trajectory
(a run with the target model) adds the actual RDF for comparison.

Evaluation is resumable (<outdir>/<name>_cache.npz; the cache is keyed by --name,
so use a new --name when changing trajectory, model, stride or selection).
Device: --device auto uses CUDA if it actually works, otherwise CPU.

Output (in --outdir, prefix --name): _rdf.csv, _h.npz, _summary.json, .png.

Example
    python reweight_to_model.py --trajectory run/positions.lammpstrj \\
        --model pet_sol.pt --ref-npz run/energies.npz --sel1 Na --sel2 O \\
        --stride 200 --temperature 330 --name Na_mad_to_sol
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

KB_EV = 8.617333262e-5
HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# Trajectory
# --------------------------------------------------------------------------

def iter_frames(path, start, stop, need, types_are_z=True):
    """Yield (frame, step, element[N], positions[N,3], box[3]) for frames in
    [start, stop) with need(f) true; other frames are skipped without parsing."""
    from ase.data import chemical_symbols
    with open(path) as fh:
        f = 0
        while stop is None or f < stop:
            if not fh.readline():
                return
            step = int(fh.readline()); fh.readline(); n = int(fh.readline())
            if "xy" in (box_hdr := fh.readline()):
                raise SystemExit("triclinic boxes are not supported")
            b = [fh.readline().split() for _ in range(3)]
            names = fh.readline().split()[2:]
            if f >= start and need(f):
                rows = [fh.readline().split() for _ in range(n)]
                ix = {k: i for i, k in enumerate(names)}
                rows.sort(key=lambda x: int(x[ix["id"]]))
                if "element" in ix:
                    el = np.array([x[ix["element"]] for x in rows])
                else:
                    if not types_are_z:
                        raise SystemExit("no element column; use --types-are-atomic-numbers")
                    el = np.array([chemical_symbols[int(x[ix["type"]])] for x in rows])
                c = ("xu", "yu", "zu") if "xu" in ix else ("x", "y", "z")
                if c[0] not in ix:
                    raise SystemExit("need xu/yu/zu or x/y/z columns (scaled coordinates unsupported)")
                pos = np.array([[float(x[ix[c[0]]]), float(x[ix[c[1]]]), float(x[ix[c[2]]])] for x in rows])
                box = np.array([float(x[1]) - float(x[0]) for x in b])
                yield f, step, el, pos, box
            else:
                for _ in range(n):
                    fh.readline()
            f += 1


def pair_hist(el, pos, box, sel1, sel2, rmax, nbins):
    from MDAnalysis.lib.distances import capped_distance
    m1, m2 = np.isin(el, sel1), np.isin(el, sel2)
    pairs, d = capped_distance(pos[m1], pos[m2], rmax, box=np.array([*box, 90, 90, 90], dtype=np.float32),
                               return_distances=True)
    if np.array_equal(m1, m2):                       # self pairs (i == j) are not neighbours
        keep = pairs[:, 0] != pairs[:, 1]
        d = d[keep]
    return np.histogram(d, bins=np.linspace(0, rmax, nbins + 1))[0]


def rdf_norm(n1, n2, same, vol, edges):
    shell = 4 * np.pi / 3 * (edges[1:] ** 3 - edges[:-1] ** 3)
    return 1.0 / (n1 * ((n2 - 1 if same else n2) / vol) * shell)


def counts(el, sel1, sel2):
    return int(np.isin(el, sel1).sum()), int(np.isin(el, sel2).sum())


# --------------------------------------------------------------------------
# Estimators
# --------------------------------------------------------------------------

def estimators(A, h, beta, min_counts):
    """ratio <a>_tgt/<a>_ref per bin, for the four schemes. A: (n,K) counts, h: (n,)."""
    n = len(A); ma = A.mean(0); sa = A.sum(0)
    ok = sa >= min_counts
    hc = h - h.mean()
    sa1 = np.where(sa > 0, sa, 1.0); ma1 = np.where(ma > 0, ma, 1.0)
    lin = 1 - beta * (hc @ (A - ma)) / n / ma1
    cm = (hc @ A) / sa1
    var_c = ((hc ** 2) @ A) / sa1 - cm ** 2
    l1 = -beta * cm
    l2 = l1 + 0.5 * beta ** 2 * (var_c - (hc ** 2).mean())
    x = -beta * hc
    w = np.exp(x - x.max())
    ex = (w @ A) / w.sum() / ma1
    one = np.ones_like(ma)
    return {"linear": np.where(ok, lin, one), "cumulant1": np.where(ok, np.exp(l1), one),
            "cumulant2": np.where(ok, np.exp(l2), one), "exact": np.where(ok, ex, one)}


def get_observables():
    try:
        sys.path.insert(0, str(HERE))
        from llpr_observable_parity import observables
        return observables
    except Exception as e:                           # noqa: BLE001
        print(f"[note] first-shell observables unavailable ({e.__class__.__name__}); skipping them")
        return None


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def pick_device(requested):
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        try:
            (torch.zeros(8, device="cuda") + 1).sum().item()
            return "cuda"
        except Exception as e:                       # noqa: BLE001
            print(f"[device] CUDA present but unusable ({str(e).splitlines()[0]}); using CPU")
    return "cpu"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectory", required=True, help="LAMMPS dump to reweight")
    p.add_argument("--model", required=True, help="target metatomic model (.pt)")
    p.add_argument("--ref-npz", help="npz with the reference energy per frame")
    p.add_argument("--ref-key", default="energy")
    p.add_argument("--ref-model", help="model that generated the trajectory (evaluated instead of --ref-npz)")
    p.add_argument("--sel1", required=True, help="element symbol(s) of group 1, comma separated")
    p.add_argument("--sel2", required=True, help="element symbol(s) of group 2")
    p.add_argument("--temperature", type=float, required=True, help="K")
    p.add_argument("--stride", type=int, default=200, help="evaluate every Nth frame")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None)
    p.add_argument("--nbins", type=int, default=200)
    p.add_argument("--rmax", type=float, default=None, help="default: box.min()/2")
    p.add_argument("--min-counts", type=float, default=30,
                   help="bins with fewer pairs than this in the evaluated frames keep ratio 1")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--no-full-baseline", dest="full_baseline", action="store_false",
                   help="baseline g(r) from the evaluated frames only (default: all frames of the trajectory)")
    p.add_argument("--actual-trajectory", help="optional trajectory run with the target model (RDF for comparison)")
    p.add_argument("--types-are-atomic-numbers", dest="types_are_z", action="store_true", default=True)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--extensions-directory", default=None, help="passed to MetatomicCalculator")
    p.add_argument("--outdir", default="reweight-out")
    p.add_argument("--name", default=None, help="output/cache prefix (default: trajectory stem)")
    a = p.parse_args()
    if not (a.ref_npz or a.ref_model):
        p.error("give the reference potential: --ref-npz and/or --ref-model")
    sel1, sel2 = a.sel1.split(","), a.sel2.split(",")
    same = sorted(sel1) == sorted(sel2)
    beta = 1.0 / (KB_EV * a.temperature)
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    name = a.name or Path(a.trajectory).stem
    cache_path = outdir / f"{name}_cache.npz"

    ref = None; ref_rows = None
    if a.ref_npz:
        ref = np.load(a.ref_npz)
        E_ref_all = ref[a.ref_key]
        ref_rows = ({int(f): i for i, f in enumerate(ref["frame_index"])} if "frame_index" in ref.files
                    else {i: i for i in range(len(E_ref_all))})

    def wanted(f):
        return (f - a.start) % a.stride == 0 and (ref_rows is None or f in ref_rows)

    # ---- cache
    done = {}; hist_all = None; meta = None
    if cache_path.is_file():
        d = np.load(cache_path, allow_pickle=True)
        done = {int(f): (int(s), float(e), float(er), h) for f, s, e, er, h in
                zip(d["frames"], d["steps"], d["E_tgt"], d["E_ref"], d["hist"])}
        if "hist_all" in d.files and bool(d["hist_all_complete"]):
            hist_all = d["hist_all"]
        meta = d["meta"].item() if "meta" in d.files else None
        print(f"[cache] {cache_path.name}: {len(done)} evaluated frames"
              f"{', full histogram cached' if hist_all is not None else ''}")

    need_hist = a.full_baseline and hist_all is None
    # last frame we have to read
    def need(f):
        return need_hist or (wanted(f) and f not in done)

    # ---- single pass over the trajectory (skipped / shortened when the cache already covers it)
    stop_iter = a.stop
    run_pass = True
    n_total = (meta or {}).get("n_frames")
    if n_total is not None and not need_hist:
        end = n_total if a.stop is None else min(a.stop, n_total)
        pend = [f for f in range(a.start, end) if wanted(f) and f not in done]
        run_pass = bool(pend)
        stop_iter = (max(pend) + 1) if pend else a.stop
    calc = calc_ref = None
    hist_rows = {}
    n_new = 0; t0 = time.time(); last_f = -1
    for f, step, el, pos, box in (iter_frames(a.trajectory, a.start, stop_iter, need, a.types_are_z)
                                  if run_pass else ()):
        last_f = f
        if meta is None:
            rmax = a.rmax or float(box.min() / 2)
            n1, n2 = counts(el, sel1, sel2)
            meta = dict(rmax=rmax, vol=float(box.prod()), n1=n1, n2=n2, nbins=a.nbins)
            print(f"[traj] N atoms = {len(el)}, group sizes {n1}/{n2}, rmax = {rmax:.3f} A")
        if need_hist:
            hist_rows[f] = pair_hist(el, pos, box, sel1, sel2, meta["rmax"], a.nbins).astype(np.int16)
        if wanted(f) and f not in done:
            from ase import Atoms
            if calc is None:
                import torch
                from metatomic.torch.ase_calculator import MetatomicCalculator
                torch.set_num_threads(a.threads)
                device = pick_device(a.device)
                kw = dict(device=device, non_conservative=False)
                if a.extensions_directory:
                    kw["extensions_directory"] = a.extensions_directory
                calc = MetatomicCalculator(a.model, **kw)
                if a.ref_model:
                    calc_ref = MetatomicCalculator(a.ref_model, **kw)
                print(f"[model] target {a.model} on {device}")
            atoms = Atoms(el, positions=pos, cell=box, pbc=True); atoms.wrap()
            if ref is not None and "timestep" in ref.files and ref_rows is not None:
                assert int(ref["timestep"][ref_rows[f]]) == step, f"timestep mismatch at frame {f}"
            atoms.calc = calc
            e_t = atoms.get_potential_energy()
            if calc_ref is not None:
                atoms.calc = calc_ref
                e_r = atoms.get_potential_energy()
                if ref is not None and n_new == 0 and f in ref_rows:
                    diff = e_r - float(E_ref_all[ref_rows[f]])
                    print(f"[verify] ref-model vs {a.ref_key} in {Path(a.ref_npz).name}: {diff:+.2e} eV")
                    assert abs(diff) < 5e-3, "ref-model does not reproduce the stored reference energy"
            else:
                e_r = float(E_ref_all[ref_rows[f]])
            done[f] = (step, e_t, e_r, pair_hist(el, pos, box, sel1, sel2, meta["rmax"], a.nbins))
            n_new += 1
            if n_new % 20 == 0:
                _save(cache_path, done, hist_all, meta)
                print(f"[eval] {n_new} new frames, {(time.time()-t0)/n_new:.1f} s/frame", flush=True)
    if need_hist and hist_rows:
        if a.stop is None:
            meta["n_frames"] = last_f + 1
        hist_all = np.zeros((last_f + 1 - a.start, a.nbins), dtype=np.int16)
        for f, hrow in hist_rows.items():
            hist_all[f - a.start] = hrow
    _save(cache_path, done, hist_all, meta, complete=hist_all is not None)
    if not done:
        raise SystemExit("no frames evaluated (check --stride/--start/--stop and the reference frames)")

    # ---- analysis
    fr = np.array(sorted(done))
    E_tgt = np.array([done[f][1] for f in fr]); E_ref = np.array([done[f][2] for f in fr])
    A = np.array([done[f][3] for f in fr], dtype=float)
    h = E_tgt - E_ref
    hc = h - h.mean()
    edges = np.linspace(0, meta["rmax"], a.nbins + 1); r = 0.5 * (edges[1:] + edges[:-1])
    norm = rdf_norm(meta["n1"], meta["n2"], same, meta["vol"], edges)
    g_traj = (hist_all.astype(float).mean(0) if hist_all is not None else A.mean(0)) * norm
    w = np.exp(-beta * hc - (-beta * hc).max())
    ess = w.sum() ** 2 / (w ** 2).sum() / len(w)
    print(f"\n=== {len(fr)} frames evaluated (stride {a.stride}), T = {a.temperature:g} K ===")
    print(f"mean(h) = {h.mean():+.4f} eV (constant offset, cancels)   std(h) = {hc.std(ddof=1):.4f} eV   "
          f"beta*std(h) = {beta*hc.std(ddof=1):.2f}")
    print(f"Kish ESS fraction (exact reweighting) = {ess:.3g}   skew = {((hc/hc.std())**3).mean():+.2f}  "
          f"ex.kurt = {((hc/hc.std())**4).mean()-3:+.2f}")
    if beta * hc.std(ddof=1) > 1.5:
        print("NOTE: beta*std(h) > 1.5 -- linear / cumulant2 / exact estimates are unreliable at this spread;"
              " treat them as sensitivity estimates (see the module docstring).")

    est = estimators(A, h, beta, a.min_counts)
    rng = np.random.default_rng(1)
    boot = {k: [] for k in est}
    for _ in range(a.n_boot):
        idx = rng.integers(0, len(A), len(A))
        e = estimators(A[idx], h[idx], beta, a.min_counts)
        for k in e:
            boot[k].append(g_traj * e[k])
    pred = {k: g_traj * v for k, v in est.items()}
    pred_sd = {k: np.std(np.array(v), axis=0, ddof=1) for k, v in boot.items()}

    g_act = None
    if a.actual_trajectory:
        Aact = []; nn = None
        for f, step, el, pos, box in iter_frames(a.actual_trajectory, 0, None, lambda f: True, a.types_are_z):
            if nn is None:
                nn = (*counts(el, sel1, sel2), float(box.prod()))
            Aact.append(pair_hist(el, pos, box, sel1, sel2, meta["rmax"], a.nbins))
        g_act = np.mean(Aact, axis=0) * rdf_norm(nn[0], nn[1], same, nn[2], edges)
        print(f"[actual] RDF from {len(Aact)} frames of {Path(a.actual_trajectory).name}")

    summary = {"n_frames": int(len(fr)), "stride": a.stride, "temperature": a.temperature,
               "mean_h_eV": float(h.mean()), "std_h_eV": float(hc.std(ddof=1)),
               "beta_std_h": float(beta * hc.std(ddof=1)), "ess_fraction": float(ess)}
    observables = get_observables()
    if observables:
        keys = ("g_max", "g_min", "g_infl")
        def oa(g):
            o = observables(r, g)
            return np.array([o[k] if o else np.nan for k in keys])
        base = oa(g_traj)
        obs_boot = {k: np.array([oa(g) for g in v]) for k, v in boot.items()}
        act = oa(g_act) if g_act is not None else None
        print(f"\n{'observable':>9s} | {'trajectory':>10s} {'actual':>8s} | predicted (+- bootstrap): "
              f"{'linear':>17s} {'cumulant1':>17s} {'cumulant2':>17s} {'exact':>17s}")
        summary["observables"] = {}
        for i, k in enumerate(keys):
            cells = " ".join(f"{oa(pred[m])[i]:8.4f}+-{np.nanstd(obs_boot[m][:, i], ddof=1):6.4f}"
                             for m in ("linear", "cumulant1", "cumulant2", "exact"))
            print(f"{k:>9s} | {base[i]:10.4f} {'' if act is None else f'{act[i]:8.4f}':>8s} | {cells}")
            summary["observables"][k] = {"trajectory": float(base[i]),
                                         "actual": None if act is None else float(act[i]),
                                         "predicted": {m: float(oa(pred[m])[i]) for m in pred},
                                         "predicted_sd_bootstrap": {m: float(np.nanstd(obs_boot[m][:, i], ddof=1)) for m in pred}}

    cols = ["r", "g_trajectory"] + [f"g_{k}" for k in pred] + [f"sd_{k}" for k in pred] + (["g_actual"] if g_act is not None else [])
    table = np.column_stack([r, g_traj] + [pred[k] for k in pred] + [pred_sd[k] for k in pred] + ([g_act] if g_act is not None else []))
    np.savetxt(outdir / f"{name}_rdf.csv", table, delimiter=",", header=",".join(cols), comments="")
    np.savez(outdir / f"{name}_h.npz", frames=fr, E_tgt=E_tgt, E_ref=E_ref, h=h)
    (outdir / f"{name}_summary.json").write_text(json.dumps(summary, indent=1))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    m = (r > 1.0) & (r < min(6.0, r.max()))
    for ax, logy in zip(axs, (False, True)):
        ax.plot(r[m], g_traj[m], "k-", lw=1.4, label="trajectory (reference potential)")
        if g_act is not None:
            ax.plot(r[m], g_act[m], "r-", lw=1.4, label="actual (target-model run)")
        for k, c in (("linear", "tab:blue"), ("cumulant1", "tab:green"), ("exact", "tab:orange")):
            ax.plot(r[m], pred[k][m], "--", color=c, lw=1.1, label=f"reweighted: {k}")
        ax.set_xlabel("r (A)"); ax.set_ylabel(f"g(r) {'-'.join(sel1)}-{'-'.join(sel2)}")
        if logy:
            ax.set_yscale("log"); ax.set_ylim(max(1e-3, g_traj[m].min() * 0.5), g_traj[m].max() * 1.5)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"{name}: {len(fr)} frames, beta*std(h) = {beta*hc.std(ddof=1):.2f}", fontsize=9)
    fig.savefig(outdir / f"{name}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"\n-> {outdir}/{name}_{{rdf.csv,h.npz,summary.json}} and {name}.png")


def _save(path, done, hist_all, meta, complete=False):
    fr = sorted(done)
    extra = {}
    if hist_all is not None:
        extra = dict(hist_all=hist_all, hist_all_complete=np.array(complete))
    np.savez(path, frames=np.array(fr), steps=np.array([done[f][0] for f in fr]),
             E_tgt=np.array([done[f][1] for f in fr]), E_ref=np.array([done[f][2] for f in fr]),
             hist=np.array([done[f][3] for f in fr]), meta=np.array(meta, dtype=object), **extra)


if __name__ == "__main__":
    main()
