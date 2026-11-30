#!/usr/bin/env python3
"""
Self-diffusion coefficients from the NVT viscosity runs (PET-MAD-1.5-S + D3), as self_diffusion.py does for the NPT
runs, after cleaning the raw LAMMPS xyz dumps of their restart overlaps.

Input:  PET-MAD-D3/<run>/nvt_production.xyz -- LAMMPS `dump xyz` (wrapped positions, every 100 steps = 0.05 ps),
        appended by restarted jobs; headers either " Atoms. Timestep: N" or extxyz with Lattice (added by hand).
        Box bounds (lo, hi) per run from the user (NVT: constant cubic box), BOX below.
Cleaning (as scan/cleanup-trj.py --keep last): a frame supersedes every previously kept frame with timestep >= its
        own (restart from a checkpoint: the restarted job continues the trajectory). The kept timeline must be
        evenly spaced (its modal step) and span 10 000 000 steps (5 ns; it may start at the production offset, e.g.
        100 000 in the *_resampled files), otherwise the run is reported incomplete and not analysed.
        Input file: --src (default nvt_production.xyz; nvt_production_resampled.xyz for benzene and chloroform).
        --min-step S drops all frames with timestep < S before cleaning; the timeline then only has to be evenly
        spaced (benzene: the first 24 145 frames, steps 100 000-1 310 500, are two jobs writing into the same file
        alternately (300 to 6600 steps apart); the trajectory is used from the restart at step 1 310 000 on, 4.4 ns).
        Output: PET-MAD-D3/<run>/nvt_production_clean.xyz (extxyz, ASE-readable: Lattice, pbc, timestep, box_lo;
        positions copied unchanged).
Continuity check: heavy-atom displacement between consecutive kept frames (minimum image); a step > JUMP_A
        (0.05 ps) is a seam. The raw file is deleted only with --delete-raw and only if the timeline is complete
        and no seam is found.
D:      molecular COM MSD with self_diffusion.py (molecules, unwrap with constant L, msd_fft, fit_D; FIT_PS,
        N_BLOCKS x BLOCK_FIT_PS), stride 5 (0.25 ps). Seams, if any, split the MSD into independent pieces.
        D_YH with L and the model's own viscosity ("Simulated Solvent Properties.csv"), its uncertainty propagated
        to first order as in self_diffusion_vs_exp.build().
Output: self_diffusion_nvt.csv (+ log on stdout, with the NPT values of self_diffusion.csv for comparison).
"""
import argparse
import csv
import math
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import self_diffusion as sd  # noqa: E402

BOX = {  # run: (lo, hi) in A, cubic, from the user (2026-11-21)
    "PET-MAD-D3/oxidane-pet-mad-d3_bulk": ("3.9459260307686450e-01", "2.1158266476295996e+01"),
    "PET-MAD-D3/acetic-acid-pet-mad-d3_bulk": ("4.1505622906328740e-02", "2.2810039582491275e+01"),
    "PET-MAD-D3/benzene-pet-mad-d3_bulk": ("7.3782245756651405e-02", "2.3007157570130936e+01"),
    "PET-MAD-D3/chloroform-pet-mad-d3_bulk": ("-4.6285972806938996e-01", "3.0356740614710596e+01"),
}
SPAN = 10_000_000          # production length in steps (5 ns at 0.5 fs)
JUMP_A = 1.5
STRIDE = 5


def header_step(line):
    if line.startswith(" Atoms. Timestep:"):
        return int(line.split()[-1])
    return int(line.split("timestep=")[1].split()[0])


def scan(path):
    """Byte offset and timestep of every complete frame. A frame is "<n>\\n<header>\\n" + n atom lines; frames whose
    header is not followed by exactly n atom lines up to the next header (e.g. two jobs writing into one file at
    once) are skipped and counted."""
    with open(path, "rb") as f:
        n = int(f.readline())
    offs, steps, bad = [], [], 0
    prev_off = prev_line = None
    hdr = []                                           # (offset of count line, line index of header, timestep)
    with open(path, "rb") as f:
        i, off = 0, 0
        for line in f:
            if line.startswith(b" Atoms. Timestep:") or line.startswith(b"Lattice="):
                ok = prev_line is not None and prev_line.strip() == str(n).encode()
                hdr.append((prev_off if ok else None, i, header_step(line.decode())))
            prev_off, prev_line = off, line
            off += len(line)
            i += 1
        total = i
    for k, (o, li, t) in enumerate(hdr):
        nxt = hdr[k + 1][1] - 1 if k + 1 < len(hdr) else total     # line index of the next count line (or EOF)
        if o is None or nxt - li - 1 != n:
            bad += 1
            continue
        offs.append(o)
        steps.append(t)
    if bad:
        print(f"  {bad} incomplete/corrupt frames skipped in {Path(path).name}", flush=True)
    return np.array(offs), np.array(steps, dtype=np.int64), n


def keep_last(steps):
    kept = []
    for i, t in enumerate(steps):
        while kept and steps[kept[-1]] >= t:
            kept.pop()
        kept.append(i)
    return np.array(kept)


def write_clean(raw, out, offs, kept, n, L, lo):
    lat = f'Lattice="{L} 0.0 0.0 0.0 {L} 0.0 0.0 0.0 {L}" Properties=species:S:1:pos:R:3 pbc="T T T"'
    pos = np.empty((len(kept), n, 3), np.float32)
    sym = None
    with open(raw, "rb") as f, open(out, "w") as g:
        for k, i in enumerate(kept):
            f.seek(offs[i])
            f.readline()
            t = header_step(f.readline().decode())
            rows = [f.readline().decode() for _ in range(n)]
            g.write(f"{n}\n{lat} timestep={t} box_lo=\"{lo} {lo} {lo}\"\n")
            g.writelines(rows)
            sp = [r.split() for r in rows]
            if sym is None:
                sym = [s[0] for s in sp]
            pos[k] = np.array([s[1:4] for s in sp], dtype=np.float32)
    return pos, sym


def msd_pieces(com, cuts):
    """Origin-weighted mean MSD over independent pieces (no lag across a cut)."""
    edges = [0] + sorted(cuts) + [len(com)]
    num, den = np.zeros(len(com)), np.zeros(len(com))
    for a, b in zip(edges[:-1], edges[1:]):
        m = b - a
        if m < 2:
            continue
        num[:m] += sd.msd_fft(com[a:b]) * (m - np.arange(m))
        den[:m] += m - np.arange(m)
    ok = den > 0
    return num[ok] / den[ok]


RUN_ROOT = sd.RUN_ROOT      # trajectories outside the repo (see self_diffusion.py); nvt_diffusion_cscs.py overrides it


def analyse(run, delete_raw, src_name="nvt_production.xyz", min_step=None, max_step=None, allow_gaps=False):
    d = RUN_ROOT / run
    raw, out = d / src_name, d / "nvt_production_clean.xyz"
    lo, hi = BOX[run]
    L = float(Decimal(hi) - Decimal(lo))
    src = raw if raw.is_file() else out
    offs, steps, n = scan(src)
    if min_step is not None:
        sel = steps >= min_step
        offs, steps = offs[sel], steps[sel]
    if max_step is not None:                       # e.g. a production run continued beyond 5 ns (benzene, PET-SOL-S + D3)
        sel = steps <= max_step
        offs, steps = offs[sel], steps[sel]
    kept = keep_last(steps)
    tk = steps[kept]
    dstep = np.diff(tk)
    step0 = int(np.bincount(dstep).argmax()) if len(dstep) else 0
    span_ok = (tk[-1] - tk[0] == SPAN or (min_step is not None and tk[0] == min_step)
               or (max_step is not None and tk[-1] == max_step and tk[0] == 0))   # run deliberately cut at max_step
    gaps = np.where(dstep != step0)[0]             # missing frames after kept frame index g (allow_gaps: cut there)
    complete = span_ok and (not len(gaps) or (allow_gaps and np.all(dstep % step0 == 0)))
    if len(gaps):
        print(f"  {len(gaps)} gaps in the timeline ({int((dstep[gaps] // step0 - 1).sum())} missing frames) at steps "
              f"{', '.join(str(tk[g]) for g in gaps[:10])}{' ...' if len(gaps) > 10 else ''}"
              f"{'; treated as cuts' if allow_gaps else ''}", flush=True)
    dt_frame = step0 * 0.0005                      # ps per kept frame (0.5 fs timestep)
    print(f"{run}: {len(steps)} frames in {src.name}, {len(steps) - len(kept)} superseded, kept {len(kept)} "
          f"(steps {tk[0]}..{tk[-1]}, every {step0}), complete timeline: {complete}", flush=True)
    if not complete:
        print("  -> incomplete, not analysed", flush=True)
        return None
    if src == raw:
        pos, sym = write_clean(raw, out, offs, kept, n, L, lo)
    else:
        from ase.io import iread
        pos = np.array([a.positions for a in iread(str(out), format="extxyz")], np.float32)
        sym = None
        with open(out) as f:
            f.readline(); f.readline()
            sym = [f.readline().split()[0] for _ in range(n)]
    heavy = np.array([s != "H" for s in sym])
    step = np.diff(pos[:, heavy], axis=0).astype(np.float64)
    step -= L * np.round(step / L)
    smax = np.linalg.norm(step, axis=2).max(1)
    junctions = np.where(np.diff(kept) != 1)[0]
    seams = np.where(smax > JUMP_A)[0]
    if len(seams):
        print(f"  seams after steps {', '.join(str(tk[i]) for i in seams)} "
              f"(max heavy-atom step {', '.join(f'{smax[i]:.2f}' for i in seams)} A)", flush=True)
    print(f"  heavy-atom max step per frame ({dt_frame:g} ps): median {np.median(smax):.2f}, max {smax.max():.2f} A; "
          f"{len(junctions)} restart junctions (max step there "
          f"{', '.join(f'{smax[j]:.2f}' for j in junctions)} A); seams (> {JUMP_A} A): {len(seams)}", flush=True)
    if delete_raw and src == raw and not len(seams):
        from ase.io import read
        a, b = read(str(out), index=0, format="extxyz"), read(str(out), index=-1, format="extxyz")
        assert len(a) == n and b.info["timestep"] == tk[-1] and np.allclose(a.cell.lengths(), L)
        raw.unlink()
        print(f"  clean file verified ({out.name}); raw file deleted", flush=True)
    stride = max(1, round(STRIDE * sd.DT_FRAME_PS / dt_frame))    # 0.25 ps between analysed frames
    P = pos[::stride].astype(np.float64)
    del pos
    for k0 in range(min(len(P), 200)):            # topology from the first frame with intact molecules (a proton
        try:                                       # may sit on a neighbour in frame 0, e.g. acetic acid), kept fixed
            lab, nmol, formula = sd.molecules(sym, P[k0], L)
            break
        except ValueError:
            continue
    else:
        raise ValueError("no frame with identical molecules among the first 200 analysed frames")
    if k0:
        print(f"  molecules from analysed frame {k0} (earlier frames have a transferred proton)", flush=True)
    xu = sd.unwrap(P, np.full(len(P), L))
    m = np.array([sd.atomic_masses[sd.atomic_numbers[s]] for s in sym])
    M = np.bincount(lab, weights=m)
    com = np.stack([np.stack([np.bincount(lab, weights=m * xu[t, :, k]) for k in range(3)], 1)
                    for t in range(len(xu))]) / M[None, :, None]
    com -= ((com * M[None, :, None]).sum(1) / M.sum())[:, None, :]
    dt = stride * dt_frame
    cuts = sorted({s // stride + 1 for s in np.concatenate([seams, gaps]).astype(int)})
    msd = msd_pieces(com, cuts)
    t = np.arange(len(msd)) * dt
    D, alpha = sd.fit_D(t[1:], msd[1:], sd.FIT_PS)
    nb = len(com) // sd.N_BLOCKS
    tb = np.arange(nb) * dt
    Db = []
    for b in range(sd.N_BLOCKS):                   # blocks also split at seams/gaps (no lag across a cut)
        mb = msd_pieces(com[b * nb:(b + 1) * nb], [c - b * nb for c in cuts if b * nb < c < (b + 1) * nb])
        Db.append(sd.fit_D(np.arange(len(mb))[1:] * dt, mb[1:], sd.BLOCK_FIT_PS)[0])
    # diagnostics per continuous piece (between seams/gaps): D from its own MSD (pieces >= 600 ps) and the median
    # heavy-atom step per frame (a piece dumped at another interval than its timestep labels would stand out)
    edges = [0] + list(cuts) + [len(com)]
    pieces = []
    for a, b in zip(edges[:-1], edges[1:]):
        if (b - a) * dt >= 600:
            mp = sd.msd_fft(com[a:b])
            Dp = sd.fit_D(np.arange(len(mp))[1:] * dt, mp[1:], sd.FIT_PS)[0]
            fa, fb = a * stride, min(b * stride, len(smax))
            pieces.append(f"{a * dt:.0f}-{b * dt:.0f}ps:D={Dp:.3f}:step={np.median(smax[fa:fb]):.3f}")
    if pieces:
        print(f"  pieces: {' | '.join(pieces)}", flush=True)
    return dict(run=run, formula=formula, n_mol=nmol, n_frames=len(com), t_ps=round(t[-1], 2), L_A=L,
                D_pieces=" ".join(pieces),
                n_superseded=len(steps) - len(kept), n_junctions=len(junctions), n_seams=len(seams),
                D_PBC=D, D_PBC_err=float(np.std(Db, ddof=1) / np.sqrt(sd.N_BLOCKS)),
                D_blocks=" ".join(f"{x:.3f}" for x in Db), alpha=alpha)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=list(BOX))
    ap.add_argument("--delete-raw", action="store_true")
    ap.add_argument("--src", default="nvt_production.xyz", help="raw input file name in each run directory")
    ap.add_argument("--min-step", type=int, default=None, help="drop frames with timestep below this before cleaning")
    ap.add_argument("--max-step", type=int, default=None, help="drop frames with timestep above this before cleaning")
    ap.add_argument("--eta-only", action="store_true",
                    help="no MSD: only update eta_sim_mPas, D_YH, D_YH_err of self_diffusion_nvt.csv from the viscosities")
    args = ap.parse_args()
    with open(sd.CSV, newline="") as f:
        allp = list(csv.DictReader(f))
    props = {r["Run"].strip(): r for r in allp if r["Run"].strip()}
    by_name = {(r["Solvent"], r["Model"]): r for r in allp}     # rows without a Run (PET-MAD-1.5-S water)
    if args.eta_only:
        path = HERE / "self_diffusion_nvt.csv"
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
            keys = list(rows[0])
        for r in rows:
            p = props.get(r["run"]) or by_name.get((r["solvent"], r["model"]))
            if p is None:                          # e.g. PET-MAD-1.5-S water: no Run in the CSV, not in the tables
                print(f"{r['run']}: no row with this Run in {sd.CSV.name}, D_YH not updated")
                continue
            eta, seta = float(p["Simulated viscosity"]), float(p["Viscosity uncertainty"])
            dyh = sd.yh(float(r["L_A"]), eta)
            old = r["D_YH"]
            r.update(eta_sim_mPas=f"{eta:.4g}", D_YH=f"{float(r['D_PBC']) + dyh:.4g}",
                     D_YH_err=f"{math.hypot(float(r['D_PBC_err']), dyh * seta / eta):.4g}")
            print(f"{r['solvent']:14s} {r['model']:11s} eta {eta:.3f}+-{seta:.3f}  D_YH {old} -> {r['D_YH']} +- {r['D_YH_err']}")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        return
    with open(HERE / "self_diffusion.csv", newline="") as f:
        npt = {r["run"]: r for r in csv.DictReader(f)}
    out_csv = HERE / "self_diffusion_nvt.csv"
    old = {}
    if out_csv.is_file():
        with open(out_csv, newline="") as f:
            old = {r["run"]: r for r in csv.DictReader(f)}
    for run in args.runs:
        res = analyse(run, args.delete_raw, args.src, args.min_step, args.max_step)
        if res is None:
            continue
        p = props[run]
        eta, seta = float(p["Simulated viscosity"]), float(p["Viscosity uncertainty"])
        dyh = sd.yh(res["L_A"], eta)
        res.update(solvent=p["Solvent"], model=p["Model"], eta_sim_mPas=eta, D_YH=res["D_PBC"] + dyh,
                   D_YH_err=math.hypot(res["D_PBC_err"], dyh * seta / eta))
        o = npt.get(run, {})
        print(f"  {res['formula']} x {res['n_mol']}: NVT D_PBC {res['D_PBC']:.3f} +- {res['D_PBC_err']:.3f} "
              f"(alpha {res['alpha']:.2f}), D_YH {res['D_YH']:.3f} +- {res['D_YH_err']:.3f}  |  "
              f"NPT D_PBC {o.get('D_PBC', '?')} +- {o.get('D_PBC_err', '?')}, D_YH {o.get('D_YH', '?')}", flush=True)
        old[run] = {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in res.items()}
        keys = ["solvent", "model", "run", "formula", "n_mol", "n_frames", "t_ps", "L_A", "n_superseded",
                "n_junctions", "n_seams", "D_PBC", "D_PBC_err", "D_blocks", "alpha", "eta_sim_mPas", "D_YH", "D_YH_err"]
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in old.values():
                w.writerow({k: r.get(k, "") for k in keys})


if __name__ == "__main__":
    main()
