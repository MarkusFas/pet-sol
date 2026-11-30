#!/usr/bin/env python3
"""
Check how restart overlaps were joined in the cleaned 5 ns NVT stress series of the bulk-solvent viscosity runs
(N. Hooven, CSCS), 2026-11-30. Read-only on SRC; run on CSCS (debug job, mt-env).

For every run dir: the raw stress files (stress_offdiag.dat, stress_offdiag_from1p25.dat, stress_offdiag_resampled.dat
... every "stress_offdiag*.dat" except the cleaned ones) are read in file order; a restart is a step that is <= the
previous step. An overlap is the step range [S_restart, S_end] written twice: OLD (first job, up to S_end) and NEW
(restarted job, from S_restart). The cleaned series stress_offdiag_clean_5ns.dat (steps re-indexed to start at 0 if
needed: OFFSET = first raw production step) is compared with both versions at the overlap steps:
  keep-last  (correct: the restarted job continues the trajectory)  -> clean == NEW over the whole overlap
  keep-first (wrong: old values kept up to S_end, new job appended) -> clean == OLD over the overlap, a seam at S_end
Also reports the volume per segment. Output: one line per overlap + a summary per run (stdout).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOTS = [Path("/capstor/scratch/cscs/nhooven/viscosity_diffusivity_nvt/finished_5ns"),
         Path("/capstor/scratch/cscs/nhooven/pet-mad-d3-comparisons/viscosity_diffusivity_nvt/finished_5ns")]


def read(path):
    with open(path) as f:
        first = f.readline()
    skip = 0 if first[:1].isdigit() or first[:1] == "-" else 1
    d = pd.read_csv(path, sep=r"\s+", comment="#", header=None, skiprows=skip, usecols=[0, 2, 3, 4, 6],
                    on_bad_lines="skip", dtype=str)
    d = d.apply(pd.to_numeric, errors="coerce").dropna()
    return d.to_numpy()


def main():
    only = set(sys.argv[1:])
    for root in ROOTS:
        for d in sorted(root.glob("*_bulk")):
            if only and d.name not in only:
                continue
            clean = d / "stress_offdiag_clean_5ns.dat"
            if not clean.exists():
                print(f"{d.name}: no stress_offdiag_clean_5ns.dat"); continue
            raws = sorted(p for p in d.glob("stress_offdiag*.dat")
                          if "clean" not in p.name and "backup" not in p.name)
            # order raw files by their first step
            data = []
            for p in raws:
                a = read(p)
                if len(a):
                    data.append((a[0, 0], p.name, a))
            data.sort(key=lambda x: x[0])
            if not data:
                print(f"{d.name}: no raw stress files"); continue
            raw = np.concatenate([a for _, _, a in data])
            names = " + ".join(f"{n} [{int(a[0,0])}-{int(a[-1,0])}]" for _, n, a in data)
            c = read(clean)
            steps = raw[:, 0]
            back = np.where(np.diff(steps) <= 0)[0]          # index i: steps[i+1] <= steps[i]  -> restart
            # offset between clean (re-indexed?) and raw steps: match first clean value row to raw
            offset = 0
            first_vals = c[0, 1:4]
            hit = np.where(np.all(np.isclose(raw[:, 1:4], first_vals, rtol=1e-6, atol=1e-6), axis=1))[0]
            if len(hit):
                offset = int(raw[hit[0], 0] - c[0, 0])
            cidx = {int(s) + offset: k for k, s in enumerate(c[:, 0])}
            vols = np.unique(np.round(raw[:, 4], 1))
            print(f"== {d.name}: raw {names}; clean {len(c)} rows, steps {int(c[0,0])}-{int(c[-1,0])} (+offset {offset}); "
                  f"{len(back)} restarts in raw; raw volumes {list(vols)}", flush=True)
            n_last = n_first = n_other = 0
            for i in back:
                s_end, s_re = steps[i], steps[i + 1]
                old_sel = np.where((steps >= s_re) & (steps <= s_end) & (np.arange(len(steps)) <= i))[0]
                new_sel = np.where((steps >= s_re) & (steps <= s_end) & (np.arange(len(steps)) > i))[0]
                common = sorted(set(steps[old_sel].astype(int)) & set(steps[new_sel].astype(int)) & set(cidx))
                if not common:
                    print(f"   restart at index {i}: step {int(s_end)} -> {int(s_re)}: no common steps with clean"); n_other += 1
                    continue
                o = {int(steps[k]): raw[k, 1:4] for k in old_sel}
                n = {int(steps[k]): raw[k, 1:4] for k in new_sel}
                eq_new = np.mean([np.allclose(c[cidx[s], 1:4], n[s], rtol=1e-6, atol=1e-6) for s in common])
                eq_old = np.mean([np.allclose(c[cidx[s], 1:4], o[s], rtol=1e-6, atol=1e-6) for s in common])
                same = np.mean([np.allclose(o[s], n[s], rtol=1e-6, atol=1e-6) for s in common])
                verdict = ("keep-last (ok)" if eq_new > 0.99 and same < 0.5 else
                           "keep-first (WRONG)" if eq_old > 0.99 and same < 0.5 else
                           "old == new (identical restart)" if same > 0.99 else "mixed/unclear")
                n_last += verdict.startswith("keep-last"); n_first += verdict.startswith("keep-first")
                n_other += not (verdict.startswith("keep-last") or verdict.startswith("keep-first"))
                print(f"   overlap steps {int(s_re)}-{int(s_end)} ({(s_end - s_re) * 0.5e-3:.1f} ps, {len(common)} common "
                      f"steps): clean==new {eq_new:.2f}, clean==old {eq_old:.2f}, old==new {same:.2f} -> {verdict}",
                      flush=True)
            print(f"   SUMMARY {d.name}: keep-last {n_last}, keep-first {n_first}, other {n_other}", flush=True)


if __name__ == "__main__":
    main()
