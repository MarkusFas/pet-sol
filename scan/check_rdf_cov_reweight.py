#!/usr/bin/env python3
"""
Equivalence checks of rdf_cov_reweight.py output:
  1. against an npz of the old MDAnalysis-based reweight.py run with the SAME bins (box.min()/2, 200 bins),
  2. against i-PI's own CEA() (tools/py/committee-reweight.py) called on the same per-frame histograms and
     committee energies (the reference convention of i-PI: per-frame ensemble mean).
    python check_rdf_cov_reweight.py --new <new.npz> --old <old.npz> --npz <energies.npz> --ref-hist <new>_hist.npz
"""
import argparse
import ast
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--new", required=True); p.add_argument("--old", default=None)
p.add_argument("--npz", required=True, help="energies npz"); p.add_argument("--hist", required=True, help="<new>_hist.npz")
p.add_argument("--ipi", default="/home/fasching/i-pi/tools/py/committee-reweight.py")
p.add_argument("--temperature", type=float, default=330.0)
a = p.parse_args()
new = np.load(a.new)
if a.old:
    old = np.load(a.old)
    print("1. vs old reweight.py output")
    for k in ("rdf_baseline", "rdf_reweighted", "rdf_mean", "rdf_std", "validity"):
        if new[k].shape != old[k].shape:
            print(f"   {k}: shapes differ {new[k].shape} vs {old[k].shape}"); continue
        d = np.abs(new[k] - old[k]).max()
        print(f"   {k:15s} max|new-old| = {d:.2e}   (max |value| {np.abs(old[k]).max():.3g})")
c = np.load(a.hist); npz = np.load(a.npz)
rows = {int(f): i for i, f in enumerate(npz["frame_index"])} if "frame_index" in npz.files else {i: i for i in range(len(npz["energy"]))}
rr = np.array([rows[int(f)] for f in c["frames"]])
E = npz["energy_ensemble"][rr].astype(float); A = c["A"].astype(float)
src = ast.parse(open(a.ipi).read())
ns = {"np": np}
exec(compile(ast.Module([n for n in src.body if isinstance(n, ast.FunctionDef) and n.name in {"CEA", "direct_reweight"}], []), "ipi", "exec"), ns)
kT = 8.617333262e-5 * a.temperature
ipi, _ = ns["CEA"](E, A, kT)                                   # (K, M) reweighted mean counts
edges = c["edges"]; shell = 4 * np.pi / 3 * (edges[1:] ** 3 - edges[:-1] ** 3)
norm = float(np.mean(c["vol"])) / (int(c["n1"]) * int(c["n2"]) * shell)
mine = new["rdf_reweighted"]
Eref_is_mean = True
print("2. vs i-PI CEA() on the same histograms / energies (i-PI reference = per-frame ensemble mean)")
print(f"   max |i-PI*norm - new| = {np.abs(ipi.T * norm - mine).max():.2e}  (new used the stored `energy` as reference: differs from the "
      f"ensemble mean by {np.abs(E.mean(1) - npz['energy'][rr]).max():.1e} eV)")
print(f"   committee std: i-PI ddof=0 vs new ddof=1 ratio at the peak bin = {new['rdf_std'][np.argmax(new['rdf_baseline'])] / (ipi.T * norm).std(0)[np.argmax(new['rdf_baseline'])]:.4f}")
