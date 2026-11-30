#!/usr/bin/env python3
"""
LLPR committee uncertainty of dF used in the paper (from 2026-11-21): each member's dF shift is the
first-order cumulant (cumulant1, as in rdf_cov_reweight_F.py)

    dF_k - dF_0 = -beta [ <dV_k>_{W(r_max)} - <dV_k>_{W(r_min)} ],

with the pair-weighted mean energy difference <dV_k> taken over a window W of +-WINDOW bins around the baseline
r_max and r_min bins (WINDOW = 0 reproduces sigma_dF_committee of export_paper_data.py exactly) instead of the
single bin. The committee mean of <dV_k> is zero in every bin, so the expected dF is unchanged; only the
member spread is smoothed. sigma = std over members (ddof=1); no separation of sampling noise.

Input: llpr-result/simpleF/<model>/<Ion>-reweight-rdf.npz (block sums blk_N, blk_S1), <data-dir>/scan_summary.csv
Output: <data-dir>-win<W>/scan_summary.csv and <data-dir>-win<W>/<model>/<Ion>.npz, identical to <data-dir> except
        sigma_dF_committee (csv) / dF_sigma_committee (npz), and paper-figures-win<W>/scan_figure.{png,pdf}.
        The SI table and SI grid are made from this directory:
            make_paper_table.py --data-dir paper-data-cdf-raw-win2
            plot_scan_si.py --data-dir paper-data-cdf-raw-win2 --outdir paper-figures-cdf-raw-win2
"""
import argparse
import os
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# LLPR reweighting results live next to the scan trajectories, outside the repo (since 2026-11-30)
LLPR_RESULT = Path(os.environ.get("PETSOL_SCAN_RUNS", "/home/fasching/PET-SOL/scan")) / "llpr-result"
sys.path.insert(0, str(HERE))
LLPR = {"pet-mad": "PET-MAD-40nn", "pet-sol": "PET-SOL-S-nostress"}


def sigma_window(npz, r_max, r_min, w):
    z = np.load(npz)
    r, beta = z["r"], float(z["beta"])
    N, S1 = z["blk_N"].sum(0), z["blk_S1"].sum(0)                      # (nb,), (nb, M)
    i, j = int(np.argmin(abs(r - r_max))), int(np.argmin(abs(r - r_min)))
    si, sj = slice(max(i - w, 0), i + w + 1), slice(max(j - w, 0), j + w + 1)
    if N[si].sum() == 0 or N[sj].sum() == 0:
        return np.nan
    shift = -beta * (S1[si].sum(0) / N[si].sum() - S1[sj].sum(0) / N[sj].sum())
    return float(np.std(shift, ddof=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "paper-data-cdf-raw"))
    ap.add_argument("--window", type=int, default=2)
    args = ap.parse_args()
    src = Path(args.data_dir)
    dst = src.with_name(f"{src.name}-win{args.window}")
    dst.mkdir(exist_ok=True)
    with open(src / "scan_summary.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        f = LLPR_RESULT / "simpleF" / LLPR.get(row["model"], "-") / f"{row['ion']}-reweight-rdf.npz"
        if f.is_file() and np.isfinite(float(row["dF"])):
            old = float(row["sigma_dF_committee"])
            new = sigma_window(f, float(row["r_argminF"]), float(row["r_min"]), args.window)
            check = sigma_window(f, float(row["r_argminF"]), float(row["r_min"]), 0)
            assert abs(check - old) < 1e-4 * max(1, old), (row["model"], row["ion"], check, old)   # CSV rounding
            row["sigma_dF_committee"] = f"{new:.6g}"
            print(f"{row['model']:8s} {row['ion']:3s} sigma_dF {old:6.3f} -> {new:6.3f}")
    for row in rows:                    # per-ion npz (read by make_paper_table.py / plot_scan_si.py)
        f = src / row["model"] / f"{row['ion']}.npz"
        if not f.is_file():
            continue
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        if "dF_sigma_committee" in d and row["sigma_dF_committee"] != "":
            d["dF_sigma_committee"] = np.array(float(row["sigma_dF_committee"]))
        (dst / row["model"]).mkdir(exist_ok=True)
        np.savez(dst / row["model"] / f.name, **d)
    with open(dst / "scan_summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    import plot_scan_figure as psf
    summary = psf.load_summary(dst / "scan_summary.csv")
    psf.make_figure(summary, dst, "main", HERE / f"paper-figures-win{args.window}" / "scan_figure")


if __name__ == "__main__":
    main()
