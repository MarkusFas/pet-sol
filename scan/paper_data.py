"""
Loader for the scan paper data written by export_paper_data.py (paper-data/<model>/<Ion>.npz).

    d = paper_data.load("pet-sol", "Cs")

returns the stored arrays (r, g, g_members (M, nb), counts, g_sampling_se, metadata) plus the PMF,
which is derived here rather than stored:
    W              -ln g                       (k_B T, nan where g = 0)
    W_members      -ln g_members
    W_sampling_se  SE(g) / g                   first-order propagation
    W_committee    std (ddof=1) of W_members   nan in bins with fewer than min_counts pairs
    g_committee    std (ddof=1) of g_members   same masking
Paper-table scalars stored per system (see export_paper_data.py): r_max, r_min, dF (+ sigmas), mrt_ps,
mrt_sigma_ps, mrt_cutoff_A, cn (to r_min, + sigmas), cn_mrt_shell (to mrt_cutoff_A, + sigmas).
Models without an LLPR ensemble (pet-sol-d3) have g_members of shape (0, nb) and all-nan committee sigmas.
"""
from pathlib import Path

import numpy as np

import llpr_pmf as lp

DATA_DIR = Path(__file__).resolve().parent / "paper-data"


def load(model, ion, data_dir=DATA_DIR, min_counts=1):
    with np.load(Path(data_dir) / model / f"{ion}.npz") as z:
        d = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    d["W"] = lp.pmf(d["g"])
    d["W_members"] = lp.pmf(d["g_members"])
    d["W_sampling_se"] = lp.sampling_sigma_w({"g0": d["g"]}, d["g_sampling_se"])
    if len(d["g_members"]) > 1:
        d["W_committee"] = lp.committee_sigma_w({"W": d["W_members"], "counts": d["counts"]}, min_counts)
        d["g_committee"] = np.where(d["counts"] >= min_counts, np.std(d["g_members"], axis=0, ddof=1), np.nan)
    else:                                   # no LLPR ensemble (PET-SOL-S + D3)
        d["W_committee"] = d["g_committee"] = np.full_like(d["g"], np.nan)
    return d
