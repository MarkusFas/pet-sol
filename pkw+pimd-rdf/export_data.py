#!/usr/bin/env python3
"""
Export the pKw values and the PIMD water RDFs of plot_results.ipynb to CSV (data/).

    data/pkw.csv                model, temperature_K, pk_reweighted, pk_reweighted_std,
                                ddG_nqe, ddG_nqe_std, pk_corrected, pk_corrected_std
    data/rdfs_<model>_<T>.csv   r, g_OO, g_OH, g_HH        (from data/rdfs_<model>_<T>.npz)

pk_corrected = pk_reweighted + ddG_nqe / (ln(10) R T), errors added in quadrature
(ddG in kJ/mol; the notebook uses 2.303 and R = 8.314 J/mol/K, kept here).
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# values copied from plot_results.ipynb (cells 2-3); model ids follow plotstyle.MODEL_STYLE
PKW = {
    # model id:            (T/K, pk_reweighted, std, ddG_nqe (kJ/mol), std)
    "pet-sol":            (330, 11.793771109645133, 0.24391615220069535, -25.8056767763918, 0.3586662482733035),
    "pet-sol-d3":         (330, 10.486620979405568, 0.41538027951462875, -17.16531694541345, 0.4557997201313094),
    "pet-sol-ft-revpbe0": (300, 16.71187092289774, 0.5388695915064208, -20.536755004157598, 0.34715566099399525),
    "pet-sol-ft-r2scan":  (330, 11.886325894462782, 0.3046905226188871, -22.39159123523541, 0.35757231224860897),
    "pet-mad":            (330, 11.582693283730848, 0.32543636186856956, -20.940510525636952, 0.3557518329748535),
    "mace-polar":         (300, 22.031170526255774, 0.4234567890123456, -14.82061706615297, 0.6608197438435882),
    "pet-omol":           (300, 17.071186091037845, 0.3271354588042673, -19.120448893476336, 0.6092896215239079),
}
RDF_MODELS = {"mad": "pet-mad", "mad-D3": "pet-mad-d3", "sol": "pet-sol", "sol-D3": "pet-sol-d3"}
EDGES = np.arange(0.0, 8.001, 0.02)          # histogram edges of the npz files (notebook cell 9)


def main():
    with open(DATA / "pkw.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "temperature_K", "pk_reweighted", "pk_reweighted_std",
                    "ddG_nqe", "ddG_nqe_std", "pk_corrected", "pk_corrected_std"])
        for model, (T, pk, pk_s, dg, dg_s) in PKW.items():
            kT = 2.303 * 8.314 * T / 1000
            w.writerow([model, T, pk, pk_s, dg, dg_s, pk + dg / kT, np.hypot(pk_s, dg_s / kT)])
    print(f"  wrote {DATA / 'pkw.csv'}")

    r = 0.5 * (EDGES[:-1] + EDGES[1:])
    for f in sorted(DATA.glob("rdfs_*.npz")):
        z = np.load(f)
        out = f.with_suffix(".csv")
        np.savetxt(out, np.column_stack([r, z["hist_OO_Vs"], z["hist_OH_Vs"], z["hist_HH_Vs"]]),
                   delimiter=",", header="r,g_OO,g_OH,g_HH", comments="", fmt="%.8g")
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
