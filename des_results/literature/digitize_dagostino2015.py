#!/usr/bin/env python3
"""
Digitise Fig. 5 of D'Agostino, Gladden, Mantle, Abbott, Ahmed, Al-Murshedi, Harris, PCCP 2015, 17, 15297
(doi 10.1039/C5CP01493J): PFG-NMR self-diffusion coefficients in aqueous ethaline, glyceline and reline at 20 C vs water
content (wt%). Source: the open-access author version (Cambridge repository, handle 1810/248503), page 10; the figure is
vector graphics, so the values are read exactly from the drawing (no image tracing): marker centres, axes calibrated on
the major tick marks (x 0, 2.5, ..., 17.5 wt%; y 0, 2, ..., 18 x 1e-11 m^2/s; residual of the tick fit < 0.002).

The author PDF contains five figure objects on page 10 (tracked changes): (a) ethaline, (b) glyceline, (c) reline as
published, plus two older copies of the ethaline panel (one of them in place of (c), the version before the legend
correction); they are told apart by the drawing transform and only the three published panels are used (the reline panel
is the one with four series, urea in magenta). Legend markers (inside the legend, x < 1 wt%, D > 13) are dropped.

Series (colour in the figure): water (black), OH Ch+ (red, choline hydroxyl proton), aliphatic Ch+ (blue), OH EG (magenta,
ethaline) / urea (magenta, reline), aliphatic EG (green, ethaline). Molecular diffusion = aliphatic signals (and urea);
the hydroxyl-proton signals exchange with water and are not molecular self-diffusion.
x_w = n_w / (n_w + n_ChCl + n_HBD) with ChCl:HBD = 1:2 (as in the GAFF and MLIP data); M(ChCl) 139.62, M(EG) 62.068,
M(urea) 60.056, M(H2O) 18.015 g/mol.

Note on the water contents: the paper's table lists samples at 2.5-20 wt% (0.37-3.61 mol water per ChCl:2HBD), while the
data in Figs. 1 and 5 lie at 0, 0.41, 0.83, 2.1, 4.24, 6.42, 8.64, 13.1, 17.8 wt%. The x values are taken as plotted.
Reline: from 6.42 wt% on, the water and OH Ch+ points coincide (merged NMR peaks, fast exchange; the paper: "above 10 wt%");
those water values are flagged "merged_OH".

Usage: python digitize_dagostino2015.py <author-version.pdf>   (needs mutool)
Output: dagostino2015_fig5.csv (all series, wt% and x_w).
"""
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PANELS = {"139.59387": "chcl_ethylene_glycol", "141.06119": "chcl_glycerol", "143.11673": "chcl_urea"}   # x offset
COL = {"0": "black", "1 0 0": "red", "0 0 1": "blue", "1 0 1": "magenta", "0 .502 0": "green"}
SERIES = {"chcl_ethylene_glycol": {"black": "water", "red": "OH_choline", "blue": "choline", "magenta": "OH_EG",
                                   "green": "ethylene_glycol"},
          "chcl_glycerol": {"black": "water", "red": "OH_choline", "blue": "choline", "magenta": "OH_glycerol",
                            "green": "glycerol"},
          "chcl_urea": {"black": "water", "red": "OH_choline", "blue": "choline", "magenta": "urea"}}
M = {"ChCl": 139.62, "chcl_ethylene_glycol": 62.068, "chcl_urea": 60.056, "chcl_glycerol": 92.094, "H2O": 18.015}


def x_w(system, wt):
    nw = wt / M["H2O"]
    n_des = (100 - wt) / (M["ChCl"] + 2 * M[system])
    return nw / (nw + 3 * n_des)


def paths(xml):
    for el in ET.fromstring(xml).iter():
        if el.tag not in ("fill_path", "stroke_path"):
            continue
        a, b, c, d, e, f = map(float, el.get("transform").split())
        key = f"{e:.5f}".rstrip("0")
        if key not in PANELS:
            continue
        T, o = np.array([[a, b], [c, d]]), np.array([e, f])
        subs, cur = [], []
        for p in el:
            if p.tag == "moveto":
                if cur:
                    subs.append(cur)
                cur = [(float(p.get("x")), float(p.get("y")))]
            elif p.tag == "lineto":
                cur.append((float(p.get("x")), float(p.get("y"))))
            elif p.tag == "curveto":
                cur += [(float(p.get("x" + k)), float(p.get("y" + k))) for k in "123"]
        if cur:
            subs.append(cur)
        yield PANELS[key], el.tag, el.get("color"), [np.array(s) @ T + o for s in subs]


def calibrate(segs):
    S = np.array(segs)
    dx, dy = np.abs(S[:, 1, 0] - S[:, 0, 0]), np.abs(S[:, 1, 1] - S[:, 0, 1])
    L = np.hypot(dx, dy)
    h, v = dy < 0.01, dx < 0.01
    xspine_y = S[h][L[h].argmax()][0, 1]
    yspine_x = S[v][L[v].argmax()][0, 0]
    tv, th = L[v][L[v] < 5].max(), L[h][L[h] < 5].max()                      # major tick lengths
    xt = np.sort([S[i, 0, 0] for i in np.where(v & (np.abs(L - tv) < 0.05)
                                               & (np.abs(S[:, :, 1] - xspine_y).min(1) < 0.05))[0]])
    yt = np.sort([S[i, 0, 1] for i in np.where(h & (np.abs(L - th) < 0.05)
                                               & (np.abs(S[:, :, 0] - yspine_x).min(1) < 0.05))[0]])[::-1]
    assert len(xt) == 8 and len(yt) == 10, (len(xt), len(yt))
    px, py = np.polyfit(xt, 2.5 * np.arange(8), 1), np.polyfit(yt, 2.0 * np.arange(10), 1)
    assert np.abs(np.polyval(px, xt) - 2.5 * np.arange(8)).max() < 0.01
    assert np.abs(np.polyval(py, yt) - 2.0 * np.arange(10)).max() < 0.01
    return px, py


def main():
    xml = subprocess.run(["mutool", "trace", sys.argv[1], "10"], capture_output=True, text=True, check=True).stdout
    segs, marks = defaultdict(list), defaultdict(list)
    for panel, tag, color, subs in paths(xml):
        if tag == "stroke_path" and color == "0":
            segs[panel] += [s for s in subs if len(s) == 2]
        if tag == "fill_path" and color in COL:
            P = np.vstack(subs)
            marks[panel].append((COL[color], (P.min(0) + P.max(0)) / 2))
    rows = []
    for panel in PANELS.values():
        px, py = calibrate(segs[panel])
        for color, c in marks[panel]:
            wt, D = float(np.polyval(px, c[0])), float(np.polyval(py, c[1]))
            if wt < 1.0 and D > 13:                                                 # legend marker
                continue
            wt = max(wt, 0.0)
            rows.append(dict(system=panel, T_K=293.15, wt_pct=round(wt, 2), x_w=round(x_w(panel, wt), 4),
                             series=SERIES[panel][color], D_1e11_m2_s=round(D, 2)))
    df = pd.DataFrame(rows).sort_values(["system", "series", "wt_pct"])
    ur = df[df.system == "chcl_urea"].pivot(index="wt_pct", columns="series", values="D_1e11_m2_s")
    merged = ur.index[np.isclose(ur["water"], ur["OH_choline"], atol=0.05)]
    df["flag"] = np.where((df.system == "chcl_urea") & (df.series == "water") & df.wt_pct.isin(merged), "merged_OH", "")
    for s, n in df.groupby(["system", "series"]).size().items():
        assert n in (8, 9), (s, n)
    out = HERE / "dagostino2015_fig5.csv"
    with open(out, "w") as f:
        f.write("# D'Agostino et al., PCCP 2015, 17, 15297 (doi 10.1039/C5CP01493J), Fig. 5, PFG NMR at 20 C (293.15 K);"
                " digitised from the vector graphics by digitize_dagostino2015.py. D in 1e-11 m^2/s.\n"
                "# x_w = water / (water + ChCl + 2 HBD); wt_pct as plotted (see the script on the paper's table).\n"
                "# flag merged_OH: reline water peak merged with the choline OH peak.\n")
        df.to_csv(f, index=False)
    print(df.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
