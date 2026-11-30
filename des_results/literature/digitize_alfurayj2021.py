#!/usr/bin/env python3
"""
Digitise Fig. 2 of Alfurayj, Fraenza, Zhang, Pandian, Spittle, Hansen, Dean, Gurkan, Savinell, Greenbaum, Maginn, Sangoro,
Burda, "Solvation Dynamics of Wet Ethaline: Water is the Magic Component", J. Phys. Chem. B 2021, 125, 8888
(doi 10.1021/acs.jpcb.1c04629): PFG-NMR self-diffusion coefficients in ethaline (ChCl:EG 1:2) with 0, 10 and 28.5 wt%
added water (Karl-Fischer checked), vs temperature. Source: the DOE accepted manuscript (OSTI 1865396,
https://www.osti.gov/servlets/purl/1865396), page 7; the figure is vector graphics, so marker centres are read exactly.
Axes calibrated on the major tick marks (x: 1000/T, linear; y: decades, log); legend markers identified by the legend text
next to them (the colour -> water content assignment is checked against the legend labels).

  panel (a)  EG (CH2 signal), filled: black 0, red 10, blue 28.5 wt%
  panel (b)  choline (CH3 signal), open: black 0, red 10, blue 28.5 wt%
  panel (d)  water (green triangles), 10 and 28.5 wt% (the faster of each temperature pair is 28.5 wt%), only up to
             45 C: above, the water and Ch+ OH peaks merge (paper)
Temperatures from the x positions: 298, 308, 318, 328, 338 K (rounded to 0.1 K; deviation from the 10 K grid < 0.2 K).
The paper: uncertainties "typically less than 5%", within the symbol size. x_w = n_w / (n_w + n_ChCl + n_EG).
Usage: python digitize_alfurayj2021.py <accepted-manuscript.pdf>   (needs mutool)
Output: alfurayj2021_fig2.csv (all temperatures).
"""
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M_DES, M_W = 139.62 + 2 * 62.068, 18.015
PANELS = {("82.10002", "305"): "a", ("316.10005", "305"): "b", ("316.10005", "490"): "d"}
XRANGE = {"a": (2.9, 0.1), "b": (2.9, 0.1), "d": (3.1, 0.1)}          # first major x tick, step (1000/T)
YLOW = {"a": -11, "b": -11, "d": -10}                                # decade of the lowest major y tick
SPECIES = {"a": "ethylene_glycol", "b": "choline", "d": "water"}
WT = {"0": 0.0, "1 0 0": 10.0, "0 0 1": 28.5}


def x_w(wt):
    nw = wt / M_W
    return nw / (nw + 3 * (100 - wt) / M_DES)


def panel_of(t):
    v = t.split()
    return PANELS.get((v[4], v[5][:3]))


def parse(xml):
    segs, marks, texts = defaultdict(list), defaultdict(list), []
    for el in ET.fromstring(xml).iter():
        if el.tag == "fill_text":
            a, b, c, d, e, f = map(float, el.get("transform").split())
            for sp in el.iter("span"):
                g = list(sp.iter("g"))
                s = "".join(x.get("unicode") for x in g).strip()
                xy = np.array([float(g[0].get("x")), float(g[0].get("y"))]) @ np.array([[a, b], [c, d]]) + [e, f]
                texts.append((s, xy))
        if el.tag not in ("fill_path", "stroke_path"):
            continue
        p = panel_of(el.get("transform"))
        if p is None:
            continue
        a, b, c, d, e, f = map(float, el.get("transform").split())
        T, o = np.array([[a, b], [c, d]]), np.array([e, f])
        subs, cur = [], []
        for q in el:
            if q.tag == "moveto":
                if cur:
                    subs.append(cur)
                cur = [(float(q.get("x")), float(q.get("y")))]
            elif q.tag == "lineto":
                cur.append((float(q.get("x")), float(q.get("y"))))
            elif q.tag == "curveto":
                cur += [(float(q.get("x" + k)), float(q.get("y" + k))) for k in "123"]
        if cur:
            subs.append(cur)
        col = el.get("color")
        for s in (np.array(s) @ T + o for s in subs):
            ext = s.max(0) - s.min(0)
            if len(s) == 2 and col == "0":
                segs[p].append(s)
            elif len(s) > 2 and ext.max() < 8 and ext.min() > 1.0 and col != "1":
                key = (col, round(float(s[:, 0].mean()), 1), round(float(s[:, 1].mean()), 1))
                marks[p].append((col, (s.min(0) + s.max(0)) / 2))
    return segs, marks, texts


def calibrate(p, segs):
    S = np.array(segs)
    L = np.linalg.norm(S[:, 1] - S[:, 0], axis=1)
    h, v = np.abs(S[:, 1, 1] - S[:, 0, 1]) < 0.01, np.abs(S[:, 1, 0] - S[:, 0, 0]) < 0.01
    ybot, xleft = S[h & (L > 50)][:, 0, 1].max(), S[v & (L > 50)][:, 0, 0].min()
    xt = [(s[:, 0].mean(), l) for s, l in zip(S[v], L[v]) if np.abs(s[:, 1] - ybot).min() < 0.05 and l < 10]
    yt = [(s[:, 1].mean(), l) for s, l in zip(S[h], L[h]) if np.abs(s[:, 0] - xleft).min() < 0.05 and l < 10]
    lx, ly = max(l for _, l in xt), max(l for _, l in yt)
    xm = np.sort([x for x, l in xt if abs(l - lx) < 0.05])
    ym = np.sort([y for y, l in yt if abs(l - ly) < 0.05])[::-1]                 # bottom (low D) first
    x0, dx = XRANGE[p]
    px = np.polyfit(xm, x0 + dx * np.arange(len(xm)), 1)
    py = np.polyfit(ym, YLOW[p] + np.arange(len(ym)), 1)
    assert np.abs(np.polyval(px, xm) - (x0 + dx * np.arange(len(xm)))).max() < 1e-3
    assert np.abs(np.polyval(py, ym) - (YLOW[p] + np.arange(len(ym)))).max() < 1e-3
    minor = np.array([y for y, l in yt if abs(l - ly) > 0.05])                    # check: minor ticks at 2..9 x decade
    frac = np.polyval(py, minor) % 1
    assert np.abs(frac[:, None] - np.log10(np.arange(2, 10))[None, :]).min(1).max() < 2e-3
    return px, py


def main():
    xml = subprocess.run(["mutool", "trace", sys.argv[1], "7"], capture_output=True, text=True, check=True).stdout
    segs, marks, texts = parse(xml)
    rows = []
    for p in ("a", "b", "d"):
        px, py = calibrate(p, segs[p])
        seen = set()
        pts = []
        for col, c in marks[p]:
            k = (col, round(c[0], 1), round(c[1], 1))
            if k in seen:
                continue
            seen.add(k)
            near = [s for s, xy in texts if abs(xy[1] - c[1]) < 4.5 and 0 < xy[0] - c[0] < 15]
            if near:                                                                  # legend marker
                if p in "ab":
                    assert near[0].startswith(f"{WT[col]:g}wt"), (p, col, near)
                continue
            pts.append((col, 1000 / np.polyval(px, c[0]), 10 ** np.polyval(py, c[1])))
        if p == "d":
            pts = [q for q in pts if q[0] == "0 1 0"]
            byT = defaultdict(list)
            for _, T, D in pts:
                byT[round(T)].append(D)
            pts = [(wt, T, D) for T, Ds in byT.items() for wt, D in zip((10.0, 28.5), sorted(Ds))]
        else:
            pts = [(WT[col], T, D) for col, T, D in pts]
        for wt, T, D in pts:
            assert abs(T - (298.15 + 10 * round((T - 298.15) / 10))) < 0.5, T
            rows.append(dict(system="chcl_ethylene_glycol", T_K=round(T, 1), wt_pct=wt, x_w=round(x_w(wt), 4),
                             species=SPECIES[p], D_1e11_m2_s=round(D * 1e11, 3)))
    df = pd.DataFrame(rows).sort_values(["species", "wt_pct", "T_K"])
    out = HERE / "alfurayj2021_fig2.csv"
    with open(out, "w") as f:
        f.write("# Alfurayj et al., J. Phys. Chem. B 2021, 125, 8888 (doi 10.1021/acs.jpcb.1c04629), Fig. 2 (a, b, d), PFG NMR,"
                " ethaline + added water; digitised from the vector graphics by digitize_alfurayj2021.py. D in 1e-11 m^2/s;"
                " uncertainty < 5% (paper). x_w = water / (water + ChCl + 2 EG).\n")
        df.to_csv(f, index=False)
    print(df.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
