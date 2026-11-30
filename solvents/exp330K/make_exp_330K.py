#!/usr/bin/env python3
"""
Experimental-reference densities and viscosities at 330 K (the MLIP simulation temperature) for the solvents of
"Simulated Solvent Properties.csv", from correlations of experimental data:
  COOLPROP     reference equations of state (IAPWS-95 for water etc.), 1 atm
  DIPPR_PERRY  DIPPR correlations as tabulated in Perry's Handbook, 8th ed. (via the `thermo` package), saturated
               liquid; used where CoolProp has no fluid or no viscosity model. Diethyl ether boils at 307.6 K, so its
               330 K value is the saturated liquid (P_sat ~ 2.2 bar; effect on rho, eta negligible)
Also evaluated at 298.15 K as a check against the room-temperature values of the CSV.
Ethylene carbonate and ethyl methyl carbonate: no correlation available and no temperature-dependent literature
data found -> left out (empty).
Needs `thermo` and `CoolProp` (pip install --target <dir> thermo CoolProp; PYTHONPATH=<dir>).
Output: exp_330K.csv
"""
import csv
import warnings
from pathlib import Path

import CoolProp.CoolProp as CP
from chemicals import CAS_from_any, MW
from thermo import Chemical
from thermo.viscosity import ViscosityLiquid
from thermo.volume import VolumeLiquid

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
T = 330.0
SOLV = {"Water": ("water", "Water"), "Methanol": ("methanol", "Methanol"), "Ethanol": ("ethanol", "Ethanol"),
        "Propan-2-ol": ("isopropanol", None), "Acetic acid": ("acetic acid", None),
        "N,N-dimethylformamide": ("dimethylformamide", None), "Dimethyl sulfoxide": ("dimethyl sulfoxide", None),
        "Tetrahydrofuran": ("tetrahydrofuran", None), "Diethyl ether": ("diethyl ether", None),
        "Ethylene carbonate": (None, None), "Ethyl methyl carbonate": (None, None),
        "Benzene": ("benzene", "Benzene"), "Toluene": ("toluene", "Toluene"), "Hexane": ("hexane", "n-Hexane"),
        "Chloroform": ("chloroform", None), "Tetrachloromethane": ("carbon tetrachloride", None)}


def coolprop(name, T):
    try:
        rho, eta = (CP.PropsSI(k, "T", T, "P", 101325, name) for k in ("D", "V"))
        if rho < 100:                       # gas at 1 atm -> saturated liquid
            raise ValueError
    except ValueError:
        rho, eta = (CP.PropsSI(k, "T", T, "Q", 0, name) for k in ("D", "V"))
    return rho / 1000, eta * 1000           # g/cm3, mPa s


def dippr(name, T):
    cas = CAS_from_any(name)
    c = Chemical(cas)
    vl = VolumeLiquid(CASRN=cas, MW=MW(cas), Tb=c.Tb, Tc=c.Tc, Pc=c.Pc, Vc=c.Vc, Zc=c.Zc, omega=c.omega)
    nl = ViscosityLiquid(CASRN=cas, MW=c.MW, Tm=c.Tm, Tc=c.Tc, Pc=c.Pc, Vc=c.Vc, omega=c.omega)
    return MW(cas) / vl.calculate(T, "DIPPR_PERRY_8E") / 1e6, nl.calculate(T, "DIPPR_PERRY_8E") * 1e3


rows = []
for solvent, (name, cp) in SOLV.items():
    r = {"Solvent": solvent, "T_K": T}
    if name is None:
        r.update(source="none found")
    else:
        f, src = (lambda T: coolprop(cp, T), "CoolProp") if cp else (lambda T: dippr(name, T), "DIPPR (Perry 8th ed.)")
        (d, v), (d298, v298) = f(T), f(298.15)
        r.update({"Experimental density": f"{d:.4f}", "Experimental viscosity": f"{v:.4f}",
                  "density_298K": f"{d298:.4f}", "viscosity_298K": f"{v298:.4f}", "source": src})
    rows.append(r)
cols = ["Solvent", "T_K", "Experimental density", "Experimental viscosity", "density_298K", "viscosity_298K", "source"]
with open(HERE / "exp_330K.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols)
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
