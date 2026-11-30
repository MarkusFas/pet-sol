"""
Total structure factor S(Q) from partial RDFs — Cs2SO4 in water
Faber-Ziman formalism, supports neutron and X-ray weighting.

Species assumed: H, Ow (water O), Os (sulfate O), S, Cs
→ 15 pairs total. Adjust N, V, and rdf_files to your system.
"""

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
import matplotlib.pyplot as plt

# ── 1. System composition ─────────────────────────────────────────────────────
# Fill from your system_info.txt (or adjust manually)
N = {
    "H":  2000,
    "O":  1800,   # all oxygens: Ow + Os
    "S":   200,
    "Cs":  400,
}

V = 50000.0       # box volume in Å³  (from system_info.txt: volume_A3)

N_total   = sum(N.values())
rho_total = N_total / V                          # total number density (Å⁻³)
c         = {k: v / N_total for k, v in N.items()}  # mole fractions

print("Mole fractions:", {k: f"{v:.4f}" for k, v in c.items()})
print(f"ρ_total = {rho_total:.6f} Å⁻³")

# ── 2. Neutron coherent scattering lengths (fm) ───────────────────────────────
# From NIST: https://www.ncnr.nist.gov/resources/n-lengths/

b_neutron = {
    "H":  -3.7390,
    "O":   5.8030,
    "S":   2.8470,
    "Cs":  5.4200,
}

rdf_files = {
    ("H",  "H"):  "HH.csv",
    ("O",  "H"):  "OH.csv",
    ("O",  "O"):  "OO.csv",
    ("S",  "H"):  "SH.csv",
    ("S",  "O"):  "SO.csv",
    ("S",  "S"):  "SS.csv",
    ("Cs", "H"):  "CsH.csv",
    ("Cs", "O"):  "CsO.csv",
    ("Cs", "S"):  "CsS.csv",
    ("Cs", "Cs"): "CsCs.csv",
}
# ── 3. X-ray atomic form factors (Cromer-Mann coefficients) ──────────────────
# f(Q) = Σ_i a_i exp(−b_i (Q/4π)²) + c
CM = {
    "H":  dict(a=[0.489918, 0.262003, 0.196767, 0.049879],
               b=[20.6593,  7.74039, 49.5519,   2.20159],  c=0.001305),
    "Ow": dict(a=[3.04850,  2.28680,  1.54630,  0.867000],
               b=[13.2771,  5.70110,  0.32390, 32.9089],   c=0.250800),
    "Os": dict(a=[3.04850,  2.28680,  1.54630,  0.867000],
               b=[13.2771,  5.70110,  0.32390, 32.9089],   c=0.250800),
    "S":  dict(a=[6.90530,  5.20340,  1.43790,  1.58630],
               b=[1.46790, 22.2151,   0.25360, 56.1720],   c=0.866900),
    "Cs": dict(a=[20.3892, 19.1062,  10.6620,   1.49530],
               b=[3.56900,  0.31070, 24.3879,  213.904],   c=3.33500),
}

def ff_xray(element: str, Q: np.ndarray) -> np.ndarray:
    """Cromer-Mann X-ray form factor, Q in Å⁻¹."""
    s = Q / (4 * np.pi)
    p = CM[element]
    return p["c"] + sum(a * np.exp(-b * s**2) for a, b in zip(p["a"], p["b"]))

# ── 4. Load partial RDFs ──────────────────────────────────────────────────────
# CSV columns: r (Å), g(r), g_std  — from your block-averaging script
# Keys are (alpha, beta) tuples; only upper triangle needed (α ≤ β by index).
# ADJUST filenames to match yours.
rdf_files = {
    ("H",  "H"):  "HH.csv",
    ("O",  "H"):  "OH.csv",
    ("O",  "O"):  "OO.csv",
    ("S",  "H"):  "SH.csv",
    ("S",  "O"):  "SO.csv",
    ("S",  "S"):  "SS.csv",
    ("Cs", "H"):  "CsH.csv",
    ("Cs", "O"):  "CsO.csv",
    ("Cs", "S"):  "CsS.csv",
    ("Cs", "Cs"): "CsCs.csv",
}

rdfs = {}
for pair, fname in rdf_files.items():
    try:
        df = pd.read_csv(fname)
        r  = df.iloc[:, 0].values
        gr = df.iloc[:, 1].values
        rdfs[pair] = (r, gr)
        print(f"  Loaded {fname}  ({len(r)} points, rmax={r[-1]:.2f} Å)")
    except FileNotFoundError:
        print(f"  WARNING: {fname} not found — skipping pair {pair}")

# ── 5. Partial structure factors via sine transform ───────────────────────────
Q_values = np.linspace(0.2, 20.0, 800)   # Å⁻¹  (avoid Q=0 singularity)

def compute_sq(r: np.ndarray, gr: np.ndarray, lorch: bool = True) -> np.ndarray:
    """
    S_αβ(Q) = 1 + (4πρ/Q) ∫ r [g(r)−1] sin(Qr) M(r) dr

    Lorch window M(r) = sinc(πr/rmax) suppresses termination ripples.
    """
    rmax = r[-1]
    h    = gr - 1.0
    M    = np.sinc(r / rmax) if lorch else np.ones_like(r)   # np.sinc = sin(πx)/(πx)

    sq = np.empty(len(Q_values))
    for i, Q in enumerate(Q_values):
        integrand = r * h * np.sin(Q * r) * M
        sq[i] = 1.0 + 4.0 * np.pi * rho_total / Q * trapezoid(integrand, r)
    return sq

sq_partial = {}
for pair, (r, gr) in rdfs.items():
    print(f"  FT {pair[0]}-{pair[1]} ...", end=" ", flush=True)
    sq_partial[pair] = compute_sq(r, gr)
    print("done")

def get_sq(a: str, b: str) -> np.ndarray:
    """Retrieve S_αβ(Q), trying both orderings."""
    if (a, b) in sq_partial:
        return sq_partial[(a, b)]
    if (b, a) in sq_partial:
        return sq_partial[(b, a)]
    raise KeyError(f"No RDF found for pair ({a}, {b})")

species = list(N.keys())

# ── 6. Neutron total S(Q) ─────────────────────────────────────────────────────
b_mean     = sum(c[a] * b_neutron[a] for a in species)
S_neutron  = np.zeros(len(Q_values))

for i, a in enumerate(species):
    for j, b in enumerate(species):
        if j < i:
            continue
        try:
            Sab    = get_sq(a, b)
            prefac = (2 - (a == b)) * c[a] * c[b] * b_neutron[a] * b_neutron[b]
            S_neutron += prefac * Sab
        except KeyError as e:
            print(f"  WARNING: {e} — contribution skipped")

S_neutron /= b_mean**2

# ── 7. X-ray total S(Q) ───────────────────────────────────────────────────────
S_xray = np.zeros(len(Q_values))
I_xray = np.zeros(len(Q_values))

for qi, Q in enumerate(Q_values):
    f = {a: float(ff_xray(a, np.array([Q]))) for a in species}
    for i, a in enumerate(species):
        for j, b in enumerate(species):
            if j < i:
                continue
            try:
                prefac = (2 - (a == b)) * c[a] * c[b] * f[a] * f[b]
                I_xray[qi] += prefac * get_sq(a, b)[qi]
            except (KeyError, TypeError):
                pass

# ── 8. Save results ───────────────────────────────────────────────────────────
np.savetxt("S_neutron.csv",
           np.column_stack([Q_values, S_neutron]),
           header="Q(A^-1),S_neutron(Q)", delimiter=",", comments="")

np.savetxt("I_xray.csv",
           np.column_stack([Q_values, I_xray]),
           header="Q(A^-1),S_xray(Q)", delimiter=",", comments="")

print("\nSaved: S_neutron.csv, S_xray.csv")

# ── 9. Plot ───────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

axes[0].plot(Q_values, S_neutron, lw=1.5)
axes[0].axhline(1, ls="--", c="gray", lw=0.8)
axes[0].set_ylabel("S(Q) — neutron", fontsize=12)
axes[0].set_title("Total structure factor — Cs₂SO₄ / water")

axes[1].plot(Q_values, I_xray, lw=1.5, color="C1")
axes[1].axhline(1, ls="--", c="gray", lw=0.8)
axes[1].set_ylabel("S(Q) — X-ray", fontsize=12)
axes[1].set_xlabel("Q (Å⁻¹)", fontsize=12)

plt.tight_layout()
plt.savefig("structure_factor.png", dpi=150)
plt.show()
print("Saved: structure_factor.png")
