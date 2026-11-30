#!/usr/bin/env python3
"""
Total structure factor S(Q) (neutron-weighted and X-ray-weighted) from the
combined partial RDFs scan.py writes, for high-concentration salt systems --
adapted from the Faber-Ziman Fourier-transform method in plot-Sq.py (written
for a different, Cs2SO4-in-water prototype system), generalized to loop over
every (salt, molarity, model) group and to the actual species present here:
H, O (water), the salt's cation, and its anion.

    S_ab(Q) = 1 + (4*pi*rho/Q) * integral( r * [g_ab(r)-1] * sin(Qr) * M(r) dr )

with a Lorch window M(r) = sinc(pi*r/rmax) to suppress Fourier-transform
truncation ripples (unchanged from plot-Sq.py). Total S(Q) is a
composition-and-scattering-power-weighted sum over all species pairs:

    neutron: weights are the (Q-independent) coherent neutron scattering
             lengths b_a (fm) -- NIST values (Sears, Neutron News 3(3),
             26-37 (1992); https://www.ncnr.nist.gov/resources/n-lengths/list.html),
             verified against that source for every species used here.
             S_neutron(Q) = sum_ab (2-d_ab) c_a c_b b_a b_b S_ab(Q) / <b>^2,
             <b> = sum_a c_a b_a.
    X-ray:   weights are the Q-DEPENDENT Cromer-Mann atomic form factors
             f_a(Q) (International Tables for Crystallography Vol. C,
             neutral free atoms -- NOT the actual ionic form factors of
             e.g. Na+/Cl- in solution, a simplification also made by the
             original plot-Sq.py prototype), verified against the
             ESRF/DABAX f0_CromerMann reference table.
             S_xray(Q) = sum_ab (2-d_ab) c_a c_b f_a(Q) f_b(Q) S_ab(Q) / <f(Q)>^2,
             <f(Q)> = sum_a c_a f_a(Q).
             NOTE: this properly Q-dependent normalization (so S_xray(Q) -> 1
             at large Q, directly comparable to S_neutron on the same axis)
             is a deliberate correction over plot-Sq.py's prototype, which
             left its X-ray curve as an unnormalized intensity I(Q) instead.

Needs the water-water pairs (HH, OH, OO) in addition to the ion-involving
pairs, since water dominates the total atom count -- scan.py now writes
these (previously skipped, matching the dilute-limit single-ion scan/scan.py
this was adapted from, where they didn't apply). Rerun scan.py first if
HH/OH/OO are missing for a group; this script still computes S(Q) from
whatever pairs ARE available. A missing pair is substituted with the
uncorrelated baseline S_ab(Q)=1 (not dropped from the weighted sum outright)
-- dropping it entirely would silently break the Q->infinity normalization
(sum of all weight_ab equals 1 only if every pair contributes at least its
S_ab=1 baseline), which is a real bias, not just a missing correlation. A
per-group warning always names exactly which pairs were substituted this way.

REPLICA VARIANCE (bias check): each (salt, molarity, model) group is 4
independently-seeded replicas (see scan.py), block-averaged together into
the single g(r)/g_std this script's main S(Q) estimate is built from. That
pooling can't distinguish "replicas agree, this is just block noise" from
"replicas disagree, something is seed-dependent" -- so this script also
Fourier-transforms each replica's OWN block-averaged g(r) (from scan.py's
per-block CSVs, `<Pair>_block<n>_rep<i>.csv`) independently, and reports,
alongside the pooled-blocks S_neutron/S_xray:
    S_*_replica_mean, S_*_replica_std   -- mean/std(ddof=1) of the per-replica
        S(Q) curves themselves (needs >=2 replicas with usable block data for
        every pair used; NaN with a printed reason otherwise).
    S_*_formal_err  -- an inverse-variance-weighted combination of each
        replica's own OWN block-to-block error (that replica's g_std,
        propagated through the same linear Fourier transform), i.e. the
        error expected from ordinary block noise alone, ignoring any
        replica-to-replica seed dependence.
A large S_*_replica_std relative to S_*_formal_err at a given Q is the
signature of a genuine replica-to-replica bias (seed-dependent structure,
e.g. inadequate equilibration) rather than ordinary statistical noise --
mirrors the D_*_replica_std / *_inconsistent_across_replicas convention
already used in diffusivity.py, and follows this project's convention of
reporting uncertainty as None/NaN rather than a fabricated value when it
can't be formed (e.g. <2 replicas, or a replica with only 1 usable block).

INTRAMOLECULAR PEAKS (important): scan.py's g(r) is a plain interatomic
distance histogram with no bond/molecule-ID information (the LAMMPS dumps
are atom_style atomic), so HH.csv and OH.csv include each water molecule's
own covalent-geometry distances (O-H bond ~0.95-1.0 A, intramolecular H...H
~1.5-1.6 A) mixed in with the genuine intermolecular liquid structure. This
region is included in the Fourier transform (not masked out) so that S(Q)
is a genuine TOTAL structure factor -- intramolecular + intermolecular --
matching what X-ray/neutron diffraction actually measures, rather than an
intermolecular-only approximation.

Caveat: the O-H bond peak is an extremely sharp, near-delta-function
feature (g(r) ~ 15-20) relative to scan.py's default binning (--nbins 200
over range (0, rmax), rmax = box.min()/2 -- typically ~0.05 A bins), so it
is not fully resolved and its Fourier transform can carry some
binning-induced aliasing noise, particularly at higher Q. This is a known,
deliberate tradeoff (simpler than adding an analytic intramolecular form-
factor term back in) -- inspect the high-Q region of S(Q) and rerun scan.py
with finer --nbins if it looks numerically noisy rather than smoothly
oscillatory.

NEUTRON S(Q) CAVEAT: protiated (normal H, not D2O) water's coherent neutron
scattering length b_mean = sum_a c_a*b_a nearly cancels between H (-3.739
fm) and O (+5.803 fm) -- typically |b_mean| is small compared to the
individual |b_a| -- so S_neutron(Q) (which divides by b_mean^2) amplifies
any residual per-pair noise or unresolved intramolecular contribution
enormously. This is a well-known real limitation of neutron diffraction on
light water (one reason D2O is normally used experimentally instead), not
just a numerical artifact of this script -- a printed warning flags it when
|b_mean| is small; S_xray(Q) doesn't have this problem (all-positive,
larger form factors) and should generally be trusted more at this
concentration/system size.

Expected input layout (from high-conc/scan.py):
    <results_root>/<model>/<Salt>_<Molarity>M/<Pair>.csv       (r,g(r),g_std)
    <results_root>/<model>/<Salt>_<Molarity>M/system_info.txt  (N_*, volume_A3_mean)

Usage:
    python structure_factor.py /path/to/3M/results
    python structure_factor.py /path/to/3M/results --salts CaCl2_3.0M --qmax 15
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

# --------------------------------------------------------------------------
# Scattering data (verified against NIST/ESRF sources -- see module docstring)
# --------------------------------------------------------------------------

B_NEUTRON = {"H": -3.7390, "O": 5.803, "Na": 3.63, "Cl": 9.5770,
             "Ca": 4.70, "Cs": 5.42}

CROMER_MANN = {
    "H":  dict(a=[0.4930020, 0.3229120, 0.1401910, 0.0408100],
               b=[10.5109,   26.1257,   3.14236,   57.7997],  c=0.0030380),
    "O":  dict(a=[3.0485,  2.2868,  1.5463,  0.8670],
               b=[13.2771, 5.7011,  0.3239,  32.9089],        c=0.2508),
    "Na": dict(a=[4.7626,  3.1736,  1.2674,  1.1128],
               b=[3.2850,  8.8422,  0.3136,  129.424],        c=0.6760),
    "Cl": dict(a=[11.4604, 7.1964,  6.2556,  1.6455],
               b=[0.0104,  1.1662,  18.5194, 47.7784],        c=-9.5574),
    "Ca": dict(a=[8.6266,  7.3873,  1.5899,  1.0211],
               b=[10.4421, 0.6599,  85.7484, 178.437],        c=1.3751),
    "Cs": dict(a=[20.3892, 19.1062, 10.6620, 1.4953],
               b=[3.5690,  0.3107,  24.3879, 213.904],        c=3.3352),
}



def ff_xray(element: str, Q: np.ndarray) -> np.ndarray:
    """Cromer-Mann X-ray form factor, Q in Angstrom^-1."""
    s = Q / (4 * np.pi)
    p = CROMER_MANN[element]
    return p["c"] + sum(a * np.exp(-b * s**2) for a, b in zip(p["a"], p["b"]))


# --------------------------------------------------------------------------
# Salt-formula parsing (duplicated from scan.py, matching this repo's
# established convention)
# --------------------------------------------------------------------------

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
_MOLARITY_SUFFIX = re.compile(r"_[\d.]+M$")


def parse_salt_formula(salt_token: str):
    tokens = [(sym, count) for sym, count in _FORMULA_TOKEN.findall(salt_token) if sym]
    if len(tokens) != 2:
        return None
    (cation, _), (anion, _) = tokens
    return cation, anion


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def load_rdf(folder: Path, label: str):
    path = folder / f"{label}.csv"
    if not path.is_file():
        return None
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1]


def load_system_info(folder: Path):
    path = folder / "system_info.txt"
    if not path.is_file():
        return None
    info = {}
    with open(path) as f:
        for line in f:
            key, _, val = line.partition("=")
            if not _:
                continue
            val = val.strip()
            try:
                # Handles both plain floats and "[0, 1, 2, 3]"-style lists
                # (e.g. replica_indices_used) by just taking the first token.
                info[key.strip()] = float(val.strip("[]").split(",")[0])
            except ValueError:
                pass
    return info


_BLOCK_FILE_RE = re.compile(r"^(?P<pair>.+)_block(?P<block>\d+)_rep(?P<rep>\d+)\.csv$")


def load_replica_blocks(folder: Path, pair_filename: str):
    """Groups scan.py's per-block RDF CSVs (`<pair>_block<n>_rep<i>.csv`,
    columns r,g(r)) by replica index. Returns {rep_idx: [gr_block0, gr_block1,
    ...]}, or {} if none are found (e.g. scan.py was run with
    --no-block-csv)."""
    by_rep = {}
    for path in sorted(folder.glob(f"{pair_filename}_block*_rep*.csv")):
        m = _BLOCK_FILE_RE.match(path.name)
        if not m or m.group("pair") != pair_filename:
            continue
        rep = int(m.group("rep"))
        data = np.loadtxt(path, delimiter=",", skiprows=1)
        by_rep.setdefault(rep, []).append(data[:, 1])
    return by_rep


def _weighted_combine(values, errors):
    """Inverse-variance-weighted combination, elementwise over an array (Q).
    values/errors: arrays of shape (n_replicas, len(Q)); errors must be >0
    everywhere used. Returns (combined, combined_err), matching the
    convention already established in diffusivity.py's _weighted_combine."""
    weights = 1.0 / errors**2
    combined = np.sum(weights * values, axis=0) / np.sum(weights, axis=0)
    combined_err = 1.0 / np.sqrt(np.sum(weights, axis=0))
    return combined, combined_err


# --------------------------------------------------------------------------
# Faber-Ziman partial structure factor
# --------------------------------------------------------------------------

def compute_partial_sq(r: np.ndarray, gr: np.ndarray, Q_values: np.ndarray,
                        rho_total: float, lorch: bool = True) -> np.ndarray:
    rmax = r[-1]
    h = gr - 1.0
    M = np.sinc(r / rmax) if lorch else np.ones_like(r)
    sq = np.empty(len(Q_values))
    for i, Q in enumerate(Q_values):
        integrand = r * h * np.sin(Q * r) * M
        sq[i] = 1.0 + 4.0 * np.pi * rho_total / Q * trapezoid(integrand, r)
    return sq


def _trapz_weights(r: np.ndarray) -> np.ndarray:
    """Per-point quadrature weights matching scipy.integrate.trapezoid on
    this (possibly non-uniform) grid -- needed to propagate per-point g(r)
    errors through the same integral compute_partial_sq evaluates."""
    w = np.empty_like(r)
    w[1:-1] = (r[2:] - r[:-2]) / 2.0
    w[0] = (r[1] - r[0]) / 2.0
    w[-1] = (r[-1] - r[-2]) / 2.0
    return w


def compute_partial_sq_std(r: np.ndarray, gr_std: np.ndarray, Q_values: np.ndarray,
                            rho_total: float, lorch: bool = True) -> np.ndarray:
    """First-order propagation of per-point g(r) uncertainty (gr_std) through
    the same linear Fourier transform as compute_partial_sq, treating errors
    at different r as independent (the same first-order-propagation
    convention used elsewhere in this project, e.g. the RDF peak/min ratio
    error bars in plot_mrt_vs_ratio.py). Mirrors compute_partial_sq's Lorch
    handling exactly so the two stay consistent."""
    rmax = r[-1]
    M = np.sinc(r / rmax) if lorch else np.ones_like(r)
    w = _trapz_weights(r)
    sq_std = np.empty(len(Q_values))
    for i, Q in enumerate(Q_values):
        terms = w * r * np.sin(Q * r) * M * gr_std
        sq_std[i] = 4.0 * np.pi * rho_total / Q * np.sqrt(np.sum(terms**2))
    return sq_std


# --------------------------------------------------------------------------
# Per-group processing
# --------------------------------------------------------------------------

def process_group(model_dir: str, model_label: str, salt_dir_name: str,
                   results_root: Path, Q_values: np.ndarray, lorch: bool,
                   out_root: Path):
    folder = results_root / model_dir / salt_dir_name
    label = f"{model_label}/{salt_dir_name}"

    info = load_system_info(folder)
    if info is None:
        print(f"[SKIP] {label}: system_info.txt not found at {folder}")
        return None

    salt_formula = _MOLARITY_SUFFIX.sub("", salt_dir_name)
    parsed = parse_salt_formula(salt_formula)
    if parsed is None:
        print(f"[SKIP] {label}: could not parse salt formula from '{salt_formula}'")
        return None
    cation, anion = parsed

    species = ["H", "O", cation, anion]
    N = {
        "H": info.get("N_H_mean"), "O": info.get("N_O_mean"),
        cation: info.get(f"N_{cation}_mean"), anion: info.get(f"N_{anion}_mean"),
    }
    V = info.get("volume_A3_mean")
    if V is None or any(v is None for v in N.values()):
        print(f"[SKIP] {label}: system_info.txt missing volume_A3_mean or N_*_mean "
              f"for one of {species}")
        return None

    missing_scatterers = [a for a in species if a not in B_NEUTRON or a not in CROMER_MANN]
    if missing_scatterers:
        print(f"[SKIP] {label}: no scattering data for {missing_scatterers} -- "
              f"add to B_NEUTRON/CROMER_MANN in this script first")
        return None

    N_total = sum(N.values())
    rho_total = N_total / V
    c = {a: n / N_total for a, n in N.items()}

    def pair_filename(a, b):
        for name in (f"{a}{b}", f"{b}{a}"):
            if (folder / f"{name}.csv").is_file():
                return name
        return None

    all_pairs = [(species[i], species[j]) for i in range(len(species)) for j in range(i, len(species))]
    sq_partial = {}
    missing_pairs = []
    # Per-replica pieces, keyed by (a, b) -> {rep_idx: array}, for the
    # replica-variance bias check (see module docstring). Collected
    # alongside the main pooled-blocks pass so both share exactly the same
    # Lorch treatment per pair.
    replica_sq = {}
    replica_sq_err = {}
    replica_excluded_pairs = []
    for a, b in all_pairs:
        fname = pair_filename(a, b)
        if fname is None:
            missing_pairs.append(f"{a}-{b}")
            continue
        r, gr = load_rdf(folder, fname)
        sq_partial[(a, b)] = compute_partial_sq(r, gr, Q_values, rho_total, lorch=lorch)

        blocks_by_rep = load_replica_blocks(folder, fname)
        if not blocks_by_rep:
            replica_excluded_pairs.append(fname)
            continue
        rep_sq, rep_sq_err = {}, {}
        for rep, block_list in blocks_by_rep.items():
            block_arr = np.array(block_list)
            gr_rep_mean = block_arr.mean(axis=0)
            rep_sq[rep] = compute_partial_sq(r, gr_rep_mean, Q_values, rho_total, lorch=lorch)
            if len(block_arr) >= 2:
                gr_rep_std = block_arr.std(axis=0, ddof=1)
                rep_sq_err[rep] = compute_partial_sq_std(r, gr_rep_std, Q_values, rho_total,
                                                           lorch=lorch)
        replica_sq[(a, b)] = rep_sq
        replica_sq_err[(a, b)] = rep_sq_err

    if missing_pairs:
        print(f"[WARN] {label}: missing RDF for pair(s) {missing_pairs} -- substituted "
              f"with the uncorrelated baseline S_ab(Q)=1 (see module docstring for why "
              f"dropping it outright would be wrong), not a real measurement of that "
              f"pair's structure. Rerun scan.py for this group if HH/OH/OO are what's "
              f"missing.")
    if replica_excluded_pairs:
        print(f"[WARN] {label}: no per-block/per-replica CSVs for pair(s) "
              f"{replica_excluded_pairs} (scan.py run with --no-block-csv?) -- these "
              f"are included in the main S_neutron/S_xray as usual, but excluded from "
              f"the replica-variance bias check below.")

    def get_sq(a, b):
        return sq_partial.get((a, b), sq_partial.get((b, a)))

    ones = np.ones(len(Q_values))

    # Neutron-weighted total S(Q)
    b_mean = sum(c[a] * B_NEUTRON[a] for a in species)
    b_typical = np.mean([abs(B_NEUTRON[a]) for a in species])
    if abs(b_mean) < 0.2 * b_typical:
        print(f"[WARN] {label}: |<b>|={abs(b_mean):.4f} fm is small compared to the "
              f"individual |b_a| (typical {b_typical:.2f} fm) -- H/O coherent-length "
              f"cancellation in protiated water makes S_neutron(Q) numerically "
              f"ill-conditioned here (a known real limitation, not just this script's "
              f"issue -- see module docstring); prefer S_xray(Q) for this group")
    S_neutron = np.zeros(len(Q_values))
    for i, a in enumerate(species):
        for b in species[i:]:
            sab = get_sq(a, b)
            if sab is None:
                sab = ones
            weight = (2 if a != b else 1) * c[a] * c[b] * B_NEUTRON[a] * B_NEUTRON[b]
            S_neutron += weight * sab
    S_neutron /= b_mean**2

    # X-ray-weighted total S(Q), properly Q-dependent normalized (see
    # module docstring for why this differs from the plot-Sq.py prototype)
    f = {a: ff_xray(a, Q_values) for a in species}
    S_xray_num = np.zeros(len(Q_values))
    f_mean = np.zeros(len(Q_values))
    for i, a in enumerate(species):
        f_mean += c[a] * f[a]
        for b in species[i:]:
            weight = (2 if a != b else 1) * c[a] * c[b] * f[a] * f[b]
            sab = get_sq(a, b)
            if sab is None:
                sab = ones
            S_xray_num += weight * sab
    S_xray = S_xray_num / f_mean**2

    # Replica-variance bias check (see module docstring). Needs every pair
    # used above (i.e. present, not in missing_pairs) to also have per-
    # replica block data; otherwise the per-replica curves would silently
    # drop a pair's contribution mid-way through -- so this is skipped
    # (NaN, with a printed reason) rather than reporting a partial mix.
    pairs_present = [(a, b) for a, b in all_pairs if get_sq(a, b) is not None]
    pairs_with_replicas = [(a, b) for a, b in pairs_present if replica_sq.get((a, b))]
    S_neutron_replica_mean = np.full(len(Q_values), np.nan)
    S_xray_replica_mean = np.full(len(Q_values), np.nan)
    S_neutron_replica_std = np.full(len(Q_values), np.nan)
    S_xray_replica_std = np.full(len(Q_values), np.nan)
    S_neutron_formal_err = np.full(len(Q_values), np.nan)
    S_xray_formal_err = np.full(len(Q_values), np.nan)
    n_replicas_used_sq = 0
    if len(pairs_with_replicas) < len(pairs_present):
        skipped = [f"{a}-{b}" for a, b in pairs_present if (a, b) not in pairs_with_replicas]
        print(f"[WARN] {label}: replica-variance bias check skipped -- pair(s) {skipped} "
              f"used in S(Q) have no per-replica block data.")
    else:
        replica_indices = set.intersection(*(set(replica_sq[(a, b)]) for a, b in pairs_present)) \
            if pairs_present else set()
        if len(replica_indices) < 2:
            print(f"[WARN] {label}: replica-variance bias check skipped -- only "
                  f"{len(replica_indices)} replica(s) have block data for every pair "
                  f"used in S(Q) (need >=2).")
        else:
            reps = sorted(replica_indices)
            n_replicas_used_sq = len(reps)
            S_neutron_rep = np.zeros((n_replicas_used_sq, len(Q_values)))
            S_xray_rep = np.zeros((n_replicas_used_sq, len(Q_values)))
            S_neutron_rep_err = np.zeros((n_replicas_used_sq, len(Q_values)))
            S_xray_rep_err = np.zeros((n_replicas_used_sq, len(Q_values)))
            rep_err_complete = np.ones(n_replicas_used_sq, dtype=bool)
            for k, rep in enumerate(reps):
                for i, a in enumerate(species):
                    for b in species[i:]:
                        sab_rep = replica_sq.get((a, b), {}).get(rep, replica_sq.get((b, a), {}).get(rep))
                        if sab_rep is None:
                            sab_rep = ones  # pair missing from S(Q) entirely -- same S_ab=1 baseline
                        wn = (2 if a != b else 1) * c[a] * c[b] * B_NEUTRON[a] * B_NEUTRON[b]
                        wx = (2 if a != b else 1) * c[a] * c[b] * f[a] * f[b]
                        S_neutron_rep[k] += wn * sab_rep
                        S_xray_rep[k] += wx * sab_rep
                        if (a, b) in pairs_present:
                            err_rep = replica_sq_err.get((a, b), {}).get(
                                rep, replica_sq_err.get((b, a), {}).get(rep))
                            if err_rep is None:
                                rep_err_complete[k] = False
                            else:
                                S_neutron_rep_err[k] += (wn * err_rep) ** 2
                                S_xray_rep_err[k] += (wx * err_rep) ** 2
            S_neutron_rep /= b_mean**2
            S_xray_rep /= f_mean**2
            S_neutron_rep_err = np.sqrt(S_neutron_rep_err) / b_mean**2
            S_xray_rep_err = np.sqrt(S_xray_rep_err) / f_mean**2

            S_neutron_replica_mean = S_neutron_rep.mean(axis=0)
            S_xray_replica_mean = S_xray_rep.mean(axis=0)
            S_neutron_replica_std = S_neutron_rep.std(axis=0, ddof=1)
            S_xray_replica_std = S_xray_rep.std(axis=0, ddof=1)

            complete = rep_err_complete
            if complete.sum() >= 1:
                S_neutron_formal_err = _weighted_combine(S_neutron_rep[complete], S_neutron_rep_err[complete])[1]
                S_xray_formal_err = _weighted_combine(S_xray_rep[complete], S_xray_rep_err[complete])[1]
                inconsistent_n = S_neutron_replica_std > 3 * S_neutron_formal_err
                inconsistent_x = S_xray_replica_std > 3 * S_xray_formal_err
                frac_n, frac_x = inconsistent_n.mean(), inconsistent_x.mean()
                if frac_n > 0.05 or frac_x > 0.05:
                    print(f"[WARN] {label}: replica-to-replica S(Q) spread exceeds 3x the "
                          f"formal block-noise error (possible replica bias, e.g. "
                          f"seed-dependent/insufficiently equilibrated structure -- not "
                          f"just block noise) over {frac_n:.0%} of Q (neutron) / "
                          f"{frac_x:.0%} of Q (x-ray).")
            else:
                print(f"[WARN] {label}: {n_replicas_used_sq} replica(s) used for the bias "
                      f"check, but none have a complete formal block-noise error (need "
                      f">=2 blocks per pair per replica) -- S_*_formal_err left as NaN, "
                      f"only S_*_replica_std (the raw replica-to-replica spread) is "
                      f"available to judge bias.")

    out_dir = out_root / model_dir / salt_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "structure_factor.csv"
    np.savetxt(out_path, np.column_stack([
        Q_values, S_neutron, S_xray,
        S_neutron_replica_mean, S_neutron_replica_std, S_neutron_formal_err,
        S_xray_replica_mean, S_xray_replica_std, S_xray_formal_err,
        np.full(len(Q_values), n_replicas_used_sq),
    ]), delimiter=",", header="Q_invA,S_neutron,S_xray,S_neutron_replica_mean,"
                               "S_neutron_replica_std,S_neutron_formal_err,S_xray_replica_mean,"
                               "S_xray_replica_std,S_xray_formal_err,n_replicas_used_sq", comments="")
    completeness = "complete" if not missing_pairs else f"missing {len(missing_pairs)} pair(s)"
    print(f"[{label}] wrote {out_path} ({completeness}, "
          f"{n_replicas_used_sq} replica(s) in bias check)")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Total structure factor S(Q) (neutron + X-ray weighted) from "
                    "scan.py's partial RDFs, for every (salt, molarity, model) group.")
    parser.add_argument("results_root", help="e.g. high-conc/3M/results")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Model directory names (default: auto-discover all "
                              "found directly under results_root)")
    parser.add_argument("--labels", nargs="+", default=None,
                         help="Labels for --models, same order (default: the "
                              "directory names themselves)")
    parser.add_argument("--salts", nargs="+", default=None,
                         help="Salt_molarity group names (default: auto-discover "
                              "all found under the first model's directory)")
    parser.add_argument("--qmin", type=float, default=0.2,
                         help="Minimum Q in A^-1 (avoid Q=0 singularity; default: 0.2)")
    parser.add_argument("--qmax", type=float, default=20.0)
    parser.add_argument("--nq", type=int, default=800)
    parser.add_argument("--no-lorch", action="store_true",
                         help="Disable the Lorch window (raw truncation ripples)")
    parser.add_argument("--outdir", default=None,
                         help="Default: same as results_root (writes alongside the RDFs)")
    args = parser.parse_args()

    results_root = Path(args.results_root).resolve()
    if not results_root.is_dir():
        print(f"Results root not found: {results_root}")
        sys.exit(1)

    if args.models:
        model_dirs = args.models
    else:
        model_dirs = sorted(p.name for p in results_root.iterdir()
                             if p.is_dir() and p.name != "plots")
        if not model_dirs:
            print(f"No model directories auto-discovered under {results_root}")
            sys.exit(1)
    labels = args.labels or model_dirs
    if len(labels) != len(model_dirs):
        print("--labels must have the same length as --models")
        sys.exit(1)
    models = list(zip(model_dirs, labels))

    if args.salts:
        salts = args.salts
    else:
        first_model_dir = results_root / models[0][0]
        salts = sorted(p.name for p in first_model_dir.iterdir() if p.is_dir()) \
            if first_model_dir.is_dir() else []
        if not salts:
            print(f"No salt groups auto-discovered under {first_model_dir}")
            sys.exit(1)

    Q_values = np.linspace(args.qmin, args.qmax, args.nq)
    out_root = Path(args.outdir).resolve() if args.outdir else results_root

    print(f"Models: {[label for _, label in models]}")
    print(f"Salts: {salts}")
    print(f"Q range: [{args.qmin}, {args.qmax}] A^-1, {args.nq} points, "
          f"lorch={not args.no_lorch}\n")

    written = []
    for model_dir, model_label in models:
        for salt in salts:
            out = process_group(model_dir, model_label, salt, results_root,
                                 Q_values, not args.no_lorch, out_root)
            if out is not None:
                written.append(out)

    print(f"\nDone. Wrote {len(written)} structure_factor.csv file(s).")


if __name__ == "__main__":
    main()
