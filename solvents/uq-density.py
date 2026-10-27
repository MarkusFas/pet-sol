#!/usr/bin/env python3
"""
LLPR-ensemble uncertainty of the NPT density, by reweighting the trajectory
onto every LLPR committee member with Eq. 24 (linear / first-order cumulant
expansion) and Eq. 22 (exact importance sampling) of

    Imbalzano, Zhuang, Kapil, Rossi, Kovacs, Jinnouchi, Ceriotti,
    "Uncertainty estimation for molecular dynamics and sampling",
    J. Chem. Phys. 154, 074102 (2021).

The trajectory was driven by model+D3 (Vbar = E_ref), which has no LLPR head.
The LLPR model gives a mean energy E_llpr and committee energies E_ens_i, which
contain no D3. The committee members are therefore defined as

    V_i = E_ref + (E_ens_i - E_llpr)   ->   h_i = V_i - Vbar = E_ens_i - E_llpr

so the D3 energy (strongly volume dependent) and any offset between the two
base models cancel, and h_i only carries the LLPR spread. In NPT the PV and
kinetic terms are identical for all members at a given configuration, so they
also cancel in h_i. `--h-mode direct` uses the literal h_i = E_ens_i - E_ref
instead (includes -E_D3; for comparison only).

Two passes:
  1. (expensive, GPU, needs metatomic -> llpr-env) evaluate the LLPR model
     (energy, energy_uncertainty, energy_ensemble) and optionally the reference
     model (energy) on every stride-th frame; save per-frame energies, volume
     and density to <traj dir>/npt_energies_llpr.npz. Reused on later calls
     unless --reeval. Stop here with --eval-only.
  2. (cheap, numpy + pymbar -> project-emma) the equilibration cutoff and block
     SEM of density_equilibration_min_retained.py (near-optimal PyMBAR N_eff,
     minimum discarded / retained length, cutoff rounded up), applied to the
     density computed from the frames; then Eq. 24 and Eq. 22 reweighting of
     the retained frames, plus Eq. 24 with the second-order cumulant term
     <a>_i = <a> - beta <da dh_i> + beta^2/2 <da dh_i dh_i>.
     Saves <traj dir>/density_reweight.npz.

Usage:
    python uq-density.py traj.xyz --llpr-model llpr.pt --ref-model model_D3.pt \
        --stride 20 --batch-size 10 --eval-only      # llpr-env
    python uq-density.py traj.xyz --stride 20         # project-emma
"""

import argparse
import math
from pathlib import Path

import numpy as np

KB_EV = 8.617333262e-5          # eV / K
AMU_A3_TO_G_CM3 = 1.66053906660  # (amu / A^3) -> g / cm^3


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("trj", type=str, help="NPT trajectory (extxyz with Lattice)")

    ev = p.add_argument_group("pass 1: model evaluation")
    ev.add_argument("--llpr-model", type=str, default=None,
                    help="LLPR-wrapped metatomic model (.pt) providing energy_ensemble "
                         "(only needed if the energies are not cached yet)")
    ev.add_argument("--ref-model", type=str, default=None,
                    help="model that drove the dynamics (model+D3, .pt); energy only. "
                         "Optional with --h-mode deviation (then only a diagnostic), "
                         "required with --h-mode direct")
    ev.add_argument("--stride", type=int, default=20,
                    help="evaluate every N-th frame (default 20 = 1 ps at 50 fs/frame)")
    ev.add_argument("--batch-size", type=int, default=10, help="frames per model call")
    ev.add_argument("--device", type=str, default=None,
                    help="torch device (default: cuda if available, else cpu)")
    ev.add_argument("--format", type=str, default="extxyz", help="ASE trajectory format")
    ev.add_argument("--energies-npz", type=str, default=None,
                    help="per-frame energies cache (default: <traj dir>/npt_energies_llpr.npz)")
    ev.add_argument("--reeval", action="store_true",
                    help="re-evaluate the models even if --energies-npz exists")
    ev.add_argument("--eval-only", action="store_true",
                    help="stop after pass 1 (pass 2 needs pymbar, not in llpr-env)")

    rw = p.add_argument_group("pass 2: equilibration + reweighting")
    rw.add_argument("--temperature", type=float, default=330.0, help="temperature (K)")
    rw.add_argument("--dt-fs", type=float, default=0.5,
                    help="MD timestep (fs), converts the stored MD step to time")
    rw.add_argument("--h-mode", choices=("deviation", "direct"), default="deviation",
                    help="deviation: h_i = E_ens_i - E_llpr (D3 cancels); "
                         "direct: h_i = E_ens_i - E_ref")
    rw.add_argument("--round-ps", type=float, default=50.0,
                    help="round the detected equilibration time up to this interval")
    rw.add_argument("--min-cutoff-ps", type=float, default=500.0,
                    help="minimum elapsed trajectory time to discard")
    rw.add_argument("--min-retained-ps", type=float, default=1500.0,
                    help="minimum trajectory length retained after the cutoff")
    rw.add_argument("--n-blocks", type=int, default=10, help="blocks for the density SEM")
    rw.add_argument("--neff-fraction", type=float, default=0.95,
                    help="earliest cutoff with N_eff >= this fraction of the max N_eff")
    rw.add_argument("--nskip", type=int, default=10,
                    help="test every NSKIP-th (evaluated) frame as equilibration cutoff")
    rw.add_argument("--slow", action="store_true",
                    help="PyMBAR's slower statistical inefficiency (fast=False)")
    rw.add_argument("-o", "--output", type=str, default=None,
                    help="results (default: <traj dir>/density_reweight.npz)")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Pass 1: model evaluation
# --------------------------------------------------------------------------- #
def evaluate(args, out_path):
    import torch
    from ase.io import iread
    from metatomic.torch import ModelOutput
    from metatomic_ase import MetatomicCalculator

    if args.llpr_model is None:
        raise SystemExit(f"no cached energies at {out_path}; --llpr-model is required")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    llpr = MetatomicCalculator(args.llpr_model, device=device)
    llpr_outputs = {
        "energy": ModelOutput(),
        "energy_uncertainty": ModelOutput(),
        "energy_ensemble": ModelOutput(),
    }
    ref = None
    if args.ref_model is not None:
        ref = MetatomicCalculator(args.ref_model, device=device)
        ref_outputs = {"energy": ModelOutput()}

    frame_index, timestep, volume, mass = [], [], [], []
    e_llpr, e_unc, e_ens, e_ref = [], [], [], []

    def flush(batch):
        if not batch:
            return
        with torch.no_grad():
            res = llpr.run_model(batch, llpr_outputs)
            e_llpr.extend(np.atleast_1d(
                res["energy"][0].values.squeeze().detach().cpu().numpy()).tolist())
            e_unc.extend(np.atleast_1d(
                res["energy_uncertainty"][0].values.squeeze().detach().cpu().numpy()).tolist())
            e_ens.extend(list(np.atleast_2d(
                res["energy_ensemble"][0].values.detach().cpu().numpy())))
            del res
            if ref is not None:
                res = ref.run_model(batch, ref_outputs)
                e_ref.extend(np.atleast_1d(
                    res["energy"][0].values.squeeze().detach().cpu().numpy()).tolist())
                del res

    batch = []
    reader = iread(args.trj, index=f"::{args.stride}", format=args.format)
    for k, atoms in enumerate(reader):
        # SOL dumps write "Timestep", MAD dumps "timestep"
        ts = int(atoms.info.get("Timestep", atoms.info.get("timestep", -1)))
        frame_index.append(k * args.stride)
        timestep.append(ts)
        volume.append(atoms.get_volume())
        mass.append(atoms.get_masses().sum())
        batch.append(atoms)
        if len(batch) == args.batch_size:
            flush(batch)
            batch = []
            if len(frame_index) % (20 * args.batch_size) == 0:
                print(f"  {len(frame_index)} frames evaluated (MD step {ts})", flush=True)
    flush(batch)

    volume = np.array(volume, dtype=np.float64)
    mass = np.array(mass, dtype=np.float64)
    data = dict(
        frame_index=np.array(frame_index, dtype=np.int64),
        timestep=np.array(timestep, dtype=np.int64),
        volume=volume,
        mass=mass,
        density=mass / volume * AMU_A3_TO_G_CM3,
        energy_llpr=np.array(e_llpr, dtype=np.float64),
        energy_uncertainty=np.array(e_unc, dtype=np.float64),
        energy_ensemble=np.array(e_ens, dtype=np.float64),
        energy_ref=(np.array(e_ref, dtype=np.float64) if ref is not None
                    else np.full(len(volume), np.nan)),
        stride=args.stride,
        llpr_model=str(args.llpr_model),
        ref_model=str(args.ref_model),
    )
    np.savez(out_path, **data)
    print(f"evaluated {len(volume)} frames -> {out_path}")
    return data


# --------------------------------------------------------------------------- #
# Pass 2: equilibration cutoff (as density_equilibration_min_retained.py)
# --------------------------------------------------------------------------- #
def equilibration_cutoff(density, time_ps, args):
    """
    Same cutoff logic as analyze_file() in density_equilibration_min_retained.py:
    near-optimal PyMBAR N_eff cutoff, rounded up to --round-ps, at least
    --min-cutoff-ps discarded and at least --min-retained-ps kept.
    Returns the index of the first retained frame and a dict of details.
    """
    from density_equilibration_min_retained import (
        detect_equilibration_near_optimal,
        round_up,
    )

    (detected_index, detected_g, detected_neff,
     max_neff_index, _, max_neff) = detect_equilibration_near_optimal(
        density=density,
        time_ps=time_ps,
        nskip=args.nskip,
        fast=not args.slow,
        neff_fraction=args.neff_fraction,
        min_retained_ps=args.min_retained_ps,
    )
    first_time_ps = float(time_ps[0])
    final_time_ps = float(time_ps[-1])
    detected_elapsed_ps = float(time_ps[detected_index]) - first_time_ps
    rounded_elapsed_ps = round_up(detected_elapsed_ps, args.round_ps)
    final_cutoff_elapsed_ps = max(rounded_elapsed_ps, args.min_cutoff_ps)
    final_cutoff_time_ps = first_time_ps + final_cutoff_elapsed_ps

    start = int(np.searchsorted(time_ps, final_cutoff_time_ps, side="left"))
    retained_length_ps = final_time_ps - float(time_ps[min(start, len(time_ps) - 1)])
    if start >= len(time_ps) or retained_length_ps < args.min_retained_ps:
        raise SystemExit(
            f"cutoff at {final_cutoff_time_ps:.1f} ps leaves {retained_length_ps:.1f} ps, "
            f"less than --min-retained-ps {args.min_retained_ps:g}")

    return start, dict(
        detected_elapsed_ps=detected_elapsed_ps,
        detected_g=detected_g,
        detected_effective_samples=detected_neff,
        max_effective_samples=max_neff,
        max_neff_elapsed_ps=float(time_ps[max_neff_index]) - first_time_ps,
        final_cutoff_elapsed_ps=final_cutoff_elapsed_ps,
        final_cutoff_time_ps=final_cutoff_time_ps,
        retained_length_ps=retained_length_ps,
    )


def block_sem(a, n_blocks):
    """SEM from consecutive block means (np.array_split, as the reference script)."""
    means = np.array([a[idx].mean() for idx in np.array_split(np.arange(len(a)), n_blocks)])
    return float(means.std(ddof=1) / math.sqrt(n_blocks)), means


# --------------------------------------------------------------------------- #
# Pass 2: reweighting of a scalar observable
# --------------------------------------------------------------------------- #
def reweight_scalar(a, h, beta):
    """
    Reweight the per-frame scalar observable a (n,) onto every committee member,
    h (n, M) = V_i - Vbar. Same formulas as EnsembleReweightedAnalysis._conclude
    in scan/ensemble_reweighting.py, specialised to a single scalar observable.
    """
    h = h - h.mean(axis=0)  # both schemes are invariant to a per-member shift of h
    mean_a = a.mean()

    # Eq. 24: <a>_i = <a> - beta Cov(a, h_i)
    da = (a - mean_a)[:, None]
    linear = mean_a - beta * (da * h).mean(axis=0)

    # Eq. 24 + second-order cumulant term of the expansion of <a e^{-beta h}>/<e^{-beta h}>
    # in beta: + beta^2/2 <da dh dh> (joint third cumulant; h is already centred)
    second = linear + 0.5 * beta ** 2 * (da * h * h).mean(axis=0)

    # Eq. 22: <a>_i = <w_i a> / <w_i>, w_i = exp(-beta h_i), shifted to (0, 1]
    bh = beta * h
    w = np.exp(-(bh - bh.min(axis=0)))
    exact = (w * a[:, None]).sum(axis=0) / w.sum(axis=0)

    return dict(
        linear=linear,
        second=second,
        exact=exact,
        validity=beta * h.std(axis=0),  # Eq. 24 diagnostic, want < ~1
        ess_fraction=w.sum(axis=0) ** 2 / (w ** 2).sum(axis=0) / len(a),  # Eq. 22
    )


def main():
    args = parse_args()
    traj = Path(args.trj)
    energies_path = (Path(args.energies_npz) if args.energies_npz
                     else traj.with_name("npt_energies_llpr.npz"))
    out_path = Path(args.output) if args.output else traj.with_name("density_reweight.npz")

    if energies_path.exists() and not args.reeval:
        data = dict(np.load(energies_path))
        if int(data["stride"]) != args.stride:
            raise SystemExit(
                f"{energies_path} was computed with stride={int(data['stride'])}; "
                f"pass --reeval to recompute with stride={args.stride}")
        print(f"loaded cached energies from {energies_path} ({len(data['volume'])} frames)")
    else:
        data = evaluate(args, energies_path)
    if args.eval_only:
        return

    # duplicated MD steps (restart overlaps): keep the last occurrence, sort by step
    ts = data["timestep"]
    _, last = np.unique(ts[::-1], return_index=True)
    keep = np.sort(len(ts) - 1 - last)
    keep = keep[np.argsort(ts[keep], kind="stable")]
    n_dup = len(ts) - len(keep)
    time_ps = ts[keep] * args.dt_fs * 1e-3
    rho = data["density"][keep]
    e_ens = data["energy_ensemble"][keep]
    e_llpr = data["energy_llpr"][keep]
    e_ref = data["energy_ref"][keep]
    has_ref = not np.all(np.isnan(e_ref))

    start, eq = equilibration_cutoff(rho, time_ps, args)
    sl = slice(start, None)
    rho_ret = rho[sl]
    sem, block_means = block_sem(rho_ret, args.n_blocks)

    if args.h_mode == "deviation":
        h = e_ens[sl] - e_llpr[sl, None]
    else:
        if not has_ref:
            raise SystemExit("--h-mode direct needs reference energies (--ref-model)")
        h = e_ens[sl] - e_ref[sl, None]

    beta = 1.0 / (KB_EV * args.temperature)
    rw = reweight_scalar(rho_ret, h, beta)

    out = dict(
        density_baseline=rho_ret.mean(),
        density_sem=sem,
        density_block_means=block_means,
        density_eq24_mean=rw["linear"].mean(),
        density_eq24_std=rw["linear"].std(ddof=1),
        density_eq24=rw["linear"],
        density_eq24c2_mean=rw["second"].mean(),
        density_eq24c2_std=rw["second"].std(ddof=1),
        density_eq24c2=rw["second"],
        density_eq22_mean=rw["exact"].mean(),
        density_eq22_std=rw["exact"].std(ddof=1),
        density_eq22=rw["exact"],
        validity=rw["validity"],
        ess_fraction=rw["ess_fraction"],
        n_retained=len(rho_ret),
        n_duplicates_removed=n_dup,
        time_ps=time_ps,
        density=rho,
        retained_start_index=start,
        h_mode=args.h_mode,
        temperature=args.temperature,
        stride=args.stride,
        mean_energy_uncertainty=data["energy_uncertainty"][keep][sl].mean(),
        delta_ref_llpr_std=(np.std(e_ref[sl] - e_llpr[sl]) if has_ref else np.nan),
        **eq,
    )
    np.savez(out_path, **out)

    print(f"frames               : {len(rho)} (stride {args.stride}, "
          f"{n_dup} duplicate step(s) removed)")
    print(f"equilibration cutoff : {eq['final_cutoff_elapsed_ps']:.0f} ps elapsed "
          f"(PyMBAR near-optimal {eq['detected_elapsed_ps']:.1f} ps, "
          f"N_eff={eq['detected_effective_samples']:.1f})")
    print(f"retained             : {eq['retained_length_ps']:.1f} ps, {len(rho_ret)} frames")
    print(f"<rho> baseline       : {out['density_baseline']:.5f} +/- {sem:.5f} g/cm^3 "
          f"(block SEM, {args.n_blocks} blocks)")
    print(f"rho Eq. 24 (linear)  : {out['density_eq24_mean']:.5f} +/- "
          f"{out['density_eq24_std']:.5f} g/cm^3")
    print(f"rho Eq. 24 + 2nd ord : {out['density_eq24c2_mean']:.5f} +/- "
          f"{out['density_eq24c2_std']:.5f} g/cm^3")
    print(f"rho Eq. 22 (exact)   : {out['density_eq22_mean']:.5f} +/- "
          f"{out['density_eq22_std']:.5f} g/cm^3")
    print(f"beta*std(h) median   : {np.median(rw['validity']):.3g}, "
          f"max {rw['validity'].max():.3g} (Eq. 24 validity, want < ~1)")
    print(f"ESS fraction median  : {np.median(rw['ess_fraction']):.3g}, "
          f"min {rw['ess_fraction'].min():.3g} (Eq. 22)")
    if has_ref:
        print(f"std(E_ref - E_llpr)  : {out['delta_ref_llpr_std']:.4g} eV "
              f"(D3 + base-model mismatch; cancels with --h-mode deviation)")
    print(f"results written to   : {out_path}")


if __name__ == "__main__":
    main()
