#!/usr/bin/env python3
"""
Command-line front end for EnsembleReweightedInterRDF (see
ensemble_reweighting.py in the same directory): computes an ensemble
(LLPR-committee) reweighted RDF from a LAMMPS dump trajectory, using the
Eq. 24 linear/cumulant-expansion reweighting of

    Imbalzano, Zhuang, Kapil, Rossi, Kovacs, Jinnouchi, Ceriotti,
    "Uncertainty estimation for molecular dynamics and sampling",
    J. Chem. Phys. 154, 074102 (2021).

Example
-------
    python reweighted_rdf_cli.py \\
        --dump traj.lammpstrj --data system.data \\
        --sel1 "type 1" --sel2 "type 1" \\
        --npz llpr_energies.npz \\
        --temperature 300 --energy-unit kcal/mol \\
        --nbins 150 --range 0.0 8.0 \\
        --output rdf_reweighted.npz

The defaults for --energy-key/--ref-key/--frame-index-key/--timestep-key
match an LLPR-style npz with keys
['frame_index', 'timestep', 'energy', 'energy_uncertainty', 'energy_ensemble']
(`energy` = Vbar that drove the trajectory, `energy_ensemble` = the
(n_frames, M) committee array) -- override them with --energy-key etc.
if your npz uses different names.

Notes on LAMMPS input
----------------------
* `--dump` is the LAMMPS dump/trajectory file (.lammpstrj / .lammpsdump).
  It is parsed with MDAnalysis's LAMMPSDUMP reader, which can also supply
  a minimal topology (atom ids/types) on its own -- so `--data` is
  optional. Without it, atom masses are guessed to 1.0 and there is no
  element/name information, so selections must use LAMMPS atom types,
  e.g. `--sel1 "type 1"` rather than `--sel1 "name O"`.
* If you *do* have the LAMMPS data file used to set up the run, pass it
  via `--data` to get real masses/charges/full topology and nicer
  selections.
* MDAnalysis's LAMMPS reader assumes coordinates are already in
  Angstrom, i.e. it's built for LAMMPS "real" or "metal" units. If your
  run used "lj" (reduced) units, coordinates/`--range` will not be in
  Angstrom and you'll need to rescale yourself.
* `--energy-unit` must match whatever unit *your* energies.npz is in
  (which in turn should match your LAMMPS `units` setting: "real" ->
  kcal/mol, "metal" -> eV). It is independent of the coordinate-unit
  point above.

Skipping/subsampling frames
----------------------------
Use `--step N` to only process every Nth frame (e.g. `--step 5` for 5x
fewer frames, faster but noisier statistics). If `--npz` has a
frame_index array (the default), `--start`/`--stop`/`--step` slice
*that* array rather than raw trajectory frame numbers -- so `--step 5`
means "every 5th frame that actually has committee energies", and it's
always safe (can never select a frame with no matching energies).
"""

import argparse
import sys
import warnings

import numpy as np
import MDAnalysis as mda

from ensemble_reweighting import EnsembleReweightedInterRDF, _KB


def build_parser():
    p = argparse.ArgumentParser(
        description="Ensemble/LLPR-committee-reweighted RDF (Eq. 24) from a LAMMPS dump trajectory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    traj = p.add_argument_group("trajectory")
    traj.add_argument("--dump", required=True,
                       help="LAMMPS dump/trajectory file (.lammpstrj).")
    traj.add_argument("--data", default=None,
                       help="Optional LAMMPS data file for full topology "
                            "(masses, charges, ...). If omitted, topology is "
                            "parsed from --dump alone (masses guessed to 1.0).")
    traj.add_argument("--coord-convention", default="auto",
                       choices=["auto", "scaled", "scaled_unwrapped",
                                "unscaled", "unwrapped"],
                       help="LAMMPS dump coordinate convention, forwarded to "
                            "MDAnalysis's LAMMPSDUMP reader.")
    traj.add_argument("--unwrap-images", action="store_true",
                       help="Unwrap coordinates using image flags in the dump, "
                            "if present.")
    traj.add_argument("--start", type=int, default=None,
                       help="First frame to analyze (0-based). If --npz has a "
                            "frame_index array, this indexes into frame_index "
                            "(the Nth energy-bearing frame) rather than the raw "
                            "trajectory frame number.")
    traj.add_argument("--stop", type=int, default=None,
                       help="Frame to stop before (exclusive). Same indexing "
                            "convention as --start.")
    traj.add_argument("--step", type=int, default=None,
                       help="Skip/stride -- take every Nth frame, e.g. --step 5 "
                            "processes every 5th frame. If --npz has a "
                            "frame_index array (the default case), this is "
                            "applied to frame_index -- i.e. every 5th frame "
                            "that actually has committee energies, which is "
                            "always a safe subset -- rather than to raw "
                            "trajectory frame numbers.")

    sel = p.add_argument_group("atom selections")
    sel.add_argument("--sel1", default="all",
                      help='MDAnalysis selection string for group 1, e.g. "type 1".')
    sel.add_argument("--sel2", default=None,
                      help="MDAnalysis selection string for group 2. "
                           "Defaults to --sel1 (self-RDF).")

    ens = p.add_argument_group("committee / LLPR energies")
    ens.add_argument("--npz", required=True,
                      help="npz file with per-frame committee/LLPR energies.")
    ens.add_argument("--energy-key", default="energy_ensemble",
                      help="Key in --npz for the (n_frames, M) ensemble-energy array "
                           "(a 1-D (n_frames,) array is also accepted, treated as M=1).")
    ens.add_argument("--ref-key", default="energy",
                      help="Key in --npz for the (n_frames,) reference potential "
                           "energy Vbar that actually drove the trajectory. Pass "
                           "the literal value 'none' to instead fall back to the "
                           "per-frame ensemble mean as Vbar (a warning is printed "
                           "-- only exact if the trajectory really was driven by "
                           "the committee mean).")
    ens.add_argument("--frame-index-key", default="frame_index",
                      help="Key in --npz mapping each energies row to its absolute "
                           "trajectory frame number, for npz files where energies "
                           "were only computed for a subset/stride of frames. Pass "
                           "'none' to disable and assume energies cover every "
                           "frame in order. If the default key isn't present in "
                           "--npz, this is silently disabled (no error).")
    ens.add_argument("--timestep-key", default="timestep",
                      help="Optional key in --npz with the LAMMPS timestep of each "
                           "row, printed as a sanity-check summary only (not used "
                           "in the reweighting). Pass 'none' to disable. If the "
                           "default key isn't present in --npz, this is silently "
                           "disabled (no error).")
    ens.add_argument("--temperature", type=float, required=True,
                      help="Temperature (K) the trajectory was run at.")
    ens.add_argument("--energy-unit", default="eV", choices=sorted(_KB),
                      help="Unit of the energies in --npz (pick to match your "
                           "LAMMPS 'units' setting: real -> kcal/mol, metal -> eV).")
    ens.add_argument("--reweighting", default="linear", choices=["linear", "exact", "cumulant1", "cumulant2"],
                      help="Reweighting scheme: 'linear' (Eq. 24, first-order "
                           "cumulant expansion -- default) or 'exact' (Eq. 22, "
                           "importance-sampling exponential reweighting -- no "
                           "linearization error, but can be high-variance if a "
                           "committee member's energy diverges a lot from Vbar on "
                           "some frames; check the printed/saved ess_fraction). "
                           "'cumulant1'/'cumulant2': first/second-order truncation of "
                           "the cumulant expansion of ln(<a>_i/<a>) (positive for "
                           "histograms; order 2 is exact for Gaussian h given a, see "
                           "ensemble_reweighting.py). "
                           "Both schemes' diagnostics (validity, ess_fraction) are "
                           "always computed and saved regardless of this choice.")

    rdf = p.add_argument_group("RDF settings")
    rdf.add_argument("--nbins", type=int, default=75)
    rdf.add_argument("--n-blocks", type=int, default=0,
                      help="If > 0, also accumulate the estimator sums in this many CONTIGUOUS "
                           "blocks of the analysed frames and save them (block_* keys + h_shift, "
                           "beta) for sampling uncertainties by block averaging / jackknife "
                           "(see llpr_block_uq.py). Default 0 = off.")
    rdf.add_argument("--cumulant-min-counts", type=float, default=500,
                      help="Only for --reweighting cumulant1/cumulant2: RDF bins with "
                           "fewer than this many pairs in total over the analyzed "
                           "frames are left at the baseline (their conditional "
                           "moments of h come from a few frames and are unstable).")
    rdf.add_argument("--range", type=float, nargs=2, default=None,
                      metavar=("RMIN", "RMAX"),
                      help="RDF range in Angstrom. Default: (0, box.min()/2) from "
                           "the first frame, same as scan.py.")
    rdf.add_argument("--exclusion-block", type=int, nargs=2, default=None,
                      metavar=("N1", "N2"),
                      help="Passed to InterRDF to exclude intra-molecular pairs, "
                           "e.g. '3 3' for a 3-site molecule selected contiguously. "
                           "If --sel1 and --sel2 select the same atoms (the "
                           "default, self-RDF case) and this is left unset, "
                           "(1, 1) is used automatically to exclude the "
                           "trivial r=0 self-pair -- see --include-self-pairs "
                           "to disable that.")
    rdf.add_argument("--include-self-pairs", action="store_true",
                      help="Disable the automatic (1, 1) exclusion_block for "
                           "self-RDFs (--sel1 == --sel2 atoms); i.e. count each "
                           "atom's trivial r=0 distance to itself. You almost "
                           "never want this.")

    out = p.add_argument_group("output")
    out.add_argument("--output", default="rdf_reweighted.npz",
                      help="Where to save results (npz: r, rdf_baseline, rdf_mean, "
                           "rdf_std, rdf_reweighted, validity).")
    out.add_argument("--output-csv", default=None,
                      help="Optionally also save r, rdf_baseline, rdf_mean, rdf_std "
                           "as a CSV file.")

    p.add_argument("-v", "--verbose", action="store_true",
                    help="Show a progress bar / MDAnalysis verbosity while running.")

    return p


def load_universe(args):
    reader_kwargs = dict(
        format="LAMMPSDUMP",
        lammps_coordinate_convention=args.coord_convention,
        unwrap_images=args.unwrap_images,
    )
    if args.data is not None:
        return mda.Universe(args.data, args.dump,
                             topology_format="DATA", **reader_kwargs)
    return mda.Universe(args.dump, **reader_kwargs)


def _load_optional_key(data, key, default_key, flag, npz_path):
    """
    Resolve one of the "soft-optional" npz keys (--ref-key,
    --frame-index-key, --timestep-key): 'none' means "explicitly disabled",
    a missing *default* key is a silent no-op (that key just isn't in this
    npz), and a missing *user-overridden* key is a hard error (they asked
    for something specific that isn't there).
    """
    if key is not None and key.lower() == "none":
        return None
    if key not in data:
        if key == default_key:
            print(f"NOTE: default {flag} key {key!r} not found in {npz_path} "
                  f"(available keys: {list(data.keys())}) -- proceeding without it.",
                  file=sys.stderr)
            return None
        raise SystemExit(
            f"{flag} {key!r} not found in {npz_path}. "
            f"Available keys: {list(data.keys())}"
        )
    return data[key]


def load_energies(args):
    data = np.load(args.npz)
    if args.energy_key not in data:
        raise SystemExit(
            f"--energy-key {args.energy_key!r} not found in {args.npz}. "
            f"Available keys: {list(data.keys())}"
        )
    energies = data[args.energy_key]

    reference_energies = _load_optional_key(
        data, args.ref_key, "energy", "--ref-key", args.npz)
    frame_index = _load_optional_key(
        data, args.frame_index_key, "frame_index", "--frame-index-key", args.npz)
    timestep = _load_optional_key(
        data, args.timestep_key, "timestep", "--timestep-key", args.npz)

    return energies, reference_energies, frame_index, timestep


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.sel2 is None:
        args.sel2 = args.sel1

    u = load_universe(args)
    if args.range is None:
        args.range = (0.0, float(u.dimensions[:3].min() / 2))
        print(f"NOTE: --range not given; using (0, box.min()/2) = "
              f"(0, {args.range[1]:.4f}) A", file=sys.stderr)
    g1 =u.select_atoms(f"type {args.sel1}")
    g2 = u.select_atoms(f"type {args.sel2}")
    if len(g1) == 0 or len(g2) == 0:
        raise SystemExit(
            f"Selection returned no atoms (sel1={len(g1)} atoms, "
            f"sel2={len(g2)} atoms) -- for a LAMMPS dump without --data, "
            f"remember selections need to use atom types, e.g. \"type 1\", "
            f"not names."
        )

    is_self_rdf = np.array_equal(g1.indices, g2.indices)
    if args.exclusion_block is None and is_self_rdf and not args.include_self_pairs:
        # Without this, InterRDF bins every atom's distance to itself (r=0)
        # as a real pair -- with N atoms and F frames that's N*F samples
        # dumped into the very first bin, which dwarfs every genuine
        # neighbor-shell count and shows up as a huge spurious peak at r=0.
        args.exclusion_block = (1, 1)
        print("NOTE: --sel1/--sel2 select the same atoms; auto-applying "
              "exclusion_block=(1, 1) to drop the r=0 self-pair term "
              "(pass --include-self-pairs to disable this).", file=sys.stderr)

    energies, reference_energies, frame_index, timestep = load_energies(args)

    rdf = EnsembleReweightedInterRDF(
        g1, g2,
        energies=energies,
        reference_energies=reference_energies,
        frame_index=frame_index,
        temperature=args.temperature,
        energy_unit=args.energy_unit,
        reweighting=args.reweighting,
        cumulant_min_counts=args.cumulant_min_counts,
        n_blocks=args.n_blocks,
        nbins=args.nbins,
        range=tuple(args.range),
        exclusion_block=(tuple(args.exclusion_block)
                          if args.exclusion_block is not None else None),
        verbose=args.verbose,
    )

    if frame_index is not None:
        # Slice *into frame_index itself* (not raw trajectory frame numbers),
        # so --start/--stop/--step (e.g. --step 5 to skip/subsample) always
        # select a safe subset of frames that actually have committee
        # energies -- no risk of hitting a frame with no matching entry.
        run_frames = np.asarray(frame_index)[args.start:args.stop:args.step]
        if len(run_frames) == 0:
            raise SystemExit(
                f"--start/--stop/--step selected 0 of {len(frame_index)} "
                "available energy-bearing frames -- check those values."
            )
        run_kwargs = dict(frames=run_frames)
        timestep = timestep[args.start:args.stop:args.step] if timestep is not None else None
    else:
        # No frame_index: --start/--stop/--step apply directly to the raw
        # trajectory, as usual.
        run_kwargs = dict(start=args.start, stop=args.stop, step=args.step)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rdf.run(**run_kwargs)
        for w in caught:
            print(f"WARNING: {w.message}", file=sys.stderr)

    if timestep is not None and len(timestep) > 0:
        print(f"timesteps analyzed : {timestep.min():.0f} to {timestep.max():.0f} "
              f"(n={len(timestep)})")

    r = rdf.results.bins
    block_arrays = {}
    if args.n_blocks:
        block_arrays = {k: getattr(rdf.results, k) for k in
                        ("block_n", "block_a", "block_h", "block_h2", "block_ah", "block_ah2",
                         "block_w", "block_w2", "block_wa", "h_shift", "beta")}
    np.savez(
        args.output,
        r=r,
        rdf_baseline=rdf.results.rdf,
        rdf_mean=rdf.results.mean,
        rdf_std=rdf.results.std,
        rdf_reweighted=rdf.results.reweighted,
        reweighting_method=rdf.results.reweighting_method,
        validity=rdf.results.validity,
        ess=rdf.results.ess,
        ess_fraction=rdf.results.ess_fraction,
        **block_arrays,
    )
    print(f"n_frames analyzed  : {rdf.n_frames}")
    print(f"n_committee_members: {rdf.results.reweighted.shape[0]}")
    label = {"linear": "Eq. 24", "exact": "Eq. 22", "cumulant1": "cumulant order 1",
             "cumulant2": "cumulant order 2"}[rdf.results.reweighting_method]
    print(f"reweighting method : {rdf.results.reweighting_method} ({label})")
    print(f"max beta*std(h)    : {rdf.results.validity.max():.3g} "
          f"(Eq. 24 validity diagnostic; >1 means the linear approximation "
          f"may be unreliable for that member)")
    print(f"min ESS fraction   : {rdf.results.ess_fraction.min():.3g} "
          f"(Eq. 22 effective-sample-size diagnostic; low means the exact "
          f"reweighted estimate for that member is dominated by few frames)")
    print(f"results written to: {args.output}")

    if args.output_csv is not None:
        header = "r,rdf_baseline,rdf_mean,rdf_std"
        table = np.column_stack([r, rdf.results.rdf, rdf.results.mean, rdf.results.std])
        np.savetxt(args.output_csv, table, delimiter=",", header=header, comments="")
        print(f"CSV summary written to: {args.output_csv}")


if __name__ == "__main__":
    main()
