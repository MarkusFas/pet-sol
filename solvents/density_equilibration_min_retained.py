from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pymbar import timeseries


THERMO_FILENAME = "production_thermo_nostress.dat"
FOLDER_GLOB = "*_bulk"
DEFAULT_OUTPUT = "density_equilibration_enforced_min_retain.csv"

DEFAULT_MIN_CUTOFF_PS = 500.0
DEFAULT_MIN_RETAINED_PS = 1500.0
DEFAULT_N_BLOCKS = 10
DEFAULT_NEFF_FRACTION = 0.95


def read_and_clean_thermo(path: Path) -> tuple[pd.DataFrame, int, str]:
    """Read thermo data without modifying the source file."""

    df = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        on_bad_lines="skip",
        dtype=str,
    )

    required_cols = {"time_ps", "density_g_cm3"}
    missing = required_cols.difference(df.columns)

    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    # Convert numeric columns. Repeated header lines become NaN and
    # are removed below.
    for col in ("step", "timestep", "time_ps", "density_g_cm3"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["time_ps", "density_g_cm3"]
    ).copy()

    finite = (
        np.isfinite(df["time_ps"].to_numpy(dtype=float))
        & np.isfinite(df["density_g_cm3"].to_numpy(dtype=float))
    )

    df = df.loc[finite].copy()

    # Prefer timestep/step for identifying duplicates when available.
    duplicate_key = next(
        (
            col
            for col in ("step", "timestep")
            if col in df.columns
        ),
        "time_ps",
    )

    rows_before = len(df)

    # Keep the latest occurrence of duplicated timesteps.
    df = df.drop_duplicates(
        subset=duplicate_key,
        keep="last",
    )

    duplicates_removed = rows_before - len(df)

    df = df.sort_values(
        duplicate_key
    ).reset_index(drop=True)

    if len(df) < 2:
        raise ValueError(
            "fewer than two valid density records remain"
        )

    # Ensure chronological ordering.
    df = df.sort_values(
        "time_ps"
    ).reset_index(drop=True)

    return df, duplicates_removed, duplicate_key


def _statistical_inefficiency(
    values: np.ndarray,
    fast: bool,
) -> float:
    """
    Call PyMBAR's statistical inefficiency function
    across API versions.
    """

    if hasattr(timeseries, "statistical_inefficiency"):
        return float(
            timeseries.statistical_inefficiency(
                values,
                fast=fast,
            )
        )

    if hasattr(timeseries, "statisticalInefficiency"):
        return float(
            timeseries.statisticalInefficiency(
                values,
                fast=fast,
            )
        )

    raise AttributeError(
        "PyMBAR has no statistical-inefficiency function"
    )


def detect_equilibration_near_optimal(
    density: np.ndarray,
    time_ps: np.ndarray,
    nskip: int,
    fast: bool,
    neff_fraction: float,
    min_retained_ps: float,
) -> tuple[int, float, float, int, float, float]:
    """
    Select the earliest near-optimal equilibration cutoff while
    requiring at least min_retained_ps of trajectory to remain.

    Candidate cutoffs are tested every `nskip` samples.

    For each allowed cutoff t0:

        g(t0) = statistical inefficiency of density[t0:]

        N_eff(t0) = len(density[t0:]) / g(t0)

    A candidate is allowed only if:

        final_time - time[t0] >= min_retained_ps

    The maximum N_eff is calculated only over these allowed
    candidates.

    The selected cutoff is the earliest candidate satisfying:

        N_eff(t0) >= neff_fraction * max(N_eff)

    Returns
    -------
    selected_t0
        Selected equilibration index.

    selected_g
        Statistical inefficiency at selected cutoff.

    selected_neff
        Effective number of samples at selected cutoff.

    max_t0
        Index at which allowed N_eff is maximal.

    max_g
        Statistical inefficiency at the allowed maximum.

    max_neff
        Maximum allowed N_eff.
    """

    density = np.asarray(
        density,
        dtype=np.float64,
    )

    time_ps = np.asarray(
        time_ps,
        dtype=np.float64,
    )

    if density.ndim != 1:
        raise ValueError(
            "density must be a one-dimensional array"
        )

    if time_ps.ndim != 1:
        raise ValueError(
            "time_ps must be a one-dimensional array"
        )

    if len(density) != len(time_ps):
        raise ValueError(
            "density and time_ps must have the same length"
        )

    if len(density) < 2:
        raise ValueError(
            "at least two density samples are required"
        )

    if nskip < 1:
        raise ValueError(
            "nskip must be at least 1"
        )

    if not 0.0 < neff_fraction <= 1.0:
        raise ValueError(
            "neff_fraction must satisfy 0 < value <= 1"
        )

    if min_retained_ps <= 0.0:
        raise ValueError(
            "min_retained_ps must be positive"
        )

    final_time_ps = float(time_ps[-1])

    candidates: list[
        tuple[int, float, float]
    ] = []

    for t0 in range(
        0,
        len(density) - 1,
        nskip,
    ):

        retained_ps = (
            final_time_ps
            - float(time_ps[t0])
        )

        # Hard constraint:
        # do not even evaluate candidate cutoffs
        # that leave too little production data.
        if retained_ps < min_retained_ps:
            continue

        tail = density[t0:]

        try:
            g = _statistical_inefficiency(
                tail,
                fast=fast,
            )
        except Exception:
            continue

        if (
            not np.isfinite(g)
            or g <= 0.0
        ):
            continue

        neff = float(
            len(tail) / g
        )

        if np.isfinite(neff):
            candidates.append(
                (t0, g, neff)
            )

    if not candidates:
        raise ValueError(
            "no valid equilibration candidates "
            f"leave at least {min_retained_ps:g} ps "
            "of retained trajectory"
        )

    # IMPORTANT:
    # This maximum is calculated only over cutoffs
    # satisfying the minimum retained-length constraint.
    max_t0, max_g, max_neff = max(
        candidates,
        key=lambda row: row[2],
    )

    threshold = (
        neff_fraction
        * max_neff
    )

    # Candidates are chronological, so this gives the
    # earliest cutoff meeting the near-optimal threshold.
    selected_t0, selected_g, selected_neff = next(
        row
        for row in candidates
        if row[2] >= threshold
    )

    return (
        int(selected_t0),
        float(selected_g),
        float(selected_neff),
        int(max_t0),
        float(max_g),
        float(max_neff),
    )


def round_up(
    value: float,
    interval: float,
) -> float:
    """Round a nonnegative value upward to nearest interval."""

    if interval <= 0:
        raise ValueError(
            "rounding interval must be positive"
        )

    tolerance = (
        1.0e-10
        * max(1.0, abs(value))
    )

    return (
        interval
        * math.ceil(
            (value - tolerance)
            / interval
        )
    )


def analyze_file(
    thermo_file: Path,
    solvent: str,
    round_ps: float,
    min_cutoff_ps: float,
    min_retained_ps: float,
    n_blocks: int,
    nskip: int,
    fast: bool,
    neff_fraction: float,
) -> dict[str, object]:
    """Analyze one thermo file and return a summary record."""

    (
        df,
        duplicates_removed,
        duplicate_key,
    ) = read_and_clean_thermo(
        thermo_file
    )

    time_ps = df[
        "time_ps"
    ].to_numpy(
        dtype=np.float64
    )

    density = df[
        "density_g_cm3"
    ].to_numpy(
        dtype=np.float64
    )

    (
        detected_index,
        detected_g,
        detected_neff,
        max_neff_index,
        max_neff_g,
        max_neff,
    ) = detect_equilibration_near_optimal(
        density=density,
        time_ps=time_ps,
        nskip=nskip,
        fast=fast,
        neff_fraction=neff_fraction,
        min_retained_ps=min_retained_ps,
    )

    first_time_ps = float(
        time_ps[0]
    )

    final_time_ps = float(
        time_ps[-1]
    )

    detected_time_ps = float(
        time_ps[detected_index]
    )

    detected_elapsed_ps = (
        detected_time_ps
        - first_time_ps
    )

    max_neff_time_ps = float(
        time_ps[max_neff_index]
    )

    max_neff_elapsed_ps = (
        max_neff_time_ps
        - first_time_ps
    )

    # Round PyMBAR cutoff upward.
    rounded_elapsed_ps = round_up(
        detected_elapsed_ps,
        round_ps,
    )

    # Also enforce minimum equilibration discard.
    final_cutoff_elapsed_ps = max(
        rounded_elapsed_ps,
        min_cutoff_ps,
    )

    final_cutoff_time_ps = (
        first_time_ps
        + final_cutoff_elapsed_ps
    )

    # Check that rounding/minimum-cutoff logic did not cause
    # us to violate the minimum retained length.
    final_retained_ps = (
        final_time_ps
        - final_cutoff_time_ps
    )

    if final_retained_ps < min_retained_ps:
        raise ValueError(
            "rounded/final cutoff would leave only "
            f"{final_retained_ps:.2f} ps, which is less "
            f"than the required {min_retained_ps:.2f} ps"
        )

    # Retain first stored sample at or after final cutoff.
    retained_start_index = int(
        np.searchsorted(
            time_ps,
            final_cutoff_time_ps,
            side="left",
        )
    )

    if retained_start_index >= len(df):
        raise ValueError(
            "final cutoff lies beyond final trajectory time: "
            f"cutoff={final_cutoff_time_ps:g} ps, "
            f"final={final_time_ps:g} ps"
        )

    retained_time = time_ps[
        retained_start_index:
    ]

    retained_density = density[
        retained_start_index:
    ]

    retained_n = len(
        retained_density
    )

    if retained_n < n_blocks:
        raise ValueError(
            f"only {retained_n} retained samples remain, "
            f"fewer than requested {n_blocks} blocks"
        )

    actual_retained_start_ps = float(
        retained_time[0]
    )

    retained_length_ps = (
        final_time_ps
        - actual_retained_start_ps
    )

    if retained_length_ps < min_retained_ps:
        raise ValueError(
            "actual retained trajectory is only "
            f"{retained_length_ps:.2f} ps, less than "
            f"required {min_retained_ps:.2f} ps"
        )

    # Split retained samples into consecutive blocks.
    block_index_groups = np.array_split(
        np.arange(retained_n),
        n_blocks,
    )

    block_means = np.array(
        [
            float(
                np.mean(
                    retained_density[idx]
                )
            )
            for idx in block_index_groups
        ],
        dtype=np.float64,
    )

    mean_density = float(
        np.mean(
            retained_density
        )
    )

    block_mean_sd = float(
        np.std(
            block_means,
            ddof=1,
        )
    )

    sem_density = (
        block_mean_sd
        / math.sqrt(n_blocks)
    )

    block_lengths_ps = [
        float(
            retained_time[idx[-1]]
            - retained_time[idx[0]]
        )
        for idx in block_index_groups
    ]

    return {
        "solvent": solvent,
        "thermo_file": str(thermo_file),

        "n_valid_samples": len(df),
        "duplicates_removed": duplicates_removed,
        "duplicate_key": duplicate_key,

        "first_time_ps": first_time_ps,
        "final_time_ps": final_time_ps,

        "detected_index": detected_index,
        "detected_time_ps": detected_time_ps,
        "detected_elapsed_ps": detected_elapsed_ps,
        "detected_g": detected_g,
        "detected_effective_samples": detected_neff,

        "neff_fraction": neff_fraction,

        "near_optimal_threshold_neff": (
            neff_fraction
            * max_neff
        ),

        "max_neff_index": max_neff_index,
        "max_neff_time_ps": max_neff_time_ps,
        "max_neff_elapsed_ps": max_neff_elapsed_ps,
        "max_neff_g": max_neff_g,
        "max_effective_samples": max_neff,

        "rounded_cutoff_elapsed_ps": rounded_elapsed_ps,
        "minimum_cutoff_ps": min_cutoff_ps,
        "minimum_retained_ps": min_retained_ps,

        "final_cutoff_elapsed_ps": final_cutoff_elapsed_ps,
        "final_cutoff_time_ps": final_cutoff_time_ps,

        "actual_retained_start_ps": actual_retained_start_ps,
        "retained_length_ps": retained_length_ps,
        "n_retained_samples": retained_n,

        "n_blocks": n_blocks,

        "mean_block_length_ps": float(
            np.mean(
                block_lengths_ps
            )
        ),

        "min_block_samples": min(
            len(idx)
            for idx in block_index_groups
        ),

        "max_block_samples": max(
            len(idx)
            for idx in block_index_groups
        ),

        "mean_density_g_cm3": mean_density,

        "block_mean_sd_density_g_cm3": (
            block_mean_sd
        ),

        "sem_density_g_cm3": (
            sem_density
        ),

        **{
            f"block_{i + 1}_mean_density_g_cm3": value
            for i, value in enumerate(
                block_means
            )
        },
    }


def print_record(
    record: dict[str, object],
) -> None:
    """Print readable summary for one system."""

    print(
        f"  near-optimal cutoff:    "
        f"{record['detected_elapsed_ps']:.2f} ps elapsed "
        f"(N_eff={record['detected_effective_samples']:.2f})"
    )

    print(
        f"  allowed max N_eff at:   "
        f"{record['max_neff_elapsed_ps']:.2f} ps elapsed "
        f"(N_eff={record['max_effective_samples']:.2f})"
    )

    print(
        f"  near-optimal criterion: earliest cutoff with at least "
        f"{100.0 * record['neff_fraction']:.1f}% "
        f"of allowed max N_eff"
    )

    print(
        f"  minimum retained:       "
        f"{record['minimum_retained_ps']:.0f} ps"
    )

    print(
        f"  rounded PyMBAR cutoff:  "
        f"{record['rounded_cutoff_elapsed_ps']:.0f} ps elapsed"
    )

    print(
        f"  minimum cutoff:         "
        f"{record['minimum_cutoff_ps']:.0f} ps elapsed"
    )

    print(
        f"  final cutoff:           "
        f"{record['final_cutoff_elapsed_ps']:.0f} ps elapsed "
        f"(simulation time "
        f"{record['final_cutoff_time_ps']:.2f} ps)"
    )

    print(
        f"  retained length:        "
        f"{record['retained_length_ps']:.2f} ps"
    )

    print(
        f"  retained samples:       "
        f"{record['n_retained_samples']:,}"
    )

    print(
        f"  blocks:                 "
        f"{record['n_blocks']} "
        f"(~{record['mean_block_length_ps']:.2f} ps each)"
    )

    print(
        f"  mean density:           "
        f"{record['mean_density_g_cm3']:.8f} g/cm^3"
    )

    print(
        f"  block SEM:              "
        f"{record['sem_density_g_cm3']:.8f} g/cm^3"
    )


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Detect density equilibration using near-optimal "
            "PyMBAR N_eff, enforce a minimum retained trajectory "
            "length, and estimate density SEM from block means."
        )
    )

    parser.add_argument(
        "--parent",
        type=Path,
        default=Path("."),
        help=(
            "Directory containing *_bulk folders "
            "(default: current directory)."
        ),
    )

    parser.add_argument(
        "--folder-glob",
        default=FOLDER_GLOB,
        help=(
            f"Folder pattern to analyze "
            f"(default: {FOLDER_GLOB!r})."
        ),
    )

    parser.add_argument(
        "--folders",
        nargs="+",
        default=None,
        help=(
            "Specific *_bulk folders to analyze. "
            "Each entry may be a folder name relative "
            "to --parent or an explicit path. "
            "When supplied, --folder-glob is ignored."
        ),
    )

    parser.add_argument(
        "--filename",
        default=THERMO_FILENAME,
        help=(
            "Thermo filename inside each folder "
            f"(default: {THERMO_FILENAME})."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Summary CSV path. Relative paths are placed "
            "under --parent "
            f"(default: {DEFAULT_OUTPUT})."
        ),
    )

    parser.add_argument(
        "--round-ps",
        type=float,
        default=50.0,
        help=(
            "Round detected elapsed equilibration time "
            "upward by this interval."
        ),
    )

    parser.add_argument(
        "--min-cutoff-ps",
        type=float,
        default=DEFAULT_MIN_CUTOFF_PS,
        help=(
            "Minimum elapsed trajectory time to discard "
            f"(default: {DEFAULT_MIN_CUTOFF_PS:g} ps)."
        ),
    )

    parser.add_argument(
        "--min-retained-ps",
        type=float,
        default=DEFAULT_MIN_RETAINED_PS,
        help=(
            "Hard minimum trajectory length that must remain "
            "after equilibration cutoff "
            f"(default: {DEFAULT_MIN_RETAINED_PS:g} ps)."
        ),
    )

    parser.add_argument(
        "--n-blocks",
        type=int,
        default=DEFAULT_N_BLOCKS,
        help=(
            "Number of consecutive retained-data blocks "
            f"(default: {DEFAULT_N_BLOCKS})."
        ),
    )

    parser.add_argument(
        "--neff-fraction",
        type=float,
        default=DEFAULT_NEFF_FRACTION,
        help=(
            "Choose earliest allowed cutoff whose effective "
            "sample count is at least this fraction of the "
            "maximum allowed N_eff "
            f"(default: {DEFAULT_NEFF_FRACTION:g})."
        ),
    )

    parser.add_argument(
        "--nskip",
        type=int,
        default=10,
        help=(
            "Test every NSKIP-th candidate start during "
            "equilibration detection."
        ),
    )

    parser.add_argument(
        "--slow",
        action="store_true",
        help=(
            "Use PyMBAR's slower autocorrelation calculation "
            "(fast=False)."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace an existing output CSV instead of "
            "appending to it."
        ),
    )

    return parser.parse_args()


def main() -> None:

    args = parse_args()

    if args.round_ps <= 0:
        raise SystemExit(
            "--round-ps must be positive"
        )

    if args.min_cutoff_ps < 0:
        raise SystemExit(
            "--min-cutoff-ps must be nonnegative"
        )

    if args.min_retained_ps <= 0:
        raise SystemExit(
            "--min-retained-ps must be positive"
        )

    if args.n_blocks < 2:
        raise SystemExit(
            "--n-blocks must be at least 2"
        )

    if args.nskip < 1:
        raise SystemExit(
            "--nskip must be at least 1"
        )

    if not 0.0 < args.neff_fraction <= 1.0:
        raise SystemExit(
            "--neff-fraction must satisfy 0 < value <= 1"
        )

    parent = args.parent.resolve()

    output = (
        args.output
        or Path(DEFAULT_OUTPUT)
    )

    if not output.is_absolute():
        output = (
            parent
            / output
        )

    records: list[
        dict[str, object]
    ] = []

    if args.folders:

        folders = []

        for item in args.folders:

            candidate = Path(item)

            if not candidate.is_absolute():
                candidate = (
                    parent
                    / candidate
                )

            folders.append(
                candidate.resolve()
            )

    else:

        folders = sorted(
            parent.glob(
                args.folder_glob
            )
        )

    for folder in folders:

        if not folder.is_dir():

            print(
                f"Skipping folder: "
                f"directory not found: {folder}"
            )

            continue

        solvent = (
            folder.name
            .removesuffix("_bulk")
        )

        thermo_file = (
            folder
            / args.filename
        )

        if not thermo_file.is_file():

            print(
                f"Skipping {solvent}: "
                f"file not found: {thermo_file}"
            )

            continue

        print(
            f"\nProcessing {solvent}"
        )

        try:

            record = analyze_file(
                thermo_file=thermo_file,
                solvent=solvent,
                round_ps=args.round_ps,
                min_cutoff_ps=args.min_cutoff_ps,
                min_retained_ps=args.min_retained_ps,
                n_blocks=args.n_blocks,
                nskip=args.nskip,
                fast=not args.slow,
                neff_fraction=args.neff_fraction,
            )

        except (
            OSError,
            ValueError,
            AttributeError,
            pd.errors.ParserError,
        ) as exc:

            print(
                f"  Skipping: {exc}"
            )

            continue

        records.append(
            record
        )

        print_record(
            record
        )

    if not records:

        raise SystemExit(
            "No valid thermo files were analyzed; "
            "no CSV was written."
        )

    new_summary = (
        pd.DataFrame(records)
        .sort_values("solvent")
        .reset_index(drop=True)
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        output.exists()
        and not args.overwrite
    ):

        try:

            existing_summary = (
                pd.read_csv(output)
            )

        except (
            OSError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as exc:

            raise SystemExit(
                f"Could not read existing CSV "
                f"{output}: {exc}"
            ) from exc

        summary = pd.concat(
            [
                existing_summary,
                new_summary,
            ],
            ignore_index=True,
            sort=False,
        )

        summary.to_csv(
            output,
            index=False,
        )

        print(
            f"\nAppended {len(new_summary)} rows "
            f"to {output}; CSV now contains "
            f"{len(summary)} rows."
        )

    else:

        existed_before = (
            output.exists()
        )

        new_summary.to_csv(
            output,
            index=False,
        )

        if (
            existed_before
            and args.overwrite
        ):
            action = "Overwrote"
        else:
            action = "Saved"

        print(
            f"\n{action} summary for "
            f"{len(new_summary)} systems to: "
            f"{output}"
        )


if __name__ == "__main__":
    main()
