# DES densities -> des_density_summary.csv (N. Hooven). Copied 2026-11-30 from CSCS
# /capstor/scratch/cscs/nhooven/des_eg_urea/density_analysis.py; run there (SOURCE_ROOT = ./finished_density holds the
# NPT thermo files production_thermo.dat of every DES run). Unchanged below this header.
from pathlib import Path
import math
import re

import numpy as np
import pandas as pd


SOURCE_ROOT = Path("./finished_density")
OUTPUT_CSV = Path("des_density_summary.csv")

THERMO_NAME = "production_thermo.dat"
COMPOSITION_NAME = "composition_and_box.txt"

DISCARD_PS = 1000.0
AVERAGE_PS = 2500.0
N_BLOCKS = 10

VALID_SYSTEMS = {"chcl_urea", "chcl_ethylene_glycol"}


def model_label_from_path(folder: Path) -> str:
    """Infer pet-sol / pet-mad from any ancestor directory name."""
    for part in folder.parts:
        low = part.lower().replace("_", "-")
        if "pet-mad" in low:
            return "pet-mad"
        if "pet-sol" in low:
            return "pet-sol"
    raise ValueError("could not infer model (expected pet-sol or pet-mad in path)")


def system_from_path(folder: Path) -> str:
    """Infer DES system from any ancestor directory name."""
    for part in folder.parts:
        if part in VALID_SYSTEMS:
            return part
    raise ValueError(
        "could not infer DES system "
        "(expected chcl_urea or chcl_ethylene_glycol in path)"
    )


def read_clean_thermo(path: Path) -> pd.DataFrame:
    """
    Read production_thermo.dat robustly.

    This does not assume that the first physical line is the one-and-only header:
    repeated headers from appended runs are converted to NaN and discarded.
    """
    df = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        dtype=str,
        on_bad_lines="skip",
    )

    required = {"step", "time_ps", "density_g_cm3"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{THERMO_NAME} missing columns {sorted(missing)}; "
            f"found columns {list(df.columns)}"
        )

    for col in ("step", "time_ps", "density_g_cm3"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["step", "time_ps", "density_g_cm3"]).copy()
    df = df[
        np.isfinite(df["step"])
        & np.isfinite(df["time_ps"])
        & np.isfinite(df["density_g_cm3"])
    ].copy()

    if df.empty:
        raise ValueError("no numeric thermo rows remain after cleaning")

    # Keep the final written value if a timestep occurs more than once.
    df = df.drop_duplicates(subset="step", keep="last")
    df = df.sort_values("step").reset_index(drop=True)

    return df


def read_composition(path: Path) -> dict:
    """
    Parse key/value lines such as:
        x_water_correlation 0.89915966
        experimental_density_g_cm3 1.04041169

    Accepts either whitespace, ':' or '=' between key and value.
    """
    values = {}

    with path.open() as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue

            m = re.match(
                r"^\s*([A-Za-z0-9_.-]+)\s*(?:=|:)?\s+"
                r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                line,
            )
            if m:
                values[m.group(1)] = float(m.group(2))

    return values


def get_value(mapping: dict, possible_keys, description: str) -> float:
    for key in possible_keys:
        if key in mapping:
            return float(mapping[key])
    raise ValueError(
        f"could not find {description} in {COMPOSITION_NAME}; "
        f"available keys: {sorted(mapping)}"
    )


def density_statistics(df: pd.DataFrame) -> dict:
    """
    Fixed analysis window based on elapsed simulation time:
      first recorded time + 1000 ps  through  first recorded time + 3500 ps.
    """
    df = df.sort_values("step").reset_index(drop=True)

    first_time = float(df["time_ps"].iloc[0])
    last_time = float(df["time_ps"].iloc[-1])

    start = first_time + DISCARD_PS
    end = start + AVERAGE_PS
    tol = 1e-6

    if last_time + tol < end:
        raise ValueError(
            f"insufficient trajectory length: first time={first_time:.3f} ps, "
            f"last time={last_time:.3f} ps; need data through {end:.3f} ps"
        )

    window = df[
        (df["time_ps"] >= start - tol)
        & (df["time_ps"] <= end + tol)
    ].copy()

    if window.empty:
        raise ValueError(
            f"no samples between {start:.3f} and {end:.3f} ps"
        )

    rho = window["density_g_cm3"].to_numpy(dtype=float)

    mean = float(np.mean(rho))
    std = float(np.std(rho, ddof=1)) if len(rho) > 1 else float("nan")

    if len(rho) < N_BLOCKS:
        sem = float("nan")
    else:
        # np.array_split produces 10 contiguous, nearly equal-size blocks.
        blocks = np.array_split(rho, N_BLOCKS)
        block_means = np.array([np.mean(b) for b in blocks], dtype=float)
        sem = float(np.std(block_means, ddof=1) / math.sqrt(N_BLOCKS))

    return {
        "target_density_g_cm3": mean,
        "density_std_g_cm3": std,
        "density_sem_g_cm3_10blocks": sem,
        "n_samples": len(rho),
        "start_ps": start,
        "end_ps": end,
    }


def main():
    print(f"Searching recursively under: {SOURCE_ROOT.resolve()}")

    if not SOURCE_ROOT.is_dir():
        print(f"\nERROR: {SOURCE_ROOT.resolve()} does not exist.")
        print("Run this script from the directory that contains finished_density/")
        return

    # Exact directory structure:
    # ./finished_density/model/system/template_made/water_wt_*
    candidates = []

    for model_dir in SOURCE_ROOT.iterdir():
        if not model_dir.is_dir():
            continue

        for system_name in sorted(VALID_SYSTEMS):
            template_dir = model_dir / system_name / "template_made"
            if not template_dir.is_dir():
                continue

            candidates.extend(
                sorted(
                    p for p in template_dir.glob("water_wt_*")
                    if p.is_dir()
                    and (p / THERMO_NAME).is_file()
                )
            )

    candidates = sorted(set(candidates))

    print(
        f"Found {len(candidates)} water_wt_* folders containing "
        f"{THERMO_NAME}."
    )

    rows = []
    skipped = 0

    for folder in candidates:
        # Only process the DES systems requested.
        try:
            system = system_from_path(folder)
        except ValueError:
            continue

        composition_path = folder / COMPOSITION_NAME
        thermo_path = folder / THERMO_NAME

        if not composition_path.is_file():
            print(f"[skip] {folder}: missing {COMPOSITION_NAME}")
            skipped += 1
            continue

        try:
            model = model_label_from_path(folder)
            thermo = read_clean_thermo(thermo_path)
            stats = density_statistics(thermo)

            comp = read_composition(composition_path)

            x_water = get_value(
                comp,
                (
                    "x_water_correlation",
                    "water_x_correlation",
                    "xwater_correlation",
                ),
                "x_water_correlation",
            )

            experimental_density = get_value(
                comp,
                (
                    "experimental_density_g_cm3",
                    "experimental_density",
                ),
                "experimental density",
            )

        except Exception as exc:
            print(f"[skip] {folder}: {exc}")
            skipped += 1
            continue

        rows.append({
            "model": model,
            "system": system,
            "x_water_correlation": x_water,
            "target_density_g_cm3": stats["target_density_g_cm3"],
            "density_std_g_cm3": stats["density_std_g_cm3"],
            "density_sem_g_cm3_10blocks": stats["density_sem_g_cm3_10blocks"],
            "experimental_density_g_cm3": experimental_density,
        })

        print(
            f"[ok] {model:7s} {system:22s} {folder.name:18s} "
            f"xw={x_water:.6f} "
            f"rho={stats['target_density_g_cm3']:.8f} "
            f"std={stats['density_std_g_cm3']:.8f} "
            f"SEM10={stats['density_sem_g_cm3_10blocks']:.8f}"
        )

    if not rows:
        print("\nNo valid DES systems found.")
        print(f"Skipped {skipped} candidate DES folders.")
        print(
            "The [skip] messages above now give the exact reason for each failure."
        )
        return

    out = pd.DataFrame(rows)
    out = out.sort_values(
        ["model", "system", "x_water_correlation"]
    ).reset_index(drop=True)

    out.to_csv(OUTPUT_CSV, index=False)

    print(f"\nWrote {len(out)} rows to: {OUTPUT_CSV.resolve()}")
    print(f"Skipped {skipped} candidate DES folders.")


if __name__ == "__main__":
    main()
