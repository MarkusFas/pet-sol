#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import iread
from tqdm import tqdm


# ---------------------------------------------------------------------------
# User settings
# ---------------------------------------------------------------------------

ROOT = Path(".")

TRAJECTORY_NAME = "npt_production_clean_box.xyz"
OUTPUT_NAME = "solute_solvent_com_distances.npz"

# Analyze frames [START_FRAME, STOP_FRAME) using every STRIDE-th frame.
START_FRAME = 0
STOP_FRAME: int | None = None
STRIDE = 1

BIN_WIDTH_A = 0.05

# Set to a number such as 12.0 to force the same histogram range for every
# system. Set to None to use the largest observed distance independently
# for each system.
R_MAX_A: float | None = None

# Overwrite an existing NPZ file.
OVERWRITE = False


SOLUTES = [
    "methanol",
]

SOLVENTS = [
    "ethoxyethane",
]


# Number of atoms in one molecule. These values include hydrogen atoms.
MOLECULE_NATOMS = {
    "1,3-dioxolan-2-one": 10,       # C3H4O3
    "N,N-dimethylformamide": 12,    # C3H7NO
    "acetic-acid": 8,               # C2H4O2
    "azane": 4,                     # NH3
    "benzene": 12,                  # C6H6
    "chloroform": 5,                # CHCl3
    "ethanol": 9,                   # C2H6O
    "ethoxyethane": 15,             # C4H10O
    "ethyl-methyl-carbonate": 15,   # C4H8O3
    "hexane": 20,
    "methanol": 6,                  # CH4O
    "methylsulfinylmethane": 10,    # C2H6OS (DMSO)
    "oxidane": 3,                   # H2O
    "oxidane_nond3": 3,             # H2O, alternative model
    "oxolane": 13,                  # C4H8O
    "propan-2-ol": 12,              # C3H8O
    "tetrachloromethane": 5,        # CCl4
    "toluene": 15,                  # C7H8
}


@dataclass(frozen=True)
class System:
    solute: str
    solvent: str
    folder: Path
    trajectory: Path
    output: Path


def minimum_image(
    displacement_vectors: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> np.ndarray:
    """
    Apply the minimum-image convention to Cartesian displacement vectors.

    This implementation supports orthorhombic and triclinic cells.

    ASE stores cell vectors as rows, such that:

        Cartesian = fractional @ cell
    """
    inverse_cell = np.linalg.inv(cell)

    fractional = displacement_vectors @ inverse_cell

    for dimension in range(3):
        if pbc[dimension]:
            fractional[..., dimension] -= np.round(
                fractional[..., dimension]
            )

    return fractional @ cell


def molecular_com(
    positions: np.ndarray,
    masses: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> np.ndarray:
    """
    Calculate the center of mass of one molecule.

    The molecule is first reconstructed relative to its first atom. This
    prevents an incorrect COM when a molecule crosses a periodic boundary.
    """
    reference_position = positions[0]

    relative_positions = positions - reference_position
    relative_positions = minimum_image(
        relative_positions,
        cell=cell,
        pbc=pbc,
    )

    unwrapped_positions = reference_position + relative_positions

    return np.average(
        unwrapped_positions,
        axis=0,
        weights=masses,
    )


def calculate_frame_distances(
    atoms: Atoms,
    solute_natoms: int,
    solvent_natoms: int,
) -> np.ndarray:
    """
    Compute distances from the solute COM to every solvent-molecule COM.
    """
    positions = np.asarray(atoms.get_positions(), dtype=np.float64)
    masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    pbc = np.asarray(atoms.pbc, dtype=bool)

    if abs(np.linalg.det(cell)) < 1.0e-12:
        raise ValueError(
            "Trajectory frame does not contain a valid simulation cell."
        )

    if not np.any(pbc):
        # Some extended XYZ writers include Lattice but omit pbc.
        # For a bulk liquid trajectory, assume periodicity in all directions.
        pbc = np.array([True, True, True], dtype=bool)

    total_natoms = len(atoms)
    solvent_total_natoms = total_natoms - solute_natoms

    if solvent_total_natoms <= 0:
        raise ValueError(
            f"Frame contains {total_natoms} atoms, but the solute was "
            f"specified as containing {solute_natoms} atoms."
        )

    if solvent_total_natoms % solvent_natoms != 0:
        raise ValueError(
            f"After removing {solute_natoms} solute atoms, "
            f"{solvent_total_natoms} atoms remain. This is not divisible "
            f"by {solvent_natoms} atoms per solvent molecule."
        )

    n_solvent_molecules = solvent_total_natoms // solvent_natoms

    solute_com = molecular_com(
        positions=positions[:solute_natoms],
        masses=masses[:solute_natoms],
        cell=cell,
        pbc=pbc,
    )

    solvent_positions = positions[solute_natoms:].reshape(
        n_solvent_molecules,
        solvent_natoms,
        3,
    )

    solvent_masses = masses[solute_natoms:].reshape(
        n_solvent_molecules,
        solvent_natoms,
    )

    # Reconstruct every solvent molecule relative to its first atom.
    reference_positions = solvent_positions[:, :1, :]

    relative_positions = solvent_positions - reference_positions
    relative_positions = minimum_image(
        relative_positions,
        cell=cell,
        pbc=pbc,
    )

    unwrapped_solvent_positions = reference_positions + relative_positions

    solvent_coms = np.sum(
        unwrapped_solvent_positions * solvent_masses[:, :, None],
        axis=1,
    ) / np.sum(solvent_masses, axis=1)[:, None]

    solute_to_solvent_vectors = solvent_coms - solute_com

    solute_to_solvent_vectors = minimum_image(
        solute_to_solvent_vectors,
        cell=cell,
        pbc=pbc,
    )

    return np.linalg.norm(solute_to_solvent_vectors, axis=1)


def discover_systems() -> tuple[list[System], list[Path]]:
    """
    Find all expected trajectories.

    Returns
    -------
    systems
        Systems for which the expected trajectory exists.
    missing
        Expected trajectory paths that do not exist.
    """
    systems: list[System] = []
    missing: list[Path] = []

    for solvent in SOLVENTS:
        for solute in SOLUTES:
            # There is normally no one-solute-in-identical-solvent system.
            # oxidane in oxidane_nond3 is retained because the model differs.
            if solute == solvent:
                continue

            system_folder = ROOT / solvent / f"{solute}_in_{solvent}"
            trajectory = system_folder / TRAJECTORY_NAME
            output = system_folder / OUTPUT_NAME

            if trajectory.is_file():
                systems.append(
                    System(
                        solute=solute,
                        solvent=solvent,
                        folder=system_folder,
                        trajectory=trajectory,
                        output=output,
                    )
                )
            else:
                missing.append(trajectory)

    return systems, missing


def count_xyz_frames(path: Path) -> int:
    """
    Count frames in an XYZ trajectory without parsing all coordinates.

    Each XYZ frame starts with a line containing the number of atoms,
    followed by one comment line and then that many atom lines.
    """
    frame_count = 0

    with path.open("r", encoding="utf-8") as handle:
        while True:
            atom_count_line = handle.readline()

            if not atom_count_line:
                break

            atom_count_line = atom_count_line.strip()

            if not atom_count_line:
                continue

            try:
                natoms = int(atom_count_line)
            except ValueError as error:
                raise ValueError(
                    f"Invalid XYZ atom-count line in {path}: "
                    f"{atom_count_line!r}"
                ) from error

            comment_line = handle.readline()

            if not comment_line:
                raise ValueError(
                    f"Unexpected end of file after atom count in {path}."
                )

            for _ in range(natoms):
                if not handle.readline():
                    raise ValueError(
                        f"Unexpected end of file inside frame "
                        f"{frame_count} of {path}."
                    )

            frame_count += 1

    return frame_count


def selected_frame_count(total_frames: int) -> int:
    """
    Determine how many frames will be selected by START/STOP/STRIDE.
    """
    effective_stop = total_frames if STOP_FRAME is None else min(
        STOP_FRAME,
        total_frames,
    )

    if effective_stop <= START_FRAME:
        return 0

    return len(range(START_FRAME, effective_stop, STRIDE))


def process_system(system: System) -> dict[str, object]:
    """
    Process one solute-solvent trajectory and save its NPZ file.
    """
    if system.output.exists() and not OVERWRITE:
        return {
            "status": "exists",
            "system": system,
            "message": f"Output already exists: {system.output}",
        }

    solute_natoms = MOLECULE_NATOMS[system.solute]
    solvent_natoms = MOLECULE_NATOMS[system.solvent]

    total_frames = count_xyz_frames(system.trajectory)
    n_selected = selected_frame_count(total_frames)

    if n_selected == 0:
        return {
            "status": "error",
            "system": system,
            "message": "No frames were selected.",
        }

    frame_distances: list[np.ndarray] = []
    frame_indices: list[int] = []

    expected_n_solvent: int | None = None

    frame_iterator = iread(
        system.trajectory,
        index=":",
        format="extxyz",
    )

    description = f"{system.solute} in {system.solvent}"

    with tqdm(
        total=n_selected,
        desc=description,
        unit="frame",
        leave=False,
        dynamic_ncols=True,
    ) as frame_progress:
        for frame_index, atoms in enumerate(frame_iterator):
            if frame_index < START_FRAME:
                continue

            if STOP_FRAME is not None and frame_index >= STOP_FRAME:
                break

            if (frame_index - START_FRAME) % STRIDE != 0:
                continue

            distances = calculate_frame_distances(
                atoms=atoms,
                solute_natoms=solute_natoms,
                solvent_natoms=solvent_natoms,
            )

            if expected_n_solvent is None:
                expected_n_solvent = len(distances)

            elif len(distances) != expected_n_solvent:
                raise ValueError(
                    f"Frame {frame_index} contains {len(distances)} "
                    f"solvent molecules, whereas the first selected frame "
                    f"contained {expected_n_solvent}."
                )

            frame_distances.append(distances)
            frame_indices.append(frame_index)

            frame_progress.update(1)

    distances_array = np.stack(frame_distances, axis=0)
    frame_indices_array = np.asarray(frame_indices, dtype=np.int64)

    flattened_distances = distances_array.ravel()

    if R_MAX_A is None:
        r_max = float(flattened_distances.max())
    else:
        r_max = float(R_MAX_A)

    # ceil ensures the final edge is at or slightly above r_max.
    n_bins = int(np.ceil(r_max / BIN_WIDTH_A))

    bin_edges = np.linspace(
        0.0,
        n_bins * BIN_WIDTH_A,
        n_bins + 1,
    )

    counts, bin_edges = np.histogram(
        flattened_distances,
        bins=bin_edges,
    )

    bin_widths = np.diff(bin_edges)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    number_in_histogram = int(counts.sum())

    if number_in_histogram == 0:
        raise RuntimeError(
            "No distances fell inside the histogram range."
        )

    probability_mass = counts / number_in_histogram
    probability_density = probability_mass / bin_widths

    np.savez_compressed(
        system.output,

        # Main analysis arrays
        distances_A=distances_array,
        frame_indices=frame_indices_array,
        bin_edges_A=bin_edges,
        bin_centers_A=bin_centers,
        counts=counts,
        probability_mass=probability_mass,
        probability_density_per_A=probability_density,

        # String metadata
        solute=np.asarray(system.solute),
        solvent=np.asarray(system.solvent),
        trajectory=np.asarray(str(system.trajectory)),

        # Integer metadata
        solute_natoms=np.asarray(solute_natoms),
        solvent_natoms=np.asarray(solvent_natoms),
        n_solvent_molecules=np.asarray(distances_array.shape[1]),
        n_frames_analyzed=np.asarray(distances_array.shape[0]),
        start_frame=np.asarray(START_FRAME),
        stop_frame=np.asarray(
            -1 if STOP_FRAME is None else STOP_FRAME
        ),
        stride=np.asarray(STRIDE),

        # Floating-point metadata
        bin_width_A=np.asarray(BIN_WIDTH_A),
        r_max_A=np.asarray(r_max),
        mean_distance_A=np.asarray(flattened_distances.mean()),
        standard_deviation_A=np.asarray(
            flattened_distances.std(ddof=1)
        ),
    )

    return {
        "status": "done",
        "system": system,
        "message": (
            f"{distances_array.shape[0]} frames, "
            f"{distances_array.shape[1]} solvent molecules"
        ),
    }


def main() -> None:
    if STRIDE <= 0:
        raise ValueError("STRIDE must be greater than zero.")

    if BIN_WIDTH_A <= 0:
        raise ValueError("BIN_WIDTH_A must be greater than zero.")

    systems, missing = discover_systems()

    print(f"Root directory: {ROOT.resolve()}")
    print(f"Found {len(systems)} trajectories")
    print(f"Missing {len(missing)} expected trajectories")
    print()

    if not systems:
        raise RuntimeError(
            f"No files named {TRAJECTORY_NAME!r} were found under "
            f"{ROOT.resolve()}."
        )

    results: list[dict[str, object]] = []

    system_progress = tqdm(
        systems,
        desc="All systems",
        unit="system",
        dynamic_ncols=True,
    )

    for system in system_progress:
        system_progress.set_postfix_str(
            f"{system.solute} in {system.solvent}"
        )

        try:
            result = process_system(system)

        except Exception as error:
            result = {
                "status": "error",
                "system": system,
                "message": str(error),
            }

        results.append(result)

        if result["status"] == "error":
            tqdm.write(
                f"[error] {system.folder}: {result['message']}"
            )

    completed = [
        result for result in results
        if result["status"] == "done"
    ]
    existing = [
        result for result in results
        if result["status"] == "exists"
    ]
    errors = [
        result for result in results
        if result["status"] == "error"
    ]

    print()
    print("Summary")
    print("-------")
    print(f"Completed:        {len(completed)}")
    print(f"Already existed: {len(existing)}")
    print(f"Errors:           {len(errors)}")
    print(f"Missing inputs:   {len(missing)}")

    if completed:
        print()
        print("Created files:")

        for result in completed:
            system = result["system"]
            assert isinstance(system, System)

            print(
                f"  {system.output} "
                f"({result['message']})"
            )

    if errors:
        print()
        print("Failed systems:")

        for result in errors:
            system = result["system"]
            assert isinstance(system, System)

            print(
                f"  {system.folder}: {result['message']}"
            )


if __name__ == "__main__":
    main()
