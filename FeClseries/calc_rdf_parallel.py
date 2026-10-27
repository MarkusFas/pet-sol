import os
import sys
import argparse
import numpy as np
import random
import MDAnalysis as mda
from MDAnalysis.analysis.rdf import InterRDF
from multiprocessing import Pool, cpu_count

# Dizionario ioni supportati
ION_CONFIG = {
    "Li": {"type":  3, "mass":  6.941, "symbol": "Li"},
    "Na": {"type": 11, "mass": 22.990, "symbol": "Na"},
    "K":  {"type": 19, "mass": 39.098, "symbol": "K"},
    "Cs": {"type": 55, "mass": 132.905, "symbol": "Cs"},
    "Cl": {"type": 17, "mass": 35.453, "symbol": "Cl"},
    "F":  {"type":  9, "mass": 18.998, "symbol": "F"},
    "Fr": {"type": 87, "mass": 223.000, "symbol": "Fr"},
    "Rb": {"type": 37, "mass": 85.468, "symbol": "Rb"},
    "I":  {"type": 53, "mass": 126.904, "symbol": "I"},
    "Br": {"type": 35, "mass": 79.904, "symbol": "Br"},
    "Be": {"type":  4, "mass":  9.012, "symbol": "Be"},
    "Mg": {"type": 12, "mass": 24.305, "symbol": "Mg"},
    "Ca": {"type": 20, "mass": 40.078, "symbol": "Ca"},
    "Sr": {"type": 38, "mass": 87.620, "symbol": "Sr"},
    "Ba": {"type": 56, "mass": 137.327, "symbol": "Ba"},
    "Ra": {"type": 88, "mass": 226.025, "symbol": "Ra"},
    "La": {"type": 57, "mass": 138.905, "symbol": "La"},
    "Ce": {"type": 58, "mass": 140.116, "symbol": "Ce"},
    "Pr": {"type": 59, "mass": 140.908, "symbol": "Pr"},
    "Nd": {"type": 60, "mass": 144.242, "symbol": "Nd"},
    "Pm": {"type": 61, "mass": 145.000, "symbol": "Pm"},
    "Sm": {"type": 62, "mass": 150.360, "symbol": "Sm"},
    "Eu": {"type": 63, "mass": 151.964, "symbol": "Eu"},
    "Gd": {"type": 64, "mass": 157.250, "symbol": "Gd"},
    "Tb": {"type": 65, "mass": 158.925, "symbol": "Tb"},
    "Dy": {"type": 66, "mass": 162.500, "symbol": "Dy"},
    "Ho": {"type": 67, "mass": 164.930, "symbol": "Ho"},
    "Er": {"type": 68, "mass": 167.259, "symbol": "Er"},
    "Tm": {"type": 69, "mass": 168.934, "symbol": "Tm"},
    "Yb": {"type": 70, "mass": 173.045, "symbol": "Yb"},
    "Lu": {"type": 71, "mass": 174.967, "symbol": "Lu"},
    # Extra element used for the ion-pair batch example (Fe0/Fe1/... folders)
    "Fe": {"type": 26, "mass": 55.845, "symbol": "Fe"},
}

WATER_CONFIG = {
    "H": {"type": 1,  "mass": 1.008},
    "O": {"type": 8,  "mass": 15.999},
}


def compute_rdf_for_pair(args):
    """
    Funzione chiamata in parallelo per ogni coppia RDF.
    Riceve un dizionario con tutto il necessario, ricarica
    l'universo internamente (ogni processo ha il suo file handle).
    """
    label      = args["label"]
    type_g1    = args["type_g1"]
    type_g2    = args["type_g2"]
    mass_g1    = args["mass_g1"]
    mass_g2    = args["mass_g2"]
    blocks     = args["blocks"]
    rmax       = args["rmax"]
    infile     = args["infile"]
    N_BLOCKS   = args["N_BLOCKS"]
    outdir     = args["outdir"]   # <-- NEW: every output file goes here

    # Ogni processo carica il proprio universo (necessario con multiprocessing)
    u = mda.Universe(infile, infile, topology_format="LAMMPSDUMP", format="LAMMPSDUMP")
    g1 = u.select_atoms(f"type {type_g1}")
    g2 = u.select_atoms(f"type {type_g2}")
    g1.masses = np.full(len(g1), mass_g1)
    g2.masses = np.full(len(g2), mass_g2)

    print(f"[{label}] Inizio calcolo ({N_BLOCKS} blocchi) da {infile} ...")
    block_rdfs = []

    for i, block_frames in enumerate(blocks):
        print(f"  [{label}] Blocco {i+1}/{N_BLOCKS}: {len(block_frames)} frame")
        rdf = InterRDF(g1, g2, nbins=500, range=(0, rmax))
        rdf.run(frames=block_frames, verbose=False)
        block_rdfs.append(rdf.results.rdf)

        block_data = np.column_stack((rdf.results.bins, rdf.results.rdf))
        block_path = os.path.join(outdir, f"{label}_block{i}.csv")
        np.savetxt(block_path, block_data, delimiter=",",
                   header="r, g(r)", comments="")

    # Media e deviazione standard tra i blocchi
    block_rdfs = np.array(block_rdfs)
    r      = rdf.results.bins
    g_mean = np.mean(block_rdfs, axis=0)
    g_std  = np.std(block_rdfs,  axis=0, ddof=1)

    rdf_data = np.column_stack((r, g_mean, g_std))
    outfile  = os.path.join(outdir, f"{label}.csv")
    np.savetxt(outfile, rdf_data, delimiter=",",
               header="r, g(r), g_std", comments="")
    print(f"  [{label}] -> Salvato: {outfile}")


def build_rdf_script(ion_name: str, infile: str = "positions.lammpstrj",
                      Tstart: int = 0, outdir: str = None):
    """
    outdir: where every output file (system_info.txt, <label>.csv,
    <label>_block<i>.csv) is written. Defaults to the directory that
    contains `infile`, so results always sit next to the trajectory they
    came from -- this is what stops runs for different
    folders/systems from overwriting each other when the script is
    called in a loop (see run_rdf_batch below).
    """
    if ion_name not in ION_CONFIG:
        print(f"Ione '{ion_name}' non supportato. Disponibili: {list(ION_CONFIG.keys())}")
        sys.exit(1)

    if outdir is None:
        outdir = os.path.dirname(os.path.abspath(infile)) or "."
    os.makedirs(outdir, exist_ok=True)

    ion = ION_CONFIG[ion_name]
    sym = ion["symbol"]

    # Carica universo solo per setup iniziale
    u = mda.Universe(infile, infile, topology_format="LAMMPSDUMP", format="LAMMPSDUMP")

    hydrogen  = u.select_atoms(f"type {WATER_CONFIG['H']['type']}")
    oxygen    = u.select_atoms(f"type {WATER_CONFIG['O']['type']}")
    ion_atoms = u.select_atoms(f"type {ion['type']}")

    if len(ion_atoms) == 0:
        print(f"Nessun atomo trovato per lo ione {ion_name} (type {ion['type']}) in {infile}. "
              f"Controlla il file di traiettoria.")
        sys.exit(1)

    print(f"[{outdir}] Atomi trovati -> H: {len(hydrogen)}, O: {len(oxygen)}, {ion_name}: {len(ion_atoms)}")

    rmax = u.dimensions[:3].min() / 2

    # Salva info sistema
    u.trajectory[0]
    volume = u.trajectory.ts.volume
    info = {
        "volume_A3":   volume,
        "N_H":         len(hydrogen),
        "N_O":         len(oxygen),
        f"N_{sym}":    len(ion_atoms),
        "rho_O":       len(oxygen)    / volume,
        "rho_H":       len(hydrogen)  / volume,
        f"rho_{sym}":  len(ion_atoms) / volume,
    }
    info_path = os.path.join(outdir, "system_info.txt")
    with open(info_path, "w") as f:
        for key, val in info.items():
            f.write(f"{key} = {val}\n")
    print(f"  -> Salvato: {info_path}  (V={volume:.2f} A^3)")

    # Shuffle dei frame (fatto una volta sola, condiviso tra tutte le coppie)
    N_BLOCKS = 10
    num_frames = len(u.trajectory)
    frame_indices = list(range(Tstart, num_frames))
    random.shuffle(frame_indices)
    block_size = len(frame_indices) // N_BLOCKS
    blocks = [frame_indices[i * block_size:(i + 1) * block_size] for i in range(N_BLOCKS)]

    # Definisci le coppie come dizionari serializzabili (no oggetti MDAnalysis!)
    # multiprocessing non può passare oggetti MDAnalysis tra processi,
    # quindi passiamo solo i tipi e le masse, e ricarichiamo dentro la funzione.
    pair_args = [
        {"label": "HH",       "type_g1": WATER_CONFIG["H"]["type"], "mass_g1": WATER_CONFIG["H"]["mass"],
                               "type_g2": WATER_CONFIG["H"]["type"], "mass_g2": WATER_CONFIG["H"]["mass"]},
        {"label": "OH",       "type_g1": WATER_CONFIG["O"]["type"], "mass_g1": WATER_CONFIG["O"]["mass"],
                               "type_g2": WATER_CONFIG["H"]["type"], "mass_g2": WATER_CONFIG["H"]["mass"]},
        {"label": "OO",       "type_g1": WATER_CONFIG["O"]["type"], "mass_g1": WATER_CONFIG["O"]["mass"],
                               "type_g2": WATER_CONFIG["O"]["type"], "mass_g2": WATER_CONFIG["O"]["mass"]},
        {"label": f"{sym}H",  "type_g1": ion["type"],               "mass_g1": ion["mass"],
                               "type_g2": WATER_CONFIG["H"]["type"], "mass_g2": WATER_CONFIG["H"]["mass"]},
        {"label": f"{sym}O",  "type_g1": ion["type"],               "mass_g1": ion["mass"],
                               "type_g2": WATER_CONFIG["O"]["type"], "mass_g2": WATER_CONFIG["O"]["mass"]},
        {"label": f"{sym}Cl",  "type_g1": ion["type"],               "mass_g1": ion["mass"],
                               "type_g2": ION_CONFIG["Cl"]["type"], "mass_g2": ION_CONFIG["Cl"]["mass"]},
    ]

    # Aggiungi i parametri comuni a ogni dizionario
    for p in pair_args:
        p["blocks"]   = blocks
        p["rmax"]     = rmax
        p["infile"]   = infile
        p["N_BLOCKS"] = N_BLOCKS
        p["outdir"]   = outdir

    # Lancia i 5 calcoli in parallelo (uno per coppia)
    n_workers = min(len(pair_args), cpu_count() - 1) or 1
    print(f"\nAvvio calcolo parallelo su {n_workers} processi per {len(pair_args)} coppie RDF "
          f"(output -> {outdir}) ...\n")

    with Pool(processes=n_workers) as pool:
        pool.map(compute_rdf_for_pair, pair_args)

    print(f"\nFatto! ({outdir})")


def run_rdf_batch(folders, ion_name, base=".",
                   traj_name="positions.lammpstrj", Tstart: int = 0,
                   outdir_root=None):
    """
    Loop build_rdf_script over several top-level folders that each hold one
    trajectory for the same ion/element, e.g.:

        base/FeCl0/Fe/positions_nvt.lammpstrj
        base/FeCl1/Fe/positions_nvt.lammpstrj
        base/FeCl2/Fe/positions_nvt.lammpstrj
        base/FeCl3/Fe/positions_nvt.lammpstrj
        base/FeCl4/Fe/positions_nvt.lammpstrj

    -> run_rdf_batch(["FeCl0", ..., "FeCl4"], "Fe", base=base,
                     traj_name="positions_nvt.lammpstrj")

    Two separate names are in play here and it's easy to conflate them:
      - `ion_name` ("Fe") is the element actually analyzed -- it drives the
        ION_CONFIG lookup (atom type/mass) and therefore the CSV labels
        (FeO.csv, FeH.csv, ...). It is the SAME for every folder.
      - `folders` (["FeCl0", ..., "FeCl4"]) are just directory names --
        whatever distinguishes your five systems (here, the number of Cl-
        bound to Fe). They have nothing to do with ION_CONFIG.

    traj_subdir: the subfolder inside each top-level folder that holds the
    trajectory. Defaults to "AUTO", which resolves to `ion_name` (i.e. "Fe")
    since that's the common layout (<folder>/<ion_symbol>/<traj_name>).
    Pass "" explicitly if the trajectory sits directly in <folder>/ with no
    nested subfolder.

    outdir_root: if given, results for each folder are written to
    <outdir_root>/<folder>/<ion_name>/ instead of being colocated with the
    raw trajectory -- i.e. it reproduces the old
    "results/modelname/ion/*.csv" tree, with modelname=<folder> (e.g.
    "FeCl2") and ion=<ion_name> (e.g. "Fe"), decoupled from wherever the
    simulation data actually lives. If omitted (default), outputs are
    written next to the trajectory, as build_rdf_script does by default.
    """
    for folder in folders:
        folder_path = os.path.join(base, folder)
        traj_dir = folder_path
        infile = os.path.join(traj_dir, traj_name)
        if not os.path.isfile(infile):
            print(f"[WARN] {infile} not found, skipping {folder}")
            continue

        if outdir_root is not None:
            outdir = os.path.join(outdir_root, folder, ion_name)
        else:
            outdir = traj_dir

        print(f"\n=== {folder} ({infile}) -> {outdir} ===")
        build_rdf_script(ion_name, infile=infile, Tstart=Tstart, outdir=outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calcola RDF per acqua + ione (parallelo)")
    parser.add_argument("ion", nargs="?", help=f"Nome ione: {list(ION_CONFIG.keys())}")
    parser.add_argument("--file", default="positions.lammpstrj", help="File traiettoria")
    parser.add_argument("--start", type=int, default=0,          help="Frame di partenza")
    parser.add_argument("--outdir", default=None,
                         help="Dove scrivere gli output (default: stessa cartella di --file)")

    # Batch mode: loop over several top-level folders for the same ion/element.
    parser.add_argument("--folders", nargs="*", default=None,
                         help="Batch mode: top-level folder names to loop over, e.g. "
                              "FeCl0 FeCl1 FeCl2 FeCl3 FeCl4. These are just directory "
                              "names (whatever distinguishes your systems) -- the "
                              "positional 'ion' argument (e.g. 'Fe') is still what's "
                              "looked up in ION_CONFIG and used in the CSV labels for "
                              "every one of them. Each folder's trajectory is looked up "
                              "at <base>/<folder>/<traj-name>.")
    parser.add_argument("--base", default=".",
                         help="Base directory the --folders live under (batch mode). Default: '.'")
    parser.add_argument("--traj-name", default="positions.lammpstrj",
                         help="Trajectory filename inside each folder (batch mode). "
                              "Default: positions.lammpstrj")
    parser.add_argument("--outdir-root", default=None,
                         help="Batch mode only: write results to "
                              "<outdir-root>/<folder>/<ion>/ instead of colocating them "
                              "with the raw trajectory -- reproduces the old "
                              "results/modelname/ion/*.csv tree, decoupled from where the "
                              "simulation data lives.")
    args = parser.parse_args()

    if not args.ion:
        parser.error("the 'ion' argument is required")

    if args.folders:
        run_rdf_batch(args.folders, args.ion, base=args.base,
                      traj_name=args.traj_name,
                      Tstart=args.start, outdir_root=args.outdir_root)
    else:
        build_rdf_script(args.ion, infile=args.file, Tstart=args.start, outdir=args.outdir)
