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

    # Ogni processo carica il proprio universo (necessario con multiprocessing)
    u = mda.Universe(infile, infile, topology_format="LAMMPSDUMP", format="LAMMPSDUMP")
    g1 = u.select_atoms(f"type {type_g1}")
    g2 = u.select_atoms(f"type {type_g2}")
    g1.masses = np.full(len(g1), mass_g1)
    g2.masses = np.full(len(g2), mass_g2)

    print(f"[{label}] Inizio calcolo ({N_BLOCKS} blocchi) ...")
    block_rdfs = []

    for i, block_frames in enumerate(blocks):
        print(f"  [{label}] Blocco {i+1}/{N_BLOCKS}: {len(block_frames)} frame")
        rdf = InterRDF(g1, g2, nbins=200, range=(0, rmax))
        rdf.run(frames=block_frames, verbose=False)
        block_rdfs.append(rdf.results.rdf)

        block_data = np.column_stack((rdf.results.bins, rdf.results.rdf))
        np.savetxt(f"{label}_block{i}.csv", block_data, delimiter=",",
                   header="r, g(r)", comments="")

    # Media e deviazione standard tra i blocchi
    block_rdfs = np.array(block_rdfs)
    r      = rdf.results.bins
    g_mean = np.mean(block_rdfs, axis=0)
    g_std  = np.std(block_rdfs,  axis=0, ddof=1)

    rdf_data = np.column_stack((r, g_mean, g_std))
    outfile  = f"{label}.csv"
    np.savetxt(outfile, rdf_data, delimiter=",",
               header="r, g(r), g_std", comments="")
    print(f"  [{label}] -> Salvato: {outfile}")


def build_rdf_script(ion_name: str, infile: str = "positions.lammpstrj", Tstart: int = 0):
    if ion_name not in ION_CONFIG:
        print(f"Ione '{ion_name}' non supportato. Disponibili: {list(ION_CONFIG.keys())}")
        sys.exit(1)

    ion = ION_CONFIG[ion_name]
    sym = ion["symbol"]

    # Carica universo solo per setup iniziale
    u = mda.Universe(infile, infile, topology_format="LAMMPSDUMP", format="LAMMPSDUMP")

    hydrogen  = u.select_atoms(f"type {WATER_CONFIG['H']['type']}")
    oxygen    = u.select_atoms(f"type {WATER_CONFIG['O']['type']}")
    ion_atoms = u.select_atoms(f"type {ion['type']}")

    if len(ion_atoms) == 0:
        print(f"Nessun atomo trovato per lo ione {ion_name} (type {ion['type']}). "
              f"Controlla il file di traiettoria.")
        sys.exit(1)

    print(f"Atomi trovati -> H: {len(hydrogen)}, O: {len(oxygen)}, {ion_name}: {len(ion_atoms)}")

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
    with open("system_info.txt", "w") as f:
        for key, val in info.items():
            f.write(f"{key} = {val}\n")
    print(f"  -> Salvato: system_info.txt  (V={volume:.2f} A^3)")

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
    ]

    # Aggiungi i parametri comuni a ogni dizionario
    for p in pair_args:
        p["blocks"]   = blocks
        p["rmax"]     = rmax
        p["infile"]   = infile
        p["N_BLOCKS"] = N_BLOCKS

    # Lancia i 5 calcoli in parallelo (uno per coppia)
    n_workers = min(len(pair_args), cpu_count() - 1)
    print(f"\nAvvio calcolo parallelo su {n_workers} processi per {len(pair_args)} coppie RDF ...\n")

    with Pool(processes=n_workers) as pool:
        pool.map(compute_rdf_for_pair, pair_args)

    print("\nFatto!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calcola RDF per acqua + ione (parallelo)")
    parser.add_argument("ion",    help=f"Nome ione: {list(ION_CONFIG.keys())}")
    parser.add_argument("--file", default="positions.lammpstrj", help="File traiettoria")
    parser.add_argument("--start", type=int, default=0,          help="Frame di partenza")
    args = parser.parse_args()

    build_rdf_script(args.ion, infile=args.file, Tstart=args.start)
