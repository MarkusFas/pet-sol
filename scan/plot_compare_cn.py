import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Path dei due modelli 
BASE_DIR = "/scratch/verni/pet-mad-1.5-s_40nn/PET-MAD-1.5-S-40nn"
COMPARE_DIR3 = "/scratch/verni/high-frequencydump-ions"
COMPARE_DIR = "/scratch/verni/pet-sol/transfer"
COMPARE_DIR2  = "/scratch/verni/pet-sol-d3/transfer"

# Etichette nella legenda
BASE_LABEL    = "PET-MAD-1.5-S-40nn"
COMPARE_LABEL = "PET-SOL-S"
COMPARE_LABEL2  = "PET-SOL-S-D3" 
COMPARE_LABEL3 = "PET-MAD-1.5-S-24nn"

# Ioni per cui fare il confronto 
COMPARE_IONS = {"Li", "Na", "K", "Cs", "Cl", "F", "Fr", "Rb", "I", "Br"}
#COMPARE_IONS = {'Be', 'Mg', 'Ca', 'Sr', 'Ba', 'Ra', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu'}

# Dimensioni plot stile ACS single column
FSIZE = np.array([3.25, 2.20935])

PALETTE = [
    "#EE7733", "#0077BB", "#009988", "#EE3377",
    "#CC3311", "#33BBEE", "#BBBBBB", "#000000",
]


def load_csv(folder: str, label: str) -> np.ndarray | None:
    """Carica un file CSV, ritorna None se non esiste."""
    path = os.path.join(folder, f"{label}.csv")
    if not os.path.isfile(path):
        print(f"  [SKIP] {path} non trovato.")
        return None
    return np.loadtxt(path, delimiter=",", skiprows=1)


def load_system_info(folder: str) -> dict | None:
    """Legge system_info.txt e ritorna un dizionario con i valori."""
    path = os.path.join(folder, "system_info.txt")
    if not os.path.isfile(path):
        print(f"  [WARN] system_info.txt non trovato in {folder}.")
        return None
    info = {}
    with open(path) as f:
        for line in f:
            key, _, val = line.partition("=")
            info[key.strip()] = float(val.strip())
    return info


def coordination_number(r: np.ndarray, g: np.ndarray, rho: float) -> np.ndarray:
    """
    Calcola il coordination number N(r) integrando la RDF.
    N(r) = 4pi * rho * integral_0^r g(r') r'^2 dr'
    """
    dr = r[1] - r[0]
    integrand = g * r**2 * dr
    return 4 * np.pi * rho * np.cumsum(integrand)


def plot_compare_cn(ion: str, datasets: list, second: str,
                    outfolder: str, save: bool = True) -> None:
    """
    Plotta il coordination number per uno ione confrontando due modelli.

    Parameters
    ----------
    ion      : nome dello ione, es. "Na"
    datasets : lista di dict {"folder": str, "label": str}
    second   : secondo elemento, "O" o "H"
    outfolder: cartella dove salvare il plot
    save     : se True salva png e pdf
    """
    pair = f"{ion}{second}"

    fig, ax = plt.subplots(figsize=(1.3 * FSIZE[0], 1.3 * FSIZE[1]), dpi=200)
    plotted = False

    for i, ds in enumerate(datasets):
        data = load_csv(ds["folder"], pair)
        if data is None:
            continue

        info = load_system_info(ds["folder"])
        if info is None:
            print(f"  [SKIP] system_info.txt mancante per {ds['label']}")
            continue

        rho_key = f"rho_{second}"
        if rho_key not in info:
            print(f"  [SKIP] Chiave '{rho_key}' non trovata in system_info.txt di {ds['label']}")
            continue

        r      = data[:, 0]
        g_mean = data[:, 1]
        rho    = info[rho_key]
        N      = coordination_number(r, g_mean, rho)

        ax.plot(r, N, color=PALETTE[i], lw=1.2, label=ds["label"])
        plotted = True

    if not plotted:
        print(f"  [SKIP] Nessun dato disponibile per {ion}, salto il plot.")
        plt.close(fig)
        return

    ax.set_xlabel(r"$r\,(\mathrm{Å})$")
    ax.set_ylabel(rf"$N_{{\mathrm{{{ion}{second}}}}}(r)$")
    ax.set_title(ion)
    ax.set_ylim(0, 10)
    ax.set_xlim(1, 6)
    ax.minorticks_on()
    ax.legend(fontsize=6, loc="upper left", frameon=False)

    fig.tight_layout()

    if save:
        os.makedirs(outfolder, exist_ok=True)
        for ext in ["png", "pdf"]:
            outpath = os.path.join(outfolder, f"cn_compare_{ion}{second}.{ext}")
            fig.savefig(outpath, bbox_inches="tight", dpi=200, transparent=False)
            print(f"  -> Salvato: {outpath}")

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Confronta coordination number di due modelli."
    )
    parser.add_argument(
        "--base", default=None,
        help=f"Cartella base del primo modello (default: {BASE_DIR})"
    )
    parser.add_argument(
        "--compare", default=None,
        help=f"Cartella base del secondo modello (default: {COMPARE_DIR})"
    )
    parser.add_argument(
        "--compare2", default=None,
        help="Terza cartella(default: {COMPARE_DIR2})"
    )
    parser.add_argument(
        "--compare3", default=None,
        help="quarta cartella(default: {COMPARE_DIR3})"
    )
    parser.add_argument(
        "--label", default=None,
        help=f"Etichetta primo modello (default: {BASE_LABEL})"
    )
    parser.add_argument(
        "--compare-label", default=None,
        help=f"Etichetta secondo modello (default: {COMPARE_LABEL})"
    )
    parser.add_argument(
        "--compare-label2", default=None,
        help="Etichetta terzo modello (default: 'model 3')"
    )
    parser.add_argument(
        "--compare-label3", default=None,
        help="Etichetta quarto modello (default: 'model 4')"
    )
    parser.add_argument(
        "--second", default="O", choices=["O", "H"],
        help="Secondo elemento: O o H (default: O)"
    )
    parser.add_argument(
        "--ions", nargs="*", default=None,
        help=f"Ioni da confrontare (default: {sorted(COMPARE_IONS)})"
    )
    parser.add_argument(
        "--outdir", default=None,
        help="Cartella dove salvare i plot (default: cartella dell'ione nel primo modello)"
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="Mostra i plot senza salvarli"
    )
    args = parser.parse_args()

    base_dir    = os.path.abspath(args.base or BASE_DIR)
    compare_dir = os.path.abspath(args.compare or COMPARE_DIR)
    compare_dir2  = os.path.abspath(args.compare2 or COMPARE_DIR2)
    compare_dir3  = os.path.abspath(args.compare3 or COMPARE_DIR3)

    ions          = set(args.ions) if args.ions else COMPARE_IONS
    
    label         = args.label         or BASE_LABEL
    compare_label = args.compare_label or COMPARE_LABEL
    compare_label2 = args.compare_label2 or COMPARE_LABEL2
    compare_label3 = args.compare_label3 or COMPARE_LABEL3
    print(f"Confronto CN: '{label}' vs '{compare_label}'")
    print(f"Secondo elemento: {args.second}")
    print(f"Ioni: {sorted(ions)}\n")

    for ion in sorted(ions):
        folder1 = os.path.join(base_dir,    ion)
        folder2 = os.path.join(compare_dir, ion)

        if not os.path.isdir(folder1):
            print(f"[SKIP] {ion}: cartella non trovata in --base ({folder1})")
            continue
        if not os.path.isdir(folder2):
            print(f"[SKIP] {ion}: cartella non trovata in --compare ({folder2})")
            continue

        print(f"Plot CN confronto per {ion} ...")

        datasets = [
            {"folder": folder1, "label": label},
            {"folder": folder2, "label": compare_label},
            {"folder": os.path.join(compare_dir2, ion), "label": compare_label2},
            {"folder": os.path.join(compare_dir3, ion), "label": compare_label3},
        ]        
        outfolder = args.outdir if args.outdir else folder1
        plot_compare_cn(ion, datasets, args.second, outfolder, save=not args.no_save)

    print("\nFatto!")
