import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Path dei modelli 
BASE_DIR = "./PET-SOL-S-nostress"
#BASE_DIR= "/scratch/verni/high-frequencydump-ions"
#COMPARE_DIR3 = "/scratch/verni/high-frequencydump-ions"
COMPARE_DIR = "./PET-SOL-S-D3-nostress"

# Etichette nella legenda 
BASE_LABEL    = "PET-SOL-S"
COMPARE_LABEL = "PET-SOL-S-D3"
#COMPARE_LABEL2  = "PET-SOL-S-D3" 
#COMPARE_LABEL3 = "PET-MAD-1.5-S-24nn"
# Ioni per cui fare il confronto 
#COMPARE_IONS = {"Li", "Na", "K", "Cs", "Cl", "F", "Fr", "Rb", "I", "Br"}
COMPARE_IONS = {"Li", "Na", "K", 'Cs', 'Be', 'Mg', 'Ca', 'Sr', 'Ba', 'Ra', 'La', 'Ce',
                'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er',
                'Tm', 'Yb', 'Lu', 'F', 'Cl', 'Br'}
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


def plot_compare(ion: str, datasets: list, pairs: list,
                 outfolder: str, save: bool = True) -> None:
    """
    Plotta le RDF per uno ione confrontando due modelli.
    Un pannello per ogni coppia (es. NaO sopra, NaH sotto).
    Due linee per pannello, una per modello.

    Parameters
    ----------
    ion      : nome dello ione, es. "Na"
    datasets : lista di dict {"folder": str, "label": str}
    pairs    : coppie da plottare, es. ["NaO", "NaH"]
    outfolder: cartella dove salvare il plot
    save     : se True salva png e pdf
    """
    # Raccoglie dati: rdfs[pair] = [(label, data), ...]
    rdfs = {pair: [] for pair in pairs}
    for ds in datasets:
        for pair in pairs:
            data = load_csv(ds["folder"], pair)
            if data is not None:
                rdfs[pair].append((ds["label"], data))

    # Rimuove coppie senza dati
    rdfs = {k: v for k, v in rdfs.items() if v}

    if not rdfs:
        print(f"  [SKIP] Nessun CSV trovato per {ion}.")
        return

    n = len(rdfs)
    fig, axes = plt.subplots(n, sharex=True,
                             figsize=(1.3 * FSIZE[0], 1.3 * FSIZE[1] * n),
                             dpi=200)
    if n == 1:
        axes = [axes]
    def get_CN(data):
        r = data[:, 0]
        g = data[:, 1]
        np.cumsum(g*4*np.pi*r**2)*(r[1]-r[0])
    for ax, (pair, series) in zip(axes, rdfs.items()):
        a, b = pair[:-1], pair[-1]  # es. "Na" e "O"
        axy = ax.twinx()
        for i, (label, data) in enumerate(series):
            cn = get_CN(data)
            ax.plot(data[:, 0], data[:, 1],
                    color=PALETTE[i], lw=1.2, label=label, alpha=0.8)
        ax.set_ylabel(rf"$g_{{\mathrm{{{a}{b}}}}}(r)$")
        ax.axhline(1, c="k", ls="dotted", lw=0.8)
        ax.set_xlim(0.5, 10)
        ax.set_ylim(0, 10)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.legend(fontsize=6, loc="upper right", frameon=False)

    axes[-1].set_xlabel(r"$r\,(\mathrm{Å})$")
    axes[0].set_title(ion)

    fig.align_labels()
    fig.tight_layout(h_pad=0, w_pad=0)
    fig.subplots_adjust(hspace=0)

    if save:
        os.makedirs(outfolder, exist_ok=True)
        for ext in ["png", "pdf"]:
            outpath = os.path.join(outfolder, f"rdf_compare_{ion}.{ext}")
            fig.savefig(outpath, bbox_inches="tight", dpi=200, transparent=False)
            print(f"  -> Salvato: {outpath}")

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Confronta RDF di due modelli per Li, Na, K, Cs."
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
        help="Etichetta primo modello nella legenda (default: 'model 1')"
    )
    parser.add_argument(
        "--compare-label", default=None,
        help="Etichetta secondo modello nella legenda (default: 'model 2')"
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
    #compare_dir2  = os.path.abspath(args.compare2 or COMPARE_DIR2)
    #compare_dir3  = os.path.abspath(args.compare3 or COMPARE_DIR3)


    ions = set(args.ions) if args.ions else COMPARE_IONS

    label         = args.label         or BASE_LABEL
    compare_label = args.compare_label or COMPARE_LABEL
    #compare_label2 = args.compare_label2 or COMPARE_LABEL2
    #compare_label3 = args.compare_label3 or COMPARE_LABEL3
    print(f"Confronto: '{label}' vs '{compare_label}'")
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

        print(f"Plot confronto per {ion} ...")

        datasets = [
            {"folder": folder1, "label": label},
            {"folder": folder2, "label": compare_label},
            #{"folder": os.path.join(compare_dir2, ion), "label": compare_label2},
            #{"folder": os.path.join(compare_dir3, ion), "label": compare_label3},
        ]
        pairs    = [f"OO", f"HH"]
        outfolder = args.outdir if args.outdir else folder1

        plot_compare(ion, datasets, pairs, outfolder, save=not args.no_save)

    print("\nFatto!")
