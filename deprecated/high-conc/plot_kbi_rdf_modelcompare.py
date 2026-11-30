#!/usr/bin/env python3
"""
Compare the 5 KBI-relevant RDFs -- cation-cation, cation-anion, anion-anion,
cation-O, and anion-O -- across the three MLIP models, one SEPARATE figure
per pair per salt (unlike plot_rdf_modelcompare.py's stacked-panel style).

These are the pairs high-conc/KBI.py integrates (G(R) = 4*pi*int r^2 (g(r)-1)
dr) to get Kirkwood-Buff integrals -> activity coefficients; this script is
a visual QC/comparison tool for those RDFs across models, not a KBI
computation itself.

Styling matches scan/plot_rdf_compare.py and scan/plot-mrt-rdf.py: mpltex's
ACS decorator if available (falls back to plain matplotlib), fixed
figsize=(4, 2.33), png+pdf @ 300 dpi, dotted g=1 reference line.

Uses the g_std column high-conc/scan.py already writes (block std, ddof=1)
as a shaded uncertainty band. Pass --n-blocks N to convert that raw block
std into a proper SEM (std/sqrt(N)), matching this project's convention
(see CLAUDE.md) of otherwise leaving it as the raw block-to-block std.

Expected input layout (as produced by high-conc/scan.py):
    <results_root>/<model>/<Salt>_<Molarity>M/<Pair>.csv   (columns r,g(r),g_std)

Output (in <results_root>/plots/ by default):
    rdf_kbi_modelcompare_<Salt>_<Molarity>M_<Pair>.{png,pdf}
    e.g. rdf_kbi_modelcompare_CaCl2_3.0M_CaCa.png, ..._CaCl.png, ..._ClCl.png,
         ..._CaO.png, ..._ClO.png

Usage:
    python plot_kbi_rdf_modelcompare.py /path/to/3M/results
    python plot_kbi_rdf_modelcompare.py /path/to/3M/results --salts CaCl2_3.0M
    python plot_kbi_rdf_modelcompare.py /path/to/3M/results --pairs CaCa CaCl
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

fsize = (4, 2.33)
try:
    import mpltex
    HAVE_MPLTEX = True
except Exception:
    HAVE_MPLTEX = False

PALETTE = ["#EE7733", "#0077BB", "#009988", "#EE3377", "#CC3311", "#33BBEE", "#BBBBBB", "#000000"]

DEFAULT_MODELS = [
    ("pet_sol-s-best_nostress", "PET-SOL"),
    ("pet_sol-s-best_nostress_D3_r20", "PET-SOL+D3"),
    ("pet-mad-1.5-s_40nn_nostress", "PET-MAD-1.5"),
]

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
_MOLARITY_SUFFIX = re.compile(r"_[\d.]+M$")


def parse_salt_formula(salt_token: str):
    """"CaCl2" -> ("Ca", "Cl"); mirrors scan.py's parse_salt_formula
    (stoichiometry digit is cosmetic, ignored here too)."""
    tokens = [(sym, count) for sym, count in _FORMULA_TOKEN.findall(salt_token) if sym]
    if len(tokens) != 2:
        return None
    (cation, _), (anion, _) = tokens
    return cation, anion


def load_csv(folder: Path, label: str):
    path = folder / f"{label}.csv"
    if not path.is_file():
        print(f"    [SKIP] {path} not found")
        return None
    return np.loadtxt(path, delimiter=",", skiprows=1)


def format_salt_title(salt_formula: str) -> str:
    """"CaCl2" -> "CaCl$_2$", "CsCl1" -> "CsCl$_1$": LaTeX-subscript the
    literal stoichiometry digit already baked into the directory name.
    Falls back to the plain digit (no subscript) without mpltex/LaTeX."""
    tokens = [(sym, count) for sym, count in _FORMULA_TOKEN.findall(salt_formula) if sym]
    parts = []
    for sym, count in tokens:
        if count and HAVE_MPLTEX:
            parts.append(f"{sym}$_{{{count}}}$")
        else:
            parts.append(f"{sym}{count}")
    return "".join(parts)


def kbi_pair_specs(cation: str, anion: str):
    """The 5 KBI-relevant pairs for a binary salt, in a fixed order used
    for both output naming and plotting."""
    return [
        (f"{cation}{cation}", f"{cation}-{cation}"),
        (f"{cation}{anion}", f"{cation}-{anion}"),
        (f"{anion}{anion}", f"{anion}-{anion}"),
        (f"{cation}O", f"{cation}-O"),
        (f"{anion}O", f"{anion}-O"),
    ]


def load_pair_datasets(salt_dir_name, csv_stem, results_root, models, n_blocks):
    """datasets: list of (r, g, g_std_or_None, color, model_label). A model
    missing this pair's CSV is skipped with a printed warning rather than
    fabricating data; a CSV with no g_std column keeps g_std=None rather
    than a fabricated zero-width band."""
    datasets = []
    for i, (model_dir, model_label) in enumerate(models):
        data = load_csv(results_root / model_dir / salt_dir_name, csv_stem)
        if data is None:
            print(f"    [WARN] {model_label}: no '{csv_stem}.csv' for {salt_dir_name} -- skipping")
            continue
        r, g = data[:, 0], data[:, 1]
        g_std = None
        if data.shape[1] >= 3:
            g_std = data[:, 2]
            if n_blocks:
                g_std = g_std / np.sqrt(n_blocks)
        datasets.append((r, g, g_std, PALETTE[i % len(PALETTE)], model_label))
    return datasets


def _make_single(pair_title, datasets, xlim):
    fig, ax = plt.subplots(figsize=fsize)
    for r, g, g_std, color, model_label in datasets:
        ax.plot(r, g, color=color, lw=1.2, label=model_label, alpha=0.85)
    ax.axhline(1.0, color="k", lw=0.8, ls="dotted")
    ax.set_xlim(*xlim)
    ax.set_xlabel(r"$r$ (\AA)" if HAVE_MPLTEX else "r (A)")
    ax.set_ylabel(r"$g(r)$" if HAVE_MPLTEX else "g(r)")
    ax.set_title(pair_title)
    ax.grid(alpha=0.3)
    ax.minorticks_on()
    ax.legend(loc="best", frameon=False, fontsize=7)
    return fig


if HAVE_MPLTEX:
    make_single = mpltex.acs_decorator(_make_single)
else:
    make_single = _make_single


def save_fig(fig, outdir: Path, name: str, formats):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        outpath = outdir / f"{name}.{ext}"
        fig.savefig(outpath, bbox_inches="tight", dpi=300, transparent=False)
        print(f"  -> Saved: {outpath}")


def plot_salt_kbi(salt_dir_name, results_root, models, outdir, xlim, n_blocks,
                   formats, pairs_filter=None):
    salt_formula = _MOLARITY_SUFFIX.sub("", salt_dir_name)
    parsed = parse_salt_formula(salt_formula)
    if parsed is None:
        print(f"[SKIP] Could not parse salt formula from '{salt_dir_name}'")
        return
    cation, anion = parsed
    specs = kbi_pair_specs(cation, anion)
    if pairs_filter:
        specs = [s for s in specs if s[0] in pairs_filter]

    for csv_stem, plain_label in specs:
        datasets = load_pair_datasets(salt_dir_name, csv_stem, results_root, models, n_blocks)
        if not datasets:
            print(f"[SKIP] {salt_dir_name} / {csv_stem}: no data for any model")
            continue
        pair_title = f"{format_salt_title(salt_formula)}: {plain_label}"
        fig = make_single(pair_title, datasets, xlim)
        save_fig(fig, outdir, f"rdf_kbi_modelcompare_{salt_dir_name}_{csv_stem}", formats)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Compare cation-cation/cation-anion/anion-anion/cation-O/anion-O "
                    "RDFs across MLIP models, one separate figure per pair per salt.")
    parser.add_argument("results_root", help="e.g. high-conc/3M/results")
    parser.add_argument("--salts", nargs="+", default=None,
                         help="Salt_molarity group names (e.g. CaCl2_3.0M); default: "
                              "auto-discover all found under the first model's directory")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Model directory names to compare (default: this "
                              "project's 3 standard models)")
    parser.add_argument("--labels", nargs="+", default=None,
                         help="Legend labels for --models, same order (default: "
                              "built-in labels for the 3 standard models)")
    parser.add_argument("--pairs", nargs="+", default=None,
                         help="Restrict to these literal pair CSV stems (e.g. CaCa CaCl); "
                              "default: all 5 KBI-relevant pairs for the salt")
    parser.add_argument("--xlim", nargs=2, type=float, default=[1, 8])
    parser.add_argument("--n-blocks", type=int, default=None,
                         help="If given, convert the stored block std into a SEM "
                              "(std/sqrt(n_blocks)) for the shaded uncertainty band")
    parser.add_argument("--outdir", default=None, help="Default: <results_root>/plots")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    args = parser.parse_args()

    results_root = Path(args.results_root).resolve()
    if args.models:
        labels = args.labels or args.models
        if len(labels) != len(args.models):
            print("--labels must have the same length as --models")
            sys.exit(1)
        models = list(zip(args.models, labels))
    else:
        models = DEFAULT_MODELS

    if args.salts:
        salts = args.salts
    else:
        first_model_dir = results_root / models[0][0]
        salts = sorted(p.name for p in first_model_dir.iterdir() if p.is_dir()) \
            if first_model_dir.is_dir() else []
        if not salts:
            print(f"No salt groups auto-discovered under {first_model_dir}")
            sys.exit(1)

    outdir = Path(args.outdir).resolve() if args.outdir else results_root / "plots"

    print(f"Models: {[label for _, label in models]}")
    print(f"Salts: {salts}\n")

    for salt in salts:
        print(f"Plotting {salt} ...")
        plot_salt_kbi(salt, results_root, models, outdir, tuple(args.xlim), args.n_blocks,
                      args.formats, pairs_filter=args.pairs)


if __name__ == "__main__":
    main()
