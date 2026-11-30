"""
Shared style for the paper figures (scan/, solvents/, des_results/, pkw+pimd-rdf/).

Models are keyed by a short id; MODEL_STYLE is the only place that defines their
colours, markers and printed names. Ion categories keep the Tol palette of the scan
scatter plots (CATEGORY_STYLE). Scripts in a subfolder import this module with

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import plotstyle as ps
"""
from pathlib import Path

import matplotlib.pyplot as plt

import mpltex              # required: every paper figure is drawn with the ACS preset

FSIZE_SINGLE = (3.25, 2.20935)    # ACS single column
WIDTH_DOUBLE = 7.0                # ACS double column

MODEL_STYLE = {
    "pet-sol":            dict(color="#EE7733", marker="o", ls="-",  label="PET-SOL-S"),
    "pet-sol-d3":         dict(color="#228833", marker="s", ls="--", label="PET-SOL-S + D3"),
    "pet-mad":            dict(color="#0077BB", marker="^", ls="-",  label="PET-MAD-1.5-S"),
    "pet-mad-d3":         dict(color="#0077BB", marker="^", ls="--", label="PET-MAD-1.5-S + D3"),
    "pet-sol-ft-revpbe0": dict(color="#EE3377", marker="o", ls="-",
                               label="PET-SOL-S fine-tuned (revPBE0-D3)"),
    "pet-sol-ft-r2scan":  dict(color="#33BBEE", marker="o", ls="-",
                               label="PET-SOL-S fine-tuned (r2SCAN)"),
    "mace-polar":         dict(color="#009988", marker="s", ls="-",  label="MACE-polar-S"),
    "pet-omol":           dict(color="#CC3311", marker="D", ls="-",  label="PET-OMOL-S"),
}

EXPERIMENT = dict(color="black", ls=":", lw=1.0, label="Experiment")
PARITY = dict(color="black", ls="--", lw=0.8, label="Parity")

CATEGORY_STYLE = {
    "alkali":         {"color": "#0077BB", "label": "Alkali"},
    "alkaline_earth": {"color": "#EE7733", "label": "Alkaline earth"},
    "halide":         {"color": "#009988", "label": "Halide"},
    "lanthanide":     {"color": "#CC3311", "label": "Lanthanide"},
    "other":          {"color": "#888888", "label": "Other"},
}
_CATEGORY_IONS = {
    "alkali": "Li Na K Rb Cs Fr",
    "alkaline_earth": "Be Mg Ca Sr Ba Ra",
    "halide": "F Cl Br I At",
    "lanthanide": "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu",
}
CATEGORY_OF = {ion: cat for cat, ions in _CATEGORY_IONS.items() for ion in ions.split()}

MARKER_SIZE = 30      # scatter s
EDGE = dict(edgecolors="black", linewidths=0.4)


def category(ion):
    return CATEGORY_OF.get(ion, "other")


acs = mpltex.acs_decorator


def save(fig, stem, dpi=600, tight=True):
    """Write <stem>.png and <stem>.pdf (parent folder created) and close the figure.
    tight=False keeps the exact figsize (for figures laid out to the page width, so fonts are not rescaled
    when included at \\textwidth)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=dpi, bbox_inches="tight" if tight else None)
    plt.close(fig)
    print(f"  wrote {stem}.png / .pdf")


def panel_label(ax, letter, x=-0.22, y=1.0):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontweight="bold", va="top")
