#!/usr/bin/env python3
"""
Compare total structure factor S(Q) (neutron- and X-ray-weighted) across the
three MLIP models, for high-concentration salt systems -- the structure-
factor analog of plot_rdf_modelcompare.py, in the same style as
scan/result/plot_compare_rdf.py (stacked panels, shared x-axis, PALETTE),
and the multi-model overlay idea in plot-sf.py (there: a single precomputed
SAXS curve per model; here: our own computed S_neutron(Q)/S_xray(Q) from
structure_factor.py).

One figure per salt group, 3 panels stacked sharing the x-axis:
    S(Q) -- neutron
    S(Q) -- X-ray
    Intensity I(Q)

Two different upstream scripts can write <results_root>/<model>/<Salt>_
<Molarity>M/structure_factor.csv, with DIFFERENT column schemas -- this
script now reads by column NAME (np.genfromtxt(..., names=True)), not
position, so it tolerates either:
    - high-conc/structure_factor.py (Faber-Ziman transform of scan.py's
      binned RDFs): columns Q_invA, S_neutron, S_xray, ... -- both are
      normalized structure factors (-> 1 as Q -> inf.); NO intensity column,
      so the "Intensity I(Q)" panel is left empty (with a printed reason)
      for this source.
    - high-conc/structure_factor-simple.py (scatterkit.Saxs directly on raw
      trajectory frames): columns q, S_q, I_q, dS_q, dI_q -- S_q is an
      X-ray-form-factor-weighted structure factor (drawn in the "S(Q) --
      X-ray" panel; there is no neutron-weighted equivalent from this
      script, so the neutron panel is empty for this source), and I_q is
      the raw (NOT normalized-to-1) scattering intensity, drawn in the new
      "Intensity I(Q)" panel -- this is the only current source of that
      panel's data. Because I_q has no fixed asymptote, no horizontal guide
      line is drawn on that panel (unlike the S(Q) panels' dotted line at
      S=1).
    See each script's own module docstring for the full column list/
    definitions.

Experimental overlay (optional, --exp-dir):
    <exp_dir>/<Salt>_<Molarity>M.csv, e.g. <results_root's parent>/experimental
    by default (sibling of "results", so it survives results_root pointing at
    a specific results/ subfolder). Same 3-column schema as the model output
    (Q_invA,S_neutron,S_xray), with either column left blank/NaN if that
    weighting wasn't measured/digitized, preceded by "#"-prefixed comment
    line(s) giving the citation -- the FIRST such line is used verbatim as
    the legend label, so keep it short (e.g. "Mancinelli 2007"), and put the
    full citation on a second "#" line. Example:
        # Mancinelli 2007
        # R. Mancinelli, A. Botti, F. Bruni, M. A. Ricci, A. K. Soper,
        # J. Phys. Chem. B 111, 13570 (2007).
        Q_invA,S_neutron,S_xray
        0.20,,1.03
        0.30,,1.05
    If no file is present for a salt, that salt's plot is simply models-only
    (no error) -- see module docstring below for why none ship yet.

    LITERATURE SEARCH DONE FOR THIS PROJECT (2026-09-14), status: not found
    in machine-readable form. Neutron/X-ray total structure factor S(Q)/F(Q)
    curves for ~3 M aqueous NaCl, CsCl and CaCl2 (matching this scan's
    NaCl1_3.0M / CsCl1_3.0M / CaCl2_3.0M systems) do exist in the published
    literature, e.g.:
      - NaCl (and KCl): Mancinelli, Botti, Bruni, Ricci & Soper, "Hydration
        of Sodium, Potassium, and Chloride Ions in Solution and the Concept
        of Structure Maker/Breaker", J. Phys. Chem. B 111, 13570 (2007) --
        NDIS neutron diffraction across concentrations.
      - NaCl, x-ray diffraction at 3 m / 300 K appears in the concentration
        series of Soper & Weckstrom-style aqueous NaCl studies, e.g. the
        high-T/P follow-up J. Chem. Phys. 155, 194506 (2021), which includes
        a 300 K/3 m reference point.
      - NaCl, x-ray-specific (better match for this project's S_xray column
        than the neutron references above): Bouazizi, Nasr, Jaidane &
        Bellissent-Funel, "Local Order in Aqueous NaCl Solutions and Pure
        Water: X-ray Scattering and Molecular Dynamics Simulations Study",
        J. Phys. Chem. B 110, 23515 (2006) -- reports the x-ray structure
        factor S_M(q) over 0-4 m, so a ~3 m point should exist in their data
        (exact sampled concentrations not confirmed without the full text --
        only the abstract/citation was accessible during this search).
      - CaCl2 over a wide concentration range: Ansell et al./the "structure
        of CaCl2 aqueous solutions" study, J. Chem. Phys. 119, 8052 (2003).
      - CaCl2, more recent: "Structure of Aqueous CaCl2 Solutions by X-ray
        Scattering and Density Functional Theory", Russ. J. Phys. Chem. A
        96 (Suppl. 1), S68-S76 (2022) -- first author surname begins with
        "W" per the ADS bibcode (2022RJPCA..96S..68W); full author list and
        exact concentration(s) covered were not confirmed (paywalled, only
        the abstract page was reachable during this search).
      - CsCl: neutron+X-ray total scattering structure factors at several
        mol % are compared in "Towards the correct microscopic structure of
        aqueous CsCl solutions...", J. Mol. Liq. 361, 119638 (2022)
        (arXiv:2204.12114), itself built on earlier CsCl NDIS work --
        specifically Mile, Pusztai, Dominguez & Pizio, J. Phys. Chem. B 113,
        10760 (2009), reverse-Monte-Carlo-combined neutron+x-ray structure
        factors at 1.5/7.5/15 mol % CsCl (mol %, not molarity -- 15 mol % is
        already well above ~3 M, so none of these three concentrations is a
        close match to this project's 3.0 M CsCl system).
    In every case the actual S(Q)/F(Q) numbers are only available as curves
    in paywalled-journal figures, not as a downloadable table/repository
    found during this search. Hand-digitizing pixel coordinates off a paper
    figure without a proper digitizer tool would produce numbers that look
    like real experimental data but aren't verifiably accurate -- that
    conflicts with this project's "report None rather than a fabricated
    value" convention (see repo CLAUDE.md), so no experimental CSV is
    included yet. If you obtain the source figure (e.g. as a PDF) or a
    WebPlotDigitizer-style export, drop a CSV in the format above into
    --exp-dir and it will be picked up automatically, with its citation
    both drawn in the legend and printed to the console.

Usage:
    python plot_structure_factor_modelcompare.py /path/to/3M/results
    python plot_structure_factor_modelcompare.py /path/to/3M/results --salts CaCl2_3.0M
    python plot_structure_factor_modelcompare.py /path/to/3M/results --exp-dir /path/to/3M/experimental
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PALETTE = ["#EE7733", "#0077BB", "#009988", "#EE3377", "#CC3311", "#33BBEE", "#BBBBBB", "#000000"]
FSIZE = np.array([3.25, 2.20935])  # ACS single-column base size, matching plot_rdf_modelcompare.py

DEFAULT_MODELS = [
    ("pet_sol-s-best_nostress", "PET-SOL"),
    ("pet_sol-s-best_nostress_D3_r20", "PET-SOL+D3"),
    ("pet-mad-1.5-s_40nn_nostress", "PET-MAD"),
]


def load_sq(folder: Path):
    """Returns a structured array (field access by column NAME, e.g.
    data['S_xray']) so callers work regardless of which upstream script's
    schema is present -- see module docstring for the two possible schemas."""
    path = folder / "structure_factor.csv"
    if not path.is_file():
        print(f"    [SKIP] {path} not found")
        return None
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))


def _get_Q(data):
    for name in ("Q_invA", "q"):
        if name in data.dtype.names:
            return data[name]
    raise KeyError(f"no recognized Q column among {data.dtype.names}")


def load_experimental(salt_dir_name: str, exp_dir: Path):
    """Returns (Q, S_neutron, S_xray, citation) or None if no CSV exists for
    this salt group. S_neutron/S_xray may individually be all-NaN if that
    weighting wasn't provided -- see module docstring for the file format."""
    path = exp_dir / f"{salt_dir_name}.csv"
    if not path.is_file():
        return None
    citation = None
    data_lines = []
    with open(path) as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("#"):
                if citation is None:
                    citation = stripped.lstrip("#").strip()
            elif stripped:
                data_lines.append(line)
    data = np.genfromtxt(data_lines, delimiter=",", names=True)
    return data["Q_invA"], data["S_neutron"], data["S_xray"], (citation or "Experiment")


def plot_salt(salt_dir_name, results_root, models, outdir, xlim, formats, exp_dir):
    datasets = [
        (results_root / model_dir / salt_dir_name, model_label, PALETTE[i % len(PALETTE)])
        for i, (model_dir, model_label) in enumerate(models)
    ]

    exp = load_experimental(salt_dir_name, exp_dir) if exp_dir is not None else None
    if exp is not None:
        print(f"    [EXP] {salt_dir_name}: overlaying '{exp[3]}'")

    # (candidate column names in priority order, y-axis label, draw the
    # S(Q)->1 guide line, exp-overlay key). "S_xray"/"S_q" are alternate
    # names for the same kind of quantity (X-ray-form-factor-weighted
    # structure factor) from the two different upstream scripts -- see
    # module docstring -- so the X-ray panel accepts either. Intensity has
    # no fixed asymptote and no experimental counterpart in the --exp-dir
    # CSV format, so it gets neither a guide line nor an overlay.
    panels = [
        (("S_neutron",), "S(Q) -- neutron", True, "S_neutron"),
        (("S_xray", "S_q"), "S(Q) -- X-ray", True, "S_xray"),
        (("I_q",), "Intensity I(Q)", False, None),
    ]
    fig, axes = plt.subplots(len(panels), 1, sharex=True,
                              figsize=(1.3 * FSIZE[0], 1.3 * FSIZE[1] * len(panels)),
                              dpi=200)

    any_data = False
    for ax, (col_candidates, ylabel, draw_unity_line, exp_key) in zip(axes, panels):
        panel_has_data = False
        for folder, model_label, color in datasets:
            data = load_sq(folder)
            if data is None:
                continue
            col_name = next((c for c in col_candidates if c in data.dtype.names), None)
            if col_name is None:
                print(f"    [SKIP] {folder}: none of {col_candidates} found in "
                      f"structure_factor.csv (schema: {', '.join(data.dtype.names)})")
                continue
            any_data = True
            panel_has_data = True
            ax.plot(_get_Q(data), data[col_name], color=color, lw=1.2,
                     label=model_label, alpha=0.85)
        if exp_key is not None and exp is not None:
            Q_exp, S_exp = exp[0], (exp[1] if exp_key == "S_neutron" else exp[2])
            if np.any(np.isfinite(S_exp)):
                any_data = True
                panel_has_data = True
                mask = np.isfinite(S_exp)
                ax.plot(Q_exp[mask], S_exp[mask], "o", ms=2.5, mfc="none",
                        mec="black", mew=0.6, ls="none", label=exp[3], zorder=5)
        if draw_unity_line:
            ax.axhline(1, c="k", ls="dotted", lw=0.8)
        if not panel_has_data:
            ax.text(0.5, 0.5, "no data for this panel\n(see module docstring)",
                     transform=ax.transAxes, ha="center", va="center",
                     fontsize=7, color="0.5")
        ax.set_ylabel(ylabel)
        ax.set_xlim(*xlim)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        if panel_has_data:
            ax.legend(fontsize=6, loc="upper right", frameon=False)

    if not any_data:
        print(f"[SKIP] {salt_dir_name}: no structure_factor.csv found for any model")
        plt.close(fig)
        return

    axes[-1].set_xlabel(r"$Q\,(\mathrm{\AA}^{-1})$")
    axes[0].set_title(salt_dir_name)

    fig.align_labels()
    fig.tight_layout(h_pad=0, w_pad=0)
    fig.subplots_adjust(hspace=0)

    outdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        outpath = outdir / f"sq_modelcompare_{salt_dir_name}.{ext}"
        fig.savefig(outpath, bbox_inches="tight", dpi=200, transparent=False)
        print(f"  -> Saved: {outpath}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Compare neutron/X-ray total structure factor S(Q) across MLIP "
                    "models, for one or more high-concentration salt groups.")
    parser.add_argument("results_root", help="e.g. high-conc/3M/results")
    parser.add_argument("--salts", nargs="+", default=None,
                         help="Salt_molarity group names (default: auto-discover all "
                              "found under the first model's directory)")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Model directory names to compare (default: this "
                              "project's 3 standard models)")
    parser.add_argument("--labels", nargs="+", default=None,
                         help="Legend labels for --models, same order")
    parser.add_argument("--xlim", nargs=2, type=float, default=[0, 15])
    parser.add_argument("--outdir", default=None, help="Default: <results_root>/plots")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    parser.add_argument("--exp-dir", default=None,
                         help="Directory of <Salt>_<Molarity>M.csv experimental overlays "
                              "(see module docstring for format). Default: "
                              "<results_root's parent>/experimental. Pass --no-exp to disable.")
    parser.add_argument("--no-exp", action="store_true", help="Disable experimental overlay lookup")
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

    if args.no_exp:
        exp_dir = None
    else:
        exp_dir = Path(args.exp_dir).resolve() if args.exp_dir else results_root.parent / "experimental"
        if not exp_dir.is_dir():
            print(f"[INFO] No experimental data directory at {exp_dir} -- plotting models only.\n"
                  f"       See this script's module docstring for the expected CSV format and "
                  f"a summary of the literature search done for 3 M NaCl/CsCl/CaCl2 S(Q) data.")
            exp_dir = None

    print(f"Models: {[label for _, label in models]}")
    print(f"Salts: {salts}\n")

    for salt in salts:
        print(f"Plotting {salt} ...")
        plot_salt(salt, results_root, models, outdir, tuple(args.xlim), args.formats, exp_dir)


if __name__ == "__main__":
    main()
