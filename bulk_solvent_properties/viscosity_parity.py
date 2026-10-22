#!/usr/bin/env python3
"""Viscosity parity plot from bulk_solvent_properties.csv; no annotations, inside legends."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CSV_PATH = Path(__file__).resolve().parent / 'bulk_solvent_properties.csv'
OUTPUT_DIR = Path(__file__).resolve().parent

MODEL_SUFFIXES = {
    ' (PET-SOL-S nonD3)': 'PET-SOL-S no D3',
    ' (PET-MAD-S + D3)': 'PET-MAD-S + D3',
    ' (PET-MAD-S)': 'PET-MAD-S',
}
MARKERS = {'PET-SOL-S + D3':'o', 'PET-SOL-S no D3':'s',
           'PET-MAD-S':'D', 'PET-MAD-S + D3':'^'}
MODEL_LABELS = {'PET-SOL-S + D3':'PET-SOL-S + D3',
                'PET-SOL-S no D3':'PET-SOL-S',
                'PET-MAD-S':'PET-MAD-S', 'PET-MAD-S + D3':'PET-MAD-S + D3'}
PROTIC = {'Water','Methanol','Ethanol','Propan-2-ol','Acetic acid'}
NONPOLAR = {'Benzene','Toluene','Hexane','Chloroform','Tetrachloromethane'}
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
CLASS_COLORS = {'polar protic':colors[0], 'polar':colors[2], 'nonpolar':colors[1]}


def load_data():
    df = pd.read_csv(CSV_PATH)
    rows = []
    for _, rec in df.iterrows():
        solvent = str(rec['Solvent']).strip()
        model = 'PET-SOL-S + D3'
        for suffix, name in MODEL_SUFFIXES.items():
            if solvent.endswith(suffix):
                solvent = solvent[:-len(suffix)].strip()
                model = name
                break
        sim = pd.to_numeric(rec['Simulated Viscosity (mPa*s)'], errors='coerce')
        exp = pd.to_numeric(rec['Experimental Viscosity'], errors='coerce')
        err = pd.to_numeric(rec['Cepstral Viscosity Uncertainty'], errors='coerce')
        if not np.isfinite(sim) or not np.isfinite(exp):
            continue
        if not np.isfinite(err):
            err = 0.0
        kind = 'polar protic' if solvent in PROTIC else 'nonpolar' if solvent in NONPOLAR else 'polar'
        rows.append(dict(solvent=solvent, model=model, kind=kind,
                         sim=float(sim), exp=float(exp), err=float(err)))
    return rows


def main():
    rows = load_data()
    if not rows:
        raise ValueError('No valid viscosity rows in CSV')
    fig, ax = plt.subplots(figsize=(4.0, 3.35))
    values = [v for r in rows for v in (r['exp'], r['sim']-r['err'], r['sim']+r['err'])]
    lo = min(0, min(values) - .08*(max(values)-min(values)))
    hi = max(values) + .12*(max(values)-min(values))
    ax.plot([lo,hi], [lo,hi], '--', lw=1, color=colors[0], zorder=1)
    for r in rows:
        ax.errorbar(r['exp'], r['sim'], yerr=r['err'], fmt=MARKERS[r['model']],
                    markersize=5.5, markerfacecolor=CLASS_COLORS[r['kind']],
                    markeredgecolor='black', markeredgewidth=.6,
                    ecolor=CLASS_COLORS[r['kind']], elinewidth=.8,
                    capsize=2, linestyle='none', zorder=3)

    ax.set(xlabel=r'Experimental viscosity (mPa$\cdot$s)',
           ylabel=r'Simulated viscosity (mPa$\cdot$s)', xlim=(lo,hi), ylim=(lo,hi))
    ax.set_aspect('equal', adjustable='box')

    class_handles = [Line2D([],[],marker='o',linestyle='none', markersize=6,
                            markerfacecolor=CLASS_COLORS[k], markeredgecolor='black',
                            label=lab) for k,lab in [('polar protic','Polar Protic'),
                                                       ('polar','Polar'),('nonpolar','Nonpolar')]]
    parity = Line2D([],[],color=colors[0],linestyle='--',label='Parity')
    model_handles = [Line2D([],[],marker=MARKERS[m],linestyle='none',markersize=6,
                            markerfacecolor='white',markeredgecolor='black',
                            label=MODEL_LABELS[m]) for m in MARKERS if any(r['model']==m for r in rows)]
    # Both legends inside the axes, in opposite corners.
    legend1 = ax.legend(handles=class_handles+[parity], loc='upper left',
                        frameon=False, fontsize=7.2, handletextpad=.5,
                        borderaxespad=.5, labelspacing=.35)
    ax.add_artist(legend1)
    ax.legend(handles=model_handles, loc='lower right', frameon=False,
              fontsize=6.8, handletextpad=.5, borderaxespad=.5,
              labelspacing=.3)
    fig.tight_layout(pad=.4)
    for ext in ('png','pdf'):
        dest = OUTPUT_DIR / f'viscosity_parity_plot.{ext}'
        fig.savefig(dest, dpi=400, bbox_inches='tight', pad_inches=.10)
        print('Wrote',dest)
    plt.close(fig)
    print(f'Plotted {len(rows)} points')

if __name__ == '__main__':
    main()
