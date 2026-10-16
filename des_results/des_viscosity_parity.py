#!/usr/bin/env python3
"""ACS-inspired DES viscosity parity plots, matching parity_plots.py styling."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    import mpltex
    decorate = mpltex.acs_decorator
except ImportError:
    # The script still runs without mpltex; install mpltex to use its ACS preset.
    decorate = lambda f: f

HERE = Path(__file__).resolve().parent
CSV_FILE = HERE / 'DES Simulated Properties.csv'
OUTPUT_DIR = HERE / 'des_viscosity_parity_figures'
OUTPUT_DIR.mkdir(exist_ok=True)

# Match model shape mapping from the uploaded parity_plots.py
MODEL_STYLES = {
    'pet_sol': ('PET-SOL-S + D3', 'o', 'tab:blue'),
    'pet-mad': ('PET-MAD-S + D3', 'D', 'tab:orange'),
}
SYSTEMS = {
    'chcl_ethylene_glycol': ('Ethaline', 'linear'),
    'chcl_urea': ('Reline', 'log'),
}

def classify_model(value):
    value = str(value).lower().strip('" ')
    for key in MODEL_STYLES:
        if key in value:
            return key
    return None

def load_data():
    df = pd.read_csv(CSV_FILE)
    df['model_key'] = df['Model'].map(classify_model)
    for column in ('Experimental (mPa*s)', 'Viscosity (mPa*s)',
                   'Viscosity Uncertainty (mPa*s)'):
        df[column] = pd.to_numeric(df[column], errors='coerce')
    return df

@decorate
def make_plot(df, system_key, title, scale):
    sub = df.loc[df['System'].eq(system_key)].dropna(
        subset=['Experimental (mPa*s)', 'Viscosity (mPa*s)', 'model_key']).copy()
    sub['Viscosity Uncertainty (mPa*s)'] = sub['Viscosity Uncertainty (mPa*s)'].fillna(0)
    if sub.empty:
        raise ValueError(f'No viscosity data for {title}')
    x = sub['Experimental (mPa*s)'].to_numpy(float)
    y = sub['Viscosity (mPa*s)'].to_numpy(float)
    err = sub['Viscosity Uncertainty (mPa*s)'].to_numpy(float)
    if scale == 'log' and np.any((x <= 0) | (y - err <= 0)):
        raise ValueError('Log plot requires positive experimental and lower error-bar limits.')

    if scale == 'log':
        values = np.r_[x, y - err, y + err]
        lo, hi = values.min() / 1.25, values.max() * 1.25
    else:
        lo = 0.0
        hi = max(x.max(), (y + err).max()) * 1.10

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    ax.set_xscale(scale)
    ax.set_yscale(scale)
    parity, = ax.plot([lo, hi], [lo, hi], '--', color='tab:blue',
                      linewidth=1.0, label='Parity', zorder=1)

    for key, (label, marker, color) in MODEL_STYLES.items():
        part = sub[sub['model_key'].eq(key)]
        if part.empty:
            continue
        ax.errorbar(part['Experimental (mPa*s)'], part['Viscosity (mPa*s)'],
                    yerr=part['Viscosity Uncertainty (mPa*s)'],
                    fmt=marker, markersize=5.3, markerfacecolor=color,
                    markeredgecolor='black', markeredgewidth=0.6,
                    ecolor=color, elinewidth=0.7, capsize=1.5,
                    linestyle='none', zorder=3)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel(r'Experimental viscosity (mPa$\cdot$s)')
    ax.set_ylabel(r'Simulated viscosity (mPa$\cdot$s)')
    ax.tick_params(axis='both', which='both', direction='in', top=True, right=True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)

    # Separate legends reproduce the reference figure's two-legend layout.
    leg1 = ax.legend(handles=[parity], loc='upper left', frameon=False,
                     fontsize=7, handlelength=2.4)
    ax.add_artist(leg1)
    handles = [Line2D([], [], linestyle='none', marker=marker,
                      markersize=5.3, markerfacecolor=color,
                      markeredgecolor='black', markeredgewidth=0.7,
                      label=label)
               for key, (label, marker, color) in MODEL_STYLES.items()
               if key in set(sub['model_key'])]
    ax.legend(handles=handles, loc='lower right', frameon=False,
              fontsize=6.5, handletextpad=0.4, borderpad=0.1)
    fig.tight_layout(pad=0.3)
    stem = title.lower() + '_viscosity_parity'
    fig.savefig(OUTPUT_DIR / (stem + '.png'), dpi=600, bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / (stem + '.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f'{title}: {len(sub)} plotted points; {scale} axes; {stem}.png/.pdf')

if __name__ == '__main__':
    data = load_data()
    for key, (name, scale) in SYSTEMS.items():
        make_plot(data, key, name, scale)
