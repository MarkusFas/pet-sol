import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import plotstyle as ps

CSV_FILE = HERE / "des_density_summary.csv"
OUTPUT_DIR = HERE / "density_plots"

SYSTEMS = {
    "chcl_urea": "ChCl + urea",
    "chcl_ethylene_glycol": "ChCl + ethylene glycol",
}

# CSV model name -> shared plotstyle entry (both runs use D3)
MODEL_STYLE = {"pet-sol": ps.MODEL_STYLE["pet-sol-d3"], "pet-mad": ps.MODEL_STYLE["pet-mad-d3"]}


@ps.acs
def main():
    df = pd.read_csv(CSV_FILE)

    required = {
        "model",
        "system",
        "x_water_correlation",
        "target_density_g_cm3",
        "density_sem_g_cm3_10blocks",
        "experimental_density_g_cm3",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{CSV_FILE} is missing required columns: {sorted(missing)}\n"
            f"Found columns: {list(df.columns)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for system, title in SYSTEMS.items():
        sdf = df[df["system"] == system].copy()

        if sdf.empty:
            print(f"[skip] No rows found for {system}")
            continue

        sdf = sdf.sort_values("x_water_correlation")

        fig, ax = plt.subplots(figsize=(3.25, 2.5))

        # Plot one line for each model.
        for model in ["pet-sol", "pet-mad"]:
            mdf = sdf[sdf["model"] == model].copy()
            if mdf.empty:
                print(f"[warning] No {model} rows for {system}")
                continue

            mdf = mdf.sort_values("x_water_correlation")

            ax.errorbar(
                mdf["x_water_correlation"],
                mdf["target_density_g_cm3"],
                yerr=mdf["density_sem_g_cm3_10blocks"],
                marker=MODEL_STYLE[model]["marker"],
                linewidth=1.5,
                markersize=4,
                capsize=2.5,
                elinewidth=1.0,
                color=MODEL_STYLE[model]["color"],
                label=MODEL_STYLE[model]["label"],
            )

        # Experimental density is composition-dependent, so plot the
        # experimental values as a dashed curve versus x_w.
        #
        # There may be duplicate experimental points because each model row
        # carries the same experimental reference. Average duplicates at each
        # x_w so the experimental curve is only drawn once.
        exp = (
            sdf.groupby("x_water_correlation", as_index=False)[
                "experimental_density_g_cm3"
            ]
            .mean()
            .sort_values("x_water_correlation")
        )

        ax.plot(
            exp["x_water_correlation"],
            exp["experimental_density_g_cm3"],
            marker="o",
            markersize=3.5,
            **ps.EXPERIMENT,
        )

        ax.set_xlabel(r"$x_\mathrm{w}$")
        ax.set_ylabel(r"Density (g cm$^{-3}$)")
        ax.set_title(title)

        ax.legend(frameon=False)
        ax.tick_params(direction="in")
        fig.tight_layout()

        ps.save(fig, OUTPUT_DIR / f"{system}_density_vs_xw")


if __name__ == "__main__":
    main()
