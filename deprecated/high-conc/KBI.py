"""
Kirkwood-Buff integrals from already-computed RDF CSV files.

No trajectory reading, no ASE/vesin — this just needs r, g(r) per ion pair.
G_ij(R) = 4*pi * int_0^R r^2 [g(r)-1] dr, no other inputs required.

Layout assumed (edit the constants below / read_pairs() if yours differs):
  ROOT_DIR/
    <system_folder>/
      CsO.csv, NaCl.csv, ...   <- one file per ion pair, concatenated element
                                  symbols as the filename (e.g. "CsO.csv" for
                                  the Cs-O RDF)
  Header format: "r, g(r), g_std" (arbitrary whitespace around commas is
  fine). Any column whose name contains "std"/"err"/"sigma"/"sd" is treated
  as an uncertainty column and ignored for the KBI, not as a second pair.
  The pair label is derived from the filename by greedily splitting it into
  two known element symbols ("CsO" -> "Cs-O", "NaCl" -> "Na-Cl"); if that
  fails, the raw filename stem is used as-is.

  If you instead have ONE csv per system with multiple g(r) columns sharing
  a single r column (e.g. r, g_CsO, g_CsCl, g_OO, ...), that's handled too:
  any file with more than one non-r, non-uncertainty column is treated as
  "col 0 = r, every other (non-uncertainty) column is its own pair" using
  the column header as the pair label.

IMPORTANT — same caveat as before, still applies here:
No finite-size correction is applied. A raw running KBI from a finite
(canonical, fixed N-V-T) simulation box is known to bend back down as
R -> L/2 (the closed system enforces int[g(r)-1]d^3r = -1/rho over the whole
box, a finite-size artifact, not the true open-system compressibility). I
tried to include the standard literature fix (Kruger, Schnell, Bedeaux,
Kjelstrup, Vlugt, Simon, J. Phys. Chem. Lett. 4, 235 (2013)) in an earlier
version of this analysis, tested it against a case with a known exact answer,
and it gave the wrong number while the plain integral gave the right one. I
couldn't verify the correct closed-form from the primary sources in that
session, so it's not here. Read the plateau off the flat region well before
any downturn near the edge of your r-range — the plots make this visible, and
the "flattest window" plateau finder below deliberately avoids the tail
(rather than averaging it), since the tail is the most likely-biased region.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Config ──────────────────────────────────────────────────────────────
ROOT_DIR     = "/capstor/store/cscs/userlab/lp133/rverni/PET-SOL-S-D3"
WRITE_DIR    = "."
CSV_GLOB     = "*.csv"     # which files inside each system folder to treat as RDFs
EXCLUDE_SUBSTRINGS = ["_block"]  # filenames containing any of these are skipped entirely
                                  # (e.g. "CsO_block3.csv" per-block files, ignored for now)
PLATEAU_FRAC = 0.25        # width of the flattest-window search, as a fraction of the R range
CSV_OUTPUT   = "kbi_results.csv"

R_ALIASES  = {"r", "dist", "distance", "d"}
STD_MARKERS = ("std", "err", "sigma", "sd")  # substring match, case-insensitive

# Element symbols for splitting concatenated filenames like "CsO" -> "Cs", "O".
# Longest-first isn't needed since we try every split point explicitly.
ELEMENT_SYMBOLS = set("""
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba
La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb
Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr
""".split())


def split_pair_label(stem):
    """'CsO' -> 'Cs-O', 'NaCl' -> 'Na-Cl'. Falls back to the raw stem if the
    filename doesn't cleanly split into two known element symbols."""
    for prefix in ("rdf_", "g_", "gr_"):
        if stem.lower().startswith(prefix):
            stem = stem[len(prefix):]
    for k in range(1, len(stem)):
        left, right = stem[:k], stem[k:]
        if left in ELEMENT_SYMBOLS and right in ELEMENT_SYMBOLS:
            return f"{left}-{right}"
    return stem


def _is_std_col(name):
    n = str(name).strip().lower()
    return any(marker in n for marker in STD_MARKERS)


# ── Loading ─────────────────────────────────────────────────────────────

def load_rdf_file(path):
    """
    Returns a dict {pair_label: (r, g)} — usually one entry, but more than
    one if the file has multiple g(r) columns sharing a single r column.
    Any "std"/"err"/"sigma"/"sd"-named column is dropped, not treated as data.
    """
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    # bare two-column, no usable header (e.g. first row is actually data)
    if df.shape[1] == 2 and not (set(c.lower() for c in df.columns) & R_ALIASES):
        df = pd.read_csv(path, header=None, names=["r", "g"])
        df.columns = [str(c).strip() for c in df.columns]

    cols = list(df.columns)
    r_col = next((c for c in cols if c.strip().lower() in R_ALIASES), cols[0])
    g_cols = [c for c in cols if c != r_col and not _is_std_col(c)]

    if not g_cols:
        raise ValueError(f"{path}: couldn't find a g(r) column among {cols}")

    r = df[r_col].to_numpy(dtype=float)
    order = np.argsort(r)
    r = r[order]

    out = {}
    if len(g_cols) == 1:
        base = os.path.splitext(os.path.basename(path))[0]
        out[split_pair_label(base)] = (r, df[g_cols[0]].to_numpy(dtype=float)[order])
    else:
        for c in g_cols:
            # column names already look like pair labels ("Cs-O") -> keep as-is;
            # otherwise try to split a concatenated-symbol name like "g_CsO"
            stem = str(c)
            for prefix in ("g_", "g(", "gr_"):
                if stem.lower().startswith(prefix):
                    stem = stem[len(prefix):]
            stem = stem.rstrip(")")
            label = stem if "-" in stem else split_pair_label(stem)
            out[label] = (r, df[c].to_numpy(dtype=float)[order])
    return out


def find_pair_files(system_folder):
    """dict {pair_label: (r, g)} aggregated across every CSV in the folder,
    minus anything matching EXCLUDE_SUBSTRINGS."""
    pairs = {}
    for path in sorted(glob.glob(os.path.join(system_folder, CSV_GLOB))):
        fname = os.path.basename(path)
        if any(sub in fname for sub in EXCLUDE_SUBSTRINGS):
            print(f"  [excluded] {fname}")
            continue
        try:
            pairs.update(load_rdf_file(path))
        except Exception as e:
            print(f"  [skip] {path}: {e}")
    return pairs


# ── Kirkwood-Buff running integral (uncorrected — see module docstring) ──

def kbi_naive(r, g, R_values):
    integrand = r ** 2 * (g - 1.0)
    G = np.full(len(R_values), np.nan)
    for k, R in enumerate(R_values):
        mask = r <= R
        if mask.sum() < 4:
            continue
        G[k] = 4.0 * np.pi * np.trapezoid(integrand[mask], r[mask])
    return G


def estimate_plateau(R_values, G, frac=PLATEAU_FRAC):
    """Flattest-window search — see module docstring for why not 'average the tail'."""
    valid = ~np.isnan(G)
    if valid.sum() < 8:
        return np.nan, np.nan
    Rv, Gv = R_values[valid], G[valid]
    width = max(5, int(frac * len(Gv)))

    best_std, best_mean, best_range = np.inf, np.nan, (np.nan, np.nan)
    for start in range(0, len(Gv) - width):
        window = Gv[start:start + width]
        s = np.std(window)
        if s < best_std:
            best_std, best_mean = s, np.mean(window)
            best_range = (Rv[start], Rv[start + width - 1])
    return float(best_mean), float(best_std), best_range


# ── Plotting ─────────────────────────────────────────────────────────────

def plot_pair(r, g, R_values, G, plateau, plateau_std, plateau_range, label, outfile):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(r, g, lw=1.2)
    axes[0].axhline(1.0, color="grey", ls=":", lw=1)
    axes[0].set_xlabel("r")
    axes[0].set_ylabel("g(r)")
    axes[0].set_title(f"RDF: {label}")

    axes[1].plot(R_values, G, "k-", lw=1.4, label="running integral (uncorrected)")
    if not np.isnan(plateau):
        axes[1].axhspan(0, 0, alpha=0)  # no-op, keeps axis scaling stable
        axes[1].axvspan(plateau_range[0], plateau_range[1], color="tab:blue", alpha=0.15,
                         label=f"plateau window: {plateau:.2f} ± {plateau_std:.2f}")
        axes[1].axhline(plateau, color="tab:blue", ls="-", lw=1)
    axes[1].set_xlabel("R")
    axes[1].set_ylabel("G(R)")
    axes[1].set_title(f"KBI: {label} — check for a downturn near the right edge")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.close(fig)


# ── Main ────────────────────────────────────────────────────────────────

def run_system(folder_path, out_path):
    pairs = find_pair_files(folder_path)
    row = {}
    for label, (r, g) in pairs.items():
        rmax = r.max() * 0.95  # keep away from the very last (noisiest) bin
        R_eval = np.linspace(r[r > 0].min(), rmax, 200)
        G = kbi_naive(r, g, R_eval)
        plateau, plateau_std, prange = estimate_plateau(R_eval, G)

        outfile = os.path.join(out_path, f"kbi_{label}.png")
        plot_pair(r, g, R_eval, G, plateau, plateau_std, prange, label, outfile)

        print(f"  {label}: G = {plateau:.3f} ± {plateau_std:.3f}  "
              f"(plateau window R in [{prange[0]:.2f}, {prange[1]:.2f}])")
        row[f"G_{label}"] = round(plateau, 4)
        row[f"G_{label}_std"] = round(plateau_std, 4)
    return row


def main():
    results = []
    for folder in sorted(os.listdir(ROOT_DIR)):
        folder_path = os.path.join(ROOT_DIR, folder)
        write_path = os.path.join(WRITE_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        if not glob.glob(os.path.join(folder_path, CSV_GLOB)):
            continue
        if not os.path.isdir(write_path):
            os.mkdir(write_path)

        print(f"\n{'='*50}\nKBI from RDF CSVs: {folder}\n{'='*50}")
        row = run_system(folder_path, write_path)
        if row:
            row["ione"] = folder
            results.append(row)

    if not results:
        print("No RDF CSVs found under ROOT_DIR — check ROOT_DIR/CSV_GLOB at the top of the script.")
        return

    df_new = pd.DataFrame(results).set_index("ione")
    if os.path.exists(CSV_OUTPUT):
        df_old = pd.read_csv(CSV_OUTPUT).set_index("ione")
        for col in df_new.columns:
            df_old[col] = df_new[col].combine_first(df_old[col] if col in df_old.columns else pd.Series(dtype=float))
        new_rows = df_new[~df_new.index.isin(df_old.index)]
        df_old = pd.concat([df_old, new_rows])
        df_final = df_old.reset_index()
    else:
        df_final = df_new.reset_index()

    df_final.to_csv(CSV_OUTPUT, index=False)
    print(f"\nKBI results saved to '{CSV_OUTPUT}'")


if __name__ == "__main__":
    main()
