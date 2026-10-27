"""Fe-O distance of the oxygens within --shell-cutoff of Fe in the first frame, followed over time.
Two figures, one panel per simulation: running average and cumulative average."""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from ase.io import iread

DT_PS = 0.0005  # MD timestep (ps), see lammps.in

parser = argparse.ArgumentParser()
parser.add_argument("--folders", nargs="+", default=[f"FeCl{i}" for i in range(5)])
parser.add_argument("--traj", default="Fe/prod-correct/positions_nvt.lammpstrj")
parser.add_argument("--stride", type=int, default=1, help="use every Nth frame")
parser.add_argument("--window", type=float, default=5.0, help="running-average window (ps)")
parser.add_argument("--shell-cutoff", type=float, default=2.6, help="first-frame Fe-O cutoff defining the tracked oxygens (A)")
parser.add_argument("--out", default="fe_o_distances.png", help="running-average figure")
parser.add_argument("--out-cum", default="fe_o_cumavg.png", help="cumulative-average figure")
args = parser.parse_args()

nf = len(args.folders)
figs = [plt.subplots(nf, 1, figsize=(8, 2.4 * nf), sharey=True) for _ in range(2)]
(fig_run, axes_run), (fig_cum, axes_cum) = figs
colors = plt.cm.viridis(np.linspace(0, 0.9, 6))

for ax_run, ax_cum, folder in zip(axes_run, axes_cum, args.folders):
    times, dists = [], []
    fe = o_idx = None
    for atoms in iread(f"{folder}/{args.traj}", format="lammps-dump-text", index=f"::{args.stride}"):
        if fe is None:
            symbols = np.array(atoms.get_chemical_symbols())
            fe = int(np.where(symbols == "Fe")[0][0])
            o_all = np.where(symbols == "O")[0]
            # fix the oxygens within the cutoff of Fe in the first frame and follow them
            d0 = atoms.get_distances(fe, o_all, mic=True)
            o_idx = o_all[np.argsort(d0)][np.sort(d0) <= args.shell_cutoff]
        dists.append(atoms.get_distances(fe, o_idx, mic=True))
        times.append(atoms.info["timestep"] * DT_PS)
    t = np.array(times) - times[0]
    dists = np.array(dists)
    n = max(1, int(round(args.window / (t[1] - t[0]))))
    kernel = np.ones(n) / n
    for k in range(len(o_idx)):
        avg = np.convolve(dists[:, k], kernel, mode="valid")
        ax_run.plot(t[n // 2 : n // 2 + len(avg)], avg, lw=1.2, color=colors[k], label=f"O{k + 1}")
        cum = np.cumsum(dists[:, k]) / np.arange(1, len(t) + 1)
        ax_cum.plot(t, cum, lw=1.2, color=colors[k], label=f"O{k + 1}")
    for ax in (ax_run, ax_cum):
        ax.set_title(folder, loc="left", fontsize=10)
        ax.set_ylabel(r"Fe–O distance ($\mathrm{\AA}$)")
    blocks = [b.mean() for b in np.array_split(dists.mean(axis=1), 10)]
    print(f"{folder}: {len(t)} frames, {t[-1]:.0f} ps, {len(o_idx)} O tracked | Fe-O mu {dists.mean():.4f} "
          f"sigma {dists.std():.4f} A | block SEM {np.std(blocks, ddof=1) / np.sqrt(10):.4f}")

for fig, axes, out, what in [(fig_run, axes_run, args.out, f"{args.window:g} ps running average"),
                             (fig_cum, axes_cum, args.out_cum, "cumulative average")]:
    axes[0].set_ylim(1.97, 2.00)  # sharey: applies to all panels
    axes[0].legend(ncol=6, fontsize=7, loc="upper right", title=what, title_fontsize=7)
    axes[-1].set_xlabel("time (ps)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
