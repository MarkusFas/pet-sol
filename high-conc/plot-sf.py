from ase.io import read
import numpy as np
import MDAnalysis as mda
from MDAnalysis.coordinates.memory import MemoryReader
from ase.data import atomic_masses, chemical_symbols
from scatterkit import Saxs
import matplotlib.pyplot as plt
import mpltex

models = ["PET-MAD", "PET-SOL", "PET-SOL-D3"]

data = np.array([np.loadtxt(f"{model}/saxsresults.txt") for model in models])
@mpltex.acs_decorator
def plot():
    fig, ax = plt.subplots(1, 1, figsize=(4,3.33))
    for i, model in enumerate(models):
        ax.plot(data[i,0], data[i,1], label=model)
    ax.set_xlim(0,8)
    ax.set_ylim(0,175)
    ax.set_xticks([0,1,2,3,4,5,6,7,8])
    ax.grid()
    ax.legend()
    plt.tight_layout()
    plt.savefig("maicos.png")

plot()
