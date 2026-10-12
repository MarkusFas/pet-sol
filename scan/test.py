import numpy as np
d = np.load("PET-MAD-40nn/petmad/Na/cleaned-trj_energies.npz")
print(d.files, d["energy"].shape)
for k in ("timestep", "frame_index"):
    if k in d.files: print(k, d[k][:5], d[k][-3:], len(d[k]))
