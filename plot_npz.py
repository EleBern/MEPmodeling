import glob
import numpy as np
import matplotlib.pyplot as plt

files = sorted(glob.glob("../26053150[[]71]/*.npz"))
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, f in zip(axes.flat, files):
    d = np.load(f)
    mesh = ax.pcolormesh(d["x"], d["y"], d["R2"], shading="nearest", cmap="viridis")
    fig.colorbar(mesh, ax=ax, label="R²")
    ax.plot(float(d["x_fit"]), float(d["y_fit"]), "r*", markersize=12)
    ax.set_xlabel(str(d["x_name"]))
    ax.set_ylabel(str(d["y_name"]))
fig.tight_layout()
plt.show()