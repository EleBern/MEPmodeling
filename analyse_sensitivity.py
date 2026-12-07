import os
import itertools
import h5py
import numpy as np
import matplotlib.pyplot as plt
from MEPmodel_bio import MEPmodel_bio
from h5_helpers import load_h5_to_dict

subject = "5"
input_dir = os.path.join("/home/bernasconi/Documents/Programma/Results/fparam_distribution", "NoNoise", "SyntheticMUAPs", "S"+subject) 
batch = os.listdir(input_dir)
optimized_run = [folder for folder in batch if folder.endswith("[25]")]

file_path = os.path.join(input_dir, optimized_run[0], "result_bio_s{0}.h5".format(subject))
with h5py.File(file_path, 'r') as f:
    tmp = load_h5_to_dict(f)
p_post = tmp['p_post'].flatten()          # fitted parameters (never modified)
R2_original = float(np.squeeze(tmp['ref']['R2']))

print(p_post)
print(R2_original)

# Parameters to test: name -> (index in p, sweep range)
PARAMS = {
    "E1": (5, [0, 20]),
    "E2": (6, [0, 20]),
    "I1": (7, [0, 10]),
    "I2": (8, [0, 10]),
}

# Grid resolution per axis. The number of model runs per pair is N_STEPS**2,
# so 51 -> 2601 runs per heatmap (101 would be 10201).
N_STEPS = 20

# Optional lower limit of the colour scale. Very negative R² values in bad
# regions can wash out the detail near the optimum; set e.g. R2_FLOOR = 0
# to clip them. None uses the full data range.
R2_FLOOR = 0


def param_sweep_2d(ref, name_x, name_y, n_steps=N_STEPS):
    idx_x, range_x = PARAMS[name_x]
    idx_y, range_y = PARAMS[name_y]

    p = p_post.copy()  # work on a copy so the fitted values stay intact
    x_vals = np.linspace(range_x[0], range_x[1], n_steps)
    y_vals = np.linspace(range_y[0], range_y[1], n_steps)
    R2 = np.zeros((n_steps, n_steps))  # rows -> y parameter, columns -> x parameter

    for j, y in enumerate(y_vals):
        for i, x in enumerate(x_vals):
            p[idx_x] = x
            p[idx_y] = y
            _, ref = MEPmodel_bio(p, ref, 0)
            R2[j, i] = ref["R2"]

    # Sanity check: model at the fitted values should reproduce R2_original
    p[idx_x] = p_post[idx_x]
    p[idx_y] = p_post[idx_y]
    _, ref = MEPmodel_bio(p, ref, 0)
    R2_fit = float(np.squeeze(ref["R2"]))
    print(f"{name_x} vs {name_y}: R2_original = {R2_original:.4f}, "
          f"R2 at fitted values = {R2_fit:.4f}")

    # Best R² on the grid (rows -> y, columns -> x)
    j_best, i_best = np.unravel_index(np.nanargmax(R2), R2.shape)
    x_best, y_best = x_vals[i_best], y_vals[j_best]
    R2_best = R2[j_best, i_best]
    print(f"  Best R2 = {R2_best:.4f} at {name_x} = {x_best:.4f}, "
          f"{name_y} = {y_best:.4f}")

    # Heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    vmin = R2_FLOOR if R2_FLOOR is not None else np.nanmin(R2)
    mesh = ax.pcolormesh(x_vals, y_vals, R2, shading="nearest", cmap="viridis",
                         vmin=vmin, vmax=np.nanmax(R2))
    fig.colorbar(mesh, ax=ax, label="R²",
                 extend="min" if R2_FLOOR is not None else "neither")
    ax.plot(p_post[idx_x], p_post[idx_y], "o", markersize=10,
            markerfacecolor="none", markeredgecolor="red", markeredgewidth=2,
            label=f"fitted (R² = {R2_fit:.3f})")
    ax.plot(x_best, y_best, "*", markersize=16, color="red",
            markeredgecolor="white",
            label=f"best (R² = {R2_best:.3f}; {name_x} = {x_best:.2f}, "
                  f"{name_y} = {y_best:.2f})")
    ax.set_xlabel(name_x)
    ax.set_ylabel(name_y)
    ax.set_xlim(range_x)
    ax.set_ylim(range_y)
    ax.set_title(f"Goodness of fit: {name_x} vs {name_y}")
    # Legend below the axes, outside the plot area
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1,
              frameon=False)
    fig.savefig(os.path.join(input_dir, f"{name_x}_{name_y}.png"),
                dpi=150, bbox_inches="tight")

    # Save the raw grid so the plot can be redrawn without rerunning the model
    np.savez(os.path.join(input_dir, f"{name_x}_{name_y}.npz"),
             x=x_vals, y=y_vals, R2=R2, x_name=name_x, y_name=name_y,
             x_fit=p_post[idx_x], y_fit=p_post[idx_y], R2_fit=R2_fit,
             x_best=x_best, y_best=y_best, R2_best=R2_best)

    # plt.show()
    return R2


# All 6 pairs: E1-E2, E1-I1, E1-I2, E2-I1, E2-I2, I1-I2
for name_x, name_y in itertools.combinations(PARAMS, 2):
    param_sweep_2d(tmp["ref"], name_x, name_y)