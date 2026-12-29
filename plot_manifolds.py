"""
For each subject, load every fit in ROOT/SyntheticMUAPs/S<subj>/<run>/<RESULT_FILE> and make:

  1. traces_S<subj>.png    all simulated MEPs (ref['sim']['simMEP2'], transparent red)
                           over the recorded MEP (ref['y0'], black), one figure per
                           subject, intensities stacked with a vertical offset
  2. manifold_S<subj>.png  3D scatter of the fitted (E, I, theta), coloured by R2,
                           with a quadratic surface theta = f(E, I) fitted through the points
"""
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from h5_helpers import load_h5_to_dict

# ----------------------------------------------------------------- settings
ROOT = "/home/bernasconi/Documents/Programma/Results/Reducing_params"
SUBJECTS = np.arange(1, 11).astype(int)
RESULT_FILE = "result_s{0}_anchored_Ihand.h5"
R2_THRESHOLD = None       # None = use every fit; e.g. 0.5 = only fits with R2 > 0.5
MANIFOLD_AXES = ("E", "I", "rho")   # x, y, z; "theta" falls back to "R1" for non-anchored fits
SHOW = False              # True opens the figures (the 3D plot can then be rotated)


# ----------------------------------------------------------------- loading
def _as_str(x):
    """Text from .h5 (bytes, numpy bytes, 0-d array) -> str."""
    if isinstance(x, np.ndarray):
        x = x.item() if x.size == 1 else x.ravel()[0]
    return x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x)


def _as_str_list(x):
    return None if x is None else [_as_str(s) for s in np.atleast_1d(x).ravel()]


def load_fits(input_dir, result_file):
    """All fits of one subject: parameters by name, R2, simulated and recorded traces."""
    fits = []
    runs = sorted(d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d)))
    for run in runs:
        path = os.path.join(input_dir, run, result_file)
        if not os.path.isfile(path):
            print(f"  skipped (no result file): {path}")
            continue
        with h5py.File(path, "r") as f:
            tmp = load_h5_to_dict(f)
        ref = tmp["ref"]
        model = ref.get("model", {})
        p = np.asarray(tmp["p_post"], float).ravel()
        names = _as_str_list(model.get("boundarytext"))
        if names is None or len(names) != len(p):
            raise ValueError(f"{path}: cannot match {len(p)} parameters to names {names}")
        fits.append({
            "run": run,
            "params": dict(zip(names, p)),
            "bounds": (dict(zip(names, np.asarray(model["boundary"], float)))
                       if "boundary" in model else {}),
            "R2": float(np.asarray(ref["R2"]).ravel()[0]),
            "t0": np.asarray(ref["t0"], float).ravel(),
            "y0": np.asarray(ref["y0"], float),                 # [nTime x nIntensities]
            "sim": np.asarray(ref["sim"]["simMEP2"], float),    # [nTime x nIntensities]
            "intensities": np.asarray(ref["intensities"], float).ravel(),
        })
    return fits


# ----------------------------------------------------------------- 1. traces
def plot_traces(fits, subject, out_path):
    t0, y0, intens = fits[0]["t0"], fits[0]["y0"], fits[0]["intensities"]
    for f in fits[1:]:
        if f["y0"].shape != y0.shape or not np.allclose(f["y0"], y0):
            print(f"  warning: recorded MEP of {f['run']} differs from {fits[0]['run']}")

    n_int = y0.shape[1]
    space = (np.max(y0) - np.min(y0)) / 2               # same stacking as plot_summary
    offsets = np.arange(1, n_int + 1) * space
    alpha = float(np.clip(3.0 / len(fits), 0.03, 0.5))   # ~0.03 for 100 traces

    fig, ax = plt.subplots(figsize=(6, 1.2 + 0.9 * n_int))
    for f in fits:
        ax.plot(t0, f["sim"] + offsets, color="r", alpha=alpha, linewidth=0.8)
    ax.plot(t0, y0 + offsets, color="k", linewidth=1.5, linestyle='--')

    for i in range(n_int):
        ax.text(t0[0] - 0.5, offsets[i], f"{intens[i]:g}%", fontsize=8, ha="right", va="center")
    r2 = np.array([f["R2"] for f in fits])
    ax.set_title(f"S{subject}: {len(fits)} simulated MEPs (red) vs recorded (black)\n"
                 f"R² median {np.median(r2):.2f} [{r2.min():.2f}, {r2.max():.2f}]", fontsize=10)
    ax.set_xlabel("Time (ms)")
    ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.set_xlim([t0[0] - 3, t0[-1]])

    # 1 mV (or smaller) scale bar
    bar = 1.0 if np.max(y0) > 1 else max(np.round(np.max(y0) / 2, 1), 0.1)
    top = offsets[-1] + np.max(y0)
    ax.plot([t0[-1] - 1, t0[-1] - 1], [top - bar, top], "k", linewidth=1.5)
    ax.text(t0[-1] - 1.5, top - bar / 2, f"{bar:g} mV", fontsize=8, ha="right", va="center")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    return fig


# ----------------------------------------------------------------- 2. manifold
def plot_manifold(fits, subject, out_path, axes=MANIFOLD_AXES):
    names = fits[0]["params"].keys()
    axes = [a if a in names else ("R1" if a == "theta" and "R1" in names else a) for a in axes]
    missing = [a for a in axes if a not in names]
    if missing:
        print(f"  manifold skipped: parameters {missing} not in this fit ({list(names)})")
        return None

    X = np.array([[f["params"][a] for a in axes] for f in fits])   # [nFits x 3]
    r2 = np.array([f["R2"] for f in fits])
    bounds = fits[0]["bounds"]

    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=r2, cmap="viridis", s=25,
                    depthshade=False, edgecolors="k", linewidths=0.3)
    fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1, label="R²")

    # quadratic surface z = f(x, y) through the fitted points (needs >= 6 points)
    title_extra = ""
    if len(X) >= 6 and np.ptp(X[:, 0]) > 0 and np.ptp(X[:, 1]) > 0:
        x, y, z = X[:, 0], X[:, 1], X[:, 2]
        A = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        ss_res = np.sum((z - A @ coef) ** 2)
        ss_tot = np.sum((z - z.mean()) ** 2)
        surf_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        gx, gy = np.meshgrid(np.linspace(x.min(), x.max(), 30), np.linspace(y.min(), y.max(), 30))
        gz = (coef[0] + coef[1] * gx + coef[2] * gy + coef[3] * gx ** 2
              + coef[4] * gx * gy + coef[5] * gy ** 2)
        if axes[2] in bounds and bounds[axes[2]][1] > bounds[axes[2]][0]:
            gz = np.clip(gz, *bounds[axes[2]])
        ax.plot_surface(gx, gy, gz, color="grey", alpha=0.25, linewidth=0)
        title_extra = f"\nquadratic surface {axes[2]} = f({axes[0]}, {axes[1]}): R² = {surf_r2:.2f}"
        print(f"  manifold surface fit R2 = {surf_r2:.3f}")

    # axis limits = search bounds where available
    for setlim, a in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), axes):
        if a in bounds and bounds[a][1] > bounds[a][0]:
            setlim(bounds[a])
    ax.set_xlabel(axes[0]); ax.set_ylabel(axes[1]); ax.set_zlabel(axes[2])
    ax.set_title(f"S{subject}: fitted parameters ({len(fits)} fits){title_extra}", fontsize=10)
    ax.view_init(elev=22, azim=-55)
    fig.tight_layout()
    plt.show()
    fig.savefig(out_path, dpi=200)
    return fig


# ----------------------------------------------------------------- main
for sbj in SUBJECTS:
    subject = str(sbj)
    input_dir = os.path.join(ROOT, "SyntheticMUAPs", "S" + subject)
    output_dir = os.path.join(ROOT, "SyntheticMUAPs")

    fits = load_fits(input_dir, RESULT_FILE.format(subject))
    n_total = len(fits)
    if R2_THRESHOLD is not None:
        fits = [f for f in fits if f["R2"] > R2_THRESHOLD]
    print(f"S{subject}: {len(fits)} of {n_total} fits used")
    if not fits:
        continue

    plot_traces(fits, subject, os.path.join(output_dir, f"traces_S{subject}.png"))
    plot_manifold(fits, subject, os.path.join(output_dir, f"manifold_S{subject}.png"))

    if SHOW:
        plt.show()
    plt.close("all")