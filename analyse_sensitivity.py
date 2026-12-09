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
y0 = np.asarray(tmp['ref']['y0'], dtype=float)   # experimental MEP

print(p_post)
print(R2_original)

# Parameters to test: name -> (index in p, sweep range)
PARAMS = {
    "E1": (5, [0, 40]),
    "E2": (6, [0, 40]),
    "I1": (7, [0, 20]),
    "I2": (8, [0, 20]),
}

# Grid resolution per axis. The number of model runs per pair is N_STEPS**2,
# so 51 -> 2601 runs per heatmap (101 would be 10201).
N_STEPS = 20

# Optional lower limit of the colour scale. Very negative R² values in bad
# regions can wash out the detail near the optimum; set e.g. R2_FLOOR = 0
# to clip them. None uses the full data range.
R2_FLOOR = 0

# ---------------------------------------------------------------------------
# Sensitivity-matrix settings
# ---------------------------------------------------------------------------
# Parameters included in the sensitivity matrix: name -> index in p.
# By default the same four as the sweep. Redundancy often involves parameters
# outside the swept set, so consider adding the others, e.g.
#   SENS_PARAMS["k1"] = 0
SENS_PARAMS = {name: idx for name, (idx, _) in PARAMS.items()}

# Optional bounds for the finite differences: name -> (lower, upper).
# Taken from the sweep ranges where available; a step that would leave the
# bounds switches from a central to a one-sided difference.
SENS_BOUNDS = {name: tuple(rng) for name, (_, rng) in PARAMS.items()}

REL_STEP = 0.01   # finite-difference step, relative to the parameter value
CORR_THRESHOLD = 0.95        # |correlation| above this -> likely redundant pair
COLLINEARITY_THRESHOLD = 15  # collinearity index above this -> non-identifiable subset

COLOR_EXP = "0.25"     # experimental MEP: neutral dark gray
COLOR_SIM = "#2a78c4"  # simulated MEP


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------
def run_model(p, ref):
    """Run the model once and return (R2, simulated MEP copy, ref)."""
    _, ref = MEPmodel_bio(p, ref, 0)
    r2 = float(np.squeeze(ref["R2"]))
    # copy, because ref may be reused/overwritten by the next call
    mep = np.array(ref["sim"]["simMEP2"], dtype=float, copy=True)
    return r2, mep, ref


# ---------------------------------------------------------------------------
# 2-D parameter sweep (now also stores the simulated MEPs)
# ---------------------------------------------------------------------------
def param_sweep_2d(ref, name_x, name_y, n_steps=N_STEPS):
    idx_x, range_x = PARAMS[name_x]
    idx_y, range_y = PARAMS[name_y]

    p = p_post.copy()  # work on a copy so the fitted values stay intact
    x_vals = np.linspace(range_x[0], range_x[1], n_steps)
    y_vals = np.linspace(range_y[0], range_y[1], n_steps)
    R2 = np.zeros((n_steps, n_steps))  # rows -> y parameter, columns -> x parameter
    MEP = None                         # (n_y, n_x, *MEP shape), allocated on first run

    for j, y in enumerate(y_vals):
        for i, x in enumerate(x_vals):
            p[idx_x] = x
            p[idx_y] = y
            R2[j, i], mep, ref = run_model(p, ref)
            if MEP is None:
                MEP = np.full((n_steps, n_steps) + mep.shape, np.nan)
            MEP[j, i] = mep

    # Sanity check: model at the fitted values should reproduce R2_original
    p[idx_x] = p_post[idx_x]
    p[idx_y] = p_post[idx_y]
    R2_fit, MEP_fit, ref = run_model(p, ref)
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
    plt.close(fig)

    # Save the raw grid + all simulated MEPs so plots can be redrawn without
    # rerunning the model. MEP[j, i] is the MEP for x_vals[i], y_vals[j].
    npz_path = os.path.join(input_dir, f"{name_x}_{name_y}.npz")
    np.savez_compressed(
        npz_path,
        x=x_vals, y=y_vals, R2=R2, x_name=name_x, y_name=name_y,
        x_fit=p_post[idx_x], y_fit=p_post[idx_y], R2_fit=R2_fit,
        x_best=x_best, y_best=y_best, R2_best=R2_best,
        MEP=MEP, MEP_fit=MEP_fit, y0=y0)

    # MEP figures
    plot_mep_grid(npz_path)
    plot_mep_fit_vs_best(npz_path)
    return R2, MEP


# ---------------------------------------------------------------------------
# MEP plots (work from the saved .npz, so they can be rerun on their own)
# ---------------------------------------------------------------------------
def _time_axis(n):
    # Replace with the real time vector (e.g. in ms) if it is stored in ref
    return np.arange(n)


def plot_mep_grid(npz_path, n_show=5, out_path=None):
    """Small multiples: simulated vs experimental MEP on an n_show x n_show
    subsample of the sweep grid, laid out like the heatmap (x -> columns,
    y increasing upwards)."""
    d = np.load(npz_path)
    x, y, R2, MEP, y0_ = d["x"], d["y"], d["R2"], d["MEP"], d["y0"].ravel()
    x_name, y_name = str(d["x_name"]), str(d["y_name"])
    t = _time_axis(y0_.size)

    ix = np.unique(np.round(np.linspace(0, len(x) - 1, n_show)).astype(int))
    iy = np.unique(np.round(np.linspace(0, len(y) - 1, n_show)).astype(int))

    fig, axes = plt.subplots(len(iy), len(ix), sharex=True, sharey=True,
                             figsize=(2.3 * len(ix), 1.9 * len(iy)),
                             squeeze=False)
    for r, j in enumerate(iy[::-1]):          # top row = largest y
        for c, i in enumerate(ix):
            ax = axes[r, c]
            ax.plot(t, y0_, color=COLOR_EXP, lw=1.2)
            ax.plot(t, MEP[j, i].ravel(), color=COLOR_SIM, lw=1.2)
            ax.set_title(f"R² = {R2[j, i]:.2f}", fontsize=8)
            ax.tick_params(labelsize=7)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == len(iy) - 1:
                ax.set_xlabel(f"{x_name} = {x[i]:.1f}", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{y_name} = {y[j]:.1f}", fontsize=8)

    handles = [plt.Line2D([], [], color=COLOR_EXP, lw=1.5),
               plt.Line2D([], [], color=COLOR_SIM, lw=1.5)]
    fig.legend(handles, ["experimental (y0)", "simulated (simMEP2)"],
               loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Simulated vs experimental MEP across {x_name} × {y_name}",
                 y=1.06)
    fig.tight_layout()
    out_path = out_path or npz_path.replace(".npz", "_MEPgrid.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_mep_fit_vs_best(npz_path, out_path=None):
    """Experimental MEP with the simulation at the fitted values and at the
    best grid point."""
    d = np.load(npz_path)
    x, y, MEP, y0_ = d["x"], d["y"], d["MEP"], d["y0"].ravel()
    x_name, y_name = str(d["x_name"]), str(d["y_name"])
    i_best = int(np.argmin(np.abs(x - d["x_best"])))
    j_best = int(np.argmin(np.abs(y - d["y_best"])))
    t = _time_axis(y0_.size)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(t, y0_, color=COLOR_EXP, lw=2, label="experimental (y0)")
    ax.plot(t, d["MEP_fit"].ravel(), color=COLOR_SIM, lw=2,
            label=f"fitted: {x_name} = {float(d['x_fit']):.2f}, "
                  f"{y_name} = {float(d['y_fit']):.2f} "
                  f"(R² = {float(d['R2_fit']):.3f})")
    ax.plot(t, MEP[j_best, i_best].ravel(), color="#d1653a", lw=2, ls="--",
            label=f"best grid: {x_name} = {x[i_best]:.2f}, "
                  f"{y_name} = {y[j_best]:.2f} "
                  f"(R² = {float(d['R2_best']):.3f})")
    ax.set_xlabel("sample")
    ax.set_ylabel("MEP")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    fig.savefig(out_path or npz_path.replace(".npz", "_MEPfit_vs_best.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Local sensitivity matrix and redundancy (identifiability) analysis
# ---------------------------------------------------------------------------
def sensitivity_matrix(ref, sens_params=SENS_PARAMS, rel_step=REL_STEP,
                       label="", out_dir=input_dir):
    """
    Local sensitivity of the simulated MEP to each parameter around p_post.

    S[:, k] = d simMEP2 / d p_k * scale(p_k) / std(y0)
      -> dimensionless: change of the MEP (in units of the experimental MEP's
         SD) for a 100 % change of the parameter.

    Redundancy diagnostics:
      * importance (delta_msqr): RMS of each column. ~0 -> parameter has no
        effect on the MEP (non-identifiable on its own).
      * |cosine similarity| between columns: ~1 -> the two parameters change
        the MEP in the same (or opposite) way and can compensate each other.
      * parameter correlation from the inverse Fisher matrix (S^T S)^-1:
        |r| ~1 -> estimates of the two parameters are strongly coupled.
      * eigen-decomposition of the normalised S^T S: a near-zero eigenvalue
        means a combination of parameters (its eigenvector) leaves the MEP
        unchanged -> the redundant direction.
      * collinearity index (Brun et al. 2001) for every parameter subset:
        gamma = 1/sqrt(min eigenvalue); gamma > ~10-15 -> subset not
        jointly identifiable.
    """
    names = list(sens_params)
    n_par = len(names)

    r2_nom, mep_nom, ref = run_model(p_post.copy(), ref)
    mep_shape = mep_nom.shape
    y_scale = float(np.std(y0)) or 1.0

    S = np.zeros((mep_nom.size, n_par))
    for k, name in enumerate(names):
        idx = sens_params[name]
        p0 = float(p_post[idx])
        lo, hi = SENS_BOUNDS.get(name, (-np.inf, np.inf))
        # parameter scale: its value, or the range width if it sits at ~0
        if abs(p0) > 1e-12:
            p_scale = abs(p0)
        elif np.isfinite(hi - lo):
            p_scale = hi - lo
        else:
            p_scale = 1.0
        h = rel_step * p_scale

        p_plus, p_minus = p_post.copy(), p_post.copy()
        if p0 - h >= lo and p0 + h <= hi:          # central difference
            p_plus[idx], p_minus[idx] = p0 + h, p0 - h
            _, m_plus, ref = run_model(p_plus, ref)
            _, m_minus, ref = run_model(p_minus, ref)
            dmdp = (m_plus - m_minus).ravel() / (2 * h)
        elif p0 + h <= hi:                          # forward difference
            p_plus[idx] = p0 + h
            _, m_plus, ref = run_model(p_plus, ref)
            dmdp = (m_plus - mep_nom).ravel() / h
        else:                                       # backward difference
            p_minus[idx] = p0 - h
            _, m_minus, ref = run_model(p_minus, ref)
            dmdp = (mep_nom - m_minus).ravel() / h
        S[:, k] = dmdp * p_scale / y_scale

    # --- importance ---------------------------------------------------------
    delta_msqr = np.sqrt(np.mean(S ** 2, axis=0))

    # --- column-normalised matrix (scale-free) -------------------------------
    norms = np.linalg.norm(S, axis=0)
    no_effect = norms < 1e-12
    Sn = np.zeros_like(S)
    Sn[:, ~no_effect] = S[:, ~no_effect] / norms[~no_effect]
    cos_sim = Sn.T @ Sn

    # --- Fisher-information-based parameter correlation ----------------------
    F = S.T @ S
    cond_F = np.linalg.cond(F)
    C = np.linalg.pinv(F)
    sd = np.sqrt(np.abs(np.diag(C)))
    sd[sd == 0] = np.nan
    corr = C / np.outer(sd, sd)

    # --- eigen-analysis: redundant parameter combinations --------------------
    evals, evecs = np.linalg.eigh(Sn.T @ Sn)        # ascending order

    # --- collinearity index for every subset of >= 2 parameters --------------
    collinearity = []
    for size in range(2, n_par + 1):
        for subset in itertools.combinations(range(n_par), size):
            sub = Sn[:, subset]
            lam_min = np.linalg.eigvalsh(sub.T @ sub)[0]
            gamma = np.inf if lam_min <= 1e-12 else 1 / np.sqrt(lam_min)
            collinearity.append(([names[s] for s in subset], gamma))
    collinearity.sort(key=lambda c: -c[1])

    # --- report --------------------------------------------------------------
    lines = [f"Sensitivity analysis {label} (R2 at p_post = {r2_nom:.4f})",
             f"Condition number of S^T S: {cond_F:.3g}", "",
             "Importance (RMS scaled sensitivity):"]
    for k, name in enumerate(names):
        flag = "   <-- no effect on MEP" if no_effect[k] else ""
        lines.append(f"  {name:>6s}: {delta_msqr[k]:.4g}{flag}")
    lines += ["", f"Strongly coupled pairs (|cos| or |corr| > {CORR_THRESHOLD}):"]
    found = False
    for a, b in itertools.combinations(range(n_par), 2):
        if abs(cos_sim[a, b]) > CORR_THRESHOLD or abs(corr[a, b]) > CORR_THRESHOLD:
            lines.append(f"  {names[a]} - {names[b]}: cos = {cos_sim[a, b]:+.3f}, "
                         f"corr = {corr[a, b]:+.3f}")
            found = True
    if not found:
        lines.append("  none")
    lines += ["", "Eigen-analysis of normalised S^T S (smallest first):"]
    for e in range(n_par):
        comp = ", ".join(f"{names[k]} {evecs[k, e]:+.2f}" for k in range(n_par))
        lines.append(f"  lambda = {evals[e]:.3g}: {comp}")
    lines += ["", f"Collinearity index (> {COLLINEARITY_THRESHOLD} -> not jointly identifiable):"]
    for subset, gamma in collinearity:
        flag = "   <-- redundant" if gamma > COLLINEARITY_THRESHOLD else ""
        lines.append(f"  {'-'.join(subset):<20s} gamma = {gamma:.3g}{flag}")
    report = "\n".join(lines)
    print(report)

    tag = f"_{label}" if label else ""
    with open(os.path.join(out_dir, f"sensitivity{tag}.txt"), "w") as fh:
        fh.write(report + "\n")
    np.savez(os.path.join(out_dir, f"sensitivity{tag}.npz"),
             names=np.array(names), S=S, mep_shape=np.array(mep_shape),
             delta_msqr=delta_msqr, cos_sim=cos_sim, corr=corr,
             eigvals=evals, eigvecs=evecs, cond_F=cond_F,
             collinearity_subsets=np.array(["-".join(c[0]) for c in collinearity]),
             collinearity_gamma=np.array([c[1] for c in collinearity]),
             MEP_nominal=mep_nom, y0=y0, p_post=p_post)

    plot_sensitivity(S, names, delta_msqr, cos_sim, corr, evals, evecs,
                     os.path.join(out_dir, f"sensitivity{tag}.png"))
    return S, cos_sim, corr, collinearity


def plot_sensitivity(S, names, delta_msqr, cos_sim, corr, evals, evecs, out_path):
    n_par = len(names)
    colors = [f"C{k}" for k in range(n_par)]     # fixed order, one per parameter
    t = _time_axis(S.shape[0])
    y0_ = y0.ravel()

    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])

    # (a) sensitivity profiles over time, with the experimental MEP for context
    ax = fig.add_subplot(gs[0, :2])
    for k, name in enumerate(names):
        ax.plot(t, S[:, k], color=colors[k], lw=1.5, label=name)
    ax2 = ax.twinx()
    ax2.plot(t, y0_ / (np.max(np.abs(y0_)) or 1), color="0.7", lw=1, zorder=0)
    ax2.set_yticks([])
    ax2.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlabel("sample")
    ax.set_ylabel("scaled sensitivity\n(ΔMEP/SD(y0) per 100 % Δp)")
    ax.set_title("(a) Sensitivity profiles (gray: experimental MEP shape)")
    ax.legend(frameon=False, ncol=min(n_par, 6), loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    # (b) importance
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(names, delta_msqr, color=colors, width=0.6)
    ax.set_title("(b) Importance (RMS sensitivity)")
    ax.spines[["top", "right"]].set_visible(False)

    # (c) cosine similarity  (d) FIM correlation
    for pos, (M, title) in zip(
            [gs[1, 0], gs[1, 1]],
            [(cos_sim, "(c) Sensitivity cosine similarity"),
             (corr, "(d) Parameter correlation (S^T S)^-1")]):
        ax = fig.add_subplot(pos)
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(n_par), names)
        ax.set_yticks(range(n_par), names)
        for a in range(n_par):
            for b in range(n_par):
                val = M[a, b]
                ax.text(b, a, f"{val:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(val) > 0.6 else "black")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (e) eigenvector of the smallest eigenvalue = most redundant direction
    ax = fig.add_subplot(gs[1, 2])
    ax.bar(names, evecs[:, 0], color=colors, width=0.6)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_title(f"(e) Least identifiable combination\n"
                 f"(smallest eigenvalue = {evals[0]:.2g})")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
# 1) Local sensitivity matrix at the fitted parameters
sensitivity_matrix(tmp["ref"], label=f"s{subject}")

# 2) All 6 pairs: E1-E2, E1-I1, E1-I2, E2-I1, E2-I2, I1-I2
for name_x, name_y in itertools.combinations(PARAMS, 2):
    param_sweep_2d(tmp["ref"], name_x, name_y)