import os
import h5py
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from h5_helpers import load_h5_to_dict

# >>> CHANGED: settings in one place (file name now a setting, not hard-coded in the loop)
ROOT = "/home/bernasconi/Documents/Programma/Results/Reducing_params"
SUBJECTS = np.linspace(1, 11).astype(np.int32)
RESULT_FILE = "result_s{0}_anchored_Ihand.h5"   # name written by config_model_bio(constrained=True)
THRESHOLD = 0.5                                  # keep fits with R2 above this

# Used only if a result file does not store ref["model"]["boundarytext"] / ["boundary"]
DEFAULT_NAMES = {
    5:  ["theta", "rho", "E", "I", "AMPAw"],           # constrained, with RC
    3:  ["theta", "rho", "AMPAw"],                     # constrained, no RC
    12: ["R1", "R2", "R3", "R4", "R5", "E1", "E2", "I1", "I2", "RC.th", "MU.T", "AMPAw"],  # legacy
    7:  ["R1", "R2", "R3", "R4", "R5", "MU.T", "AMPAw"],                                  # legacy, no RC
}
# Physiological read-outs saved by update_model_bio in ref["model"]["derived"]
DERIVED = ["R_MN1", "R_MN100", "rho", "IPSP_sustained_mV", "RC_onset_fraction"]
# <<< CHANGED


# >>> NEW: helpers ------------------------------------------------------------
def _to_str_list(x):
    """boundarytext as stored in h5 (bytes, numpy array or list) -> list of str."""
    if x is None:
        return None
    out = []
    for s in np.atleast_1d(x).ravel():
        out.append(s.decode() if isinstance(s, (bytes, np.bytes_)) else str(s))
    return out


def load_batch(input_dir, result_file):
    """Read every fit in input_dir/<run>/<result_file> into one table (one row per fit)."""
    rows, names, bounds = [], None, None
    runs = sorted(d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d)))
    for run in runs:
        file_path = os.path.join(input_dir, run, result_file)
        if not os.path.isfile(file_path):
            print(f"  skipped (no result file): {file_path}")
            continue
        with h5py.File(file_path, "r") as f:
            tmp = load_h5_to_dict(f)
        p = np.asarray(tmp["p_post"], float).flatten()
        model = tmp["ref"].get("model", {})

        # parameter names and bounds from the file itself, so the order can't be mixed up
        run_names = _to_str_list(model.get("boundarytext")) or DEFAULT_NAMES.get(len(p))
        if run_names is None or len(run_names) != len(p):
            raise ValueError(f"{file_path}: {len(p)} parameters, but names are {run_names}")
        if names is None:
            names = run_names
            bounds = np.asarray(model["boundary"], float) if "boundary" in model else None
        elif run_names != names:
            raise ValueError(f"{file_path}: parameter set {run_names} differs from {names}")

        row = dict(zip(names, p))
        row["R2"] = float(np.asarray(tmp["ref"]["R2"]).ravel()[0])
        derived = model.get("derived", {}) or {}
        for k in DERIVED:
            if k in derived:
                row["derived_" + k] = float(np.asarray(derived[k]).ravel()[0])
        rows.append(row)

    return pd.DataFrame(rows), names, bounds


def boxplot_grid(df, cols, bounds_by_name, title, path):
    """One boxplot per column, y-axis = search bounds where known."""
    n = len(cols)
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3.5 * nrow), squeeze=False)
    for ax, c in zip(axs.flat, cols):
        ax.boxplot([df[c].values], tick_labels=[c.replace("derived_", "")])
        if c in bounds_by_name:
            lo, hi = bounds_by_name[c]
            if hi > lo:                               # fixed parameters (lo == hi) keep autoscale
                pad = 0.05 * (hi - lo)
                ax.set_ylim([lo - pad, hi + pad])
                ax.axhline(lo, color="grey", lw=0.5, ls="--")
                ax.axhline(hi, color="grey", lw=0.5, ls="--")
    for ax in axs.flat[n:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
# <<< NEW ---------------------------------------------------------------------


for sbj in SUBJECTS:
    subject = str(sbj)
    input_dir = os.path.join(ROOT, "SyntheticMUAPs", "S" + subject)
    output_dir = os.path.join(ROOT, "SyntheticMUAPs")

    # >>> CHANGED: parameters read by name instead of fixed positions p[0] ... p[11]
    df, names, bounds = load_batch(input_dir, RESULT_FILE.format(subject))
    n_total = len(df)
    bounds_by_name = {} if bounds is None else {n: tuple(b) for n, b in zip(names, bounds)}
    derived_cols = [c for c in df.columns if c.startswith("derived_")]
    # <<< CHANGED

    plt.figure()
    plt.title("S{0} - Coefficient of determination distribution".format(subject))
    plt.boxplot(df["R2"].values, tick_labels=["R²"])
    plt.savefig(os.path.join(output_dir, "coeff_determination_S{0}.png".format(subject)))
    # plt.show()

    # >>> CHANGED (bug fix): one mask, computed before any array is filtered.
    # The old code filtered coeff_determination first and then reused it to
    # filter the parameters, so the parameter mask came from the wrong array.
    df = df[df["R2"] > THRESHOLD].reset_index(drop=True)
    # <<< CHANGED

    print("Out of {0} simulations, {1} had a R² > {2}".format(n_total, len(df), THRESHOLD))
    if len(df) < 2:
        print("  too few fits left for distributions/correlations, subject skipped")
        continue

    # >>> CHANGED: one panel per fitted parameter, y-limits = its search bounds
    boxplot_grid(df, names, bounds_by_name,
                 "S{0} - Fitted parameters distribution".format(subject),
                 os.path.join(output_dir, "param_distribution_S{0}.png".format(subject)))

    # zoomed in: same panels without the bounds as y-limits
    boxplot_grid(df, names, {},
                 "S{0} - Fitted parameters distribution (zoom)".format(subject),
                 os.path.join(output_dir, "param_distribution_zoom_S{0}.png".format(subject)))

    # >>> NEW: physiological read-outs (R of MN1/MN100, IPSP in mV, RC onset fraction)
    if derived_cols:
        boxplot_grid(df, derived_cols, {},
                     "S{0} - Derived quantities".format(subject),
                     os.path.join(output_dir, "derived_distribution_S{0}.png".format(subject)))
        print(df[derived_cols].describe().round(3).to_string())
    # <<< CHANGED / NEW

    # Correlation between parameters
    # >>> CHANGED: fixed parameters (zero variance) are left out; they have no correlation
    varying = [c for c in names if df[c].std() > 0]
    correlation_matrix = df[varying].corr()
    # <<< CHANGED

    # Remove upper half of correlation matrix for plot
    mask = np.zeros_like(correlation_matrix, dtype=bool)
    mask[np.triu_indices_from(mask)] = True
    correlation_matrix[mask] = np.nan

    # Plot correlation matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5,
                vmin=-1, vmax=1)                                   # CHANGED: fixed colour scale
    plt.title("S{0} - Correlation Heatmap".format(subject))
    plt.savefig(os.path.join(output_dir, "correlation_S{0}.png".format(subject)))
    # plt.show()
    plt.close("all")