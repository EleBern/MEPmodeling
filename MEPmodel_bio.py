import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
from plot_summary import plot_summary, get_iocurve
from plot_param_panel import plot_param_panel
from plot_TMScondition import plot_TMScondition
from MEPmodel_bio_core import MEPmodel_bio_core
from gen_resistance_mono import gen_resistance_mono
from bio_constraints import (gen_resistance_exp, anchored_R1, RC_TH_FIXED, TMU_FIXED,  # NEW
                             ipsp_sustained_mV, rc_onset_fraction)                       # NEW

# --------- Main function ---------
def MEPmodel_bio(p, ref, plotOn=0):

    ref = update_model_bio(ref, p)
    sim = MEPmodel_bio_core(ref["model"])  # simulation 
    ref = cal_error(ref, sim)
    simMEP = ref["sim"]["simMEP2"]
    try:
        _, _, _, _, ref['gof'] = get_iocurve(simMEP, ref)
    except:
        print("Sigmoid curve_fit failed for all initial guesses.")

    if plotOn:
        plot_param_panel(p, ref)
        # plot_summary(p, ref)

        # idx = len(ref["intensities"]) -1 
        # plot_TMScondition(ref, idx)

    return simMEP, ref


# ==========================================================================
def update_model_bio(ref, p):

    # >>> CHANGED: two parameter sets. "legacy" = the original 7/12 free parameters
    # (unchanged, so old fits reproduce); "constrained" = biological constraints
    # from bio_constraints.py (set by config_model_bio(..., constrained=True)).
    if ref["model"].get("paramset", "legacy") == "constrained":
        R_vec, Wexc, RWinh, RCth, Tmu, AMPAw = _params_constrained(ref["model"], p)
    else:
        R_vec, Wexc, RWinh, RCth, Tmu, AMPAw = _params_legacy(ref["model"], p)
    # <<< CHANGED

    # ----- membrane resistances of MNs -----
    ref["model"]["R"] = R_vec

    # ----- Wexc (MNs -> RC) -----
    ref["model"]["Wexc"] = Wexc

    # ----- R*Winh (RC->MNs) -----
    ref["model"]["RWinh"] = RWinh

    # ----- RC sigmoid -----
    ref["model"]["rc"] = RC_setting(RCth)

    # ----- MUAP -----
    ref["model"]["Tmu"] = Tmu

    # ----- DI-waves -----
    ref["model"]["AMPAweight"] = AMPAw
    ref["model"]["DIwaveConv"] = (
        ref["model"]["DIwaveConv_AMPA"] * ref["model"]["AMPAweight"]
        + ref["model"]["DIwaveConv_NMDA"] * (1 - ref["model"]["AMPAweight"])
    )

    # ----- Motor neuron -----
    ref["model"]["tauLIF"] = 10
    ref["model"]["Eexc"] = 0
    ref["model"]["Einh"] = -75
    ref["model"]["V_rest"] = -65
    ref["model"]["V_thr"] = -55
    ref["model"]["T_ref"] = 2
    ref["model"]["fastAChRweight"] = 0.5

    # >>> NEW: physiological read-outs of the current parameters (for reporting)
    m = ref["model"]
    I_max = float(np.max(m["RWinh"]))
    E_mean = float(np.mean(m["Wexc"]))
    m["derived"] = {
        "R_MN1": float(m["R"][0]),
        "R_MN100": float(m["R"][-1]),
        "rho": float(m["R"][0] / m["R"][-1]) if m["R"][-1] > 0 else np.inf,
        "IPSP_sustained_mV": float(ipsp_sustained_mV(I_max, m)),
        "RC_onset_fraction": float(rc_onset_fraction(E_mean, m["rc"]["v_thr"], m))
        if m["withRC"] else np.nan,
    }
    # <<< NEW

    return ref


# ==========================================================================
# >>> NEW: parameter mapping, original parameter set (behaviour unchanged)
def _params_legacy(model, p):
    if model["withRC"] == 0:
        R, E1, E2, I1, I2, RCth, Tmu, AMPAw = p[0:5], 0, 0, 0, 0, 10, p[5], p[6]
    else:
        R, E1, E2, I1, I2, RCth, Tmu, AMPAw = p[0:5], p[5], p[6], p[7], p[8], p[9], p[10], p[11]
    return (gen_resistance_mono(R), np.linspace(E1, E2, 100), np.linspace(I1, I2, 100),
            RCth, Tmu, AMPAw)


# >>> NEW: parameter mapping, biologically constrained parameter set
def _params_constrained(model, p):
    """
    p is read by name (model["boundarytext"]):
        withRC = 1: [R1 or theta, rho, E, I, AMPAw]
        withRC = 0: [R1 or theta, rho, AMPAw]
    theta = intensity (x RMT) at which MN1 starts firing -> R1 by bisection (RMT anchor).
    RCth and Tmu are fixed; E and I are one value for the whole pool.
    """
    q = dict(zip(model["boundarytext"], np.asarray(p, float)))
    AMPAw = q["AMPAw"]

    if "theta" in q:
        R1 = anchored_R1(model, q["theta"], AMPAw)
        if not np.isfinite(R1):          # MN1 cannot be recruited at all -> largest R tried
            R1 = 1e3
    else:
        R1 = q["R1"]
    R_vec = gen_resistance_exp(R1, q["rho"])

    if model["withRC"]:
        Wexc = np.full(100, q["E"])
        RWinh = np.full(100, q["I"])
        RCth = RC_TH_FIXED
    else:
        Wexc = np.zeros(100)
        RWinh = np.zeros(100)
        RCth = 10
    return R_vec, Wexc, RWinh, RCth, TMU_FIXED, AMPAw
# <<< NEW


# ==========================================================================
# Renshaw cell population params
def RC_setting(p):

    rc = {}

    # RC sigmoid function
    rc["r"] = 10
    rc["v_thr"] = p
    rc["fmax"] = 1

    # synaptic kernel (RC->MN, Glycine receptor)
    taur = 1
    tauf = 6
    rc["tau1"] = taur * tauf / (taur + tauf)
    rc["tau2"] = tauf
    rc["h"] = (rc["tau2"] - rc["tau1"]) / rc["tau1"] / rc["tau2"]

    return rc


# ==========================================================================
def _shift_and_scale(t, simMEP, t0, y0, axonalDelay):
    """
    Shift the simulated MEPs by `axonalDelay` ms, resample them on t0 (zero outside
    the simulated range) and scale them to the maximum of the measured MEPs.
    """
    f_interp = interp1d(
        t + axonalDelay,
        simMEP,
        axis=0,
        kind="linear",
        bounds_error=False,
        fill_value=0
    )
    simMEP = f_interp(t0)

    # normalization
    if np.max(simMEP) > 0:
        simMEP2 = simMEP / np.max(simMEP) * np.max(y0)
    else:
        simMEP2 = simMEP

    return simMEP2

def fit_axonal_delay(t, simMEP, t0, y0, bounds=(0.0, 30.0), grid_step=None):
    """
    Axonal delay [ms] that minimises the sum of squared errors between the
    shifted, normalised simulated MEPs and the measured MEPs, over all TMS
    intensities at once. This is equivalent to maximising R2.

    The error is multimodal in the shift (one local minimum per MEP lobe), so
    a coarse grid over the fixed `bounds` first locates the global minimum,
    and a bounded Brent search then refines it within +/- one grid step.
    `bounds` must not depend on the model parameters, otherwise the result is
    no longer a continuous function of them.
    """
    if grid_step is None:
        grid_step = t[1] - t[0]

    def sse(shift):
        return np.sum((y0 - _shift_and_scale(t, simMEP, t0, y0, shift)) ** 2)

    grid = np.arange(bounds[0], bounds[1] + 0.5 * grid_step, grid_step)
    i_best = int(np.argmin([sse(s) for s in grid]))

    lo = max(bounds[0], grid[i_best] - grid_step)
    hi = min(bounds[1], grid[i_best] + grid_step)
    res = minimize_scalar(sse, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-4})
    return res.x


def cal_error(ref, sim, delay_bounds=(0.0, 30.0)):

    y0 = ref["y0"]
    t0 = ref["t0"]

    simMEP = sim["simMEP"].T
    t = sim["t"]

    # ----- axonal delay: shift that minimises the error over all intensities -----
    axonalDelay = fit_axonal_delay(t, simMEP, t0, y0, bounds=delay_bounds)

    # ----- shifted, interpolated and normalised simulated MEPs -----
    simMEP2 = _shift_and_scale(t, simMEP, t0, y0, axonalDelay)

    error = np.ravel(simMEP2, order="F") - np.ravel(y0, order="F")

    NRMSD = (
        np.linalg.norm(y0 - simMEP2)
        / np.sqrt(len(t0))
        / (np.max(y0) - np.min(y0))
    )

    R2 = 1 - np.sum((y0 - simMEP2) ** 2) / np.sum((y0 - np.mean(y0)) ** 2)

    ref["NRMSD"] = NRMSD
    sim["simMEP2"] = simMEP2
    ref["model"]["axonalDelay"] = axonalDelay
    ref["R2"] = R2
    ref["error"] = error
    ref["sim"] = sim

    return ref