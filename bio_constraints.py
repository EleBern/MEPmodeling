"""
NEW FILE - biological constraints for the bio MEP model (target muscle: human FDI).

Every number below is either taken from the literature or derived from the
model's own equations; see the constraint summary for the references.

    Parameter   Constraint                                  Basis
    ---------   -----------------------------------------   ------------------------------------------
    R           exponential profile, rho = R(1)/R(100)      cat input resistance spans ~6x (0.8-5.1 MOhm);
                in [3, 10]; R(1) free or anchored to RMT    same pattern in macaque; size principle
    theta       MN1 starts firing at 0.85-1.0 x RMT         definition of RMT (model-derived)
    RCth        fixed (low -> graded RC response)           trades off with E; RC output graded (Hultborn 1979)
    E           one value; E/RCth in [0.44, 8.8]            RCs switch on after ~1-20 % of pool fired
    I           one value; [0, 0.02] (IPSP <~ 1 mV)         recurrent IPSPs small/absent in primate hand MNs
                or [0, 0.1] (cat hindlimb, <~ 5 mV)         (Edgley 2021); cat 0.9-2.5 mV (Hultborn 1988)
    Tmu         fixed = T_ref (2 ms)                        FDI doublets at high TMS intensity (Day 1989)
    AMPAw       [0, 1]                                      fast/slow excitation balance
"""
import numpy as np

# ------------------------------------------------------------------ fixed values
RC_TH_FIXED = 2.0   # RC threshold; fixed because it trades off almost exactly with E
TMU_FIXED = 2.0     # ms; equal to T_ref, so no motor-unit spike is discarded (doublets kept)

# ------------------------------------------------------------------ bounds
RHO_BOUNDS = (3.0, 10.0)          # R(MN1) / R(MN100)
R1_BOUNDS = (0.1, 50.0)           # R(MN1) when not anchored to RMT (same scale as old sum(p[0:5]))
THETA_BOUNDS = (0.85, 1.0)        # intensity (x RMT) at which MN1 starts firing
E_OVER_RCTH = (0.44, 8.8)         # RC switch-on after ~20 % ... ~1 % of the pool has fired
E_BOUNDS = (E_OVER_RCTH[0] * RC_TH_FIXED, E_OVER_RCTH[1] * RC_TH_FIXED)
I_BOUNDS = {
    "hand": (0.0, 0.02),          # IPSP <~ 1 mV: primate intrinsic hand motoneurons
    "hindlimb": (0.0, 0.1),       # IPSP <~ 5 mV: upper end of cat hindlimb values
}
AMPAW_BOUNDS = (0.0, 1.0)


# ------------------------------------------------------------------ resistance profile
def gen_resistance_exp(R1, rho, n_mn=100):
    """Exponential resistance profile R(n) = R1 * rho**(-(n-1)/(n_mn-1)); R(1)=R1 > ... > R(100)=R1/rho."""
    n = np.arange(n_mn)
    return R1 * rho ** (-n / (n_mn - 1))


# ------------------------------------------------------------------ RMT anchor for R(1)
def diwave_at_ratio(model, ratio, AMPAw):
    """
    Excitatory conductance for a TMS intensity of `ratio` x RMT, interpolated linearly
    (per time sample) between the simulated intensities. Linear extrapolation outside
    the simulated range; this is an approximation, check it if RMT lies outside it.
    """
    x = np.asarray(model["intensity_ratio"], float)          # intensities / RMT
    order = np.argsort(x)
    x = x[order]
    gA = np.asarray(model["DIwaveConv_AMPA"])[order]
    gN = np.asarray(model["DIwaveConv_NMDA"])[order]
    if len(x) == 1:
        w, j = 0.0, 0
    else:
        j = int(np.clip(np.searchsorted(x, ratio) - 1, 0, len(x) - 2))
        w = (ratio - x[j]) / (x[j + 1] - x[j])
    def interp(g):
        if len(x) == 1:
            return g[0]
        return (1 - w) * g[j] + w * g[j + 1]
    g = interp(gA) * AMPAw + interp(gN) * (1 - AMPAw)
    return np.clip(g, 0, None)


def _fires(Rs, g, model):
    """Does a LIF neuron (core equations, no inhibition) with resistance Rs reach threshold?"""
    dt, tau = model["dt"], model["tauLIF"]
    V_rest, V_thr, Eexc = model["V_rest"], model["V_thr"], model["Eexc"]
    Vm = np.full(len(Rs), float(V_rest))
    fired = np.zeros(len(Rs), bool)
    for gt in g[:-1]:
        Vm = Vm + dt / tau * (V_rest - Vm + Rs * gt * (Eexc - Vm))
        fired |= Vm > V_thr
    return fired


def threshold_resistance(g, model, R_lo=1e-3, R_hi=1e3, n_grid=61, n_refine=2):
    """Smallest R at which the conductance waveform g makes a resting MN fire (np.inf if none)."""
    Rs = np.logspace(np.log10(R_lo), np.log10(R_hi), n_grid)
    f = _fires(Rs, g, model)
    if not f.any():
        return np.inf
    k = int(np.argmax(f))
    if k == 0:
        return Rs[0]
    lo, hi = Rs[k - 1], Rs[k]
    for _ in range(n_refine):
        Rs = np.linspace(lo, hi, 32)
        f = _fires(Rs, g, model)
        k = int(np.argmax(f))
        lo, hi = Rs[max(k - 1, 0)], Rs[k]
    return hi


def anchored_R1(model, theta, AMPAw):
    """R(MN1) such that MN1 just starts firing at theta x RMT."""
    return threshold_resistance(diwave_at_ratio(model, theta, AMPAw), model)


# ------------------------------------------------------------------ reporting helpers
def ipsp_sustained_mV(I, model):
    """IPSP (mV) at rest for RC->MN weight I with the RCs fully and permanently active."""
    tau = np.asarray(model["kernel"]["tau"], float)[2]
    h = float(np.asarray(model["kernel"]["h"]).ravel()[2])
    G = I * h * tau[0] * tau[1]
    return (model["V_rest"] - model["Einh"]) * G / (1 + G)


def rc_onset_fraction(E, RCth, model):
    """Fraction of the pool that must fire synchronously once to reach the RC threshold."""
    if E <= 0:
        return np.inf
    tau = np.asarray(model["kernel"]["tau"], float)
    h = np.asarray(model["kernel"]["h"], float).ravel()
    dt, n = model["dt"], int(100 / model["dt"])
    v = np.zeros((2, n)); v2 = np.zeros((2, n))
    for k in range(n - 1):
        inp = 1.0 if k == 0 else 0.0                          # one step of mMN = 1
        dv2 = h[:2] * inp - v2[:, k] * (tau[:2, 0] + tau[:2, 1]) / (tau[:2, 0] * tau[:2, 1]) \
              - v[:, k] / (tau[:2, 0] * tau[:2, 1])
        v[:, k + 1] = v[:, k] + v2[:, k] * dt
        v2[:, k + 1] = v2[:, k] + dv2 * dt
    w = model["fastAChRweight"]
    peak = np.max(v[0] * w + v[1] * (1 - w))                   # ~0.114 with the current kernels
    return (RCth / 100) / (E * peak)