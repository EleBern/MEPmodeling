"""
Convert fitted RC->MN weights (I1, I2) into IPSP amplitudes (mV).

The IPSP is the hyperpolarisation that the Renshaw-cell (RC) activity would
cause in a motoneuron sitting at rest with no excitatory input, i.e. the
quantity measured in intracellular recordings of recurrent IPSPs.

Two uses:
  1. ipsp_table(...)           -> worst case, RCs fully active (mRC = 1)
  2. ipsp_from_fit(p, subj)    -> RC activity actually produced by a fitted model
"""
import numpy as np

# Model constants (same as config_model_bio / update_model_bio)
DT, TAU_LIF = 0.1, 10.0
V_REST, E_INH = -65.0, -75.0
TAU_GLY = (1.0, 6.0)      # model['kernel']['tau'][2]
H_GLY = 1.7175            # model['kernel']['h'][2]


def glycine_conductance(mRC, dt=DT, tau=TAU_GLY, h=H_GLY):
    """RC rate -> ginh, same biexponential (2nd-order) kernel and Euler steps as MEPmodel_bio_core."""
    t1, t2 = tau
    v = np.zeros(len(mRC))
    v2 = np.zeros(len(mRC))
    for k in range(len(mRC) - 1):
        dv2 = h * mRC[k] - v2[k] * (t1 + t2) / (t1 * t2) - v[k] / (t1 * t2)
        v[k + 1] = v[k] + v2[k] * dt
        v2[k + 1] = v2[k] + dv2 * dt
    return v


def ipsp_amplitude(ginh, I, dt=DT):
    """Peak hyperpolarisation (mV) of a passive MN at rest for inhibitory weight I (= R*Winh)."""
    Vm, Vmin = V_REST, V_REST
    for g in ginh:
        Vm += dt / TAU_LIF * (V_REST - Vm + I * g * (E_INH - Vm))
        Vmin = min(Vmin, Vm)
    return V_REST - Vmin


def ipsp_sustained(I):
    """Closed form for sustained full RC activity: ginh -> h*tau1*tau2 = 10.3."""
    G = I * H_GLY * TAU_GLY[0] * TAU_GLY[1]
    return (V_REST - E_INH) * G / (1 + G)


def ipsp_table(I_values=(0.01, 0.02, 0.05, 0.1, 0.2, 1.0), durations=(10, 20, None), T=200.0):
    n = int(T / DT)
    print("I       " + "  ".join(f"{('sust.' if d is None else f'{d} ms'):>7}" for d in durations))
    for I in I_values:
        row = []
        for d in durations:
            mRC = np.zeros(n)
            mRC[10:] = 1.0 if d is None else 0.0
            if d is not None:
                mRC[10:10 + int(d / DT)] = 1.0
            row.append(ipsp_amplitude(glycine_conductance(mRC), I))
        print(f"{I:<7g} " + "  ".join(f"{a:7.2f}" for a in row))


def ipsp_from_fit(p, subj, withRC=1):
    """
    IPSP (mV) in MN1 (weight I1) and MN100 (weight I2) caused by the RC activity of a
    fitted model, for every TMS intensity. p is the fitted 12-parameter vector.
    """
    from config_model_bio import config_model_bio
    from MEPmodel_bio import MEPmodel_bio

    ref = config_model_bio(subj, withRC)
    _, ref = MEPmodel_bio(np.asarray(p, float), ref)
    mRC_all = ref["sim"]["mRC_all"]          # [nIntensities x nTime]
    I1, I2 = p[7], p[8]

    print(f"subject {subj}: I1 = {I1:.4g}, I2 = {I2:.4g}  "
          f"(worst case, sustained: {ipsp_sustained(I1):.2f} / {ipsp_sustained(I2):.2f} mV)")
    print(" intensity  peak mRC  IPSP MN1 [mV]  IPSP MN100 [mV]")
    out = []
    for i, inten in enumerate(ref["intensities"]):
        g = glycine_conductance(mRC_all[i])
        a1, a100 = ipsp_amplitude(g, I1), ipsp_amplitude(g, I2)
        out.append((inten, mRC_all[i].max(), a1, a100))
        print(f" {inten:9g}  {mRC_all[i].max():8.2f}  {a1:13.2f}  {a100:15.2f}")
    return np.array(out)


if __name__ == "__main__":
    ipsp_table()