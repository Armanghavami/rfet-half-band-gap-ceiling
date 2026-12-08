#!/usr/bin/env python3
"""
Paper 2: drive ceiling of a doping-free ambipolar (reconfigurable) Schottky FET.

The contact barrier obeys phi_n + phi_p = Eg, so the slower branch faces max(phi_n, phi_p) >= Eg/2.
With equal electron and hole tunnelling masses the slower branch is fastest at phi_n = phi_p = Eg/2
(by symmetry), so the n-mode current with phi_n = Eg/2 is the CEILING of min(I_n, I_p) over all contacts.

Model: three-gate RFET (program gates over both junctions at V_P = V_DD, control gate in the middle),
1D screening-length electrostatics, two-band (Kane) WKB, ballistic Landauer per um of width,
ideal gate coupling alpha = 1, no mobile charge (on-state optimistic). Every choice makes I_on larger,
so the result is an upper bound for the given lambda.

Window for a logic device: I_off <= 100 nA/um and I_on/I_off >= 1e4 inside a V_DD gate swing
(threshold set freely by the control-gate work function).
Per-device penalties vs a CMOS reference (0.7 V, 1 mA/um), same C per um:
  P_ED = (V/0.7)^3 * (1 mA/um / I_on(V)),   minimised over V_DD.
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rfet_twoband import band_profile, best_window, lambda_gaa, KT, HBAR, M0, Q, H  # noqa: E402

MATS = {  # Eg (eV), tunnelling mass (m0) baseline, sensitivity masses
    "Ge":   {"Eg": 0.66, "m": 0.10, "m_sens": (0.05, 0.20)},
    "SiGe": {"Eg": 0.95, "m": 0.15, "m_sens": (0.10, 0.25)},
    "Si":   {"Eg": 1.12, "m": 0.20, "m_sens": (0.15, 0.30)},
    "WSe2": {"Eg": 1.30, "m": 0.35, "m_sens": (0.25, 0.45)},
}
LAMS = [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]
VDDS = [round(v, 2) for v in np.arange(0.5, 1.51, 0.1)]
VCG = np.round(np.arange(-1.5, 2.51, 0.05), 3)
CMOS_V, CMOS_I = 0.7, 1.0e-3


def current(phi_n, VD, VP, VCG_, lam, m, Eg, dE=0.004):
    dx = min(1.0, lam / 8.0)
    seg = (max(8.0, 5 * lam), max(15.0, 6 * lam), max(8.0, 5 * lam))
    x, Ec, Ev = band_profile(phi_n, VD, VP, VCG_, lam, 1.0, Eg, seg=seg, dx=dx)
    umax = np.sqrt(max(0.36, VP + 0.3))
    U = np.linspace(0.0, umax, 25); du = U[1] - U[0]
    Emin = max(-VD - 12 * KT, float(Ev.min()) - 0.4)
    Emax = 12 * KT + max(0.0, float(Ec.max()))
    E = np.arange(Emin, Emax, dE)
    w = 1 / (1 + np.exp(np.clip(E / KT, -700, 700))) - 1 / (1 + np.exp(np.clip((E + VD) / KT, -700, 700)))
    keep = np.abs(w) > 1e-30
    E, w = E[keep], w[keep]
    kfac = np.sqrt(2 * m * M0 * Q) / HBAR * 1e-9
    Et = U ** 2
    Ecp = Ec[None, None, :] + Et[None, :, None]
    Evp = Ev[None, None, :] - Et[None, :, None]
    EE = E[:, None, None]
    gap = (EE < Ecp) & (EE > Evp)
    prod = np.where(gap, (Ecp - EE) * (EE - Evp) / (Ecp - Evp), 0.0)
    T = np.exp(-2 * np.trapezoid(kfac * np.sqrt(prod), dx=dx, axis=2))
    modes = np.sqrt(2 * m * M0 * Q) / (np.pi * HBAR)
    MT = (T.sum(axis=1) - 0.5 * (T[:, 0] + T[:, -1])) * du * modes
    return (2 * Q / H) * Q * np.sum(MT * w) * dE * 1e-6


def job(a):
    tag, phi, Eg, m, lam, Vdd, VP = a
    I = np.array([current(phi, Vdd, VP, v, lam, m, Eg) for v in VCG])
    b = best_window(VCG, I, Vdd, 1e-7, 1e4)
    return {"tag": tag, "phi": phi, "Eg": Eg, "m": m, "lam": lam, "Vdd": Vdd, "VP": VP,
            "Ion": None if b is None else b[1], "Ioff": None if b is None else b[2],
            "V_off": None if b is None else b[0], "Imax": float(I.max())}


def jobs_list():
    J = []
    for name, p in MATS.items():
        Eg = p["Eg"]
        for lam in LAMS:
            for V in VDDS:
                J.append((name, Eg / 2, Eg, p["m"], lam, V, V))
        for ms in p["m_sens"]:
            for lam in LAMS:
                for V in (0.7, 0.9, 1.1, 1.3):
                    J.append((f"{name}_m{ms}", Eg / 2, Eg, ms, lam, V, V))
    for lam in LAMS:   # Ge with the published low electron barrier (sum rule ignored)
        for V in VDDS:
            J.append(("Ge_pub0.27", 0.27, 0.66, 0.10, lam, V, V))
        for V in (0.7, 0.9, 1.1, 1.3):  # Ge with an extra static program-gate bias
            J.append(("Ge_VPplus0.5", 0.33, 0.66, 0.10, lam, V, V + 0.5))
    return J


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "ceiling_map_raw.json")
    J = jobs_list()
    J.sort(key=lambda a: a[4])  # small lambda first (slowest)
    print(len(J), "jobs", flush=True)
    t0 = time.time(); rows = []
    with Pool(4) as pool:
        for k, r in enumerate(pool.imap_unordered(job, J, chunksize=2)):
            rows.append(r)
            if k % 50 == 0:
                print(k, f"{time.time()-t0:.0f}s", flush=True)
    json.dump({"doc": __doc__.strip(), "lams": LAMS, "vdds": VDDS, "rows": rows}, open(out, "w"))
    print("done", f"{time.time()-t0:.0f}s")
