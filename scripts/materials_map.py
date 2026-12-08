#!/usr/bin/env python3
"""
Paper 2 (long version): break-even screening length lambda* for any channel, as a function of the
band gap Eg and the tunnelling mass m* (equal for electrons and holes, two-band Kane model).

Same model and window as ceiling_map.py (phi_n = phi_p = Eg/2, ideal gate, ballistic, no mobile charge;
I_off <= 100 nA/um and I_on/I_off >= 1e4 inside a V_DD gate swing). For every (Eg, m*) the smallest
per-device energy-delay penalty P_ED = (V/0.7)^3 (1 mA/um)/I_on(V) over V_DD is found at each lambda,
and lambda* is where it crosses 2.6 (E x D) and 4.4 (E x D x A).
Output: results/materials_map_raw.json (rows) ; post-processing in materials_map_analyze.py.
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ceiling_map import current  # noqa: E402
from rfet_twoband import best_window  # noqa: E402

EGS = [0.35, 0.40, 0.45, 0.50, 0.66, 0.80, 0.95, 1.12, 1.30, 1.60]
MS = [0.025, 0.05, 0.10, 0.20, 0.35]
LAMS = [0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
VDD_LO = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]
VDD_HI = [2.0, 2.5, 3.0]


def job(a):
    Eg, m, lam, V = a
    vcg = np.round(np.arange(-1.5, max(2.5, V + 1.5) + 1e-9, 0.05), 3)
    dE = 0.004 if V <= 1.5 else 0.008
    I = np.array([current(Eg / 2, V, V, v, lam, m, Eg, dE=dE) for v in vcg])
    b = best_window(vcg, I, V, 1e-7, 1e4)
    return {"Eg": Eg, "m": m, "lam": lam, "Vdd": V, "Ion": None if b is None else b[1],
            "Ioff": None if b is None else b[2], "Imin": float(I.min()), "Imax": float(I.max())}


if __name__ == "__main__":
    out = os.path.join(HERE, "..", "results", "materials_map_raw.json")
    J = [(Eg, m, lam, V) for Eg in EGS for m in MS for lam in LAMS
         for V in (VDD_LO + (VDD_HI if Eg >= 0.95 else []))]
    rows = []
    if os.path.exists(out):   # resume: keep finished rows, run only the missing jobs
        rows = json.load(open(out))["rows"]
        done = {(r["Eg"], r["m"], r["lam"], r["Vdd"]) for r in rows}
        J = [a for a in J if a not in done]
    J.sort(key=lambda a: a[2])
    print(len(J), "jobs", flush=True)
    t0 = time.time()
    with Pool(4) as pool:
        for k, r in enumerate(pool.imap_unordered(job, J, chunksize=2)):
            rows.append(r)
            if k % 100 == 0:
                print(k, f"{time.time()-t0:.0f}s", flush=True)
                json.dump({"doc": __doc__.strip(), "rows": rows, "partial": True}, open(out, "w"))
    json.dump({"doc": __doc__.strip(), "egs": EGS, "ms": MS, "lams": LAMS, "rows": rows}, open(out, "w"))
    print("done", f"{time.time()-t0:.0f}s")
