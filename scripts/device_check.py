#!/usr/bin/env python3
"""
Paper 2, part B: (1) high-voltage extension of the ceiling (V_DD up to 5 V) so that the minimum
per-device penalty is taken over all supplies; (2) ceiling at each published device's own lambda and
bias (consistency: the slower measured branch must not exceed it); (3) p/n on-current ratio of an
Al/Ge-like contact vs the electron barrier at the measured geometry (lambda ~ 14-15 nm).
Same model as ceiling_map.py (upper bound: ballistic, ideal gate, no mobile charge).
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ceiling_map import current, MATS  # noqa: E402
from rfet_twoband import best_window  # noqa: E402

VCG_HI = np.round(np.arange(-2.0, 7.01, 0.1), 3)
HIV = [2.0, 2.5, 3.0, 4.0, 5.0]
LAMS_HI = [2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]

# Published devices. lam: (low, central, high) from the published geometry (see text).
# I in A/um of width; bias at which the on-current was quoted.
DEVICES = [
    {"key": "Simon2020", "label": "Simon 2020 (NiSi$_2$/Si, $\\Omega$-gate)", "mat": "Si",
     "lam": (5.8, 6.5, 8.3), "VG": 2.8, "VD": 1.0, "I_slow": 32e-6, "I_fast": 50e-6, "V_logic": 1.0,
     "geom": "3.5 x 12-16 nm Si, 6.5 nm SiO2, Omega gate; lam: double-gate to single-gate natural length"},
    {"key": "Ghosh2025", "label": "Ghosh 2025 (NiSi$_2$/Si, array)", "mat": "Si",
     "lam": (10.9, 13.0, 19.7), "VG": 5.0, "VD": 1.0, "I_slow": 46e-6, "I_fast": 48e-6, "V_logic": 1.5,
     "geom": "20 x 25 nm Si wires (x20), 6-7 nm SiO2, single top gate; lam: GAA to planar"},
    {"key": "Wind2024", "label": "Wind 2024 (Al/Si sheet)", "mat": "Si",
     "lam": (20.0, 23.1, 26.0), "VG": 4.0, "VD": 2.0, "I_slow": 7e-6, "I_fast": 19e-6, "V_logic": 2.0,
     "geom": "17 nm Si, W 420 nm, 10.5 nm SiO2, top gates; currents read from Fig. 2a (+-30%)"},
    {"key": "Boeckle2023", "label": "B\\\"ockle 2023 (Al/Si wire)", "mat": "Si",
     "lam": (29.8, 32.0, 40.0), "VG": 5.0, "VD": 1.0, "I_slow": 4.7e-6, "I_fast": 25.4e-6, "V_logic": 2.0,
     "geom": "d 80 nm, 9 nm SiO2, three top gates; lam: GAA value is a lower bound"},
    {"key": "Behrle2025", "label": "Behrle 2025 (Al/Ge wire)", "mat": "Ge",
     "lam": (15.2, 15.2, 20.8), "VG": 5.0, "VD": 0.5, "I_slow": 0.05e-6, "I_fast": 677e-6, "V_logic": 5.0,
     "geom": "d 35 nm (53 nm in thesis), 13.5 nm Al2O3"},
]


# Screening lengths from the 2D/3D electrostatic check (lambda2d_run.py -> lambda2d_table.py). The closed-form
# values of draft 1 are kept as "lam_formula" for comparison.
_T = os.path.join(HERE, "..", "results", "lambda2d_table.json")
if os.path.exists(_T):
    _L = json.load(open(_T))
    for _d in DEVICES:
        _d["lam_formula"] = _d["lam"]
        _d["lam"] = tuple(_L[_d["key"]]["lam_2D"])


def hiv_job(a):
    name, Eg, m, lam, V = a
    I = np.array([current(Eg / 2, V, V, v, lam, m, Eg, dE=0.008) for v in VCG_HI])
    b = best_window(VCG_HI, I, V, 1e-7, 1e4)
    return {"tag": name, "Eg": Eg, "m": m, "lam": lam, "Vdd": V, "Ion": None if b is None else b[1],
            "Ioff": None if b is None else b[2]}


def dev_job(a):
    key, mat, m, lam, VG, VD = a
    Eg = MATS[mat]["Eg"]
    I = current(Eg / 2, VD, VG, VG, lam, m, Eg, dE=0.008)
    I07 = current(Eg / 2, 0.7, 0.7, 0.7, lam, m, Eg)
    return {"key": key, "mat": mat, "m": m, "lam": lam, "I_ceiling_at_bias": I, "I_ceiling_0p7V_VCGeqVP": I07}


def pn_job(a):
    phi, bend, lam = a
    return {"phi": phi, "bend": bend, "lam": lam, "I": current(phi, 0.5, bend, bend, lam, 0.1, 0.66)}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "device_check.json")
    t0 = time.time()
    J1 = [(n, p["Eg"], p["m"], lam, V) for n, p in MATS.items() for lam in LAMS_HI for V in HIV]
    J2 = []
    for d in DEVICES:
        p = MATS[d["mat"]]
        for m in (p["m_sens"][0], p["m"]):
            for lam in sorted(set(d["lam"]) | set(d.get("lam_formula", ()))):
                J2.append((d["key"], d["mat"], m, lam, d["VG"], d["VD"]))
    phis = np.round(np.arange(0.03, 0.631, 0.03), 3)
    lam_ge = sorted(set([d for d in DEVICES if d["key"] == "Behrle2025"][0]["lam"]))
    J3 = [(float(f), b, lam) for f in phis for b in (0.6, 1.0, 1.5) for lam in lam_ge]
    with Pool(max(2, __import__("os").cpu_count())) as pool:
        r3 = pool.map(pn_job, J3, chunksize=4)
        print("pn done", f"{time.time()-t0:.0f}s", flush=True)
        r2 = pool.map(dev_job, J2, chunksize=1)
        print("dev done", f"{time.time()-t0:.0f}s", flush=True)
        r1 = pool.map(hiv_job, J1, chunksize=1)
        print("hiv done", f"{time.time()-t0:.0f}s", flush=True)
    json.dump({"doc": __doc__.strip(), "devices": DEVICES, "high_v": r1, "device_ceiling": r2, "pn": r3},
              open(out, "w"), indent=1)
    print("done", f"{time.time()-t0:.0f}s")
