#!/usr/bin/env python3
"""Paper 2 (long version): lambda* over (Eg, m*) from results/materials_map_raw.json
-> results/materials_map_summary.json (used by figs_full.py 5 and the text)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
GAIN = {"area": 0.59, "delay": 0.56, "energy": 0.69}   # same as analyze.py
BE_ED = 1 / (GAIN["delay"] * GAIN["energy"])
BE_EDAP = BE_ED / GAIN["area"]


def ped(V, I):
    return (V / 0.7) ** 3 * (1.0e-3 / I)


def lam_cross(lams, vals, target):
    """lambda where vals (increasing with lambda) crosses target, log-log interpolation."""
    lams = np.asarray(lams, float); v = np.asarray(vals, float)
    ok = np.isfinite(v); lams, v = lams[ok], v[ok]
    for i in range(len(lams) - 1):
        a, b = v[i], v[i + 1]
        if (a - target) * (b - target) <= 0 and a != b:
            t = (np.log(target) - np.log(a)) / (np.log(b) - np.log(a))
            return float(np.exp(np.log(lams[i]) + t * (np.log(lams[i + 1]) - np.log(lams[i]))))
    return None

R = os.path.join(HERE, "..", "results") + os.sep
D = json.load(open(R + "materials_map_raw.json"))
rows = D["rows"]
egs = sorted(set(r["Eg"] for r in rows)); ms = sorted(set(r["m"] for r in rows)); lams = sorted(set(r["lam"] for r in rows))
POINTS = {"Ge": (0.66, 0.10), r"Si$_{0.5}$Ge$_{0.5}$": (0.95, 0.15), "Si": (1.12, 0.20), r"WSe$_2$": (1.30, 0.35),
          "InAs": (0.35, 0.023), r"In$_{0.53}$Ga$_{0.47}$As": (0.74, 0.041)}
out = {"egs": egs, "ms": ms, "lams": lams, "breakeven": {"ED": BE_ED, "EDAP": BE_EDAP},
       "lstar_ED": [], "lstar_EDA": [], "no_window": [], "Pmin": {}, "best_Vdd": {}, "points": POINTS,
       "note": "lstar None = no break-even at any lambda >= 0.75 nm; 99 = still below the target at 5 nm (lambda* > 5)"}
for eg in egs:
    rED, rEDA, rNW = [], [], []
    for m in ms:
        P, V = [], []
        for lam in lams:
            cand = [(ped(r["Vdd"], r["Ion"]), r["Vdd"]) for r in rows
                    if r["Eg"] == eg and r["m"] == m and r["lam"] == lam and r["Ion"]]
            if cand:
                p, v = min(cand); P.append(p); V.append(v)
            else:
                P.append(np.nan); V.append(None)
        key = f"{eg}_{m}"
        out["Pmin"][key] = P; out["best_Vdd"][key] = V
        nw = all(np.isnan(P))
        rNW.append(bool(nw))
        res = []
        for tgt in (BE_ED, BE_EDAP):
            if nw:
                res.append(None); continue
            Pa = np.array(P)
            ok = np.isfinite(Pa)
            if ok.any() and np.nanmax(Pa) < tgt:
                res.append(99.0); continue
            x = lam_cross(lams, P, tgt)
            res.append(x)
        rED.append(res[0]); rEDA.append(res[1])
    out["lstar_ED"].append(rED); out["lstar_EDA"].append(rEDA); out["no_window"].append(rNW)
json.dump(out, open(R + "materials_map_summary.json", "w"), indent=1)
print("lambda* (E x D) rows Eg, cols m*", ms)
for eg, r, nw in zip(egs, out["lstar_ED"], out["no_window"]):
    print(f"{eg:5.2f}", ["  off " if n else ("  none" if v is None else (" >5  " if v == 99 else f"{v:6.2f}")) for v, n in zip(r, nw)])
print("lambda* (E x D x A)")
for eg, r, nw in zip(egs, out["lstar_EDA"], out["no_window"]):
    print(f"{eg:5.2f}", ["  off " if n else ("  none" if v is None else (" >5  " if v == 99 else f"{v:6.2f}")) for v, n in zip(r, nw)])
