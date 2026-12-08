#!/usr/bin/env python3
"""Condenses results/lambda2d.json into the per-device screening lengths used by device_check.py
(results/lambda2d_table.json). lam_2D = WKB-equivalent length at the device's own bias (the exponential wall
that carries the same current as the computed 2D/3D potential). low/high: extremes over all gate-coverage,
cross-section and mesh variants; central: the variant named below."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CENTRAL = {"Simon2020": ("tri-gate, w 16 nm, mesh/2", "gate all around, w 16 nm"),   # Omega: midpoint of the two
           "Ghosh2025": ("tri-gate, 25 x 20 nm, 6.5 nm",),
           "Wind2024": ("planar top gate, BOX 100 nm",),
           "Boeckle2023": ("gate over 3/4 of shell",),
           "Behrle2025": ("gate over 3/4 of shell",)}
FORMULA = {"Simon2020": (5.8, 6.5, 8.3), "Ghosh2025": (10.9, 13.0, 19.7), "Wind2024": (20.0, 23.1, 26.0),
           "Boeckle2023": (29.8, 32.0, 40.0), "Behrle2025": (15.2, 15.2, 20.8)}

if __name__ == "__main__":
    L = json.load(open(os.path.join(RES, "lambda2d.json")))
    out = {}
    for key, names in CENTRAL.items():
        rows = [r for r in L["devices"] if r["key"] == key]
        eq = [r["lam_eq_bias"] for r in rows]
        fit = [r["lam_fit"] for r in rows]
        c = [r for r in rows if r["variant"] in names]
        out[key] = {"lam_2D": [round(min(eq), 2), round(float(np.mean([r["lam_eq_bias"] for r in c])), 2), round(max(eq), 2)],
                    "lam_fit": [round(min(fit), 2), round(float(np.mean([r["lam_fit"] for r in c])), 2), round(max(fit), 2)],
                    "lam_eq_1V_central": round(float(np.mean([r["lam_eq_1V"] for r in c])), 2),
                    "I2D_over_Iexp_at_lamfit_central": round(float(np.mean([r["I2D_over_Iexp_at_lamfit_bias"] for r in c])), 2),
                    "lam_formula_draft1": FORMULA[key],
                    "variants": [(r["variant"], r["h"], round(r["lam_fit"], 2), round(r["lam_eq_bias"], 2)) for r in rows]}
        print(key, out[key]["lam_2D"], "fit", out[key]["lam_fit"], "formula", FORMULA[key])
    json.dump(out, open(os.path.join(RES, "lambda2d_table.json"), "w"), indent=1)
