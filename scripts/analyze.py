#!/usr/bin/env python3
"""Paper 2: post-processing of ceiling_map_raw.json and device_check.json -> summary.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ceiling_map import MATS  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
CM = json.load(open(R + "ceiling_map_raw.json"))
try:
    DC = json.load(open(R + "device_check.json"))
except FileNotFoundError:
    DC = None
GAIN = {"area": 0.59, "delay": 0.56, "energy": 0.69}
BE_ED = 1 / (GAIN["delay"] * GAIN["energy"])
BE_EDAP = BE_ED / GAIN["area"]
CMOS_V, CMOS_I = 0.7, 1.0e-3
HBAR, M0, Q = 1.054571817e-34, 9.1093837e-31, 1.602176634e-19


def ped(V, I):
    return (V / CMOS_V) ** 3 * (CMOS_I / I)


def g(phi, a):
    return np.sqrt(phi) - np.sqrt(a) * np.arctan(np.sqrt(phi / a)) if a > 0 else np.sqrt(phi)


def B_per_nm(m, phi, a):
    k = np.sqrt(2 * m * M0 * Q) / HBAR * 1e-9
    return 4 * k * g(phi, a)


def lam_cross(lams, vals, target, increasing=True):
    """lambda where vals crosses target (log-log interpolation); vals increasing with lambda."""
    lams = np.asarray(lams, float); v = np.asarray(vals, float)
    ok = np.isfinite(v)
    lams, v = lams[ok], v[ok]
    for i in range(len(lams) - 1):
        a, b = v[i], v[i + 1]
        if (a - target) * (b - target) <= 0 and a != b:
            t = (np.log(target) - np.log(a)) / (np.log(b) - np.log(a))
            return float(np.exp(np.log(lams[i]) + t * (np.log(lams[i + 1]) - np.log(lams[i]))))
    return None


rows = CM["rows"]
if DC:
    hv = [dict(r, phi=r["Eg"] / 2, VP=r["Vdd"]) for r in DC["high_v"]]
else:
    hv = []
out = {"breakeven": {"ED": BE_ED, "EDAP": BE_EDAP,
                     "I_req_ED_at_0p7": CMOS_I / BE_ED, "I_req_EDAP_at_0p7": CMOS_I / BE_EDAP},
       "materials": {}}
tags = sorted(set(r["tag"] for r in rows))
for tag in tags:
    rs = [r for r in rows if r["tag"] == tag]
    base = tag.split("_")[0]
    if tag in MATS:
        rs = rs + [r for r in hv if r["tag"] == tag]
    lams = sorted(set(r["lam"] for r in rs))
    I07, Pmin, Vbest = [], [], []
    for lam in lams:
        r07 = [r for r in rs if r["lam"] == lam and abs(r["Vdd"] - 0.7) < 1e-6]
        I07.append(r07[0]["Ion"] if r07 and r07[0]["Ion"] else np.nan)
        cands = [(ped(r["Vdd"], r["Ion"]), r["Vdd"]) for r in rs if r["lam"] == lam and r["Ion"]]
        if cands:
            p, v = min(cands)
            Pmin.append(p); Vbest.append(v)
        else:
            Pmin.append(np.nan); Vbest.append(np.nan)
    p = MATS.get(base, {})
    ent = {"lams": lams, "Ion_0p7V": I07, "Pmin_ED": Pmin, "V_at_Pmin": Vbest,
           "lam_BE_ED_at_0p7V": lam_cross(lams, [CMOS_I / x if x == x else np.nan for x in I07][::-1], BE_ED) if False else None}
    # lambda at which Ion(0.7 V) falls to the required level
    ent["lam_Ireq_ED_0p7V"] = lam_cross(lams, I07, CMOS_I / BE_ED)
    ent["lam_Ireq_EDAP_0p7V"] = lam_cross(lams, I07, CMOS_I / BE_EDAP)
    ent["lam_BE_ED_anyV"] = lam_cross(lams, Pmin, BE_ED)
    ent["lam_BE_EDAP_anyV"] = lam_cross(lams, Pmin, BE_EDAP)
    if tag in MATS:
        Eg, m = p["Eg"], p["m"]
        ent["analytic_B_per_nm_0p7V"] = float(B_per_nm(m, Eg / 2, 0.7 - Eg / 2))
        ent["Eg"] = Eg; ent["m"] = m
    out["materials"][tag] = ent
if DC:
    devs = []
    for d in DC["devices"]:
        cs = [c for c in DC["device_ceiling"] if c["key"] == d["key"]]
        e = dict(d)
        e["ceiling"] = cs
        e["P_ED_slow_at_bias"] = ped(max(d["VG"], d["VD"]), d["I_slow"])
        e["P_ED_fast_at_bias"] = ped(max(d["VG"], d["VD"]), d["I_fast"])
        e["P_ED_slow_logicV"] = ped(d["V_logic"], d["I_slow"])
        e["P_ED_fast_logicV"] = ped(d["V_logic"], d["I_fast"])
        e["netEDAP_slow_logicV"] = e["P_ED_slow_logicV"] / BE_EDAP
        e["netEDAP_slow_at_bias"] = e["P_ED_slow_at_bias"] / BE_EDAP
        c2 = [c for c in cs if c["lam"] in d["lam"]]
        cc = [c for c in cs if c["lam"] == d["lam"][1]]
        e["min_ratio_meas_over_ceiling"] = min(d["I_slow"] / c["I_ceiling_at_bias"] for c in c2)
        e["max_ratio_meas_over_ceiling"] = max(d["I_slow"] / c["I_ceiling_at_bias"] for c in c2)
        e["ratio_central_lam"] = sorted(d["I_slow"] / c["I_ceiling_at_bias"] for c in cc)
        e["ratio_central_lam_fast"] = sorted(d["I_fast"] / c["I_ceiling_at_bias"] for c in cc)
        e["ratio_fast_range"] = [min(d["I_fast"] / c["I_ceiling_at_bias"] for c in c2), max(d["I_fast"] / c["I_ceiling_at_bias"] for c in c2)]
        if d.get("lam_formula"):
            cf = [c for c in cs if c["lam"] in d["lam_formula"]]
            ccf = [c for c in cs if c["lam"] == d["lam_formula"][1]]
            e["formula_ratio_range"] = [min(d["I_slow"] / c["I_ceiling_at_bias"] for c in cf), max(d["I_slow"] / c["I_ceiling_at_bias"] for c in cf)]
            e["formula_ratio_central"] = sorted(d["I_slow"] / c["I_ceiling_at_bias"] for c in ccf)
        devs.append(e)
    out["devices"] = devs
    pn = DC["pn"]
    out["pn"] = {}
    for lam in sorted(set(r["lam"] for r in pn)):
        for bend in sorted(set(r["bend"] for r in pn)):
            rr = sorted([r for r in pn if r["lam"] == lam and r["bend"] == bend], key=lambda r: r["phi"])
            phis = np.array([r["phi"] for r in rr]); I = np.array([r["I"] for r in rr])
            lnI = np.log(I)
            f = lambda x: float(np.exp(np.interp(x, phis, lnI)))
            ratio = [f(0.66 - x) / f(x) for x in phis]
            pub = [f(pp) / f(pn_) for pn_ in (0.18, 0.25, 0.32) for pp in (0.05, 0.10)]
            out["pn"][f"lam{lam}_bend{bend}"] = {"phi_n": phis.tolist(), "p_over_n_sumrule": ratio,
                                                  "p_over_n_published_pair_range": [min(pub), max(pub)],
                                                  "p_over_n_at_0.27_sumrule": f(0.39) / f(0.27),
                                                  "p_over_n_at_0.60_sumrule": f(0.06) / f(0.60)}
json.dump(out, open(R + "summary.json", "w"), indent=1)
for tag, e in out["materials"].items():
    print(tag, "Ion0.7:", [f"{l}:{(x*1e6 if x==x else float('nan')):.3g}" for l, x in zip(e["lams"], e["Ion_0p7V"])])
    print("   Pmin:", [f"{l}:{x:.3g}@{v}" for l, x, v in zip(e["lams"], e["Pmin_ED"], e["V_at_Pmin"])])
    print("   lam_Ireq ED/EDAP @0.7:", e["lam_Ireq_ED_0p7V"], e["lam_Ireq_EDAP_0p7V"], " lam_BE anyV ED/EDAP:", e["lam_BE_ED_anyV"], e["lam_BE_EDAP_anyV"], " B/nm:", e.get("analytic_B_per_nm_0p7V"))
if DC:
    for e in out["devices"]:
        print(e["key"], "Pslow bias %.3g logic %.3g netEDAP logic %.3g | meas/ceiling %.2e..%.2e" % (
            e["P_ED_slow_at_bias"], e["P_ED_slow_logicV"], e["netEDAP_slow_logicV"], e["min_ratio_meas_over_ceiling"], e["max_ratio_meas_over_ceiling"]))
        for c in e["ceiling"]:
            print("     m=%.2f lam=%.1f Iceil@bias=%.3g A/um  Iceil@0.7=%.3g" % (c["m"], c["lam"], c["I_ceiling_at_bias"], c["I_ceiling_0p7V_VCGeqVP"]))
    for k, v in out["pn"].items():
        print(k, "pub range %.3g..%.3g, sumrule 0.27: %.3g, 0.60: %.3g" % (*v["p_over_n_published_pair_range"], v["p_over_n_at_0.27_sumrule"], v["p_over_n_at_0.60_sumrule"]))
