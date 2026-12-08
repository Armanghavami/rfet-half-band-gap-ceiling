#!/usr/bin/env python3
"""
Paper-2 gains check, part 2b: cost of the tall barrier for an Al/Ge-like RFET, using the two-band
model in rfet_twoband.py.
 (i)  n/p asymmetry at measured-like geometry (lambda ~ 14 nm) vs published Al/Ge data
      (Behrle et al., Nanoscale Adv. 2025: I_p/I_n = 23.7 uA / 1.8 nA = 1.3e4 at V_D = 0.5 V).
      By electron-hole symmetry of the model (equal masses), the p-mode of a contact with
      electron barrier phi_n equals the n-mode of a contact with barrier Eg - phi_n.
 (ii) fine V_DD scan (V_P = V_DD, alpha = 1, m* = 0.1) for lambda = 2, 3 nm and lambda = 5 nm
      with V_P = 2 V: V_DD needed for a given I_on at I_off <= 100 nA/um and I_on/I_off >= 1e4,
      tall vs low picture; then per-device delay CV/I and switching energy CV^2 relative to a
      CMOS reference (0.7 V, 1.0 mA/um, I_off 10-100 nA/um), same C per um for both.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rfet_twoband import current_per_um, best_window, min_ss  # noqa: E402

Eg = 0.66


def asym():
    out = []
    for lam in (3.0, 8.0, 14.0):
        for bend in (0.6, 1.0, 1.5):   # program/control band bending (eV) = alpha*V, alpha unknown
            r = {"lam_nm": lam, "band_bending_eV": bend, "VD": 0.5}
            for phi in (0.06, 0.27, 0.39, 0.60):
                r[f"I_nmode_phi{phi}"] = current_per_um(phi, 0.5, bend, bend, lam)
            r["p_over_n_TALL(0.06 vs 0.60)"] = r["I_nmode_phi0.06"] / r["I_nmode_phi0.6"]
            r["p_over_n_LOWsum(0.39 vs 0.27)"] = r["I_nmode_phi0.39"] / r["I_nmode_phi0.27"]
            out.append(r)
    return out


def _scan_job(a):
    lam, VP, pic, phi, Vdd, vcg = a
    I = np.array([current_per_um(phi, Vdd, VP, v, lam) for v in vcg])
    b = best_window(vcg, I, Vdd, 1e-7, 1e4)
    return {"lam_nm": lam, "VP": VP, "picture": pic, "Vdd": float(Vdd),
            "Ion_A_per_um": None if b is None else b[1],
            "Ioff_A_per_um": None if b is None else b[2],
            "SS_min_mV_dec": min_ss(vcg, I)}


def vdd_scan():
    from multiprocessing import Pool
    vcg = np.round(np.arange(-1.2, 2.41, 0.05), 3)
    jobs = []
    for lam, vp_fixed in ((2.0, None), (3.0, None), (5.0, 2.0)):
        for pic, phi in (("TALL", 0.60), ("LOW", 0.27)):
            for Vdd in np.round(np.arange(0.5, 1.31, 0.05), 3):
                jobs.append((lam, Vdd if vp_fixed is None else vp_fixed, pic, phi, float(Vdd), vcg))
    with Pool(4) as p:
        out = p.map(_scan_job, jobs, chunksize=1)
    return out


def needed(scan, lam, pic, Ion_target):
    rows = [r for r in scan if r["lam_nm"] == lam and r["picture"] == pic and r["Ion_A_per_um"]]
    rows.sort(key=lambda r: r["Vdd"])
    for r in rows:
        if r["Ion_A_per_um"] >= Ion_target:
            return r
    return None


def main(out):
    res = {"doc": __doc__.strip()}
    res["asymmetry"] = asym()
    scan = vdd_scan()
    res["vdd_scan"] = scan
    cmos = {"Vdd": 0.7, "Ion": 1.0e-3, "Ioff_HP": 1e-7, "Ioff_LP": 1e-8,
            "note": "generic FinFET/nanosheet-class reference, public ranges Ion 1-2 mA/um at 0.7 V, Ioff 1-100 nA/um"}
    res["cmos_ref"] = cmos
    summ = []
    for lam in (2.0, 3.0, 5.0):
        for tgt in (1e-4, 3e-4, 1e-3):
            row = {"lam_nm": lam, "Ion_target_A_per_um": tgt}
            for pic in ("TALL", "LOW"):
                r = needed(scan, lam, pic, tgt)
                if r is None:
                    row[pic] = None
                    continue
                d = (r["Vdd"] / r["Ion_A_per_um"]) / (cmos["Vdd"] / cmos["Ion"])   # CV/I ratio, same C
                e = (r["Vdd"] / cmos["Vdd"]) ** 2                                   # CV^2 ratio
                row[pic] = {"Vdd": r["Vdd"], "Ion": r["Ion_A_per_um"], "Ioff": r["Ioff_A_per_um"],
                            "delay_vs_CMOS": d, "energy_vs_CMOS": e, "ED_vs_CMOS": d * e}
            if row["TALL"] and row["LOW"]:
                row["TALL_over_LOW_ED"] = row["TALL"]["ED_vs_CMOS"] / row["LOW"]["ED_vs_CMOS"]
            summ.append(row)
    res["summary_needed_Vdd"] = summ
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "rfet_fix_cost.json"))
