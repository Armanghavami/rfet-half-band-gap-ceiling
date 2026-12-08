#!/usr/bin/env python3
"""
Paper-2 gains check, part 3: circuit-level break-even.

Per-device penalties vs a CMOS reference (same capacitance per um of width; CV/I delay, CV^2 energy):
    P_delay  = (V_RFET / I_RFET) / (V_CMOS / I_CMOS)
    P_energy = (V_RFET / V_CMOS)^2            (dynamic; measured RFET I_off is at or below CMOS, so
                                                leakage is not the deciding term)
Circuit gains taken from the BEST published RFET-vs-CMOS numbers (all obtained with equal-device or
TCAD/PDK devices, i.e. they are pure transistor-count/topology gains):
    area  x0.59  (Gore et al. TIGFET PDK, full adder -41 %; cell area, so device footprint included)
    delay x0.56  (Rai et al. TVLSI 2019, -44 %, technology-agnostic delay model)
    energy x0.69 (Lu et al. 2025 RFET SC accelerator, -31 %)
Net ratio to CMOS:  ED = P_delay*P_energy*0.56*0.69 ;  EDAP = ED*0.59.
Break-even per-device penalty: ED_dev* = 1/(0.56*0.69) = 2.6 ; EDAP_dev* = 1/(0.56*0.69*0.59) = 4.4.
Worst (slower) branch is used for measured devices, because a single-size RFET cannot be up-sized per
polarity without losing the area claim; the better-branch value is also reported.
"""
import json, os, sys

CMOS = {"V": 0.7, "I": 1.0e-3}   # A/um; 1.5 mA/um would make every penalty 1.5x larger
GAIN = {"area": 0.59, "delay": 0.56, "energy": 0.69}

# Measured devices: (label, V_operating, I_n A/um, I_p A/um, note)
MEAS = [
    ("Simon 2020 EDL, NiSi2/Si top-down", 1.0, 32e-6, 50e-6,
     "516/803 nA per 16 nm wire; SS 142/128 mV/dec; V_op set to 1 V (5 decades x SS ~0.7 V, rounded up)"),
    ("Ghosh 2025 ACS AEM, NiSi2/Si NW array", 1.5, 46e-6, 48e-6,
     "2.3e-5/2.4e-5 A over 20 x 25 nm; SS 306/228 mV/dec -> 5 decades needs ~1.5 V; I_on was taken at |V_TG| up to 5 V (optimistic)"),
    ("Boeckle 2023 AEM, Al-Si NW 3-gate", 2.0, 4.7e-6, 25.4e-6,
     "|V_CG| = 5 V for I_on; logic shown at +-2 V (Wind TED 2024); SS 216/366"),
    ("Behrle 2025 Nanoscale Adv, Al-Ge NW", 5.0, 0.05e-6, 677e-6,
     "I_on at |V_TG| = 5 V (V_D = 0.5 V), so the gate swing that switches it is 5 V; n-branch 0.05 uA/um, p-branch 677 uA/um"),
]


def pen(V, I):
    d = (V / I) / (CMOS["V"] / CMOS["I"])
    e = (V / CMOS["V"]) ** 2
    return d, e


def main(out, fix_json=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "rfet_fix_cost.json")):
    res = {"doc": __doc__.strip(), "cmos": CMOS, "gains": GAIN}
    be_ed = 1 / (GAIN["delay"] * GAIN["energy"])
    be_edap = be_ed / GAIN["area"]
    res["breakeven"] = {"per_device_ED": be_ed, "per_device_EDAP": be_edap, "per_device_delay_alone": 1 / GAIN["delay"]}
    rows = []
    for lab, V, In, Ip, note in MEAS:
        for br, I in (("worst", min(In, Ip)), ("best", max(In, Ip))):
            d, e = pen(V, I)
            rows.append({"device": lab, "branch": br, "V": V, "I_A_per_um": I, "P_delay": d, "P_energy": e,
                         "P_ED": d * e, "net_ED_vs_CMOS": d * e / be_ed, "net_EDAP_vs_CMOS": d * e / be_edap,
                         "factor_above_breakeven_EDAP": d * e / be_edap, "class": "measured", "note": note})
    # model projections (two-band model, ballistic, ideal gate coupling)
    fx = json.load(open(fix_json))
    for r in fx["summary_needed_Vdd"]:
        for pic in ("TALL", "LOW"):
            m = r.get(pic)
            if not m:
                continue
            d, e = pen(m["Vdd"], m["Ion"])
            rows.append({"device": f"model {pic} lam={r['lam_nm']} nm, Ion target {r['Ion_target_A_per_um']*1e6:.0f} uA/um",
                         "branch": "n", "V": m["Vdd"], "I_A_per_um": m["Ion"], "P_delay": d, "P_energy": e,
                         "P_ED": d * e, "net_ED_vs_CMOS": d * e / be_ed, "net_EDAP_vs_CMOS": d * e / be_edap,
                         "factor_above_breakeven_EDAP": d * e / be_edap, "class": f"model_{pic}"})
    res["rows"] = rows
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("break-even", res["breakeven"])
    for r in rows:
        print(f"{r['device'][:60]:60s} {r['branch']:5s} V={r['V']:.2f} I={r['I_A_per_um']*1e6:8.2f} uA/um "
              f"Pd={r['P_delay']:9.1f} Pe={r['P_energy']:5.2f} netEDAP={r['net_EDAP_vs_CMOS']:9.1f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "circuit_breakeven.json"))
