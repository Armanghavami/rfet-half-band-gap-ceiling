#!/usr/bin/env python3
"""
Paper-2 gains check, part 1: leak factor per audited RFET-type device, and the consistency test
against published off-state data.

Leak-factor formula (the interpretation under test):
  If the Arrhenius-read pair (phi_n, phi_p) were the true injection barriers, the gate could at best
  balance the two carriers at the switch-off point at an activation energy Ea_min = (phi_n+phi_p)/2.
  With correct barriers (sum = Eg) the balanced off point sits at Eg/2. The extra, gate-uncontrolled
  off-current would then be
      L = exp[(Eg/2 - Ea_min)/kT] = exp[(Eg - sum)/(2kT)] = exp(|delta|/(2kT)),  kT = 25.85 meV (300 K)
  (about 7x per 0.1 eV of shortfall; order of magnitude only, prefactor ignored).
  Range: from the band-gap range in the audit database.

Consistency test (prefactor-free to first order): in the same device, the on-branch Arrhenius
reading Ea_on (the published barrier) and the measured on/off ratio R imply an off-point
activation energy of at least
      Ea_off_implied = Ea_on + kT ln R,
  assuming equal prefactors for on- and off-current (the on-current is tunnelling-assisted, so its
  prefactor is if anything smaller, which makes this a lower bound). Where a paper reports the
  off-point activation energy directly, that value is used instead. The measured leak factor is
      L_meas = exp[(Eg/2 - Ea_off)/kT]   (<= 1 means: no leak beyond thermionic over Eg/2).
"""
import json, math, os, sys
import numpy as np

KT = 8.617333e-5 * 300.0
DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "audit_db_v4.json")

# Published off-state evidence (public sources; see report for citations)
MEAS = {
    "Behrle/TU Wien Al/Ge NW (worked case)": dict(
        Ea_off=(0.60, 0.67), kind="direct",
        src="Behrle et al., Nanoscale Adv. 2025 (PMC11869317): at the intrinsic off-point (V_TG ~ 2 V) "
            "Ea 'close to the band gap of bulk Ge'; I_on p 23.7 uA (677 uA/um), n 1.8 nA (0.05 uA/um) at V_D=0.5 V"),
    "Behrle thesis Al/Si NW": dict(
        Ea_off=(0.55, 0.605), ratio=1e7, kind="direct (same-group Al-Si)",
        src="Off-point Ea 0.55-0.605 eV and >0.56 eV for Al-Si NW/nanosheet devices of the same group "
            "(Boeckle 2022 AEM; Bazikova 2025 thesis; Wind 2025 thesis, as recorded in the audit DB); "
            "Al-Si NW off-current at 100 fA instrument floor (Behrle et al., ACS AMI 2024, PMC11040577); "
            "I_on/I_off 1e7 (Boeckle et al. AEM 2023)"),
    "Ghosh 2025 ACS AEM (NiSi2/Si NW, SiO2 shell)": dict(
        ratio=1e7, kind="implied from on/off",
        src="Ghosh et al., ACS AEM 2025 (PMC11948323) Table 2: I_on 3.3e-7 (n)/4.1e-7 A (p), I_on/I_off ~1e7, "
            "SS 260/210 mV/dec, V_DS = 1 V, 25 nm wide wire; array: 2.3e-5 A, 1e8, SS 306/228; I_off pA-fA"),
    "Ghosh 2025 ACS AEM (NiSi2/Si NW, SiO2+Al2O3 shell)": dict(
        ratio=1e7, kind="implied from on/off",
        src="Ghosh et al. 2025 Table 2: I_on 1.3e-6/1.94e-6 A, I_on/I_off ~1e7, SS 469/200 mV/dec"),
    "Pradhan 2018 Sci Rep": dict(
        ratio=1e6, kind="implied from on/off",
        src="Pradhan et al., Sci. Rep. 2018 (PMC6109127): on/off ~1e7 (n), ~1e6 (p), SS ~3.5 V/dec (back gate)"),
}
# Extra device not in the 25 tested pairs (flat-band 'not tested' class) but with full off data
EXTRA = [dict(study="Wind 2022 ACS AMI / Boeckle 2022 Al/Si NW + nanosheet (eSBH at V_BG=+-40 V)",
              family="group IV", channel="Si NW 80 nm / nanosheet 15 nm", sum=0.201, gap=[1.1, 1.12],
              larger=0.119, ratio=1e8, kind="implied from on/off",
              src="Wind et al., ACS AMI 2022 (PMC9185687): eSBH 82/119 meV; top-gated nanosheet I_on/I_off up to 1e8, "
                  "J_on 7e8 / 4.8e8 A m^-2, J_off ~1 A m^-2 at V_D = 1 V")]


def L_of(delta):
    return math.exp(abs(delta) / (2 * KT))


def main(out):
    db = json.load(open(DB))
    rows = []
    for r in db:
        if r.get("method") not in ("AK", "AX") or r.get("wall_class") != "gated" or r.get("sum") is None:
            continue
        if r.get("verdict") != "fail short":
            continue
        g = r["gap"]
        glo, ghi = (g if isinstance(g, list) else (g, g))
        s = r["sum"]
        Llo, Lhi = L_of(glo - s), L_of(ghi - s)
        row = {"study": r["study"], "family": r["family"], "channel": r["channel"], "contact": r["contact"],
               "sum_eV": s, "gap_eV": [glo, ghi], "delta_eV": r["delta"],
               "Ea_min_eV": s / 2, "L_pred": [Llo, Lhi], "log10_L_pred": [math.log10(Llo), math.log10(Lhi)]}
        m = MEAS.get(r["study"])
        if m:
            row["measured_source"] = m["src"]
            row["test_kind"] = m["kind"]
            if "Ea_off" in m:
                ea = m["Ea_off"]
            else:
                larger = r["larger_reading"]
                ea = (larger + KT * math.log(m["ratio"]),) * 2
            row["Ea_off_eV"] = list(ea)
            row["L_meas_upper"] = [math.exp((glo / 2 - ea[0]) / KT), math.exp((ghi / 2 - ea[0]) / KT)]
            row["log10_L_meas_upper"] = [math.log10(x) for x in row["L_meas_upper"]]
            row["contradiction_decades"] = row["log10_L_pred"][0] - max(row["log10_L_meas_upper"][1], 0.0)
        rows.append(row)
    for e in EXTRA:
        glo, ghi = e["gap"]
        s = e["sum"]
        Llo, Lhi = L_of(glo - s), L_of(ghi - s)
        ea = e["larger"] + KT * math.log(e["ratio"])
        Lm = [math.exp((glo / 2 - ea) / KT), math.exp((ghi / 2 - ea) / KT)]
        rows.append({"study": e["study"], "family": e["family"], "channel": e["channel"], "contact": "Al",
                     "sum_eV": s, "gap_eV": e["gap"], "delta_eV": s - glo, "Ea_min_eV": s / 2,
                     "L_pred": [Llo, Lhi], "log10_L_pred": [math.log10(Llo), math.log10(Lhi)],
                     "measured_source": e["src"], "test_kind": e["kind"], "Ea_off_eV": [ea, ea],
                     "L_meas_upper": Lm, "log10_L_meas_upper": [math.log10(x) for x in Lm],
                     "contradiction_decades": math.log10(Llo) - max(math.log10(Lm[1]), 0.0),
                     "note": "not in the 25 tested pairs (flat-band class); shown because full off-state data exist"})
    # absolute check, Ghosh single wire: thermionic emission over Eg/2 through the wire cross-section
    A_star = 1.12e6      # A m^-2 K^-2 (Si electrons, 112 A cm^-2 K^-2)
    area = 25e-9 * 20e-9
    J_TE = A_star * 300 ** 2 * math.exp(-0.56 / KT)
    abs_check = {"J_TE_over_Eg2_Si_A_per_m2": J_TE, "I_TE_Ghosh_wire_A": J_TE * area,
                 "I_off_measured_Ghosh_A": 3.3e-7 / 1e7,
                 "I_off_predicted_with_leak_A": J_TE * area * L_of(1.1 - 0.36),
                 "Ion_over_Ioff_predicted_with_leak": 3.3e-7 / (J_TE * area * L_of(1.1 - 0.36)),
                 "Wind2022_J_off_measured_A_per_m2": 1.0,
                 "Wind2022_J_off_predicted_with_leak_A_per_m2": J_TE * L_of(1.1 - 0.201),
                 "Wind2022_J_on_measured_A_per_m2": 7e8}
    res = {"doc": __doc__.strip(), "kT_eV": KT, "rows": rows, "absolute_check": abs_check}
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for r in rows:
        print(f"{r['study'][:58]:58s} sum {r['sum_eV']:.3f} logL {r['log10_L_pred'][0]:.1f}-{r['log10_L_pred'][1]:.1f}",
              "" if "L_meas_upper" not in r else f"| Ea_off {r['Ea_off_eV'][0]:.2f} logLmeas<= {r['log10_L_meas_upper'][1]:.1f}")
    print(json.dumps(abs_check, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "leak_consistency.json"))
