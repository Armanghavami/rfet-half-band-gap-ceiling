#!/usr/bin/env python3
"""
Paper-2 gains check, part 2: off-state leakage and drive of an Al/Ge-like three-gate RFET
with BOTH carriers (conduction + valence band, incl. band-to-band paths) in one model.

Plain physics, numpy only, CPU.

Model (all energies in eV, referenced to the SOURCE metal Fermi level, E = 0):
  * 1D channel along x, metal source at x = 0, metal drain at x = L (drain Fermi level at -V_D).
  * Three top gates: program gate PG_s over the source junction, control gate CG in the middle,
    program gate PG_d over the drain junction (TIG-RFET layout, PG_s = PG_d = V_P).
  * Electrostatics: 1D screening (Young / quasi-Poisson) equation
        lambda^2 Ec''(x) = Ec(x) - Ec_t(x),
    Ec(0) = phi_n (Schottky barrier at source), Ec(L) = phi_n - V_D,
    Ec_t(x) = Eg/2 - alpha*V_gate(x) + offset   (gate work function puts V_G = 0 at mid-gap).
    lambda = electrostatic screening length (diameter, oxide, permittivities).
    Mobile charge is neglected (subthreshold/off-state exact enough; on-state optimistic).
  * Ev(x) = Ec(x) - Eg; hole barrier phi_p = Eg - phi_n (sum rule enforced by construction).
  * Transport: Landauer, 2D sheet (one transverse direction, per unit width), WKB with the
    two-band (Kane) evanescent wave vector inside the gap,
        kappa = sqrt(2 m* m0)/hbar * sqrt((Ec'-E)(E-Ev')/Eg'),   Ec' = Ec+Et, Ev' = Ev-Et,
    which reduces to the one-band result near either band edge and gives band-to-band
    tunnelling (BTBT) where the gap is crossed. Electron, hole and BTBT paths are therefore all
    in one transmission T(E, Et) = exp(-2 * integral kappa dx). Allowed band regions are
    ballistic (T = 1): an optimistic (upper-bound) on-current.
  * I/W = (2q/h) * int dE [f_s - f_d] * int dM/W(Et) T(E,Et),  dM/W = sqrt(2 m* m0 q)/(pi hbar) du,
    Et = u^2 (u in sqrt(eV)).
  * Symmetric effective mass for electrons and holes (m* = 0.1 default; 0.05 and 0.2 checked).
  * Ideal gate coupling alpha = 1 (band bending = gate voltage): best case. alpha = 0.5 checked.
Pictures compared (Al/Ge-like, Eg = 0.66 eV):
  TALL : phi_n = 0.60 eV  (phi_p = 0.06 eV)  -- sum-rule-consistent reading of the audit
  LOW  : phi_n = 0.27 eV  (phi_p = 0.39 eV)  -- the published electron value, sum rule imposed
"""
import json, os, sys, time
import numpy as np

KB = 8.617333e-5
HBAR = 1.054571817e-34
M0 = 9.1093837e-31
Q = 1.602176634e-19
H = 6.62607015e-34
T_K = 300.0
KT = KB * T_K


def band_profile(phi_n, VD, VP, VCG, lam, alpha=1.0, Eg=0.66, seg=(30.0, 40.0, 30.0), dx=0.25):
    Ls, Lc, Ld = seg
    L = Ls + Lc + Ld
    x = np.arange(0.0, L + dx / 2, dx)
    Vg = np.where(x < Ls, VP, np.where(x < Ls + Lc, VCG, VP))
    Ect = Eg / 2 - alpha * Vg
    n = len(x)
    # finite-difference: lam^2 (E[i-1]-2E[i]+E[i+1])/dx^2 - E[i] = -Ect[i]
    a = lam ** 2 / dx ** 2
    N = n - 2
    main = np.full(N, -2 * a - 1.0)
    off = np.full(N - 1, a)
    rhs = -Ect[1:-1].copy()
    rhs[0] -= a * phi_n
    rhs[-1] -= a * (phi_n - VD)
    # Thomas algorithm
    c = np.zeros(N - 1); d = np.zeros(N)
    c[0] = off[0] / main[0]; d[0] = rhs[0] / main[0]
    for i in range(1, N):
        den = main[i] - off[i - 1] * c[i - 1]
        if i < N - 1:
            c[i] = off[i] / den
        d[i] = (rhs[i] - off[i - 1] * d[i - 1]) / den
    sol = np.zeros(N)
    sol[-1] = d[-1]
    for i in range(N - 2, -1, -1):
        sol[i] = d[i] - c[i] * sol[i + 1]
    Ec = np.concatenate([[phi_n], sol, [phi_n - VD]])
    return x, Ec, Ec - Eg


U_GRID = np.linspace(0.0, 0.6, 19)       # sqrt(eV): Et up to 0.36 eV
DU = U_GRID[1] - U_GRID[0]


def current_per_um(phi_n, VD, VP, VCG, lam, m=0.1, alpha=1.0, Eg=0.66, dE=0.004, dx=0.4, seg=(30.0, 40.0, 30.0)):
    x, Ec, Ev = band_profile(phi_n, VD, VP, VCG, lam, alpha, Eg, seg=seg, dx=dx)
    Emin = -VD - 12 * KT
    Emax = 12 * KT + max(0.0, float(Ec.max()))
    Emin = max(Emin, float(Ev.min()) - 0.4)
    E = np.arange(Emin, Emax, dE)
    fs = 1 / (1 + np.exp(np.clip(E / KT, -700, 700)))
    fd = 1 / (1 + np.exp(np.clip((E + VD) / KT, -700, 700)))
    w = fs - fd
    keep = np.abs(w) > 1e-30
    E, w = E[keep], w[keep]
    kfac = np.sqrt(2 * m * M0 * Q) / HBAR * 1e-9      # 1/(nm sqrt(eV))
    Et = U_GRID ** 2
    Ecp = Ec[None, None, :] + Et[None, :, None]
    Evp = Ev[None, None, :] - Et[None, :, None]
    EE = E[:, None, None]
    gap = (EE < Ecp) & (EE > Evp)
    prod = np.where(gap, (Ecp - EE) * (EE - Evp) / (Ecp - Evp), 0.0)
    kap = kfac * np.sqrt(prod)
    integ = np.trapezoid(kap, dx=dx, axis=2)
    T = np.exp(-2 * integ)                           # (nE, nU)
    modes = np.sqrt(2 * m * M0 * Q) / (np.pi * HBAR)  # per m per sqrt(eV)
    MT = (T.sum(axis=1) - 0.5 * (T[:, 0] + T[:, -1])) * DU * modes  # trapezoid in u
    # (2q/h) * int dE[J] = (2q/h) * q * int dE[eV]
    I_per_m = (2 * Q / H) * Q * np.sum(MT * w) * dE
    return I_per_m * 1e-6                            # A/um


def lambda_gaa(d_nm, tox_nm, eps_s, eps_ox):
    """Screening length of a gate-all-around wire (Auth & Plummer, EDL 1997)."""
    return float(np.sqrt((2 * eps_s * d_nm ** 2 * np.log(1 + 2 * tox_nm / d_nm) + eps_ox * d_nm ** 2) / (16 * eps_ox)))


def transfer(phi_n, VD, VP, lam, m, alpha, vcg):
    return np.array([current_per_um(phi_n, VD, VP, v, lam, m, alpha) for v in vcg])


def best_window(vcg, I, Vdd, Ioff_max, ratio_min):
    """Choose V_off (threshold tuning by CG work function) so that I(V_off) <= Ioff_max and
    I(V_off+Vdd)/I(V_off) >= ratio_min; maximise Ion. n-mode: current rises with V_CG."""
    dv = vcg[1] - vcg[0]
    k = int(round(Vdd / dv))
    best = None
    for i in range(len(vcg) - k):
        ioff, ion = I[i], I[i + k]
        if ioff <= Ioff_max and ion / ioff >= ratio_min:
            if best is None or ion > best[1]:
                best = (float(vcg[i]), float(ion), float(ioff))
    return best


def min_ss(vcg, I):
    lg = np.log10(np.maximum(I, 1e-300))
    s = np.diff(lg) / np.diff(vcg)
    s = s[s > 1e-6]
    return float(1000.0 / s.max()) if len(s) else float("inf")


def _job(args):
    pic, phin, alpha, m, lam, Vdd, VP, vcg = args
    I = transfer(phin, Vdd, VP, lam, m, alpha, vcg)
    return args[:7], I


def main(out):
    from multiprocessing import Pool
    t0 = time.time()
    Eg = 0.66
    pics = {"TALL": 0.60, "LOW": 0.27}
    res = {"doc": __doc__.strip(), "Eg": Eg, "T_K": T_K}
    res["lambda_examples_nm"] = {
        "Ge NW d=35 nm, 10 nm Al2O3 (eps 9)": lambda_gaa(35, 10, 16, 9),
        "Ge NW d=35 nm, 20 nm Al2O3": lambda_gaa(35, 20, 16, 9),
        "Ge NW d=10 nm, 3 nm HfO2 (eps 20)": lambda_gaa(10, 3, 16, 20),
        "Ge NW d=6 nm, 2 nm HfO2": lambda_gaa(6, 2, 16, 20),
        "Ge NW d=5 nm, 1.5 nm HfO2": lambda_gaa(5, 1.5, 16, 20),
        "Si NW d=25 nm, 7 nm SiO2 (Ghosh-like)": lambda_gaa(25, 7, 11.7, 3.9),
        "Si NW d=7 nm, 3 nm HfO2": lambda_gaa(7, 3, 11.7, 20),
    }
    vcg = np.round(np.arange(-1.2, 2.41, 0.05), 3)
    jobs = []
    for pic, phin in pics.items():
        for lam in (1.5, 2.0, 3.0, 5.0, 8.0):
            for Vdd in (0.5, 0.7, 1.0, 1.5, 2.0):
                for VP in sorted(set([Vdd, 2.0])):
                    jobs.append((pic, phin, 1.0, 0.1, lam, Vdd, VP, vcg))
        for lam in (2.0, 3.0, 5.0):
            for Vdd in (0.7, 1.0, 1.5, 2.0):
                jobs.append((pic, phin, 0.5, 0.1, lam, Vdd, Vdd, vcg))
        for m in (0.05, 0.2):
            for lam in (3.0, 5.0):
                for Vdd in (0.7, 1.0):
                    jobs.append((pic, phin, 1.0, m, lam, Vdd, Vdd, vcg))
    print(len(jobs), "jobs", flush=True)
    targets = {"HP_100nA_1e4": (1e-7, 1e4), "LP_1nA_1e5": (1e-9, 1e5)}
    rows, curves = [], {}
    with Pool(4) as p:
        for n_done, (key, I) in enumerate(p.imap_unordered(_job, jobs, chunksize=1)):
            pic, phin, alpha, m, lam, Vdd, VP = key
            r = {"picture": pic, "phi_n": phin, "phi_p": round(Eg - phin, 3), "alpha": alpha, "m": m,
                 "lam_nm": lam, "Vdd": Vdd, "VP": VP, "Imax_A_per_um": float(I.max()),
                 "Imin_A_per_um": float(I.min()), "SS_min_mV_dec": min_ss(vcg, I)}
            k = int(round(Vdd / 0.05))
            r["max_ratio_window_Vdd"] = float((I[k:] / I[:-k]).max())
            for tn, (iom, rmin) in targets.items():
                b = best_window(vcg, I, Vdd, iom, rmin)
                r[tn] = None if b is None else {"V_off": b[0], "Ion_A_per_um": b[1], "Ioff_A_per_um": b[2]}
            rows.append(r)
            if m == 0.1 and alpha == 1.0 and VP == Vdd:
                curves[f"{pic}_lam{lam}_Vdd{Vdd}"] = {"vcg": vcg.tolist(), "I": I.tolist()}
            if n_done % 10 == 0:
                print(n_done, f"{time.time()-t0:.0f}s", flush=True)
    res["rows"] = rows
    res["curves"] = curves
    snaps = {}
    for pic, phin in pics.items():
        for tag, v in (("off", 0.0), ("on", 1.0)):
            x, Ec, Ev = band_profile(phin, 1.0, 1.0, v, 3.0)
            snaps[f"{pic}_{tag}"] = {"x": x[::4].tolist(), "Ec": Ec[::4].tolist(), "Ev": Ev[::4].tolist()}
    res["band_snapshots_lam3_Vdd1_VP1"] = snaps
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", out, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "test":
        for pic, ph in (("TALL", 0.6), ("LOW", 0.27)):
            t = time.time()
            I = [current_per_um(ph, 1.0, 1.0, v, 3.0) for v in (-0.4, 0.0, 0.4, 0.8, 1.2)]
            print(pic, ["%.2e" % i for i in I], f"{time.time()-t:.1f}s")
        print(lambda_gaa(35, 10, 16, 9))
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "rfet_twoband.json"))
