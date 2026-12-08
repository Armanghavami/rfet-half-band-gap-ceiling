#!/usr/bin/env python3
"""
Runs the 2D/3D electrostatic check of lambda for Paper 2 and writes results/lambda2d.json.
  1. validation: cross-section eigen-solver against the exact Bessel natural length of a cylinder (mesh series);
     3D Cartesian solve against the axisymmetric solve for the same wire; both against Auth & Plummer.
  2. each device of Table I: 3D Laplace with the published cross-section, metal contact in the channel for
     z < 0, gate from z = 0. lam_fit from the area-averaged profile; lam_eq = WKB-equivalent length at the
     device's own bias (ideal gate, phi = Eg/2), i.e. the exponential wall that carries the same current.
  3. generic gate-all-around wires with HfO2 (axisymmetric solve): Ge d = 5-10 nm, 1-3 nm; Si d = 2-5 nm, 0.5-2 nm.
  4. mobile charge: self-consistent Poisson with Fermi-Dirac electrons in equilibrium with the source (the most
     charge possible) for Ge wires of 8 nm / 2 nm and 5 nm / 1 nm HfO2 at 0.7 and 1.0 V, against Laplace.
Usage: python3 lambda2d_run.py [n_processes]
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lambda2d import (EPS, nw2d_sc, lam_exact_cyl, lam_auth_plummer, lam_auth_plummer_simple, geom_gaa_circle,  # noqa: E402
                      geom_rect, geom_planar, geom_wire_on_plane, solve3d, nw2d, lam_fit, current_profile,
                      band_from_D)

RES = os.path.join(HERE, "..", "results")
MAT = {"Si": (1.12, 0.20), "Ge": (0.66, 0.10)}            # Eg, tunnelling mass (as in ceiling_map.py)
E = EPS

# key, variant, material, builder, zmax, hz, bias (VG, VD)
SI, GE = E["Si"], E["Ge"]
DEV = [
    ("Simon2020", "tri-gate, w 16 nm", "Si", lambda h: geom_rect(16, 3.5, 6.5, SI, E["SiO2"], "tri", h, side=20, tbox=30), 0.5, 60, 0.5, (2.8, 1.0)),
    ("Simon2020", "tri-gate, w 16 nm, mesh/2", "Si", lambda h: geom_rect(16, 3.5, 6.5, SI, E["SiO2"], "tri", h, side=12, tbox=30), 0.25, 60, 0.5, (2.8, 1.0)),
    ("Simon2020", "tri-gate, w 12 nm", "Si", lambda h: geom_rect(12, 3.5, 6.5, SI, E["SiO2"], "tri", h, side=20, tbox=30), 0.5, 60, 0.5, (2.8, 1.0)),
    ("Simon2020", "gate all around, w 16 nm", "Si", lambda h: geom_rect(16, 3.5, 6.5, SI, E["SiO2"], "gaa", h, side=20, tbox=30), 0.5, 60, 0.5, (2.8, 1.0)),
    ("Ghosh2025", "tri-gate, 25 x 20 nm, 6.5 nm, coarse", "Si", lambda h: geom_rect(25, 20, 6.5, SI, E["SiO2"], "tri", h, side=25, tbox=40), 1.0, 110, 1.0, (5.0, 1.0)),
    ("Ghosh2025", "tri-gate, 25 x 20 nm, 6.5 nm", "Si", lambda h: geom_rect(25, 20, 6.5, SI, E["SiO2"], "tri", h, side=25, tbox=40), 0.5, 110, 1.0, (5.0, 1.0)),
    ("Ghosh2025", "tri-gate, 20 x 25 nm, 7 nm", "Si", lambda h: geom_rect(20, 25, 7.0, SI, E["SiO2"], "tri", h, side=25, tbox=40), 0.5, 110, 1.0, (5.0, 1.0)),
    ("Ghosh2025", "tri-gate, 25 x 20 nm, 6 nm", "Si", lambda h: geom_rect(25, 20, 6.0, SI, E["SiO2"], "tri", h, side=25, tbox=40), 0.5, 110, 1.0, (5.0, 1.0)),
    ("Wind2024", "planar top gate, BOX 100 nm, coarse", "Si", lambda h: geom_planar(17, 10.5, SI, E["SiO2"], h, tbox=100), 0.5, 200, 0.5, (4.0, 2.0)),
    ("Wind2024", "planar top gate, BOX 100 nm", "Si", lambda h: geom_planar(17, 10.5, SI, E["SiO2"], h, tbox=100), 0.25, 200, 0.25, (4.0, 2.0)),
    ("Wind2024", "planar top gate, BOX 145 nm", "Si", lambda h: geom_planar(17, 10.5, SI, E["SiO2"], h, tbox=145), 0.25, 200, 0.25, (4.0, 2.0)),
    ("Boeckle2023", "gate to substrate (Omega), coarse", "Si", lambda h: geom_wire_on_plane(80, 9, SI, E["SiO2"], h, cover=1.0, tbox=40), 2.0, 260, 2.0, (5.0, 1.0)),
    ("Boeckle2023", "gate to substrate (Omega)", "Si", lambda h: geom_wire_on_plane(80, 9, SI, E["SiO2"], h, cover=1.0, tbox=40), 1.0, 260, 2.0, (5.0, 1.0)),
    ("Boeckle2023", "gate over 3/4 of shell", "Si", lambda h: geom_wire_on_plane(80, 9, SI, E["SiO2"], h, cover=0.75, tbox=40), 1.0, 260, 2.0, (5.0, 1.0)),
    ("Boeckle2023", "gate over top half", "Si", lambda h: geom_wire_on_plane(80, 9, SI, E["SiO2"], h, cover=0.5, tbox=40), 1.0, 260, 2.0, (5.0, 1.0)),
    ("Behrle2025", "gate to substrate (Omega), coarse", "Ge", lambda h: geom_wire_on_plane(35, 13.5, GE, E["Al2O3"], h, cover=1.0, tbox=40), 1.0, 150, 1.0, (5.0, 0.5)),
    ("Behrle2025", "gate to substrate (Omega)", "Ge", lambda h: geom_wire_on_plane(35, 13.5, GE, E["Al2O3"], h, cover=1.0, tbox=40), 0.5, 150, 1.0, (5.0, 0.5)),
    ("Behrle2025", "gate over 3/4 of shell", "Ge", lambda h: geom_wire_on_plane(35, 13.5, GE, E["Al2O3"], h, cover=0.75, tbox=40), 0.5, 150, 1.0, (5.0, 0.5)),
    ("Behrle2025", "gate over top half", "Ge", lambda h: geom_wire_on_plane(35, 13.5, GE, E["Al2O3"], h, cover=0.5, tbox=40), 0.5, 150, 1.0, (5.0, 0.5)),
    ("Behrle2025", "d 53 nm, gate over 3/4 of shell", "Ge", lambda h: geom_wire_on_plane(53, 13.5, GE, E["Al2O3"], h, cover=0.75, tbox=40), 1.0, 180, 1.0, (5.0, 0.5)),
]


def lam_equiv_rows(z, D, w, phi, bend, VD, m, Eg):
    """Exponential length that carries the same (weighted) current as the rows of D."""
    I = np.array([current_profile(z, band_from_D(d[None, :], phi, bend), VD, m, Eg) for d in D])
    I2 = float((I * w).sum() / w.sum())
    f = lambda lam: np.log(current_profile(z, band_from_D(np.exp(-z / lam)[None, :], phi, bend), VD, m, Eg)) - np.log(I2)
    a, b = 0.3, 120.0
    for _ in range(36):
        c = np.sqrt(a * b)
        a, b = (c, b) if f(c) > 0 else (a, c)
    return float(np.sqrt(a * b)), I2


def dev_job(i):
    key, var, mat, build, h, zmax, hz, (VG, VD) = DEV[i]
    t = time.time()
    X = build(h)
    z, D, info = solve3d(X, zmax=zmax, hz=hz)
    z = np.concatenate([[0.0], z])
    D = np.hstack([np.ones((D.shape[0], 1)), D])
    lf = lam_fit(z, D.mean(0))
    Eg, m = MAT[mat]
    sel = np.linspace(0, D.shape[0] - 1, min(36, D.shape[0])).astype(int)
    cut = z <= min(zmax, 8 * lf)
    out = {"key": key, "variant": var, "mat": mat, "h": h, "hz": hz, "zmax": zmax, "cg_info": int(info),
           "channel_cells": int(D.shape[0]), "lam_fit": lf, "profile_z": z[cut][::2].tolist(),
           "profile_D": D.mean(0)[cut][::2].tolist()}
    for tag, bend, vd in (("bias", VG, VD), ("1V", 1.0, min(VD, 1.0))):
        le, I2 = lam_equiv_rows(z[cut], D[sel][:, cut], np.ones(len(sel)), Eg / 2, bend, vd, m, Eg)
        Iexp = current_profile(z[cut], band_from_D(np.exp(-z[cut] / lf)[None, :], Eg / 2, bend), vd, m, Eg)
        out[f"lam_eq_{tag}"] = le
        out[f"I2D_over_Iexp_at_lamfit_{tag}"] = I2 / Iexp
    out["secs"] = time.time() - t
    print(f"{key:12s} {var:34s} fit {lf:6.2f}  eq(bias) {out['lam_eq_bias']:6.2f}  eq(1V) {out['lam_eq_1V']:6.2f}"
          f"  I2D/Iexp {out['I2D_over_Iexp_at_lamfit_bias']:.2f}  {out['secs']:.0f}s", flush=True)
    return out


def gaa_job(a):
    mat, d, tox = a
    R = d / 2
    es, eo = E[mat], E["HfO2"]
    lex = lam_exact_cyl(R, tox, es, eo)
    h = min(0.05, d / 160)
    z, Dm, D, r, w = nw2d(R, tox, es, eo, zg=0.0, zmin=-8.0, zmax=14 * lex, h=h)
    lf = lam_fit(z, Dm)
    Eg, m = MAT[mat]
    sel = np.linspace(0, D.shape[0] - 1, min(24, D.shape[0])).astype(int)
    out = {"mat": mat, "d": d, "tox": tox, "lam_exact": lex, "lam_AP": lam_auth_plummer(d, tox, es, eo),
           "lam_AP_simple": lam_auth_plummer_simple(d, tox, es, eo), "lam_fit": lf}
    for V in (0.7, 1.0):
        le, _ = lam_equiv_rows(z, D[sel], w[sel], Eg / 2, V, V, m, Eg)
        out[f"lam_eq_{V}"] = le
    print(f"{mat} GAA d {d:4.1f} tox {tox:.1f}: exact {lex:.2f} AP {out['lam_AP']:.2f} fit {lf:.2f} eq0.7 {out['lam_eq_0.7']:.2f}", flush=True)
    return out


def sc_job(a):
    """Mobile charge: Ge wire, electrons in equilibrium with the source (most charge possible), vs Laplace."""
    d, tox, V, tag, Nc = a
    z, Ec, w = nw2d_sc(d / 2, tox, GE, E["HfO2"], 0.33, V, Nc if Nc else 1e19, h=0.1 if d > 6 else 0.05, charge=Nc is not None)
    sel = np.arange(0, Ec.shape[0], 2)
    Is = np.array([current_profile(z, Ec[i][None, :], V, 0.1, 0.66) for i in sel])
    I = float((Is * w[sel]).sum() / w[sel].sum())
    f = lambda lam: np.log(current_profile(z, band_from_D(np.exp(-z / lam)[None, :], 0.33, V), V, 0.1, 0.66)) - np.log(I)
    lo, hi = 0.3, 60.0
    for _ in range(32):
        c = np.sqrt(lo * hi)
        lo, hi = (c, hi) if f(c) > 0 else (lo, c)
    r = {"d": d, "tox": tox, "V": V, "case": tag, "I": I, "lam_eq": float(np.sqrt(lo * hi)), "Ec_far_axis": float(Ec[0, -1]),
         "Ec_far_surface": float(Ec[-1, -1])}
    print("SC", r, flush=True)
    return r


def validation():
    out = {"cylinder_eigen": [], "cyl_3d_vs_axisym": []}
    for d, tox, es, eo in [(35, 13.5, GE, E["Al2O3"]), (8, 2, GE, E["HfO2"]), (5, 1, GE, E["HfO2"]), (10, 3, GE, E["HfO2"])]:
        ex = lam_exact_cyl(d / 2, tox, es, eo)
        hs = [1.0, 0.5, 0.25] if d > 20 else [0.25, 0.125, 0.0625]
        fd = [geom_gaa_circle(d, tox, es, eo, h).lam1() for h in hs]
        out["cylinder_eigen"].append({"d": d, "tox": tox, "eps_s": es, "eps_ox": eo, "lam_exact": ex, "h": hs, "lam_fd": fd,
                                      "lam_AP": lam_auth_plummer(d, tox, es, eo),
                                      "lam_AP_simple": lam_auth_plummer_simple(d, tox, es, eo)})
        print("cyl", d, tox, round(ex, 3), [round(v, 3) for v in fd], flush=True)
    # 3D Cartesian vs axisymmetric for the same wire and contact
    d, tox = 35, 13.5
    z, Dm, D, r, w = nw2d(d / 2, tox, GE, E["Al2O3"], zg=0.0, zmin=-10, zmax=150, h=0.25)
    ax = lam_fit(z, Dm)
    z2, Dm2, *_ = nw2d(d / 2, tox, GE, E["Al2O3"], zg=0.0, zmin=-10, zmax=150, h=0.25, plane=True)
    res3 = []
    for h in (1.0, 0.5):
        X = geom_gaa_circle(d, tox, GE, E["Al2O3"], h)
        zz, DD, info = solve3d(X, zmax=150, zmin=-10)
        res3.append({"h": h, "lam_fit": lam_fit(np.concatenate([[0], zz]), np.concatenate([[1], DD.mean(0)]))})
    sel = np.linspace(0, D.shape[0] - 1, 36).astype(int)
    cut = z <= 125
    ax_eq = lam_equiv_rows(z[cut], D[sel][:, cut], w[sel], 0.33, 5.0, 0.5, 0.1, 0.66)[0]
    for rr in res3:
        X = geom_gaa_circle(d, tox, GE, E["Al2O3"], rr["h"])
        zz, DD, info = solve3d(X, zmax=150, zmin=-10)
        zz = np.concatenate([[0], zz]); DD = np.hstack([np.ones((DD.shape[0], 1)), DD]); c2 = zz <= 125
        s2 = np.linspace(0, DD.shape[0] - 1, 36).astype(int)
        rr["lam_eq_5V"] = lam_equiv_rows(zz[c2], DD[s2][:, c2], np.ones(len(s2)), 0.33, 5.0, 0.5, 0.1, 0.66)[0]
    out["cyl_3d_vs_axisym"] = {"axisym_lam_eq_5V": ax_eq, "d": d, "tox": tox, "axisym_core_contact": ax, "axisym_full_plane_contact": lam_fit(z2, Dm2),
                               "cartesian_3d": res3, "lam_exact": lam_exact_cyl(d / 2, tox, GE, E["Al2O3"])}
    print("3D vs axisym", out["cyl_3d_vs_axisym"], flush=True)
    return out


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else max(2, os.cpu_count())
    t0 = time.time()
    val = validation()
    order = sorted(range(len(DEV)), key=lambda i: -DEV[i][5] / DEV[i][4] ** 2)
    gaa = [("Ge", d, t) for d in (5.0, 6.0, 7.0, 8.0, 10.0) for t in (1.0, 2.0, 3.0)]
    gaa += [("Si", d, t) for d in (2.0, 3.0, 4.0, 5.0) for t in (0.5, 1.0, 2.0)]
    scj = [(d, t, V, tag, Nc) for d, t in ((8.0, 2.0), (5.0, 1.0)) for V in (0.7, 1.0)
           for tag, Nc in (("laplace", None), ("half_charge", 0.52e19), ("equilibrium_charge", 1.04e19))]
    with Pool(nproc) as pool:
        rs = pool.map(sc_job, scj, chunksize=1)
        rg = pool.map(gaa_job, gaa, chunksize=1)
        rd = pool.map(dev_job, order, chunksize=1)
    rd.sort(key=lambda r: [d[0] for d in DEV].index(r["key"]))
    json.dump({"doc": __doc__.strip(), "validation": val, "devices": rd, "gaa_wires": rg, "mobile_charge": rs},
              open(os.path.join(RES, "lambda2d.json"), "w"), indent=1)
    print("done", f"{time.time()-t0:.0f}s")
