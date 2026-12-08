#!/usr/bin/env python3
"""Paper 2: why does the Wind 2024 Al/Si sheet exceed its ceiling? Two candidate causes, at the device's own bias
(V_G = 4 V, V_D = 2 V; 17 nm Si, 10.5 nm SiO2 top gate, 100 nm BOX on a grounded substrate).
 1. Mobile charge: self-consistent 2D (y, z) Poisson with Fermi-Dirac electrons in equilibrium with the source
    (the most charge possible), against Laplace in the same geometry. Same two-band WKB current per Si row.
 2. Barrier lowering (image force or a gate-dependent barrier): current ratio for phi = Eg/2 - delta.
Output: results/wind_check.json"""
import json, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lambda2d import current_profile, band_from_D, fd_half, QE, KB  # noqa: E402

EG, PHI = 1.12, 0.56
TSI, TOX, TBOX = 17.0, 10.5, 100.0
ES, EO = 11.7, 3.9
VG, VD = 4.0, 2.0
NC_SI = 2.8e19


def planar_sc(phi, bend, charge, h=0.25, hb=2.0, zmin=-8.0, zmax=150.0, T=300.0):
    kT = KB * T
    Nc = NC_SI * 1e-21
    # y: substrate at y = 0 (Dirichlet, Ec = phi), BOX coarse, Si fine, oxide fine, gate at the top
    yb = np.arange(0.0, TBOX, hb)
    ys = np.arange(TBOX, TBOX + TSI + TOX + 1e-9, h)
    y = np.concatenate([yb, ys])
    z = np.arange(zmin, zmax + 1e-9, h if True else h)
    ny, nz = len(y), len(z)
    Y, Z = np.meshgrid(y, z, indexing="ij")
    eps = np.where(Y < TBOX, 3.9, np.where(Y <= TBOX + TSI + 1e-9, ES, EO))
    si = (Y >= TBOX - 1e-9) & (Y <= TBOX + TSI + 1e-9)
    metal = si & (Z <= 0)
    gate = np.isclose(Y, y[-1]) & (Z >= 0)
    sub = np.isclose(Y, 0.0)
    fixed = metal | gate | sub
    val = np.where(gate, phi - bend, np.where(metal | sub, phi, 0.0))
    free = ~fixed
    idx = -np.ones((ny, nz), int); idx[free] = np.arange(free.sum()); N = int(free.sum())
    hm = lambda a, c: 2 * a * c / (a + c)
    rows, cols, data = [], [], []
    b = np.zeros(N)
    I, J = np.nonzero(free)
    for i, j in zip(I, J):
        k = idx[i, j]
        nb = []
        dyu = y[i + 1] - y[i] if i < ny - 1 else None
        dyd = y[i] - y[i - 1] if i > 0 else None
        if dyu is not None and dyd is not None:
            hy = 0.5 * (dyu + dyd)
            nb.append((i + 1, j, hm(eps[i, j], eps[i + 1, j]) / (dyu * hy)))
            nb.append((i - 1, j, hm(eps[i, j], eps[i - 1, j]) / (dyd * hy)))
        elif dyu is not None:
            nb.append((i + 1, j, 2 * hm(eps[i, j], eps[i + 1, j]) / dyu ** 2))
        else:
            nb.append((i - 1, j, 2 * hm(eps[i, j], eps[i - 1, j]) / dyd ** 2))
        for jj in (j - 1, j + 1):
            if 0 <= jj < nz:
                nb.append((i, jj, 0.5 * (eps[i, j] + eps[i, jj]) / h ** 2))
        dg = 0.0
        for ii, jj, w in nb:
            dg -= w
            if fixed[ii, jj]:
                b[k] -= w * val[ii, jj]
            else:
                rows.append(k); cols.append(idx[ii, jj]); data.append(w)
        rows.append(k); cols.append(k); data.append(dg)
    A = sp.csr_matrix((data, (rows, cols)), shape=(N, N)).tocsc()
    semi = (si & (Z > 0))[free]
    U = spla.spsolve(A, b)
    it = 0
    if charge:
        for it in range(600):
            eta = np.clip(-U / kT, -200, 200)
            n = Nc * fd_half(eta)
            dn = Nc * (fd_half(eta + 1e-4) - fd_half(eta - 1e-4)) / 2e-4 / kT
            F = A @ U - b + QE * np.where(semi, n, 0.0)
            Jm = A - sp.diags(np.where(semi, QE * dn, 0.0))
            dU = spla.spsolve(Jm.tocsc(), -F)
            U += np.clip(dU, -0.1, 0.1)
            if np.abs(dU).max() < 1e-6:
                break
    full = val.copy(); full[free] = U
    j0 = int(np.argmin(np.abs(z)))
    rows_si = np.where(si[:, 0])[0]
    return z[j0:], full[rows_si][:, j0:], it


def electron_current(z, Ec, m, dE=0.004):
    """current_profile restricted to energies above the valence-band edge at the contact (E > phi - Eg), i.e.
    electrons injected from the metal into the conduction band. Below that energy the one-sided source model
    would count holes passing a contact with no hole barrier, which the drain-side program gate blocks in the
    real device."""
    from lambda2d import HBAR, M0, Q, H, KT
    Ec = np.atleast_2d(Ec)
    U = np.linspace(0.0, np.sqrt(max(0.36, float(-Ec[:, -1].min()) + 0.3)), 25); du = U[1] - U[0]
    E = np.arange(PHI - EG, 12 * KT + max(0.0, float(Ec.max())), dE)
    w = 1 / (1 + np.exp(np.clip(E / KT, -700, 700))) - 1 / (1 + np.exp(np.clip((E + VD) / KT, -700, 700)))
    kfac = np.sqrt(2 * m * M0 * Q) / HBAR * 1e-9; modes = np.sqrt(2 * m * M0 * Q) / (np.pi * HBAR)
    Et = U ** 2; dz = np.diff(z); out = 0.0
    for row in Ec:
        Ecm = 0.5 * (row[1:] + row[:-1])
        Ecp = Ecm[None, None, :] + Et[None, :, None]; Evp = Ecm[None, None, :] - EG - Et[None, :, None]
        EE = E[:, None, None]
        prod = np.where((EE < Ecp) & (EE > Evp), (Ecp - EE) * (EE - Evp) / (Ecp - Evp), 0.0)
        T = np.exp(-2 * (kfac * np.sqrt(prod) * dz[None, None, :]).sum(2))
        MT = (T.sum(1) - 0.5 * (T[:, 0] + T[:, -1])) * du * modes
        out += (2 * Q / H) * Q * np.sum(MT * w) * dE * 1e-6
    return out / len(Ec)


def row_current(z, Ec, m):
    return electron_current(z, Ec[::2], m)


if __name__ == "__main__":
    t0 = time.time()
    out = {"doc": __doc__.strip(), "note": "electron current only (E > phi - Eg at the contact)", "bias": {"VG": VG, "VD": VD}, "mobile_charge": {}, "barrier_lowering": {}}
    zL, EcL, _ = planar_sc(PHI, VG, charge=False)
    zS, EcS, it = planar_sc(PHI, VG, charge=True)
    print("solved", f"{time.time()-t0:.0f}s", "newton it", it, "Ec far (surface, bottom) SC:", EcS[-1, -1], EcS[0, -1],
          "Laplace:", EcL[-1, -1], EcL[0, -1], flush=True)
    for m in (0.15, 0.20):
        IL, IS = row_current(zL, EcL, m), row_current(zS, EcS, m)
        out["mobile_charge"][str(m)] = {"I_laplace_A_per_um": IL, "I_selfconsistent_A_per_um": IS, "ratio": IS / IL}
        print("m", m, "I Laplace %.3g  I SC %.3g  ratio %.2f" % (IL, IS, IS / IL), flush=True)
    out["mobile_charge"]["Ec_far_surface_SC"] = float(EcS[-1, -1]); out["mobile_charge"]["Ec_far_bottom_SC"] = float(EcS[0, -1])
    z = np.arange(0, 200.0 + 1e-9, 0.25)
    for lam in (21.9, 22.1):
        for m in (0.15, 0.20):
            base = electron_current(z, band_from_D(np.exp(-z / lam)[None, :], PHI, VG), m)
            for d in (0.02, 0.03, 0.05, 0.08):
                Id = electron_current(z, band_from_D(np.exp(-z / lam)[None, :], PHI - d, VG), m)
                out["barrier_lowering"][f"lam{lam}_m{m}_d{d}"] = Id / base
                print(f"lam {lam} m {m} delta {d}: ratio {Id/base:.2f}", flush=True)
    json.dump(out, open(os.path.join(HERE, "..", "results", "wind_check.json"), "w"), indent=1)
    print("done", f"{time.time()-t0:.0f}s")
