#!/usr/bin/env python3
"""
Two-dimensional electrostatic check of the screening length lambda (Paper 2, draft 2).

Charge-free (Laplace) electrostatics of a gated channel that ends on a metal contact, div(eps grad u) = 0,
u = band bending normalised to its far-field value (u = 0 on the contact metal, u = 1 on the gate and on
any other conductor such as a grounded substrate held at the same reference). Two solvers:

  * cross-section modes: on a uniform gated cross-section (x, y), u = 1 - sum_n c_n phi_n(x, y) exp(-k_n z).
    phi_n, k_n solve the generalised eigenproblem  -div_perp(eps grad_perp phi) = k^2 eps phi with phi = 0 on
    every conductor and zero normal field on free boundaries (cell-centred finite volumes, harmonic-mean eps
    on faces). 1/k_1 is the exact natural length of the cross-section (the decay far from the contact).
    The contact plane z = 0 is either a full metal plane (u = 0 on the whole cross-section; "plane") or
    metal only in the semiconductor with zero normal field elsewhere ("core").
  * axisymmetric longitudinal solve (gate-all-around wire): metal core for z <= 0, gate on r = R + tox for
    z >= zg, solved directly in (r, z).

From the profile near the contact we extract
  lam_fit : exponential fit of the area-averaged deviation <1 - u> over the window 0.9 >= <1-u> >= 0.3,
  lam_1   : 1/k_1, the natural length (far field),
and compare both with the closed-form estimates used in draft 1.
Requires numpy and scipy only.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import j0, j1, y0, y1
from scipy.optimize import brentq

EPS = {"Si": 11.7, "Ge": 16.0, "SiO2": 3.9, "Al2O3": 9.0, "HfO2": 20.0, "air": 1.0}


# ----------------------------------------------------------------------------------------------
# closed forms
def lam_auth_plummer(d, tox, es, eo):
    """Auth & Plummer (EDL 1997) natural length of a cylindrical surrounding-gate FET."""
    return float(np.sqrt(2 * es * d ** 2 * np.log(1 + 2 * tox / d) + eo * d ** 2) / np.sqrt(16 * eo))


def lam_auth_plummer_simple(d, tox, es, eo):
    """Thin-oxide form of the same, sqrt(es d^2 ln(1+2 tox/d) / (8 eo))."""
    return float(np.sqrt(es * d ** 2 * np.log(1 + 2 * tox / d) / (8 * eo)))


def lam_exact_cyl(R, tox, es, eo):
    """Exact lowest decay length of a cylinder (radius R, oxide tox, gate at R + tox, Laplace).
    Inside: J0(k r). Oxide: A J0(k r) + B Y0(k r) with zero at R + tox. Continuity of u and eps du/dr at R."""
    Rg = R + tox

    def f(k):
        a, b = j0(k * Rg), y0(k * Rg)          # oxide solution J0*b - Y0*a vanishes at Rg
        uo = j0(k * R) * b - y0(k * R) * a
        duo = -k * (j1(k * R) * b - y1(k * R) * a)
        ui = j0(k * R)
        dui = -k * j1(k * R)
        return es * dui * uo - eo * duo * ui
    ks = np.linspace(1e-4, 5.0 / R, 20000)
    v = f(ks)
    i = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0][0]
    return 1.0 / brentq(f, ks[i], ks[i + 1])


# ----------------------------------------------------------------------------------------------
# cross-section eigenproblem
class Xsec:
    """Cell-centred grid. eps: (nx, ny) permittivity, 0 where conductor. semi: bool mask of the channel."""

    def __init__(self, eps, semi, h, name=""):
        self.eps, self.semi, self.h, self.name = eps, semi, h, name
        self.cond = eps <= 0
        nx, ny = eps.shape
        free = ~self.cond
        idx = -np.ones((nx, ny), int)
        idx[free] = np.arange(free.sum())
        self.idx, self.free, self.N = idx, free, int(free.sum())
        rows, cols, data = [], [], []
        diag = np.zeros(self.N)
        I, J = np.nonzero(free)
        for di, dj in ((1, 0), (0, 1)):
            I2, J2 = I + di, J + dj
            ok = (I2 < nx) & (J2 < ny)
            a, b = I[ok], J[ok]
            a2, b2 = I2[ok], J2[ok]
            e1 = eps[a, b]
            e2 = eps[a2, b2]
            both = e2 > 0
            # free-free faces: harmonic mean
            w = 2 * e1[both] * e2[both] / (e1[both] + e2[both])
            k1 = idx[a[both], b[both]]
            k2 = idx[a2[both], b2[both]]
            rows += [k1, k2]; cols += [k2, k1]; data += [-w, -w]
            np.add.at(diag, k1, w); np.add.at(diag, k2, w)
            # free-conductor faces: conductor surface on the face, distance h/2
            wc = 2 * e1[~both]
            np.add.at(diag, idx[a[~both], b[~both]], wc)
            # conductor (first) - free (second) faces
            I3, J3 = I - di, J - dj
            ok3 = (I3 >= 0) & (J3 >= 0)
            c3 = ok3.copy()
            c3[ok3] = eps[I3[ok3], J3[ok3]] <= 0
            np.add.at(diag, idx[I[c3], J[c3]], 2 * eps[I[c3], J[c3]])
        rows.append(np.arange(self.N)); cols.append(np.arange(self.N)); data.append(diag)
        self.A = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(self.N, self.N)) / h ** 2
        self.m = eps[free]                       # mass (per unit area)

    def modes(self, n=1):
        M = sp.diags(self.m)
        vals, vecs = spla.eigsh(self.A, k=n, M=M, sigma=0, which="LM")
        o = np.argsort(vals)
        vals, vecs = vals[o], vecs[:, o]
        # M-normalise
        nrm = np.sqrt(np.einsum("ij,i,ij->j", vecs, self.m, vecs))
        return np.sqrt(vals), vecs / nrm

    def lam1(self):
        k, _ = self.modes(1)
        return float(1 / k[0])

    def profile(self, z, n=120, contact="plane"):
        """<1-u>(z) averaged over the channel, and 1-u on every channel cell, from n modes."""
        k, V = self.modes(n)
        s = self.semi[self.free]
        if contact == "plane":                   # u = 0 on the whole cross-section at z = 0
            c = V.T @ self.m
        else:                                    # u = 0 on the channel; d u/dz = 0 elsewhere at z = 0
            rows_s = V[s]
            rows_o = (V[~s] * k[None, :])
            w = np.sqrt(self.m)
            Amat = np.vstack([rows_s * w[s, None], rows_o * w[~s, None]])
            rhs = np.concatenate([w[s], np.zeros((~s).sum())])
            c = np.linalg.lstsq(Amat, rhs, rcond=None)[0]
        D = (V[s] * c[None, :]) @ np.exp(-np.outer(k, z))   # (n_semi_cells, nz)
        return D.mean(0), D

    def cells(self):
        return int(self.semi.sum())


def lam_fit(z, D, hi=0.9, lo=0.3):
    sel = (D <= hi) & (D >= lo)
    p = np.polyfit(z[sel], np.log(D[sel]), 1)
    return float(-1 / p[0])


# ----------------------------------------------------------------------------------------------
# geometry builders (all lengths nm). Conductors carry eps = 0.
def _grid(W, H, h):
    nx, ny = int(round(W / h)), int(round(H / h))
    x = (np.arange(nx) + 0.5) * h - W / 2
    y = (np.arange(ny) + 0.5) * h
    return np.meshgrid(x, y, indexing="ij")


def geom_gaa_circle(d, tox, es, eo, h):
    Rg = d / 2 + tox
    X, Y = _grid(2 * Rg + 2 * h, 2 * Rg + 2 * h, h)
    Y = Y - (Rg + h)
    r = np.hypot(X, Y)
    eps = np.where(r <= d / 2, es, np.where(r <= Rg, eo, 0.0))
    return Xsec(eps, r <= d / 2, h, "gaa_circle")


def geom_rect(wsi, tsi, tox, es, eo, gate, h, tbox=100.0, side=40.0, eps_box=3.9):
    """Rectangular channel (width wsi, height tsi) with an oxide shell tox on all sides, on a buried oxide
    of thickness tbox over a conducting substrate. gate: 'gaa' (gate all round the shell) or 'tri'
    (conformal gate over the top and sides of the shell and on the BOX surface beside it)."""
    W = wsi + 2 * tox + 2 * side
    H = tbox + tsi + 2 * tox + 20.0
    X, Y = _grid(W, H, h)
    yb, yt = tbox + tox, tbox + tox + tsi
    in_si = (np.abs(X) <= wsi / 2) & (Y >= yb) & (Y <= yt)
    in_ox = (np.abs(X) <= wsi / 2 + tox) & (Y >= tbox) & (Y <= yt + tox) & ~in_si
    eps = np.full(X.shape, eps_box)
    eps[in_ox] = eo
    eps[in_si] = es
    eps[(Y >= tbox) & ~in_ox & ~in_si] = 0.0           # conformal gate metal
    if gate == "gaa":
        eps[~in_ox & ~in_si] = 0.0
    eps[Y < h] = 0.0                                     # substrate
    return Xsec(eps, in_si, h, f"rect_{gate}")


def geom_planar(tsi, tox, es, eo, h, tbox=100.0, eps_box=3.9):
    """Wide sheet with a top gate: one column of cells (periodic in width is equivalent)."""
    H = tbox + tsi + tox + 2 * h
    ny = int(round(H / h))
    y = (np.arange(ny) + 0.5) * h
    eps = np.full(ny, eps_box)
    si = (y >= tbox) & (y < tbox + tsi)
    eps[si] = es
    eps[(y >= tbox + tsi) & (y < tbox + tsi + tox)] = eo
    eps[y >= tbox + tsi + tox] = 0.0
    eps[y < h] = 0.0
    eps = np.tile(eps, (3, 1))
    semi = np.tile(si, (3, 1))
    return Xsec(eps, semi, h, "planar")


def geom_wire_on_plane(d, tox, es, eo, h, cover=1.0, tbox=100.0, eps_box=3.9, eps_out=1.0, side=None):
    """Round wire (diameter d) with an oxide shell tox lying on a substrate oxide (thickness tbox, conducting
    substrate below). The top gate is deposited conformally; cover = fraction of the shell circumference
    (from the top) that it reaches. cover = 1 fills the space down to the substrate plane (Omega gate)."""
    Rg = d / 2 + tox
    side = side if side is not None else 1.5 * Rg
    W = 2 * Rg + 2 * side
    H = tbox + 2 * Rg + 20.0
    X, Y = _grid(W, H, h)
    yc = tbox + Rg
    r = np.hypot(X, Y - yc)
    in_si = r <= d / 2
    in_ox = (r <= Rg) & ~in_si
    eps = np.full(X.shape, eps_out)
    eps[Y < tbox] = eps_box
    eps[in_ox] = eo
    eps[in_si] = es
    ang = np.arccos(np.clip((Y - yc) / np.maximum(r, 1e-9), -1, 1))   # 0 at top, pi at bottom
    outside = (Y >= tbox) & (r > Rg)
    if cover >= 1.0:
        eps[outside] = 0.0
    else:
        # gate metal: a layer of 10 nm on the shell within the covered angle, and on the plane far out
        layer = (r > Rg) & (r <= Rg + 10.0) & (ang <= np.pi * cover)
        eps[layer] = 0.0
        eps[outside & (np.abs(X) > Rg + 10.0) & (Y < tbox + 10.0)] = 0.0
    eps[Y < h] = 0.0
    return Xsec(eps, in_si, h, f"wire_on_plane_c{cover}")


# ----------------------------------------------------------------------------------------------
# axisymmetric longitudinal solve (gate-all-around wire)
def nw2d(R, tox, es, eo, zg=0.0, zmin=-30.0, zmax=None, h=0.25, plane=False):
    """Laplace in (r, z): u = 0 on the metal core (z <= 0, r <= R) [and on the whole plane z <= 0 if plane],
    u = 1 on the gate (r = R + tox, z >= zg), zero normal field elsewhere."""
    rmax = R + tox
    zmax = zmax if zmax is not None else max(80.0, 12 * (R + tox))
    nr = int(round(rmax / h)) + 1
    nz = int(round((zmax - zmin) / h)) + 1
    r = np.linspace(0, rmax, nr)
    z = np.linspace(zmin, zmax, nz)
    Rg_, Zg_ = np.meshgrid(r, z, indexing="ij")
    eps = np.where(Rg_ <= R + 1e-9, es, eo)
    metal = (Zg_ <= 0) & ((Rg_ <= R + 1e-9) | plane)
    gate = np.isclose(Rg_, rmax) & (Zg_ >= zg) & ~metal
    fixed = metal | gate
    val = np.where(gate, 1.0, 0.0)
    idx = -np.ones((nr, nz), int)
    free = ~fixed
    idx[free] = np.arange(free.sum())
    N = int(free.sum())
    hm = lambda a, c: 2 * a * c / (a + c)
    rows, cols, data = [], [], []
    b = np.zeros(N)
    I, J = np.nonzero(free)
    for i, j in zip(I, J):
        k = idx[i, j]
        nb = []
        if i == 0:
            nb.append((1, j, 4 * hm(eps[0, j], eps[1, j]) / h ** 2))
        else:
            if i < nr - 1:
                nb.append((i + 1, j, hm(eps[i, j], eps[i + 1, j]) * (r[i] + h / 2) / (r[i] * h ** 2)))
            nb.append((i - 1, j, hm(eps[i, j], eps[i - 1, j]) * (r[i] - h / 2) / (r[i] * h ** 2)))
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
    A = sp.csr_matrix((data, (rows, cols)), shape=(N, N))
    u = val.copy()
    u[free] = spla.spsolve(A.tocsc(), b)
    j0_ = int(np.argmin(np.abs(z)))
    rin = r <= R + 1e-9
    w = 2 * np.pi * np.maximum(r[rin], h / 4)
    D = 1 - u[rin][:, j0_:]
    return z[j0_:], (w[:, None] * D).sum(0) / w.sum(), D, r[rin], w


# ----------------------------------------------------------------------------------------------
# WKB current through a given source-side profile (same two-band transport as the ceiling model)
KB, HBAR, M0, Q, H = 8.617333e-5, 1.054571817e-34, 9.1093837e-31, 1.602176634e-19, 6.62607015e-34
KT = KB * 300.0


def current_profile(z, Ecs, VD, m, Eg, dE=0.004):
    """Landauer current (A/um, 2D sheet) through source barriers Ec(z) (rows of Ecs, eV, source Fermi level
    at 0, drain at -VD), averaged over the rows; two-band (Kane) WKB, ballistic elsewhere."""
    Ecs = np.atleast_2d(Ecs)
    U = np.linspace(0.0, np.sqrt(max(0.36, float(-Ecs[:, -1].min()) + 0.3)), 25)
    du = U[1] - U[0]
    Emin = max(-VD - 12 * KT, float((Ecs - Eg).min()) - 0.4)
    Emax = 12 * KT + max(0.0, float(Ecs.max()))
    E = np.arange(Emin, Emax, dE)
    w = 1 / (1 + np.exp(np.clip(E / KT, -700, 700))) - 1 / (1 + np.exp(np.clip((E + VD) / KT, -700, 700)))
    keep = np.abs(w) > 1e-30
    E, w = E[keep], w[keep]
    kfac = np.sqrt(2 * m * M0 * Q) / HBAR * 1e-9
    modes = np.sqrt(2 * m * M0 * Q) / (np.pi * HBAR)
    Et = U ** 2
    dz = np.diff(z)
    out = 0.0
    for Ec in Ecs:
        Ecm = 0.5 * (Ec[1:] + Ec[:-1])
        Ecp = Ecm[None, None, :] + Et[None, :, None]
        Evp = Ecm[None, None, :] - Eg - Et[None, :, None]
        EE = E[:, None, None]
        gap = (EE < Ecp) & (EE > Evp)
        prod = np.where(gap, (Ecp - EE) * (EE - Evp) / (Ecp - Evp), 0.0)
        T = np.exp(-2 * (kfac * np.sqrt(prod) * dz[None, None, :]).sum(2))
        MT = (T.sum(1) - 0.5 * (T[:, 0] + T[:, -1])) * du * modes
        out += (2 * Q / H) * Q * np.sum(MT * w) * dE * 1e-6
    return out / len(Ecs)


def band_from_D(D, phi, bend):
    """Ec(z) = phi - bend * (1 - D): D = 1 at the contact, 0 far away (bend = alpha V_G, ideal gate)."""
    return phi - bend * (1 - D)


def lam_equiv(z, Ds, phi, bend, VD, m, Eg, lo=0.3, hi=80.0):
    """Screening length of the exponential wall that carries the same current as the 2D profiles Ds."""
    I2 = current_profile(z, band_from_D(Ds, phi, bend), VD, m, Eg)
    f = lambda lam: np.log(current_profile(z, band_from_D(np.exp(-z / lam)[None, :], phi, bend), VD, m, Eg)) - np.log(I2)
    a, b = lo, hi
    for _ in range(40):
        c = np.sqrt(a * b)
        if f(c) > 0:
            a = c
        else:
            b = c
    return float(np.sqrt(a * b)), float(I2)


# ----------------------------------------------------------------------------------------------
# full 3D check: uniform cross-section X for z >= 0, metal contact in the channel for z < 0
def solve3d(X, zmax, zmin=-10.0, hz=None, zg=0.0, eps_gap=1.0, tol=1e-9, maxiter=20000):
    """Laplace on (x, y, z) cells. z >= zg: conductors of X at u = 1 (gate, substrate). z < 0: channel cells
    are contact metal (u = 0). zmin <= z < zg: gate cells become a dielectric eps_gap (no gate there), the
    substrate (bottom row) stays a conductor. Zero normal field on the outer faces. Returns z (cell centres
    >= 0) and D = 1 - u on the channel cells, shape (n_channel_cells, nz)."""
    h = X.h
    hz = hz or h
    eps2 = X.eps
    nx, ny = eps2.shape
    zc = zmin + (np.arange(int(round((zmax - zmin) / hz))) + 0.5) * hz
    nz = len(zc)
    sub2 = np.zeros_like(X.cond)
    sub2[:, 0] = X.cond[:, 0]
    eps = np.repeat(eps2[:, :, None], nz, 2).astype(float)
    val = np.ones((nx, ny, nz))
    zneg = zc < 0
    pre = zc < zg
    gate2 = X.cond & ~sub2
    g3 = gate2[:, :, None] & pre[None, None, :]
    eps[g3] = eps_gap
    metal = X.semi[:, :, None] & zneg[None, None, :]
    eps[metal] = 0.0
    val[metal] = 0.0
    cond = eps <= 0
    free = ~cond
    idx = -np.ones(eps.shape, np.int64)
    idx[free] = np.arange(free.sum())
    N = int(free.sum())
    diag = np.zeros(N)
    b = np.zeros(N)
    rows, cols, data = [], [], []
    for ax, hh in ((0, h), (1, h), (2, hz)):
        sl1 = [slice(None)] * 3
        sl2 = [slice(None)] * 3
        sl1[ax] = slice(0, -1)
        sl2[ax] = slice(1, None)
        e1, e2 = eps[tuple(sl1)], eps[tuple(sl2)]
        i1, i2 = idx[tuple(sl1)], idx[tuple(sl2)]
        v1, v2 = val[tuple(sl1)], val[tuple(sl2)]
        c = 1.0 / hh ** 2
        ff = (e1 > 0) & (e2 > 0)
        w = c * 2 * e1[ff] * e2[ff] / (e1[ff] + e2[ff])
        rows += [i1[ff], i2[ff]]
        cols += [i2[ff], i1[ff]]
        data += [-w, -w]
        np.add.at(diag, i1[ff], w)
        np.add.at(diag, i2[ff], w)
        fc = (e1 > 0) & (e2 <= 0)          # free then conductor
        w = c * 2 * e1[fc]
        np.add.at(diag, i1[fc], w)
        np.add.at(b, i1[fc], w * v2[fc])
        cf = (e1 <= 0) & (e2 > 0)
        w = c * 2 * e2[cf]
        np.add.at(diag, i2[cf], w)
        np.add.at(b, i2[cf], w * v1[cf])
    rows.append(np.arange(N))
    cols.append(np.arange(N))
    data.append(diag)
    A = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    Minv = sp.diags(1.0 / diag)
    x0 = np.ones(N)
    sol, info = spla.cg(A, b, x0=x0, rtol=tol, maxiter=maxiter, M=Minv)
    u = val.copy()
    u[free] = sol
    keep = ~zneg
    D = 1 - u[X.semi][:, keep]
    return zc[keep], D, info


# ----------------------------------------------------------------------------------------------
# self-consistent (Poisson + Fermi-Dirac electrons) axisymmetric case
QE = 18.0951                       # q/eps0 in V nm (charge density in nm^-3)


def fd_half(eta):
    """Normalised Fermi-Dirac integral F_1/2 (Bednarczyk & Bednarczyk 1978, error < 0.4 %)."""
    nu = eta ** 4 + 50 + 33.6 * eta * (1 - 0.68 * np.exp(-0.17 * (eta + 1) ** 2))
    return 1 / (np.exp(-eta) + 0.75 * np.sqrt(np.pi) * nu ** (-3 / 8))


def nw2d_sc(R, tox, es, eo, phi, bend, Nc_cm3, zmin=-8.0, zmax=None, h=0.1, charge=True, T=300.0):
    """Ec(r, z) in eV (source Fermi level 0): Ec = phi on the metal core (z <= 0), Ec = phi - bend on the gate
    (r = R + tox, z >= 0), div(eps grad Ec) = (q/eps0) (-n) in the channel, electrons in equilibrium with the
    source (n = Nc F_1/2(-Ec/kT)), holes neglected (n-branch on-state). Returns z, Ec rows (channel radii), weights."""
    kT = KB * T
    Nc = Nc_cm3 * 1e-21
    rmax = R + tox
    zmax = zmax if zmax is not None else max(40.0, 14 * R)
    nr = int(round(rmax / h)) + 1
    nz = int(round((zmax - zmin) / h)) + 1
    r = np.linspace(0, rmax, nr)
    z = np.linspace(zmin, zmax, nz)
    Rg_, Zg_ = np.meshgrid(r, z, indexing="ij")
    eps = np.where(Rg_ <= R + 1e-9, es, eo)
    metal = (Zg_ <= 0) & (Rg_ <= R + 1e-9)
    gate = np.isclose(Rg_, rmax) & (Zg_ >= 0) & ~metal
    fixed = metal | gate
    val = np.where(gate, phi - bend, np.where(metal, phi, 0.0))
    free = ~fixed
    idx = -np.ones((nr, nz), int)
    idx[free] = np.arange(free.sum())
    N = int(free.sum())
    hm = lambda a, c: 2 * a * c / (a + c)
    rows, cols, data = [], [], []
    b = np.zeros(N)
    vol = np.zeros(N)
    I, J = np.nonzero(free)
    for i, j in zip(I, J):
        k = idx[i, j]
        nb = []
        if i == 0:
            nb.append((1, j, 4 * hm(eps[0, j], eps[1, j]) / h ** 2))
        else:
            if i < nr - 1:
                nb.append((i + 1, j, hm(eps[i, j], eps[i + 1, j]) * (r[i] + h / 2) / (r[i] * h ** 2)))
            nb.append((i - 1, j, hm(eps[i, j], eps[i - 1, j]) * (r[i] - h / 2) / (r[i] * h ** 2)))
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
    semi = ((Rg_ <= R + 1e-9) & (Zg_ > 0))[free]
    U = spla.spsolve(A, b)                       # Laplace start
    if charge:
        for it in range(300):
            eta = np.clip(-U / kT, -200, 200)
            n = Nc * fd_half(eta)
            dn = Nc * (fd_half(eta + 1e-4) - fd_half(eta - 1e-4)) / 2e-4 / kT   # dn/d(-U)
            F = A @ U - b + QE * np.where(semi, n, 0.0)
            Jm = A - sp.diags(np.where(semi, QE * dn, 0.0))
            dU = spla.spsolve(Jm.tocsc(), -F)
            U += np.clip(dU, -0.05, 0.05)
            if np.abs(dU).max() < 1e-7:
                break
    full = val.copy()
    full[free] = U
    j0_ = int(np.argmin(np.abs(z)))
    rin = r <= R + 1e-9
    return z[j0_:], full[rin][:, j0_:], 2 * np.pi * np.maximum(r[rin], h / 4)
