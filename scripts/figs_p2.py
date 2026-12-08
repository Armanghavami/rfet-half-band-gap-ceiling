#!/usr/bin/env python3
"""Figures for Paper 2 (vector PDF + PNG). Usage: figs_p2.py OUTDIR"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "figs")
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "audit_db_v4.json")
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}", "font.family": "serif",
                     "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                     "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42, "legend.fontsize": 6.5})
ARR, FIT, DIO, DOP = "#C0392B", "#1F5FA8", "#1E8449", "#7D3C98"
MC = {"Ge": "#C0392B", "SiGe": "#D68910", "Si": "#1F5FA8", "WSe2": "#1E8449"}
MLAB = {"Ge": r"Ge ($E_\mathrm{g}/2=0.33$ eV)", "SiGe": r"Si$_{0.5}$Ge$_{0.5}$ (0.48 eV)",
        "Si": r"Si (0.56 eV)", "WSe2": r"WSe$_2$ (0.65 eV)"}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=400); plt.close(fig)


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def rng(v):
    return (v[0], v[1]) if isinstance(v, (list, tuple)) else (v, v)


def lab(ax, s, x=-0.16, y=1.02):
    ax.text(x, y, r"\textbf{(%s)}" % s, transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left")


# ---------------- Fig. 1: contact band diagram + normalized barrier plane ----------------
def fig1():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw=dict(width_ratios=[1.0, 0.78], wspace=0.25))
    # (a) band diagram of the slower branch at a half-gap contact
    Eg, lam, phi, aov = 0.66, 3.0, 0.33, 0.37
    x = np.linspace(0, 16, 400)
    Ec = -aov + (phi + aov) * np.exp(-x / lam)
    Ev = Ec - Eg
    a.fill_between([-4, 0], [-1.35, -1.35], [0, 0], color="#ddd", lw=0)
    a.plot([-4, 16], [0, 0], color="#444", lw=0.6, ls=(0, (4, 2)))
    a.text(-3.8, 0.04, r"$E_\mathrm{F}$ (metal)", fontsize=7)
    a.plot(x, Ec, color=FIT, lw=1.2); a.plot(x, Ev, color=ARR, lw=1.2)
    a.text(15.8, Ec[-1] + 0.04, r"$E_\mathrm{c}$", color=FIT, ha="right", fontsize=7.5)
    a.text(15.8, Ev[-1] - 0.11, r"$E_\mathrm{v}$", color=ARR, ha="right", fontsize=7.5)
    a.annotate("", xy=(-0.35, phi), xytext=(-0.35, 0.0), arrowprops=dict(arrowstyle="<->", lw=0.6))
    a.text(-0.6, phi / 2, r"$\phi_\mathrm{n}$", fontsize=7.5, va="center", ha="right")
    a.annotate("", xy=(-0.35, -Eg + phi), xytext=(-0.35, 0.0), arrowprops=dict(arrowstyle="<->", lw=0.6, color="k"))
    a.text(-0.6, -0.17, r"$\phi_\mathrm{p}$", fontsize=7.5, va="center", ha="right")
    xt = -lam * np.log(aov / (phi + aov))
    a.annotate("", xy=(xt, 0.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="k", mutation_scale=7))
    a.text(xt / 2 + 0.3, -0.07, r"tunnelling", fontsize=6.3, ha="center", va="top")
    a.annotate("", xy=(13, -aov), xytext=(13, 0.0), arrowprops=dict(arrowstyle="<->", lw=0.6))
    a.text(12.7, -aov / 2, r"$a=\alpha V-E_\mathrm{g}/2$", fontsize=6.8, ha="right", va="center")
    a.annotate("", xy=(0, -0.95), xytext=(lam, -0.95), arrowprops=dict(arrowstyle="<->", lw=0.6))
    a.text(lam / 2, -1.02, r"$\lambda$", fontsize=7.5, ha="center", va="top")
    a.text(-2.0, -0.7, "metal", fontsize=7, ha="center", rotation=90, va="center")
    a.text(8.0, 0.43, r"$\phi_\mathrm{n}+\phi_\mathrm{p}=E_\mathrm{g}\ \Rightarrow\ \max(\phi_\mathrm{n},\phi_\mathrm{p})\ge E_\mathrm{g}/2$",
           fontsize=6.8, ha="center")
    a.set_xlim(-4, 16); a.set_ylim(-1.35, 0.55)
    a.set_xlabel(r"Distance from the contact, $x$ (nm)"); a.set_ylabel(r"Energy (eV)")
    clean(a); lab(a, "a", -0.13)
    # (b) normalized barrier plane
    rows = [r for r in json.load(open(DB)) if r.get("verdict") not in (None, "not tested")]

    def cls(r):
        w = r.get("wall_class", "gated")
        if w == "diode": return "dio"
        if w == "doped": return "dop"
        return "arr" if r["method"] in ("AK", "AX") else "fit"
    sty = {"arr": dict(marker="o", ms=3.8, mfc=ARR, mec="white", mew=0.4),
           "fit": dict(marker="s", ms=3.4, mfc="white", mec=FIT, mew=0.8),
           "dio": dict(marker="^", ms=4.2, mfc=DIO, mec="white", mew=0.4),
           "dop": dict(marker="D", ms=3.6, mfc=DOP, mec="white", mew=0.4)}
    b.add_patch(plt.Rectangle((0, 0), 0.5, 0.5, color="k", alpha=0.07, lw=0))
    b.text(0.25, 0.31, "both below $E_\\mathrm{g}/2$:\nnot possible\nat one contact", ha="center", fontsize=6.3, color="#444")
    b.plot([0, 1], [1, 0], color="#333", lw=0.8)
    b.plot([0.5, 0.5], [0, 0.5], color="#777", lw=0.5, ls=(0, (2, 2))); b.plot([0, 0.5], [0.5, 0.5], color="#777", lw=0.5, ls=(0, (2, 2)))
    b.plot(0.5, 0.5, marker="*", ms=7, mfc="#F4D03F", mec="k", mew=0.4, zorder=6)
    b.annotate("best contact for\nthe slower branch", xy=(0.5, 0.5), xytext=(0.66, 0.74), fontsize=6.3,
               arrowprops=dict(arrowstyle="-", lw=0.4))
    n_in = {k: 0 for k in sty}; n_all = {k: 0 for k in sty}
    for order in ("dio", "dop", "fit", "arr"):
        for r in rows:
            k = cls(r)
            if k != order: continue
            g0, g1 = rng(r["gap"]); n0, n1 = rng(r["phi_n"]); p0, p1 = rng(r["phi_p"])
            G = 0.5 * (g0 + g1); xn, yp = 0.5 * (n0 + n1) / G, 0.5 * (p0 + p1) / G
            n_all[k] += 1; n_in[k] += int(max(xn, yp) < 0.5)
            b.plot(xn, yp, ls="none", zorder=4 if k == "arr" else 3, **sty[k])
    h = [Line2D([], [], color="#333", lw=0.8)] + [Line2D([], [], ls="none", **sty[k]) for k in ("dio", "dop", "fit", "arr")]
    l = [r"Sum rule $\phi_\mathrm{n}+\phi_\mathrm{p}=E_\mathrm{g}$", f"Diodes, thick wall ({n_all['dio']})", f"Doped (thin) wall ({n_all['dop']})",
         f"Gated, fit with tunnelling ({n_all['fit']})", f"Gated, activation energy ({n_all['arr']})"]
    b.legend(h, l, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.5, fontsize=6.2)
    b.set_xlim(0, 1.05); b.set_ylim(0, 1.05); b.set_aspect("equal")
    b.set_xlabel(r"Reported electron barrier, $\phi_\mathrm{n}/E_\mathrm{g}$")
    b.set_ylabel(r"Reported hole barrier, $\phi_\mathrm{p}/E_\mathrm{g}$")
    clean(b); lab(b, "b", -0.2)
    fig.subplots_adjust(left=0.07, right=0.80, bottom=0.15, top=0.93)
    save(fig, "fig1_bound")
    json.dump({"n_all": n_all, "n_inside_halfgap_square": n_in}, open(R + "fig1_counts.json", "w"))
    print("fig1", n_all, n_in)



# ---------------- Fig. 2: drive ceiling vs screening length ----------------
SUM = None
def summ():
    global SUM
    if SUM is None:
        SUM = json.load(open(R + "summary.json"))
    return SUM


DEVL = {"Simon2020": 6.5, "Ghosh2025": 13.0, "Wind2024": 23.1, "Boeckle2023": 32.0, "Behrle2025": 15.2}


def fig2():
    S = summ(); BE = S["breakeven"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw=dict(wspace=0.3))
    for m in ("Ge", "SiGe", "Si", "WSe2"):
        e = S["materials"][m]; L = np.array(e["lams"]); I = np.array(e["Ion_0p7V"], float) * 1e6
        a.plot(L, I, "-o", color=MC[m], ms=2.5, lw=1.0, label=MLAB[m])
        b.plot(L, e["Pmin_ED"], "-o", color=MC[m], ms=2.5, lw=1.0)
    e = S["materials"]["Ge_pub0.27"]
    a.plot(e["lams"], np.array(e["Ion_0p7V"], float) * 1e6, ls=(0, (3, 2)), color=MC["Ge"], lw=0.9, label=r"Ge, published $\phi_\mathrm{n}=0.27$ eV")
    b.plot(e["lams"], e["Pmin_ED"], ls=(0, (3, 2)), color=MC["Ge"], lw=0.9)
    a.axhline(1000, color="k", lw=0.7); a.text(29, 1150, "CMOS, 0.7 V", fontsize=6.3, ha="right")
    a.axhline(BE["I_req_ED_at_0p7"] * 1e6, color="#555", lw=0.6, ls=(0, (4, 2)))
    a.text(29, BE["I_req_ED_at_0p7"] * 1e6 * 1.15, "needed to break even", fontsize=6.3, ha="right", color="#444")
    devs = S.get("devices", [])
    lo_all = min(d["lam"][0] for d in devs) if devs else 6.0
    for ax in (a, b):
        ax.axvspan(lo_all, 40, color="k", alpha=0.06, lw=0)
        ax.set_xscale("log"); ax.set_xlim(0.7, 35); ax.set_yscale("log")
        ax.set_xlabel(r"Screening length of the contact, $\lambda$ (nm)")
        ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
        clean(ax)
    a.text(29, 2.0, "every RFET\nbuilt so far", fontsize=6.3, color="#444", va="bottom", ha="right")
    a.set_ylim(1e-3, 5e3); a.set_ylabel(r"Ceiling on drive at 0.7 V, $I_\mathrm{on}$ ($\mu$A/$\mu$m)")
    a.legend(loc="lower left", frameon=False, handlelength=2.2)
    b.axhline(BE["ED"], color="#555", lw=0.6, ls=(0, (4, 2))); b.axhline(BE["EDAP"], color="#555", lw=0.6, ls=(0, (1, 1.5)))
    b.axhline(1, color="k", lw=0.6)
    b.text(29, BE["ED"] * 0.62, r"break-even, $E\times D$ (2.6)", fontsize=6.2, color="#444", ha="right")
    b.text(29, BE["EDAP"] * 1.15, r"break-even, $E\times D\times A$ (4.4)", fontsize=6.2, color="#444", ha="right")
    b.text(29, 0.62, "CMOS", fontsize=6.2, ha="right")
    b.set_ylim(0.3, 1e5); b.set_ylabel(r"Best per-device penalty, $E\times D$ vs CMOS")
    lab(a, "a", -0.17); lab(b, "b", -0.17)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.17, top=0.93)
    save(fig, "fig2_ceiling")


# ---------------- Fig. 3: published devices vs the ceiling ----------------
def fig3():
    S = summ(); BE = S["breakeven"]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for m in ("Ge", "Si"):
        e = S["materials"][m]
        ax.plot(e["lams"], e["Pmin_ED"], "-", color=MC[m], lw=1.0, label=f"Ceiling, ideal {m} device")
    mk = {"Si": "o", "Ge": "s"}
    for d in S.get("devices", []):
        lam = d["lam"][1]; lo, hi = d["lam"][0], d["lam"][2]
        p = d["P_ED_slow_logicV"]; pf = d["P_ED_fast_logicV"]
        c = MC[d["mat"]]
        ax.plot([lo, hi], [p, p], color=c, lw=0.6, alpha=0.7)
        ax.plot(lam, p, marker=mk[d["mat"]], ms=4.5, mfc=c, mec="white", mew=0.4, ls="none", zorder=4)
        ax.plot(lam, pf, marker=mk[d["mat"]], ms=4.0, mfc="white", mec=c, mew=0.8, ls="none", zorder=4)
        ax.plot([lam, lam], [pf, p], color=c, lw=0.5, alpha=0.6)
        name = d["key"][:-4] + " " + d["key"][-4:]
        name = name.replace("Boeckle", r"B\"ockle")
        off = {"Wind2024": (1.06, 0.45, "left"), "Boeckle2023": (0.93, 1.6, "right"), "Behrle2025": (1.15, 1.0, "left")}.get(d["key"], (1.07, 1.25, "left"))
        ax.text(lam * off[0], p * off[1], name, fontsize=5.8, color="#333", ha=off[2])
        if d.get("lam_formula"):
            lf = d["lam_formula"][1]
            ax.plot(lf, p, marker="x", ms=3.2, mec="#888", mew=0.7, ls="none", zorder=3)
            ax.annotate("", xy=(lam * 1.03, p), xytext=(lf * 0.97, p),
                        arrowprops=dict(arrowstyle="->", lw=0.5, color="#888", shrinkA=0, shrinkB=0))
    ax.axhline(BE["ED"], color="#555", lw=0.6, ls=(0, (4, 2))); ax.axhline(BE["EDAP"], color="#555", lw=0.6, ls=(0, (1, 1.5)))
    ax.axhline(1, color="k", lw=0.6); ax.text(42, 0.6, "CMOS", fontsize=6.2, ha="right")
    ax.text(42, BE["EDAP"] * 1.2, "break-even (2.6 / 4.4)", fontsize=6.2, color="#444", ha="right")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.7, 45); ax.set_ylim(0.3, 3e7)
    ax.set_xticks([1, 2, 5, 10, 20, 40]); ax.set_xticklabels(["1", "2", "5", "10", "20", "40"])
    ax.set_xlabel(r"Screening length, $\lambda$ (nm)"); ax.set_ylabel(r"Per-device $E\times D$ penalty vs CMOS")
    h = [Line2D([], [], color=MC["Ge"], lw=1), Line2D([], [], color=MC["Si"], lw=1),
         Line2D([], [], ls="none", marker="o", ms=4.5, mfc="#777", mec="white"), Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec="#777"),
         Line2D([], [], ls="none", marker="x", ms=3.2, mec="#888", mew=0.7)]
    ax.legend(h, ["Ceiling, ideal Ge", "Ceiling, ideal Si", r"Measured, slower branch, at $\lambda_\mathrm{2D}$", "Measured, faster branch",
                  r"Same, at closed-form $\lambda$"], loc="upper left", frameon=False)
    clean(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "fig3_devices")


PN_SPAN = []


# ---------------- Fig. 4: evidence: no off-state leak; p/n imbalance ----------------
def fig4():
    S = summ()
    LC = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "leak_consistency.json")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw=dict(wspace=0.32))
    rows = [r for r in LC["rows"] if r.get("log10_L_meas_upper")]
    names = []
    for i, r in enumerate(rows):
        p0, p1 = r["log10_L_pred"]; m0, m1 = r["log10_L_meas_upper"]
        a.plot([i, i], [p0, p1], color=ARR, lw=3, solid_capstyle="butt")
        a.plot([i, i], [m0, m1 if m1 > m0 + 0.05 else m0 + 0.05], color=FIT, lw=3, solid_capstyle="butt")
        nm = r["study"].split("(")[0].replace("Behrle/TU Wien", "Behrle").replace("ACS AEM", "").replace("Adv Sci", "")
        nm = {0: "Al/Ge wire", 1: "Al/Si wire"}.get(i, None) or r["channel"].split(",")[0][:14]
        names.append(nm)
    a.axhline(0, color="k", lw=0.6)
    a.set_xticks(range(len(rows))); a.set_xticklabels(["Al/Ge\nwire", "Al/Si\nwire", "Cr/ReSe$_2$\nflake", "NiSi$_2$/Si\nSiO$_2$", "NiSi$_2$/Si\nAl$_2$O$_3$", "Al/Si\nsheet"][:len(rows)], fontsize=5.8)
    a.set_ylabel(r"Extra off-current, $\log_{10}L$")
    a.text(len(rows) - 0.6, 8.3, "predicted if the low\nreadings were barriers", color=ARR, fontsize=6.2, ha="right", va="top")
    a.text(len(rows) - 0.6, -3.5, "measured", color=FIT, fontsize=6.2, ha="right")
    a.set_ylim(-5.5, 9); clean(a); lab(a, "a", -0.14)
    pn = S.get("pn", {})
    ge = [d for d in S["devices"] if d["key"] == "Behrle2025"][0]["lam"]
    keys = [(f"lam{ge[1]}_bend1.0", "-"), (f"lam{ge[0]}_bend0.6", (0, (3, 2))), (f"lam{ge[2]}_bend1.5", (0, (1, 1.5)))]
    cross = []
    for key, ls in keys:
        if key in pn:
            v = pn[key]; b.plot(v["phi_n"], v["p_over_n_sumrule"], color="#333", ls=ls, lw=0.9,
                                label=r"$\lambda$=%.1f nm, bend %s eV" % (float(key[3:].split("_")[0]), key.split("bend")[1]))
    for key, v in pn.items():
        x, y = np.array(v["phi_n"]), np.log(np.array(v["p_over_n_sumrule"]))
        if y.max() > np.log(1.3e4) > y.min():
            i = int(np.argmax(y > np.log(1.3e4)))
            cross.append(float(np.interp(np.log(1.3e4), y[i - 1:i + 1], x[i - 1:i + 1])))
    PN_SPAN[:] = [min(cross), max(cross)] if cross else [0.52, 0.65]
    b.axhline(1.3e4, color=FIT, lw=1.0); b.text(0.04, 1.3e4 * 1.8, r"measured, Al/Ge: $1.3\times10^4$", color=FIT, fontsize=6.3)
    b.axvspan(0.27, 0.32, color=ARR, alpha=0.15, lw=0); b.text(0.265, 3e-6, "published\n0.27--0.32", fontsize=6, color=ARR, ha="right")
    b.axvspan(PN_SPAN[0], PN_SPAN[1], color=FIT, alpha=0.12, lw=0); b.text(PN_SPAN[0] + 0.008, 1e-2, "from the\nband-gap sum", fontsize=6, color=FIT)
    print("pn span", PN_SPAN)
    b.set_yscale("log"); b.set_xlim(0.03, 0.63)
    b.set_xlabel(r"Electron barrier, $\phi_\mathrm{n}$ (eV), with $\phi_\mathrm{p}=E_\mathrm{g}-\phi_\mathrm{n}$")
    b.set_ylabel(r"Hole/electron on-current, $I_p/I_n$")
    b.legend(loc="lower right", frameon=False, fontsize=5.8)
    clean(b); lab(b, "b", -0.14)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.2, top=0.93)
    save(fig, "fig4_evidence")

if __name__ == "__main__":
    which = sys.argv[2:] or ["1"]
    if "1" in which: fig1()
    if "2" in which: fig2()
    if "3" in which: fig3()
    if "4" in which: fig4()
