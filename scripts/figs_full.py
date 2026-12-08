#!/usr/bin/env python3
"""Extra figures for the full version of Paper 2. Usage: figs_full.py OUTDIR [5] [6]
 5: break-even lambda* against band gap for five masses (results/materials_map_summary.json)
 6: equivalent screening length of gate-all-around wires vs diameter (results/lambda2d.json)"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "source", "figs")
WHICH = sys.argv[2:] or ["5", "6"]
R = os.path.join(HERE, "..", "results") + os.sep
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}", "font.family": "serif",
                     "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "in", "ytick.direction": "in",
                     "pdf.fonttype": 42, "legend.fontsize": 6.5})
LSTAR = {"Ge": (2.15, 2.84), "Si": (0.88, 1.21)}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=400); plt.close(fig)


def lab(ax, s):
    ax.text(-0.14, 1.02, r"\textbf{(%s)}" % s, transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left")


def fig6():
    G = json.load(open(R + "lambda2d.json"))["gaa_wires"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.28))
    cols = {0.5: "#7D3C98", 1.0: "#1F5FA8", 2.0: "#D68910", 3.0: "#C0392B"}
    for ax, mat, l in zip(axs, ("Ge", "Si"), "ab"):
        rows = [w for w in G if w["mat"] == mat]
        for t in sorted(set(w["tox"] for w in rows)):
            rr = sorted([w for w in rows if w["tox"] == t], key=lambda w: w["d"])
            ax.plot([w["d"] for w in rr], [w["lam_eq_0.7"] for w in rr], "o-", ms=3, lw=1.0, color=cols[t],
                    label=r"%g nm HfO$_2$" % t)
        ed, eda = LSTAR[mat]
        ax.axhline(ed, color="k", lw=0.8)
        ax.axhline(eda, color="k", lw=0.8, ls="--")
        x0 = ax.get_xlim()[0]
        ax.text(0.98, ed, r"$\lambda^*$, $E\times D$", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.5)
        ax.text(0.98, eda, r"$\lambda^*$, $E\times D\times A$", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.5)
        ax.set_xlabel("wire diameter $d$ (nm)")
        ax.set_ylabel(r"equivalent screening length $\lambda_\mathrm{2D}$ (nm)")
        ax.set_title(mat + " gate-all-around wire, 0.7 V", fontsize=8)
        ax.legend(frameon=False, loc="lower right")
        ax.set_ylim(0, 3.6 if mat == "Ge" else 1.9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(0.02, 0.98, r"published RFETs: $\lambda_\mathrm{2D}$ = 5--22 nm (off scale)", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.5, color="0.35")
        lab(ax, l)
    save(fig, "fig6_gaa")


def fig5():
    S = json.load(open(R + "materials_map_summary.json"))
    egs, ms = np.array(S["egs"]), S["ms"]
    cols = ["#1E8449", "#1F5FA8", "#7D3C98", "#D68910", "#C0392B"]
    nw = np.array(S["no_window"], dtype=bool)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(wspace=0.25))
    for ax, key, title, l in zip(axs, ("lstar_ED", "lstar_EDA"),
                                 (r"$E\times D$ (penalty 2.6)", r"$E\times D\times A$ (penalty 4.4)"), "ab"):
        Z = np.array([[np.nan if v is None else v for v in row] for row in S[key]])   # [Eg][m]
        # Eg <= 0.40 eV: no logic window at any lambda or mass; 0.45 eV: window only for some lambda (marginal,
        # off-current within 2x of the 100 nA/um limit). Lines start at 0.50 eV.
        ax.axvspan(0.3, 0.425, color="0.82", lw=0)
        ax.axvspan(0.425, 0.475, color="0.92", lw=0)
        ax.text(0.362, 0.64, "cannot\nswitch\noff", ha="center", va="bottom", fontsize=6.0, color="0.2")
        ax.text(0.45, 0.64, "edge", ha="center", va="bottom", fontsize=6.0, color="0.3", rotation=90)
        lo = 0.50
        keep = egs >= lo
        ax.axhspan(5.0, 7.0, color="#F2D7D5", lw=0)
        ax.text(1.62, 5.6, r"published RFETs: $\lambda_\mathrm{2D}\ge5$ nm", ha="right", va="center", fontsize=6.2, color="#922B21")
        for j, (m, c) in enumerate(zip(ms, cols)):
            y = Z[:, j].copy()
            y[~keep] = np.nan
            capped = y >= 99
            y[capped] = 5.0
            ok = np.isfinite(y)
            ax.plot(egs[ok], y[ok], "o-", ms=2.6, lw=1.0, color=c, label=r"$m^*=%g\,m_0$" % m)
            for e_, yy in zip(egs[capped], y[capped]):
                ax.annotate("", xy=(e_, 5.45), xytext=(e_, 5.0), arrowprops=dict(arrowstyle="->", color=c, lw=0.8))
        for name, (eg, m) in S["points"].items():
            # lambda* of a material: interpolate in log(m) between the two nearest mass columns, then in Eg
            if eg < lo:
                ax.plot(eg, 0.9, "x", color="k", ms=4, mew=0.9)
                ax.annotate(name, (eg, 0.9), xytext=(-4, 4), textcoords="offset points", fontsize=6.2)
                continue
            # bilinear in (Eg, log m) on the grid; plotted only if all four corners have a finite lambda*
            Zc = np.array([[np.nan if (v is None or v >= 99) else v for v in row] for row in S[key]], float)
            lm = np.log(np.array(ms)); x = np.log(m)
            i = int(np.clip(np.searchsorted(egs, eg) - 1, 0, len(egs) - 2)); jj = int(np.clip(np.searchsorted(lm, x) - 1, 0, len(ms) - 2))
            if np.isclose(egs[i + 1], eg): i = min(i + 1, len(egs) - 2) if False else i
            ti = (eg - egs[i]) / (egs[i + 1] - egs[i]); tj = (x - lm[jj]) / (lm[jj + 1] - lm[jj])
            corners = [Zc[i, jj], Zc[i, jj + 1], Zc[i + 1, jj], Zc[i + 1, jj + 1]]
            w = [(1 - ti) * (1 - tj), (1 - ti) * tj, ti * (1 - tj), ti * tj]
            if any((wk > 1e-9 and not np.isfinite(c)) for c, wk in zip(corners, w)) or not keep[i]:
                ax.text(eg, 0.66, name + "\nnone", ha="center", va="bottom", fontsize=6.0)
                continue
            yv = float(np.exp(sum(wk * np.log(c) for c, wk in zip(corners, w) if wk > 1e-9)))
            ax.plot(eg, yv, "s", mfc="white", mec="k", ms=3.6, mew=0.8, zorder=5)
            off = {"Ge": (-15, 2)}.get(name, (3, 3))
            ax.annotate(name, (eg, yv), xytext=off, textcoords="offset points", fontsize=6.2, zorder=6)
        ax.set_yscale("log")
        ax.set_ylim(0.6, 7.0); ax.set_xlim(0.3, 1.65)
        ax.set_yticks([0.75, 1, 1.5, 2, 3, 5]); ax.set_yticklabels(["0.75", "1", "1.5", "2", "3", "5"])
        ax.minorticks_off()
        ax.set_xlabel(r"band gap $E_\mathrm{g}$ (eV)")
        ax.set_ylabel(r"break-even screening length $\lambda^*$ (nm)")
        ax.set_title(title, fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if l == "a":
            ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=6.2)
        lab(ax, l)
    save(fig, "fig5_materials")


if __name__ == "__main__":
    if "6" in WHICH:
        fig6()
    if "5" in WHICH:
        fig5()
