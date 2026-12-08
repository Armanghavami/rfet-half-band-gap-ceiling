# Half a Band Gap: a drive ceiling for doping-free reconfigurable transistors

**Paper 2** · Arman Ghavami, 2026 · [PDF](Ghavami_2026_half_band_gap_RFET_ceiling.pdf)

At one metal contact the electron and hole barriers add up to the band gap, so in a doping-free reconfigurable FET the slower carrier always faces at least half the gap, behind a wall as thick as the screening length λ.
Ballistic two-band transport through that wall gives a drive ceiling whose exponent grows linearly in λ.
Breaking even with 0.7 V CMOS at the best published circuit gains needs λ ≤ 2.1–2.8 nm in Ge and 0.9–1.2 nm in Si.
Three-dimensional electrostatics of five published RFETs gives λ ≈ 5–22 nm, and their measured energy–delay penalties are 22–1900 times past break-even.
Published off-currents show full barriers, the p/n asymmetry of an Al/Ge wire follows the band-gap sum, and four of the five devices run at 0.06–1.1 of their own ceiling.

Companion audit (Paper 1): [schottky-barrier-audit](https://github.com/Armanghavami/schottky-barrier-audit).

## Contents

| Folder | Contents |
| --- | --- |
| `Ghavami_2026_half_band_gap_RFET_ceiling.pdf` | The paper (6 pages) |
| [`source/`](source/) | LaTeX source and figure PDFs |
| [`scripts/`](scripts/) | Every computation and figure |
| [`results/`](results/) | The JSON output of each script (the numbers quoted in the paper) |
| [`data/`](data/) | The published barrier pairs used in Fig. 1(b) (copy of `database/audit_db_v4.json`) |

## Reproduce

Needs Python 3 with numpy, scipy and matplotlib, and a LaTeX installation (for the figure fonts and the paper).
All paths are relative; run from `scripts/`:

```
cd scripts
python3 lambda2d_run.py        # 2D/3D electrostatics of lambda, validation, mobile charge  (~30 min on 4 cores)
python3 lambda2d_table.py      # per-device lambda_2D used below
python3 ceiling_map.py         # drive ceiling vs lambda, all materials                      (~20 min)
python3 device_check.py        # high-voltage extension, each device's ceiling, p/n test    (~4 min)
python3 hiv_extra.py           # high-voltage points at the smallest lambdas
python3 analyze.py             # break-even lambda, penalties, ratios -> results/summary.json
python3 leak_consistency.py    # off-current test (Fig. 4a)
python3 figs_p2.py ../source/figs 1 2 3 4
cd ../source && pdflatex paper2.tex && pdflatex paper2.tex
```

`rfet_twoband.py`, `rfet_fix_cost.py` and `circuit_breakeven.py` hold the transport model and the circuit gains it uses.
Device geometries and currents are taken from the cited papers only; each is listed in `device_check.py` and `lambda2d_run.py`.

## Cite

```
A. Ghavami, "Half a band gap: A first-principles drive ceiling for doping-free reconfigurable transistors," 2026.
Available: https://github.com/Armanghavami/rfet-half-band-gap-ceiling
```

Companion paper: A. Ghavami, "When is an activation energy a Schottky barrier? A band-gap test for published barrier pairs," 2026, https://github.com/Armanghavami/schottky-barrier-audit
