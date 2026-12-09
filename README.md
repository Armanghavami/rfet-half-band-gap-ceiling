# Half a Band Gap: A First-Principles Drive Ceiling for Doping-Free Reconfigurable Transistors

Arman Ghavami, 2026 · Preprint, doi: [10.5281/zenodo.24976621](https://doi.org/10.5281/zenodo.24976621) · Follow-up to the [barrier audit](https://github.com/Armanghavami/schottky-barrier-audit)

*Keywords: reconfigurable field-effect transistor (RFET), Schottky barrier, band gap, screening length, drive current ceiling, doping-free, germanium nanowire, gate-all-around, WSe2, energy–delay, tunnelling*

At one metal contact the electron and hole barriers add up to the band gap. In a doping-free reconfigurable FET (RFET), where the same contact must inject electrons in one mode and holes in the other, the slower carrier therefore always faces at least half the gap, behind a wall as thick as the screening length λ.
Ballistic two-band transport through that wall gives a drive ceiling whose exponent grows linearly in λ.
Breaking even with 0.7 V CMOS at the best published circuit gains needs λ ≤ 2.1–2.8 nm in Ge and 0.9–1.2 nm in Si.
Three-dimensional electrostatics of five published RFETs gives λ ≈ 5–22 nm, and their measured energy–delay penalties are 22–1900 times past break-even.

## Start here

| | |
| --- | --- |
| **[Full version (23 pages)](paper/Ghavami_2026_half_band_gap_RFET_ceiling_full.pdf)** | The complete paper: derivations, the materials map, every device input, the three tests on published data, the claims one by one, predictions and limitations. |
| **[Short version (6 pages)](paper/Ghavami_2026_half_band_gap_RFET_ceiling_short.pdf)** | The same result for quick reading. |

## Main results

- **Bound.** At one contact φn + φp = Eg, so a contact that serves both carriers puts the slower one behind at least Eg/2 (0.33 eV in Ge, 0.56 eV in Si).
- **Ceiling.** Without doping, only the gate thins that wall, over λ. Each extra nanometre of λ costs a factor of about 2 in Ge and 21 in Si at 0.7 V.
- **Break-even.** Even with the best published circuit savings (−44 % delay, −31 % energy, −41 % area), an ideal RFET matches CMOS only below λ* ≈ 2.1–2.8 nm in Ge, 1.2–1.6 nm in SiGe and 0.9–1.2 nm in Si. WSe₂ cannot in energy × delay.
- **Materials window.** Below a band gap of about 0.45 eV a doping-free contact cannot switch off at room temperature; above it, λ* only shrinks. Even the best channel in a map over gap and mass needs λ ≤ 4.2 nm; Ge (2.1 nm) and In₀.₅₃Ga₀.₄₇As (2.2 nm) sit close together.
- **Real devices.** Five published RFETs have λ = 5–22 nm and are 22–1900 times past break-even.
- **Three tests on published data.** Off-currents show full barriers (4.5–8 decades below what the low published barrier pairs imply); the 1.3 × 10⁴ p/n asymmetry of an Al/Ge wire needs φn ≈ 0.49–0.63 eV, as the sum rule says; measured drive is at 0.06–1.1 of each device's own ceiling in four of five devices.
- **Design rule.** Only Ge gate-all-around wires of at most 7 nm diameter with 2 nm HfO₂ (or 10 nm with 1 nm) reach break-even among practical group-IV geometries.
- **Not affected.** Reconfigurability itself, obfuscation and fewer doping steps. The ceiling limits drive, not function.

## Contents

| Folder | Contents |
| --- | --- |
| [`paper/`](paper/) | Full and short versions (PDF) |
| [`source/`](source/) | LaTeX source of both versions and the figure PDFs |
| [`scripts/`](scripts/) | Every computation and figure |
| [`results/`](results/) | The JSON output of each script (the numbers quoted in the papers) |
| [`data/`](data/) | The published barrier pairs used in Fig. 1(b) (copy of `database/audit_db_v4.json` of the companion repository) |

## Reproduce

Needs Python 3 with numpy, scipy and matplotlib, and a LaTeX installation with `cm-super` (for the figure fonts and the papers).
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
python3 materials_map.py       # break-even lambda over band gap and mass (full version)  (~40 min)
python3 materials_map_analyze.py
python3 figs_p2.py ../source/figs 1 2 3 4
python3 figs_full.py ../source/figs 5 6
cd ../source
pdflatex paper2.tex && pdflatex paper2.tex                  # short version
pdflatex paper2_full.tex && pdflatex paper2_full.tex        # full version
```

`rfet_twoband.py`, `rfet_fix_cost.py` and `circuit_breakeven.py` hold the transport model and the circuit gains it uses.
Device geometries and currents are taken from the cited papers only; each is listed in `device_check.py` and `lambda2d_run.py`.

## Cite

```
A. Ghavami, "Half a band gap: A first-principles drive ceiling for doping-free reconfigurable transistors," preprint, 2026, doi: 10.5281/zenodo.24976621.
Available: https://github.com/Armanghavami/rfet-half-band-gap-ceiling
```

Companion paper: A. Ghavami, "When is an activation energy a Schottky barrier? A band-gap test for published barrier pairs," 2026, doi: 10.5281/zenodo.24976619, https://github.com/Armanghavami/schottky-barrier-audit
