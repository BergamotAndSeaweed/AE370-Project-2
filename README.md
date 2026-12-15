# AE370-Project-2

# Gust Response of a Flexible Tapered Wing

**AE 370 (Aerospace Numerical Methods), Group Project 2, UIUC**

## The question

Across the FAA certification gust lengths H = 30 to 350 ft (14 CFR 25.341), which
"1 − cos" gust produces the largest root bending moment on a flexible, tapered
transport wing, and by what factor does the dynamic peak differ from the
quasi-static one?

## The approach

The wing is a cantilevered Euler–Bernoulli beam with spanwise-varying EI(x), m(x)
and chord c(x), loaded by quasi-steady strip-theory lift. The lift gives both the
gust forcing and a distributed aerodynamic damping c_a(x) = ½ρV a₀ c(x):

    m w_tt + c_a w_t + (EI w'')'' = c_a w_g(t)

Space: cubic Hermite finite elements (Lectures 18–19) give
`M U'' + C U' + K U = F w_g(t)`. Time: the trapezoid method (Lectures 10–13),
written for the first-order form z = (U, V), with the constant step matrix
LU-factored once. No library integrator is used; only `scipy.sparse.linalg.splu`
for the linear solve.

## Requirements

Python 3.10 or newer, then

```bash
pip install -r requirements.txt
python -m pytest tests      # fast verification checks (~2 s)
python run_all.py           # every script, every figure and CSV (~30 s)
```

## Layout

| Path | What it holds |
|---|---|
| `wingust/` | The method: `params` (wing, flight condition, chosen n and Δt), `gust` (1 − cos gust), `fem` (M, C, K, F), `march` (trapezoid), `loads` (root moment, quasi-static), `response` (one gust run, spanwise moment), `checks` (Sec. 3 checks as functions) |
| `scripts/` | Numbered studies, one per report section |
| `tests/` | Fast versions of the Sec. 3 checks, run by CI on every push |
| `figures/` | Output of the scripts (PDF for the report, PNG for here) |
| `results/` | Sweep data as CSV (from 07 and 08) |
| `report/` | The LaTeX report (`main.tex`) and its generated `numbers.tex` |
| `run_all.py` | Runs every script in order |

### Scripts

| Script | Report section | Output |
|---|---|---|
| `01_eigs_stability.py` | 2.2 Choosing the integrator | ω₁, ω_max, stiffness ratio, RK4 step limit; `fig01_stability` |
| `02_static_check.py` | 3.2 Static limit and step load | Lecture 19 tip 5/6 − ln 2; dynamic factor 2; `fig02_static_step` |
| `03_modal_check.py` | 3.2 Uniform-beam frequencies | FE vs exact ω_j, mode-1 period; `fig03_modal` |
| `04_mms_convergence.py` | 3.1 Convergence rates | MMS in space and time; `fig04_mms_convergence` |
| `05_energy.py` | 3.2 Energy | conservation and discrete energy budget; `fig05_energy` |
| `06_resolution.py` | 3.3 Choosing n and Δt | refinement tables; `fig06_resolution` |
| `07_gust_sweep.py` | 4.1 Gust sweep (Figure A) | H*, peak root moment; `results/gust_sweep.csv`, `fig07_gust_sweep` |
| `08_stiffness_sweep.py` | 4.2 Dynamic factor vs period ratio (Figure B) | `results/stiffness_sweep.csv`, `fig08_stiffness_sweep` |
| `09_envelope.py` | 4.3 Spanwise envelope (Figure C) | dynamic vs quasi-static moment along the span; `fig09_envelope` |
| `10_engine_mass.py` | 4.4 Extension: the engine (Figure D) | engine as a point mass at the A320 station and moved along the span; `fig10_engine` |
| `11_report_numbers.py` | all | collects the numbers from 01–10 and the parameter table into `report/numbers.tex` |
| `12_overleaf_zip.py` | all | packs `main.tex`, `numbers.tex` and the figures into `report/AE370-Project-2-overleaf.zip` |

## The report

`report/main.tex` is the report. Every computed number in it is a LaTeX macro
(`\Hstar`, `\Mstar`, `\DFmax`, ...) defined in `report/numbers.tex`, which
`scripts/11_report_numbers.py` generates from the numbers that scripts 01–10 record
(`wingust/report.py`, saved to `results/numbers/`). So after a change to
`wingust/params.py`:

```bash
python run_all.py                       # figures, CSVs and report/numbers.tex
cd report && latexmk -pdf main.tex      # or pdflatex main.tex twice
```

Then reread the sentences that describe trends (which gust is critical, where the
factor crosses 1) in case the new parameters change the story, not just the numbers.
**Overleaf.** `run_all.py` also writes `report/AE370-Project-2-overleaf.zip`
(`main.tex` at the top, `numbers.tex`, and the figures in `figures/`), which uploads as
a new Overleaf project and compiles with no Python. If the numbers change after the
group has edited the text in Overleaf, re-upload only `numbers.tex` and any changed
figures.

To quote a new number, record it in the script that computes it rather than typing it
into `main.tex`. Red `\draftnote{...}` items in the PDF are open tasks for the group.

## Verification so far

| Check | Expected | Computed |
|---|---|---|
| Lecture 19 spar tip, n = 32 | 5/6 − ln 2 = 0.1401861528 | 0.1401861540 (rate 4.00) |
| Same, slow ramp through the marcher, n = 16 | 0.1401861528 | error 2.0e-8 |
| Uniform beam ω₁, ω₂, ω₃, n = 16 | 3.5160, 22.0345, 61.6972 | rel. errors 1.3e-7, 5.1e-6, 4.0e-5 (rate 4) |
| Mode-1 period, 200 steps/period | trapezoid phase error (ωΔt)²/12 = 8.22e-5 | 8.21e-5 |
| Step load, no damping, max tip / static | 2 | 2.026 (higher modes add the rest) |
| MMS space, w in L² | slope 4 | 4.03, 4.01, 3.97 |
| MMS space, M_root from EI w″ | slope 2 | 1.97, 1.99, 1.99 |
| MMS space, M_root from root reaction | (faster) | slope 4 |
| MMS time | slope 2 | 2.00–2.03 |
| Energy, c = 0, Δt·ω_max ≫ 1 | conserved | drift 2e-12 over 2000 steps |
| Energy budget with damping and gust | E − E₀ = W − D | residual 3e-12 of max E |

Root-moment recovery: the reaction from the removed root row
(`loads.root_moment_reaction`) is exact in the static case and converges at
O(Δx⁴) in the MMS, against O(Δx²) for EI(0)w″(0).

## Resolution (Sec. 3.3)

All results use **n = 16 elements and Δt = T₁/200 = 0.0015625 s** (`N_ELEM`, `DT` in
`params.py`, with f₁ = 3.2 Hz). With the reaction recovery the peak root moment is within 0.5 %
from n = 4 on; EI·w″ needs n = 8 for 0.5 %, and n = 16 also resolves the
spanwise envelope. In time, the peak converges to 0.1 % by Δt = T₁/200, but at H = 30 ft
the whole M_root(t) history still changed by 2.0 % against Δt/4 at T₁/100, so the script
halved Δt once (0.59 % at T₁/200). That change fell by 3.4× for a 2× smaller step, the
O(Δt²) truncation error, not ringing of the undamped high modes.

## Results with the A320-class parameters

| | |
|---|---|
| Critical gust H* | 190 ft (gust duration 1.67 T₁) |
| Peak incremental root moment at H* | 2.38 MN m, 1.19 × its quasi-static value |
| Against the largest quasi-static value (H = 350 ft) | +7.1 % |
| Largest dynamic factor | 1.21 at H = 150 ft (duration 1.32 T₁) |
| Dynamic factor < 1 (flexibility relieves the load) | H < 86 ft |
| Stiffness sweep, EI × 0.25 to × 4 (f₁ = 1.6 to 6.4 Hz) | max factor 1.07 to 1.33, near duration ≈ 1.2–1.5 T₁ |
| Span, at H* | factor rises from 1.19 at the root to 1.44 at 3/4 span |
| Span, at H = 30 ft | 0.55 at the root but above 1 outboard of mid-span |

The stiffness curves do not collapse: the first-mode aerodynamic damping ratio
ζ₁ falls from 0.41 to 0.10 as the wing stiffens, so stiffer wings overshoot more.

With the earlier draft parameters (L = 15 m, f₁ = 2 Hz, V = 150 m/s, F_g = 1) H* was
214 ft and the root factor 1.16.

## Parameters

`wingust/params.py` models the exposed wing of an Airbus A320-200 (WV000), with every
number traced to a source in its header:

| Quantity | Value | Source |
|---|---|---|
| Semi-span outboard of side of body | 14.98 m | span 33.91 m, S = 122.4 m², taper 0.24 (Jenkinson et al., Data A); fuselage 3.95 m (Airbus AC) |
| Chord, side of body → tip | 5.31 → 1.40 m | trapezoidal reference wing |
| Mass per span | 315 → 83 kg/m (2,980 kg per panel), ∝ chord | Torenbeek Eq. 8-12 at MZFW, dry wing |
| EI(x) | EI(0) (c/c_root)³, EI(0) = 3.7e8 N m² | box at 15–60 % chord sized for n_ult = 3.75 at 400 MPa |
| f₁ (clamped) | 3.2 Hz | from that EI and mass (3.18 Hz) |
| a₀ | 5.65 /rad | swept-wing slope, AR 9.39, Λ¼ = 25°, M 0.688 (Raymer Eq. 12.6) |
| Flight condition | V_C = VMO = 350 KCAS at 15,000 ft = 221.7 m/s TAS, ρ = 0.771 kg/m³ | EASA TCDS A.064 |
| U_ref | 44 ft/s EAS at 15,000 ft | 14 CFR 25.341(a)(5)(i) |
| F_g | 0.897 (0.834 at sea level, Z_mo = 39,100 ft) | 25.341(a)(6) with MLW/MTOW = 0.878, MZFW/MTOW = 0.823 |
| H range | 30 to 350 ft | 25.341(a)(3) |

`params.derived_values()` reproduces the derived numbers. The model leaves out the
engine (3.8 m from the root, moving f₁ by about 2 %), wing fuel, torsion, sweep and
unsteady aerodynamics.
