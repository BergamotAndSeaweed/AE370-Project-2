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
python run_all.py           # every script, every figure (~20 s so far)
```

## Layout

| Path | What it holds |
|---|---|
| `wingust/` | The method: `params` (wing, flight condition), `gust` (1 − cos gust), `fem` (M, C, K, F), `march` (trapezoid), `loads` (root moment, quasi-static), `checks` (Sec. 3 checks as functions) |
| `scripts/` | Numbered studies, one per report section |
| `tests/` | Fast versions of the Sec. 3 checks, run by CI on every push |
| `figures/` | Output of the scripts (PDF for the report, PNG for here) |
| `run_all.py` | Runs every script in order |

### Scripts

| Script | Report section | Output |
|---|---|---|
| `01_eigs_stability.py` | 2.2 Choosing the integrator | ω₁, ω_max, stiffness ratio, RK4 step limit; `fig01_stability` |
| `02_static_check.py` | 3.2 Static limit and step load | Lecture 19 tip 5/6 − ln 2; dynamic factor 2; `fig02_static_step` |
| `03_modal_check.py` | 3.2 Uniform-beam frequencies | FE vs exact ω_j, mode-1 period; `fig03_modal` |
| `04_mms_convergence.py` | 3.1 Convergence rates | MMS in space and time; `fig04_mms_convergence` |
| `05_energy.py` | 3.2 Energy | conservation and discrete energy budget; `fig05_energy` |
| `06`–`09` | 3.3, 4 | resolution study, gust and stiffness sweeps, envelope (to do) |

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

## Parameters

`wingust/params.py` holds draft values from the outline: L = 15 m, chord 4 → 1.5 m,
m 250 → 75 kg/m, linear EI taper to 15 % at the tip with EI(0) scaled so f₁ = 2 Hz,
V = 150 m/s TAS at 15,000 ft (ISA ρ = 0.771 kg/m³), a₀ = 2π, U_ref = 44 ft/s EAS,
F_g = 1. These are to be finalized and cited (Sec. 1.3).
