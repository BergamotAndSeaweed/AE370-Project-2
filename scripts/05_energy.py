# 05_energy.py  (report Sec. 3.2, Person 3)
# (a) c_a = 0, no forcing: the trapezoid method conserves
#     E = 1/2 V^T M V + 1/2 U^T K U to round-off for ANY dt (here dt*omega_max >> 1).
# (b) Baseline wing with damping and a gust: the discrete budget
#     E_{k+1} - E_k = dt Vbar.gbar - dt Vbar^T C Vbar holds to round-off.
import _path  # noqa: F401

import numpy as np
from scipy.linalg import eigh

from wingust.checks import energy_budget, free_energy_drift
from wingust.gust import FT, one_minus_cos
from wingust.params import BASELINE as WING
from wingust.plotting import plt, savefig
from wingust.report import ReportNumbers, sci_tex

t_a, rel = free_energy_drift(n=16, dt=0.05, n_steps=2000)
print(f"(a) free, undamped, dt = 0.05: max |E - E0|/E0 = {np.abs(rel).max():.2e} over 2000 steps")

n, dt, H = 16, 0.002, 200 * FT
mod = WING.model(n)
wg = one_minus_cos(H, WING.V, WING.U_ds(H))
t_b, E, W, D, res = energy_budget(mod, wg, 3.0, dt)
print(f"(b) wing, n = {n}, dt = {dt}, H = 200 ft: gust work {W[-1]:.4e} J, "
      f"dissipated {D[-1]:.4e} J, final E {E[-1]:.3e} J")
print(f"    max |E - E0 - (W - D)| / max E = {np.abs(res).max() / E.max():.2e}")

nums = ReportNumbers("05")
nums["energyDrift"] = sci_tex(np.abs(rel).max())
nums["energyBudget"] = sci_tex(np.abs(res).max() / E.max())
nums["energyGustWork"] = f"{W[-1] / 1e3:.1f}"
nums.save()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].plot(t_a, rel, color="#1f77b4")
axes[0].set_xlabel("t"); axes[0].set_ylabel(r"$(E-E_0)/E_0$")
axes[0].set_title("(a) undamped, unforced, dt = 0.05")
axes[1].plot(t_b, E / 1e3, label="E (structure)")
axes[1].plot(t_b, W / 1e3, label="gust work")
axes[1].plot(t_b, D / 1e3, label="aero dissipation")
axes[1].set_xlabel("t [s]"); axes[1].set_ylabel("kJ")
axes[1].set_title("(b) wing, H = 200 ft gust"); axes[1].legend(fontsize=8)
savefig(fig, "fig05_energy")
