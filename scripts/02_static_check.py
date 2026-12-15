# 02_static_check.py  (report Sec. 3.2, Person 3)
# Two checks with known answers:
#  (a) Static limit: Lecture 19's spar (EI = 1 - x/2, q = 1, L = 1).
#      Direct solve K U = f, and a slow ramp through the time marcher.
#      Exact tip deflection 5/6 - ln 2 = 0.1402.
#  (b) Step load on a uniform undamped beam: the tip oscillates between 0 and
#      2x the static deflection (dynamic factor 2, single-mode theory).
import _path  # noqa: F401

import numpy as np

from wingust.checks import (SPAR_TIP, ramped_spar_tip, static_spar_tip,
                            step_load_response)
from wingust.plotting import plt, savefig
from wingust.report import ReportNumbers, sci_tex

print(f"(a) Lecture 19 spar, exact tip = 5/6 - ln 2 = {SPAR_TIP:.10f}")
print(f"{'n':>4} {'tip (static solve)':>20} {'error':>11} {'rate':>6}")
prev = None
for n in (2, 4, 8, 16, 32):
    tip = static_spar_tip(n); err = abs(tip - SPAR_TIP)
    rate = "" if prev is None else f"{np.log2(prev / err):6.2f}"
    print(f"{n:4d} {tip:20.10f} {err:11.3e} {rate:>6}")
    prev = err
    if n == 16:
        err16 = err
nums = ReportNumbers("02")
nums["spartipErrSixteen"] = sci_tex(err16)
nums["spartipRate"] = rate.strip()

t_r, tip_r = ramped_spar_tip(n=16, dt=0.02)
print(f"Slow ramp (n = 16, dt = 0.02): settled tip = {tip_r[-1]:.10f}, "
      f"error = {abs(tip_r[-1] - SPAR_TIP):.2e}")
nums["sparRampErr"] = sci_tex(abs(tip_r[-1] - SPAR_TIP))

t_s, ratio = step_load_response(n=16, steps_per_period=200, n_periods=5)
print(f"\n(b) Step load, uniform beam: max tip / static = {ratio.max():.4f} "
      f"(single-mode theory 2), min = {ratio.min():.4f} (theory 0)")
nums["stepMax"] = f"{ratio.max():.3f}"
nums["stepMin"] = f"{ratio.min():.3f}"
nums.save()
print("    The small excess over 2 comes from the higher modes (also excited by the step).")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].plot(t_r, tip_r, color="#1f77b4")
axes[0].axhline(SPAR_TIP, ls="--", color="k", lw=0.8, label=r"$5/6-\ln 2$")
axes[0].set_xlabel("t"); axes[0].set_ylabel("tip deflection")
axes[0].set_title("(a) slow ramp, Lecture 19 spar"); axes[0].legend()
T1 = 2 * np.pi / 1.8751040687**2
axes[1].plot(t_s / T1, ratio, color="#1f77b4")
axes[1].axhline(2, ls="--", color="k", lw=0.8); axes[1].axhline(1, ls=":", color="k", lw=0.8)
axes[1].set_xlabel(r"$t/T_1$"); axes[1].set_ylabel("tip / static tip")
axes[1].set_title("(b) suddenly applied load, no damping")
savefig(fig, "fig02_static_step")
