# 03_modal_check.py  (report Sec. 3.2, Person 3)
# Uniform cantilever: exact omega_j = (beta_j L)^2 sqrt(EI/(m L^4)).
# Compares the FE eigenvalues (checks fem.py), and the period of a free
# vibration started in mode 1 (checks march.py too).
# Expected: eigenvalue error O(dx^4) for cubic Hermite (2(p+1-m) with p = 3, m = 2);
# period error (omega dt)^2/12 from the trapezoid phase error (Sec. 2.3).
import _path  # noqa: F401

import numpy as np

from wingust.checks import mode1_free_vibration_period, uniform_beam_frequencies
from wingust.plotting import plt, savefig
from wingust.report import ReportNumbers, sci_tex

ns = np.array([2, 4, 8, 16, 32])
errs = []
print(f"{'n':>4} {'omega_1':>12} {'omega_2':>12} {'omega_3':>12}   relative errors")
for n in ns:
    fe, ex = uniform_beam_frequencies(n, 3)
    e = np.abs(fe - ex) / ex
    errs.append(e)
    print(f"{n:4d} {fe[0]:12.7f} {fe[1]:12.7f} {fe[2]:12.7f}   " + "  ".join(f"{v:.2e}" for v in e))
print(f"exact {ex[0]:11.7f} {ex[1]:12.7f} {ex[2]:12.7f}")
errs = np.array(errs)
nums = ReportNumbers("03")
i16 = list(ns).index(16)
nums["modalErrOne"] = sci_tex(errs[i16, 0])
nums["modalErrTwo"] = sci_tex(errs[i16, 1])
nums["modalErrThree"] = sci_tex(errs[i16, 2])
nums["modalRate"] = f"{np.log2(errs[i16 - 1, 0] / errs[i16, 0]):.1f}"

for spp in (50, 100, 200, 400):
    Tm, Te = mode1_free_vibration_period(n=16, steps_per_period=spp)
    w_dt = 2 * np.pi / spp
    print(f"free vibration, {spp:3d} steps/period: period error {(Tm - Te) / Te:.3e} "
          f"(trapezoid phase theory (w dt)^2/12 = {w_dt**2 / 12:.3e})")
    if spp == 200:
        nums["periodErr"] = sci_tex((Tm - Te) / Te, 2)
        nums["periodErrTheory"] = sci_tex(w_dt**2 / 12, 2)
nums.save()

fig, ax = plt.subplots(figsize=(4.8, 3.6))
for j, mk in zip(range(3), "osd"):
    mask = errs[:, j] > 1e-13
    ax.loglog(ns[mask], errs[mask, j], mk + "-", label=fr"$\omega_{j + 1}$")
ax.loglog(ns[1:], 0.5 * errs[1, 0] * (ns[1:] / ns[1]) ** -4.0, "k--", lw=0.8, label=r"slope $-4$")
ax.set_xlabel("elements n"); ax.set_ylabel("relative frequency error")
ax.set_title("Uniform cantilever frequencies"); ax.legend()
savefig(fig, "fig03_modal")
