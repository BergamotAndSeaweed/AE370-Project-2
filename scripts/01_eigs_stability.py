# 01_eigs_stability.py  (report Sec. 2.2, Person 2)
# Eigenvalues of the semi-discrete wing and what they mean for the time step.
#   - undamped: lambda = +/- i omega_j, omega_j^2 from K phi = omega^2 M phi
#   - omega_max grows like n^2, so the stiffness ratio omega_max/omega_1 ~ n^2
#   - RK4 needs dt <= 2 sqrt(2)/omega_max on the imaginary axis
#   - trapezoid is stable for every dt (closed left half-plane)
# Figure: both stability regions with dt*lambda of the damped wing.
import _path  # noqa: F401

import numpy as np
from scipy.linalg import eig, eigh

from wingust.march import first_order_matrix
from wingust.params import BASELINE as WING, DT, N_ELEM
from wingust.plotting import plt, savefig
from wingust.report import ReportNumbers, sci_tex

RK4_IMAG_LIMIT = 2 * np.sqrt(2)
N_CHOSEN = N_ELEM      # chosen in 06_resolution.py (Sec. 3.3)
DT_CHOSEN = DT

print(f"Baseline wing: L = {WING.L} m, EI(0) = {WING.EI_root:.4e} N m^2, "
      f"rho = {WING.rho:.4f} kg/m^3, c_a(0) = {WING.c_a(0):.1f} N s/m^2")
nums = ReportNumbers("01")
print(f"{'n':>4} {'omega_1':>10} {'omega_max':>12} {'ratio':>10} {'ratio/n^2':>10} {'RK4 dt_max':>12}")
for n in (8, 16, 32, 64):
    mod = WING.model(n, aero=False)
    lam = eigh(mod.K.toarray(), mod.M.toarray(), eigvals_only=True)
    w1, wmax = np.sqrt(lam[0]), np.sqrt(lam[-1])
    print(f"{n:4d} {w1:10.4f} {wmax:12.4e} {wmax / w1:10.1f} {wmax / w1 / n**2:10.3f} "
          f"{RK4_IMAG_LIMIT / wmax:12.3e}")
    if n == N_CHOSEN:
        nums["omegaOne"] = f"{w1:.2f}"
        nums["omegaMax"] = sci_tex(wmax, 2)
        nums["stiffRatio"] = f"{wmax / w1:,.0f}".replace(",", "{,}")
    if n == 64:
        nums["stiffRatioSixtyFour"] = f"{wmax / w1:,.0f}".replace(",", "{,}")

# damped eigenvalues of A at the chosen n
mod = WING.model(N_CHOSEN, aero=True)
lam = eig(first_order_matrix(mod.M, mod.C, mod.K), right=False)
lam = lam[np.argsort(np.abs(lam))]
w1 = np.abs(lam[0]); T1 = 2 * np.pi / np.sqrt(eigh(WING.model(N_CHOSEN, aero=False).K.toarray(),
                                                    WING.model(N_CHOSEN, aero=False).M.toarray(),
                                                    eigvals_only=True)[0])
print(f"\nn = {N_CHOSEN}, with aerodynamic damping:")
for j in range(0, 6, 2):
    lj = lam[j]
    print(f"  mode {j // 2 + 1}: lambda = {lj.real:9.3f} {lj.imag:+10.3f} i, "
          f"zeta = {-lj.real / abs(lj):.3f}")
print(f"  max Re(lambda) = {lam.real.max():.3e}  (all in the left half-plane)")
dt_rk4 = RK4_IMAG_LIMIT / np.abs(lam).max()
nums["EIroot"] = f"{WING.EI_root / 1e6:.1f}"
nums["zetaOneDamped"] = f"{-lam[0].real / abs(lam[0]):.2f}"
nums["fTwoDamped"] = f"{abs(lam[2].imag) / (2 * np.pi):.1f}"
nums["fThreeDamped"] = f"{abs(lam[4].imag) / (2 * np.pi):.1f}"
nums["zetaTwoDamped"] = f"{-lam[2].real / abs(lam[2]):.3f}"
nums["zetaThreeDamped"] = f"{-lam[4].real / abs(lam[4]):.3f}"
nums["maxRealLambda"] = f"{lam.real.max():.2f}"
nums["dtRKfour"] = f"{dt_rk4 * 1e6:.0f}"          # microseconds
nums["dtRatioRKfour"] = f"{DT_CHOSEN / dt_rk4:.0f}"
nums["dtTimesOmegaMax"] = f"{DT_CHOSEN * np.abs(lam).max():.0f}"
nums.save()
print(f"  RK4 needs dt <= ~{dt_rk4:.2e} s; chosen trapezoid dt = {DT_CHOSEN} s "
      f"(= T1/{T1 / DT_CHOSEN:.0f}), ratio {DT_CHOSEN / dt_rk4:.0f}x")

# figure: stability regions and dt*lambda
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
xr = np.linspace(-4, 1, 600); yr = np.linspace(-4, 4, 800)
Xr, Yr = np.meshgrid(xr, yr); Z = Xr + 1j * Yr
R_rk4 = np.abs(1 + Z + Z**2 / 2 + Z**3 / 6 + Z**4 / 24)
for ax, dt, title in ((axes[0], dt_rk4, f"RK4, dt = {dt_rk4:.1e} s"),
                      (axes[1], DT_CHOSEN, f"Trapezoid, dt = {DT_CHOSEN} s")):
    if ax is axes[0]:
        ax.contourf(Xr, Yr, R_rk4, levels=[0, 1], colors=["#cfe3f3"])
        ax.contour(Xr, Yr, R_rk4, levels=[1], colors="k", linewidths=0.8)
        ax.set_xlim(-4, 1); ax.set_ylim(-4, 4)
    else:
        ax.axvspan(-1e9, 0, color="#cfe3f3", zorder=0)
        z = dt * lam
        ymax = 1.1 * abs(z.imag).max()
        ax.set_xlim(-0.6 * ymax, 0.3 * ymax); ax.set_ylim(-ymax, ymax)
    z = dt * lam
    ax.plot(z.real, z.imag, "o", ms=3, color="#c0392b")
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(r"Re($\Delta t\,\lambda$)"); ax.set_ylabel(r"Im($\Delta t\,\lambda$)")
    ax.set_title(title)
fig.suptitle(f"Wing, n = {N_CHOSEN}: stable step of RK4 vs trapezoid "
             f"({DT_CHOSEN / dt_rk4:.0f}x larger)")
savefig(fig, "fig01_stability")
