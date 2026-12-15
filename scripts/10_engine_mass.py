# 10_engine_mass.py  (report Sec. 4.4, Person 4) -- the extension
# The baseline wing leaves out the engine. Here the engine (with nacelle and
# pylon) is a point mass m_e on the beam at x = x_e, keeping the baseline EI(x)
# (so f1 now follows from the added mass instead of being fixed at 3.2 Hz).
#
#   - mass matrix: M_full += m_e N(x_e) N(x_e)^T, with N the Hermite functions
#     at x_e (translation only; the engine's rotary inertia and its own gust lift
#     are left out). The root reaction (loads.py) uses M_full, so it includes the
#     engine's inertia force.
#   - the quasi-static moment is unchanged: the gust loads only the wing, and the
#     incremental 1 g weight is zero.
#
# (a) A320 engine position, full gust sweep vs the clean wing (Figure D, left)
# (b) engine moved along the span: f1, H* and peak root moment (Figure D, right)
import _path  # noqa: F401

import numpy as np
from scipy.linalg import eigh

from wingust.fem import add_point_mass
from wingust.gust import FT
from wingust.params import BASELINE as WING, DT, N_ELEM
from wingust.plotting import plt, savefig
from wingust.report import ReportNumbers
from wingust.response import gust_run

# A320 CFM56-5B installation, ~3,400 kg with nacelle and pylon, about 3.8 m
# outboard of the side of body (params.py header; Airbus AC 2-2-0 engine position).
M_ENGINE = 3400.0
X_ENGINE = 3.8


def f1_of(model):
    lam = eigh(model.K.toarray(), model.M.toarray(), eigvals_only=True, subset_by_index=[0, 0])[0]
    return np.sqrt(lam) / (2 * np.pi)


def sweep(model, H_ft):
    T1 = 1 / f1_of(model)
    runs = [gust_run(WING, model, H * FT, min(DT, T1 / 200), T_after=2 * T1) for H in H_ft]
    Md = np.array([r.M_peak for r in runs]); Mq = np.array([r.M_qs for r in runs])
    return Md, Mq


H_ft = np.linspace(30, 350, 41)
clean = WING.model(N_ELEM)
f1_clean = f1_of(clean)
Md0, Mq = sweep(clean, H_ft)
k0 = int(np.argmax(Md0))

# (a) A320 engine position
eng = add_point_mass(clean, M_ENGINE, X_ENGINE)
f1_eng = f1_of(eng)
Md1, _ = sweep(eng, H_ft)
k1 = int(np.argmax(Md1))
print(f"clean wing: f1 = {f1_clean:.3f} Hz, H* = {H_ft[k0]:.0f} ft, M* = {Md0[k0] / 1e6:.3f} MN m, "
      f"D = {Md0[k0] / Mq[k0]:.3f}")
print(f"engine {M_ENGINE:.0f} kg at x = {X_ENGINE} m (x/L = {X_ENGINE / WING.L:.2f}): f1 = {f1_eng:.3f} Hz, "
      f"H* = {H_ft[k1]:.0f} ft, M* = {Md1[k1] / 1e6:.3f} MN m, D = {Md1[k1] / Mq[k1]:.3f}, "
      f"change {Md1[k1] / Md0[k0] - 1:+.1%}")

# (b) engine position along the span
fracs = np.linspace(0.0, 0.8, 9)
rows = []
for fr in fracs:
    m = add_point_mass(clean, M_ENGINE, fr * WING.L)
    Md, _ = sweep(m, H_ft)
    k = int(np.argmax(Md))
    rows.append((fr, f1_of(m), H_ft[k], Md[k], Md[k] / Mq[k]))
    print(f"  x_e/L = {fr:4.2f}: f1 = {rows[-1][1]:.3f} Hz, H* = {H_ft[k]:5.0f} ft, "
          f"M* = {Md[k] / 1e6:.3f} MN m ({Md[k] / Md0[k0] - 1:+.1%}), D = {Md[k] / Mq[k]:.3f}")
rows = np.array(rows)

nums = ReportNumbers("10")
nums["engMass"] = f"{M_ENGINE:,.0f}".replace(",", "{,}")
nums["engX"] = f"{X_ENGINE:g}"
nums["engXoverL"] = f"{X_ENGINE / WING.L:.2f}"
nums["engFone"] = f"{f1_eng:.2f}"
nums["engFoneChange"] = f"{100 * (1 - f1_eng / f1_clean):.1f}"
nums["engHstar"] = f"{H_ft[k1]:.0f}"
nums["engMstar"] = f"{Md1[k1] / 1e6:.2f}"
nums["engDstar"] = f"{Md1[k1] / Mq[k1]:.2f}"
nums["engMstarChange"] = f"{100 * (Md1[k1] / Md0[k0] - 1):+.1f}".replace("-", "$-$")
nums["engMstarChangeAbs"] = f"{abs(100 * (Md1[k1] / Md0[k0] - 1)):.1f}"
nums["engFoneTip"] = f"{rows[-1, 1]:.2f}"
nums["engXTipFrac"] = f"{fracs[-1]:.1f}"
nums["engDTip"] = f"{rows[-1, 4]:.2f}"
mid = int(np.argmin(abs(fracs - 0.5)))
nums["engMstarMidChange"] = f"{100 * (rows[mid, 3] / Md0[k0] - 1):+.1f}"
nums["engFoneMid"] = f"{rows[mid, 1]:.2f}"
nums["engHstarMid"] = f"{rows[mid, 2]:.0f}"
nums["engHstarTip"] = f"{rows[-1, 2]:.0f}"
nums["engMstarTipChange"] = f"{100 * (rows[-1, 3] / Md0[k0] - 1):+.1f}".replace("-", "$-$")
nums.save()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
ax = axes[0]
ax.plot(H_ft, Md0 / 1e6, "-", color="#c0392b", lw=1.6, label="clean wing")
ax.plot(H_ft, Md1 / 1e6, "-", color="#1f77b4", lw=1.6,
        label=f"engine at x = {X_ENGINE} m ({M_ENGINE / 1e3:.1f} t)")
ax.plot(H_ft, Mq / 1e6, "--", color="#2c3e50", lw=1.2, label="quasi-static")
ax.plot(H_ft[k0], Md0[k0] / 1e6, "o", color="#c0392b"); ax.plot(H_ft[k1], Md1[k1] / 1e6, "o", color="#1f77b4")
ax.set_xlabel("gust gradient H [ft]"); ax.set_ylabel("peak incremental root moment [MN m]")
ax.set_xlim(30, 350); ax.legend(fontsize=8, loc="lower right")
ax.set_title("(a) A320 engine position")
ax = axes[1]
ax.plot(rows[:, 0], 100 * (rows[:, 3] / Md0[k0] - 1), "o-", color="#1f77b4", ms=4)
ax.axhline(0, color="k", lw=0.8, ls=":")
ax.axvline(X_ENGINE / WING.L, color="0.5", lw=0.8, ls="--")
ax.set_xlabel(r"engine position $x_e/L$"); ax.set_ylabel(r"change in critical $M_{peak}$ [%]")
ax2 = ax.twinx(); ax2.grid(False)
ax2.plot(rows[:, 0], rows[:, 1], "s--", color="#7f7f7f", ms=3, lw=1)
ax2.set_ylabel(r"$f_1$ [Hz]", color="#7f7f7f")
ax.set_title("(b) engine moved along the span")
savefig(fig, "fig10_engine")
