# 07_gust_sweep.py  (report Sec. 4.1, Person 4) -- Figure A, the headline
# Peak incremental root bending moment vs gust gradient H (30-350 ft) for the
# baseline wing: dynamic (flexible) vs quasi-static. Marks the critical gust H*.
import _path  # noqa: F401

import numpy as np

from wingust.gust import FT
from wingust.params import BASELINE as WING, DT, N_ELEM
from wingust.plotting import FIG_DIR, plt, savefig
from wingust.report import ReportNumbers
from wingust.response import first_period, gust_run

RESULTS = FIG_DIR.parent / "results"
RESULTS.mkdir(exist_ok=True)

T1 = first_period(WING)
mod = WING.model(N_ELEM)
H_ft = np.linspace(30, 350, 41)
runs = [gust_run(WING, mod, H * FT, DT) for H in H_ft]
M_dyn = np.array([r.M_peak for r in runs])
M_qs = np.array([r.M_qs for r in runs])
t_pk = np.array([r.t_peak for r in runs])
T_g = np.array([r.T_g for r in runs])
U_ds = np.array([r.U_ds for r in runs])

k = int(np.argmax(M_dyn))
k_df = int(np.argmax(M_dyn / M_qs))
print(f"n = {N_ELEM}, dt = {DT} s, T1 = {T1:.3f} s, V = {WING.V} m/s")
print(f"Critical gust H* = {H_ft[k]:.0f} ft: peak dynamic M_root = {M_dyn[k] / 1e6:.3f} MN m, "
      f"quasi-static at H* = {M_qs[k] / 1e6:.3f} MN m, factor {M_dyn[k] / M_qs[k]:.3f}")
print(f"   gust duration 2H*/V = {T_g[k]:.3f} s = {T_g[k] / T1:.2f} T1; peak at t = {t_pk[k]:.3f} s "
      f"({'during' if t_pk[k] <= T_g[k] else 'after'} the gust)")
print(f"Largest quasi-static M_root (H = 350 ft): {M_qs[-1] / 1e6:.3f} MN m; "
      f"dynamic exceeds it by {M_dyn[k] / M_qs.max() - 1:+.1%}")
print(f"Largest dynamic factor {M_dyn[k_df] / M_qs[k_df]:.3f} at H = {H_ft[k_df]:.0f} ft "
      f"(2H/V = {T_g[k_df] / T1:.2f} T1)")
print(f"Dynamic factor > 1 for H >= {H_ft[np.argmax(M_dyn > M_qs)]:.0f} ft")

k_qs = int(np.argmax(M_qs))
k_one = int(np.argmax(M_dyn > M_qs))
nums = ReportNumbers("07")
nums["nGusts"] = str(len(H_ft))
nums["Hstar"] = f"{H_ft[k]:.0f}"
nums["Mstar"] = f"{M_dyn[k] / 1e6:.2f}"
nums["MqsAtHstar"] = f"{M_qs[k] / 1e6:.2f}"
nums["DFstar"] = f"{M_dyn[k] / M_qs[k]:.2f}"
nums["TgStar"] = f"{T_g[k]:.2f}"
nums["TgStarRatio"] = f"{T_g[k] / T1:.2f}"
nums["tPeakStar"] = f"{t_pk[k]:.2f}"
nums["peakDuringGust"] = "during" if t_pk[k] <= T_g[k] else "after"
nums["UdsStar"] = f"{U_ds[k]:.1f}"
nums["UdsMin"] = f"{U_ds[0]:.1f}"
nums["UdsMax"] = f"{U_ds[-1]:.1f}"
nums["MqsMax"] = f"{M_qs[k_qs] / 1e6:.2f}"
nums["HqsMax"] = f"{H_ft[k_qs]:.0f}"
nums["MstarOverQsMax"] = f"{100 * (M_dyn[k] / M_qs[k_qs] - 1):.1f}"
nums["DFmax"] = f"{M_dyn[k_df] / M_qs[k_df]:.2f}"
nums["HDFmax"] = f"{H_ft[k_df]:.0f}"
nums["DFmaxRatio"] = f"{T_g[k_df] / T1:.2f}"
nums["HDFone"] = f"{H_ft[k_one]:.0f}"
nums["HDFoneRatio"] = f"{T_g[k_one] / T1:.2f}"
nums["DFshort"] = f"{M_dyn[0] / M_qs[0]:.2f}"
nums["Mshort"] = f"{M_dyn[0] / 1e6:.2f}"
nums["MqsShort"] = f"{M_qs[0] / 1e6:.2f}"
nums["DFlong"] = f"{M_dyn[-1] / M_qs[-1]:.2f}"
nums.save()

np.savetxt(RESULTS / "gust_sweep.csv",
           np.column_stack([H_ft, T_g, T_g / T1, U_ds, M_dyn, M_qs, M_dyn / M_qs, t_pk]),
           delimiter=",", fmt="%.6g",
           header="H_ft,T_gust_s,T_gust_over_T1,U_ds_mps,M_dyn_Nm,M_qs_Nm,dynamic_factor,t_peak_s",
           comments="")
print("saved results/gust_sweep.csv")

fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.plot(H_ft, M_dyn / 1e6, "-", color="#c0392b", lw=1.8, label="dynamic (flexible wing)")
ax.plot(H_ft, M_qs / 1e6, "--", color="#2c3e50", lw=1.4, label="quasi-static")
ax.plot(H_ft[k], M_dyn[k] / 1e6, "o", color="#c0392b")
ax.annotate(f"H* = {H_ft[k]:.0f} ft\n{M_dyn[k] / 1e6:.2f} MN m",
            (H_ft[k], M_dyn[k] / 1e6), textcoords="offset points", xytext=(-30, -38), fontsize=9)
ax.set_xlabel("gust gradient H [ft]"); ax.set_ylabel("peak incremental root moment [MN m]")
ax.set_xlim(30, 350); ax.legend(loc="lower right")
sec = ax.secondary_xaxis("top", functions=(lambda h: 2 * h * FT / WING.V / T1,
                                           lambda r: r * WING.V * T1 / (2 * FT)))
sec.set_xlabel(r"gust duration / first bending period, $(2H/V)/T_1$")
savefig(fig, "fig07_gust_sweep")
