# 08_stiffness_sweep.py  (report Sec. 4.2, Person 4) -- Figure B, the explanation
# Scale EI by 0.25 to 4 (f1 = 1 to 4 Hz), repeat the gust sweep for each, and
# plot the dynamic factor (peak dynamic / quasi-static root moment) against the
# period ratio (2H/V)/T1. The time step scales with T1 (dt = T1/200, Sec. 3.3).
import _path  # noqa: F401

import numpy as np
from scipy.linalg import eig

from wingust.gust import FT
from wingust.march import first_order_matrix
from wingust.params import N_ELEM, with_changes
from wingust.plotting import FIG_DIR, plt, savefig
from wingust.report import ReportNumbers
from wingust.response import first_period, gust_run

RESULTS = FIG_DIR.parent / "results"
RESULTS.mkdir(exist_ok=True)

SCALES = [0.25, 0.5, 1.0, 2.0, 4.0]
H_ft = np.linspace(30, 350, 41)
rows, curves, summary = [], {}, {}
print(f"{'EI scale':>8} {'f1 [Hz]':>8} {'zeta1':>7} {'H* [ft]':>8} {'M*/MN m':>8} "
      f"{'max DF':>7} {'at ratio':>9}")
for s in SCALES:
    wing = with_changes(EI_scale=s)
    T1 = first_period(wing)
    mod = wing.model(N_ELEM)
    runs = [gust_run(wing, mod, H * FT, T1 / 200) for H in H_ft]
    Md = np.array([r.M_peak for r in runs]); Mq = np.array([r.M_qs for r in runs])
    ratio = np.array([r.T_g for r in runs]) / T1
    df = Md / Mq
    # first-mode damping ratio from the damped eigenvalue (modal estimate)
    lam = eig(first_order_matrix(mod.M, mod.C, mod.K), right=False)
    l1 = lam[np.argmin(np.abs(lam))]
    zeta = -l1.real / abs(l1)
    k = int(np.argmax(Md)); j = int(np.argmax(df))
    print(f"{s:8.2f} {1 / T1:8.3f} {zeta:7.3f} {H_ft[k]:8.0f} {Md[k] / 1e6:8.3f} "
          f"{df[j]:7.3f} {ratio[j]:9.2f}")
    curves[s] = (ratio, df, 1 / T1, zeta)
    summary[s] = dict(f1=1 / T1, zeta=zeta, Hstar=H_ft[k], Mstar=Md[k], DF=df[j], ratio=ratio[j],
                      ratio_one=ratio[np.argmax(df > 1)] if (df > 1).any() else np.nan)
    rows += [[s, 1 / T1, zeta, h, r, d] for h, r, d in zip(H_ft, ratio, df)]

nums = ReportNumbers("08")
lo, hi = summary[SCALES[0]], summary[SCALES[-1]]
nums["EIscaleMin"] = f"{SCALES[0]:g}"
nums["EIscaleMax"] = f"{SCALES[-1]:g}"
nums["fOneMin"] = f"{lo['f1']:.1f}"
nums["fOneMax"] = f"{hi['f1']:.1f}"
nums["zetaSoft"] = f"{lo['zeta']:.2f}"
nums["zetaStiff"] = f"{hi['zeta']:.2f}"
nums["DFsoft"] = f"{lo['DF']:.2f}"
nums["DFstiff"] = f"{hi['DF']:.2f}"
nums["HstarSoft"] = f"{lo['Hstar']:.0f}"
nums["HstarStiff"] = f"{hi['Hstar']:.0f}"
nums["MstarSoft"] = f"{lo['Mstar'] / 1e6:.2f}"
nums["MstarStiff"] = f"{hi['Mstar'] / 1e6:.2f}"
Ms = [v["Mstar"] / 1e6 for v in summary.values()]
nums["MstarMin"] = f"{min(Ms):.2f}"
nums["MstarMax"] = f"{max(Ms):.2f}"
r = [v["ratio"] for v in summary.values()]
nums["DFpeakRatioMin"] = f"{min(r):.1f}"
nums["DFpeakRatioMax"] = f"{max(r):.1f}"
r1 = [v["ratio_one"] for v in summary.values() if np.isfinite(v["ratio_one"])]
nums["DFoneRatioMin"] = f"{min(r1):.2f}"
nums["DFoneRatioMax"] = f"{max(r1):.2f}"
nums.save()

np.savetxt(RESULTS / "stiffness_sweep.csv", np.array(rows), delimiter=",", fmt="%.6g",
           header="EI_scale,f1_Hz,zeta1,H_ft,T_gust_over_T1,dynamic_factor", comments="")
print("saved results/stiffness_sweep.csv")

fig, ax = plt.subplots(figsize=(5.6, 3.8))
colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(SCALES)))
for (s, (ratio, df, f1, zeta)), c in zip(curves.items(), colors):
    ax.plot(ratio, df, "-", color=c, lw=1.6,
            label=fr"EI$\times${s:g}: $f_1$ = {f1:.1f} Hz, $\zeta_1$ = {zeta:.2f}")
ax.axhline(1, color="k", lw=0.8, ls=":")
ax.set_xscale("log")
ticks = [0.125, 0.25, 0.5, 1, 2, 4]
ax.set_xticks(ticks, [f"{v:g}" for v in ticks]); ax.minorticks_off()
ax.set_xlabel(r"gust duration / first bending period, $(2H/V)/T_1$")
ax.set_ylabel("dynamic factor  $M_{dyn}/M_{qs}$")
ax.legend(fontsize=7.5)
savefig(fig, "fig08_stiffness_sweep")
