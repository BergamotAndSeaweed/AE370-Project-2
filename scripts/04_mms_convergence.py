# 04_mms_convergence.py  (report Sec. 3.1, Person 3)
# Manufactured solution w_m = (x/L)^2 (6 - 4x/L + x^2/L^2) sin(Omega t) on a beam
# with EI, m, c_a all varying in x (forcing derived with sympy, wingust/checks.py).
#   Space: tiny dt, n = 4..32   -> expect slope 4 in w, 2 in M_root (curvature)
#   Time : n = 64, dt halved    -> expect slope 2
import _path  # noqa: F401

import numpy as np

from wingust.checks import mms_problem, mms_run
from wingust.plotting import plt, savefig
from wingust.report import ReportNumbers

prob = mms_problem()
keys = ("w_L2", "M_curv", "M_reac")
labels = {"w_L2": r"$w$, $L^2$", "M_curv": r"$M_{root}$ from $EI\,w''$",
          "M_reac": r"$M_{root}$ from root reaction"}


def table(name, xs, rows):
    print(f"\n{name}")
    print(f"{'':>10}" + "".join(f"{k:>12}{'rate':>7}" for k in keys))
    for i, (x, r) in enumerate(zip(xs, rows)):
        line = f"{x:10.4g}"
        for k in keys:
            rate = "" if i == 0 else f"{np.log2(rows[i - 1][k] / r[k]):7.2f}"
            line += f"{r[k]:12.3e}{rate:>7}"
        print(line)


ns = [4, 8, 16, 32]
DT_SPACE = 1e-5
space = [mms_run(n, DT_SPACE, prob=prob) for n in ns]
table(f"Space (dt = {DT_SPACE}), relative errors at t = 1", ns, space)

dts = [0.1, 0.05, 0.025, 0.0125, 0.00625]
N_TIME = 64
time = [mms_run(N_TIME, dt, prob=prob) for dt in dts]
table(f"Time (n = {N_TIME}), relative errors at t = 1", dts, time)

def rates(rows, k):
    return [np.log2(rows[i - 1][k] / rows[i][k]) for i in range(1, len(rows))]


def span(rs):
    return f"{min(rs):.2f}" if f"{min(rs):.2f}" == f"{max(rs):.2f}" else f"{min(rs):.2f}--{max(rs):.2f}"


nums = ReportNumbers("04")
nums["mmsSpaceW"] = span(rates(space, "w_L2"))
nums["mmsSpaceCurv"] = span(rates(space, "M_curv"))
nums["mmsSpaceReac"] = span(rates(space, "M_reac"))
nums["mmsTimeW"] = span(rates(time, "w_L2"))
nums["mmsTimeCurv"] = span(rates(time, "M_curv"))
nums["mmsTimeReac"] = span(rates(time, "M_reac"))
nums.save()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for k, mk in zip(keys, "osd"):
    axes[0].loglog(ns, [r[k] for r in space], mk + "-", label=labels[k])
    axes[1].loglog(dts, [r[k] for r in time], mk + "-", label=labels[k])
ns_a = np.array(ns, float)
axes[0].loglog(ns_a, 2 * space[0]["w_L2"] * (ns_a / ns_a[0]) ** -4, "k--", lw=0.8, label="slope $-4$")
axes[0].loglog(ns_a, 2 * space[0]["M_curv"] * (ns_a / ns_a[0]) ** -2, "k:", lw=0.8, label="slope $-2$")
dts_a = np.array(dts)
axes[1].loglog(dts_a, 0.5 * time[0]["w_L2"] * (dts_a / dts_a[0]) ** 2, "k--", lw=0.8, label="slope 2")
axes[0].set_xlabel("elements n"); axes[1].set_xlabel(r"$\Delta t$")
for ax in axes:
    ax.set_ylabel("relative error at t = 1")
axes[0].set_title(rf"Space ($\Delta t$ = {DT_SPACE:g})"); axes[1].set_title(f"Time (n = {N_TIME})")
axes[0].set_xticks(ns, [str(n) for n in ns]); axes[0].minorticks_off()
axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
savefig(fig, "fig04_mms_convergence")
