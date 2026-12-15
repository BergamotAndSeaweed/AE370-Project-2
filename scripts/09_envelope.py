# 09_envelope.py  (report Sec. 4.3, Person 4) -- Figure C, where along the span
# At the critical gust H* (from 07), the maximum over time of the bending moment
# at every station, dynamic vs quasi-static. Moments come from force summation
# (equilibrium outboard of x, wingust/response.py); EI w'' is printed as a check.
import _path  # noqa: F401

import numpy as np

from wingust.gust import FT
from wingust.params import BASELINE as WING, DT, N_ELEM
from wingust.plotting import FIG_DIR, plt, savefig
from wingust.report import ReportNumbers, sci_tex
from wingust.response import gust_run, moment_along_span

sweep = np.loadtxt(FIG_DIR.parent / "results" / "gust_sweep.csv", delimiter=",", skiprows=1)
H_star = sweep[np.argmax(sweep[:, 4]), 0]
mod = WING.model(N_ELEM)
xs = np.linspace(0, WING.L, 4 * N_ELEM + 1)[:-1]     # stations (tip moment is 0)

out = {}
nums = ReportNumbers("09")
words = {0.0: "Root", 0.25: "Quarter", 0.5: "Mid", 0.75: "ThreeQuarter"}
for label, H in ((f"H* = {H_star:.0f} ft", H_star), ("H = 30 ft", 30.0)):
    run = gust_run(WING, mod, H * FT, DT)
    x, M, Mqs, curv = moment_along_span(mod, run, xs)
    env = M.max(axis=0)
    out[label] = (env, Mqs)
    nodes = np.isin(np.round(x / mod.h, 9), np.arange(mod.n))
    gap = np.abs(curv[:, nodes] - M[:, nodes]).max() / M.max()
    if H == H_star:
        nums["envGap"] = sci_tex(gap)
        ratio = env / Mqs
        nums["envDFmax"] = f"{ratio.max():.2f}"
        nums["envDFmaxAt"] = f"{xs[np.argmax(ratio)] / WING.L:.2f}"
    else:
        cross = xs[np.argmax(env / Mqs > 1)] / WING.L
        nums["envShortCross"] = f"{cross:.2f}"
    print(f"{label}: root envelope {env[0] / 1e6:.3f} MN m (root-reaction peak "
          f"{run.M_peak / 1e6:.3f}); max |EI w'' - force summation| at nodes = {gap:.1e} of max")
    for frac in (0.0, 0.25, 0.5, 0.75):
        i = int(round(frac * (len(x))))
        tag = "Star" if H == H_star else "Short"
        nums[f"envDF{words[frac]}{tag}"] = f"{env[i] / Mqs[i]:.2f}"
        print(f"   x/L = {frac:4.2f}: dynamic {env[i] / 1e3:9.1f} kN m, quasi-static "
              f"{Mqs[i] / 1e3:9.1f} kN m, factor {env[i] / Mqs[i]:.3f}")

nums.save()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for (label, (env, Mqs)), c in zip(out.items(), ("#c0392b", "#1f77b4")):
    axes[0].plot(xs / WING.L, env / 1e6, "-", color=c, lw=1.6, label=f"dynamic, {label}")
    axes[0].plot(xs / WING.L, Mqs / 1e6, "--", color=c, lw=1.2, label=f"quasi-static, {label}")
    axes[1].plot(xs / WING.L, env / Mqs, "-", color=c, lw=1.6, label=label)
axes[0].set_xlabel("x / L"); axes[0].set_ylabel("max bending moment [MN m]")
axes[0].legend(fontsize=7.5)
axes[1].axhline(1, color="k", ls=":", lw=0.8)
axes[1].set_xlabel("x / L"); axes[1].set_ylabel("dynamic / quasi-static")
axes[1].legend(fontsize=8)
savefig(fig, "fig09_envelope")
