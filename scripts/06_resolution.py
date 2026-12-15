# 06_resolution.py  (report Sec. 3.3, Person 3)
# Choose n and dt on the real wing, at the shortest gust (H = 30 ft, hardest
# to resolve in time) and at the gust with the largest dynamic factor.
#   - refine n at a tiny dt, both root-moment recovery methods
#   - refine dt at the chosen n
#   - criterion: peak M_root changes by less than 0.5 %
#   - high-mode check: compare the whole M_root(t) at dt and dt/4
import _path  # noqa: F401

import numpy as np

from wingust.gust import FT
from wingust.params import BASELINE as WING
from wingust.plotting import plt, savefig
from wingust.params import DT as DT_PARAMS, N_ELEM as N_PARAMS
from wingust.report import ReportNumbers, sci_tex
from wingust.response import first_period, gust_run

TOL = 0.005
T1 = first_period(WING)
print(f"Baseline wing: T1 = {T1:.4f} s, V = {WING.V} m/s")
nums = ReportNumbers("06")
nums["Tone"] = f"{T1:.3f}"
nums["fOne"] = f"{1 / T1:.2f}"
nums["TgustMin"] = f"{2 * 30 * FT / WING.V:.3f}"
nums["TgustMax"] = f"{2 * 350 * FT / WING.V:.2f}"
nums["TgustMinRatio"] = f"{2 * 30 * FT / WING.V / T1:.2f}"
nums["TgustMaxRatio"] = f"{2 * 350 * FT / WING.V / T1:.2f}"

# gust with the largest dynamic factor (coarse search)
H_try = np.linspace(30, 350, 17) * FT
m16 = WING.model(16)
df = [gust_run(WING, m16, H, T1 / 200).dynamic_factor for H in H_try]
H_res = H_try[int(np.argmax(df))]
GUSTS = {"H = 30 ft": 30 * FT, f"H = {H_res / FT:.0f} ft (max factor)": H_res}
nums["Hres"] = f"{H_res / FT:.0f}"
for name, H in GUSTS.items():
    print(f"  {name}: gust duration 2H/V = {2 * H / WING.V:.4f} s = {2 * H / WING.V / T1:.2f} T1")

# ---- space -----------------------------------------------------------------
ns = [2, 4, 8, 16, 32, 64]
DT_FINE = T1 / 1000
space = {}
print(f"\nSpace refinement (dt = T1/1000 = {DT_FINE:.1e} s): peak M_root [N m], change from previous n")
for name, H in GUSTS.items():
    print(f"  {name}")
    rows = []
    for n in ns:
        mod = WING.model(n)
        pr = gust_run(WING, mod, H, DT_FINE, method="reaction").M_peak
        pc = gust_run(WING, mod, H, DT_FINE, method="curvature").M_peak
        rows.append((pr, pc))
    rows = np.array(rows)
    space[name] = rows
    for i, n in enumerate(ns):
        ch = ["" if i == 0 else f"{abs(rows[i, j] / rows[i - 1, j] - 1):.1e}" for j in (0, 1)]
        print(f"    n = {n:3d}: reaction {rows[i, 0]:.6e} ({ch[0]:>7})   "
              f"curvature {rows[i, 1]:.6e} ({ch[1]:>7})")


def first_converged(vals, xs):
    rel = np.abs(np.diff(vals) / vals[:-1])
    for i, r in enumerate(rel):
        if r < TOL and np.all(rel[i:] < TOL):
            return xs[i]          # the coarser of the first pair that agrees
    return xs[-1]


n_reac = max(first_converged(r[:, 0], ns) for r in space.values())
n_curv = max(first_converged(r[:, 1], ns) for r in space.values())
print(f"  converged to {TOL:.1%}: reaction at n = {n_reac}, curvature at n = {n_curv}")
nums["nReac"] = str(n_reac)
nums["nCurv"] = str(n_curv)
# peak change from n = 16 to n = 32 at the short gust, both recoveries
short = space["H = 30 ft"]
nums["spaceChangeReac"] = sci_tex(abs(short[4, 0] / short[3, 0] - 1))
nums["spaceChangeCurv"] = sci_tex(abs(short[4, 1] / short[3, 1] - 1))
N_CHOSEN = max(16, n_reac)   # 16 keeps the spanwise envelope (09) resolved too
print(f"  chosen n = {N_CHOSEN} (reaction recovery; n = 16 floor for the spanwise envelope)")

# ---- time ------------------------------------------------------------------
fracs = [25, 50, 100, 200, 400, 800]
mod = WING.model(N_CHOSEN)
time = {}
print(f"\nTime refinement (n = {N_CHOSEN}): dt = T1/k")
for name, H in GUSTS.items():
    peaks = np.array([gust_run(WING, mod, H, T1 / k).M_peak for k in fracs])
    time[name] = peaks
    print(f"  {name}")
    for i, k in enumerate(fracs):
        ch = "" if i == 0 else f"{abs(peaks[i] / peaks[i - 1] - 1):.1e}"
        print(f"    dt = T1/{k:<4d} = {T1 / k:.2e} s: peak {peaks[i]:.6e} ({ch:>7})")
k_chosen = max(first_converged(p, fracs) for p in time.values())
nums["kPeak"] = str(k_chosen)
DT_CHOSEN = T1 / k_chosen
Tg_min = 2 * 30 * FT / WING.V
print(f"  chosen dt = T1/{k_chosen} = {DT_CHOSEN:.2e} s "
      f"(= {DT_CHOSEN / Tg_min:.3f} of the shortest gust duration {Tg_min:.3f} s)")

# ---- high modes: dt vs dt/4 -------------------------------------------------
# If the stiff, undamped (|R| -> 1) high modes rang, the whole history would
# change when dt shrinks. Halve dt until it changes by < 1 % everywhere.
print("\nHigh-mode check (Sec. 2.2): whole M_root(t) at dt vs dt/4")


def history_change(H, dt):
    a = gust_run(WING, mod, H, dt)
    b = gust_run(WING, mod, H, dt / 4)
    diff = np.abs(a.M_root - np.interp(a.t, b.t, b.M_root)).max() / np.abs(b.M_root).max()
    return diff, abs(a.M_peak / b.M_peak - 1)


hist = {}
while True:
    worst = 0.0
    for name, H in GUSTS.items():
        diff, pk = history_change(H, DT_CHOSEN)
        worst = max(worst, diff)
        hist[(k_chosen, name)] = diff
        print(f"  dt = T1/{k_chosen}, {name}: max |difference| / max|M_root| = {diff:.2e}, "
              f"peak change {pk:.2e}")
    if worst < 2 * TOL or k_chosen >= 1600:
        break
    k_chosen *= 2
    DT_CHOSEN = T1 / k_chosen
    print(f"  -> history changes by more than {2 * TOL:.0%}; halving dt")

print(f"\nAll results use n = {N_CHOSEN} elements and dt = T1/{k_chosen} = {DT_CHOSEN:.4g} s.")
print("(These are set as N_ELEM and DT in wingust/params.py.)")
if N_CHOSEN != N_PARAMS or abs(DT_CHOSEN / DT_PARAMS - 1) > 0.01:
    print(f"WARNING: params.py has N_ELEM = {N_PARAMS}, DT = {DT_PARAMS}; "
          f"update them to n = {N_CHOSEN}, dt = {DT_CHOSEN:.4g} and rerun run_all.py")
k_peak = int(nums["kPeak"])
nums["histChangePeakK"] = f"{100 * hist[(k_peak, 'H = 30 ft')]:.2f}"
nums["histChangeFinal"] = f"{100 * hist[(k_chosen, 'H = 30 ft')]:.2f}"
nums["histChangeFactor"] = f"{hist[(k_peak, 'H = 30 ft')] / hist[(k_chosen, 'H = 30 ft')]:.1f}"
nums["nChosen"] = str(N_CHOSEN)
nums["kChosen"] = str(k_chosen)
nums["dtChosen"] = f"{DT_CHOSEN:.4g}"
nums["dtOverTgustMin"] = f"{DT_CHOSEN / Tg_min:.3f}"
nums["stepsPerShortGust"] = f"{Tg_min / DT_CHOSEN:.0f}"
nums.save()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for (name, rows), c in zip(space.items(), ("#1f77b4", "#d62728")):
    for j, ls, lab in ((0, "o-", "reaction"), (1, "s--", "curvature")):
        rel = np.abs(np.diff(rows[:, j]) / rows[:-1, j])
        axes[0].loglog(ns[1:], rel, ls, color=c, label=f"{name}, {lab}", ms=4)
for (name, peaks), c in zip(time.items(), ("#1f77b4", "#d62728")):
    rel = np.abs(np.diff(peaks) / peaks[:-1])
    axes[1].loglog([T1 / k for k in fracs[1:]], rel, "o-", color=c, label=name, ms=4)
for ax in axes:
    ax.axhline(TOL, color="k", ls=":", lw=0.8)
axes[0].set_xlabel("elements n"); axes[0].set_ylabel("relative change of peak $M_{root}$")
axes[0].set_xticks(ns[1:], [str(n) for n in ns[1:]]); axes[0].minorticks_off()
axes[1].set_xlabel(r"$\Delta t$ [s]")
axes[0].set_title(r"Space ($\Delta t = T_1/1000$)"); axes[1].set_title(f"Time (n = {N_CHOSEN})")
axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
savefig(fig, "fig06_resolution")
