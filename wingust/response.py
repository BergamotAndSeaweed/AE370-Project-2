# response.py
# One gust run on a wing, and the quantities of Sec. 4: peak dynamic root
# moment, quasi-static root moment, dynamic factor, and the spanwise moment
# envelope.
#
# Spanwise bending moment by force summation (equilibrium of the part of the
# wing outboard of x):
#     M(x, t) = int_x^L [ c_a w_g(t) - m w_tt - c_a w_t ](s) (s - x) ds
# At x = 0 this is the same number as the root-reaction recovery in loads.py
# (v = s is a rigid rotation in the full FE space). EI(x) w''(x) is also
# returned for comparison; it converges only at O(dx^2).

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .fem import evaluate, gauss_points
from .gust import one_minus_cos
from .loads import acceleration, gust_root_moment, quasi_static_root_moment
from .march import trapezoid


def first_period(model_or_wing, n=32):
    """Undamped first bending period T1 [s] of a model (or of a Wing, at n elements)."""
    mod = model_or_wing.model(n, aero=False) if hasattr(model_or_wing, "model") else model_or_wing
    lam = eigh(mod.K.toarray(), mod.M.toarray(), eigvals_only=True, subset_by_index=[0, 0])[0]
    return 2 * np.pi / np.sqrt(lam)


@dataclass
class GustRun:
    H: float              # gust gradient [m]
    U_ds: float           # design gust velocity [m/s, TAS]
    T_g: float            # gust duration 2H/V [s]
    t: np.ndarray
    U: np.ndarray
    V: np.ndarray
    M_root: np.ndarray    # root bending moment history [N m]
    M_peak: float         # max over time of M_root
    t_peak: float
    M_qs: float           # quasi-static root moment at the peak gust velocity
    wg: callable

    @property
    def dynamic_factor(self):
        return self.M_peak / self.M_qs


def gust_run(wing, model, H, dt, T_after=None, method="reaction"):
    """March the wing through a 1 - cos gust of gradient H [m].

    The run lasts the gust plus T_after (default: 2 first-bending periods),
    long enough for the peak, which can come after the gust has passed.
    """
    U_ds = wing.U_ds(H)
    wg = one_minus_cos(H, wing.V, U_ds)
    if T_after is None:
        T_after = 2.0 / wing.f1_target / np.sqrt(wing.EI_scale)   # 2 T1 (EI scaling)
    U, V, t = trapezoid(model.M, model.C, model.K, model.F, wg, wg.duration + T_after, dt)
    M_root = gust_root_moment(model, U, V, t, wg, method=method)
    k = int(np.argmax(M_root))
    M_qs, _ = quasi_static_root_moment(model, U_ds)
    return GustRun(H, U_ds, wg.duration, t, U, V, M_root, M_root[k], t[k], float(M_qs), wg)


def moment_along_span(model, run, x_stations=None):
    """Bending moment history M(x_j, t) by force summation, at the nodes by default.

    Returns x_stations, M (n_t, n_x) dynamic, M_qs (n_x,) quasi-static, and
    EI w'' (n_t, n_x) from the curvature, for comparison."""
    if x_stations is None:
        x_stations = model.x
    xs = np.asarray(x_stations, dtype=float)
    tg, wq = gauss_points(6)
    sq = ((np.arange(model.n)[:, None] + tg[None, :]) * model.h).ravel()
    wq = np.tile(wq * model.h, model.n)

    wgt = np.array([run.wg(tk) for tk in run.t])
    A = acceleration(model, run.U, run.V, np.outer(wgt, model.F))
    acc = evaluate(model, A, sq)                       # (n_t, n_q)
    vel = evaluate(model, run.V, sq)
    ca, m = model.c(sq), model.m(sq)
    load = ca[None, :] * (wgt[:, None] - vel) - m[None, :] * acc   # net lift per span

    arm = np.clip(sq[:, None] - xs[None, :], 0.0, None) * wq[:, None]   # (n_q, n_x)
    M = load @ arm
    M_qs = (ca * run.U_ds) @ arm
    curv = model.EI(xs)[None, :] * evaluate(model, run.U, xs, derivative=2)
    return xs, M, M_qs, curv
