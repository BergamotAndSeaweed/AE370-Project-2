# checks.py
# The verification checks of report Sec. 3, as functions.
# scripts/02-05 run them at full resolution and make the figures;
# tests/ run them at small sizes on every push (CI).

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import spsolve

from .fem import assemble, evaluate, gauss_points
from .loads import (THETA0, acceleration, root_moment_curvature,
                    root_moment_reaction)
from .march import energy, trapezoid

# ---------------------------------------------------------------------------
# 3.1 Manufactured solution
#   w_m(x, t) = X(x) sin(Omega t),  X = (x/L)^2 (6 - 4 x/L + (x/L)^2)
#   X'' (L) = X'''(L) = 0, so all four BCs hold for any EI(x).
#   Forcing q = m w_tt + c w_t + (EI w'')'' is derived with sympy from the
#   STRONG form, independently of the weak form used by the FE code.
# ---------------------------------------------------------------------------

MMS_L = 1.0
MMS_OMEGA = 3.0


def mms_coefficients():
    """Spanwise coefficients for the MMS (variable EI, m, c, like the real wing)."""
    EI = lambda x: 1.0 - 0.5 * np.asarray(x) / MMS_L          # Lecture 19 spar
    m = lambda x: 1.0 - 0.6 * np.asarray(x) / MMS_L
    c = lambda x: 0.5 * (1.0 - 0.6 * np.asarray(x) / MMS_L)
    return EI, m, c


def mms_problem(Omega=MMS_OMEGA):
    """Exact solution and forcing, built symbolically with sympy and lambdified."""
    import sympy as s
    x, t = s.symbols("x t", real=True)
    L = s.Float(MMS_L)
    X = (x / L) ** 2 * (6 - 4 * x / L + (x / L) ** 2)
    EI = 1 - s.Rational(1, 2) * x / L
    m = 1 - s.Rational(3, 5) * x / L
    c = s.Rational(1, 2) * (1 - s.Rational(3, 5) * x / L)
    w = X * s.sin(Omega * t)
    q = m * s.diff(w, t, 2) + c * s.diff(w, t) + s.diff(EI * s.diff(w, x, 2), x, 2)
    q = s.expand(q)
    # q = q_s(x) sin(Omega t) + q_c(x) cos(Omega t)
    q_s = s.simplify(q.coeff(s.sin(Omega * t)))
    q_c = s.simplify(q.coeff(s.cos(Omega * t)))
    assert s.simplify(q - q_s * s.sin(Omega * t) - q_c * s.cos(Omega * t)) == 0
    f = lambda e: s.lambdify(x, e + 0 * x, "numpy")
    return {
        "X": f(X), "dX": f(s.diff(X, x)),
        "M_root_amp": float((EI * s.diff(X, x, 2)).subs(x, 0)),
        "q_s": f(q_s), "q_c": f(q_c), "Omega": Omega,
    }


def l2_error(model, U, w_exact, n_gauss=6):
    """|| w_a - w ||_{L2(0,L)} by Gauss quadrature on every element."""
    tg, wg = gauss_points(n_gauss)
    xq = ((np.arange(model.n)[:, None] + tg[None, :]) * model.h).ravel()
    wq = np.tile(wg * model.h, model.n)
    err = evaluate(model, U, xq) - w_exact(xq)
    return np.sqrt(np.sum(wq * err**2))


def mms_run(n, dt, T_end=1.0, prob=None):
    """Run the MMS to T_end; return errors at T_end in w (L2) and M_root (both methods)."""
    prob = prob or mms_problem()
    EI, m, c = mms_coefficients()
    mod = assemble(n, MMS_L, EI, m, c)
    Om = prob["Omega"]
    bs_full = mod.load_vector(prob["q_s"], n_gauss=8, full=True)
    bc_full = mod.load_vector(prob["q_c"], n_gauss=8, full=True)
    bs, bc = bs_full[2:], bc_full[2:]
    g = lambda t: bs * np.sin(Om * t) + bc * np.cos(Om * t)
    V0 = Om * mod.interpolate(prob["X"], prob["dX"])        # w_t(x, 0) = Omega X(x)
    U, V, t = trapezoid(mod.M, mod.C, mod.K, None, None, T_end, dt, V0=V0, g=g)

    Tf = t[-1]
    w_exact = lambda x: prob["X"](x) * np.sin(Om * Tf)
    e_w = l2_error(mod, U[-1], w_exact)
    M_exact = prob["M_root_amp"] * np.sin(Om * Tf)
    M_curv = root_moment_curvature(mod, U[-1])
    gk = g(Tf)[None, :]
    A = acceleration(mod, U[-1:], V[-1:], gk)
    g0 = bs_full[THETA0] * np.sin(Om * Tf) + bc_full[THETA0] * np.cos(Om * Tf)
    M_reac = root_moment_reaction(mod, U[-1:], V[-1:], A, g0)[0]
    scale = abs(prob["M_root_amp"])
    return {
        "w_L2": e_w / l2_error(mod, 0 * U[-1], w_exact),   # relative L2 error
        "M_curv": abs(M_curv - M_exact) / scale,
        "M_reac": abs(M_reac - M_exact) / scale,
    }


# ---------------------------------------------------------------------------
# 3.2 Independent physics
# ---------------------------------------------------------------------------

BETA_L = np.array([1.8751040687, 4.6940911330, 7.8547574382, 10.9955407349])


def uniform_beam_frequencies(n, n_modes=3, EI=1.0, m=1.0, L=1.0):
    """FE and exact natural frequencies (rad/s) of a uniform cantilever."""
    mod = assemble(n, L, EI, m, 0.0)
    lam = eigh(mod.K.toarray(), mod.M.toarray(), eigvals_only=True,
               subset_by_index=[0, n_modes - 1])
    exact = BETA_L[:n_modes] ** 2 * np.sqrt(EI / (m * L**4))
    return np.sqrt(lam), exact


def mode1_free_vibration_period(n=16, steps_per_period=200, n_periods=10):
    """Start the undamped uniform beam in FE mode 1 and measure its period
    from the tip's upward zero crossings. Returns (measured, exact)."""
    mod = assemble(n, 1.0, 1.0, 1.0, 0.0)
    lam, vec = eigh(mod.K.toarray(), mod.M.toarray(), subset_by_index=[0, 0])
    exact = 2 * np.pi / BETA_L[0] ** 2
    dt = exact / steps_per_period
    U, V, t = trapezoid(mod.M, None, mod.K, None, None, n_periods * exact, dt,
                        V0=vec[:, 0])            # w = 0, w_t = mode shape -> w ~ sin
    tip = U[:, -2]
    # upward zero crossings, linearly interpolated
    k = np.where((tip[:-1] < 0) & (tip[1:] >= 0))[0]
    tz = t[k] - tip[k] * (t[k + 1] - t[k]) / (tip[k + 1] - tip[k])
    return np.mean(np.diff(tz)), exact


SPAR_TIP = 5.0 / 6.0 - np.log(2.0)     # Lecture 19: EI = 1 - x/2, q = 1, L = 1


def static_spar_tip(n):
    """Direct static solve K U = f on Lecture 19's spar; returns the tip deflection."""
    mod = assemble(n, 1.0, lambda x: 1 - x / 2, 1.0, 0.0)
    U = spsolve(mod.K, mod.load_vector(1.0))
    return U[-2]


def ramped_spar_tip(n=16, dt=0.02, T_ramp=20.0, T_end=40.0, c=2.0):
    """Ramp q from 0 to 1 over T_ramp with the dynamic marcher, then hold.
    Light damping lets the small ramp-induced vibration die out.
    Returns (t, tip history)."""
    mod = assemble(n, 1.0, lambda x: 1 - x / 2, 1.0, c)
    f = mod.load_vector(1.0)
    ramp = lambda t: min(t / T_ramp, 1.0)
    U, V, t = trapezoid(mod.M, mod.C, mod.K, f, ramp, T_end, dt)
    return t, U[:, -2]


def step_load_response(n=16, steps_per_period=200, n_periods=5):
    """Uniform beam, no damping, q = 1 applied suddenly at t = 0.
    Returns (t, tip / static tip). Single-mode theory: oscillates 0 to 2."""
    mod = assemble(n, 1.0, 1.0, 1.0, 0.0)
    f = mod.load_vector(1.0)
    static = spsolve(mod.K, f)[-2]                  # = 1/8
    T1 = 2 * np.pi / BETA_L[0] ** 2
    U, V, t = trapezoid(mod.M, None, mod.K, f, lambda t: 1.0, n_periods * T1,
                        T1 / steps_per_period)
    return t, U[:, -2] / static


def free_energy_drift(n=16, dt=0.05, n_steps=2000, seed=0):
    """c = 0, no forcing, random initial state (excites every mode, also the
    stiffest). Returns relative energy history (E - E0)/E0."""
    rng = np.random.default_rng(seed)
    mod = assemble(n, 1.0, lambda x: 1 - x / 2, 1.0, 0.0)
    U0 = rng.standard_normal(mod.ndof) * 1e-2
    V0 = rng.standard_normal(mod.ndof)
    U, V, t = trapezoid(mod.M, None, mod.K, None, None, n_steps * dt, dt, U0=U0, V0=V0)
    E = energy(mod.M, mod.K, U, V)
    return t, (E - E[0]) / E[0]


def energy_budget(model, wg, T_end, dt):
    """Discrete energy budget for a damped, forced run:
        E_{k+1} - E_k = dt Vbar.gbar - dt Vbar.C Vbar,  Vbar, gbar = step averages.
    Returns t, E, cumulative gust work, cumulative dissipation, residual."""
    U, V, t = trapezoid(model.M, model.C, model.K, model.F, wg, T_end, dt)
    dt = t[1] - t[0]
    E = energy(model.M, model.K, U, V)
    g = np.outer([wg(tk) for tk in t], model.F)
    Vb = 0.5 * (V[1:] + V[:-1])
    gb = 0.5 * (g[1:] + g[:-1])
    work = dt * np.einsum("ti,ti->t", Vb, gb)
    diss = dt * np.einsum("ti,ti->t", Vb, (model.C @ Vb.T).T)
    W = np.concatenate([[0.0], np.cumsum(work)])
    D = np.concatenate([[0.0], np.cumsum(diss)])
    resid = E - E[0] - (W - D)
    return t, E, W, D, resid
