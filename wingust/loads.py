# loads.py
# Root bending moment and the quasi-static reference.
#
# Two ways to recover M_root(t) = EI(0) w''(0, t):
#
# 1. "curvature": differentiate the FE solution twice at x = 0.
#    Hermite cubics give w'' only to O(dx^2) (Lecture 19).
#
# 2. "reaction": equilibrium of the removed root row. Take the test function
#    v = psi_0 (v(0) = 0, v'(0) = 1) in the weak form *without* the root
#    constraint. Integrating (EI w'')'' v by parts twice leaves the boundary
#    term EI w''(0) v'(0), so
#        M_root = int q psi_0 dx - a(w, psi_0) - int m w_tt psi_0 dx - int c_a w_t psi_0 dx
#               = g_theta0 - K_full[theta0,:] U - C_full[theta0,:] V - M_full[theta0,:] A.
#    This is the bending moment the root must supply to hold the beam in
#    equilibrium with the FE solution's loads; it is often more accurate.

import numpy as np
from scipy.sparse.linalg import splu

from .fem import evaluate

THETA0 = 1   # index of the root rotation dof in the full vectors


def _row(mat):
    """Root-rotation row of a full matrix, restricted to the free dofs (dense)."""
    return mat[THETA0, 2:].toarray().ravel()


def root_moment_curvature(model, U):
    """EI(0) w_a''(0) for a single state (2n,) or a history (n_t, 2n)."""
    U = np.asarray(U)
    h = model.h
    # Only w_1, theta_1 contribute at x = 0 (root dofs are zero): N3''(0), N4''(0)
    wpp = (6.0 / h**2) * U[..., 0] + (-2.0 / h) * U[..., 1]
    return model.EI(np.array(0.0)) * wpp


def acceleration(model, U, V, g):
    """A = M^{-1} (g - C V - K U) for a history; g has shape (n_t, 2n)."""
    lu = splu(model.M.tocsc())
    rhs = g - (model.C @ V.T).T - (model.K @ U.T).T
    return lu.solve(rhs.T).T


def root_moment_reaction(model, U, V, A, g_full_theta0):
    """Root moment from equilibrium of the root rotation row.

    g_full_theta0 : the theta_0 entry of the full load vector at each time,
                    e.g. model.F_full[1] * wg(t) for the gust load.
    """
    k = _row(model.K_full)
    c = _row(model.C_full)
    mrow = _row(model.M_full)
    return g_full_theta0 - U @ k - V @ c - A @ mrow


def root_moment_static_reaction(model, U, g_full_theta0):
    """Static version (no inertia, no damping)."""
    return g_full_theta0 - U @ _row(model.K_full)


def gust_root_moment(model, U, V, t, wg, method="reaction"):
    """Root bending moment history for a gust run, by either recovery method."""
    if method == "curvature":
        return root_moment_curvature(model, U)
    wgt = np.array([wg(tk) for tk in t])
    g = np.outer(wgt, model.F)
    A = acceleration(model, U, V, g)
    return root_moment_reaction(model, U, V, A, model.F_full[THETA0] * wgt)


def quasi_static_root_moment(model, wg_peak):
    """Root moment of the static response to the peak gust load (no inertia, no damping).

    A cantilever is statically determinate, so this equals int c_a(x) wg_peak x dx.
    The reaction recovery reproduces that exactly (v = x is a rigid rotation in
    the full FE space, so a(w, x) = 0). Returns (M_qs, U_static).
    """
    from scipy.sparse.linalg import spsolve
    U = spsolve(model.K.tocsc(), model.F * wg_peak)
    M_fe = root_moment_static_reaction(model, U, model.F_full[THETA0] * wg_peak)
    return M_fe, U


def bending_moment(model, U, x):
    """EI(x) w_a''(x) along the span (curvature recovery)."""
    return model.EI(np.asarray(x, dtype=float)) * evaluate(model, U, x, derivative=2)
