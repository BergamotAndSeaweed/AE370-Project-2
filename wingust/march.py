# march.py
# Trapezoid method (AM1, Lectures 10-13) for the semi-discrete beam system
#
#     M U'' + C U' + K U = g(t),      g(t) = F w_g(t)  (+ any extra load)
#
# First-order form, z = (U, V):
#     z' = f(z, t) = [ V ; M^{-1} (g(t) - C V - K U) ] = A z + [0 ; M^{-1} g(t)]
#
# Trapezoid step:  z_{k+1} = z_k + dt/2 ( f(z_k, t_k) + f(z_{k+1}, t_{k+1}) ).
# Written out in its two block rows:
#     U_{k+1} = U_k + dt/2 (V_k + V_{k+1})
#     M (V_{k+1} - V_k) = dt/2 [ g_k + g_{k+1} - C (V_k + V_{k+1}) - K (U_k + U_{k+1}) ]
# Substituting the first row into the second eliminates U_{k+1}:
#     S V_{k+1} = (M - dt/2 C - dt^2/4 K) V_k - dt K U_k + dt/2 (g_k + g_{k+1}),
#     S = M + dt/2 C + dt^2/4 K.
# This is algebraically the same step as solving (I - dt/2 A) z_{k+1} = ..., but
# with a 2n x 2n matrix S that is symmetric positive definite and never changes,
# so it is LU-factored once (splu) and each step is one banded back-substitution.

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def n_steps_for(T_end, dt):
    """Number of steps so the last one lands exactly on T_end (dt shrinks slightly)."""
    n_steps = max(int(np.ceil(T_end / dt - 1e-9)), 1)
    return n_steps, T_end / n_steps


def trapezoid(M, C, K, F, wg, T_end, dt, U0=None, V0=None, g=None):
    """March M U'' + C U' + K U = F wg(t) (+ g(t)) from t = 0 to T_end.

    M, C, K : (2n x 2n) sparse matrices; C may be None (no damping)
    F       : load vector multiplying the scalar gust w_g(t); may be None
    wg      : function of t (scalar), the gust velocity; may be None
    g       : optional extra load, a function of t returning a 2n vector
    U0, V0  : initial displacement and velocity (default: rest)

    Returns U, V, t with U, V of shape (n_steps + 1, 2n).
    If T_end is not a whole number of steps, dt is shrunk slightly.
    """
    ndof = M.shape[0]
    if C is None:
        C = sp.csc_matrix((ndof, ndof))
    n_steps, dt = n_steps_for(T_end, dt)
    t = dt * np.arange(n_steps + 1)

    def load(tk):
        out = np.zeros(ndof)
        if F is not None and wg is not None:
            out += F * wg(tk)
        if g is not None:
            out += g(tk)
        return out

    S = (M + 0.5 * dt * C + 0.25 * dt**2 * K).tocsc()
    R = (M - 0.5 * dt * C - 0.25 * dt**2 * K).tocsr()
    Kr = K.tocsr()
    lu = splu(S)

    U = np.zeros((n_steps + 1, ndof))
    V = np.zeros((n_steps + 1, ndof))
    if U0 is not None:
        U[0] = U0
    if V0 is not None:
        V[0] = V0

    g_old = load(t[0])
    for k in range(n_steps):
        g_new = load(t[k + 1])
        rhs = R @ V[k] - dt * (Kr @ U[k]) + 0.5 * dt * (g_old + g_new)
        V[k + 1] = lu.solve(rhs)
        U[k + 1] = U[k] + 0.5 * dt * (V[k] + V[k + 1])
        g_old = g_new
    return U, V, t


def first_order_matrix(M, C, K):
    """Dense A of z' = A z + g(t) (only for eigenvalue studies at small n)."""
    Md = M.toarray()
    Cd = np.zeros_like(Md) if C is None else C.toarray()
    Kd = K.toarray()
    ndof = Md.shape[0]
    Minv = np.linalg.inv(Md)
    return np.block([[np.zeros((ndof, ndof)), np.eye(ndof)],
                     [-Minv @ Kd, -Minv @ Cd]])


def energy(M, K, U, V):
    """Mechanical energy E = 1/2 V^T M V + 1/2 U^T K U for every row of a history."""
    return 0.5 * np.einsum("ti,ti->t", V, (M @ V.T).T) + 0.5 * np.einsum("ti,ti->t", U, (K @ U.T).T)
