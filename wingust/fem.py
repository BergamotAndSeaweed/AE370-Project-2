# fem.py
# Cubic Hermite finite elements for the Euler-Bernoulli beam (Lectures 18 and 19).
#
# Semi-discrete system (method of lines):
#     M U'' + C U' + K U = F w_g(t)
# with U = (w_1, theta_1, ..., w_n, theta_n). The clamped root (w_0, theta_0)
# is removed; the free-tip conditions are natural and need no rows.
#
#     M_ij = int m(x)   b_i b_j   dx      consistent mass
#     C_ij = int c_a(x) b_i b_j   dx      aerodynamic damping
#     K_ij = int EI(x)  b_i'' b_j'' dx    bending stiffness, a(b_j, b_i)
#     F_i  = int c_a(x) b_i       dx      gust load per unit gust velocity
#
# EI, m and c_a vary inside each element, so every entry is computed with
# Gauss-Legendre quadrature on the element (4 points by default: exact for the
# cubic products times linear coefficients, as in the outline).
#
# The model also keeps the FULL matrices (root rows and columns included). The
# root rows are what recover the root shear and moment from equilibrium
# (the "reaction" method in loads.py).

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Hermite shape functions on one element, local coordinate t in [0, 1]
# Order: N1 = phi_e, N2 = psi_e, N3 = phi_{e+1}, N4 = psi_{e+1}  (Lecture 19)
# ---------------------------------------------------------------------------

def shape(t, h):
    """Values of the four Hermite functions at local points t (shape (4, len(t)))."""
    t = np.asarray(t, dtype=float)
    return np.array([
        1 - 3 * t**2 + 2 * t**3,
        h * (t - 2 * t**2 + t**3),
        3 * t**2 - 2 * t**3,
        h * (-t**2 + t**3),
    ])


def shape_dx(t, h):
    """First x-derivatives of the four Hermite functions."""
    t = np.asarray(t, dtype=float)
    return np.array([
        (-6 * t + 6 * t**2) / h,
        1 - 4 * t + 3 * t**2,
        (6 * t - 6 * t**2) / h,
        -2 * t + 3 * t**2,
    ])


def shape_dxx(t, h):
    """Second x-derivatives (curvatures) of the four Hermite functions."""
    t = np.asarray(t, dtype=float)
    return np.array([
        (12 * t - 6) / h**2,
        (6 * t - 4) / h,
        (6 - 12 * t) / h**2,
        (6 * t - 2) / h,
    ])


def gauss_points(n_gauss):
    """Gauss-Legendre points and weights mapped from [-1, 1] to [0, 1]."""
    xi, wt = np.polynomial.legendre.leggauss(n_gauss)
    return 0.5 * (xi + 1.0), 0.5 * wt


def _as_func(f):
    """Allow a constant in place of a function of x."""
    if callable(f):
        return f
    value = float(f)
    return lambda x: value * np.ones_like(np.asarray(x, dtype=float))


@dataclass
class BeamModel:
    """Assembled cantilever beam. Reduced matrices drop the root dofs."""
    n: int               # number of elements
    L: float             # span
    x: np.ndarray        # node positions x_0 .. x_n
    h: float             # element length (uniform mesh)
    EI: callable
    m: callable
    c: callable
    M: sp.csc_matrix     # reduced (2n x 2n)
    C: sp.csc_matrix
    K: sp.csc_matrix
    F: np.ndarray        # reduced gust load vector, length 2n
    M_full: sp.csr_matrix  # full (2n+2 x 2n+2), dofs (w_0, theta_0, ...)
    C_full: sp.csr_matrix
    K_full: sp.csr_matrix
    F_full: np.ndarray
    n_gauss: int = 4

    @property
    def ndof(self):
        return 2 * self.n

    def load_vector(self, q, n_gauss=None, full=False):
        """Consistent load vector b_i = int q(x) b_i dx for a distributed load q(x)."""
        return _load_vector(self.n, self.L, _as_func(q), n_gauss or self.n_gauss, full)

    def interpolate(self, w, dw):
        """Nodal Hermite interpolant of a function w with derivative dw (reduced dofs)."""
        xs = self.x[1:]
        U = np.empty(self.ndof)
        U[0::2] = w(xs)
        U[1::2] = dw(xs)
        return U

    def full(self, U):
        """Insert the clamped root dofs (zeros) in front of a reduced vector or history."""
        U = np.asarray(U)
        pad = [(0, 0)] * (U.ndim - 1) + [(2, 0)]
        return np.pad(U, pad)


def _element_indices(e):
    return np.arange(2 * e, 2 * e + 4)


def _load_vector(n, L, q, n_gauss, full):
    h = L / n
    tg, wg = gauss_points(n_gauss)
    N = shape(tg, h)                      # (4, ng)
    b = np.zeros(2 * n + 2)
    for e in range(n):
        xg = (e + tg) * h
        b[_element_indices(e)] += N @ (wg * q(xg)) * h
    return b if full else b[2:]


def assemble(n, L, EI, m, c=0.0, n_gauss=4):
    """Assemble M, C, K and the gust vector F for a cantilever of n elements.

    EI, m, c : functions of x (or constants) for bending stiffness,
               mass per unit span and aerodynamic damping c_a(x).
               The gust load per unit gust velocity is c_a(x), so F = int c_a b_i.
    """
    EI, m, c = _as_func(EI), _as_func(m), _as_func(c)
    h = L / n
    x = np.linspace(0.0, L, n + 1)
    tg, wg = gauss_points(n_gauss)
    N = shape(tg, h)          # (4, ng)
    B = shape_dxx(tg, h)      # (4, ng)

    rows, cols = [], []
    vals_M, vals_C, vals_K = [], [], []
    F_full = np.zeros(2 * n + 2)
    for e in range(n):
        xg = (e + tg) * h
        wq = wg * h                                   # dx = h dt
        Me = (N * (wq * m(xg))) @ N.T
        Ce = (N * (wq * c(xg))) @ N.T
        Ke = (B * (wq * EI(xg))) @ B.T
        idx = _element_indices(e)
        r, s = np.meshgrid(idx, idx, indexing="ij")
        rows.append(r.ravel()); cols.append(s.ravel())
        vals_M.append(Me.ravel()); vals_C.append(Ce.ravel()); vals_K.append(Ke.ravel())
        F_full[idx] += N @ (wq * c(xg))

    rows = np.concatenate(rows); cols = np.concatenate(cols)
    shape_full = (2 * n + 2, 2 * n + 2)

    def build(vals):
        return sp.coo_matrix((np.concatenate(vals), (rows, cols)), shape=shape_full).tocsr()

    M_full, C_full, K_full = build(vals_M), build(vals_C), build(vals_K)
    red = slice(2, None)
    return BeamModel(
        n=n, L=L, x=x, h=h, EI=EI, m=m, c=c,
        M=M_full[red, red].tocsc(), C=C_full[red, red].tocsc(), K=K_full[red, red].tocsc(),
        F=F_full[red].copy(),
        M_full=M_full, C_full=C_full, K_full=K_full, F_full=F_full,
        n_gauss=n_gauss,
    )


def add_point_mass(model, m_p, x_p):
    """Copy of a BeamModel with a point mass m_p [kg] at x_p [m] (e.g. an engine).

    Consistent with the weak form: the kinetic energy 1/2 m_p w(x_p)^2 adds
    m_p N(x_p) N(x_p)^T to the full mass matrix (translation only, no rotary
    inertia). The reduced M and the full M_full (used by the root reaction)
    both get it.
    """
    if m_p == 0.0:
        return model
    e = min(int(x_p // model.h), model.n - 1)
    N = shape(np.array([x_p / model.h - e]), model.h)[:, 0]
    idx = _element_indices(e)
    r, c = np.meshgrid(idx, idx, indexing="ij")
    add = sp.coo_matrix((m_p * np.outer(N, N).ravel(), (r.ravel(), c.ravel())),
                        shape=model.M_full.shape).tocsr()
    M_full = (model.M_full + add).tocsr()
    return replace(model, M_full=M_full, M=M_full[2:, 2:].tocsc())


# ---------------------------------------------------------------------------
# Evaluating the FE solution between nodes
# ---------------------------------------------------------------------------

def evaluate(model, U, x, derivative=0):
    """Evaluate w_a (derivative=0), w_a' (1) or w_a'' (2) at points x.

    U may be a single reduced vector (2n,) or a history (n_t, 2n).
    """
    funcs = {0: shape, 1: shape_dx, 2: shape_dxx}[derivative]
    x = np.atleast_1d(np.asarray(x, dtype=float))
    Uf = model.full(U)
    e = np.clip(np.floor(x / model.h).astype(int), 0, model.n - 1)
    t = x / model.h - e
    Nv = funcs(t, model.h)                          # (4, nx)
    idx = 2 * e[None, :] + np.arange(4)[:, None]    # (4, nx)
    if Uf.ndim == 1:
        return np.sum(Nv * Uf[idx], axis=0)
    return np.einsum("ix,tix->tx", Nv, Uf[:, idx])
