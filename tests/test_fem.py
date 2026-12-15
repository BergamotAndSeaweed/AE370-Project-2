# Fast versions of the Sec. 3 checks; run with  pytest  (CI runs these on every push).
import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from wingust import checks
from wingust.fem import add_point_mass, assemble
from wingust.loads import root_moment_curvature, root_moment_static_reaction


def test_matrices_symmetric_positive():
    mod = assemble(8, 1.0, lambda x: 1 - x / 2, 1.0, 0.3)
    for A in (mod.M, mod.C, mod.K):
        d = A.toarray()
        assert np.allclose(d, d.T)
        assert np.linalg.eigvalsh(d).min() > 0


def test_uniform_element_matches_lecture_19_block():
    h = 0.25
    mod = assemble(4, 1.0, 1.0, 1.0)
    Ke = mod.K_full.toarray()[:4, :4]
    ref = np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h**2, -6 * h, 2 * h**2],
                    [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h**2, -6 * h, 4 * h**2]]) / h**3
    # node 0's rows touch only element 0, so they equal the element block's rows
    assert np.allclose(Ke[:2], ref[:2])


def test_static_spar_tip_and_rate():
    e1 = abs(checks.static_spar_tip(4) - checks.SPAR_TIP)
    e2 = abs(checks.static_spar_tip(8) - checks.SPAR_TIP)
    assert e2 < 1e-6
    assert np.log2(e1 / e2) == pytest.approx(4.0, abs=0.3)


def test_static_root_moment():
    mod = assemble(8, 1.0, lambda x: 1 - x / 2, 1.0)
    U = spsolve(mod.K, mod.load_vector(1.0))
    g0 = mod.load_vector(1.0, full=True)[1]
    assert root_moment_static_reaction(mod, U, g0) == pytest.approx(0.5, rel=1e-10)
    assert root_moment_curvature(mod, U) == pytest.approx(0.5, rel=2e-3)


def test_uniform_frequencies():
    fe, ex = checks.uniform_beam_frequencies(16, 3)
    assert np.all(np.abs(fe - ex) / ex < 1e-4)


def test_point_mass_total_mass_and_tip_mass_frequency():
    # rigid translation (w = 1, theta = 0) picks up the beam mass plus the point mass
    mod = add_point_mass(assemble(8, 2.0, 1.0, 3.0), 5.0, 0.7)
    one = np.zeros(mod.M_full.shape[0]); one[0::2] = 1.0
    assert one @ (mod.M_full @ one) == pytest.approx(2.0 * 3.0 + 5.0, rel=1e-12)
    # light cantilever with a unit tip mass: Rayleigh omega^2 = 3 EI / (L^3 (M + 33/140 m L))
    tip = add_point_mass(assemble(4, 1.0, 1.0, 1e-3), 1.0, 1.0)
    from scipy.linalg import eigh
    w2 = eigh(tip.K.toarray(), tip.M.toarray(), eigvals_only=True)[0]
    assert w2 == pytest.approx(3.0 / (1.0 + 33 / 140 * 1e-3), rel=1e-6)
