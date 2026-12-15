import numpy as np
import pytest

from wingust.gust import FT
from wingust.params import BASELINE as WING
from wingust.response import first_period, gust_run, moment_along_span


@pytest.fixture(scope="module")
def mod():
    return WING.model(8)


def test_quasi_static_is_statics(mod):
    # cantilever: M_qs = int c_a U_ds x dx, with c_a linear in x (exact by Simpson)
    U = WING.U_ds(100 * FT)
    f = lambda x: WING.c_a(x) * U * x
    L = WING.L
    exact = L / 6 * (f(0) + 4 * f(L / 2) + f(L))
    r = gust_run(WING, mod, 100 * FT, 0.005)
    assert r.M_qs == pytest.approx(exact, rel=1e-10)


def test_force_summation_matches_root_reaction(mod):
    r = gust_run(WING, mod, 150 * FT, 0.005)
    x, M, Mqs, curv = moment_along_span(mod, r, [0.0])
    assert np.allclose(M[:, 0], r.M_root, rtol=0, atol=1e-8 * r.M_peak)
    assert Mqs[0] == pytest.approx(r.M_qs, rel=1e-10)


def test_slow_gust_approaches_quasi_static(mod):
    # a gust far longer than T1 loads the wing almost statically
    T1 = first_period(WING)
    H = 40 * T1 * WING.V / 2
    r = gust_run(WING, mod, H, T1 / 50)
    assert r.dynamic_factor == pytest.approx(1.0, abs=0.02)


def test_stiffer_wing_higher_frequency():
    from wingust.params import with_changes
    assert first_period(with_changes(EI_scale=4.0), n=8) == pytest.approx(
        first_period(WING, n=8) / 2, rel=1e-8)
