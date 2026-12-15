import numpy as np
import pytest

from wingust import checks
from wingust.gust import FT, one_minus_cos
from wingust.params import BASELINE as WING


@pytest.fixture(scope="module")
def mms():
    return checks.mms_problem()


def test_mms_space_rate(mms):
    e = [checks.mms_run(n, 2e-5, T_end=0.5, prob=mms) for n in (4, 8)]
    assert np.log2(e[0]["w_L2"] / e[1]["w_L2"]) == pytest.approx(4, abs=0.3)
    assert np.log2(e[0]["M_curv"] / e[1]["M_curv"]) == pytest.approx(2, abs=0.2)


def test_mms_time_rate(mms):
    e = [checks.mms_run(16, dt, prob=mms) for dt in (0.05, 0.025)]
    assert np.log2(e[0]["w_L2"] / e[1]["w_L2"]) == pytest.approx(2, abs=0.1)


def test_mode1_period():
    Tm, Te = checks.mode1_free_vibration_period(n=8, steps_per_period=100, n_periods=4)
    w_dt = 2 * np.pi / 100
    assert (Tm - Te) / Te == pytest.approx(w_dt**2 / 12, rel=0.05)


def test_ramp_settles_to_static():
    t, tip = checks.ramped_spar_tip(n=8, dt=0.05)
    assert tip[-1] == pytest.approx(checks.SPAR_TIP, abs=1e-6)


def test_step_load_factor_two():
    t, r = checks.step_load_response(n=8, steps_per_period=100, n_periods=2)
    assert r.max() == pytest.approx(2.0, abs=0.05)


def test_energy_conserved_any_dt():
    t, rel = checks.free_energy_drift(n=8, dt=0.1, n_steps=300)
    assert np.abs(rel).max() < 1e-10


def test_energy_budget_with_gust():
    mod = WING.model(8)
    H = 150 * FT
    wg = one_minus_cos(H, WING.V, WING.U_ds(H))
    t, E, W, D, res = checks.energy_budget(mod, wg, 1.5, 0.005)
    assert np.abs(res).max() / E.max() < 1e-9


def test_baseline_f1():
    from scipy.linalg import eigh
    mod = WING.model(16, aero=False)
    lam = eigh(mod.K.toarray(), mod.M.toarray(), eigvals_only=True, subset_by_index=[0, 0])[0]
    assert np.sqrt(lam) / (2 * np.pi) == pytest.approx(WING.f1_target, rel=1e-4)
