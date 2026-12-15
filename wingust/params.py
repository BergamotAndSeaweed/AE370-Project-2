# params.py
# Baseline wing, flight condition and gust parameters (SI units).
#
# DRAFT values from the outline (Sec. 1.3). Person 1 finalizes and cites them;
# every script reads them from here, so a change here changes every result.
#
# Strip-theory aerodynamics: lift per span = 1/2 rho V^2 c a0 alpha with
# alpha = (w_g - w_t)/V, so  c_a(x) = 1/2 rho V a0 c(x)  multiplies both the
# gust velocity (forcing) and the plunge velocity (damping).

from dataclasses import dataclass, replace

import numpy as np

from .fem import assemble
from .gust import FT, design_gust_velocity

G0 = 9.80665

# Resolution chosen in scripts/06_resolution.py (report Sec. 3.3)
N_ELEM = 16          # elements
DT = 0.0025          # time step [s] = T1/200 for the baseline wing (f1 = 2 Hz)


def isa_density(h):
    """ISA troposphere density [kg/m^3] at geometric altitude h [m] (h < 11 km)."""
    T0, p_lapse, rho0 = 288.15, 0.0065, 1.225
    T = T0 - p_lapse * h
    return rho0 * (T / T0) ** (G0 / (287.05287 * p_lapse) - 1.0)


@dataclass(frozen=True)
class Wing:
    L: float = 15.0              # semi-span [m]
    c_root: float = 4.0          # chord at root [m]
    c_tip: float = 1.5           # chord at tip [m]
    m_root: float = 250.0        # mass per span at root [kg/m]   (draft)
    m_tip: float = 75.0          # mass per span at tip [kg/m]    (draft)
    EI_tip_ratio: float = 0.15   # EI(L)/EI(0), linear taper       (draft)
    f1_target: float = 2.0       # first bending frequency used to scale EI [Hz]
    EI_scale: float = 1.0        # extra multiplier for the stiffness sweep (Sec. 4.2)
    a0: float = 2 * np.pi        # lift-curve slope [1/rad]
    altitude: float = 15000 * FT # [m]
    V: float = 150.0             # true airspeed [m/s]
    U_ref_EAS: float = 44.0 * FT # 25.341(a)(5)(i): 44 ft/s EAS at 15,000 ft
    F_g: float = 1.0             # flight profile alleviation factor (conservative)

    # --- spanwise distributions -------------------------------------------
    def chord(self, x):
        return self.c_root + (self.c_tip - self.c_root) * np.asarray(x) / self.L

    def mass(self, x):
        return self.m_root + (self.m_tip - self.m_root) * np.asarray(x) / self.L

    def EI_shape(self, x):
        """EI(x)/EI(0): linear taper, as in Lecture 19's spar."""
        return 1.0 + (self.EI_tip_ratio - 1.0) * np.asarray(x) / self.L

    # --- flight condition -------------------------------------------------
    @property
    def rho(self):
        return isa_density(self.altitude)

    @property
    def U_ref(self):
        """Reference gust velocity converted from EAS to TAS [m/s]."""
        return self.U_ref_EAS * np.sqrt(1.225 / self.rho)

    def c_a(self, x):
        """Aerodynamic damping per unit span, 1/2 rho V a0 c(x) [N s/m^2]."""
        return 0.5 * self.rho * self.V * self.a0 * self.chord(x)

    def U_ds(self, H):
        return design_gust_velocity(H, self.U_ref, self.F_g)

    # --- stiffness scaled to the target first frequency ---------------------
    @property
    def EI_root(self):
        """EI(0) such that the undamped f1 equals f1_target (times EI_scale).

        omega^2 scales linearly with EI, so one eigen-solve at EI(0) = 1 fixes it.
        """
        return _EI_root_for(self) * self.EI_scale

    def EI(self, x):
        return self.EI_root * self.EI_shape(x)

    def model(self, n, aero=True, n_gauss=4):
        """Assembled FE model of this wing with n elements."""
        return assemble(n, self.L, self.EI, self.mass, self.c_a if aero else 0.0, n_gauss)


_EI_CACHE = {}


def _EI_root_for(w):
    from scipy.linalg import eigh
    key = (w.L, w.m_root, w.m_tip, w.EI_tip_ratio, w.f1_target)
    if key not in _EI_CACHE:
        mod = assemble(64, w.L, w.EI_shape, w.mass, 0.0)
        lam = eigh(mod.K.toarray(), mod.M.toarray(), eigvals_only=True, subset_by_index=[0, 0])[0]
        _EI_CACHE[key] = (2 * np.pi * w.f1_target) ** 2 / lam
    return _EI_CACHE[key]


BASELINE = Wing()


def with_changes(**kw):
    """A copy of the baseline wing with some parameters changed."""
    return replace(BASELINE, **kw)
