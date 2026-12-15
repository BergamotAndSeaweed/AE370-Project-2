# params.py
# Baseline wing, flight condition and gust parameters (SI units).
#
# Every script reads these, so a change here changes every result.
#
# Strip-theory aerodynamics: lift per span = 1/2 rho V^2 c a0 alpha with
# alpha = (w_g - w_t)/V, so  c_a(x) = 1/2 rho V a0 c(x)  multiplies both the
# gust velocity (forcing) and the plunge velocity (damping).
#
# ---------------------------------------------------------------------------
# Representative aircraft: Airbus A320-200 (basic weight variant WV000).
# The beam is the exposed wing outboard of the side of body, clamped there.
#
# Sources
# [AC]   Airbus, "A320 Aircraft Characteristics - Airport and Maintenance
#        Planning", rev. Jun 2024, Sec. 2-1-1 (weights) and 2-2-0 (dimensions).
#        WV000: MTOW 73,500 kg, MLW 64,500 kg, MZFW 60,500 kg; span 34.10 m.
#        https://aircraft.airbus.com/sites/g/files/jlcbta126/files/2024-06/AC_A320_0624.pdf
# [TCDS] EASA Type-Certificate Data Sheet EASA.A.064 (A318/A319/A320/A321),
#        Issue 62, Jun 2026, A320 Series Sec. 10 and 12: VMO = 350 kt,
#        MMO = 0.82, maximum operating altitude 39,100 ft (basic).
#        https://www.easa.europa.eu/en/downloads/16507/en
# [J]    Jenkinson, Simpkin & Rhodes, "Civil Jet Aircraft Design",
#        Butterworth-Heinemann 1999, Data A, Table 1 (A320-200): reference
#        area 122.4 m^2, span 33.91 m, AR 9.39, taper 0.240, quarter-chord
#        sweep 25 deg.
#        https://booksite.elsevier.com/9780340741528/appendices/data-a/table-1/table.htm
# [T]    Torenbeek, "Synthesis of Subsonic Airplane Design", Delft Univ. Press
#        1976, Sec. 8.4.1, Eq. 8-12 (wing structural mass).
# [R]    Raymer, "Aircraft Design: A Conceptual Approach", 6th ed., AIAA 2018,
#        Eq. 12.6 (subsonic lift-curve slope of a swept wing, DATCOM form).
# [CFR]  14 CFR 25.341(a), Gust and turbulence loads, discrete gust design
#        criteria (eCFR, current through Oct 2026; text unchanged since
#        Amdt. 25-141, 2015).
#        https://www.ecfr.gov/current/title-14/chapter-I/subchapter-C/part-25/subpart-C/subject-group-ECFR3e855ea22ea15d0/section-25.341
#
# How each number follows from these is written next to it below, and the
# arithmetic is in derived_values() at the bottom of this file.
# ---------------------------------------------------------------------------

from dataclasses import dataclass, replace

import numpy as np

from .fem import assemble
from .gust import FT, design_gust_velocity

G0 = 9.80665
KT = 0.514444        # m/s per knot

# --- aircraft data ([AC], [TCDS], [J]) -------------------------------------
MTOW = 73500.0       # kg  [AC] 2-1-1, WV000
MLW = 64500.0        # kg  [AC]
MZFW = 60500.0       # kg  [AC]
Z_MO = 39100.0       # ft  maximum operating altitude, 25.1527  [TCDS]
VMO_KCAS = 350.0     # kt  [TCDS]
SPAN = 33.91         # m   reference span [J] ([AC] gives 34.10 m tip to tip)
S_REF = 122.4        # m^2 [J]
TAPER = 0.240        # [J]
FUSELAGE_WIDTH = 3.95  # m [AC] 2-2-0
ROOT_TC = 0.15       # thickness/chord at the root (assumed; typical of the class)

# Trapezoidal reference wing [J]: centre-line chord 2S/(b(1+taper)) = 5.82 m,
# tip 1.40 m. At the side of body, y = 1.975 m, the chord is 5.31 m and the
# exposed semi-span is 33.91/2 - 1.975 = 14.98 m.
_C_CL = 2 * S_REF / (SPAN * (1 + TAPER))
_C_TIP = TAPER * _C_CL
_Y_SOB = FUSELAGE_WIDTH / 2
_C_SOB = _C_CL - (_C_CL - _C_TIP) * _Y_SOB / (SPAN / 2)

# Resolution chosen in scripts/06_resolution.py (report Sec. 3.3): n = 16 and
# dt = T1/200, with T1 = 1/f1_target the first bending period.
N_ELEM = 16          # elements
F1_BASELINE = 3.2    # Hz, see Wing.f1_target
DT = 1.0 / (200 * F1_BASELINE)   # = 1.5625e-3 s


def isa_density(h):
    """ISA troposphere density [kg/m^3] at geometric altitude h [m] (h < 11 km)."""
    T0, p_lapse, rho0 = 288.15, 0.0065, 1.225
    T = T0 - p_lapse * h
    return rho0 * (T / T0) ** (G0 / (287.05287 * p_lapse) - 1.0)


def isa_pressure_temperature(h):
    """ISA troposphere (p [Pa], T [K]) at altitude h [m]."""
    T = 288.15 - 0.0065 * h
    return 101325.0 * (T / 288.15) ** (G0 / (287.05287 * 0.0065)), T


def cas_to_tas(V_cas, h):
    """Calibrated to true airspeed [m/s] at ISA altitude h [m] (subsonic, compressible)."""
    a0, p0 = 340.294, 101325.0
    qc = p0 * ((1 + 0.2 * (V_cas / a0) ** 2) ** 3.5 - 1)
    p, T = isa_pressure_temperature(h)
    M = np.sqrt(5 * ((qc / p + 1) ** (2 / 7) - 1))
    return M * np.sqrt(1.4 * 287.05287 * T)


def flight_profile_alleviation(h_ft, R1=MLW / MTOW, R2=MZFW / MTOW, Zmo=Z_MO):
    """F_g of 25.341(a)(6) at pressure altitude h_ft [ft].

    Sea level: F_g = 0.5 (F_gz + F_gm), F_gz = 1 - Zmo/250000,
    F_gm = sqrt(R2 tan(pi R1 / 4)); then linear to 1.0 at Zmo.
    A320 WV000: R1 = 0.878, R2 = 0.823, F_gz = 0.844, F_gm = 0.824,
    F_g(0) = 0.834, F_g(15,000 ft) = 0.897.
    """
    Fgz = 1.0 - Zmo / 250000.0
    Fgm = np.sqrt(R2 * np.tan(np.pi * R1 / 4.0))
    Fg0 = 0.5 * (Fgz + Fgm)
    return Fg0 + (1.0 - Fg0) * min(h_ft, Zmo) / Zmo


def swept_wing_lift_slope(AR, sweep_quarter_deg, taper, mach, eta=0.95):
    """3-D lift-curve slope [1/rad] of a swept wing, DATCOM form ([R] Eq. 12.6)."""
    tan_half = np.tan(np.radians(sweep_quarter_deg)) - (4 / AR) * 0.25 * (1 - taper) / (1 + taper)
    beta2 = 1 - mach ** 2
    return 2 * np.pi * AR / (2 + np.sqrt(4 + AR ** 2 * beta2 / eta ** 2 * (1 + tan_half ** 2 / beta2)))


ALTITUDE_FT = 15000.0
_V_TAS = cas_to_tas(VMO_KCAS * KT, ALTITUDE_FT * FT)    # 221.7 m/s, M 0.688
_MACH = _V_TAS / np.sqrt(1.4 * 287.05287 * isa_pressure_temperature(ALTITUDE_FT * FT)[1])
_AR = SPAN ** 2 / S_REF


@dataclass(frozen=True)
class Wing:
    # Geometry: exposed A320-200 wing, linear chord taper ([J], [AC]).
    L: float = 14.98             # semi-span outboard of the side of body [m]
    c_root: float = 5.31         # chord at the side of body [m]
    c_tip: float = 1.40          # tip chord [m]
    # Mass per span: structural wing mass from [T] Eq. 8-12 with MZFW, b/cos(sweep_1/2)
    # = 36.5 m, root thickness 0.15 x 5.82 m and n_ult = 1.5 x 2.5 gives 7,265 kg
    # for the whole wing (about 10 % of MTOW). The exposed panels hold 50.2 of the
    # 61.2 m^2 per side, so 2,980 kg per exposed panel, spread in proportion to the
    # chord (m_tip/m_root = c_tip/c_root). Dry wing, no engine: the zero-fuel case
    # is the usual critical one for wing-root bending, because wing fuel relieves
    # it, and the engine sits 3.8 m outboard of the root, where adding 3,400 kg
    # moves f1 by only 2 %.
    m_root: float = 315.0        # mass per span at the side of body [kg/m]
    m_tip: float = 83.0          # mass per span at the tip [kg/m]
    # Bending stiffness: a box between 15 % and 60 % chord, 85 % of the section
    # depth deep, with covers sized to carry the ultimate (n = 3.75) root moment at
    # 400 MPa: 9.4 mm smeared cover, EI(0) = 3.7e8 N m^2. With depth and width both
    # proportional to chord and a constant cover thickness, EI ~ c^3, so
    # EI(x)/EI(0) = (c(x)/c_root)^EI_exponent. That EI(0) with this mass gives a
    # clamped first bending frequency of 3.18 Hz; f1_target fixes it at 3.2 Hz.
    EI_exponent: float = 3.0     # EI(x)/EI(0) = (c(x)/c_root)^EI_exponent
    f1_target: float = F1_BASELINE  # first bending frequency used to scale EI [Hz]
    EI_scale: float = 1.0        # extra multiplier for the stiffness sweep (Sec. 4.2)
    # Lift-curve slope of the whole swept wing at the flight Mach number ([R] Eq. 12.6,
    # AR 9.39, 25 deg quarter-chord sweep, M 0.688): 5.65 /rad, used as the strip a0.
    a0: float = float(swept_wing_lift_slope(_AR, 25.0, TAPER, _MACH))
    # Flight condition: V_C = VMO = 350 KCAS ([TCDS]) at 15,000 ft ISA,
    # i.e. 221.7 m/s TAS (431 kt, M 0.688); 25.341 gusts apply from V_B to V_C.
    altitude: float = ALTITUDE_FT * FT  # [m]
    V: float = float(_V_TAS)     # true airspeed [m/s]
    # 25.341(a)(5)(i): 56 ft/s EAS at sea level, linear to 44 ft/s at 15,000 ft and
    # to 20.86 ft/s at 60,000 ft (at V_D, half of these).
    U_ref_EAS: float = 44.0 * FT
    # 25.341(a)(6): flight profile alleviation factor for A320 weights at 15,000 ft.
    # Set F_g = 1.0 for the fully conservative case.
    F_g: float = float(flight_profile_alleviation(ALTITUDE_FT))

    # --- spanwise distributions -------------------------------------------
    def chord(self, x):
        return self.c_root + (self.c_tip - self.c_root) * np.asarray(x) / self.L

    def mass(self, x):
        return self.m_root + (self.m_tip - self.m_root) * np.asarray(x) / self.L

    def EI_shape(self, x):
        """EI(x)/EI(0) = (c(x)/c_root)^EI_exponent (thin-walled box, constant cover)."""
        return (self.chord(x) / self.c_root) ** self.EI_exponent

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
    key = (w.L, w.c_root, w.c_tip, w.m_root, w.m_tip, w.EI_exponent, w.f1_target)
    if key not in _EI_CACHE:
        mod = assemble(64, w.L, w.EI_shape, w.mass, 0.0)
        lam = eigh(mod.K.toarray(), mod.M.toarray(), eigvals_only=True, subset_by_index=[0, 0])[0]
        _EI_CACHE[key] = (2 * np.pi * w.f1_target) ** 2 / lam
    return _EI_CACHE[key]


BASELINE = Wing()


def with_changes(**kw):
    """A copy of the baseline wing with some parameters changed."""
    return replace(BASELINE, **kw)


def derived_values(verbose=True):
    """Re-derive the baseline numbers from the source data (see the header).

    Returns a dict; prints a short table when verbose. Nothing else calls this:
    it documents where m_root, m_tip, f1_target, V, a0 and F_g come from.
    """
    from scipy.linalg import eigh

    out = {}
    # 25.341(a)(6)
    out["R1"], out["R2"] = MLW / MTOW, MZFW / MTOW
    out["F_g(0)"] = flight_profile_alleviation(0.0)
    out["F_g(alt)"] = flight_profile_alleviation(ALTITUDE_FT)
    # Flight condition
    out["V_TAS"], out["Mach"] = float(_V_TAS), float(_MACH)
    out["a0"] = float(swept_wing_lift_slope(_AR, 25.0, TAPER, _MACH))
    # Geometry
    L = SPAN / 2 - _Y_SOB
    out["L"], out["c_root"], out["c_tip"] = L, _C_SOB, _C_TIP
    # Wing mass, [T] Eq. 8-12 (k_w = 6.67e-3 for MTOW > 5,670 kg)
    tan_half = np.tan(np.radians(25.0)) - (4 / _AR) * 0.25 * (1 - TAPER) / (1 + TAPER)
    b_s = SPAN / np.cos(np.arctan(tan_half))
    n_ult = 1.5 * 2.5
    t_r = ROOT_TC * _C_CL
    W_wing = MZFW * 6.67e-3 * b_s ** 0.75 * (1 + np.sqrt(1.905 / b_s)) * n_ult ** 0.55 \
        * ((b_s / t_r) / (MZFW / S_REF)) ** 0.30
    S_exp = 0.5 * (_C_SOB + _C_TIP) * L
    m_panel = 0.5 * W_wing * S_exp / (S_REF / 2)
    lam = _C_TIP / _C_SOB
    m_root = m_panel / (L * (1 + lam) / 2)
    out["W_wing"], out["m_panel"], out["m_root"], out["m_tip"] = W_wing, m_panel, m_root, lam * m_root
    # Root bending stiffness from a box sized for the ultimate root moment
    x = np.linspace(0.0, L, 2001)
    c = _C_SOB + (_C_TIP - _C_SOB) * x / L
    m = m_root + (lam - 1) * m_root * x / L
    q = n_ult * G0 * MZFW / 2 * c / np.trapezoid(c, x) - n_ult * G0 * m
    M_ult = np.trapezoid(q * x, x)
    depth = 0.85 * ROOT_TC * _C_SOB
    A_cover = M_ult / (400e6 * depth)
    EI0 = 72e9 * 2 * A_cover * (depth / 2) ** 2
    out["M_root_ult"], out["EI0"] = M_ult, EI0
    shape = lambda xx: (1 + (lam - 1) * np.asarray(xx) / L) ** 3
    mod = assemble(64, L, lambda xx: EI0 * shape(xx),
                   lambda xx: m_root * (1 + (lam - 1) * np.asarray(xx) / L), 0.0)
    lam1 = eigh(mod.K.toarray(), mod.M.toarray(), eigvals_only=True, subset_by_index=[0, 0])[0]
    out["f1"] = np.sqrt(lam1) / (2 * np.pi)
    if verbose:
        for k, v in out.items():
            print(f"  {k:>10s} = {v:.4g}")
    return out
