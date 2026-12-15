# gust.py
# Discrete "1 - cos" gust of 14 CFR 25.341(a).
#
#     w_g(t) = U_ds/2 [1 - cos(pi V t / H)]   for 0 <= t <= 2H/V, 0 after
#     U_ds   = U_ref F_g (H / 350 ft)^(1/6),  30 ft <= H <= 350 ft
#
# H is the gust gradient (distance to peak), so the gust lasts 2H/V.
# Units: SI inside the code; H is given in metres (use FT to convert).

import numpy as np

FT = 0.3048            # m per ft
H_MIN = 30 * FT        # 25.341(a)(3)
H_MAX = 350 * FT


def design_gust_velocity(H, U_ref, F_g=1.0):
    """U_ds = U_ref F_g (H/350 ft)^(1/6), all velocities in the same units (TAS)."""
    return U_ref * F_g * (H / H_MAX) ** (1.0 / 6.0)


def one_minus_cos(H, V, U_ds):
    """Return w_g(t) for a gust of gradient H [m] at flight speed V [m/s]."""
    T_g = 2.0 * H / V

    def wg(t):
        t = np.asarray(t, dtype=float)
        val = 0.5 * U_ds * (1.0 - np.cos(np.pi * V * t / H))
        out = np.where((t >= 0.0) & (t <= T_g), val, 0.0)
        return out if out.ndim else float(out)

    wg.duration = T_g
    wg.peak = U_ds
    return wg
