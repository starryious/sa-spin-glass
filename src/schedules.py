"""Cooling schedules.  Index k in Z_+ is the stage; stage k runs L proposals
at temperature T_k.  Horizon-dependent families are parametrised by their end
points (T0, Tf) over K stages so that families can be compared fairly."""
import numpy as np


def constant(T, K):
    return np.full(K, float(T))


def logarithmic(c, K, b=2.0):
    """Hajek / Chang (2.20):  T_k = c / log(k + b)."""
    return c / np.log(np.arange(K) + b)


def geometric(T0, Tf, K):
    """Kirkpatrick et al.: T_k = T0 a^k, a = (Tf/T0)^(1/(K-1))."""
    return T0 * (Tf / T0) ** (np.arange(K) / max(K - 1, 1))


def linear(T0, Tf, K):
    return T0 + (Tf - T0) * np.arange(K) / max(K - 1, 1)


def lundy_mees(T0, Tf, K):
    """T_{k+1} = T_k / (1 + b T_k), i.e. 1/T_k linear in k."""
    b = (1.0 / Tf - 1.0 / T0) / max(K - 1, 1)
    return T0 / (1.0 + b * T0 * np.arange(K))


FAMILIES = {
    "constant": (constant, 1),
    "logarithmic": (logarithmic, 1),
    "geometric": (geometric, 2),
    "linear": (linear, 2),
    "lundy_mees": (lundy_mees, 2),
}
