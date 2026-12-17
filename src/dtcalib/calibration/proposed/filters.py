"""Scalar AR(1)+noise Kalman filter with method-of-moments identification.

Model of the deviation of a measured quantity from its historical
time-of-day profile::

    x_t = phi * x_{t-1} + w_t,      w ~ N(0, Q)       (state: true deviation)
    z_t = x_t + v_t,                v ~ N(0, R)       (measured deviation)

For this model the autocovariances of z are
``g0 = s2 + R``, ``g1 = phi*s2``, ``g2 = phi^2*s2`` with ``s2 = Q/(1-phi^2)``,
hence ``phi = g2/g1``, ``s2 = g1/phi``, ``R = g0 - s2``, ``Q = s2 (1-phi^2)``.
The parameters are identified on calibration days only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class AR1Params:
    phi: float
    Q: float
    R: float

    def as_dict(self):
        return dict(phi=round(self.phi, 4), Q=float(f"{self.Q:.5g}"), R=float(f"{self.R:.5g}"))


def fit_ar1_moments(series_days: List[np.ndarray], phi_bounds=(0.2, 0.98)) -> AR1Params:
    """Fit AR(1)+white-noise model to deviation series of several days."""
    num = {0: 0.0, 1: 0.0, 2: 0.0}
    cnt = {0: 0, 1: 0, 2: 0}
    allv = np.concatenate([s[np.isfinite(s)] for s in series_days])
    mu = float(np.mean(allv)) if len(allv) else 0.0
    for s in series_days:
        z = s - mu
        for lag in (0, 1, 2):
            a, b = z[lag:], z[:len(z) - lag]
            m = np.isfinite(a) & np.isfinite(b)
            num[lag] += float(np.sum(a[m] * b[m]))
            cnt[lag] += int(m.sum())
    g = {lag: num[lag] / max(cnt[lag], 1) for lag in num}
    if g[1] <= 1e-12:
        return AR1Params(phi_bounds[0], 1e-6, max(g[0], 1e-6))
    phi = float(np.clip(g[2] / g[1], *phi_bounds))
    s2 = min(g[1] / phi, 0.95 * g[0])
    R = max(g[0] - s2, 0.05 * g[0])
    Q = s2 * (1 - phi ** 2)
    return AR1Params(phi, Q, R)


class ScalarKF:
    def __init__(self, p: AR1Params, x0: float = 0.0):
        self.p = p
        self.x = x0
        self.P = p.Q / max(1 - p.phi ** 2, 1e-6)

    def step(self, z: float) -> float:
        """One predict+update step with measurement z (NaN -> predict only)."""
        x_pred = self.p.phi * self.x
        P_pred = self.p.phi ** 2 * self.P + self.p.Q
        if np.isfinite(z):
            K = P_pred / (P_pred + self.p.R)
            self.x = x_pred + K * (z - x_pred)
            self.P = (1 - K) * P_pred
        else:
            self.x, self.P = x_pred, P_pred
        return self.x

    def forecast(self, h: int) -> float:
        return (self.p.phi ** h) * self.x
