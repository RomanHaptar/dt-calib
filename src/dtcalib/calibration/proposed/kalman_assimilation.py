"""Experiment C -- proposed method.

Two-loop calibration of the digital twin
=======================================

*Outer (offline) loop* -- simultaneous calibration of driver-behaviour
parameters of the SUMO vehicle type (tau, minGap, accel, sigma,
speedFactor) and of the gains of the inner loop (K_q, K_v) by SPSA on the
calibration days, model selection on validation days
(:mod:`dtcalib.calibration.proposed.spsa`).

*Inner (online) loop*, executed before every replay interval k:

1. **Profile-anchored state estimation.**  For every detector the deviation
   of the measured flow from its historical time-of-day profile
   (log-ratio) and of the measured speed (difference) is tracked by an
   AR(1) Kalman filter whose parameters (phi, Q, R) are identified from the
   calibration days by the method of moments.  With measurement latency L
   the filter yields the forecast for interval k from data up to k-L.
2. **Closed-loop tracking correction.**  The difference between what the
   twin was asked to reproduce in interval k-1 and what SUMO actually
   produced (insertion backlog, merging losses, speed-factor effects) is
   accumulated by an exponential integrator and added with gain K_q / K_v.
3. **Conservation-consistent demand allocation.**  Target detector flows
   are converted into boundary demand (mainline entry, on-ramp inflows,
   off-ramp split ratios) satisfying flow conservation between stations
   (:func:`decompose_boundary_demand`); vehicles are generated on proper
   O-D routes instead of being inserted/removed at the detector.
4. **Speed state control.**  Target speed is imposed on the detector edge
   as a virtual speed limit compensated by the calibrated speedFactor.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..base import (CalibrationStrategy, ParameterUpdate, decompose_boundary_demand,
                    historical_profile, register)
from .filters import ScalarKF, fit_ar1_moments

DEFAULT_THETA = dict(tau=1.0, minGap=2.5, accel=2.6, sigma=0.5, speedFactor=1.0,
                     K_q=0.5, K_v=0.5)
EPS = 30.0  # veh/h, stabilises the log-ratio for very low flows


@register("proposed")
class ProposedStrategy(CalibrationStrategy):
    """params: theta (dict) | theta_file (json); estimator: 'kalman'|'persistence';
    use_speed_control (bool); lam (integrator rate); beta0."""

    def initialize(self, context, history) -> None:
        self.ctx = context
        self.dets = context.scenario.detectors
        self.D = len(self.dets)
        theta = dict(DEFAULT_THETA)
        if self.params.get("theta_file"):
            with open(self.params["theta_file"], encoding="utf-8") as f:
                theta.update(json.load(f)["theta"])
        theta.update(self.params.get("theta", {}) or {})
        self.theta = theta
        self.estimator = self.params.get("estimator", "kalman")
        self.use_speed = bool(self.params.get("use_speed_control", True))
        self.lam = float(self.params.get("lam", 0.3))
        self.beta0 = np.full(context.scenario.n_gaps, float(self.params.get("beta0", 0.08)))
        self.L = context.latency

        self.hq = historical_profile(history["flow"], smooth=3)
        self.hv = historical_profile(history["speed"], smooth=3)
        # identification of the AR(1) deviation models on calibration days
        self.kq, self.kv, self.ar_params = [], [], {}
        for i, d in enumerate(self.dets):
            dq = [np.log((f[:, i] + EPS) / (self.hq[:, i] + EPS)) for f in history["flow"]]
            dv = [s[:, i] - self.hv[:, i] for s in history["speed"]]
            pq, pv = fit_ar1_moments(dq), fit_ar1_moments(dv)
            self.kq.append(ScalarKF(pq))
            self.kv.append(ScalarKF(pv))
            self.ar_params[d] = dict(flow=pq.as_dict(), speed=pv.as_dict())
        self.filtered_upto = -1
        self.Iq = np.zeros(self.D)
        self.Iv = np.zeros(self.D)
        self.pred_q, self.pred_v = {}, {}
        self.det_edges = [context.mapping.by_id[d].sumo_edge for d in self.dets]

    def initial_vtype(self):
        t = self.theta
        return dict(tau=t["tau"], minGap=t["minGap"], accel=t["accel"], sigma=t["sigma"],
                    speedFactor=t["speedFactor"])

    # ---------------------------------------------------------------- online
    def _estimate(self, observed, k):
        j = observed.newest_index
        if self.estimator == "persistence":
            if j < 0:
                return self.hq[k].copy(), self.hv[k].copy()
            q = np.where(np.isfinite(observed.flow_hist[j]), observed.flow_hist[j], self.hq[k])
            v = np.where(np.isfinite(observed.speed_hist[j]), observed.speed_hist[j], self.hv[k])
            return q, v
        # Kalman: assimilate every newly visible interval
        while self.filtered_upto < j:
            t = self.filtered_upto + 1
            for i in range(self.D):
                zq = np.log((observed.flow_hist[t, i] + EPS) / (self.hq[t, i] + EPS))
                zv = observed.speed_hist[t, i] - self.hv[t, i]
                self.kq[i].step(zq)
                self.kv[i].step(zv)
            self.filtered_upto = t
        h = k - self.filtered_upto           # forecast horizon (= latency)
        q = np.array([(self.hq[k, i] + EPS) * np.exp(self.kq[i].forecast(h)) - EPS for i in range(self.D)])
        v = np.array([self.hv[k, i] + self.kv[i].forecast(h) for i in range(self.D)])
        return np.maximum(q, 0.0), v

    def update(self, observed, simulated, current_state) -> None:
        k = observed.k
        q_hat, v_hat = self._estimate(observed, k)
        # closed-loop tracking correction with the twin's own output of k-1
        if k >= 1 and (k - 1) in self.pred_q:
            eq = self.pred_q[k - 1] - simulated.flow_hist[k - 1]
            ev = self.pred_v[k - 1] - simulated.speed_hist[k - 1]
            eq = np.where(np.isfinite(eq), eq, 0.0)
            ev = np.where(np.isfinite(ev), ev, 0.0)
            self.Iq = (1 - self.lam) * self.Iq + self.lam * eq
            self.Iv = (1 - self.lam) * self.Iv + self.lam * ev
        self.pred_q[k], self.pred_v[k] = q_hat, v_hat
        q_tgt = np.maximum(q_hat + self.theta["K_q"] * self.Iq, 0.0)
        v_tgt = v_hat + self.theta["K_v"] * self.Iv
        demand = decompose_boundary_demand(q_tgt, self.beta0)
        edge_speeds = None
        if self.use_speed:
            lim = self.ctx.scenario.speed_limit
            sf = self.theta["speedFactor"]
            edge_speeds = {e: float(np.clip(v / 3.6 / sf, 3.0, 1.4 * lim)) if np.isfinite(v) else lim
                           for e, v in zip(self.det_edges, v_tgt)}
        self._update = ParameterUpdate(demand=demand, edge_speeds=edge_speeds,
                                       info=dict(target_flow=q_tgt.tolist(), target_speed=v_tgt.tolist(),
                                                 est_flow=q_hat.tolist(), est_speed=v_hat.tolist()))

    def describe(self):
        return dict(name=self.name, params=self.params, theta=self.theta,
                    ar1=getattr(self, "ar_params", None), estimator=self.estimator)
