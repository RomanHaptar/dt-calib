"""Experiment B -- existing baseline: standard SUMO Calibrator.

The approach mirrors the common practice (SUMO ``<calibrator>`` objects and
the DT-GM-like "measure -> force" loop): a calibrator is placed on the edge
of every mapped detector; for each replay interval its target flow
(``vehsPerHour``) and speed are set via TraCI to the newest *available*
measurement of that detector, i.e. the value of interval ``k - latency``
(persistence).  The calibrator inserts or removes vehicles and sets the
edge speed so that the passing traffic matches the target.

Background demand is the same historical 5-min profile used by the
proposed method (so that B vs C differ only in the calibration logic).
"""
from __future__ import annotations

import numpy as np

from ..base import (CalibrationStrategy, ParameterUpdate, decompose_boundary_demand,
                    historical_profile, register)


@register("sumo_calibrator")
class SumoCalibratorStrategy(CalibrationStrategy):
    needs_calibrators = True

    def initialize(self, context, history) -> None:
        self.ctx = context
        self.dets = context.scenario.detectors
        self.profile = historical_profile(history["flow"], smooth=3)
        self.sprofile = historical_profile(history["speed"], smooth=3)
        self.beta0 = np.full(context.scenario.n_gaps, float(self.params.get("beta0", 0.08)))
        self.use_speed = bool(self.params.get("use_speed", True))

    def update(self, observed, simulated, current_state) -> None:
        k, j = observed.k, observed.newest_index
        base = self.profile[k]
        if j >= 0:
            tq = observed.flow_hist[j]
            tv = observed.speed_hist[j]
        else:
            tq, tv = base, self.sprofile[k]
        demand = decompose_boundary_demand(base, self.beta0)
        targets = {}
        for i, d in enumerate(self.dets):
            q = float(tq[i]) if np.isfinite(tq[i]) else float(base[i])
            v = float(tv[i]) / 3.6 if (self.use_speed and np.isfinite(tv[i])) else -1.0
            targets[d] = dict(flow=max(q, 0.0), speed=v)
        self._update = ParameterUpdate(demand=demand, calibrator_targets=targets,
                                       info=dict(target_flow=[t["flow"] for t in targets.values()],
                                                 target_speed=[t["speed"] * 3.6 for t in targets.values()]))
