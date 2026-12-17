"""Experiment A -- uncalibrated (initial) model.

Static a-priori demand: hourly-averaged historical counts of the
calibration days (piecewise-constant per hour), default SUMO driver
parameters, constant a-priori off-ramp splits.  No information from the
replayed measurements is used.
"""
from __future__ import annotations

import numpy as np

from .base import (CalibrationStrategy, ParameterUpdate, decompose_boundary_demand,
                   historical_profile, register)


@register("uncalibrated")
class UncalibratedStrategy(CalibrationStrategy):

    def initialize(self, context, history) -> None:
        self.ctx = context
        prof = historical_profile(history["flow"], smooth=1)
        steps_per_hour = int(3600 / context.interval_s)
        hourly = np.empty_like(prof)
        for s in range(0, len(prof), steps_per_hour):
            hourly[s:s + steps_per_hour] = np.nanmean(prof[s:s + steps_per_hour], axis=0)
        self.profile = hourly
        self.beta0 = np.full(context.scenario.n_gaps, float(self.params.get("beta0", 0.08)))

    def update(self, observed, simulated, current_state) -> None:
        k = observed.k
        d = decompose_boundary_demand(self.profile[k], self.beta0)
        self._update = ParameterUpdate(demand=d, info=dict(target_flow=self.profile[k].tolist()))
