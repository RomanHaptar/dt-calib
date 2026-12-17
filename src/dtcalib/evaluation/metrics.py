"""Evaluation Module: comparison of observed and simulated characteristics.

Flow metrics:  RMSE [veh/h], RMSPE [%] (with a floor on the denominator to
avoid the near-zero-flow problem of MAPE), MAE [veh/h], GEH statistics
on hourly volumes (mean GEH and share of hours with GEH < 5).
Speed metrics: MAE and RMSE [km/h].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


def _mask(o, s):
    return np.isfinite(o) & np.isfinite(s)


def rmse(o, s) -> float:
    m = _mask(o, s)
    return float(np.sqrt(np.mean((s[m] - o[m]) ** 2))) if m.any() else float("nan")


def mae(o, s) -> float:
    m = _mask(o, s)
    return float(np.mean(np.abs(s[m] - o[m]))) if m.any() else float("nan")


def rmspe(o, s, floor: float = 100.0) -> float:
    """Root mean square percentage error, denominator max(o, floor)."""
    m = _mask(o, s)
    den = np.maximum(o[m], floor)
    return float(100 * np.sqrt(np.mean(((s[m] - o[m]) / den) ** 2))) if m.any() else float("nan")


def geh(M, C):
    """GEH for hourly volumes M (model) and C (counts)."""
    M, C = np.asarray(M, float), np.asarray(C, float)
    return np.sqrt(2 * (M - C) ** 2 / np.maximum(M + C, 1e-9))


def hourly(x: np.ndarray, steps_per_hour: int) -> np.ndarray:
    """Hourly volumes (veh) from rates (veh/h) of sub-hourly intervals [T, D]."""
    T = (x.shape[0] // steps_per_hour) * steps_per_hour
    return x[:T].reshape(-1, steps_per_hour, *x.shape[1:]).mean(axis=1)


def geh_share(o, s, steps_per_hour: int, thr: float = 5.0):
    g = geh(hourly(s, steps_per_hour), hourly(o, steps_per_hour))
    g = g[np.isfinite(g)]
    return float(np.mean(g)), float(100 * np.mean(g < thr))


@dataclass
class Evaluator:
    interval_s: int = 300
    rmspe_floor: float = 100.0
    geh_threshold: float = 5.0

    def evaluate(self, obs_q, sim_q, obs_v=None, sim_v=None, detectors=None) -> Dict[str, object]:
        sph = int(3600 / self.interval_s)
        res: Dict[str, object] = {}
        res["flow_rmse"] = rmse(obs_q, sim_q)
        res["flow_rmspe"] = rmspe(obs_q, sim_q, self.rmspe_floor)
        res["flow_mae"] = mae(obs_q, sim_q)
        res["geh_mean"], res["geh_lt5_pct"] = geh_share(obs_q, sim_q, sph, self.geh_threshold)
        if obs_v is not None and sim_v is not None:
            res["speed_mae"] = mae(obs_v, sim_v)
            res["speed_rmse"] = rmse(obs_v, sim_v)
        if detectors is not None:
            per = {}
            for i, d in enumerate(detectors):
                r = dict(flow_rmse=rmse(obs_q[:, i], sim_q[:, i]),
                         flow_rmspe=rmspe(obs_q[:, i], sim_q[:, i], self.rmspe_floor))
                gm, gs = geh_share(obs_q[:, [i]], sim_q[:, [i]], sph, self.geh_threshold)
                r["geh_mean"], r["geh_lt5_pct"] = gm, gs
                if obs_v is not None and sim_v is not None:
                    r["speed_mae"] = mae(obs_v[:, i], sim_v[:, i])
                    r["speed_rmse"] = rmse(obs_v[:, i], sim_v[:, i])
                per[d] = r
            res["per_detector"] = per
        return res

    def objective(self, obs_q, sim_q, obs_v, sim_v, w_speed: float = 1.0) -> float:
        """Scalar calibration objective: normalised RMSE of flow + speed."""
        jq = rmse(obs_q, sim_q) / max(np.nanmean(obs_q), 1e-6)
        jv = rmse(obs_v, sim_v) / max(np.nanmean(obs_v), 1e-6)
        return float(jq + w_speed * jv)
