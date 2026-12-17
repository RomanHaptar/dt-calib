"""Observation Data Module.

Responsibilities
----------------
1. read a long-format CSV of measurements
   (``timestamp, detector_id, traffic_flow[, mean_speed, occupancy, lane_id, ...]``);
2. clean it: duplicated rows, physically impossible values, gaps;
3. normalise units (flow -> veh/h, speed -> km/h) and resample to the
   replay interval;
4. provide time windows / days as dense arrays ``[T, D]``;
5. provide the *historical replay* -- sequential delivery of interval
   measurements "as if in real time", with configurable latency.

Only ``timestamp``, ``detector_id`` and ``traffic_flow`` are mandatory;
``mean_speed`` and any other column are optional.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

MPH_TO_KMH = 1.609344


@dataclass
class ObservationSeries:
    """Dense observations for one contiguous time window."""
    timestamps: List[dt.datetime]
    detectors: List[str]
    flow: np.ndarray                     # [T, D] veh/h
    speed: Optional[np.ndarray] = None   # [T, D] km/h (NaN if absent)
    interval_s: int = 300
    quality: Dict[str, float] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.timestamps)

    def slice(self, t_from: dt.datetime, t_to: dt.datetime) -> "ObservationSeries":
        idx = [k for k, t in enumerate(self.timestamps) if t_from <= t < t_to]
        sl = slice(idx[0], idx[-1] + 1)
        return ObservationSeries(self.timestamps[sl], self.detectors, self.flow[sl],
                                 None if self.speed is None else self.speed[sl], self.interval_s)


class ObservationDataModule:
    """Reads, cleans and normalises traffic measurements."""

    def __init__(self, path, detectors: List[str], interval_s: int = 300,
                 flow_unit: str = "veh_per_interval", speed_unit: str = "mph",
                 source_interval_s: int = 300, max_flow_vph_lane: float = 2600.0,
                 lanes: Optional[Dict[str, int]] = None, max_gap_intervals: int = 3):
        self.path = path
        self.detectors = list(detectors)
        self.interval_s = interval_s
        self.flow_unit = flow_unit
        self.speed_unit = speed_unit
        self.source_interval_s = source_interval_s
        self.max_flow_vph_lane = max_flow_vph_lane
        self.lanes = lanes or {d: 4 for d in detectors}
        self.max_gap = max_gap_intervals
        self.report: Dict[str, float] = {}
        self._df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ load
    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.path)
        required = {"timestamp", "detector_id", "traffic_flow"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"observation file lacks mandatory columns: {missing}")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df[df["detector_id"].isin(self.detectors)].copy()
        n0 = len(df)
        df = df.drop_duplicates(["timestamp", "detector_id"], keep="last")
        self.report["rows_read"] = n0
        self.report["duplicates_removed"] = n0 - len(df)
        if "mean_speed" not in df.columns:
            df["mean_speed"] = np.nan
        self._normalise(df)
        self._clean(df)
        self._df = df
        return df

    def _normalise(self, df: pd.DataFrame) -> None:
        if self.flow_unit == "veh_per_interval":
            df["traffic_flow"] = df["traffic_flow"].astype(float) * 3600.0 / self.source_interval_s
        elif self.flow_unit != "veh_per_hour":
            raise ValueError(self.flow_unit)
        if self.speed_unit == "mph":
            df["mean_speed"] = df["mean_speed"].astype(float) * MPH_TO_KMH
        elif self.speed_unit == "mps":
            df["mean_speed"] = df["mean_speed"].astype(float) * 3.6
        elif self.speed_unit != "kmh":
            raise ValueError(self.speed_unit)

    def _clean(self, df: pd.DataFrame) -> None:
        lanes = df["detector_id"].map(self.lanes).astype(float)
        bad_flow = (df["traffic_flow"] < 0) | (df["traffic_flow"] > self.max_flow_vph_lane * lanes)
        bad_speed = (df["mean_speed"] <= 0) | (df["mean_speed"] > 160)
        self.report["flow_outliers"] = int(bad_flow.sum())
        self.report["speed_outliers"] = int(bad_speed.sum())
        df.loc[bad_flow, "traffic_flow"] = np.nan
        df.loc[bad_speed, "mean_speed"] = np.nan

    # ----------------------------------------------------------- windows
    def window(self, t_from: dt.datetime, t_to: dt.datetime) -> ObservationSeries:
        if self._df is None:
            self.load()
        df = self._df
        sub = df[(df["timestamp"] >= t_from) & (df["timestamp"] < t_to)]
        idx = pd.date_range(t_from, t_to, freq=f"{self.interval_s}s", inclusive="left")
        flow = sub.pivot(index="timestamp", columns="detector_id", values="traffic_flow")
        speed = sub.pivot(index="timestamp", columns="detector_id", values="mean_speed")
        rule = f"{self.interval_s}s"
        if self.interval_s != self.source_interval_s:   # resample (mean rate)
            flow = flow.resample(rule).mean()
            speed = speed.resample(rule).mean()
        flow = flow.reindex(idx)[self.detectors]
        speed = speed.reindex(idx)[self.detectors]
        n_missing = int(flow.isna().sum().sum())
        flow = flow.interpolate(limit=self.max_gap, limit_direction="both")
        speed = speed.interpolate(limit=self.max_gap, limit_direction="both")
        q = {"missing_filled": n_missing, "remaining_nan": int(flow.isna().sum().sum())}
        return ObservationSeries([t.to_pydatetime() for t in idx], self.detectors,
                                 flow.to_numpy(float), speed.to_numpy(float), self.interval_s, q)

    def day_window(self, day: str, start: str, end: str) -> ObservationSeries:
        d = dt.datetime.strptime(day, "%Y-%m-%d")
        h0, m0 = map(int, start.split(":"))
        h1, m1 = map(int, end.split(":"))
        return self.window(d.replace(hour=h0, minute=m0), d.replace(hour=h1, minute=m1))

    def export_processed(self, out_path) -> None:
        if self._df is None:
            self.load()
        df = self._df.sort_values(["timestamp", "detector_id"])
        df.to_csv(out_path, index=False, float_format="%.2f")


class HistoricalReplay:
    """Sequential delivery of interval measurements as if they arrive online.

    At replay step ``k`` (simulation is about to compute interval ``k``) the
    consumer receives only measurements of intervals ``<= k - latency``.
    """

    def __init__(self, series: ObservationSeries, latency: int = 1):
        if latency < 0:
            raise ValueError("latency must be >= 0")
        self.series = series
        self.latency = latency

    def __len__(self) -> int:
        return self.series.n

    def available(self, k: int) -> int:
        """Index of the newest interval visible at step k (-1 if none)."""
        return k - self.latency

    def __iter__(self) -> Iterator[dict]:
        for k in range(self.series.n):
            j = self.available(k)
            yield dict(
                k=k,
                interval_start=self.series.timestamps[k],
                newest_index=j,
                flow=self.series.flow[j] if j >= 0 else None,
                speed=self.series.speed[j] if (j >= 0 and self.series.speed is not None) else None,
            )
