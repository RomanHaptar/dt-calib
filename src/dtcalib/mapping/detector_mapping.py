"""Detector Mapping.

Establishes a *one-to-one* correspondence between a real measurement point
(``detector_id``) and SUMO network elements: edge, lanes and E1 induction
loops.  The mapping is validated against the SUMO network and the
additional file with loops, so that a wrong id, a non-existent lane or a
loop placed outside the lane is detected before an experiment starts.

It also implements the *aggregation rule*: lane-level SUMO readings are
converted to the same quantity that the real station reports
(sum of lane flows, flow-weighted mean of lane speeds).
"""
from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


class MappingError(ValueError):
    pass


@dataclass(frozen=True)
class MappedDetector:
    detector_id: str
    sumo_edge: str
    position_m: float
    lanes: Tuple[str, ...]
    loops: Tuple[str, ...]


class DetectorMapping:
    def __init__(self, items: Sequence[MappedDetector]):
        self.items = list(items)
        self.by_id: Dict[str, MappedDetector] = {m.detector_id: m for m in self.items}
        self.loop_owner: Dict[str, str] = {lp: m.detector_id for m in self.items for lp in m.loops}

    @classmethod
    def from_csv(cls, path) -> "DetectorMapping":
        items = []
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                items.append(MappedDetector(r["detector_id"], r["sumo_edge"], float(r["position_m"]),
                                            tuple(r["lanes"].split(";")), tuple(r["sumo_loops"].split(";"))))
        return cls(items)

    @property
    def detector_ids(self) -> List[str]:
        return [m.detector_id for m in self.items]

    # ------------------------------------------------------------ validate
    def validate(self, net_file, loops_file, observed_ids: Sequence[str] = ()) -> Dict[str, int]:
        ids = [m.detector_id for m in self.items]
        if len(set(ids)) != len(ids):
            raise MappingError("duplicated detector_id in mapping")
        all_loops = [lp for m in self.items for lp in m.loops]
        if len(set(all_loops)) != len(all_loops):
            raise MappingError("one SUMO loop is mapped to several real detectors")
        lane_len = {}
        for ln in ET.parse(net_file).getroot().iter("lane"):
            lane_len[ln.get("id")] = float(ln.get("length"))
        loops = {e.get("id"): (e.get("lane"), float(e.get("pos")))
                 for e in ET.parse(loops_file).getroot().iter("inductionLoop")}
        for m in self.items:
            for lane in m.lanes:
                if lane not in lane_len:
                    raise MappingError(f"{m.detector_id}: lane {lane} not in network")
                if not lane.startswith(m.sumo_edge + "_"):
                    raise MappingError(f"{m.detector_id}: lane {lane} not on edge {m.sumo_edge}")
            for lp in m.loops:
                if lp not in loops:
                    raise MappingError(f"{m.detector_id}: loop {lp} not defined")
                lane, pos = loops[lp]
                if lane not in m.lanes:
                    raise MappingError(f"{m.detector_id}: loop {lp} lies on foreign lane {lane}")
                if not (0 <= pos <= lane_len[lane]):
                    raise MappingError(f"{m.detector_id}: loop {lp} position outside lane")
        unmapped = [d for d in observed_ids if d not in self.by_id]
        if unmapped:
            raise MappingError(f"observed detectors without mapping: {unmapped}")
        return dict(detectors=len(self.items), loops=len(all_loops))

    # ---------------------------------------------------------- aggregate
    @staticmethod
    def aggregate(counts: Sequence[float], speeds: Sequence[float], interval_s: float) -> Tuple[float, float]:
        """Lane readings -> (flow veh/h, flow-weighted mean speed km/h)."""
        n = float(sum(counts))
        flow = n * 3600.0 / interval_s
        if n <= 0:
            return flow, float("nan")
        sp = sum(c * max(s, 0.0) for c, s in zip(counts, speeds)) / n
        return flow, sp * 3.6
