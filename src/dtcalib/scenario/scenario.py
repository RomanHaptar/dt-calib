"""Scenario / Network Module: loads a ready SUMO model of the studied section
and exposes its topology (origins, destinations, ramps, routes) to the
other modules.  The module does not build networks (OSM import is out of
scope); ``scripts/build_scenario.py`` documents how this one was produced.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np


@dataclass
class Scenario:
    root: Path
    desc: dict

    @classmethod
    def load(cls, root, path="scenario/scenario.json") -> "Scenario":
        root = Path(root)
        with open(root / path, encoding="utf-8") as f:
            desc = json.load(f)
        sc = cls(root, desc)
        for key in ("net", "routes", "vtypes", "detectors_add", "mapping"):
            if not (root / desc[key]).exists():
                raise FileNotFoundError(f"scenario file missing: {desc[key]}")
        return sc

    def file(self, key) -> str:
        return str(self.root / self.desc[key])

    @property
    def detectors(self) -> List[str]:
        return list(self.desc["detectors"])

    @property
    def n_gaps(self) -> int:
        return len(self.desc["diverges"])

    @property
    def origins(self) -> List[str]:
        return list(self.desc["origins"])

    @property
    def speed_limit(self) -> float:
        return float(self.desc["speed_limit_mps"])

    def route_probabilities(self, beta: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Route choice probabilities per origin given off-ramp split ratios.

        A vehicle that passes diverge ``i`` leaves the corridor with
        probability ``beta[i]``.  Origin ``entry`` passes diverges 0..G-1,
        origin ``on{i}`` (merges after diverge i) passes diverges i+1..G-1.
        """
        G = self.n_gaps
        out: Dict[str, Dict[str, float]] = {}
        for o in self.origins:
            first = 0 if o == "entry" else int(o[2:]) + 1
            p_stay, probs = 1.0, {}
            for i in range(first, G):
                probs[f"r_{o}_off{i}"] = p_stay * beta[i]
                p_stay *= 1.0 - beta[i]
            probs[f"r_{o}_exit"] = p_stay
            out[o] = probs
        return out
