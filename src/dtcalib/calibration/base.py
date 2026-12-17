"""Calibration Engine: strategy interface, parameter containers, registry.

Every calibration method is a subclass of :class:`CalibrationStrategy`.
The Simulation Runner / Experiment Runner only use this interface, so a
strategy can be replaced without touching data loading, SUMO control or
evaluation (requirement AC-06).

Life cycle of a strategy inside one experiment run::

    s = make_strategy(name, **params)
    s.initialize(context, history)          # once; history = calibration data only
    for k in replay steps:
        s.update(observed, simulated, state)    # online information
        upd = s.get_updated_parameters()        # -> ParameterUpdate for interval k
        runner.apply(upd); runner.step()
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np


@dataclass
class BoundaryDemand:
    """Demand on the corridor boundary for one interval."""
    entry: float                 # veh/h at mainline entry
    onramp: np.ndarray           # [G] veh/h
    beta: np.ndarray             # [G] off-ramp split ratios


@dataclass
class ParameterUpdate:
    """What a strategy asks the Simulation Runner to change for interval k."""
    demand: Optional[BoundaryDemand] = None
    calibrator_targets: Optional[Dict[str, dict]] = None   # det -> {flow, speed}
    edge_speeds: Optional[Dict[str, float]] = None          # edge -> max speed m/s
    vtype_params: Optional[Dict[str, float]] = None         # applied at start only
    info: Dict[str, object] = field(default_factory=dict)  # diagnostics for results


@dataclass
class StrategyContext:
    scenario: object               # dtcalib.scenario.Scenario
    mapping: object                # dtcalib.mapping.DetectorMapping
    interval_s: int
    latency: int
    tod_index: List[int]           # time-of-day slot of every replay step
    settings: Dict[str, object] = field(default_factory=dict)


@dataclass
class OnlineObservation:
    k: int
    newest_index: int
    flow_hist: np.ndarray          # [<=k-L+1, D] all observations visible so far
    speed_hist: np.ndarray


@dataclass
class SimulatedState:
    k: int
    flow_hist: np.ndarray          # [k, D] simulated detector flows so far
    speed_hist: np.ndarray


class CalibrationStrategy(abc.ABC):
    name: str = "abstract"
    needs_calibrators: bool = False

    def __init__(self, **params):
        self.params = dict(params)
        self._update: Optional[ParameterUpdate] = None

    @abc.abstractmethod
    def initialize(self, context: StrategyContext, history) -> None:
        """Prepare the strategy using *calibration* data only."""

    @abc.abstractmethod
    def update(self, observed: OnlineObservation, simulated: SimulatedState, current_state: dict) -> None:
        """Consume new information available before interval k."""

    def get_updated_parameters(self) -> ParameterUpdate:
        return self._update or ParameterUpdate()

    def initial_vtype(self) -> Optional[Dict[str, float]]:
        return None

    def describe(self) -> Dict[str, object]:
        return dict(name=self.name, params=self.params)


_REGISTRY: Dict[str, Callable[..., CalibrationStrategy]] = {}


def register(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        cls.name = name
        return cls
    return deco


def make_strategy(name: str, **params) -> CalibrationStrategy:
    if name not in _REGISTRY:
        raise KeyError(f"unknown calibration strategy '{name}', known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**params)


def available_strategies() -> List[str]:
    return sorted(_REGISTRY)


# --------------------------------------------------------------- utilities
def decompose_boundary_demand(y: np.ndarray, beta0: np.ndarray, r_max: float = 1800.0,
                              beta_max: float = 0.6) -> BoundaryDemand:
    """Flow-conservation consistent decomposition of detector flows.

    Detector flows ``y[0..G]`` along the corridor satisfy
    ``y[i+1] = y[i] * (1 - beta[i]) + r[i]`` where ``beta[i]`` is the off-ramp
    split after detector i and ``r[i]`` the on-ramp inflow before detector
    i+1.  One equation, two unknowns per gap: the a-priori split ``beta0`` is
    kept whenever it yields a feasible on-ramp flow ``0 <= r <= r_max``;
    otherwise the projection onto the feasible set is taken.
    """
    y = np.maximum(np.asarray(y, float), 0.0)
    G = len(y) - 1
    beta = np.array(beta0, float).copy()
    r = np.zeros(G)
    for i in range(G):
        up = max(y[i], 1e-6)
        r[i] = y[i + 1] - up * (1 - beta[i])
        if r[i] < 0:
            r[i] = 0.0
            beta[i] = min(beta_max, 1.0 - y[i + 1] / up)
            if beta[i] >= beta_max:
                r[i] = max(0.0, y[i + 1] - up * (1 - beta_max))
        elif r[i] > r_max:
            r[i] = r_max
            beta[i] = max(0.0, 1.0 - (y[i + 1] - r_max) / up)
    return BoundaryDemand(entry=float(y[0]), onramp=r, beta=beta)


def historical_profile(days_flow: List[np.ndarray], smooth: int = 3) -> np.ndarray:
    """Mean time-of-day profile over several days, centred moving average."""
    arr = np.nanmean(np.stack(days_flow), axis=0)
    if smooth > 1:
        k = np.ones(smooth) / smooth
        pad = smooth // 2
        ext = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
        arr = np.stack([np.convolve(ext[:, j], k, mode="valid") for j in range(arr.shape[1])], 1)
    return arr
