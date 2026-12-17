"""Unit tests of the components that do not need a running SUMO instance.

    PYTHONPATH=src python -m pytest -q tests
"""
import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from dtcalib.calibration import (available_strategies, decompose_boundary_demand, historical_profile,
                                 make_strategy)
from dtcalib.calibration.proposed.filters import AR1Params, ScalarKF, fit_ar1_moments
from dtcalib.evaluation import geh, rmse, rmspe
from dtcalib.experiments.runner import check_split
from dtcalib.mapping import DetectorMapping, MappingError
from dtcalib.observations import HistoricalReplay, ObservationSeries
from dtcalib.scenario import Scenario

ROOT = Path(__file__).resolve().parents[1]


def test_registry_contains_three_modes():
    assert {"uncalibrated", "sumo_calibrator", "proposed"} <= set(available_strategies())
    with pytest.raises(KeyError):
        make_strategy("does-not-exist")


def test_decomposition_conserves_flow():
    y = np.array([4000.0, 4300.0, 3900.0, 4500.0, 4400.0])
    d = decompose_boundary_demand(y, np.full(4, 0.08))
    x = d.entry
    for i in range(4):
        x = x * (1 - d.beta[i]) + d.onramp[i]
        assert x == pytest.approx(y[i + 1], rel=1e-9)
    assert (d.onramp >= 0).all() and (d.beta >= 0).all()


def test_decomposition_projects_infeasible_values():
    y = np.array([5000.0, 2000.0, 7000.0])
    d = decompose_boundary_demand(y, np.array([0.05, 0.05]), r_max=1800, beta_max=0.6)
    assert d.onramp[0] >= 0 and d.beta[0] <= 0.6
    assert d.onramp[1] <= 1800


def test_metrics():
    o = np.array([100.0, 200.0, 300.0])
    assert rmse(o, o) == 0
    assert rmspe(o, o * 1.1) == pytest.approx(10.0)
    assert geh(np.array([1000.0]), np.array([1000.0]))[0] == 0
    assert geh(np.array([1100.0]), np.array([1000.0]))[0] == pytest.approx(np.sqrt(2 * 100 ** 2 / 2100))


def test_ar1_identification_recovers_parameters():
    rng = np.random.default_rng(0)
    days = []
    for _ in range(30):
        x = np.zeros(300)
        for t in range(1, 300):
            x[t] = 0.8 * x[t - 1] + rng.normal(0, 0.1)
        days.append(x + rng.normal(0, 0.05, 300))
    p = fit_ar1_moments(days)
    assert p.phi == pytest.approx(0.8, abs=0.05)
    assert p.R == pytest.approx(0.05 ** 2, rel=0.3)


def test_kalman_reduces_noise():
    rng = np.random.default_rng(1)
    p = AR1Params(0.9, 0.01, 0.04)
    kf = ScalarKF(p)
    x, err_kf, err_raw = 0.0, [], []
    for _ in range(2000):
        x = 0.9 * x + rng.normal(0, 0.1)
        z = x + rng.normal(0, 0.2)
        err_kf.append(kf.step(z) - x)
        err_raw.append(z - x)
    assert np.std(err_kf) < np.std(err_raw)


def test_replay_respects_latency():
    ts = [dt.datetime(2016, 8, 1, 8, 0) + dt.timedelta(minutes=5 * k) for k in range(5)]
    s = ObservationSeries(ts, ["d"], np.arange(5.0)[:, None], np.ones((5, 1)))
    steps = list(HistoricalReplay(s, latency=2))
    assert steps[0]["flow"] is None and steps[1]["flow"] is None
    assert steps[4]["flow"][0] == 2.0


def test_split_must_be_disjoint():
    check_split(dict(calibration_days=["a"], validation_days=["b"], test_days=["c"], spsa_days=["a"]))
    with pytest.raises(ValueError):
        check_split(dict(calibration_days=["a"], validation_days=["b"], test_days=["a"]))


def test_mapping_is_valid_and_unique():
    sc = Scenario.load(ROOT)
    m = DetectorMapping.from_csv(sc.file("mapping"))
    rep = m.validate(sc.file("net"), sc.file("detectors_add"), sc.detectors)
    assert rep["detectors"] == 5
    with pytest.raises(MappingError):
        m.validate(sc.file("net"), sc.file("detectors_add"), ["UNKNOWN"])


def test_route_probabilities_sum_to_one():
    sc = Scenario.load(ROOT)
    probs = sc.route_probabilities(np.full(sc.n_gaps, 0.1))
    for o, pr in probs.items():
        assert sum(pr.values()) == pytest.approx(1.0)


def test_historical_profile_shape():
    days = [np.ones((10, 3)) * k for k in range(3)]
    p = historical_profile(days, smooth=3)
    assert p.shape == (10, 3) and np.allclose(p, 1.0)
