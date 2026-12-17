"""Simulation Runner: starts and controls SUMO through TraCI (or the
API-compatible libsumo), applies the parameter updates produced by a
calibration strategy and returns simulated detector characteristics.

The runner is strategy-agnostic: it only understands
:class:`~dtcalib.calibration.base.ParameterUpdate` (boundary demand,
calibrator targets, edge speeds, vehicle-type parameters).
"""
from __future__ import annotations

import os
import random
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..calibration.base import OnlineObservation, SimulatedState, StrategyContext
from ..mapping import DetectorMapping
from .diagnostics import read_diagnostics, add_demand_diagnostics


def _traci(use_libsumo: bool):
    if use_libsumo:
        import libsumo as tc  # noqa
    else:
        import traci as tc  # noqa
    return tc


def sumo_version() -> str:
    try:
        out = subprocess.run(["sumo", "--version"], capture_output=True, text=True).stdout
        return out.splitlines()[0].strip()
    except Exception:  # pragma: no cover
        return "unknown"


@dataclass
class RunOutput:
    sim_flow: np.ndarray
    sim_speed: np.ndarray
    info: List[dict] = field(default_factory=list)
    stats: Dict[str, object] = field(default_factory=dict)


class SimulationRunner:
    def __init__(self, scenario, mapping: DetectorMapping, interval_s: int = 300,
                 use_libsumo: bool = True, step_length: float = 0.5, time_to_teleport: int = 300,
                 depart_speed: str = "max", arrival_process: str = "regular",
                 action_step_length: float = 0.5):
        self.sc = scenario
        self.mapping = mapping
        self.dt = interval_s
        self.use_libsumo = use_libsumo
        self.step_length = step_length
        self.ttt = time_to_teleport
        self.depart_speed = depart_speed
        self.arrival_process = arrival_process
        self.action_step_length = float(action_step_length)
        for duration in (self.dt, self.action_step_length):
            if self.step_length <= 0 or duration <= 0 or not np.isclose(
                    duration / self.step_length, round(duration / self.step_length), atol=1e-9, rtol=0):
                raise ValueError("Replay and action steps must be positive multiples of the SUMO step")

    # ------------------------------------------------------------ helpers
    def _calibrator_file(self, begin_s: int) -> str:
        """Calibrators on every detector edge.  SUMO activates a calibrator only
        if it has at least one flow interval, therefore a dummy interval that
        ends at simulation begin is defined; real intervals are added online
        via ``calibrator.setFlow``."""
        fd, path = tempfile.mkstemp(suffix=".cal.add.xml")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("<additional>\n")
            for m in self.mapping.items:
                pos = max(1.0, m.position_m - 20.0)
                f.write(f'    <calibrator id="cal_{m.detector_id}" edge="{m.sumo_edge}" pos="{pos:.1f}" '
                        f'jamThreshold="0.5" output="{os.devnull}">\n'
                        f'        <flow begin="{begin_s - 100}" end="{begin_s}" route="cal_{m.detector_id}" '
                        f'vehsPerHour="0" type="car"/>\n    </calibrator>\n')
            f.write("</additional>\n")
        return path

    def _apply_vtype(self, tc, p: Dict[str, float]):
        if not p:
            return
        vt = "car"
        if "tau" in p: tc.vehicletype.setTau(vt, float(p["tau"]))
        if "minGap" in p: tc.vehicletype.setMinGap(vt, float(p["minGap"]))
        if "accel" in p: tc.vehicletype.setAccel(vt, float(p["accel"]))
        if "decel" in p: tc.vehicletype.setDecel(vt, float(p["decel"]))
        if "sigma" in p: tc.vehicletype.setImperfection(vt, float(p["sigma"]))
        if "speedFactor" in p: tc.vehicletype.setSpeedFactor(vt, float(p["speedFactor"]))
        if "speedDev" in p: tc.vehicletype.setSpeedDeviation(vt, float(p["speedDev"]))

    def _inject(self, tc, demand, t0: float, rng: random.Random, counter: List[int], scheduled_departures):
        G = self.sc.n_gaps
        rates = {"entry": demand.entry}
        for i in range(G):
            rates[f"on{i}"] = float(demand.onramp[i])
        probs = self.sc.route_probabilities(np.clip(demand.beta, 0.0, 0.95))
        n_added = 0
        for o, q in rates.items():
            exp_n = max(q, 0.0) * self.dt / 3600.0
            n = int(exp_n) + (1 if rng.random() < exp_n - int(exp_n) else 0)  # stochastic rounding
            routes = list(probs[o].keys())
            w = np.array(list(probs[o].values()))
            if n == 0:
                continue
            if self.arrival_process == "regular":
                # evenly spaced departures with random phase + proportional
                # (largest remainder) route allocation, randomly permuted
                phase = rng.random()
                deps = [t0 + (j + phase) * self.dt / n for j in range(n)]
                share = w / w.sum() * n
                cnt = np.floor(share).astype(int)
                rem = n - cnt.sum()
                frac = share - cnt
                for idx in np.argsort(-(frac + 1e-9 * np.array([rng.random() for _ in w])))[:rem]:
                    cnt[idx] += 1
                rlist = [r for r, c in zip(routes, cnt) for _ in range(c)]
                rng.shuffle(rlist)
            else:  # "random": uniform departure times, independent route draws
                deps = sorted(t0 + rng.random() * self.dt for _ in range(n))
                rlist = [rng.choices(routes, weights=list(w))[0] for _ in range(n)]
            for dep, rid in zip(deps, rlist):
                vehicle_id, depart = f"v{counter[0]}", f"{dep:.2f}"
                tc.vehicle.add(vehicle_id, rid, "car", depart=depart,
                               departLane="best", departSpeed=self.depart_speed)
                scheduled_departures[vehicle_id] = float(depart)
                counter[0] += 1
                n_added += 1
        return n_added

    def _read_detectors(self, tc):
        flows, speeds = [], []
        for d in self.sc.detectors:
            m = self.mapping.by_id[d]
            cnt = [tc.inductionloop.getLastIntervalVehicleNumber(lp) for lp in m.loops]
            spd = [tc.inductionloop.getLastIntervalMeanSpeed(lp) for lp in m.loops]
            q, v = DetectorMapping.aggregate(cnt, spd, self.dt)
            flows.append(q)
            speeds.append(v)
        return np.array(flows), np.array(speeds)

    # ---------------------------------------------------------------- run
    def run(self, strategy, ctx: StrategyContext, replay, begin_s: int, seed: int,
            warmup_intervals: int = 0) -> RunOutput:
        tc = _traci(self.use_libsumo)
        sc = self.sc
        adds = [sc.file("vtypes"), sc.file("detectors_add")]
        cal_file = None
        if strategy.needs_calibrators:
            cal_file = self._calibrator_file(begin_s)
            adds.append(cal_file)
        n = len(replay)
        if not 0 <= warmup_intervals < n:
            raise ValueError("Warmup must leave at least one evaluation interval")
        end_s = begin_s + n * self.dt
        warmup_end_s = begin_s + warmup_intervals * self.dt
        logs = tempfile.TemporaryDirectory(prefix="dtcalib_safety_")
        summary_path = Path(logs.name) / "summary.xml"
        collision_path = Path(logs.name) / "collisions.xml"
        statistic_path = Path(logs.name) / "statistics.xml"
        tripinfo_path = Path(logs.name) / "tripinfo.xml"
        cmd = ["sumo", "-n", sc.file("net"), "-r", sc.file("routes"), "-a", ",".join(adds),
               "--begin", str(begin_s), "--end", str(end_s + 1), "--step-length", str(self.step_length),
               "--seed", str(seed), "--time-to-teleport", str(self.ttt), "--no-step-log", "true",
               "--no-warnings", "true", "--duration-log.disable", "true", "--max-depart-delay", "900",
               "--default.action-step-length", str(self.action_step_length),
               "--step-method.ballistic", "false",
               "--collision.action", "teleport", "--collision.mingap-factor", "1",
               "--collision.check-junctions", "true",
               "--summary", str(summary_path), "--collision-output", str(collision_path),
               "--statistic-output", str(statistic_path),
               "--tripinfo-output", str(tripinfo_path),
               "--tripinfo-output.write-unfinished", "true",
               "--tripinfo-output.write-undeparted", "true"]
        started = False
        try:
            tc.start(cmd)
            started = True
            vt = strategy.initial_vtype()
            if vt:
                self._apply_vtype(tc, vt)
            tc.vehicletype.setActionStepLength("car", self.action_step_length)
            actual_action_step = tc.vehicletype.getActionStepLength("car")
            tau = tc.vehicletype.getTau("car")
            if not np.isclose(actual_action_step, self.action_step_length, atol=1e-9, rtol=0):
                raise ValueError("SUMO action step differs from the configured value")
            if tau + 1e-9 < max(self.step_length, actual_action_step):
                raise ValueError(f"Unsafe timing: tau={tau}, step={self.step_length}, action={actual_action_step}")
            rng = random.Random(seed)
            counter = [0]
            D = len(sc.detectors)
            sim_q = np.full((n, D), np.nan)
            sim_v = np.full((n, D), np.nan)
            obs_q = replay.series.flow
            obs_v = replay.series.speed
            infos, scheduled = [], dict(warmup=0, evaluation=0)
            scheduled_departures = {}
            pending_counts = dict(warmup=0, evaluation=0)
            default_speed = {}
            for step in replay:
                k = step["k"]
                j = step["newest_index"]
                t0 = begin_s + k * self.dt
                oo = OnlineObservation(k, j, obs_q[:j + 1] if j >= 0 else obs_q[:0],
                                       obs_v[:j + 1] if j >= 0 else obs_v[:0])
                ss = SimulatedState(k, sim_q[:k], sim_v[:k])
                strategy.update(oo, ss, dict(time=t0))
                upd = strategy.get_updated_parameters()
                if upd.demand is not None:
                    phase = "warmup" if k < warmup_intervals else "evaluation"
                    scheduled[phase] += self._inject(tc, upd.demand, t0, rng, counter, scheduled_departures)
                if upd.calibrator_targets:
                    for det, tg in upd.calibrator_targets.items():
                        tc.calibrator.setFlow(f"cal_{det}", float(t0), float(t0 + self.dt), float(tg["flow"]),
                                              float(tg["speed"]), "car", f"cal_{det}", "free", "max")
                if upd.edge_speeds:
                    for e, v in upd.edge_speeds.items():
                        if e not in default_speed:
                            default_speed[e] = tc.lane.getMaxSpeed(f"{e}_0")
                        tc.edge.setMaxSpeed(e, float(v))
                tc.simulationStep(float(t0 + self.dt))
                sim_q[k], sim_v[k] = self._read_detectors(tc)
                info = dict(upd.info)
                pending_ids = tc.simulation.getPendingVehicles()
                info["pending"] = len(pending_ids)
                pending_demand = sum(vehicle_id in scheduled_departures and
                                     scheduled_departures[vehicle_id] <= t0 + self.dt - self.step_length + 1e-9
                                     for vehicle_id in pending_ids)
                if k + 1 == warmup_intervals:
                    pending_counts["warmup"] = pending_demand
                if k + 1 == n:
                    pending_counts["evaluation"] = pending_demand
                infos.append(info)
            stats = dict(scheduled_by_injector=scheduled,
                         vehicles_left=tc.simulation.getMinExpectedNumber(),
                         step_length=self.step_length, action_step_length=actual_action_step, tau=tau)
            tc.close()
            started = False
            stats["diagnostics"] = read_diagnostics(
                summary_path, collision_path, statistic_path,
                begin_s, warmup_end_s, end_s, self.step_length)
            add_demand_diagnostics(stats["diagnostics"], tripinfo_path, scheduled_departures, pending_counts)
        finally:
            if started:
                tc.close()
            if cal_file:
                os.unlink(cal_file)
            logs.cleanup()
        return RunOutput(sim_q, sim_v, infos, stats)
