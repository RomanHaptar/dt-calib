"""Experiment Runner: automated, identical runs of different calibration
strategies (A/B/C and ablations) on the same scenario, dataset split,
time window, seeds and SUMO settings.  No manual editing of SUMO XML is
needed between modes -- the strategy is selected in the configuration.
"""
from __future__ import annotations

import copy
import datetime as dt
import itertools
import hashlib
import json
import multiprocessing as mp
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from .. import __version__
from ..calibration import StrategyContext, make_strategy
from ..evaluation import Evaluator
from ..mapping import DetectorMapping
from ..observations import HistoricalReplay, ObservationDataModule
from ..results import ResultsStore
from ..scenario import Scenario
from ..simulation import SimulationRunner, sumo_version
from ..simulation.diagnostics import simulation_validity, PROTOCOL_VERSION


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    for key, days in cfg["split"].items():          # YAML parses dates -> keep ISO strings
        cfg["split"][key] = [str(d) for d in days]
    return cfg


def check_split(split: dict) -> None:
    """Calibration, validation and test days must be disjoint (AC-09)."""
    cal, val, test = set(split["calibration_days"]), set(split["validation_days"]), set(split["test_days"])
    if cal & val or cal & test or val & test:
        raise ValueError("dataset split is not disjoint: "
                         f"cal&val={cal & val}, cal&test={cal & test}, val&test={val & test}")
    if not set(split.get("spsa_days", [])) <= cal:
        raise ValueError("SPSA days must be a subset of the calibration days")


class ExperimentRunner:
    def __init__(self, cfg: dict, root: Optional[Path] = None):
        self.cfg = cfg
        self.root = Path(root or Path(cfg["_config_path"]).resolve().parents[1])
        check_split(cfg["split"])
        self.sc = Scenario.load(self.root, cfg["scenario"])
        self.mapping = DetectorMapping.from_csv(self.sc.file("mapping"))
        self.interval = int(cfg["interval_s"])
        ds = cfg["dataset"]
        self.odm = ObservationDataModule(self.root / ds["path"], self.sc.detectors, self.interval,
                                         ds.get("flow_unit", "veh_per_hour"), ds.get("speed_unit", "kmh"),
                                         ds.get("source_interval_s", self.interval),
                                         lanes={d: self.sc.desc["main_lanes"] for d in self.sc.detectors})
        self.evaluator = Evaluator(self.interval, cfg["metrics"]["rmspe_floor"], cfg["metrics"]["geh_threshold"])
        self.store = ResultsStore(self.root / cfg.get("results_dir", "results"), cfg["experiment_id"])
        self._hist_cache = None
        self.protocol_config = {k: v for k, v in cfg.items() if not k.startswith("_")}
        self.protocol_id = hashlib.sha256(json.dumps(
            self.protocol_config, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------ data
    def _window(self, day: str):
        w = self.cfg["window"]
        return self.odm.day_window(day, w["start"], w["end"])

    def history(self) -> Dict[str, List[np.ndarray]]:
        """Observations of the *calibration* days (the only data strategies may learn from)."""
        if self._hist_cache is None:
            obs = [self._window(d) for d in self.cfg["split"]["calibration_days"]]
            self._hist_cache = dict(flow=[o.flow for o in obs], speed=[o.speed for o in obs],
                                    days=self.cfg["split"]["calibration_days"])
        return self._hist_cache

    def validate_inputs(self) -> dict:
        self.odm.load()
        rep = self.mapping.validate(self.sc.file("net"), self.sc.file("detectors_add"), self.sc.detectors)
        rep.update(self.odm.report)
        return rep

    # ------------------------------------------------------------------- run
    def run_one(self, key: str, day: str, seed: int, latency: Optional[int] = None,
                strategy_override: Optional[dict] = None, save: bool = True, tag: str = "") -> dict:
        scfg = copy.deepcopy(strategy_override or self.cfg["strategies"][key])
        lat = int(self.cfg["replay"]["latency"] if latency is None else latency)
        obs = self._window(day)
        replay = HistoricalReplay(obs, latency=lat)
        params = dict(scfg.get("params", {}) or {})
        if params.get("theta_file"):
            params["theta_file"] = str(self.root / params["theta_file"])
            with open(params["theta_file"], encoding="utf-8") as f:
                calibration = json.load(f)
            if calibration.get("protocol_id") != self.protocol_id:
                raise ValueError("theta_file belongs to a different experiment protocol; recalibrate")
        strat = make_strategy(scfg["strategy"], **params)
        ctx = StrategyContext(self.sc, self.mapping, self.interval, lat, list(range(obs.n)))
        strat.initialize(ctx, self.history())
        sumo_cfg = self.cfg.get("sumo", {})
        runner = SimulationRunner(self.sc, self.mapping, self.interval,
                                  use_libsumo=sumo_cfg.get("use_libsumo", True),
                                  step_length=sumo_cfg.get("step_length", 0.5),
                                  action_step_length=sumo_cfg.get("action_step_length", 0.5),
                                  time_to_teleport=sumo_cfg.get("time_to_teleport", 300),
                                  arrival_process=sumo_cfg.get("arrival_process", "regular"))
        h, m = map(int, self.cfg["window"]["start"].split(":"))
        t_start = time.time()
        w0 = int(self.cfg["window"]["warmup_intervals"])
        out = runner.run(strat, ctx, replay, begin_s=h * 3600 + m * 60, seed=seed,
                         warmup_intervals=w0)
        wall = time.time() - t_start
        quality = simulation_validity(out.stats["diagnostics"], self.cfg["simulation_validity"])
        ev = slice(w0, obs.n)
        metrics = self.evaluator.evaluate(obs.flow[ev], out.sim_flow[ev], obs.speed[ev], out.sim_speed[ev],
                                          self.sc.detectors)
        obj = self.evaluator.objective(obs.flow[ev], out.sim_flow[ev], obs.speed[ev], out.sim_speed[ev])
        meta = dict(
            experiment_id=self.cfg["experiment_id"], strategy_key=key, strategy=strat.describe(),
            scenario=self.sc.desc["name"], dataset=self.cfg["dataset"]["path"], day=day,
            time_interval=dict(start=self.cfg["window"]["start"], end=self.cfg["window"]["end"],
                               warmup_intervals=w0, interval_s=self.interval),
            latency_intervals=lat, seed=seed, sumo_version=sumo_version(), dtcalib_version=__version__,
            python=platform.python_version(), metric_settings=self.cfg["metrics"],
            split=self.cfg["split"], wall_time_s=round(wall, 1), sim_stats=out.stats,
            simulation_validity=quality, protocol_version=PROTOCOL_VERSION,
            protocol_id=self.protocol_id, protocol_config=self.protocol_config,
            created=dt.datetime.now().isoformat(timespec="seconds"), objective=obj, tag=tag)
        rec = dict(meta=meta, metrics=metrics)
        if save:
            self.store.save_run(rec, obs, out, self.sc.detectors)
        return rec

    def run_many(self, keys: List[str], days: List[str], seeds: List[int], latency: Optional[int] = None,
                 processes: int = 2, tag: str = "") -> List[dict]:
        jobs = [(k, d, s, latency, tag) for k, d, s in itertools.product(keys, days, seeds)]
        if processes <= 1:
            return [self.run_one(k, d, s, lat, tag=tg) for k, d, s, lat, tg in jobs]
        ctx = mp.get_context()
        with ctx.Pool(processes, maxtasksperchild=1) as pool:
            res = pool.starmap(_job, [(self.cfg, str(self.root)) + j for j in jobs], chunksize=1)
        return res


def _job(cfg, root, key, day, seed, latency, tag):
    er = ExperimentRunner(cfg, Path(root))
    r = er.run_one(key, day, seed, latency, tag=tag)
    m = r["metrics"]
    print(f"[{key} {day} s{seed} L{r['meta']['latency_intervals']}] flowRMSE={m['flow_rmse']:.0f} "
          f"RMSPE={m['flow_rmspe']:.1f}% GEH<5={m['geh_lt5_pct']:.0f}% vMAE={m['speed_mae']:.1f} "
          f"valid={r['meta']['simulation_validity']['valid']} ({r['meta']['wall_time_s']}s)", flush=True)
    if not r["meta"]["simulation_validity"]["valid"]:
        print("  " + "; ".join(r["meta"]["simulation_validity"]["reasons"]), flush=True)
    return r