"""Results Module: stores run parameters, metrics, time series and builds
aggregated tables.  Every run is saved together with the full experiment
configuration, the calibrated parameters and software versions (AC-11).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


class ResultsStore:
    def __init__(self, base: Path, experiment_id: str):
        self.base = Path(base)
        self.exp = experiment_id
        for sub in ("raw", "metrics", "figures"):
            (self.base / sub).mkdir(parents=True, exist_ok=True)

    def run_dir(self, key: str) -> Path:
        p = self.base / "raw" / self.exp / key
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save_run(self, rec: dict, obs, out, detectors: List[str]) -> Path:
        m = rec["meta"]
        stem = f"{m['day']}_s{m['seed']}_L{m['latency_intervals']}{('_' + m['tag']) if m.get('tag') else ''}"
        d = self.run_dir(m["strategy_key"])
        with open(d / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(_clean(rec), f, indent=1, ensure_ascii=False)
        with open(d / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "detector_id", "obs_flow", "sim_flow", "obs_speed", "sim_speed",
                        "target_flow", "target_speed"])
            for k, ts in enumerate(obs.timestamps):
                info = out.info[k] if k < len(out.info) else {}
                tf = info.get("target_flow")
                tv = info.get("target_speed")
                for i, det in enumerate(detectors):
                    w.writerow([ts.strftime("%Y-%m-%d %H:%M"), det, f"{obs.flow[k, i]:.1f}",
                                f"{out.sim_flow[k, i]:.1f}", f"{obs.speed[k, i]:.2f}",
                                f"{out.sim_speed[k, i]:.2f}",
                                "" if tf is None else f"{tf[i]:.1f}",
                                "" if tv is None else f"{tv[i]:.2f}"])
        return d / f"{stem}.json"

    # --------------------------------------------------------- aggregation
    def load_runs(self, tag_filter=None) -> List[dict]:
        recs = []
        for p in sorted((self.base / "raw" / self.exp).glob("*/*.json")):
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            if tag_filter is not None and r["meta"].get("tag", "") != tag_filter:
                continue
            recs.append(r)
        return recs

    def runs_table(self, recs: Iterable[dict]) -> pd.DataFrame:
        rows = []
        for r in recs:
            m, x = r["meta"], r["metrics"]
            rows.append(dict(strategy=m["strategy_key"], day=m["day"], seed=m["seed"],
                             latency=m["latency_intervals"], tag=m.get("tag", ""),
                             **{k: v for k, v in x.items() if k != "per_detector"}))
        return pd.DataFrame(rows)

    def per_detector_table(self, recs: Iterable[dict]) -> pd.DataFrame:
        rows = []
        for r in recs:
            m = r["meta"]
            for det, x in r["metrics"]["per_detector"].items():
                rows.append(dict(strategy=m["strategy_key"], day=m["day"], seed=m["seed"],
                                 latency=m["latency_intervals"], detector=det, **x))
        return pd.DataFrame(rows)
