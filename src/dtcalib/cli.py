"""Command line interface.

    python -m dtcalib validate   -c configs/experiment.yaml
    python -m dtcalib prepare    -c configs/experiment.yaml
    python -m dtcalib calibrate  -c configs/experiment.yaml          # SPSA (outer loop of C)
    python -m dtcalib run        -c configs/experiment.yaml --set test --strategies A_uncalibrated B_sumo_calibrator C_proposed
    python -m dtcalib report     -c configs/experiment.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments import ExperimentRunner, load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dtcalib")
    ap.add_argument("command", choices=["validate", "prepare", "calibrate", "run", "report"])
    ap.add_argument("-c", "--config", default="configs/experiment.yaml")
    ap.add_argument("--set", default="test", choices=["calibration", "validation", "test"])
    ap.add_argument("--strategies", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--latency", type=int)
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    er = ExperimentRunner(cfg)

    if a.command == "validate":
        print(json.dumps(er.validate_inputs(), indent=1))
    elif a.command == "prepare":
        rep = er.validate_inputs()
        er.odm.export_processed(er.root / "data/processed/observations.csv")
        (er.root / "data/splits").mkdir(parents=True, exist_ok=True)

        with open(
                er.root / "data/splits/split.json",
                "w",
                encoding="utf-8",
        ) as f:
            json.dump(cfg["split"], f, indent=1)
        print(json.dumps(rep, indent=1))
    elif a.command == "calibrate":
        from .calibration.proposed.kalman_assimilation import DEFAULT_THETA
        from .calibration.proposed.spsa import SPSACalibrator
        res = SPSACalibrator(cfg, er.root, a.processes).run(dict(DEFAULT_THETA))
        print(json.dumps(res, indent=1))
    elif a.command == "run":
        days = cfg["split"][f"{a.set}_days"]
        keys = a.strategies or list(cfg["strategies"])
        seeds = a.seeds or cfg["seeds"]
        er.run_many(keys, days, seeds, a.latency, a.processes, a.tag)
    elif a.command == "report":
        from .results.report import build_report
        build_report(er)


if __name__ == "__main__":
    main()
