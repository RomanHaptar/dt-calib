"""Outer (offline) loop of the proposed method: SPSA calibration.

Simultaneous Perturbation Stochastic Approximation (Spall, 1992) minimises
the calibration objective

    J(theta) = mean_{d in SPSA days} [ nRMSE_flow(d; theta) + nRMSE_speed(d; theta) ]

where each evaluation is a full closed-loop run of the proposed strategy
on a *calibration* day.  theta is normalised to the unit box.  Common
random numbers (same SUMO seed for theta+ and theta-) reduce the variance
of the gradient estimate.  Every ``validate_every`` iterations the current
iterate is evaluated on *validation* days; the iterate with the best
validation objective is returned (early stopping / model selection).
Test days are never touched here.
"""
from __future__ import annotations

"""Offline SPSA: finite feasibility score, selection of admissible iterates."""

import copy
import csv
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from ...results.store import _clean


def feasibility_score(objective, valid, violation):
    if objective is None or not np.isfinite(objective) or objective < 0:
        return 2.0
    return float(objective / (1 + objective) if valid else 1 + violation / (1 + violation))


def _eval_job(cfg, root, theta, day, seed):
    from dtcalib.experiments.runner import ExperimentRunner

    er = ExperimentRunner(cfg, Path(root))
    base = copy.deepcopy(cfg["strategies"]["C_proposed"])
    base["params"].pop("theta_file", None)
    base["params"]["theta"] = theta
    rec = er.run_one("spsa", day, seed, strategy_override=base, save=False)
    quality = copy.deepcopy(rec["meta"]["simulation_validity"])
    objective = rec["meta"]["objective"]
    if not np.isfinite(objective) or objective < 0:
        quality["valid"] = False
        quality["reasons"].append("Non-finite or negative objective")
    # All admissible scores are < 1; all inadmissible scores are >= 1.
    # This keeps finite SPSA gradients and avoids trading collisions for RMSE.
    violation = 0.0
    for phase in rec["meta"]["sim_stats"]["diagnostics"]["phases"].values():
        for key in ("collisions", "teleports", "demand_discarded", "demand_waiting_end"):
            limit = cfg["simulation_validity"]["max_" + key]
            if limit is not None:
                violation += max(0, phase[key] - limit)
    score = feasibility_score(objective, quality["valid"], violation)
    return dict(day=day, seed=seed, theta=theta, J=objective, score=float(score),
                quality=quality, violation=violation, flow_rmse=rec["metrics"]["flow_rmse"],
                speed_mae=rec["metrics"]["speed_mae"],
                diagnostics=rec["meta"]["sim_stats"]["diagnostics"])


class SPSACalibrator:
    def __init__(self, cfg: dict, root: Path, processes: int = 2):
        self.cfg = cfg
        self.root = Path(root)
        self.s = cfg["spsa"]
        self.names = list(self.s["bounds"])
        self.lo = np.array([self.s["bounds"][n][0] for n in self.names], float)
        self.hi = np.array([self.s["bounds"][n][1] for n in self.names], float)
        self.processes = int(processes)
        if self.processes < 1 or np.any(self.hi <= self.lo):
            raise ValueError("Positive process count and nonempty parameter bounds are required")
        timing = cfg["sumo"]
        if self.s["bounds"]["tau"][0] < max(timing["step_length"], timing["action_step_length"]):
            raise ValueError("The lower tau bound is below a simulation/action step")
        self.evaluations_path = None

    def to_theta(self, u):
        x = self.lo + np.clip(u, 0, 1) * (self.hi - self.lo)
        return {n: float(round(v, 4)) for n, v in zip(self.names, x)}

    def to_u(self, theta):
        return (np.array([theta[n] for n in self.names], float) - self.lo) / (self.hi - self.lo)

    def _evaluate(self, pool, thetas, days, seed):
        jobs = [(self.cfg, str(self.root), theta, day, seed) for theta in thetas for day in days]
        records = pool.starmap(_eval_job, jobs, chunksize=1)
        if self.evaluations_path is not None:
            with open(self.evaluations_path, "a", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(_clean(record), ensure_ascii=False, allow_nan=False) + "\n")
        out = []
        for i in range(len(thetas)):
            chunk = records[i * len(days):(i + 1) * len(days)]
            def mean(key):
                values = [r[key] for r in chunk]
                return float(np.mean(values)) if np.isfinite(values).all() else None
            objective = mean("J")
            valid = all(r["quality"]["valid"] for r in chunk)
            violation = sum(r["violation"] for r in chunk)
            out.append(dict(J=objective, score=feasibility_score(objective, valid, violation),
                            valid=valid,
                            reasons=[f"{r['day']}: {reason}" for r in chunk for reason in r["quality"]["reasons"]],
                            flow_rmse=mean("flow_rmse"), speed_mae=mean("speed_mae")))
        return out

    def run(self, theta0):
        from dtcalib.experiments.runner import ExperimentRunner

        er = ExperimentRunner(self.cfg, self.root)
        s = self.s
        rng = np.random.default_rng(s["seed"])
        u = self.to_u(theta0)
        if ((u < 0) | (u > 1)).any():
            raise ValueError("theta0 is outside the configured parameter bounds")
        days = self.cfg["split"]["spsa_days"]
        vdays = self.cfg["split"]["validation_days"]
        seed = int(s["sim_seed"])
        out_path = self.root / s["output"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path = out_path.with_name("spsa_trace.csv")
        self.evaluations_path = out_path.with_name("spsa_evaluations.jsonl")
        if any(p.exists() for p in (out_path, trace_path, self.evaluations_path)):
            raise FileExistsError("Calibration outputs already exist. Use a new results directory or archive them first")
        trace, validation_history = [], []
        best, a = None, None
        t_start = time.time()

        def save_trace():
            with open(trace_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(trace[0]))
                writer.writeheader()
                writer.writerows(trace)

        # Explicit spawn also exercises the Windows execution model on Linux.
        ctx = mp.get_context("spawn")
        with ctx.Pool(self.processes, maxtasksperchild=1) as pool:
            def validate(iteration, uu):
                nonlocal best
                theta = self.to_theta(uu)
                training = self._evaluate(pool, [theta], days, seed)[0]
                validation = self._evaluate(pool, [theta], vdays, seed)[0]
                feasible = training["valid"] and validation["valid"]
                record = dict(iteration=iteration, theta=theta, feasible=feasible,
                              J_train=training["J"], J_val=validation["J"],
                              flow_rmse_val=validation["flow_rmse"],
                              speed_mae_val=validation["speed_mae"],
                              reasons=training["reasons"] + validation["reasons"])
                validation_history.append(record)
                if feasible and (best is None or record["J_val"] < best["J_val"]):
                    best = record
                return record

            v0 = validate(0, u)
            trace.append(dict(iteration=0, J_plus=None, J_minus=None, score_plus=None,
                              score_minus=None, valid_plus=None, valid_minus=None,
                              J_val=v0["J_val"], feasible_val=v0["feasible"], **self.to_theta(u)))
            save_trace()
            for k in range(int(s["iterations"])):
                ck = s["c"] / (k + 1) ** s["gamma"]
                delta = rng.choice([-1.0, 1.0], size=len(u))
                up, um = np.clip(u + ck * delta, 0, 1), np.clip(u - ck * delta, 0, 1)
                plus, minus = self._evaluate(pool, [self.to_theta(up), self.to_theta(um)], days, seed)
                jp, jm = plus["score"], minus["score"]
                g = np.divide(jp - jm, up - um, out=np.zeros_like(u), where=abs(up - um) > 1e-12)
                if a is None and np.mean(np.abs(g)) > 1e-9:
                    a = s["a"] * (s["A"] + 1) ** s["alpha"] / np.mean(np.abs(g))
                ak = (a or 0.0) / (k + 1 + s["A"]) ** s["alpha"]
                u = np.clip(u - np.clip(ak * g, -0.15, 0.15), 0, 1)
                row = dict(iteration=k + 1, J_plus=plus["J"], J_minus=minus["J"],
                           score_plus=jp, score_minus=jm, valid_plus=plus["valid"],
                           valid_minus=minus["valid"], J_val=None, feasible_val=None, **self.to_theta(u))
                if (k + 1) % int(s["validate_every"]) == 0 or k + 1 == int(s["iterations"]):
                    validation = validate(k + 1, u)
                    row.update(J_val=validation["J_val"], feasible_val=validation["feasible"])
                trace.append(row)
                save_trace()
                print(f"SPSA it {k+1}: J+={plus['J']} J-={minus['J']} "
                      f"valid+={plus['valid']} valid-={minus['valid']} "
                      f"Jval={row['J_val']} feasible_val={row['feasible_val']} "
                      f"({time.time()-t_start:.0f}s)", flush=True)

        history_path = out_path.with_name("spsa_validation.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(_clean(validation_history), f, ensure_ascii=False, indent=1, allow_nan=False)
        if best is None:
            raise RuntimeError("No admissible SPSA iterate on calibration AND validation days; see spsa_validation.json")
        result = dict(theta=best["theta"], selected_iteration=best["iteration"],
                      J_val=best["J_val"], flow_rmse_val=best["flow_rmse_val"],
                      speed_mae_val=best["speed_mae_val"], feasible=True,
                      theta0=theta0, J_val_theta0=v0["J_val"], theta0_feasible=v0["feasible"],
                      spsa_settings=s, spsa_days=days, validation_days=vdays,
                      protocol_id=er.protocol_id, protocol_config=er.protocol_config,
                      selection="minimum validation J among iterates feasible on calibration and validation days",
                      optimization_score="J/(1+J) if feasible, 1+V/(1+V) otherwise",
                      wall_time_s=round(time.time() - t_start))
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(_clean(result), f, indent=1, allow_nan=False)
        return result