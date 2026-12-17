"""Run beside configs/ and src/ using the project's PyCharm interpreter."""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    os.chdir(ROOT)
    from dtcalib.calibration.base import StrategyContext, make_strategy
    from dtcalib.experiments import ExperimentRunner, load_config
    from dtcalib.observations import HistoricalReplay
    from dtcalib.simulation.diagnostics import simulation_validity
    from dtcalib.simulation.runner import SimulationRunner

    config_path = ROOT / "configs" / "experiment_corrected.yaml"
    if not config_path.is_file():
        raise FileNotFoundError("Поклади demo_predefense.py у корінь dt_calib_copy, поруч із configs та src")
    er = ExperimentRunner(load_config(config_path))
    day = er.cfg["split"]["validation_days"][0]
    latency, seed = 1, 101
    warmup = int(er.cfg["window"]["warmup_intervals"])
    evaluation_intervals = 12
    source = er._window(day)
    stop = source.timestamps[0] + dt.timedelta(seconds=(warmup + evaluation_intervals) * er.interval)
    obs = source.slice(source.timestamps[0], stop)
    settings = copy.deepcopy(er.cfg["strategies"]["C_proposed"])
    theta_path = ROOT / settings["params"]["theta_file"]
    calibration = json.loads(theta_path.read_text(encoding="utf-8"))
    if calibration.get("protocol_id") != er.protocol_id:
        raise ValueError("Конфігурація і файл калібрування мають різні protocol_id")
    settings["params"]["theta_file"] = str(theta_path)
    strategy = make_strategy(settings["strategy"], **settings["params"])
    context = StrategyContext(er.sc, er.mapping, er.interval, latency, list(range(obs.n)))
    # Full original calibration-day histories are retained for fitting profiles and AR(1).
    strategy.initialize(context, er.history())
    sumo = er.cfg["sumo"]
    runner = SimulationRunner(
        er.sc, er.mapping, er.interval,
        use_libsumo=sumo.get("use_libsumo", True),
        step_length=sumo["step_length"],
        action_step_length=sumo["action_step_length"],
        time_to_teleport=sumo["time_to_teleport"],
        arrival_process=sumo["arrival_process"],
    )
    begin = source.timestamps[0]
    print("ДЕМОНСТРАЦІЯ DT-CALIB", flush=True)
    print(f"Стратегія: C_proposed; день: {day}; seed: {seed}; затримка: {latency} інтервал", flush=True)
    print(f"Фрагмент: {begin:%H:%M}–{stop:%H:%M}; прогрівання: {warmup * er.interval // 60} хв", flush=True)
    print(f"Калібрування: ітерація {calibration['selected_iteration']}; крок SUMO: {sumo['step_length']} с", flush=True)
    print("Виконується симуляція з фільтром Калмана, корекцією та балансом попиту…", flush=True)
    started = time.perf_counter()
    out = runner.run(strategy, context, HistoricalReplay(obs, latency=latency),
                     begin_s=begin.hour * 3600 + begin.minute * 60,
                     seed=seed, warmup_intervals=warmup)
    quality = simulation_validity(out.stats["diagnostics"], er.cfg["simulation_validity"])
    ev = slice(warmup, obs.n)
    metrics = er.evaluator.evaluate(obs.flow[ev], out.sim_flow[ev], obs.speed[ev], out.sim_speed[ev])
    print(f"Завершено за {time.perf_counter() - started:.1f} с", flush=True)
    print(json.dumps({"valid": quality["valid"], "reasons": quality["reasons"],
                      "flow_rmse_veh_h": round(metrics["flow_rmse"], 2),
                      "speed_mae_kmh": round(metrics["speed_mae"], 2),
                      "microsteps": out.stats["diagnostics"]["microsteps"]},
                     ensure_ascii=False, indent=2), flush=True)
    print("Метрики стосуються лише демонстраційного фрагмента. Фінальна таблиця — за повними тестовими днями.", flush=True)
    print("Файли експерименту та підсумкового звіту не перезаписано.", flush=True)


if __name__ == "__main__":
    main()
