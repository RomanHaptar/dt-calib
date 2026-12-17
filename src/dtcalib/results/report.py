"""Aggregated tables, statistical tests and figures for the experiments."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from .statistics import METRICS, daily_means, paired_tests, apply_testing_plan  # noqa: E402
from ..simulation.diagnostics import PROTOCOL_VERSION  # noqa: E402

LABEL = {"A_uncalibrated": "A: некалібрована", "B_sumo_calibrator": "B: SUMO Calibrator",
         "C_proposed": "C: запропонований", "C1_no_offline": "C1: без SPSA",
         "C2_persistence": "C2: персистентне оцінювання", "C3_no_feedback": "C3: без зворотної корекції"}
COLOR = {"A_uncalibrated": "#9e9e9e", "B_sumo_calibrator": "#1f77b4", "C_proposed": "#d62728",
         "C1_no_offline": "#ff9896", "C2_persistence": "#ffbb78", "C3_no_feedback": "#9467bd", "obs": "#000000"}
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": 0.3})


def _summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("strategy")[METRICS]
    out = g.mean().round(2).astype(str) + " ± " + g.std().round(2).astype(str)
    order = [k for k in LABEL if k in out.index]
    return out.loc[order]


def _load_ts(store, key, day, seed, lat=1):
    p = store.base / "raw" / store.exp / key / f"{day}_s{seed}_L{lat}.csv"
    return pd.read_csv(p) if p.exists() else None


def _check_run_grid(frame, days, seeds, strategies):
    """Check completeness even for inadmissible runs; do not select days/seeds."""
    columns = ["strategy", "day", "seed"]
    if frame.duplicated(columns).any():
        raise ValueError("Duplicate strategy/day/seed runs")
    expected = pd.MultiIndex.from_product([strategies, days, seeds], names=columns)
    actual = pd.MultiIndex.from_frame(frame[columns])
    missing, extra = expected.difference(actual), actual.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(f"Incomplete run grid: missing={list(missing)}, extra={list(extra)}")


def build_report(er) -> None:
    store = er.store
    recs = [r for r in store.load_runs() if r["meta"].get("tag", "") == ""]
    if not recs:
        raise ValueError("No untagged experiment runs found")
    out, figs = store.base / "metrics", store.base / "figures"
    quality_rows = []
    for rec in recs:
        meta = rec["meta"]
        quality = meta.get("simulation_validity", {})
        phases = meta.get("sim_stats", {}).get("diagnostics", {}).get("phases", {})
        if not isinstance(quality.get("valid"), bool):
            raise ValueError("Missing or invalid simulation_validity metadata")
        row = dict(strategy=meta["strategy_key"], day=meta["day"], seed=meta["seed"],
                   latency=meta["latency_intervals"], valid=quality["valid"],
                   reasons="; ".join(quality.get("reasons", [])))
        for phase, values in phases.items():
            row.update({phase + "_" + key: value for key, value in values.items()})
        quality_rows.append(row)
    quality_table = pd.DataFrame(quality_rows)
    quality_table.to_csv(out / "simulation_quality.csv", index=False)
    for rec in recs:
        meta = rec["meta"]
        if meta.get("protocol_id") != er.protocol_id or meta.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError("Mixed or obsolete experiment protocols. Use only the corrected results directory")

    df = store.runs_table(recs)
    df["simulation_valid"] = quality_table["valid"].to_numpy(bool)
    df["invalid_reasons"] = quality_table["reasons"].to_numpy()
    df.to_csv(out / "runs.csv", index=False)
    test_days = er.cfg["split"]["test_days"]
    seeds = er.cfg["seeds"]
    test_recs = [r for r in recs if r["meta"]["day"] in test_days]
    main = df[(df.latency == 1) & df.day.isin(test_days)]
    _check_run_grid(main, test_days, seeds, list(er.cfg["strategies"]))
    # Keep all failed runs in raw/quality tables. A strategy/latency group
    # enters accuracy comparisons only if the ENTIRE planned grid is admissible.
    feasibility_rows = []
    expected_cases = {(day, seed) for day in test_days for seed in seeds}
    for (strategy, latency), group in quality_table[quality_table.day.isin(test_days)].groupby(
            ["strategy", "latency"], sort=False):
        complete = set(zip(group.day, group.seed)) == expected_cases
        invalid = int((~group.valid).sum())
        row = dict(strategy=strategy, latency=int(latency), n_runs=len(group),
                   n_valid=int(group.valid.sum()), n_invalid=invalid,
                   grid_complete=complete, eligible_for_comparison=complete and invalid == 0,
                   status="inadmissible" if invalid else ("complete_valid" if complete else "incomplete"))
        for phase in ("warmup", "evaluation"):
            for counter in ("collisions", "teleports", "demand_discarded"):
                column = phase + "_" + counter
                row[column] = group[column].sum() if column in group else np.nan
        feasibility_rows.append(row)
    feasibility = pd.DataFrame(feasibility_rows)
    feasibility.to_csv(out / "simulation_feasibility.csv", index=False)
    eligibility = {(row["strategy"], row["latency"]): row for row in feasibility_rows}
    eligible_keys = [key for key in er.cfg["strategies"]
                     if eligibility[(key, 1)]["eligible_for_comparison"]]
    accuracy_main = main[main.strategy.isin(eligible_keys)]
    daily = daily_means(accuracy_main, test_days, seeds, eligible_keys)
    # The main mean and SD now describe six daily means, not 18 independent runs.
    _summary(daily).to_csv(out / "summary_test_L1.csv")
    _summary(accuracy_main).to_csv(out / "summary_runs_test_L1.csv")
    daily.set_index(["strategy", "day"])[METRICS].to_csv(out / "per_day_test_L1.csv")
    daily.groupby("strategy")[METRICS].mean().to_csv(out / "summary_test_L1_mean.csv")
    pdt = store.per_detector_table([r for r in test_recs if r["meta"]["latency_intervals"] == 1
                                    and r["meta"]["strategy_key"] in eligible_keys])
    if pdt.empty:
        pdt = pd.DataFrame(columns=["strategy", "detector"] + METRICS)
    pdt.groupby(["strategy", "detector"])[["flow_rmse", "flow_rmspe", "geh_mean", "geh_lt5_pct",
                                         "speed_mae", "speed_rmse"]].mean().to_csv(
        out / "per_detector_test_L1.csv")
    plan = er.cfg["statistics"]
    if plan["secondary_correction"] != "holm_all_secondary" or not 0 < plan["alpha"] < 1:
        raise ValueError("Unsupported statistical testing plan")
    frames = []
    for comparison in plan["comparisons"]:
        a, b, latency = comparison["a"], comparison["b"], comparison["latency"]
        sub = df[(df.latency == latency) & df.day.isin(test_days) & df.strategy.isin([a, b])]
        _check_run_grid(sub, test_days, seeds, [a, b])
        unavailable = [f"{key} L{latency}: {eligibility[(key, latency)]['n_invalid']}/"
                       f"{eligibility[(key, latency)]['n_runs']} inadmissible runs"
                       for key in (a, b) if not eligibility[(key, latency)]["eligible_for_comparison"]]
        if unavailable:
            table = pd.DataFrame([dict(metric=metric, mean_a=np.nan, mean_b=np.nan,
                diff=np.nan, rel_pct=np.nan, b_better_share=np.nan,
                wilcoxon_p=np.nan, n_days=0) for metric in METRICS])
            table["status"] = "not_tested_inadmissible"
            table["reason"] = "; ".join(unavailable)
        else:
            paired_daily = daily_means(sub, test_days, seeds, [a, b])
            table = paired_tests(paired_daily, a, b)
            table["status"], table["reason"] = "tested", ""
        table["n_days_planned"] = len(test_days)
        table.insert(0, "latency", latency)
        table.insert(0, "b", b)
        table.insert(0, "a", a)
        frames.append(table)
    tests = pd.concat(frames, ignore_index=True)
    if tests.duplicated(["a", "b", "latency", "metric"]).any():
        raise ValueError("Duplicate hypotheses in the statistical testing plan")
    not_tested = tests.status != "tested"
    # Conservative placeholder keeps the original Holm family size unchanged.
    # It is never presented as a measured Wilcoxon p-value.
    tests["p_for_correction"] = tests.wilcoxon_p.fillna(1.0)
    correction_input = tests.copy()
    correction_input["wilcoxon_p"] = tests.p_for_correction
    corrected = apply_testing_plan(correction_input, plan)
    tests["family"] = corrected["family"]
    tests["p_adjusted"] = corrected["p_adjusted"].mask(not_tested)
    tests["significant"] = corrected["significant"].astype("boolean").mask(not_tested)
    tests.to_csv(out / "paired_tests_daily.csv", index=False, float_format="%.12g")
    for (a, b, latency), table in tests.groupby(["a", "b", "latency"], sort=False):
        table.to_csv(out / f"test_{a}_vs_{b}_L{latency}.csv", index=False, float_format="%.12g")
    with open(out / "statistical_protocol.json", "w", encoding="utf-8") as f:
        json.dump(dict(protocol_id=er.protocol_id, plan=plan, days=test_days, seeds=er.cfg["seeds"],
                       unit="mean over seeds within each day", test="two-sided exact signed rank, Wilcox zeros",
                       secondary_family_size=int((tests.family == "secondary_all").sum()),
                       secondary_tests_performed=int(((tests.family == "secondary_all") & ~not_tested).sum()),
                       report_policy="complete admissible strategy/latency groups; no seed/day selection",
                       unavailable_tests="No p-value estimated; internal p=1 preserves the planned Holm family",
                       primary_status=tests.loc[tests.family == "primary", "status"].iloc[0]),
                  f, ensure_ascii=False, indent=1)
    accuracy_test = df[df.day.isin(test_days) & pd.Series(
        [eligibility.get((key, latency), {}).get("eligible_for_comparison", False)
         for key, latency in zip(df.strategy, df.latency)], index=df.index)]
    lat = accuracy_test.groupby(["strategy", "latency"])[METRICS].mean()
    lat.to_csv(out / "latency_sensitivity.csv")
    val = df[df.day.isin(er.cfg["split"]["validation_days"])]
    if len(val):
        val.to_csv(out / "validation_runs.csv", index=False)
        expected_validation = {(day, seed) for day in er.cfg["split"]["validation_days"] for seed in seeds}
        valid_validation = []
        for _, group in val.groupby(["strategy", "latency"], sort=False):
            if (not group.duplicated(["day", "seed"]).any()
                    and set(zip(group.day, group.seed)) == expected_validation
                    and group.simulation_valid.all()
                    and np.isfinite(group[METRICS].to_numpy(float)).all()):
                valid_validation.append(group)
        val_accuracy = pd.concat(valid_validation) if valid_validation else val.iloc[:0]
        val_accuracy.groupby(["strategy", "latency"])[METRICS].mean().to_csv(out / "summary_validation.csv")

    keys = [key for key in LABEL if key in eligible_keys]
    for name in ("fig_metrics_bars.png", "fig_timeseries.png", "fig_per_detector.png",
                 "fig_geh_scatter.png", "fig_error_box.png"):
        (figs / name).unlink(missing_ok=True)
    if keys:
        _fig_bars(daily, keys, figs)
        _fig_per_detector(pdt, keys, er.sc.detectors, figs)
        if set(keys) & {"A_uncalibrated", "B_sumo_calibrator", "C_proposed"}:
            _fig_timeseries(store, er, keys, figs)
            _fig_geh_scatter(store, er, figs, keys=keys)
            _fig_error_box(store, er, figs, keys=keys)
    _fig_spsa(er, figs)
    _fig_network(er, figs)
    _fig_data(er, figs)
    print("Simulation admissibility (all test runs are retained):")
    print(feasibility[["strategy", "latency", "n_runs", "n_valid", "n_invalid", "status"]].to_string(index=False))
    print("Accuracy comparisons include only complete admissible groups; see simulation_feasibility.csv.")
    print("Mean ± SD of daily means (three seeds per day):")
    print(_summary(daily).to_string())
    print(tests.to_string(index=False, float_format=lambda value: f"{value:.6g}"))

def _fig_bars(main, keys, figs):
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, (m, title) in zip(axs, [("flow_rmse", "RMSE потоку, авт/год"), ("flow_rmspe", "RMSPE потоку, %"),
                                     ("geh_lt5_pct", "Частка годин з GEH<5, %"),
                                     ("speed_mae", "MAE швидкості, км/год")]):
        g = main.groupby("strategy")[m]
        mu, sd = g.mean().reindex(keys), g.std().reindex(keys)
        ax.bar(range(len(keys)), mu, yerr=sd, color=[COLOR[k] for k in keys], capsize=3)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([k.split("_")[0] for k in keys])
        ax.set_title(title, fontsize=10)
        if m == "geh_lt5_pct":
            ax.set_ylim(min(mu) - 10, 101)
    fig.tight_layout()
    fig.savefig(figs / "fig_metrics_bars.png", dpi=200)
    plt.close(fig)


def _fig_timeseries(store, er, keys, figs, day=None, det="PEMS08_014"):
    day = day or er.cfg["split"]["test_days"][0]
    seed = er.cfg["seeds"][0]
    fig, axs = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    obs = None
    for k in ["A_uncalibrated", "B_sumo_calibrator", "C_proposed"]:
        if k not in keys:
            continue
        ts = _load_ts(store, k, day, seed)
        if ts is None:
            continue
        ts = ts[ts.detector_id == det]
        t = pd.to_datetime(ts.timestamp)
        if obs is None:
            obs = ts
            axs[0].plot(t, ts.obs_flow, color="k", lw=1.6, label="спостереження (PeMS)")
            axs[1].plot(t, ts.obs_speed, color="k", lw=1.6, label="спостереження (PeMS)")
        axs[0].plot(t, ts.sim_flow, color=COLOR[k], lw=1.0, label=LABEL[k])
        axs[1].plot(t, ts.sim_speed, color=COLOR[k], lw=1.0, label=LABEL[k])
    axs[0].set_ylabel("Інтенсивність, авт/год")
    axs[1].set_ylabel("Середня швидкість, км/год")
    axs[0].legend(ncol=4, fontsize=8, loc="lower center")
    axs[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    axs[0].set_title(f"Детектор {det}, тестовий день {day}", fontsize=10)
    fig.tight_layout()
    fig.savefig(figs / "fig_timeseries.png", dpi=200)
    plt.close(fig)


def _fig_per_detector(pdt, keys, dets, figs):
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        sub = pdt[pdt.strategy == k].groupby("detector")[["flow_rmse", "speed_mae"]].mean().reindex(dets)
        x = np.arange(len(dets)) + j * w
        axs[0].bar(x, sub.flow_rmse, w, color=COLOR[k], label=LABEL[k])
        axs[1].bar(x, sub.speed_mae, w, color=COLOR[k], label=LABEL[k])
    for ax, t in zip(axs, ["RMSE потоку, авт/год", "MAE швидкості, км/год"]):
        ax.set_xticks(np.arange(len(dets)) + 0.4 - w / 2)
        ax.set_xticklabels([d.replace("PEMS08_", "") for d in dets])
        ax.set_xlabel("Станція PEMS08")
        ax.set_title(t, fontsize=10)
    axs[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figs / "fig_per_detector.png", dpi=200)
    plt.close(fig)


def _fig_geh_scatter(store, er, figs, keys=None):
    from ..evaluation.metrics import hourly
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    w0 = int(er.cfg["window"]["warmup_intervals"])
    for ax, k in zip(axs, ["A_uncalibrated", "B_sumo_calibrator", "C_proposed"]):
        if keys is not None and k not in keys:
            ax.set_visible(False)
            continue
        O, S = [], []
        for day in er.cfg["split"]["test_days"]:
            ts = _load_ts(store, k, day, er.cfg["seeds"][0])
            if ts is None:
                continue
            for det, g in ts.groupby("detector_id"):
                o = g.obs_flow.to_numpy()[w0:]
                s = g.sim_flow.to_numpy()[w0:]
                O += list(hourly(o[:, None], 12)[:, 0])
                S += list(hourly(s[:, None], 12)[:, 0])
        if not O:
            continue
        O, S = np.array(O), np.array(S)
        geh = np.sqrt(2 * (S - O) ** 2 / (S + O))
        ax.scatter(O, S, s=8, c=np.where(geh < 5, "#2ca02c", "#d62728"), alpha=0.7)
        lim = [0, max(O.max(), S.max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_title(f"{LABEL[k]}\nGEH<5: {100 * np.mean(geh < 5):.1f}%", fontsize=10)
        ax.set_xlabel("Спостережений погодинний обсяг, авт/год")
    axs[0].set_ylabel("Змодельований обсяг, авт/год")
    fig.tight_layout()
    fig.savefig(figs / "fig_geh_scatter.png", dpi=200)
    plt.close(fig)


def _fig_spsa(er, figs):
    p = (er.root / er.cfg["spsa"]["output"]).with_name("spsa_trace.csv")
    if not p.exists():
        return
    tr = pd.read_csv(p)
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
    t = tr[tr.iteration > 0]
    axs[0].plot(t.iteration, (t.J_plus + t.J_minus) / 2, "o-", ms=3, label="J (калібрувальні дні), середнє J±")
    v = tr.dropna(subset=["J_val"])
    if "feasible_val" in v:
        rejected = v[~v.feasible_val.astype(str).str.lower().eq("true")]
        axs[0].scatter(rejected.iteration, rejected.J_val, marker="x", color="orange", label="недопустимі")
        v = v[v.feasible_val.astype(str).str.lower().eq("true")]
    axs[0].plot(v.iteration, v.J_val, "s--", color="#d62728", label="J (валідаційні дні)")
    axs[0].set_xlabel("Ітерація SPSA")
    axs[0].set_ylabel("Цільова функція J")
    axs[0].legend(fontsize=8)
    names = list(er.cfg["spsa"]["bounds"])
    lo = {n: er.cfg["spsa"]["bounds"][n][0] for n in names}
    hi = {n: er.cfg["spsa"]["bounds"][n][1] for n in names}
    for n in names:
        axs[1].plot(tr.iteration, (tr[n] - lo[n]) / (hi[n] - lo[n]), label=n)
    axs[1].set_xlabel("Ітерація SPSA")
    axs[1].set_ylabel("Нормований параметр")
    axs[1].legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(figs / "fig_spsa.png", dpi=200)
    plt.close(fig)


def _fig_network(er, figs):
    root = ET.parse(er.sc.file("net")).getroot()
    fig, ax = plt.subplots(figsize=(13, 2.6))
    for e in root.iter("edge"):
        if e.get("function") == "internal":
            continue
        for ln in e.iter("lane"):
            pts = np.array([[float(v) for v in p.split(",")] for p in ln.get("shape").split()])
            ax.plot(pts[:, 0], pts[:, 1], color="#555" if e.get("id").startswith("m_") else "#2a7", lw=0.8)
        if not e.get("id").startswith("m_"):
            ln = next(e.iter("lane"))
            pts = np.array([[float(v) for v in p.split(",")] for p in ln.get("shape").split()])
            ax.annotate(e.get("id"), pts.mean(0), fontsize=7, color="#2a7", ha="center", va="top")
    for m in er.mapping.items:
        x = float(er.sc.desc["detector_x_m"][er.sc.detectors.index(m.detector_id)])
        ax.plot([x, x], [-2, 16], color="#d62728", lw=2)
        ax.annotate(m.detector_id.replace("PEMS08_", "D"), (x, 17), color="#d62728", ha="center", fontsize=8)
    ax.set_aspect(3)
    ax.set_ylim(-68, 28)
    ax.set_xlabel("x, м")
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(figs / "fig_network.png", dpi=200)
    plt.close(fig)


def _fig_data(er, figs):
    H = er.history()
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
    t = np.arange(H["flow"][0].shape[0]) * 5 / 60 + 5.5
    i = er.sc.detectors.index("PEMS08_014")
    for f, s, d in zip(H["flow"], H["speed"], H["days"]):
        axs[0].plot(t, f[:, i], lw=0.7, alpha=0.7, label=d)
        axs[1].plot(t, s[:, i], lw=0.7, alpha=0.7, label=d)
    axs[0].set_title("Інтенсивність, авт/год (станція 14, калібрувальні дні)", fontsize=9)
    axs[1].set_title("Швидкість, км/год (станція 14, калібрувальні дні)", fontsize=9)
    for ax in axs:
        ax.set_xlabel("Година доби")
    axs[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(figs / "fig_data_profiles.png", dpi=200)
    plt.close(fig)


def _fig_error_box(store, er, figs, keys=None):
    data, labels = [], []
    w0 = int(er.cfg["window"]["warmup_intervals"])
    for k in ["A_uncalibrated", "B_sumo_calibrator", "C_proposed"]:
        if keys is not None and k not in keys:
            continue
        errs = []
        for day in er.cfg["split"]["test_days"]:
            for seed in er.cfg["seeds"]:
                ts = _load_ts(store, k, day, seed)
                if ts is None:
                    continue
                ts = ts[ts.groupby("detector_id").cumcount() >= w0]
                errs.append((ts.sim_flow - ts.obs_flow).to_numpy())
        if errs:
            data.append(np.concatenate(errs))
            labels.append(LABEL[k])
    if not data:
        return
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Похибка потоку (мод. − спост.), авт/год")
    fig.tight_layout()
    fig.savefig(figs / "fig_error_box.png", dpi=200)
    plt.close(fig)
