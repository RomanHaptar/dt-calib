"""Paired day-level analysis with an explicit, fixed testing plan."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import rankdata

METRICS = ["flow_rmse", "flow_rmspe", "flow_mae", "geh_mean", "geh_lt5_pct",
           "speed_mae", "speed_rmse"]


def daily_means(df, days, seeds, strategies):
    """Reject missing/extra/duplicate runs before averaging seeds within a day."""
    columns = ["strategy", "day", "seed"]
    if df.duplicated(columns).any():
        raise ValueError("Duplicate strategy/day/seed runs")
    expected = pd.MultiIndex.from_product([strategies, days, seeds], names=columns)
    actual = pd.MultiIndex.from_frame(df[columns])
    missing, extra = expected.difference(actual), actual.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(f"Incomplete run grid: missing={list(missing)}, extra={list(extra)}")
    if not np.isfinite(df[METRICS].to_numpy(float)).all():
        raise ValueError("Non-finite experiment metrics")
    return df.groupby(["strategy", "day"], as_index=False)[METRICS].mean()


def exact_signed_rank(differences):
    """Two-sided sign enumeration, including tied absolute differences.

    Wilcox convention: omit zero differences, rank the remaining absolute
    differences with average ranks, enumerate all possible sign assignments.
    Inputs are rounded to 12 significant digits to suppress floating point
    subtraction artefacts. This is not a normal-approximation p-value.
    """
    d = np.asarray(differences, float)
    if not np.isfinite(d).all():
        raise ValueError("Non-finite paired differences")
    scale = float(np.max(np.abs(d))) if len(d) else 0.0
    if scale == 0:
        return 1.0
    d = np.round(d / scale, 12)
    d = d[d != 0]
    if len(d) > 20:
        raise ValueError("Exact sign enumeration is limited to 20 nonzero days")
    ranks = rankdata(np.abs(d), method="average")
    observed = abs(float(np.dot(np.sign(d), ranks)))
    extreme = sum(abs(float(np.dot(signs, ranks))) >= observed - 1e-10
                  for signs in itertools.product((-1, 1), repeat=len(d)))
    return extreme / (2 ** len(d))


def paired_tests(daily, a, b):
    pa = daily[daily.strategy == a].set_index("day").sort_index()
    pb = daily[daily.strategy == b].set_index("day").sort_index()
    if pa.empty or not pa.index.equals(pb.index) or pa.index.has_duplicates:
        raise ValueError(f"Unpaired or duplicate days: {a} vs {b}")
    rows = []
    for metric in METRICS:
        x, y = pa[metric].to_numpy(float), pb[metric].to_numpy(float)
        d = y - x
        rows.append(dict(
            metric=metric, mean_a=float(x.mean()), mean_b=float(y.mean()),
            diff=float(d.mean()), rel_pct=100 * d.mean() / x.mean() if x.mean() else np.nan,
            b_better_share=float(np.mean(d > 0 if metric == "geh_lt5_pct" else d < 0)),
            wilcoxon_p=exact_signed_rank(d), n_days=len(d),
        ))
    return pd.DataFrame(rows)


def holm_adjust(pvalues):
    p = np.asarray(pvalues, float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-values")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def apply_testing_plan(tests, plan):
    """One primary test; Holm across ALL remaining planned hypotheses."""
    result = tests.copy()
    primary = plan["primary"]
    mask = ((result.a == primary["a"]) & (result.b == primary["b"])
            & (result.latency == primary["latency"]) & (result.metric == primary["metric"]))
    if int(mask.sum()) != 1:
        raise ValueError("The primary hypothesis must occur exactly once")
    result["family"] = np.where(mask, "primary", "secondary_all")
    result["p_adjusted"] = result["wilcoxon_p"].astype(float)
    result.loc[~mask, "p_adjusted"] = holm_adjust(result.loc[~mask, "wilcoxon_p"])
    result["significant"] = result.p_adjusted <= float(plan["alpha"])
    return result