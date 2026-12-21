"""Episode-level and aggregate metric calculations for inventory policies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_episode_metrics(step_infos: list[dict[str, Any]]) -> dict[str, float]:
    """Compute documented episode-level metrics from a list of daily step info dicts.

    Definitions:
      - Total episode cost: sum(daily_cost_t for t = 1..T)
      - Fulfillment rate (%): (sum(fulfilled_t) / sum(demand_t)) * 100, or 100.0 if demand == 0
      - Mean backlog: (1 / T) * sum(backlog_t for t = 1..T)
      - Final backlog: backlog_T
    """
    if not step_infos:
        raise ValueError("Cannot compute episode metrics from an empty trajectory")

    total_cost = float(sum(float(s["daily_cost"]) for s in step_infos))
    total_demand = float(sum(float(s["demand"]) for s in step_infos))
    total_fulfilled = float(sum(float(s["fulfilled"]) for s in step_infos))
    total_ordered = float(sum(float(s["order_quantity"]) for s in step_infos))

    fulfillment_rate = (total_fulfilled / total_demand) * 100.0 if total_demand > 0.0 else 100.0
    mean_backlog = float(np.mean([float(s["backlog"]) for s in step_infos]))
    final_backlog = float(step_infos[-1]["backlog"])

    ordering_cost = float(sum(float(s["ordering_cost"]) for s in step_infos))
    fixed_order_cost = float(sum(float(s["fixed_order_cost"]) for s in step_infos))
    variable_order_cost = float(sum(float(s["variable_order_cost"]) for s in step_infos))
    holding_cost = float(sum(float(s["holding_cost"]) for s in step_infos))
    shortage_cost = float(sum(float(s["shortage_cost"]) for s in step_infos))
    overflow_cost = float(sum(float(s["overflow_cost"]) for s in step_infos))

    return {
        "total_cost": total_cost,
        "fulfillment_rate": float(fulfillment_rate),
        "mean_backlog": mean_backlog,
        "final_backlog": final_backlog,
        "ordering_cost": ordering_cost,
        "fixed_order_cost": fixed_order_cost,
        "variable_order_cost": variable_order_cost,
        "holding_cost": holding_cost,
        "shortage_cost": shortage_cost,
        "overflow_cost": overflow_cost,
        "total_demand": total_demand,
        "total_fulfilled": total_fulfilled,
        "total_ordered": total_ordered,
        "episode_length": float(len(step_infos)),
    }


def _aggregate_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=group_cols)

    records: list[dict[str, Any]] = []
    for keys, group in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_cols, keys))

        valid = group[group["status"] == "success"]
        failed = group[group["status"] != "success"]
        row["n_episodes"] = int(len(group))
        row["n_succeeded"] = int(len(valid))
        row["n_failed"] = int(len(failed))

        if valid.empty:
            for col in (
                "mean_cost",
                "std_cost",
                "median_cost",
                "iqr_cost",
                "mean_fulfillment_rate",
                "std_fulfillment_rate",
                "median_fulfillment_rate",
                "mean_backlog",
                "median_backlog",
                "mean_final_backlog",
                "mean_ordering_cost",
                "mean_holding_cost",
                "mean_shortage_cost",
                "mean_overflow_cost",
            ):
                row[col] = float("nan")
        else:
            costs = valid["total_cost"].to_numpy(dtype=float)
            fuls = valid["fulfillment_rate"].to_numpy(dtype=float)
            m_bkl = valid["mean_backlog"].to_numpy(dtype=float)
            f_bkl = valid["final_backlog"].to_numpy(dtype=float)

            row["mean_cost"] = float(np.mean(costs))
            row["std_cost"] = float(np.std(costs, ddof=1)) if len(costs) > 1 else 0.0
            row["median_cost"] = float(np.median(costs))
            row["iqr_cost"] = float(np.percentile(costs, 75) - np.percentile(costs, 25))
            row["mean_fulfillment_rate"] = float(np.mean(fuls))
            row["std_fulfillment_rate"] = float(np.std(fuls, ddof=1)) if len(fuls) > 1 else 0.0
            row["median_fulfillment_rate"] = float(np.median(fuls))
            row["mean_backlog"] = float(np.mean(m_bkl))
            row["median_backlog"] = float(np.median(m_bkl))
            row["mean_final_backlog"] = float(np.mean(f_bkl))
            row["mean_ordering_cost"] = float(valid["ordering_cost"].mean())
            row["mean_holding_cost"] = float(valid["holding_cost"].mean())
            row["mean_shortage_cost"] = float(valid["shortage_cost"].mean())
            row["mean_overflow_cost"] = float(valid["overflow_cost"].mean())

        records.append(row)
    return pd.DataFrame(records)


def aggregate_overall_metrics(episode_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate episode metrics across all scenarios by policy (means, medians, stds)."""
    return _aggregate_group(episode_df, ["policy"])


def aggregate_scenario_metrics(episode_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate episode metrics by (policy, scenario)."""
    return _aggregate_group(episode_df, ["policy", "scenario"])
