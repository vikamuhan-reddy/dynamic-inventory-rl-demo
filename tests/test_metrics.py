"""Unit tests for episode metrics and paired statistical comparisons (MET-01 and STAT-01)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from inventory_rl.evaluation.metrics import (
    aggregate_overall_metrics,
    aggregate_scenario_metrics,
    compute_episode_metrics,
)
from inventory_rl.evaluation.statistics import paired_cost_comparison


def test_metrics_match_hand_calculated_values() -> None:
    """MET-01: Episode metrics match exact hand-calculated totals and ratios."""
    steps = [
        {
            "daily_cost": 100.0,
            "demand": 40.0,
            "fulfilled": 40.0,
            "order_quantity": 20.0,
            "backlog": 0.0,
            "ordering_cost": 70.0,
            "fixed_order_cost": 40.0,
            "variable_order_cost": 30.0,
            "holding_cost": 30.0,
            "shortage_cost": 0.0,
            "overflow_cost": 0.0,
        },
        {
            "daily_cost": 150.0,
            "demand": 60.0,
            "fulfilled": 40.0,
            "order_quantity": 0.0,
            "backlog": 20.0,
            "ordering_cost": 0.0,
            "fixed_order_cost": 0.0,
            "variable_order_cost": 0.0,
            "holding_cost": 0.0,
            "shortage_cost": 150.0,
            "overflow_cost": 0.0,
        },
    ]
    metrics = compute_episode_metrics(steps)
    assert metrics["total_cost"] == pytest.approx(250.0)
    assert metrics["fulfillment_rate"] == pytest.approx(80.0)  # 80 / 100 * 100
    assert metrics["mean_backlog"] == pytest.approx(10.0)  # (0 + 20) / 2
    assert metrics["final_backlog"] == pytest.approx(20.0)
    assert metrics["ordering_cost"] == pytest.approx(70.0)
    assert metrics["shortage_cost"] == pytest.approx(150.0)
    assert metrics["episode_length"] == 2.0


def test_zero_demand_episode_fulfillment_is_100() -> None:
    """Zero-demand episodes consistently return 100.0% fulfillment without ZeroDivisionError."""
    steps = [
        {
            "daily_cost": 10.0,
            "demand": 0.0,
            "fulfilled": 0.0,
            "order_quantity": 0.0,
            "backlog": 0.0,
            "ordering_cost": 0.0,
            "fixed_order_cost": 0.0,
            "variable_order_cost": 0.0,
            "holding_cost": 10.0,
            "shortage_cost": 0.0,
            "overflow_cost": 0.0,
        }
    ]
    metrics = compute_episode_metrics(steps)
    assert metrics["fulfillment_rate"] == 100.0


def test_paired_statistics_and_aggregations() -> None:
    """STAT-01: Paired cost comparison computes exact mean diff, CIs, and detects mismatches."""
    rows = []
    diffs = [-10.0, -20.0, -30.0, -15.0, -25.0]
    for seed, diff in enumerate(diffs, start=1):
        base_cost = 100.0 + seed * 5.0
        rows.append(
            {
                "policy": "ppo",
                "scenario": "normal_demand",
                "seed": seed,
                "total_cost": base_cost + diff,
                "fulfillment_rate": 98.0,
                "mean_backlog": 1.0,
                "final_backlog": 0.0,
                "ordering_cost": 40.0,
                "holding_cost": 30.0,
                "shortage_cost": 10.0,
                "overflow_cost": 0.0,
                "status": "success",
            }
        )
        rows.append(
            {
                "policy": "fixed_base_stock",
                "scenario": "normal_demand",
                "seed": seed,
                "total_cost": base_cost,
                "fulfillment_rate": 95.0,
                "mean_backlog": 3.0,
                "final_backlog": 2.0,
                "ordering_cost": 50.0,
                "holding_cost": 35.0,
                "shortage_cost": 20.0,
                "overflow_cost": 0.0,
                "status": "success",
            }
        )
    df = pd.DataFrame(rows)

    overall = aggregate_overall_metrics(df)
    assert len(overall) == 2
    by_scn = aggregate_scenario_metrics(df)
    assert len(by_scn) == 2

    res = paired_cost_comparison(df, policy_a="ppo", policy_b="fixed_base_stock")
    assert res["n_paired_episodes"] == 5
    assert res["mean_paired_difference"] == pytest.approx(float(np.mean(diffs)))
    assert res["ci_low"] <= res["mean_paired_difference"] <= res["ci_high"]
    assert res["t_ci_low"] <= res["mean_paired_difference"] <= res["t_ci_high"]
    assert res["paired_p_value"] < 0.05

    # Mismatched seeds raise error
    bad_df = df.iloc[:-1].copy()
    with pytest.raises(ValueError, match="Unmatched"):
        paired_cost_comparison(bad_df, policy_a="ppo", policy_b="fixed_base_stock")
