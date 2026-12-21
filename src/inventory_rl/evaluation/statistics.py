"""Paired statistical comparison across matched (scenario, seed) evaluation episodes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def paired_cost_comparison(
    episode_df: pd.DataFrame,
    policy_a: str,
    policy_b: str,
    confidence_level: float = 0.95,
    bootstrap_samples: int = 5000,
    seed: int = 9999,
    scenario_filter: str | None = None,
) -> dict[str, Any]:
    """Compare cost(policy_a) - cost(policy_b) on matched (scenario, seed) pairs.

    Computes mean paired difference, paired bootstrap percentile 95% CI,
    and paired Student t-interval + two-sided paired t-test p-value.
    """
    df = episode_df[episode_df["status"] == "success"].copy()
    if scenario_filter is not None:
        df = df[df["scenario"] == scenario_filter]

    df_a = df[df["policy"] == policy_a][["scenario", "seed", "total_cost"]].rename(
        columns={"total_cost": "cost_a"}
    )
    df_b = df[df["policy"] == policy_b][["scenario", "seed", "total_cost"]].rename(
        columns={"total_cost": "cost_b"}
    )

    if df_a.empty or df_b.empty:
        raise ValueError(
            f"Missing episodes for paired comparison '{policy_a}' vs '{policy_b}' "
            f"(scenario={scenario_filter})"
        )

    keys_a = set(zip(df_a["scenario"], df_a["seed"]))
    keys_b = set(zip(df_b["scenario"], df_b["seed"]))
    if keys_a != keys_b:
        raise ValueError(
            f"Unmatched (scenario, seed) pairs between '{policy_a}' ({len(keys_a)}) "
            f"and '{policy_b}' ({len(keys_b)})"
        )

    merged = pd.merge(df_a, df_b, on=["scenario", "seed"], how="inner")
    diffs = (merged["cost_a"] - merged["cost_b"]).to_numpy(dtype=np.float64)
    costs_a = merged["cost_a"].to_numpy(dtype=np.float64)
    costs_b = merged["cost_b"].to_numpy(dtype=np.float64)

    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    mean_a = float(np.mean(costs_a))
    mean_b = float(np.mean(costs_b))
    pct_change = ((mean_a - mean_b) / mean_b * 100.0) if mean_b != 0.0 else float("nan")

    alpha = 1.0 - confidence_level
    rng = np.random.default_rng(seed)
    if n > 1 and bootstrap_samples > 0:
        indices = rng.integers(0, n, size=(bootstrap_samples, n))
        boot_means = diffs[indices].mean(axis=1)
        boot_ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
        boot_ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    else:
        boot_ci_low = mean_diff
        boot_ci_high = mean_diff

    if n > 1 and std_diff > 0.0:
        se = std_diff / np.sqrt(n)
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        t_ci_low = float(mean_diff - t_crit * se)
        t_ci_high = float(mean_diff + t_crit * se)
        t_stat, p_val = stats.ttest_rel(costs_a, costs_b)
        t_stat_f = float(t_stat)
        p_val_f = float(p_val)
    else:
        t_ci_low = mean_diff
        t_ci_high = mean_diff
        t_stat_f = 0.0
        p_val_f = 1.0

    return {
        "comparison": f"{policy_a}_minus_{policy_b}",
        "policy_a": policy_a,
        "policy_b": policy_b,
        "scenario": scenario_filter if scenario_filter is not None else "overall",
        "n_paired_episodes": int(n),
        "mean_cost_a": mean_a,
        "mean_cost_b": mean_b,
        "mean_paired_difference": mean_diff,
        "std_paired_difference": std_diff,
        "pct_difference_vs_b": pct_change,
        "confidence_level": float(confidence_level),
        "ci_method": "paired_bootstrap_percentile",
        "bootstrap_samples": int(bootstrap_samples),
        "ci_low": boot_ci_low,
        "ci_high": boot_ci_high,
        "t_ci_low": t_ci_low,
        "t_ci_high": t_ci_high,
        "paired_t_stat": t_stat_f,
        "paired_p_value": p_val_f,
    }


def compute_all_paired_comparisons(
    episode_df: pd.DataFrame,
    baselines: list[str] | None = None,
    ppo_policy_name: str = "ppo",
    confidence_level: float = 0.95,
    bootstrap_samples: int = 5000,
    seed: int = 9999,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute overall and scenario-wise paired comparisons for PPO vs each baseline."""
    baseline_list = baselines or ["fixed_base_stock", "tuned_order_up_to"]
    overall_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []

    scenarios = list(dict.fromkeys(episode_df["scenario"].tolist()))

    for idx, baseline in enumerate(baseline_list):
        overall_rows.append(
            paired_cost_comparison(
                episode_df=episode_df,
                policy_a=ppo_policy_name,
                policy_b=baseline,
                confidence_level=confidence_level,
                bootstrap_samples=bootstrap_samples,
                seed=seed + idx,
                scenario_filter=None,
            )
        )
        for scn_idx, scn_name in enumerate(scenarios):
            scenario_rows.append(
                paired_cost_comparison(
                    episode_df=episode_df,
                    policy_a=ppo_policy_name,
                    policy_b=baseline,
                    confidence_level=confidence_level,
                    bootstrap_samples=bootstrap_samples,
                    seed=seed + 100 * (idx + 1) + scn_idx,
                    scenario_filter=scn_name,
                )
            )

    return pd.DataFrame(overall_rows), pd.DataFrame(scenario_rows)
