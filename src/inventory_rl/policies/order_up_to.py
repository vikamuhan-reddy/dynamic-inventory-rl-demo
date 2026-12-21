"""Validation-tuned order-up-to replenishment policy."""

from __future__ import annotations

from typing import Any

import numpy as np

from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.policies.base_stock import FixedBaseStockPolicy


class OrderUpToPolicy(FixedBaseStockPolicy):
    """Order-up-to policy whose target level S* is tuned exclusively on validation episodes."""

    def __init__(
        self,
        target_level: float,
        action_cfg: dict[str, Any],
        inventory_scale: float = 300.0,
        tuning_metadata: dict[str, Any] | None = None,
        name: str = "tuned_order_up_to",
    ) -> None:
        super().__init__(
            target_level=target_level,
            action_cfg=action_cfg,
            inventory_scale=inventory_scale,
            name=name,
        )
        self.tuning_metadata = tuning_metadata or {}


def _run_validation_episode(
    env: InventoryEnv,
    policy: FixedBaseStockPolicy,
    seed: int,
) -> dict[str, float]:
    obs, _ = env.reset(seed=seed)
    done = False
    total_cost = 0.0
    total_demand = 0.0
    total_fulfilled = 0.0
    backlog_sum = 0.0
    steps = 0

    while not done:
        action, _ = policy.predict(obs, env=env, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        total_cost += float(info["daily_cost"])
        total_demand += float(info["demand"])
        total_fulfilled += float(info["fulfilled"])
        backlog_sum += float(info["backlog"])
        steps += 1
        done = terminated or truncated

    fulfillment = (total_fulfilled / total_demand * 100.0) if total_demand > 0.0 else 100.0
    return {
        "total_cost": total_cost,
        "fulfillment_rate": fulfillment,
        "mean_backlog": backlog_sum / max(steps, 1),
    }


def tune_order_up_to(
    config: dict[str, Any],
    scenarios_cfg: dict[str, Any],
    validation_seeds: list[int] | None = None,
    candidate_targets: list[float] | None = None,
    scenarios: list[str] | None = None,
) -> tuple[OrderUpToPolicy, dict[str, Any]]:
    """Select the order-up-to target level using validation seeds only (never test seeds)."""
    out_cfg = config["baselines"]["order_up_to"]
    val_seeds = [int(s) for s in (validation_seeds or out_cfg["validation_seeds"])]
    test_seeds = {int(s) for s in config["evaluation"]["test_seeds"]}
    train_seed = int(config["training"]["seed"])

    if not set(val_seeds).isdisjoint(test_seeds):
        overlap = sorted(set(val_seeds).intersection(test_seeds))
        raise ValueError(f"Validation seeds overlap with held-out test seeds: {overlap}")
    if train_seed in set(val_seeds):
        raise ValueError(f"Validation seeds include training seed {train_seed}")

    candidates = [float(c) for c in (candidate_targets or out_cfg["candidate_targets"])]
    if not candidates:
        raise ValueError("candidate_targets cannot be empty")

    tuning_scenarios = list(scenarios or config["evaluation"]["scenarios"])
    action_cfg = config["action_space"]
    inv_scale = float(config["environment"]["observation_normalization"]["inventory_scale"])

    envs = {
        scn_name: InventoryEnv(scenario=scn_name, config=config, scenarios_cfg=scenarios_cfg)
        for scn_name in tuning_scenarios
    }

    candidate_records: list[dict[str, float]] = []
    best_target = candidates[0]
    best_mean_cost = float("inf")

    for target in candidates:
        policy = FixedBaseStockPolicy(
            target_level=target,
            action_cfg=action_cfg,
            inventory_scale=inv_scale,
            name="candidate_order_up_to",
        )
        costs: list[float] = []
        fulfillments: list[float] = []
        backlogs: list[float] = []

        for scn_name in tuning_scenarios:
            env = envs[scn_name]
            for seed in val_seeds:
                ep = _run_validation_episode(env, policy, seed=seed)
                costs.append(ep["total_cost"])
                fulfillments.append(ep["fulfillment_rate"])
                backlogs.append(ep["mean_backlog"])

        mean_cost = float(np.mean(costs))
        record = {
            "target_level": float(target),
            "mean_cost": mean_cost,
            "std_cost": float(np.std(costs, ddof=1)) if len(costs) > 1 else 0.0,
            "mean_fulfillment_rate": float(np.mean(fulfillments)),
            "mean_backlog": float(np.mean(backlogs)),
            "n_episodes": float(len(costs)),
        }
        candidate_records.append(record)
        if mean_cost < best_mean_cost:
            best_mean_cost = mean_cost
            best_target = float(target)

    tuning_metadata = {
        "policy_name": "tuned_order_up_to",
        "tuning_metric": str(out_cfg.get("tuning_metric", "mean_cost")),
        "selected_target": best_target,
        "best_validation_mean_cost": best_mean_cost,
        "validation_seeds": val_seeds,
        "tuning_scenarios": tuning_scenarios,
        "n_validation_episodes_per_candidate": len(val_seeds) * len(tuning_scenarios),
        "candidate_results": candidate_records,
    }

    tuned_policy = OrderUpToPolicy(
        target_level=best_target,
        action_cfg=action_cfg,
        inventory_scale=inv_scale,
        tuning_metadata=tuning_metadata,
    )
    return tuned_policy, tuning_metadata
