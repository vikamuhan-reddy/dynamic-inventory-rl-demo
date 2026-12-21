"""Unit tests for baseline replenishment policies (POL-01 and POL-02)."""

from __future__ import annotations

from copy import deepcopy

import pytest

from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.policies.base_stock import FixedBaseStockPolicy
from inventory_rl.policies.order_up_to import OrderUpToPolicy, tune_order_up_to
from inventory_rl.utils.config import load_experiment_config


def test_fixed_base_stock_returns_valid_actions() -> None:
    """POL-01: Fixed base-stock policy always outputs valid discrete actions 0..10."""
    cfg, scn = load_experiment_config()
    env = InventoryEnv(scenario="normal_demand", config=cfg, scenarios_cfg=scn)
    policy = FixedBaseStockPolicy(
        target_level=float(cfg["baselines"]["fixed_base_stock"]["target_level"]),
        action_cfg=cfg["action_space"],
    )

    obs, _ = env.reset(seed=10)
    done = False
    while not done:
        action, state = policy.predict(obs, env=env, deterministic=True)
        assert state is None
        assert env.action_space.contains(action)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    # Direct inventory position boundary checks
    assert policy.select_action_from_position(160.0) == 0
    assert policy.select_action_from_position(250.0) == 0
    assert policy.select_action_from_position(0.0) == 8  # 160 -> index 8
    assert policy.select_action_from_position(-100.0) == 10  # capped at max 200


def test_order_up_to_tuning_uses_validation_only_and_rejects_test_overlap() -> None:
    """POL-02: Order-up-to tunes on validation seeds, returns valid actions, and blocks test leakage."""
    cfg, scn = load_experiment_config()
    small_cfg = deepcopy(cfg)
    small_cfg["baselines"]["order_up_to"]["candidate_targets"] = [100, 160, 220]
    small_cfg["baselines"]["order_up_to"]["validation_seeds"] = [1000, 1001]

    policy, meta = tune_order_up_to(
        config=small_cfg,
        scenarios_cfg=scn,
        scenarios=["normal_demand", "supplier_delays"],
    )
    assert isinstance(policy, OrderUpToPolicy)
    assert meta["selected_target"] in [100.0, 160.0, 220.0]
    assert len(meta["candidate_results"]) == 3
    assert set(meta["validation_seeds"]).isdisjoint(set(cfg["evaluation"]["test_seeds"]))

    env = InventoryEnv(scenario="normal_demand", config=small_cfg, scenarios_cfg=scn)
    obs, _ = env.reset(seed=500)
    action, _ = policy.predict(obs, env=env)
    assert env.action_space.contains(action)

    # Leakage guard
    with pytest.raises(ValueError, match="overlap"):
        tune_order_up_to(
            config=cfg,
            scenarios_cfg=scn,
            validation_seeds=[cfg["evaluation"]["test_seeds"][0]],
        )
