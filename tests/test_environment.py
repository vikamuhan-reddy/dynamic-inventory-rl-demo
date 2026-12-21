"""Unit tests for the Gymnasium inventory environment (ENV-01 through ENV-06 + edge cases)."""

from __future__ import annotations

from copy import deepcopy

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from inventory_rl.environment.dynamics import (
    STATE_FEATURE_NAMES,
    action_to_order_quantity,
    order_quantity_to_action,
)
from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.utils.config import load_experiment_config


def test_env_passes_gymnasium_checker() -> None:
    """ENV-04: Environment conforms strictly to the Gymnasium API."""
    env = InventoryEnv(scenario="normal_demand")
    check_env(env, skip_render_check=True)


def test_reset_observation_shape_and_space() -> None:
    """ENV-01 & ENV-02: Reset returns finite 14-feature observation inside declared Box."""
    env = InventoryEnv(scenario="normal_demand")
    obs, info = env.reset(seed=123)
    assert obs.shape == (14,)
    assert obs.dtype == np.float32
    assert len(env.feature_names) == 14
    assert len(STATE_FEATURE_NAMES) == 14
    assert np.all(np.isfinite(obs))
    assert env.observation_space.contains(obs)
    assert info["day"] == 0
    assert info["scenario"] == "normal_demand"


def test_action_mapping_all_eleven_actions() -> None:
    """ENV-03: Actions 0..10 map to 0, 20, ..., 200 and inverse snaps properly."""
    cfg, _ = load_experiment_config()
    action_cfg = cfg["action_space"]
    env = InventoryEnv(scenario="normal_demand")
    assert env.action_space.n == 11

    expected = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 180.0, 200.0]
    mapped = [action_to_order_quantity(i, action_cfg) for i in range(11)]
    assert mapped == expected
    assert [env.action_to_quantity(i) for i in range(11)] == expected

    assert order_quantity_to_action(-10.0, action_cfg) == 0
    assert order_quantity_to_action(10.0, action_cfg) in (0, 1)
    assert order_quantity_to_action(31.0, action_cfg) == 2
    assert order_quantity_to_action(250.0, action_cfg) == 10

    with pytest.raises(ValueError):
        action_to_order_quantity(11, action_cfg)


def test_episode_horizon_180_steps_and_conservation() -> None:
    """ENV-04 & ENV-05: Episode runs exactly 180 steps and preserves inventory conservation."""
    cfg, scn = load_experiment_config()
    env = InventoryEnv(scenario="normal_demand", config=cfg, scenarios_cfg=scn)
    obs, _ = env.reset(seed=777)
    initial_inv = float(cfg["environment"]["initial_inventory"])
    reward_scale = float(cfg["training"]["reward_scale"])

    for step_idx in range(1, 181):
        action = step_idx % 11
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (14,)
        assert np.all(np.isfinite(obs))
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        assert truncated is False
        assert info["day"] == step_idx

        expected_cost = (
            info["ordering_cost"]
            + info["holding_cost"]
            + info["shortage_cost"]
            + info["overflow_cost"]
        )
        assert info["daily_cost"] == pytest.approx(expected_cost, rel=1e-6, abs=1e-6)
        assert reward == pytest.approx(-info["daily_cost"] / reward_scale, rel=1e-6, abs=1e-6)

        lhs = initial_inv + info["cumulative_ordered"]
        rhs = info["on_hand"] + info["pipeline_total"] + info["cumulative_fulfilled"]
        assert lhs == pytest.approx(rhs, rel=1e-6, abs=1e-6)

        if step_idx < 180:
            assert terminated is False
        else:
            assert terminated is True


def test_zero_demand_and_zero_inventory_edge_cases() -> None:
    """Test zero demand and zero initial inventory with maximum order."""
    cfg, scn = load_experiment_config()
    cfg_zero = deepcopy(cfg)
    scn_zero = deepcopy(scn)
    cfg_zero["environment"]["initial_inventory"] = 0.0
    scn_zero["scenarios"]["normal_demand"]["demand"]["mean"] = 0.0
    scn_zero["scenarios"]["normal_demand"]["demand"]["std"] = 0.0

    env = InventoryEnv(scenario="normal_demand", config=cfg_zero, scenarios_cfg=scn_zero)
    env.reset(seed=5)
    _, _, _, _, info = env.step(0)  # order 0
    assert info["demand"] == 0.0
    assert info["on_hand"] == 0.0
    assert info["backlog"] == 0.0
    assert info["daily_cost"] == 0.0

    # Maximum order arrives after lead time and increases storage overflow when cap is low
    scn_zero["scenarios"]["normal_demand"]["lead_time"] = {"values": [1], "probabilities": [1.0]}
    scn_zero["scenarios"]["normal_demand"]["storage_capacity"] = 100.0
    env2 = InventoryEnv(scenario="normal_demand", config=cfg_zero, scenarios_cfg=scn_zero)
    env2.reset(seed=5)
    _, _, _, _, info1 = env2.step(10)  # order 200 with lead time 1
    assert info1["order_quantity"] == 200.0
    assert info1["pipeline_total"] == 200.0
    assert info1["arriving_today"] == 0.0

    _, _, _, _, info2 = env2.step(0)  # 200 arrives today -> exceeds capacity 100
    assert info2["arriving_today"] == 200.0
    assert info2["on_hand"] == 200.0
    assert info2["storage_overflow"] == 100.0
    assert info2["overflow_cost"] > 0.0


def test_backlog_accumulation_and_recovery() -> None:
    """Verify backlog accumulates when stock is zero and clears when replenishment arrives."""
    cfg, scn = load_experiment_config()
    cfg_b = deepcopy(cfg)
    scn_b = deepcopy(scn)
    cfg_b["environment"]["initial_inventory"] = 0.0
    scn_b["scenarios"]["normal_demand"]["demand"]["mean"] = 30.0
    scn_b["scenarios"]["normal_demand"]["demand"]["std"] = 0.0
    scn_b["scenarios"]["normal_demand"]["lead_time"] = {"values": [2], "probabilities": [1.0]}

    env = InventoryEnv(scenario="normal_demand", config=cfg_b, scenarios_cfg=scn_b)
    env.reset(seed=10)
    _, _, _, _, d1 = env.step(5)  # order 100 (arrives step 3), demand 30
    assert d1["backlog"] == 30.0
    assert d1["shortage_cost"] > 0.0

    _, _, _, _, d2 = env.step(0)  # demand 30 -> total backlog 60
    assert d2["backlog"] == 60.0

    _, _, _, _, d3 = env.step(0)  # 100 arrives, obligation = 60 + 30 = 90 -> on_hand=10, backlog=0
    assert d3["arriving_today"] == 100.0
    assert d3["fulfilled"] == 90.0
    assert d3["on_hand"] == 10.0
    assert d3["backlog"] == 0.0
