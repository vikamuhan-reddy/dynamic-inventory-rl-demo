"""Tests for out-of-distribution (unknown) scenarios and custom scenario builder."""

from __future__ import annotations

import numpy as np
import pytest

from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.environment.scenarios import build_custom_scenario_spec, resolve_scenario
from inventory_rl.utils.config import load_experiment_config, load_unknown_scenarios_config


def test_unknown_scenarios_are_valid_and_disjoint_from_training() -> None:
    """Unknown preset scenarios validate cleanly and never overlap training or benchmark scenarios."""
    cfg, scn = load_experiment_config()
    unknown_cfg = load_unknown_scenarios_config(cfg)
    assert len(unknown_cfg["scenarios"]) == 5

    reserved = set(cfg["evaluation"]["scenarios"]) | set(cfg["training"]["train_scenarios"]) | set(scn["scenarios"].keys())
    assert reserved.isdisjoint(set(unknown_cfg["scenarios"].keys()))

    for name in unknown_cfg["scenarios"]:
        spec = resolve_scenario(name, cfg, unknown_cfg, is_ood=True)
        assert spec.is_ood is True
        assert len(spec.unseen_challenge) > 0

        env = InventoryEnv(config=cfg, scenarios_cfg=scn, scenario_spec=spec)
        obs, _ = env.reset(seed=9000)
        assert obs.shape == (14,)
        assert env.observation_space.contains(obs)
        assert np.all(np.isfinite(obs))

        done = False
        steps = 0
        while not done:
            obs, reward, terminated, truncated, info = env.step(2)
            assert obs.shape == (14,)
            assert np.all(np.isfinite(obs))
            assert np.isfinite(reward)
            assert info["scenario"] == name
            done = terminated or truncated
            steps += 1
        assert steps == 180


def test_double_surge_demand_spikes_in_both_windows() -> None:
    """double_surge demand spikes significantly inside both shock windows relative to baseline."""
    cfg, scn = load_experiment_config()
    unknown_cfg = load_unknown_scenarios_config(cfg)
    spec = resolve_scenario("ood_double_shock_crisis", cfg, unknown_cfg, is_ood=True)

    w1, w2, base = [], [], []
    for seed in range(9010, 9015):
        env = InventoryEnv(config=cfg, scenarios_cfg=scn, scenario_spec=spec)
        env.reset(seed=seed)
        infos = []
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(3)
            infos.append(info)
            done = terminated or truncated
        w1.extend(i["demand"] for i in infos[30:50])
        w2.extend(i["demand"] for i in infos[110:145])
        base.extend(i["demand"] for i in infos[:30] + infos[50:110] + infos[145:])

    assert float(np.mean(w1)) > float(np.mean(base)) + 30.0
    assert float(np.mean(w2)) > float(np.mean(base)) + 35.0


def test_custom_scenario_spec_validation_and_reproducibility() -> None:
    """Custom ad-hoc ScenarioSpec normalizes probabilities, rejects bad inputs, and replays identically."""
    cfg, scn = load_experiment_config()

    spec = build_custom_scenario_spec(
        name="live_test",
        display_name="Live Test",
        description="Test custom OOD spec",
        demand_cfg={"type": "normal", "mean": 52.0, "std": 14.0},
        lead_time_values=[5, 7, 9],
        lead_time_probabilities=[1.0, 2.0, 1.0],
        storage_capacity=110.0,
        costs_override={"overflow_cost_per_unit": 9.0},
        config=cfg,
    )
    assert abs(sum(spec.lead_time_probabilities) - 1.0) < 1e-9
    assert spec.costs["overflow_cost_per_unit"] == 9.0
    assert spec.is_ood is True

    def _run(seed: int) -> list[float]:
        env = InventoryEnv(config=cfg, scenarios_cfg=scn, scenario_spec=spec)
        env.reset(seed=seed)
        costs = []
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(4)
            costs.append(info["daily_cost"])
            done = terminated or truncated
        return costs

    assert _run(9123) == _run(9123)

    with pytest.raises(ValueError, match="lead_time_values"):
        build_custom_scenario_spec(
            name="bad_lt",
            display_name="Bad LT",
            description="Exceeds max_lead_time",
            demand_cfg={"type": "normal", "mean": 30.0, "std": 5.0},
            lead_time_values=[12],
            lead_time_probabilities=[1.0],
            storage_capacity=150.0,
            costs_override={},
            config=cfg,
        )
