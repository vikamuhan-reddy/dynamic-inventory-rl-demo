"""Reproducibility and seed-isolation tests (ENV-06 + config seed checks)."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.utils.config import load_experiment_config, validate_config


@pytest.mark.parametrize(
    "scenario_name",
    [
        "normal_demand",
        "sudden_demand_surge",
        "supplier_delays",
        "changing_demand",
        "compound_stress",
        "limited_storage_cost_shift",
    ],
)
def test_identical_seed_produces_identical_trajectory(scenario_name: str) -> None:
    """ENV-06: Fixed seed and action sequence yields bit-for-bit identical episode trajectory."""
    env1 = InventoryEnv(scenario=scenario_name)
    env2 = InventoryEnv(scenario=scenario_name)

    obs1, _ = env1.reset(seed=2024)
    obs2, _ = env2.reset(seed=2024)
    np.testing.assert_allclose(obs1, obs2)

    actions = [(t * 3 + 1) % 11 for t in range(180)]
    for action in actions:
        o1, r1, term1, trunc1, info1 = env1.step(action)
        o2, r2, term2, trunc2, info2 = env2.step(action)
        np.testing.assert_allclose(o1, o2)
        assert r1 == r2
        assert term1 == term2
        assert trunc1 == trunc2
        assert info1["demand"] == info2["demand"]
        assert info1["daily_cost"] == info2["daily_cost"]
        assert info1["realized_lead_time"] == info2["realized_lead_time"]


def test_seed_isolation_validation_rejects_overlap() -> None:
    """Validation, test, and training seeds must be strictly disjoint."""
    cfg, scn = load_experiment_config()
    bad_cfg = deepcopy(cfg)
    bad_cfg["baselines"]["order_up_to"]["validation_seeds"][0] = bad_cfg["evaluation"]["test_seeds"][0]
    with pytest.raises(ValueError, match="disjoint"):
        validate_config(bad_cfg, scn)
