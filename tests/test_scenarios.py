"""Unit tests for the six inventory stress scenarios (SCN-01 and SCN-02)."""

from __future__ import annotations

import numpy as np
import pytest

from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.environment.scenarios import list_scenario_names, resolve_scenario
from inventory_rl.utils.config import load_experiment_config


EXPECTED_SCENARIOS = [
    "normal_demand",
    "sudden_demand_surge",
    "supplier_delays",
    "changing_demand",
    "compound_stress",
    "limited_storage_cost_shift",
]


def _rollout_scenario(scenario_name: str, seed: int, action: int = 2) -> list[dict]:
    env = InventoryEnv(scenario=scenario_name)
    env.reset(seed=seed)
    infos = []
    done = False
    while not done:
        _, _, terminated, truncated, info = env.step(action)
        infos.append(info)
        done = terminated or truncated
    return infos


def test_all_six_scenarios_load_and_invalid_fails() -> None:
    """SCN-01: All six configured scenarios load cleanly and invalid names raise ValueError."""
    cfg, scn = load_experiment_config()
    names = list_scenario_names(scn)
    assert names == EXPECTED_SCENARIOS
    for name in EXPECTED_SCENARIOS:
        spec = resolve_scenario(name, cfg, scn)
        assert spec.name == name

    with pytest.raises(ValueError, match="Unknown scenario"):
        InventoryEnv(scenario="nonexistent_scenario", config=cfg, scenarios_cfg=scn)


def test_sudden_demand_surge_behavior() -> None:
    """SCN-02: Sudden demand surge spikes demand strictly during surge window [60, 90)."""
    in_surge = []
    out_surge = []
    for seed in range(10, 15):
        infos = _rollout_scenario("sudden_demand_surge", seed=seed)
        in_surge.extend(info["demand"] for info in infos[60:90])
        out_surge.extend(info["demand"] for info in infos[:60] + infos[90:])

    assert float(np.mean(in_surge)) > float(np.mean(out_surge)) + 30.0


def test_supplier_delays_increase_lead_times() -> None:
    """SCN-02: Supplier delays scenario produces substantially longer lead times than normal."""
    normal_lts = []
    delay_lts = []
    for seed in range(20, 25):
        n_infos = _rollout_scenario("normal_demand", seed=seed, action=2)
        d_infos = _rollout_scenario("supplier_delays", seed=seed, action=2)
        normal_lts.extend(i["realized_lead_time"] for i in n_infos if i["realized_lead_time"] is not None)
        delay_lts.extend(i["realized_lead_time"] for i in d_infos if i["realized_lead_time"] is not None)

    assert float(np.mean(delay_lts)) > float(np.mean(normal_lts)) + 1.5


def test_changing_demand_regime_shift() -> None:
    """SCN-02: Changing demand shifts demand across configured phases."""
    phase1 = []
    phase2 = []
    for seed in range(30, 35):
        infos = _rollout_scenario("changing_demand", seed=seed)
        phase1.extend(i["demand"] for i in infos[:60])
        phase2.extend(i["demand"] for i in infos[60:120])

    assert float(np.mean(phase2)) > float(np.mean(phase1)) + 20.0


def test_compound_stress_combines_demand_and_delay_stress() -> None:
    """SCN-02: Compound stress exhibits higher demand, longer lead times, and higher shortage cost."""
    cfg, scn = load_experiment_config()
    norm_spec = resolve_scenario("normal_demand", cfg, scn)
    comp_spec = resolve_scenario("compound_stress", cfg, scn)
    assert comp_spec.costs["shortage_cost_per_unit"] > norm_spec.costs["shortage_cost_per_unit"]

    norm_dem, comp_dem = [], []
    norm_lt, comp_lt = [], []
    for seed in range(40, 45):
        n_infos = _rollout_scenario("normal_demand", seed=seed, action=2)
        c_infos = _rollout_scenario("compound_stress", seed=seed, action=2)
        norm_dem.extend(i["demand"] for i in n_infos)
        comp_dem.extend(i["demand"] for i in c_infos)
        norm_lt.extend(i["realized_lead_time"] for i in n_infos if i["realized_lead_time"] is not None)
        comp_lt.extend(i["realized_lead_time"] for i in c_infos if i["realized_lead_time"] is not None)

    assert float(np.mean(comp_dem)) > float(np.mean(norm_dem)) + 10.0
    assert float(np.mean(comp_lt)) > float(np.mean(norm_lt)) + 1.5


def test_limited_storage_cost_shift_behavior() -> None:
    """SCN-02: Limited storage has smaller capacity and higher holding/overflow/shortage costs."""
    cfg, scn = load_experiment_config()
    norm_spec = resolve_scenario("normal_demand", cfg, scn)
    lim_spec = resolve_scenario("limited_storage_cost_shift", cfg, scn)

    assert lim_spec.storage_capacity < norm_spec.storage_capacity
    assert lim_spec.costs["holding_cost_per_unit"] > norm_spec.costs["holding_cost_per_unit"]
    assert lim_spec.costs["overflow_cost_per_unit"] > norm_spec.costs["overflow_cost_per_unit"]
    assert lim_spec.costs["shortage_cost_per_unit"] > norm_spec.costs["shortage_cost_per_unit"]

    # Over-ordering into limited storage triggers significantly higher overflow cost
    norm_infos = _rollout_scenario("normal_demand", seed=50, action=5)
    lim_infos = _rollout_scenario("limited_storage_cost_shift", seed=50, action=5)
    assert sum(i["overflow_cost"] for i in lim_infos) > sum(i["overflow_cost"] for i in norm_infos)
