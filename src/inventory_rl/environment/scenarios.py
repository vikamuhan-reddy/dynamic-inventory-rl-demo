"""Scenario definitions and stochastic demand/lead-time sampling."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ScenarioSpec:
    """Resolved scenario configuration combining base environment defaults and scenario overrides."""

    name: str
    display_name: str
    description: str
    demand_cfg: dict[str, Any]
    lead_time_values: tuple[int, ...]
    lead_time_probabilities: tuple[float, ...]
    storage_capacity: float
    costs: dict[str, float]
    is_ood: bool = False
    unseen_challenge: str = ""


def list_scenario_names(scenarios_cfg: dict[str, Any]) -> list[str]:
    """Return ordered list of configured scenario names."""
    return list(scenarios_cfg.get("scenarios", {}).keys())


def resolve_scenario(
    scenario_name: str,
    config: dict[str, Any],
    scenarios_cfg: dict[str, Any],
    *,
    is_ood: bool = False,
) -> ScenarioSpec:
    """Resolve a scenario specification merged with environment cost defaults."""
    scenarios_map = scenarios_cfg.get("scenarios", {})
    if scenario_name not in scenarios_map:
        available = ", ".join(sorted(scenarios_map.keys()))
        raise ValueError(
            f"Unknown scenario '{scenario_name}'. Available scenarios: [{available}]"
        )

    raw = scenarios_map[scenario_name]
    env_cfg = config["environment"]
    merged_costs = {k: float(v) for k, v in env_cfg["default_costs"].items()}
    for k, v in raw.get("costs", {}).items():
        merged_costs[k] = float(v)

    storage_capacity = float(raw.get("storage_capacity", env_cfg["default_storage_capacity"]))
    lead_cfg = raw["lead_time"]

    return ScenarioSpec(
        name=scenario_name,
        display_name=str(raw.get("display_name", scenario_name)),
        description=str(raw.get("description", "")),
        demand_cfg=deepcopy(raw["demand"]),
        lead_time_values=tuple(int(v) for v in lead_cfg["values"]),
        lead_time_probabilities=tuple(float(p) for p in lead_cfg["probabilities"]),
        storage_capacity=storage_capacity,
        costs=merged_costs,
        is_ood=is_ood or bool(raw.get("unseen_challenge")),
        unseen_challenge=str(raw.get("unseen_challenge", "")),
    )


def build_custom_scenario_spec(
    *,
    name: str,
    display_name: str,
    description: str,
    demand_cfg: dict[str, Any],
    lead_time_values: list[int] | tuple[int, ...],
    lead_time_probabilities: list[float] | tuple[float, ...],
    storage_capacity: float,
    costs_override: dict[str, float],
    config: dict[str, Any],
    unseen_challenge: str = "User-defined custom scenario created live (unseen during training).",
) -> ScenarioSpec:
    """Validate and construct an ad-hoc out-of-distribution ScenarioSpec from interactive inputs."""
    max_lead_time = int(config["environment"]["max_lead_time"])
    if storage_capacity <= 0.0:
        raise ValueError(f"storage_capacity must be > 0, got {storage_capacity}")
    if not lead_time_values or len(lead_time_values) != len(lead_time_probabilities):
        raise ValueError("lead_time_values and lead_time_probabilities must have equal non-zero length")
    if any(int(v) < 1 or int(v) > max_lead_time for v in lead_time_values):
        raise ValueError(f"lead_time_values must lie within [1, {max_lead_time}]")
    prob_sum = sum(float(p) for p in lead_time_probabilities)
    if any(float(p) < 0.0 for p in lead_time_probabilities) or prob_sum <= 0.0:
        raise ValueError("lead_time_probabilities must be non-negative with positive sum")
    norm_probs = tuple(float(p) / prob_sum for p in lead_time_probabilities)

    merged_costs = {k: float(v) for k, v in config["environment"]["default_costs"].items()}
    for k, v in costs_override.items():
        if float(v) < 0.0:
            raise ValueError(f"Cost '{k}' cannot be negative, got {v}")
        merged_costs[k] = float(v)

    return ScenarioSpec(
        name=name,
        display_name=display_name,
        description=description,
        demand_cfg=deepcopy(demand_cfg),
        lead_time_values=tuple(int(v) for v in lead_time_values),
        lead_time_probabilities=norm_probs,
        storage_capacity=float(storage_capacity),
        costs=merged_costs,
        is_ood=True,
        unseen_challenge=unseen_challenge,
    )


def sample_daily_demand(
    scenario: ScenarioSpec,
    day_index: int,
    rng: np.random.Generator,
) -> float:
    """Sample non-negative integer daily demand according to the scenario demand process."""
    d_cfg = scenario.demand_cfg
    d_type = d_cfg.get("type", "normal")

    if d_type == "normal":
        mean = float(d_cfg["mean"])
        std = float(d_cfg["std"])
        raw = rng.normal(loc=mean, scale=std)
    elif d_type == "surge":
        start = int(d_cfg["surge_start_day"])
        end = int(d_cfg["surge_end_day"])
        if start <= day_index < end:
            mean = float(d_cfg["surge_mean"])
            std = float(d_cfg["surge_std"])
        else:
            mean = float(d_cfg["mean"])
            std = float(d_cfg["std"])
        raw = rng.normal(loc=mean, scale=std)
    elif d_type == "double_surge":
        s1_start = int(d_cfg["surge1_start_day"])
        s1_end = int(d_cfg["surge1_end_day"])
        s2_start = int(d_cfg["surge2_start_day"])
        s2_end = int(d_cfg["surge2_end_day"])
        if s1_start <= day_index < s1_end:
            mean = float(d_cfg["surge1_mean"])
            std = float(d_cfg["surge1_std"])
        elif s2_start <= day_index < s2_end:
            mean = float(d_cfg["surge2_mean"])
            std = float(d_cfg["surge2_std"])
        else:
            mean = float(d_cfg["mean"])
            std = float(d_cfg["std"])
        raw = rng.normal(loc=mean, scale=std)
    elif d_type == "changing":
        phases = d_cfg.get("phases", [])
        active_phase = None
        for phase in phases:
            if int(phase["start_day"]) <= day_index < int(phase["end_day"]):
                active_phase = phase
                break
        if active_phase is None and phases:
            active_phase = phases[-1]
        if active_phase is None:
            raise ValueError(f"Scenario '{scenario.name}' has no demand phases defined")

        base_mean = float(active_phase["mean"])
        std = float(active_phase["std"])
        amplitude = float(active_phase.get("amplitude", 0.0))
        period = float(active_phase.get("period", 40.0))
        offset_day = day_index - int(active_phase["start_day"])
        cyclical = amplitude * math.sin(2.0 * math.pi * offset_day / max(period, 1.0))
        raw = rng.normal(loc=base_mean + cyclical, scale=std)
    else:
        raise ValueError(f"Unsupported demand type '{d_type}' in scenario '{scenario.name}'")

    return float(max(0, int(round(raw))))


def sample_lead_time(scenario: ScenarioSpec, rng: np.random.Generator) -> int:
    """Sample an integer supplier lead time in days (>= 1)."""
    return int(rng.choice(scenario.lead_time_values, p=scenario.lead_time_probabilities))
