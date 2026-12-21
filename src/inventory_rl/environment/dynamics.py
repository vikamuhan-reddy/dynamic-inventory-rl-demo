"""Core daily transition dynamics, action mapping, and 14-feature observation builder."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from inventory_rl.environment.scenarios import ScenarioSpec, sample_daily_demand, sample_lead_time

# Canonical ordered list of the 14 observation features.
STATE_FEATURE_NAMES: tuple[str, ...] = (
    "on_hand_norm",
    "backlog_norm",
    "inventory_position_norm",
    "pipeline_due_1_norm",
    "pipeline_due_2_norm",
    "pipeline_due_3plus_norm",
    "last_demand_norm",
    "demand_ma_7_norm",
    "demand_std_7_norm",
    "last_lead_time_norm",
    "lead_time_ma_5_norm",
    "storage_capacity_norm",
    "storage_utilization",
    "day_fraction",
)

STATE_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "on_hand_norm": "Current on-hand inventory divided by inventory_scale.",
    "backlog_norm": "Current unfulfilled backlog divided by inventory_scale.",
    "inventory_position_norm": "(on_hand + total_pipeline - backlog) divided by inventory_scale.",
    "pipeline_due_1_norm": "Ordered units arriving on the next transition step divided by inventory_scale.",
    "pipeline_due_2_norm": "Ordered units arriving in 2 steps divided by inventory_scale.",
    "pipeline_due_3plus_norm": "Ordered units arriving in 3 or more steps divided by inventory_scale.",
    "last_demand_norm": "Most recent realized daily demand divided by demand_scale (0 on day 0).",
    "demand_ma_7_norm": "7-day rolling mean of realized demand divided by demand_scale.",
    "demand_std_7_norm": "7-day rolling std of realized demand divided by demand_scale.",
    "last_lead_time_norm": "Most recent realized supplier lead time divided by max_lead_time.",
    "lead_time_ma_5_norm": "Rolling mean of the last 5 realized supplier lead times divided by max_lead_time.",
    "storage_capacity_norm": "Active scenario storage capacity divided by inventory_scale.",
    "storage_utilization": "Ratio of on-hand inventory to active storage capacity (on_hand / storage_capacity).",
    "day_fraction": "Normalized episode progress: current_step / horizon in [0, 1].",
}

DAILY_EVENT_ORDER: tuple[str, ...] = (
    "1. Agent selects discrete action mapped to order quantity (0..200 by 20).",
    "2. Supplier pipeline advances by 1 day; any positive order enters pipeline at sampled lead time.",
    "3. Due orders scheduled for today arrive into on-hand inventory.",
    "4. Daily demand is realized from the active scenario process.",
    "5. Available on-hand stock fulfills prior backlog plus today's demand; unmet obligation becomes backlog.",
    "6. End-of-day inventory, pipeline, overflow above storage capacity, and rolling histories are updated.",
    "7. Ordering, holding, shortage, and storage overflow cost components are computed.",
    "8. Next 14-feature normalized observation is constructed.",
)


@dataclass
class InventoryState:
    """Mutable state of a single inventory simulation episode."""

    day_index: int
    on_hand: float
    backlog: float
    pipeline: np.ndarray
    demand_history: deque[float] = field(default_factory=lambda: deque(maxlen=7))
    lead_time_history: deque[int] = field(default_factory=lambda: deque(maxlen=5))
    cumulative_ordered: float = 0.0
    cumulative_demanded: float = 0.0
    cumulative_fulfilled: float = 0.0
    cumulative_arrived: float = 0.0
    cumulative_cost: float = 0.0


def action_to_order_quantity(action: int, action_cfg: dict[str, Any]) -> float:
    """Map discrete action index in [0, action_count - 1] to order quantity."""
    action_idx = int(action)
    action_count = int(action_cfg["action_count"])
    if action_idx < 0 or action_idx >= action_count:
        raise ValueError(f"Action index {action_idx} out of bounds [0, {action_count - 1}]")
    minimum = float(action_cfg["minimum_order"])
    step = float(action_cfg["order_step"])
    return minimum + action_idx * step


def order_quantity_to_action(quantity: float, action_cfg: dict[str, Any]) -> int:
    """Snap any desired order quantity to the nearest permitted discrete action index."""
    minimum = float(action_cfg["minimum_order"])
    maximum = float(action_cfg["maximum_order"])
    step = float(action_cfg["order_step"])
    action_count = int(action_cfg["action_count"])
    clipped = min(max(float(quantity), minimum), maximum)
    idx = int(round((clipped - minimum) / step))
    return max(0, min(idx, action_count - 1))


def compute_inventory_position(state: InventoryState) -> float:
    """Compute standard inventory position: on_hand + total_in_transit - backlog."""
    return float(state.on_hand + float(np.sum(state.pipeline)) - state.backlog)


def build_observation(
    state: InventoryState,
    scenario: ScenarioSpec,
    horizon: int,
    max_lead_time: int,
    norm_cfg: dict[str, Any],
) -> np.ndarray:
    """Construct the exact 14-feature float32 observation vector."""
    inv_scale = float(norm_cfg["inventory_scale"])
    dem_scale = float(norm_cfg["demand_scale"])
    clip_abs = float(norm_cfg["clip_abs"])

    pipeline_1 = float(state.pipeline[0]) if len(state.pipeline) >= 1 else 0.0
    pipeline_2 = float(state.pipeline[1]) if len(state.pipeline) >= 2 else 0.0
    pipeline_3plus = float(np.sum(state.pipeline[2:])) if len(state.pipeline) >= 3 else 0.0

    inv_position = compute_inventory_position(state)

    if state.demand_history:
        dem_arr = np.asarray(state.demand_history, dtype=np.float64)
        last_demand = float(dem_arr[-1])
        demand_ma_7 = float(np.mean(dem_arr))
        demand_std_7 = float(np.std(dem_arr))
    else:
        last_demand = 0.0
        demand_ma_7 = 0.0
        demand_std_7 = 0.0

    if state.lead_time_history:
        lt_arr = np.asarray(state.lead_time_history, dtype=np.float64)
        last_lt = float(lt_arr[-1])
        lt_ma_5 = float(np.mean(lt_arr))
    else:
        last_lt = 0.0
        lt_ma_5 = 0.0

    storage_cap = max(float(scenario.storage_capacity), 1.0)
    storage_util = float(state.on_hand / storage_cap)
    day_frac = float(state.day_index / max(horizon, 1))

    features = np.array(
        [
            state.on_hand / inv_scale,
            state.backlog / inv_scale,
            inv_position / inv_scale,
            pipeline_1 / inv_scale,
            pipeline_2 / inv_scale,
            pipeline_3plus / inv_scale,
            last_demand / dem_scale,
            demand_ma_7 / dem_scale,
            demand_std_7 / dem_scale,
            last_lt / max(float(max_lead_time), 1.0),
            lt_ma_5 / max(float(max_lead_time), 1.0),
            storage_cap / inv_scale,
            storage_util,
            day_frac,
        ],
        dtype=np.float32,
    )
    features = np.clip(features, -clip_abs, clip_abs).astype(np.float32)
    features[13] = float(np.clip(day_frac, 0.0, 1.0))
    return features


def step_inventory_dynamics(
    state: InventoryState,
    action: int,
    scenario: ScenarioSpec,
    config: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[InventoryState, dict[str, Any]]:
    """Execute one daily transition following DAILY_EVENT_ORDER and return updated state and info."""
    action_cfg = config["action_space"]
    env_cfg = config["environment"]
    horizon = int(config["project"]["horizon"])
    max_lead_time = int(env_cfg["max_lead_time"])
    reward_scale = float(config["training"]["reward_scale"])

    # 1. Agent chooses order
    order_qty = action_to_order_quantity(action, action_cfg)

    # 2. Supplier pipeline is updated
    pipeline = state.pipeline.copy()
    arriving_today = float(pipeline[0])
    if len(pipeline) > 1:
        pipeline[:-1] = pipeline[1:]
    pipeline[-1] = 0.0

    realized_lead_time: int | None = None
    lead_time_hist = deque(state.lead_time_history, maxlen=5)
    if order_qty > 0.0:
        realized_lead_time = sample_lead_time(scenario, rng)
        if realized_lead_time < 1 or realized_lead_time > max_lead_time:
            raise ValueError(
                f"Sampled lead time {realized_lead_time} out of range [1, {max_lead_time}]"
            )
        pipeline[realized_lead_time - 1] += order_qty
        lead_time_hist.append(realized_lead_time)

    # 3. Due orders arrive
    on_hand_after_arrival = state.on_hand + arriving_today

    # 4. Demand is realized
    demand = sample_daily_demand(scenario, day_index=state.day_index, rng=rng)

    # 5. Demand is fulfilled and backlog is updated
    total_obligation = state.backlog + demand
    fulfilled = min(on_hand_after_arrival, total_obligation)
    on_hand_end = on_hand_after_arrival - fulfilled
    backlog_end = total_obligation - fulfilled

    # 6. Inventory and pipeline are updated
    storage_overflow = max(0.0, on_hand_end - scenario.storage_capacity)
    demand_hist = deque(state.demand_history, maxlen=7)
    demand_hist.append(demand)

    # 7. Cost is calculated
    costs = scenario.costs
    fixed_order_cost = float(costs["fixed_order_cost"]) if order_qty > 0.0 else 0.0
    variable_order_cost = float(costs["unit_order_cost"]) * order_qty
    ordering_cost = fixed_order_cost + variable_order_cost
    holding_cost = float(costs["holding_cost_per_unit"]) * on_hand_end
    shortage_cost = float(costs["shortage_cost_per_unit"]) * backlog_end
    overflow_cost = float(costs["overflow_cost_per_unit"]) * storage_overflow
    total_cost = ordering_cost + holding_cost + shortage_cost + overflow_cost
    reward = -total_cost / reward_scale

    next_state = InventoryState(
        day_index=state.day_index + 1,
        on_hand=on_hand_end,
        backlog=backlog_end,
        pipeline=pipeline,
        demand_history=demand_hist,
        lead_time_history=lead_time_hist,
        cumulative_ordered=state.cumulative_ordered + order_qty,
        cumulative_demanded=state.cumulative_demanded + demand,
        cumulative_fulfilled=state.cumulative_fulfilled + fulfilled,
        cumulative_arrived=state.cumulative_arrived + arriving_today,
        cumulative_cost=state.cumulative_cost + total_cost,
    )

    info: dict[str, Any] = {
        "day": state.day_index + 1,
        "horizon": horizon,
        "scenario": scenario.name,
        "action": int(action),
        "order_quantity": float(order_qty),
        "realized_lead_time": realized_lead_time,
        "arriving_today": float(arriving_today),
        "demand": float(demand),
        "fulfilled": float(fulfilled),
        "on_hand": float(on_hand_end),
        "backlog": float(backlog_end),
        "pipeline_total": float(np.sum(pipeline)),
        "inventory_position": compute_inventory_position(next_state),
        "storage_capacity": float(scenario.storage_capacity),
        "storage_overflow": float(storage_overflow),
        "ordering_cost": float(ordering_cost),
        "fixed_order_cost": float(fixed_order_cost),
        "variable_order_cost": float(variable_order_cost),
        "holding_cost": float(holding_cost),
        "shortage_cost": float(shortage_cost),
        "overflow_cost": float(overflow_cost),
        "daily_cost": float(total_cost),
        "reward": float(reward),
        "cumulative_cost": float(next_state.cumulative_cost),
        "cumulative_demanded": float(next_state.cumulative_demanded),
        "cumulative_fulfilled": float(next_state.cumulative_fulfilled),
        "cumulative_ordered": float(next_state.cumulative_ordered),
    }
    return next_state, info
