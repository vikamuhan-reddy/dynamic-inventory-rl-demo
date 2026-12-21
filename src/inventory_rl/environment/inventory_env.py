"""Gymnasium-compatible single-item dynamic inventory environment."""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from inventory_rl.environment.dynamics import (
    DAILY_EVENT_ORDER,
    STATE_FEATURE_DESCRIPTIONS,
    STATE_FEATURE_NAMES,
    InventoryState,
    action_to_order_quantity,
    build_observation,
    compute_inventory_position,
    step_inventory_dynamics,
)
from inventory_rl.environment.scenarios import ScenarioSpec, resolve_scenario
from inventory_rl.utils.config import load_experiment_config


class InventoryEnv(gym.Env[np.ndarray, int]):
    """Single-item 180-day inventory control environment with 14 state features and 11 discrete actions."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: str = "normal_demand",
        config: dict[str, Any] | None = None,
        scenarios_cfg: dict[str, Any] | None = None,
        scenario_pool: list[str] | None = None,
        scenario_spec: ScenarioSpec | None = None,
    ) -> None:
        super().__init__()
        if config is None or scenarios_cfg is None:
            loaded_cfg, loaded_scn = load_experiment_config()
            self.config = config if config is not None else loaded_cfg
            self.scenarios_cfg = scenarios_cfg if scenarios_cfg is not None else loaded_scn
        else:
            self.config = config
            self.scenarios_cfg = scenarios_cfg

        self.horizon = int(self.config["project"]["horizon"])
        self.state_dim = int(self.config["project"]["state_features"])
        if self.state_dim != len(STATE_FEATURE_NAMES):
            raise ValueError(
                f"Configured state_features={self.state_dim} does not match "
                f"STATE_FEATURE_NAMES count={len(STATE_FEATURE_NAMES)}"
            )

        self.action_cfg = self.config["action_space"]
        self.env_cfg = self.config["environment"]
        self.max_lead_time = int(self.env_cfg["max_lead_time"])
        self.norm_cfg = self.env_cfg["observation_normalization"]
        clip_abs = float(self.norm_cfg["clip_abs"])

        self.action_space = spaces.Discrete(int(self.action_cfg["action_count"]))

        low = np.full((self.state_dim,), -clip_abs, dtype=np.float32)
        high = np.full((self.state_dim,), clip_abs, dtype=np.float32)
        # Non-negative features (all except inventory_position_norm at index 2)
        for idx in range(self.state_dim):
            if idx != 2:
                low[idx] = 0.0
        low[13] = 0.0
        high[13] = 1.0
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        if scenario_spec is not None:
            self.scenario_mode = scenario_spec.name
            self.scenario_pool = [scenario_spec]
            self.active_scenario = scenario_spec
        elif scenario == "mixed":
            self.scenario_mode = scenario
            pool = scenario_pool or list(self.config["training"]["train_scenarios"])
            if not pool:
                raise ValueError("scenario_pool cannot be empty when scenario='mixed'")
            self.scenario_pool = [
                resolve_scenario(name, self.config, self.scenarios_cfg) for name in pool
            ]
            self.active_scenario = self.scenario_pool[0]
        else:
            self.scenario_mode = scenario
            self.scenario_pool = [resolve_scenario(scenario, self.config, self.scenarios_cfg)]
            self.active_scenario = self.scenario_pool[0]

        self.state: InventoryState | None = None

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return ordered tuple of the 14 state feature names."""
        return STATE_FEATURE_NAMES

    @property
    def feature_descriptions(self) -> dict[str, str]:
        """Return canonical descriptions for each of the 14 state features."""
        return dict(STATE_FEATURE_DESCRIPTIONS)

    @property
    def daily_event_order(self) -> tuple[str, ...]:
        """Return documented daily transition order."""
        return DAILY_EVENT_ORDER

    def action_to_quantity(self, action: int) -> float:
        """Convert discrete action index to order quantity."""
        return action_to_order_quantity(action, self.action_cfg)

    def get_inventory_position(self) -> float:
        """Return current inventory position (on_hand + total_pipeline - backlog)."""
        if self.state is None:
            raise RuntimeError("Environment must be reset before querying inventory position")
        return compute_inventory_position(self.state)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset episode state reproducibly under the given seed."""
        super().reset(seed=seed)

        override_scenario = options.get("scenario") if options else None
        if override_scenario is not None:
            self.active_scenario = resolve_scenario(
                str(override_scenario), self.config, self.scenarios_cfg
            )
        elif self.scenario_mode == "mixed":
            idx = int(self.np_random.integers(0, len(self.scenario_pool)))
            self.active_scenario = self.scenario_pool[idx]
        else:
            self.active_scenario = self.scenario_pool[0]

        self.state = InventoryState(
            day_index=0,
            on_hand=float(self.env_cfg["initial_inventory"]),
            backlog=float(self.env_cfg["initial_backlog"]),
            pipeline=np.zeros((self.max_lead_time,), dtype=np.float64),
            demand_history=deque(maxlen=7),
            lead_time_history=deque(maxlen=5),
        )

        obs = build_observation(
            state=self.state,
            scenario=self.active_scenario,
            horizon=self.horizon,
            max_lead_time=self.max_lead_time,
            norm_cfg=self.norm_cfg,
        )
        info: dict[str, Any] = {
            "day": 0,
            "scenario": self.active_scenario.name,
            "storage_capacity": float(self.active_scenario.storage_capacity),
            "inventory_position": compute_inventory_position(self.state),
        }
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance the inventory simulation by one day."""
        if self.state is None:
            raise RuntimeError("Environment must be reset before calling step()")
        if not self.action_space.contains(int(action)):
            raise ValueError(f"Invalid action {action!r}; must be in {self.action_space}")

        next_state, info = step_inventory_dynamics(
            state=self.state,
            action=int(action),
            scenario=self.active_scenario,
            config=self.config,
            rng=self.np_random,
        )
        self.state = next_state

        obs = build_observation(
            state=self.state,
            scenario=self.active_scenario,
            horizon=self.horizon,
            max_lead_time=self.max_lead_time,
            norm_cfg=self.norm_cfg,
        )
        terminated = bool(self.state.day_index >= self.horizon)
        truncated = False
        reward = float(info["reward"])
        return obs, reward, terminated, truncated, info
