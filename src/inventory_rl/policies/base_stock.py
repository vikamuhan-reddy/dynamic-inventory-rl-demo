"""Fixed base-stock replenishment policy."""

from __future__ import annotations

from typing import Any

import numpy as np

from inventory_rl.environment.dynamics import order_quantity_to_action
from inventory_rl.environment.inventory_env import InventoryEnv


class FixedBaseStockPolicy:
    """Replenish toward a fixed target inventory position snapped to valid discrete actions."""

    def __init__(
        self,
        target_level: float,
        action_cfg: dict[str, Any],
        inventory_scale: float = 300.0,
        name: str = "fixed_base_stock",
    ) -> None:
        if target_level < 0.0:
            raise ValueError(f"target_level must be non-negative, got {target_level}")
        self.target_level = float(target_level)
        self.action_cfg = dict(action_cfg)
        self.inventory_scale = float(inventory_scale)
        self.name = name

    def select_action_from_position(self, inventory_position: float) -> int:
        """Compute desired order (target - inventory_position) and snap to valid discrete action."""
        desired_order = max(0.0, self.target_level - float(inventory_position))
        return order_quantity_to_action(desired_order, self.action_cfg)

    def predict(
        self,
        observation: np.ndarray,
        env: InventoryEnv | None = None,
        deterministic: bool = True,
    ) -> tuple[int, None]:
        """Select action matching Stable-Baselines3's predict(obs, deterministic=...) signature."""
        _ = deterministic
        if env is not None:
            inv_position = env.get_inventory_position()
        else:
            inv_position = float(observation[2]) * self.inventory_scale
        return self.select_action_from_position(inv_position), None
