"""CLI script to validate configuration invariants, Gymnasium API, and all 6 scenarios."""

from __future__ import annotations

import argparse
import sys

from gymnasium.utils.env_checker import check_env

from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.utils.config import load_experiment_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate inventory environment and configurations.")
    parser.add_argument("--config", type=str, default=None, help="Path to default config YAML.")
    parser.add_argument("--scenarios", type=str, default=None, help="Path to scenarios YAML.")
    args = parser.parse_args()

    try:
        config, scenarios_cfg = load_experiment_config(args.config, args.scenarios)
        print("[OK] Configuration loaded and validated.")
        for scenario_name in config["evaluation"]["scenarios"]:
            env = InventoryEnv(
                scenario=scenario_name,
                config=config,
                scenarios_cfg=scenarios_cfg,
            )
            check_env(env, skip_render_check=True)
            obs, _ = env.reset(seed=1)
            assert obs.shape == (int(config["project"]["state_features"]),)
            print(f"[OK] Scenario '{scenario_name}' passed Gymnasium check_env.")
        return 0
    except Exception as exc:
        print(f"[ERROR] Environment validation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
