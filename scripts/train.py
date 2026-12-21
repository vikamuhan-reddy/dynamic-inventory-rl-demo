"""CLI script to train the PPO inventory replenishment agent."""

from __future__ import annotations

import argparse
import sys

from inventory_rl.agents.train_ppo import train_ppo_agent
from inventory_rl.utils.config import load_experiment_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO agent on the dynamic inventory simulator.")
    parser.add_argument("--config", type=str, default=None, help="Path to default config YAML.")
    parser.add_argument("--scenarios", type=str, default=None, help="Path to scenarios YAML.")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total training timesteps.")
    parser.add_argument("--model-name", type=str, default="ppo_inventory", help="Output model stem name.")
    args = parser.parse_args()

    try:
        config, scenarios_cfg = load_experiment_config(args.config, args.scenarios)
        meta = train_ppo_agent(
            config=config,
            scenarios_cfg=scenarios_cfg,
            total_timesteps=args.timesteps,
            model_name=args.model_name,
        )
        print(
            f"[OK] Trained PPO model saved to {meta['model_path']} "
            f"({meta['episodes_completed']} episodes in {meta['training_duration_seconds']}s)"
        )
        return 0
    except Exception as exc:
        print(f"[ERROR] Training failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
