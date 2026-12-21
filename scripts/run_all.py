"""End-to-end CLI pipeline: validate environment -> train PPO -> evaluate -> generate plots/tables."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from gymnasium.utils.env_checker import check_env

from inventory_rl.agents.train_ppo import train_ppo_agent
from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.evaluation.evaluate import run_evaluation
from inventory_rl.utils.config import load_experiment_config
from inventory_rl.visualization.plots import generate_all_reports_and_figures


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full inventory RL training, evaluation, and reporting.")
    parser.add_argument("--config", type=str, default=None, help="Path to default config YAML.")
    parser.add_argument("--scenarios", type=str, default=None, help="Path to scenarios YAML.")
    parser.add_argument("--timesteps", type=int, default=None, help="Override PPO training timesteps.")
    parser.add_argument("--model-name", type=str, default="ppo_inventory", help="Model artifact stem.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run ID under results/.")
    args = parser.parse_args()

    try:
        config, scenarios_cfg = load_experiment_config(args.config, args.scenarios)
        print("[1/4] Validating environment across all scenarios...")
        for scn_name in config["evaluation"]["scenarios"]:
            env = InventoryEnv(scenario=scn_name, config=config, scenarios_cfg=scenarios_cfg)
            check_env(env, skip_render_check=True)

        print("[2/4] Training PPO agent...")
        train_meta = train_ppo_agent(
            config=config,
            scenarios_cfg=scenarios_cfg,
            total_timesteps=args.timesteps,
            model_name=args.model_name,
        )

        print("[3/4] Running held-out evaluation (6 scenarios x 30 seeds x 3 policies)...")
        manifest = run_evaluation(
            config=config,
            scenarios_cfg=scenarios_cfg,
            model_path=train_meta["model_path"],
            model_metadata_path=train_meta["metadata_path"],
            run_id=args.run_id,
        )

        run_dir = Path(manifest["artifacts"]["run_dir"])
        print("[4/4] Generating report tables and high-resolution figures...")
        dpi = int(config["outputs"].get("figure_dpi", 300))
        generate_all_reports_and_figures(
            run_dir=run_dir,
            training_history_csv=train_meta["training_history_csv"],
            dpi=dpi,
        )
        print(f"[DONE] Complete run artifacts available in: {run_dir}")
        return 0
    except Exception as exc:
        print(f"[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
