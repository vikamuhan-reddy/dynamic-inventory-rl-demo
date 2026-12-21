"""CLI script to evaluate PPO and baselines and generate tables and figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from inventory_rl.evaluation.evaluate import run_evaluation
from inventory_rl.utils.config import load_experiment_config
from inventory_rl.visualization.plots import generate_all_reports_and_figures


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate policies and generate tables/figures.")
    parser.add_argument("--config", type=str, default=None, help="Path to default config YAML.")
    parser.add_argument("--scenarios", type=str, default=None, help="Path to scenarios YAML.")
    parser.add_argument("--model-path", type=str, default=None, help="Path to trained PPO .zip model.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional custom run directory ID.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating tables/figures.")
    args = parser.parse_args()

    try:
        config, scenarios_cfg = load_experiment_config(args.config, args.scenarios)
        manifest = run_evaluation(
            config=config,
            scenarios_cfg=scenarios_cfg,
            model_path=args.model_path,
            run_id=args.run_id,
        )
        run_dir = Path(manifest["artifacts"]["run_dir"])
        print(f"[OK] Evaluation saved to {run_dir} ({manifest['episodes_per_policy']} episodes/policy)")

        if not args.skip_plots:
            dpi = int(config["outputs"].get("figure_dpi", 300))
            outputs = generate_all_reports_and_figures(run_dir=run_dir, dpi=dpi)
            print(f"[OK] Generated {len(outputs['tables'])} tables and {len(outputs['figures'])} figures.")
        return 0
    except Exception as exc:
        print(f"[ERROR] Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
