"""Integration tests for paired evaluation, raw outputs, tables, and figures (EVAL-01, EVAL-02, VIS-01)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd

from inventory_rl.agents.train_ppo import train_ppo_agent
from inventory_rl.evaluation.evaluate import run_evaluation
from inventory_rl.utils.config import load_experiment_config
from inventory_rl.visualization.plots import generate_all_reports_and_figures


def test_paired_evaluation_tables_and_figures_end_to_end(tmp_path: Path) -> None:
    """EVAL-01, EVAL-02, VIS-01: Run evaluation across all 6 scenarios with matched pairs and generate reports."""
    cfg, scn = load_experiment_config()
    small_cfg = deepcopy(cfg)
    small_cfg["training"]["ppo"]["n_steps"] = 180
    small_cfg["training"]["ppo"]["batch_size"] = 60
    small_cfg["training"]["ppo"]["n_epochs"] = 2
    small_cfg["training"]["ppo"]["eval_freq"] = 360
    small_cfg["baselines"]["order_up_to"]["candidate_targets"] = [120, 180]
    small_cfg["baselines"]["order_up_to"]["validation_seeds"] = [1000, 1001]
    small_cfg["evaluation"]["bootstrap_samples"] = 200

    models_dir = tmp_path / "models"
    logs_dir = tmp_path / "logs"
    results_dir = tmp_path / "results"

    train_meta = train_ppo_agent(
        config=small_cfg,
        scenarios_cfg=scn,
        total_timesteps=360,
        model_output_dir=models_dir,
        logs_output_dir=logs_dir,
        model_name="eval_test_ppo",
    )

    test_seeds_subset = [2000, 2001]
    manifest = run_evaluation(
        config=small_cfg,
        scenarios_cfg=scn,
        model_path=train_meta["model_path"],
        model_metadata_path=train_meta["metadata_path"],
        run_id="smoke_eval",
        results_root=results_dir,
        test_seeds=test_seeds_subset,
    )

    assert manifest["episodes_per_policy"] == 12  # 6 scenarios * 2 seeds
    assert manifest["failed_episodes"] == 0

    run_dir = Path(manifest["artifacts"]["run_dir"])
    raw_df = pd.read_csv(run_dir / "raw" / "episode_results.csv")
    assert len(raw_df) == 36  # 3 policies * 12 episodes

    # Confirm exact scenario-seed matching across all 3 policies
    ppo_pairs = set(
        zip(
            raw_df[raw_df["policy"] == "ppo"]["scenario"],
            raw_df[raw_df["policy"] == "ppo"]["seed"],
        )
    )
    for pol in ("fixed_base_stock", "tuned_order_up_to"):
        pol_pairs = set(
            zip(
                raw_df[raw_df["policy"] == pol]["scenario"],
                raw_df[raw_df["policy"] == pol]["seed"],
            )
        )
        assert pol_pairs == ppo_pairs

    # Generate tables and figures solely from saved result files (no retraining)
    outputs = generate_all_reports_and_figures(run_dir=run_dir, dpi=100)
    assert len(outputs["tables"]) == 3
    assert len(outputs["figures"]) == 8
    for table_path in outputs["tables"].values():
        assert table_path.exists() and table_path.stat().st_size > 0
    for fig_path in outputs["figures"].values():
        assert fig_path.exists() and fig_path.stat().st_size > 0
