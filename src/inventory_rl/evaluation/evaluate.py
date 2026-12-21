"""Full held-out evaluation pipeline across six scenarios and 30 paired seeds per scenario."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from inventory_rl.agents.train_ppo import load_ppo_model
from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.evaluation.metrics import (
    aggregate_overall_metrics,
    aggregate_scenario_metrics,
    compute_episode_metrics,
)
from inventory_rl.evaluation.statistics import compute_all_paired_comparisons
from inventory_rl.policies.base_stock import FixedBaseStockPolicy
from inventory_rl.policies.order_up_to import tune_order_up_to
from inventory_rl.utils.config import load_experiment_config, resolve_project_path, save_yaml
from inventory_rl.utils.logging_utils import configure_logger, ensure_run_directories, save_json
from inventory_rl.utils.reproducibility import collect_environment_versions, make_run_id


class PolicyPredictor(Protocol):
    """Unified policy inference interface shared by PPO and heuristic baselines."""

    def predict(
        self,
        observation: Any,
        env: InventoryEnv | None = None,
        deterministic: bool = True,
    ) -> tuple[Any, Any]:
        ...


class PPOPolicyAdapter:
    """Wrap Stable-Baselines3 PPO model under the unified PolicyPredictor interface."""

    def __init__(self, model: Any, name: str = "ppo") -> None:
        self.model = model
        self.name = name

    def predict(
        self,
        observation: Any,
        env: InventoryEnv | None = None,
        deterministic: bool = True,
    ) -> tuple[int, Any]:
        _ = env
        action, state = self.model.predict(observation, deterministic=deterministic)
        return int(action), state


def rollout_single_episode(
    env: InventoryEnv,
    policy: PolicyPredictor,
    seed: int,
    record_trajectory: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one deterministic episode and return step infos or episode summary + optional trajectory."""
    obs, _ = env.reset(seed=seed)
    done = False
    step_infos: list[dict[str, Any]] = []

    while not done:
        if isinstance(policy, PPOPolicyAdapter):
            action, _ = policy.predict(obs, deterministic=True)
        else:
            action, _ = policy.predict(obs, env=env, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action))
        step_infos.append(info)
        done = terminated or truncated

    metrics = compute_episode_metrics(step_infos)
    trajectory = step_infos if record_trajectory else []
    return metrics, trajectory


def run_evaluation(
    config: dict[str, Any] | None = None,
    scenarios_cfg: dict[str, Any] | None = None,
    model_path: str | Path | None = None,
    model_metadata_path: str | Path | None = None,
    run_id: str | None = None,
    results_root: str | Path | None = None,
    scenarios: list[str] | None = None,
    test_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate PPO, fixed base-stock, and validation-tuned order-up-to on held-out scenario-seed pairs."""
    if config is None or scenarios_cfg is None:
        loaded_cfg, loaded_scn = load_experiment_config()
        config = deepcopy(config if config is not None else loaded_cfg)
        scenarios_cfg = deepcopy(scenarios_cfg if scenarios_cfg is not None else loaded_scn)
    else:
        config = deepcopy(config)
        scenarios_cfg = deepcopy(scenarios_cfg)

    eval_cfg = config["evaluation"]
    eval_scenarios = list(scenarios or eval_cfg["scenarios"])
    eval_seeds = [int(s) for s in (test_seeds or eval_cfg["test_seeds"])]

    resolved_run_id = run_id or make_run_id("eval")
    root_dir = (
        Path(results_root)
        if results_root is not None
        else resolve_project_path(config["outputs"]["root"])
    )
    run_dirs = ensure_run_directories(root_dir, resolved_run_id)
    logger = configure_logger(
        "inventory_rl.evaluate",
        log_file=run_dirs["run_dir"] / "evaluation.log",
    )

    models_dir = resolve_project_path(config["outputs"]["models"])
    resolved_model_path = (
        Path(model_path) if model_path is not None else models_dir / "ppo_inventory.zip"
    )
    resolved_meta_path = (
        Path(model_metadata_path)
        if model_metadata_path is not None
        else resolved_model_path.with_name(f"{resolved_model_path.stem}_metadata.json")
    )

    model_metadata: dict[str, Any] = {}
    if resolved_meta_path.exists():
        with resolved_meta_path.open("r", encoding="utf-8") as handle:
            model_metadata = json.load(handle)

    logger.info("Loading PPO model from %s", resolved_model_path)
    ppo_model = load_ppo_model(resolved_model_path)
    ppo_policy = PPOPolicyAdapter(ppo_model, name="ppo")

    inv_scale = float(config["environment"]["observation_normalization"]["inventory_scale"])
    fixed_target = float(config["baselines"]["fixed_base_stock"]["target_level"])
    fixed_policy = FixedBaseStockPolicy(
        target_level=fixed_target,
        action_cfg=config["action_space"],
        inventory_scale=inv_scale,
        name="fixed_base_stock",
    )

    logger.info("Tuning order-up-to policy exclusively on validation seeds...")
    tuned_policy, tuning_metadata = tune_order_up_to(
        config=config,
        scenarios_cfg=scenarios_cfg,
        scenarios=eval_scenarios,
    )
    logger.info(
        "Tuned order-up-to target selected: S* = %.1f (validation mean cost = %.2f)",
        tuned_policy.target_level,
        tuning_metadata["best_validation_mean_cost"],
    )

    policies: dict[str, PolicyPredictor] = {
        "ppo": ppo_policy,
        "fixed_base_stock": fixed_policy,
        "tuned_order_up_to": tuned_policy,
    }

    episode_rows: list[dict[str, Any]] = []
    trajectory_rows: list[dict[str, Any]] = []
    representative_seed = eval_seeds[0]
    model_identifier = str(model_metadata.get("model_name", resolved_model_path.stem))

    for policy_name, policy in policies.items():
        logger.info("Evaluating policy '%s' across %d scenarios x %d seeds...", policy_name, len(eval_scenarios), len(eval_seeds))
        for scn_name in eval_scenarios:
            env = InventoryEnv(scenario=scn_name, config=config, scenarios_cfg=scenarios_cfg)
            for seed in eval_seeds:
                record_traj = seed == representative_seed
                try:
                    metrics, traj = rollout_single_episode(
                        env=env,
                        policy=policy,
                        seed=seed,
                        record_trajectory=record_traj,
                    )
                    episode_rows.append(
                        {
                            "policy": policy_name,
                            "scenario": scn_name,
                            "seed": seed,
                            **metrics,
                            "status": "success",
                            "error_message": "",
                            "run_id": resolved_run_id,
                            "model_id": model_identifier,
                        }
                    )
                    for step in traj:
                        trajectory_rows.append(
                            {
                                "policy": policy_name,
                                "scenario": scn_name,
                                "seed": seed,
                                "day": step["day"],
                                "on_hand": step["on_hand"],
                                "backlog": step["backlog"],
                                "demand": step["demand"],
                                "order_quantity": step["order_quantity"],
                                "arriving_today": step["arriving_today"],
                                "pipeline_total": step["pipeline_total"],
                                "storage_capacity": step["storage_capacity"],
                                "daily_cost": step["daily_cost"],
                            }
                        )
                except Exception as exc:
                    logger.error(
                        "Episode failed for policy=%s scenario=%s seed=%d: %s",
                        policy_name,
                        scn_name,
                        seed,
                        exc,
                    )
                    episode_rows.append(
                        {
                            "policy": policy_name,
                            "scenario": scn_name,
                            "seed": seed,
                            "total_cost": float("nan"),
                            "fulfillment_rate": float("nan"),
                            "mean_backlog": float("nan"),
                            "final_backlog": float("nan"),
                            "ordering_cost": float("nan"),
                            "fixed_order_cost": float("nan"),
                            "variable_order_cost": float("nan"),
                            "holding_cost": float("nan"),
                            "shortage_cost": float("nan"),
                            "overflow_cost": float("nan"),
                            "total_demand": float("nan"),
                            "total_fulfilled": float("nan"),
                            "total_ordered": float("nan"),
                            "episode_length": 0.0,
                            "status": "failed",
                            "error_message": str(exc),
                            "run_id": resolved_run_id,
                            "model_id": model_identifier,
                        }
                    )

    episode_df = pd.DataFrame(episode_rows)
    trajectory_df = pd.DataFrame(trajectory_rows)

    overall_df = aggregate_overall_metrics(episode_df)
    scenario_df = aggregate_scenario_metrics(episode_df)

    paired_overall_df, paired_scenario_df = compute_all_paired_comparisons(
        episode_df=episode_df,
        baselines=["fixed_base_stock", "tuned_order_up_to"],
        ppo_policy_name="ppo",
        confidence_level=float(eval_cfg.get("confidence_level", 0.95)),
        bootstrap_samples=int(eval_cfg.get("bootstrap_samples", 5000)),
        seed=int(eval_cfg.get("stats_seed", 9999)),
    )

    raw_episodes_path = run_dirs["raw"] / "episode_results.csv"
    raw_traj_path = run_dirs["raw"] / "representative_trajectories.csv"
    overall_csv_path = run_dirs["processed"] / "overall_metrics.csv"
    scenario_csv_path = run_dirs["processed"] / "scenario_metrics.csv"
    paired_csv_path = run_dirs["processed"] / "paired_cost_comparisons.csv"
    scenario_paired_csv_path = run_dirs["processed"] / "scenario_paired_comparisons.csv"

    episode_df.to_csv(raw_episodes_path, index=False)
    trajectory_df.to_csv(raw_traj_path, index=False)
    overall_df.to_csv(overall_csv_path, index=False)
    scenario_df.to_csv(scenario_csv_path, index=False)
    paired_overall_df.to_csv(paired_csv_path, index=False)
    paired_scenario_df.to_csv(scenario_paired_csv_path, index=False)

    tuning_path = save_json(tuning_metadata, run_dirs["processed"] / "baseline_tuning.json")
    seeds_path = save_json(
        {
            "training_seed": int(config["training"]["seed"]),
            "training_episode_seed_start": int(config["training"]["episode_seed_start"]),
            "validation_seeds": list(config["baselines"]["order_up_to"]["validation_seeds"]),
            "held_out_test_seeds": eval_seeds,
            "scenarios": eval_scenarios,
            "representative_trajectory_seed": representative_seed,
        },
        run_dirs["processed"] / "evaluation_seeds.json",
    )
    cfg_snap_path = save_yaml(config, run_dirs["processed"] / "config_snapshot.yaml")
    scn_snap_path = save_yaml(scenarios_cfg, run_dirs["processed"] / "scenarios_snapshot.yaml")

    manifest: dict[str, Any] = {
        "run_id": resolved_run_id,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_label": config["project"].get("implementation_label", "new_provisional_implementation"),
        "scenarios": eval_scenarios,
        "n_test_seeds_per_scenario": len(eval_seeds),
        "episodes_per_policy": len(eval_scenarios) * len(eval_seeds),
        "total_episodes": len(episode_df),
        "failed_episodes": int((episode_df["status"] != "success").sum()),
        "policies": {
            "ppo": {
                "model_path": str(resolved_model_path),
                "model_metadata_path": str(resolved_meta_path),
                "training_seed": model_metadata.get("training_seed", config["training"]["seed"]),
                "training_seeds_count": model_metadata.get("training_seeds_count", 1),
                "actual_timesteps": model_metadata.get("actual_timesteps"),
            },
            "fixed_base_stock": {"target_level": fixed_target},
            "tuned_order_up_to": {
                "selected_target": tuned_policy.target_level,
                "tuning_metadata_path": str(tuning_path),
            },
        },
        "artifacts": {
            "run_dir": str(run_dirs["run_dir"]),
            "raw_episodes_csv": str(raw_episodes_path),
            "representative_trajectories_csv": str(raw_traj_path),
            "overall_metrics_csv": str(overall_csv_path),
            "scenario_metrics_csv": str(scenario_csv_path),
            "paired_cost_comparisons_csv": str(paired_csv_path),
            "scenario_paired_comparisons_csv": str(scenario_paired_csv_path),
            "evaluation_seeds_json": str(seeds_path),
            "config_snapshot": str(cfg_snap_path),
            "scenarios_snapshot": str(scn_snap_path),
        },
        "environment_versions": collect_environment_versions(),
    }
    manifest_path = save_json(manifest, run_dirs["run_dir"] / "manifest.json")
    manifest["manifest_path"] = str(manifest_path)

    logger.info("Evaluation complete. Manifest saved to %s", manifest_path)
    return manifest
