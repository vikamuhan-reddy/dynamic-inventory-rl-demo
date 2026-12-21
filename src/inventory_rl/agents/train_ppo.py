"""PPO agent training, callback logging, model persistence, and inference helpers."""

from __future__ import annotations

from copy import deepcopy
import csv
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.utils.config import load_experiment_config, resolve_project_path, save_yaml
from inventory_rl.utils.logging_utils import configure_logger, save_json
from inventory_rl.utils.reproducibility import collect_environment_versions, set_global_seed


class SeededTrainingWrapper(gym.Wrapper):
    """Assign deterministic disjoint training seeds and balanced scenario sampling across episodes."""

    def __init__(
        self,
        env: InventoryEnv,
        train_scenarios: list[str],
        episode_seed_start: int,
        master_seed: int,
        forbidden_seeds: set[int] | None = None,
    ) -> None:
        super().__init__(env)
        self.train_scenarios = list(train_scenarios)
        self.episode_seed_start = int(episode_seed_start)
        self.master_seed = int(master_seed)
        self.forbidden_seeds = forbidden_seeds or set()
        self._episode_index = 0
        self._scenario_rng = np.random.default_rng(self.master_seed)
        self._shuffled_batch: list[str] = []

    def _next_scenario(self) -> str:
        if not self._shuffled_batch:
            batch = list(self.train_scenarios)
            self._scenario_rng.shuffle(batch)
            self._shuffled_batch = batch
        return self._shuffled_batch.pop()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            return self.env.reset(seed=seed, options=options)

        ep_seed = self.episode_seed_start + self._episode_index
        while ep_seed in self.forbidden_seeds:
            self._episode_index += 1
            ep_seed = self.episode_seed_start + self._episode_index
        self._episode_index += 1

        chosen_scenario = self._next_scenario()
        merged_options = dict(options or {})
        merged_options.setdefault("scenario", chosen_scenario)
        return self.env.reset(seed=ep_seed, options=merged_options)


class TrainingProgressCallback(BaseCallback):
    """Record episode-level training metrics and periodic validation evaluations."""

    def __init__(
        self,
        config: dict[str, Any],
        scenarios_cfg: dict[str, Any],
        eval_freq: int = 10000,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.config = config
        self.scenarios_cfg = scenarios_cfg
        self.eval_freq = max(int(eval_freq), 1)
        self.episode_records: list[dict[str, Any]] = []
        self.validation_records: list[dict[str, Any]] = []
        self._episode_counter = 0
        self._current_cost = 0.0
        self._current_demand = 0.0
        self._current_fulfilled = 0.0
        self._current_backlog_sum = 0.0
        self._current_steps = 0
        self._last_eval_step = 0

        val_seeds = [int(s) for s in config["baselines"]["order_up_to"]["validation_seeds"]]
        self._val_seed = val_seeds[0]
        self._val_scenarios = list(config["evaluation"]["scenarios"])
        self._val_envs = {
            name: InventoryEnv(scenario=name, config=config, scenarios_cfg=scenarios_cfg)
            for name in self._val_scenarios
        }

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        if infos:
            info = infos[0]
            self._current_cost += float(info.get("daily_cost", 0.0))
            self._current_demand += float(info.get("demand", 0.0))
            self._current_fulfilled += float(info.get("fulfilled", 0.0))
            self._current_backlog_sum += float(info.get("backlog", 0.0))
            self._current_steps += 1

            if dones and bool(dones[0]):
                self._episode_counter += 1
                ep_info = info.get("episode", {})
                fulfillment = (
                    (self._current_fulfilled / self._current_demand) * 100.0
                    if self._current_demand > 0.0
                    else 100.0
                )
                self.episode_records.append(
                    {
                        "episode": self._episode_counter,
                        "timesteps": int(self.num_timesteps),
                        "scenario": str(info.get("scenario", "unknown")),
                        "episode_reward": float(ep_info.get("r", -self._current_cost / float(self.config["training"]["reward_scale"]))),
                        "episode_cost": float(self._current_cost),
                        "fulfillment_rate": float(fulfillment),
                        "mean_backlog": float(self._current_backlog_sum / max(self._current_steps, 1)),
                        "final_backlog": float(info.get("backlog", 0.0)),
                        "episode_length": int(self._current_steps),
                    }
                )
                self._current_cost = 0.0
                self._current_demand = 0.0
                self._current_fulfilled = 0.0
                self._current_backlog_sum = 0.0
                self._current_steps = 0

        if (self.num_timesteps - self._last_eval_step) >= self.eval_freq:
            self._last_eval_step = int(self.num_timesteps)
            self._run_validation_check()

        return True

    def _run_validation_check(self) -> None:
        costs: list[float] = []
        fulfillments: list[float] = []
        for scn_name, env in self._val_envs.items():
            obs, _ = env.reset(seed=self._val_seed)
            done = False
            ep_cost = 0.0
            ep_dem = 0.0
            ep_ful = 0.0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(int(action))
                ep_cost += float(info["daily_cost"])
                ep_dem += float(info["demand"])
                ep_ful += float(info["fulfilled"])
                done = terminated or truncated
            costs.append(ep_cost)
            fulfillments.append((ep_ful / ep_dem * 100.0) if ep_dem > 0.0 else 100.0)

        self.validation_records.append(
            {
                "timesteps": int(self.num_timesteps),
                "mean_validation_cost": float(np.mean(costs)),
                "mean_validation_fulfillment": float(np.mean(fulfillments)),
                "validation_seed": int(self._val_seed),
            }
        )


def _write_csv_records(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(records[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def build_training_env(
    config: dict[str, Any],
    scenarios_cfg: dict[str, Any],
) -> SeededTrainingWrapper:
    """Create the isolated PPO training environment and run Gymnasium env_checker."""
    train_cfg = config["training"]
    val_seeds = {int(s) for s in config["baselines"]["order_up_to"]["validation_seeds"]}
    test_seeds = {int(s) for s in config["evaluation"]["test_seeds"]}
    forbidden = val_seeds | test_seeds

    base_env = InventoryEnv(scenario="mixed", config=config, scenarios_cfg=scenarios_cfg)
    check_env(base_env, skip_render_check=True)

    wrapped = SeededTrainingWrapper(
        env=base_env,
        train_scenarios=list(train_cfg["train_scenarios"]),
        episode_seed_start=int(train_cfg["episode_seed_start"]),
        master_seed=int(train_cfg["seed"]),
        forbidden_seeds=forbidden,
    )
    return wrapped


def train_ppo_agent(
    config: dict[str, Any] | None = None,
    scenarios_cfg: dict[str, Any] | None = None,
    total_timesteps: int | None = None,
    model_output_dir: str | Path | None = None,
    logs_output_dir: str | Path | None = None,
    model_name: str = "ppo_inventory",
) -> dict[str, Any]:
    """Train PPO using Stable-Baselines3 and persist model, metadata, config snapshots, and logs."""
    if config is None or scenarios_cfg is None:
        loaded_cfg, loaded_scn = load_experiment_config()
        config = deepcopy(config if config is not None else loaded_cfg)
        scenarios_cfg = deepcopy(scenarios_cfg if scenarios_cfg is not None else loaded_scn)
    else:
        config = deepcopy(config)
        scenarios_cfg = deepcopy(scenarios_cfg)

    train_cfg = config["training"]
    ppo_cfg = train_cfg["ppo"]
    seed = int(train_cfg["seed"])
    timesteps = int(total_timesteps if total_timesteps is not None else train_cfg["total_timesteps"])

    models_dir = (
        Path(model_output_dir)
        if model_output_dir is not None
        else resolve_project_path(config["outputs"]["models"])
    )
    logs_dir = (
        Path(logs_output_dir)
        if logs_output_dir is not None
        else resolve_project_path(config["outputs"]["logs"])
    )
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    logger = configure_logger("inventory_rl.train", log_file=logs_dir / f"{model_name}_train.log")
    set_global_seed(seed)

    logger.info("Building training environment and running Gymnasium check_env...")
    train_env = build_training_env(config, scenarios_cfg)
    monitored_env = Monitor(train_env)
    vec_env = DummyVecEnv([lambda: monitored_env])

    policy_kwargs = {"net_arch": [int(w) for w in ppo_cfg.get("net_arch", [128, 128])]}
    model = PPO(
        policy=str(ppo_cfg.get("policy", "MlpPolicy")),
        env=vec_env,
        learning_rate=float(ppo_cfg["learning_rate"]),
        n_steps=int(ppo_cfg["n_steps"]),
        batch_size=int(ppo_cfg["batch_size"]),
        n_epochs=int(ppo_cfg["n_epochs"]),
        gamma=float(ppo_cfg["gamma"]),
        gae_lambda=float(ppo_cfg["gae_lambda"]),
        clip_range=float(ppo_cfg["clip_range"]),
        ent_coef=float(ppo_cfg["ent_coef"]),
        vf_coef=float(ppo_cfg["vf_coef"]),
        max_grad_norm=float(ppo_cfg["max_grad_norm"]),
        policy_kwargs=policy_kwargs,
        seed=seed,
        verbose=0,
        device="auto",
    )

    eval_freq = int(ppo_cfg.get("eval_freq", 10000))
    callback = TrainingProgressCallback(config=config, scenarios_cfg=scenarios_cfg, eval_freq=eval_freq)

    logger.info("Starting PPO training: timesteps=%d, seed=%d", timesteps, seed)
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)
    elapsed_sec = time.perf_counter() - t0
    logger.info("Completed PPO training in %.2f seconds (%d episodes)", elapsed_sec, len(callback.episode_records))

    model_zip_path = models_dir / f"{model_name}.zip"
    model.save(str(model_zip_path))

    history_csv = logs_dir / f"{model_name}_training_history.csv"
    val_csv = logs_dir / f"{model_name}_validation_curve.csv"
    _write_csv_records(callback.episode_records, history_csv)
    _write_csv_records(callback.validation_records, val_csv)

    cfg_snapshot = save_yaml(config, models_dir / f"{model_name}_config_snapshot.yaml")
    scn_snapshot = save_yaml(scenarios_cfg, models_dir / f"{model_name}_scenarios_snapshot.yaml")

    metadata: dict[str, Any] = {
        "model_name": model_name,
        "model_path": str(model_zip_path),
        "algorithm": "PPO",
        "implementation_label": config["project"].get("implementation_label", "new_provisional_implementation"),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_seed": seed,
        "training_seeds_count": 1,
        "episode_seed_start": int(train_cfg["episode_seed_start"]),
        "train_scenarios": list(train_cfg["train_scenarios"]),
        "total_timesteps_configured": timesteps,
        "actual_timesteps": int(model.num_timesteps),
        "episodes_completed": len(callback.episode_records),
        "training_duration_seconds": round(elapsed_sec, 3),
        "reward_scale": float(train_cfg["reward_scale"]),
        "ppo_hyperparameters": deepcopy(ppo_cfg),
        "training_history_csv": str(history_csv),
        "validation_curve_csv": str(val_csv),
        "config_snapshot": str(cfg_snapshot),
        "scenarios_snapshot": str(scn_snapshot),
        "environment_versions": collect_environment_versions(),
    }
    meta_path = save_json(metadata, models_dir / f"{model_name}_metadata.json")
    metadata["metadata_path"] = str(meta_path)

    vec_env.close()
    return metadata


def load_ppo_model(model_path: str | Path, device: str = "auto") -> PPO:
    """Load a saved Stable-Baselines3 PPO model for inference."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"PPO model file not found: {path}")
    return PPO.load(str(path), device=device)
