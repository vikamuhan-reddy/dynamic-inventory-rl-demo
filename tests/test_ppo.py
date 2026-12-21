"""Unit and smoke tests for PPO training, persistence, and inference (PPO-01 and PPO-02)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from inventory_rl.agents.train_ppo import build_training_env, load_ppo_model, train_ppo_agent
from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.utils.config import load_experiment_config


def test_ppo_smoke_train_save_load_and_predict(tmp_path: Path) -> None:
    """PPO-01 & PPO-02: Smoke training completes, persists artifacts, loads, and predicts valid actions."""
    cfg, scn = load_experiment_config()
    small_cfg = deepcopy(cfg)
    small_cfg["training"]["ppo"]["n_steps"] = 180
    small_cfg["training"]["ppo"]["batch_size"] = 60
    small_cfg["training"]["ppo"]["n_epochs"] = 2
    small_cfg["training"]["ppo"]["eval_freq"] = 360

    models_dir = tmp_path / "models"
    logs_dir = tmp_path / "logs"

    meta = train_ppo_agent(
        config=small_cfg,
        scenarios_cfg=scn,
        total_timesteps=540,
        model_output_dir=models_dir,
        logs_output_dir=logs_dir,
        model_name="smoke_ppo",
    )

    assert Path(meta["model_path"]).exists()
    assert Path(meta["metadata_path"]).exists()
    assert Path(meta["training_history_csv"]).exists()
    assert Path(meta["config_snapshot"]).exists()
    assert Path(meta["scenarios_snapshot"]).exists()
    assert meta["episodes_completed"] >= 2

    loaded = load_ppo_model(meta["model_path"])
    eval_env = InventoryEnv(scenario="normal_demand", config=small_cfg, scenarios_cfg=scn)
    obs, _ = eval_env.reset(seed=small_cfg["evaluation"]["test_seeds"][0])
    for _ in range(10):
        action, _ = loaded.predict(obs, deterministic=True)
        action_int = int(action)
        assert eval_env.action_space.contains(action_int)
        obs, _, terminated, truncated, _ = eval_env.step(action_int)
        if terminated or truncated:
            break


def test_training_env_never_uses_validation_or_test_seeds() -> None:
    """Training wrapper assigns seeds strictly disjoint from validation and held-out test seeds."""
    cfg, scn = load_experiment_config()
    wrapper = build_training_env(cfg, scn)
    forbidden = set(cfg["baselines"]["order_up_to"]["validation_seeds"]) | set(
        cfg["evaluation"]["test_seeds"]
    )
    used_seeds = set()
    for _ in range(12):
        wrapper.reset()
        used_seeds.add(wrapper.episode_seed_start + wrapper._episode_index - 1)
    assert used_seeds.isdisjoint(forbidden)
