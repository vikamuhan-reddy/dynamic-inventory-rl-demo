"""Configuration loading and validation utilities."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"
DEFAULT_SCENARIOS_PATH = PROJECT_ROOT / "config" / "scenarios.yaml"
DEFAULT_UNKNOWN_SCENARIOS_PATH = PROJECT_ROOT / "config" / "unknown_scenarios.yaml"


def resolve_project_path(path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to the project root unless already absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return (root / p).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and ensure its top-level structure is a dictionary."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {file_path}, got {type(data).__name__}")
    return data


def _validate_action_space(action_cfg: dict[str, Any]) -> None:
    if action_cfg.get("type") != "discrete":
        raise ValueError(f"Unsupported action_space.type: {action_cfg.get('type')!r}")

    action_count = int(action_cfg["action_count"])
    min_order = int(action_cfg["minimum_order"])
    max_order = int(action_cfg["maximum_order"])
    step = int(action_cfg["order_step"])

    if action_count <= 0:
        raise ValueError("action_space.action_count must be positive")
    if step <= 0:
        raise ValueError("action_space.order_step must be positive")
    if min_order < 0 or max_order < min_order:
        raise ValueError("action_space bounds must satisfy 0 <= minimum_order <= maximum_order")
    if (max_order - min_order) % step != 0:
        raise ValueError(
            "action_space range (maximum_order - minimum_order) must be divisible by order_step"
        )
    expected_count = (max_order - min_order) // step + 1
    if expected_count != action_count:
        raise ValueError(
            f"Action space mismatch: (max - min) / step + 1 = {expected_count}, "
            f"but action_count = {action_count}"
        )


def _validate_scenarios(
    scenarios_cfg: dict[str, Any],
    required_scenarios: list[str],
    max_lead_time: int,
) -> None:
    if "scenarios" not in scenarios_cfg or not isinstance(scenarios_cfg["scenarios"], dict):
        raise ValueError("scenarios.yaml must define a top-level 'scenarios' mapping")

    defined = scenarios_cfg["scenarios"]
    for name in required_scenarios:
        if name not in defined:
            raise ValueError(
                f"Scenario '{name}' referenced in config is missing from scenarios.yaml. "
                f"Available: {sorted(defined.keys())}"
            )

    for name, spec in defined.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Scenario '{name}' specification must be a mapping")
        storage_cap = float(spec.get("storage_capacity", 0.0))
        if storage_cap <= 0.0:
            raise ValueError(f"Scenario '{name}' storage_capacity must be > 0, got {storage_cap}")

        lead = spec.get("lead_time", {})
        values = lead.get("values", [])
        probs = lead.get("probabilities", [])
        if not values or len(values) != len(probs):
            raise ValueError(f"Scenario '{name}' lead_time values and probabilities must match")
        if any(int(v) < 1 or int(v) > max_lead_time for v in values):
            raise ValueError(
                f"Scenario '{name}' lead_time values {values} must lie in [1, {max_lead_time}]"
            )
        if any(float(p) < 0.0 for p in probs) or abs(sum(float(p) for p in probs) - 1.0) > 1e-6:
            raise ValueError(f"Scenario '{name}' lead_time probabilities must be >= 0 and sum to 1")

        costs = spec.get("costs", {})
        if not isinstance(costs, dict):
            raise ValueError(f"Scenario '{name}' costs must be a mapping")
        for cost_name, cost_val in costs.items():
            if float(cost_val) < 0.0:
                raise ValueError(f"Scenario '{name}' cost '{cost_name}' cannot be negative")


def validate_config(config: dict[str, Any], scenarios_cfg: dict[str, Any]) -> None:
    """Validate critical structural, experimental, and seed-isolation invariants."""
    project = config.get("project", {})
    horizon = int(project.get("horizon", 0))
    state_features = int(project.get("state_features", 0))
    if horizon <= 0:
        raise ValueError(f"project.horizon must be positive, got {horizon}")
    if state_features != 14:
        raise ValueError(f"project.state_features must be 14, got {state_features}")

    _validate_action_space(config["action_space"])

    env_cfg = config.get("environment", {})
    max_lead_time = int(env_cfg.get("max_lead_time", 0))
    if max_lead_time < 1:
        raise ValueError("environment.max_lead_time must be >= 1")
    if float(env_cfg.get("default_storage_capacity", 0.0)) <= 0.0:
        raise ValueError("environment.default_storage_capacity must be > 0")
    for cost_key, cost_val in env_cfg.get("default_costs", {}).items():
        if float(cost_val) < 0.0:
            raise ValueError(f"environment.default_costs.{cost_key} must be >= 0")

    training_cfg = config.get("training", {})
    if float(training_cfg.get("reward_scale", 0.0)) <= 0.0:
        raise ValueError("training.reward_scale must be > 0")
    if int(training_cfg.get("total_timesteps", 0)) <= 0:
        raise ValueError("training.total_timesteps must be > 0")

    train_seed = int(training_cfg["seed"])
    val_seeds = [int(s) for s in config["baselines"]["order_up_to"]["validation_seeds"]]
    test_seeds = [int(s) for s in config["evaluation"]["test_seeds"]]
    seeds_per_scenario = int(config["evaluation"]["seeds_per_scenario"])

    if len(test_seeds) != seeds_per_scenario:
        raise ValueError(
            f"evaluation.seeds_per_scenario ({seeds_per_scenario}) must equal "
            f"len(evaluation.test_seeds) ({len(test_seeds)})"
        )
    if len(set(test_seeds)) != len(test_seeds):
        raise ValueError("evaluation.test_seeds must not contain duplicates")
    if len(set(val_seeds)) != len(val_seeds):
        raise ValueError("baselines.order_up_to.validation_seeds must not contain duplicates")
    if not set(val_seeds).isdisjoint(test_seeds):
        raise ValueError("Validation seeds and held-out test seeds must be strictly disjoint")
    if train_seed in set(test_seeds) or train_seed in set(val_seeds):
        raise ValueError("training.seed must be disjoint from validation and test seeds")

    required_scenarios = list(
        dict.fromkeys(
            list(config["evaluation"]["scenarios"]) + list(training_cfg.get("train_scenarios", []))
        )
    )
    _validate_scenarios(scenarios_cfg, required_scenarios, max_lead_time=max_lead_time)


def load_experiment_config(
    config_path: str | Path | None = None,
    scenarios_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and validate main experiment configuration and scenario definitions."""
    cfg_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    scn_path = Path(scenarios_path) if scenarios_path is not None else DEFAULT_SCENARIOS_PATH
    config = load_yaml(cfg_path)
    scenarios_cfg = load_yaml(scn_path)
    validate_config(config, scenarios_cfg)
    return deepcopy(config), deepcopy(scenarios_cfg)


def load_unknown_scenarios_config(
    config: dict[str, Any],
    unknown_scenarios_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate out-of-distribution (unknown) scenarios kept disjoint from training/test."""
    scn_path = (
        Path(unknown_scenarios_path)
        if unknown_scenarios_path is not None
        else DEFAULT_UNKNOWN_SCENARIOS_PATH
    )
    unknown_cfg = load_yaml(scn_path)
    max_lead_time = int(config["environment"]["max_lead_time"])
    _validate_scenarios(unknown_cfg, required_scenarios=[], max_lead_time=max_lead_time)

    reserved = set(config["evaluation"]["scenarios"]) | set(
        config.get("training", {}).get("train_scenarios", [])
    )
    overlap = sorted(reserved & set(unknown_cfg["scenarios"].keys()))
    if overlap:
        raise ValueError(
            f"Unknown/OOD scenario names must not overlap with training/evaluation scenarios: {overlap}"
        )
    return deepcopy(unknown_cfg)


def save_yaml(data: dict[str, Any], path: str | Path) -> Path:
    """Persist a dictionary to YAML, creating parent directories if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
    return out_path
