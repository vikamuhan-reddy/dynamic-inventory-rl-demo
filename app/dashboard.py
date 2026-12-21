"""Interactive Streamlit demo dashboard for dynamic inventory optimization."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from inventory_rl.agents.train_ppo import load_ppo_model
from inventory_rl.environment.dynamics import (
    DAILY_EVENT_ORDER,
    STATE_FEATURE_DESCRIPTIONS,
    STATE_FEATURE_NAMES,
)
from inventory_rl.environment.inventory_env import InventoryEnv
from inventory_rl.environment.scenarios import (
    ScenarioSpec,
    build_custom_scenario_spec,
    resolve_scenario,
)
from inventory_rl.evaluation.evaluate import PPOPolicyAdapter
from inventory_rl.evaluation.metrics import compute_episode_metrics
from inventory_rl.policies.base_stock import FixedBaseStockPolicy
from inventory_rl.policies.order_up_to import OrderUpToPolicy
from inventory_rl.utils.config import (
    PROJECT_ROOT,
    load_experiment_config,
    load_unknown_scenarios_config,
    resolve_project_path,
)

POLICY_ORDER: tuple[str, ...] = ("ppo", "tuned_order_up_to", "fixed_base_stock")
UI_POLICY_LABELS: dict[str, str] = {
    "ppo": "PPO Agent",
    "tuned_order_up_to": "Tuned Order-Up-To",
    "fixed_base_stock": "Fixed Base-Stock",
}
UI_POLICY_COLORS: dict[str, str] = {
    "ppo": "#10b981",               # Emerald
    "tuned_order_up_to": "#f59e0b", # Amber
    "fixed_base_stock": "#ef4444",  # Crimson
}
COST_COMPONENT_COLORS: dict[str, str] = {
    "Ordering": "#3b82f6",
    "Holding": "#10b981",
    "Shortage": "#ef4444",
    "Overflow": "#8b5cf6",
}

CUSTOM_QUICK_PRESETS: dict[str, dict[str, Any]] = {
    "Black Friday Double Spike": {
        "ood_custom_demand_type": "double_surge",
        "ood_base_mean": 42.0,
        "ood_base_std": 10.0,
        "ood_s1_range": (25, 50),
        "ood_s1_mean": 96.0,
        "ood_s2_range": (115, 150),
        "ood_s2_mean": 110.0,
        "ood_lt_range": (4, 8),
        "ood_lt_bias": "Mostly Long / Delayed",
        "ood_cap": 210.0,
        "ood_fixed": 45.0,
        "ood_unit": 1.6,
        "ood_hold": 0.8,
        "ood_short": 14.0,
        "ood_overflow": 4.5,
    },
    "Supply Chain Collapse (6–10d)": {
        "ood_custom_demand_type": "normal",
        "ood_base_mean": 44.0,
        "ood_base_std": 12.0,
        "ood_lt_range": (6, 10),
        "ood_lt_bias": "Mostly Long / Delayed",
        "ood_cap": 250.0,
        "ood_fixed": 50.0,
        "ood_unit": 1.7,
        "ood_hold": 0.7,
        "ood_short": 13.0,
        "ood_overflow": 4.0,
    },
    "Tiny Warehouse Panic (Cap 80)": {
        "ood_custom_demand_type": "normal",
        "ood_base_mean": 46.0,
        "ood_base_std": 15.0,
        "ood_lt_range": (2, 5),
        "ood_lt_bias": "Uniform",
        "ood_cap": 80.0,
        "ood_fixed": 60.0,
        "ood_unit": 2.2,
        "ood_hold": 2.0,
        "ood_short": 16.0,
        "ood_overflow": 12.0,
    },
    "Wild Seasonal Wave": {
        "ood_custom_demand_type": "changing",
        "ood_base_mean": 45.0,
        "ood_base_std": 14.0,
        "ood_amp": 38.0,
        "ood_period": 28.0,
        "ood_lt_range": (1, 8),
        "ood_lt_bias": "Uniform",
        "ood_cap": 180.0,
        "ood_fixed": 40.0,
        "ood_unit": 1.5,
        "ood_hold": 1.0,
        "ood_short": 12.0,
        "ood_overflow": 5.5,
    },
}


# ---------------------------------------------------------------------------
# Styling & HTML Micro-Components
# ---------------------------------------------------------------------------

def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }
        .hero-card {
            background: linear-gradient(125deg, rgba(16, 185, 129, 0.16) 0%, rgba(59, 130, 246, 0.16) 52%, rgba(139, 92, 246, 0.14) 100%);
            border: 1px solid rgba(128, 128, 128, 0.28);
            border-radius: 1rem;
            padding: 1.25rem 1.5rem 1.1rem 1.5rem;
            margin-bottom: 0.9rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin: 0 0 0.35rem 0;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            opacity: 0.86;
            margin: 0 0 0.85rem 0;
            max-width: 960px;
        }
        .hero-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.8rem;
        }
        .pill {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            border: 1px solid rgba(128, 128, 128, 0.32);
            background: rgba(128, 128, 128, 0.10);
        }
        .pill-green {
            border-color: rgba(16, 185, 129, 0.55);
            background: rgba(16, 185, 129, 0.18);
        }
        .pill-amber {
            border-color: rgba(245, 158, 11, 0.55);
            background: rgba(245, 158, 11, 0.18);
        }
        .pill-blue {
            border-color: rgba(59, 130, 246, 0.50);
            background: rgba(59, 130, 246, 0.16);
        }
        .hero-stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 0.6rem;
        }
        .hero-stat {
            border: 1px solid rgba(128, 128, 128, 0.24);
            border-radius: 0.65rem;
            padding: 0.55rem 0.8rem;
            background: rgba(128, 128, 128, 0.08);
        }
        .hero-stat-label {
            font-size: 0.71rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            opacity: 0.72;
            font-weight: 600;
        }
        .hero-stat-value {
            font-size: 1.25rem;
            font-weight: 800;
            margin-top: 0.1rem;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.24);
            border-radius: 0.75rem;
            padding: 0.75rem 0.95rem;
            background: rgba(128, 128, 128, 0.05);
            transition: transform 140ms ease, border-color 140ms ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-1px);
            border-color: rgba(16, 185, 129, 0.55);
        }
        .sc-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.7rem;
            margin: 0.6rem 0 0.85rem 0;
        }
        .sc-card {
            border: 1px solid rgba(128, 128, 128, 0.26);
            border-radius: 0.8rem;
            padding: 0.8rem 0.95rem;
            background: rgba(128, 128, 128, 0.055);
        }
        .sc-card-title {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            opacity: 0.74;
            font-weight: 700;
        }
        .sc-card-val {
            font-size: 1.45rem;
            font-weight: 800;
            margin: 0.15rem 0 0.35rem 0;
        }
        .sc-card-sub {
            font-size: 0.78rem;
            opacity: 0.78;
        }
        .bar-track {
            width: 100%;
            height: 0.55rem;
            border-radius: 999px;
            background: rgba(128, 128, 128, 0.22);
            overflow: hidden;
            margin: 0.3rem 0;
        }
        .bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        .action-gauge {
            display: grid;
            grid-template-columns: repeat(11, 1fr);
            gap: 0.28rem;
            margin: 0.55rem 0 0.65rem 0;
        }
        .action-slot {
            text-align: center;
            padding: 0.42rem 0.1rem;
            border-radius: 0.45rem;
            font-size: 0.76rem;
            font-weight: 600;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: rgba(128, 128, 128, 0.07);
            opacity: 0.72;
        }
        .action-slot-active {
            opacity: 1.0;
            font-weight: 800;
            color: #ffffff;
            background: linear-gradient(135deg, #10b981, #059669);
            border-color: #059669;
            box-shadow: 0 2px 10px rgba(16, 185, 129, 0.35);
            transform: scale(1.04);
        }
        .reason-box {
            border-left: 3px solid #10b981;
            background: rgba(16, 185, 129, 0.09);
            padding: 0.55rem 0.85rem;
            border-radius: 0 0.5rem 0.5rem 0;
            font-size: 0.86rem;
            margin-bottom: 0.7rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_banner(
    config: dict[str, Any],
    bundle: dict[str, Any] | None,
    has_ppo: bool,
    active_model_name: str,
    tuned_target: float,
    n_ood_presets: int,
) -> None:
    model_cls = "pill pill-green" if has_ppo else "pill pill-amber"
    model_txt = f"PPO Ready ({active_model_name})" if has_ppo else "PPO Missing"
    fixed_target = float(config["baselines"]["fixed_base_stock"]["target_level"])

    stat_cards = [
        ("Environment", f"{config['project']['horizon']}d × {config['project']['state_features']}f"),
        ("Discrete Actions", f"{config['action_space']['action_count']} (0–200 by 20)"),
        ("Baselines", f"S*={tuned_target:.0f} | Fix={fixed_target:.0f}"),
    ]
    if bundle is not None and not bundle["overall"].empty and not bundle["paired"].empty:
        ppo_row = bundle["overall"][bundle["overall"]["policy"] == "ppo"]
        if not ppo_row.empty:
            stat_cards.append(("PPO Fulfillment", f"{float(ppo_row['mean_fulfillment_rate'].iloc[0]):.2f}%"))
        p_fix = bundle["paired"][bundle["paired"]["comparison"] == "ppo_minus_fixed_base_stock"]
        p_tun = bundle["paired"][bundle["paired"]["comparison"] == "ppo_minus_tuned_order_up_to"]
        if not p_fix.empty:
            stat_cards.append(("vs Fixed Cost", f"{float(p_fix['pct_difference_vs_b'].iloc[0]):+.1f}%"))
        if not p_tun.empty:
            stat_cards.append(("vs Tuned Cost", f"{float(p_tun['pct_difference_vs_b'].iloc[0]):+.1f}%"))

    stats_html = "".join(
        f'<div class="hero-stat">'
        f'<div class="hero-stat-label">{html.escape(label)}</div>'
        f'<div class="hero-stat-value">{html.escape(val)}</div>'
        f'</div>'
        for label, val in stat_cards
    )

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">📦 Uncertainty-Aware Dynamic Inventory Optimization</div>
            <div class="hero-subtitle">
                Interactive Reinforcement Learning control room comparing a trained <b>Proximal Policy Optimization (PPO)</b> agent
                against classical inventory baselines across <b>6 benchmark scenarios</b> and a live
                <b>Unknown / Out-of-Distribution (OOD) stress lab</b>.
            </div>
            <div class="hero-pill-row">
                <span class="{model_cls}">● {html.escape(model_txt)}</span>
                <span class="pill pill-blue">Interactive Hover, Zoom &amp; Pan Charts</span>
                <span class="pill pill-blue">Day-by-Day Supply Chain Inspector</span>
                <span class="pill pill-amber">OOD Lab: {n_ood_presets} Unseen Presets + Custom Builder</span>
            </div>
            <div class="hero-stats">{stats_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data Loading, Rollouts & Policy Utilities
# ---------------------------------------------------------------------------

def _discover_run_dirs(results_root: Path) -> list[Path]:
    if not results_root.exists():
        return []
    runs = [
        p
        for p in results_root.iterdir()
        if p.is_dir() and (p / "manifest.json").exists()
    ]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def _load_run_bundle(run_dir: Path) -> dict[str, Any]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    overall_df = pd.read_csv(run_dir / "processed" / "overall_metrics.csv")
    scenario_df = pd.read_csv(run_dir / "processed" / "scenario_metrics.csv")
    paired_df = pd.read_csv(run_dir / "processed" / "paired_cost_comparisons.csv")
    scn_paired_path = run_dir / "processed" / "scenario_paired_comparisons.csv"
    scn_paired_df = pd.read_csv(scn_paired_path) if scn_paired_path.exists() else pd.DataFrame()
    tuning_path = run_dir / "processed" / "baseline_tuning.json"
    tuning_meta = json.loads(tuning_path.read_text(encoding="utf-8")) if tuning_path.exists() else {}
    return {
        "manifest": manifest,
        "overall": overall_df,
        "scenario": scenario_df,
        "paired": paired_df,
        "scenario_paired": scn_paired_df,
        "tuning": tuning_meta,
    }


def _load_training_logs() -> tuple[pd.DataFrame, pd.DataFrame]:
    hist_path = PROJECT_ROOT / "logs" / "ppo_inventory_training_history.csv"
    val_path = PROJECT_ROOT / "logs" / "ppo_inventory_validation_curve.csv"
    hist_df = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    val_df = pd.read_csv(val_path) if val_path.exists() else pd.DataFrame()
    return hist_df, val_df


@st.cache_resource(show_spinner=False)
def _cached_load_ppo(model_path_str: str) -> Any:
    return load_ppo_model(model_path_str)


def _rollout_episode_with_observations(
    env: InventoryEnv,
    policy: Any,
    seed: int,
) -> tuple[dict[str, float], pd.DataFrame, list[np.ndarray]]:
    """Run one deterministic 180-day episode and capture daily infos plus pre-decision observations."""
    obs, _ = env.reset(seed=seed)
    done = False
    step_infos: list[dict[str, Any]] = []
    pre_step_obs: list[np.ndarray] = []

    while not done:
        pre_step_obs.append(obs.copy())
        if isinstance(policy, PPOPolicyAdapter):
            action, _ = policy.predict(obs, deterministic=True)
        else:
            action, _ = policy.predict(obs, env=env, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action))
        step_infos.append(info)
        done = terminated or truncated

    metrics = compute_episode_metrics(step_infos)
    return metrics, pd.DataFrame(step_infos), pre_step_obs


def _build_policies(
    config: dict[str, Any],
    bundle: dict[str, Any] | None,
    default_model_path: Path,
) -> tuple[dict[str, Any], str | None, float, Path]:
    inv_scale = float(config["environment"]["observation_normalization"]["inventory_scale"])
    fixed_target = float(config["baselines"]["fixed_base_stock"]["target_level"])
    tuned_target = fixed_target
    if bundle is not None:
        tuned_target = float(bundle["manifest"]["policies"]["tuned_order_up_to"]["selected_target"])

    model_path = default_model_path
    if bundle is not None:
        manifest_model = Path(bundle["manifest"]["policies"]["ppo"]["model_path"])
        if manifest_model.exists():
            model_path = manifest_model

    policies: dict[str, Any] = {}
    missing_ppo_msg: str | None = None
    if model_path.exists():
        policies["ppo"] = PPOPolicyAdapter(_cached_load_ppo(str(model_path)))
    else:
        missing_ppo_msg = (
            f"Trained PPO model not found at `{model_path}`. "
            "Dashboard never retrains PPO automatically. Run `python scripts/train.py` first."
        )

    policies["tuned_order_up_to"] = OrderUpToPolicy(
        target_level=tuned_target,
        action_cfg=config["action_space"],
        inventory_scale=inv_scale,
    )
    policies["fixed_base_stock"] = FixedBaseStockPolicy(
        target_level=fixed_target,
        action_cfg=config["action_space"],
        inventory_scale=inv_scale,
    )
    return policies, missing_ppo_msg, tuned_target, model_path


def _format_scenario_summary(spec: ScenarioSpec) -> dict[str, str]:
    d_cfg = spec.demand_cfg
    d_type = d_cfg.get("type", "normal")
    if d_type == "normal":
        demand_desc = f"Normal(mean={d_cfg['mean']}, std={d_cfg['std']})"
    elif d_type == "surge":
        demand_desc = (
            f"Base({d_cfg['mean']}±{d_cfg['std']}) + Surge({d_cfg['surge_mean']}±{d_cfg['surge_std']} "
            f"days {d_cfg['surge_start_day']}–{d_cfg['surge_end_day']})"
        )
    elif d_type == "double_surge":
        demand_desc = (
            f"Base({d_cfg['mean']}±{d_cfg['std']}) + Shock1({d_cfg['surge1_mean']}±{d_cfg['surge1_std']} "
            f"d{d_cfg['surge1_start_day']}–{d_cfg['surge1_end_day']}) + Shock2({d_cfg['surge2_mean']}±"
            f"{d_cfg['surge2_std']} d{d_cfg['surge2_start_day']}–{d_cfg['surge2_end_day']})"
        )
    elif d_type == "changing":
        phases = d_cfg.get("phases", [])
        if len(phases) == 1 and float(phases[0].get("amplitude", 0.0)) > 0:
            p0 = phases[0]
            demand_desc = (
                f"Cyclical Wave({p0['mean']}±{p0['amplitude']} sin, period {p0['period']}d, std={p0['std']})"
            )
        else:
            demand_desc = f"{len(phases)}-Phase Regime Shift"
    else:
        demand_desc = str(d_type)

    exp_lt = sum(v * p for v, p in zip(spec.lead_time_values, spec.lead_time_probabilities))
    lt_desc = f"{min(spec.lead_time_values)}–{max(spec.lead_time_values)}d (mean {exp_lt:.2f}d)"
    cost_desc = (
        f"Order={spec.costs['fixed_order_cost']:.0f}+{spec.costs['unit_order_cost']:.1f}/u | "
        f"Hold={spec.costs['holding_cost_per_unit']:.1f}/u | "
        f"Short={spec.costs['shortage_cost_per_unit']:.1f}/u | "
        f"Overflow={spec.costs['overflow_cost_per_unit']:.1f}/u"
    )
    return {
        "demand_desc": demand_desc,
        "lt_desc": lt_desc,
        "storage_cap": f"{spec.storage_capacity:.0f} units",
        "cost_desc": cost_desc,
    }


def _ood_feature_flag(feature_name: str, val: float) -> str:
    if feature_name == "storage_capacity_norm" and (val < 0.39 or val > 0.88):
        return "Outside training capacity (120–260)"
    if feature_name in ("last_lead_time_norm", "lead_time_ma_5_norm") and val > 0.701:
        return "Above training max lead time (7d)"
    if feature_name == "demand_ma_7_norm" and val > 0.90:
        return "High demand beyond typical surge"
    if feature_name == "demand_std_7_norm" and val > 0.25:
        return "Elevated volatility"
    if feature_name == "storage_utilization" and val > 1.0:
        return "Overflow above capacity"
    if feature_name == "backlog_norm" and val > 0.50:
        return "Severe backlog stress"
    return "In typical range"


def _describe_state_decision(
    obs_vec: np.ndarray,
    config: dict[str, Any],
    order_qty: float,
    policy_label: str,
) -> str:
    inv_scale = float(config["environment"]["observation_normalization"]["inventory_scale"])
    dem_scale = float(config["environment"]["observation_normalization"]["demand_scale"])
    max_lt = float(config["environment"]["max_lead_time"])

    on_hand = float(obs_vec[0]) * inv_scale
    backlog = float(obs_vec[1]) * inv_scale
    inv_pos = float(obs_vec[2]) * inv_scale
    dem_ma7 = float(obs_vec[7]) * dem_scale
    lt_ma5 = float(obs_vec[10]) * max_lt
    cap = max(float(obs_vec[11]) * inv_scale, 1.0)
    util_pct = float(obs_vec[12]) * 100.0

    cues: list[str] = []
    if backlog > 5:
        cues.append(f"active backlog ({backlog:.0f} u)")
    if dem_ma7 > 55:
        cues.append(f"elevated 7d demand ({dem_ma7:.1f} u/d)")
    elif dem_ma7 < 20 and dem_ma7 > 0:
        cues.append(f"low 7d demand ({dem_ma7:.1f} u/d)")
    if lt_ma5 > 4.5:
        cues.append(f"long recent lead times ({lt_ma5:.1f} d avg)")
    if util_pct > 95:
        cues.append(f"tight warehouse headroom ({util_pct:.0f}% full)")
    elif util_pct < 35:
        cues.append(f"low on-hand stock ({on_hand:.0f}/{cap:.0f} u)")

    cue_text = ", ".join(cues) if cues else f"balanced inventory position ({inv_pos:.0f} u)"
    action_note = "holds off ordering (0 u)" if order_qty == 0 else f"orders {order_qty:.0f} u"
    return (
        f"<b>State summary before decision:</b> Facing {cue_text}, <b>{html.escape(policy_label)}</b> {action_note} "
        f"(descriptive context of observed features; not a causal weight attribution)."
    )


# ---------------------------------------------------------------------------
# Interactive Altair Charts
# ---------------------------------------------------------------------------

def _shock_windows_df(scenario_spec: ScenarioSpec) -> pd.DataFrame:
    d_cfg = scenario_spec.demand_cfg
    d_type = d_cfg.get("type", "normal")
    rows = []
    if d_type == "surge":
        rows.append(
            {
                "start": int(d_cfg["surge_start_day"]) + 1,
                "end": int(d_cfg["surge_end_day"]),
                "label": "Surge Window",
                "color": "#f59e0b",
            }
        )
    elif d_type == "double_surge":
        rows.append(
            {
                "start": int(d_cfg["surge1_start_day"]) + 1,
                "end": int(d_cfg["surge1_end_day"]),
                "label": "Shock 1",
                "color": "#ef4444",
            }
        )
        rows.append(
            {
                "start": int(d_cfg["surge2_start_day"]) + 1,
                "end": int(d_cfg["surge2_end_day"]),
                "label": "Shock 2",
                "color": "#8b5cf6",
            }
        )
    return pd.DataFrame(rows)


def _policy_color_scale(keys: list[str]) -> alt.Scale:
    return alt.Scale(
        domain=[UI_POLICY_LABELS[k] for k in keys],
        range=[UI_POLICY_COLORS[k] for k in keys],
    )


def _day_marker_layer(selected_day: int) -> alt.Chart:
    return (
        alt.Chart(pd.DataFrame({"day": [selected_day]}))
        .mark_rule(color="#64748b", strokeDash=[4, 3], strokeWidth=1.5)
        .encode(x="day:Q")
    )


def _render_interactive_trajectories(
    rollouts: dict[str, tuple[dict[str, float], pd.DataFrame, list[np.ndarray]]],
    plot_keys: list[str],
    primary_key: str,
    scenario_spec: ScenarioSpec,
    selected_day: int,
    layout_mode: str,
    panel4_mode: str,
) -> None:
    color_scale = _policy_color_scale(plot_keys)
    primary_df = rollouts[primary_key][1].copy()
    cap_val = float(primary_df["storage_capacity"].iloc[0])
    day_marker = _day_marker_layer(selected_day)

    long_parts = []
    for k in plot_keys:
        df_k = rollouts[k][1].copy()
        df_k["Policy"] = UI_POLICY_LABELS[k]
        long_parts.append(df_k)
    long_df = pd.concat(long_parts, ignore_index=True)

    chart_h = 255 if layout_mode == "2×2 Interactive Grid" else 280

    # Chart 1: Inventory & Pipeline
    inv_lines = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2.1)
        .encode(
            x=alt.X("day:Q", title="Simulation Day"),
            y=alt.Y("on_hand:Q", title="Units"),
            color=alt.Color("Policy:N", scale=color_scale, legend=alt.Legend(orient="top", title=None)),
            tooltip=[
                alt.Tooltip("day:Q", title="Day"),
                alt.Tooltip("Policy:N"),
                alt.Tooltip("on_hand:Q", title="On-Hand", format=".0f"),
                alt.Tooltip("pipeline_total:Q", title="In-Transit", format=".0f"),
                alt.Tooltip("backlog:Q", title="Backlog", format=".0f"),
            ],
        )
    )
    pipe_df = primary_df[["day", "pipeline_total"]].copy()
    pipe_line = (
        alt.Chart(pipe_df)
        .mark_line(color="#8b5cf6", strokeDash=[5, 4], strokeWidth=1.6, opacity=0.85)
        .encode(
            x="day:Q",
            y="pipeline_total:Q",
            tooltip=[
                alt.Tooltip("day:Q", title="Day"),
                alt.Tooltip("pipeline_total:Q", title=f"{UI_POLICY_LABELS[primary_key]} Pipeline", format=".0f"),
            ],
        )
    )
    cap_rule = (
        alt.Chart(pd.DataFrame({"cap": [cap_val]}))
        .mark_rule(color="#94a3b8", strokeDash=[2, 3], strokeWidth=1.4)
        .encode(y="cap:Q")
    )
    chart_inv = (
        (inv_lines + pipe_line + cap_rule + day_marker)
        .properties(
            height=chart_h,
            title=alt.TitleParams(
                text="Inventory On-Hand & In-Transit Pipeline",
                subtitle=f"Dashed violet = {UI_POLICY_LABELS[primary_key]} pipeline | Dotted gray = Storage cap ({cap_val:.0f} u)",
            ),
        )
        .interactive(bind_y=False)
    )

    # Chart 2: Demand & Shaded Shock Windows
    dem_df = primary_df[["day", "demand"]].copy()
    dem_df["MA7"] = dem_df["demand"].rolling(window=7, min_periods=1).mean()
    shock_df = _shock_windows_df(scenario_spec)

    dem_bars = (
        alt.Chart(dem_df)
        .mark_area(color="#64748b", opacity=0.22, line={"color": "#64748b", "strokeWidth": 1.0})
        .encode(
            x=alt.X("day:Q", title="Simulation Day"),
            y=alt.Y("demand:Q", title="Demand (units)"),
            tooltip=[
                alt.Tooltip("day:Q", title="Day"),
                alt.Tooltip("demand:Q", title="Daily Demand", format=".0f"),
                alt.Tooltip("MA7:Q", title="7-Day Avg", format=".1f"),
            ],
        )
    )
    dem_ma = (
        alt.Chart(dem_df)
        .mark_line(color="#f97316", strokeWidth=2.4)
        .encode(x="day:Q", y="MA7:Q")
    )
    layers_dem = []
    if not shock_df.empty:
        layers_dem.append(
            alt.Chart(shock_df)
            .mark_rect(opacity=0.14)
            .encode(
                x="start:Q",
                x2="end:Q",
                color=alt.Color("color:N", scale=None),
                tooltip=[alt.Tooltip("label:N", title="Event"), alt.Tooltip("start:Q"), alt.Tooltip("end:Q")],
            )
        )
    layers_dem.extend([dem_bars, dem_ma, day_marker])
    chart_dem = (
        alt.layer(*layers_dem)
        .properties(
            height=chart_h,
            title=alt.TitleParams(
                text="Demand Profile & 7-Day Moving Average",
                subtitle="Shaded regions mark sudden shock / surge windows (drag to zoom)",
            ),
        )
        .interactive(bind_y=False)
    )

    # Chart 3: Daily Ordering Decisions
    order_chart = (
        alt.Chart(long_df)
        .mark_line(interpolate="step-after", strokeWidth=1.8, opacity=0.9)
        .encode(
            x=alt.X("day:Q", title="Simulation Day"),
            y=alt.Y("order_quantity:Q", title="Order Qty (0–200)", scale=alt.Scale(domain=[0, 210])),
            color=alt.Color("Policy:N", scale=color_scale, legend=alt.Legend(orient="top", title=None)),
            tooltip=[
                alt.Tooltip("day:Q", title="Day"),
                alt.Tooltip("Policy:N"),
                alt.Tooltip("order_quantity:Q", title="Order Qty", format=".0f"),
                alt.Tooltip("action:Q", title="Action Index"),
                alt.Tooltip("realized_lead_time:Q", title="Lead Time (d)"),
            ],
        )
    )
    chart_ord = (
        (order_chart + day_marker)
        .properties(
            height=chart_h,
            title=alt.TitleParams(
                text="Daily Ordering Decisions (Discrete 0–200)",
                subtitle="Step plot shows exact replenishment actions taken each day",
            ),
        )
        .interactive(bind_y=False)
    )

    # Chart 4: Backlog OR Cumulative Cost Race
    if panel4_mode == "Cumulative Cost Race":
        p4_line = (
            alt.Chart(long_df)
            .mark_line(strokeWidth=2.3)
            .encode(
                x=alt.X("day:Q", title="Simulation Day"),
                y=alt.Y("cumulative_cost:Q", title="Cumulative Cost"),
                color=alt.Color("Policy:N", scale=color_scale, legend=alt.Legend(orient="top", title=None)),
                tooltip=[
                    alt.Tooltip("day:Q", title="Day"),
                    alt.Tooltip("Policy:N"),
                    alt.Tooltip("cumulative_cost:Q", title="Cumulative Cost", format=",.1f"),
                    alt.Tooltip("daily_cost:Q", title="Daily Cost", format=",.1f"),
                ],
            )
        )
        chart_p4 = (
            (p4_line + day_marker)
            .properties(
                height=chart_h,
                title=alt.TitleParams(
                    text="Cumulative Cost Race (Lower Is Better)",
                    subtitle="Watch cost gaps widen during shocks & delays",
                ),
            )
            .interactive(bind_y=False)
        )
    else:
        p4_line = (
            alt.Chart(long_df)
            .mark_line(strokeWidth=2.1)
            .encode(
                x=alt.X("day:Q", title="Simulation Day"),
                y=alt.Y("backlog:Q", title="Backlog (units)"),
                color=alt.Color("Policy:N", scale=color_scale, legend=alt.Legend(orient="top", title=None)),
                tooltip=[
                    alt.Tooltip("day:Q", title="Day"),
                    alt.Tooltip("Policy:N"),
                    alt.Tooltip("backlog:Q", title="End Backlog", format=".0f"),
                    alt.Tooltip("shortage_cost:Q", title="Shortage Cost", format=",.1f"),
                ],
            )
        )
        chart_p4 = (
            (p4_line + day_marker)
            .properties(
                height=chart_h,
                title=alt.TitleParams(
                    text="Unfulfilled Backlog Trajectory",
                    subtitle="Lower backlog avoids compounding shortage penalties",
                ),
            )
            .interactive(bind_y=False)
        )

    if layout_mode == "2×2 Interactive Grid":
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.altair_chart(chart_inv, width="stretch")
        with r1c2:
            st.altair_chart(chart_dem, width="stretch")
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.altair_chart(chart_ord, width="stretch")
        with r2c2:
            st.altair_chart(chart_p4, width="stretch")
    else:
        st.altair_chart(chart_inv, width="stretch")
        st.altair_chart(chart_dem, width="stretch")
        st.altair_chart(chart_ord, width="stretch")
        st.altair_chart(chart_p4, width="stretch")


def _render_cost_breakdown_chart(
    rollouts: dict[str, tuple[dict[str, float], pd.DataFrame, list[np.ndarray]]],
    title: str,
) -> None:
    keys = [k for k in POLICY_ORDER if k in rollouts]
    rows = []
    for k in keys:
        m = rollouts[k][0]
        total = max(m["total_cost"], 1e-9)
        for label, col in [
            ("Ordering", "ordering_cost"),
            ("Holding", "holding_cost"),
            ("Shortage", "shortage_cost"),
            ("Overflow", "overflow_cost"),
        ]:
            val = float(m[col])
            rows.append(
                {
                    "Policy": UI_POLICY_LABELS[k],
                    "Component": label,
                    "Cost": val,
                    "Share (%)": round(val / total * 100.0, 1),
                    "Total": round(m["total_cost"], 2),
                }
            )
    bdf = pd.DataFrame(rows)
    chart = (
        alt.Chart(bdf)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("Policy:N", sort=[UI_POLICY_LABELS[k] for k in keys], title=None),
            y=alt.Y("Cost:Q", title="Episode Cost (cost units)"),
            color=alt.Color(
                "Component:N",
                scale=alt.Scale(
                    domain=list(COST_COMPONENT_COLORS.keys()),
                    range=list(COST_COMPONENT_COLORS.values()),
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Policy:N"),
                alt.Tooltip("Component:N"),
                alt.Tooltip("Cost:Q", format=",.2f"),
                alt.Tooltip("Share (%):Q", format=".1f"),
                alt.Tooltip("Total:Q", title="Episode Total", format=",.2f"),
            ],
        )
        .properties(height=275, title=title)
    )
    st.altair_chart(chart, width="stretch")


# ---------------------------------------------------------------------------
# Day-by-Day Supply Chain Control Room & Decision Inspector
# ---------------------------------------------------------------------------

def _render_decision_inspector(
    rollouts: dict[str, tuple[dict[str, float], pd.DataFrame, list[np.ndarray]]],
    primary_key: str,
    config: dict[str, Any],
    default_day: int,
    key_prefix: str,
    show_ood_flags: bool = False,
) -> int:
    horizon = int(config["project"]["horizon"])
    primary_df = rollouts[primary_key][1]
    primary_obs = rollouts[primary_key][2]
    day_state_key = f"{key_prefix}_day_slider"

    if day_state_key not in st.session_state:
        st.session_state[day_state_key] = min(max(default_day, 1), horizon)

    # Smart quick-jump & step controls
    peak_dem_day = int(primary_df.loc[primary_df["demand"].idxmax(), "day"])
    peak_bl_day = int(primary_df.loc[primary_df["backlog"].idxmax(), "day"])
    if "ppo" in rollouts and "tuned_order_up_to" in rollouts:
        diff_daily = rollouts["tuned_order_up_to"][1]["daily_cost"] - rollouts["ppo"][1]["daily_cost"]
        best_save_day = int(primary_df.loc[diff_daily.idxmax(), "day"])
    else:
        best_save_day = int(primary_df.loc[primary_df["daily_cost"].idxmax(), "day"])

    nav_cols = st.columns([1, 1, 1, 1, 1.5, 1.5, 1.8])
    if nav_cols[0].button("◀ -10d", key=f"{key_prefix}_m10", width="stretch"):
        st.session_state[day_state_key] = max(1, int(st.session_state[day_state_key]) - 10)
    if nav_cols[1].button("◀ -1d", key=f"{key_prefix}_m1", width="stretch"):
        st.session_state[day_state_key] = max(1, int(st.session_state[day_state_key]) - 1)
    if nav_cols[2].button("▶ +1d", key=f"{key_prefix}_p1", width="stretch"):
        st.session_state[day_state_key] = min(horizon, int(st.session_state[day_state_key]) + 1)
    if nav_cols[3].button("▶ +10d", key=f"{key_prefix}_p10", width="stretch"):
        st.session_state[day_state_key] = min(horizon, int(st.session_state[day_state_key]) + 10)
    if nav_cols[4].button(f"Peak Demand (d{peak_dem_day})", key=f"{key_prefix}_jdem", width="stretch"):
        st.session_state[day_state_key] = peak_dem_day
    if nav_cols[5].button(f"Peak Backlog (d{peak_bl_day})", key=f"{key_prefix}_jbl", width="stretch"):
        st.session_state[day_state_key] = peak_bl_day
    if nav_cols[6].button(f"Top PPO Gain (d{best_save_day})", key=f"{key_prefix}_jsav", width="stretch"):
        st.session_state[day_state_key] = best_save_day

    selected_day = int(
        st.slider(
            "Inspect Simulation Day",
            min_value=1,
            max_value=horizon,
            key=day_state_key,
        )
    )
    day_idx = selected_day - 1
    day_row = primary_df.iloc[day_idx]
    obs_vec = primary_obs[day_idx]

    # Visual Warehouse & Flow Snapshot Cards
    inv_scale = float(config["environment"]["observation_normalization"]["inventory_scale"])
    cap = max(float(day_row["storage_capacity"]), 1.0)
    on_hand = float(day_row["on_hand"])
    util_pct = on_hand / cap * 100.0
    fill_w = min(util_pct, 100.0)
    fill_color = "#10b981" if util_pct < 80 else ("#f59e0b" if util_pct <= 100 else "#ef4444")
    p1 = float(obs_vec[3]) * inv_scale
    p2 = float(obs_vec[4]) * inv_scale
    p3 = float(obs_vec[5]) * inv_scale
    pipe_total = float(day_row["pipeline_total"])
    demand_today = float(day_row["demand"])
    fulfilled_today = float(day_row["fulfilled"])
    bl_today = float(day_row["backlog"])
    arriving_today = float(day_row["arriving_today"])
    order_qty = float(day_row["order_quantity"])

    demand_fill = min((fulfilled_today / max(demand_today, 1.0)) * 100.0, 100.0) if demand_today > 0 else 100.0

    st.markdown(
        f"""
        <div class="sc-grid">
            <div class="sc-card">
                <div class="sc-card-title">Warehouse On-Hand (Day {selected_day})</div>
                <div class="sc-card-val">{on_hand:.0f} / {cap:.0f} u</div>
                <div class="bar-track"><div class="bar-fill" style="width:{fill_w:.1f}%;background:{fill_color};"></div></div>
                <div class="sc-card-sub">Utilization: <b>{util_pct:.1f}%</b> {'(OVERFLOW!)' if util_pct > 100 else ''}</div>
            </div>
            <div class="sc-card">
                <div class="sc-card-title">In-Transit Pipeline</div>
                <div class="sc-card-val">{pipe_total:.0f} u</div>
                <div class="sc-card-sub">Pre-decision: Due 1d: <b>{p1:.0f}</b> · 2d: <b>{p2:.0f}</b> · 3+d: <b>{p3:.0f}</b></div>
                <div class="sc-card-sub">Arrived today: <b>{arriving_today:.0f} u</b></div>
            </div>
            <div class="sc-card">
                <div class="sc-card-title">Demand &amp; Fulfillment</div>
                <div class="sc-card-val">{fulfilled_today:.0f} / {demand_today:.0f} u</div>
                <div class="bar-track"><div class="bar-fill" style="width:{demand_fill:.1f}%;background:#3b82f6;"></div></div>
                <div class="sc-card-sub">End Backlog: <b>{bl_today:.0f} u</b> · Daily Cost: <b>{float(day_row['daily_cost']):,.1f}</b></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Discrete 11-Action Visual Gauge
    chosen_action = int(day_row["action"])
    min_o = int(config["action_space"]["minimum_order"])
    step_o = int(config["action_space"]["order_step"])
    cnt_o = int(config["action_space"]["action_count"])
    slots_html = "".join(
        f'<div class="action-slot {"action-slot-active" if idx == chosen_action else ""}">{min_o + idx * step_o}</div>'
        for idx in range(cnt_o)
    )
    st.markdown(
        f'<div style="font-size:0.8rem;font-weight:700;opacity:0.78;margin-top:0.2rem;">'
        f'{html.escape(UI_POLICY_LABELS[primary_key])} — Discrete Action Slot #{chosen_action} ({order_qty:.0f} units ordered)</div>'
        f'<div class="action-gauge">{slots_html}</div>'
        f'<div class="reason-box">{_describe_state_decision(obs_vec, config, order_qty, UI_POLICY_LABELS[primary_key])}</div>',
        unsafe_allow_html=True,
    )

    # Side-by-side policy comparison on this exact day
    day_compare_rows = []
    for k in POLICY_ORDER:
        if k not in rollouts:
            continue
        r_k = rollouts[k][1].iloc[day_idx]
        day_compare_rows.append(
            {
                "Policy": UI_POLICY_LABELS[k],
                "Action #": int(r_k["action"]),
                "Order (units)": float(r_k["order_quantity"]),
                "End On-Hand": float(r_k["on_hand"]),
                "In-Transit": float(r_k["pipeline_total"]),
                "End Backlog": float(r_k["backlog"]),
                "Daily Cost": round(float(r_k["daily_cost"]), 2),
            }
        )
    st.dataframe(pd.DataFrame(day_compare_rows), width="stretch", hide_index=True)

    with st.expander(
        f"14 State Features Observed Before Day {selected_day} ({UI_POLICY_LABELS[primary_key]})"
    ):
        feat_rows = []
        for idx, name in enumerate(STATE_FEATURE_NAMES):
            val = float(obs_vec[idx])
            flag = _ood_feature_flag(name, val) if show_ood_flags else "In typical range"
            feat_rows.append(
                {
                    "Index": idx,
                    "Feature": name,
                    "Normalized Value": round(val, 4),
                    "Status": "Alert" if flag != "In typical range" else "Normal",
                    "OOD Range Check": flag,
                    "Description": STATE_FEATURE_DESCRIPTIONS[name],
                }
            )
        fdf = pd.DataFrame(feat_rows)
        feat_chart = (
            alt.Chart(fdf)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y("Feature:N", sort=list(STATE_FEATURE_NAMES), title=None),
                x=alt.X("Normalized Value:Q", title="Normalized Observation Value"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(domain=["Normal", "Alert"], range=["#10b981", "#f59e0b"]),
                    legend=None,
                ),
                tooltip=["Index:Q", "Feature:N", "Normalized Value:Q", "OOD Range Check:N", "Description:N"],
            )
            .properties(height=300, title=f"Normalized 14-Feature State Vector — Day {selected_day}")
        )
        st.altair_chart(feat_chart, width="stretch")
        display_cols = ["Index", "Feature", "Normalized Value", "Description"]
        if show_ood_flags:
            display_cols.insert(3, "OOD Range Check")
        st.dataframe(fdf[display_cols], width="stretch", hide_index=True)

    with st.expander("Full 180-Day Decision & Cost Log + Download CSV"):
        log_cols = [
            "day",
            "action",
            "order_quantity",
            "arriving_today",
            "demand",
            "fulfilled",
            "on_hand",
            "pipeline_total",
            "backlog",
            "ordering_cost",
            "holding_cost",
            "shortage_cost",
            "overflow_cost",
            "daily_cost",
        ]
        avail = [c for c in log_cols if c in primary_df.columns]
        st.dataframe(primary_df[avail], width="stretch", hide_index=True)
        st.download_button(
            label="Download 180-Day Trajectory (CSV)",
            data=primary_df[avail].to_csv(index=False).encode("utf-8"),
            file_name=f"trajectory_{key_prefix}_{primary_key}.csv",
            mime="text/csv",
            key=f"{key_prefix}_dl_traj",
        )

    return selected_day


# ---------------------------------------------------------------------------
# Unknown / Out-of-Distribution Stress Lab
# ---------------------------------------------------------------------------

def _evaluate_spec_multi_seed(
    spec: ScenarioSpec,
    config: dict[str, Any],
    scenarios_cfg: dict[str, Any],
    policies: dict[str, Any],
    seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[dict[str, Any]] = []
    for pol_key in POLICY_ORDER:
        if pol_key not in policies:
            continue
        env = InventoryEnv(config=config, scenarios_cfg=scenarios_cfg, scenario_spec=spec)
        for seed in seeds:
            m, _, _ = _rollout_episode_with_observations(env, policies[pol_key], seed=seed)
            records.append(
                {
                    "scenario": spec.name,
                    "scenario_display": spec.display_name,
                    "policy": pol_key,
                    "seed": int(seed),
                    "total_cost": m["total_cost"],
                    "fulfillment_rate": m["fulfillment_rate"],
                    "mean_backlog": m["mean_backlog"],
                    "final_backlog": m["final_backlog"],
                    "ordering_cost": m["ordering_cost"],
                    "holding_cost": m["holding_cost"],
                    "shortage_cost": m["shortage_cost"],
                    "overflow_cost": m["overflow_cost"],
                }
            )
    raw_df = pd.DataFrame(records)
    summary_rows = []
    for pol_key in POLICY_ORDER:
        sub = raw_df[raw_df["policy"] == pol_key]
        if sub.empty:
            continue
        summary_rows.append(
            {
                "Scenario": spec.display_name,
                "Policy": UI_POLICY_LABELS[pol_key],
                "policy_key": pol_key,
                "Seeds": len(sub),
                "Mean Cost": round(float(sub["total_cost"].mean()), 2),
                "Std Cost": round(float(sub["total_cost"].std(ddof=1)) if len(sub) > 1 else 0.0, 2),
                "Fulfillment (%)": round(float(sub["fulfillment_rate"].mean()), 2),
                "Mean Backlog": round(float(sub["mean_backlog"].mean()), 2),
                "Final Backlog": round(float(sub["final_backlog"].mean()), 2),
            }
        )
    return raw_df, pd.DataFrame(summary_rows)


def _compute_lead_time_distribution(
    lt_min: int,
    lt_max: int,
    bias_profile: str,
) -> tuple[list[int], list[float]]:
    values = list(range(lt_min, lt_max + 1))
    n = len(values)
    if n == 1:
        return values, [1.0]
    if bias_profile == "Uniform":
        weights = [1.0] * n
    elif bias_profile == "Mostly Short":
        weights = [float(n - i) for i in range(n)]
    else:
        weights = [float(i + 1) for i in range(n)]
    total = sum(weights)
    return values, [w / total for w in weights]


def _build_custom_scenario_from_ui(config: dict[str, Any]) -> ScenarioSpec:
    default_costs = config["environment"]["default_costs"]
    defaults: dict[str, Any] = {
        "ood_custom_demand_type": "double_surge",
        "ood_base_mean": 40.0,
        "ood_base_std": 12.0,
        "ood_s_range": (45, 95),
        "ood_s_mean": 92.0,
        "ood_s_std": 18.0,
        "ood_s1_range": (25, 55),
        "ood_s1_mean": 88.0,
        "ood_s2_range": (115, 150),
        "ood_s2_mean": 96.0,
        "ood_amp": 32.0,
        "ood_period": 32.0,
        "ood_lt_range": (4, 9),
        "ood_lt_bias": "Mostly Long / Delayed",
        "ood_cap": 160.0,
        "ood_fixed": float(default_costs["fixed_order_cost"]),
        "ood_unit": float(default_costs["unit_order_cost"]),
        "ood_hold": 1.0,
        "ood_short": 12.0,
        "ood_overflow": 5.0,
    }
    for dk, dv in defaults.items():
        st.session_state.setdefault(dk, dv)

    st.markdown("**Quick-Load Shock Presets** *(one click to test dramatic unseen crises live)*:")
    preset_cols = st.columns(len(CUSTOM_QUICK_PRESETS))
    for col, (p_label, p_vals) in zip(preset_cols, CUSTOM_QUICK_PRESETS.items()):
        if col.button(p_label, key=f"qpreset_{p_label}", width="stretch"):
            for k, v in p_vals.items():
                st.session_state[k] = v

    col_d, col_lt, col_c = st.columns(3)
    with col_d:
        st.markdown("**Demand Process**")
        demand_pattern = st.selectbox(
            "Demand Pattern",
            options=["double_surge", "surge", "changing", "normal"],
            format_func=lambda x: {
                "double_surge": "Double Shock (2 Surges)",
                "surge": "Single Sudden Surge",
                "changing": "Cyclical Wave (Sinusoidal)",
                "normal": "Stationary Volatile Demand",
            }[x],
            key="ood_custom_demand_type",
        )
        base_mean = st.slider("Base Daily Demand Mean", 5.0, 90.0, step=1.0, key="ood_base_mean")
        base_std = st.slider("Base Demand Std Dev", 0.0, 35.0, step=1.0, key="ood_base_std")

        if demand_pattern == "normal":
            demand_cfg: dict[str, Any] = {"type": "normal", "mean": base_mean, "std": base_std}
        elif demand_pattern == "surge":
            s_range = st.slider("Surge Days (start, end)", 0, 180, key="ood_s_range")
            s_mean = st.slider("Surge Mean Demand", 10.0, 140.0, step=1.0, key="ood_s_mean")
            s_std = st.slider("Surge Std Dev", 0.0, 40.0, step=1.0, key="ood_s_std")
            demand_cfg = {
                "type": "surge",
                "mean": base_mean,
                "std": base_std,
                "surge_start_day": int(s_range[0]),
                "surge_end_day": int(s_range[1]),
                "surge_mean": s_mean,
                "surge_std": s_std,
            }
        elif demand_pattern == "double_surge":
            s1_range = st.slider("Shock 1 Days", 0, 180, key="ood_s1_range")
            s1_mean = st.slider("Shock 1 Mean", 10.0, 140.0, step=1.0, key="ood_s1_mean")
            s2_range = st.slider("Shock 2 Days", 0, 180, key="ood_s2_range")
            s2_mean = st.slider("Shock 2 Mean", 10.0, 140.0, step=1.0, key="ood_s2_mean")
            demand_cfg = {
                "type": "double_surge",
                "mean": base_mean,
                "std": base_std,
                "surge1_start_day": int(s1_range[0]),
                "surge1_end_day": int(s1_range[1]),
                "surge1_mean": s1_mean,
                "surge1_std": max(base_std, 12.0),
                "surge2_start_day": int(s2_range[0]),
                "surge2_end_day": int(s2_range[1]),
                "surge2_mean": s2_mean,
                "surge2_std": max(base_std, 14.0),
            }
        else:
            amp = st.slider("Wave Amplitude", 0.0, 50.0, step=1.0, key="ood_amp")
            period = st.slider("Wave Period (days)", 10.0, 120.0, step=2.0, key="ood_period")
            demand_cfg = {
                "type": "changing",
                "phases": [
                    {
                        "start_day": 0,
                        "end_day": 180,
                        "mean": base_mean,
                        "std": base_std,
                        "amplitude": amp,
                        "period": period,
                    }
                ],
            }

    with col_lt:
        st.markdown("**Supplier Lead Time & Storage**")
        lt_range = st.slider(
            "Lead Time Range (days)",
            min_value=1,
            max_value=int(config["environment"]["max_lead_time"]),
            key="ood_lt_range",
        )
        bias_profile = st.selectbox(
            "Lead Time Delay Skew",
            options=["Mostly Long / Delayed", "Uniform", "Mostly Short"],
            key="ood_lt_bias",
        )
        lt_vals, lt_probs = _compute_lead_time_distribution(int(lt_range[0]), int(lt_range[1]), bias_profile)
        exp_lt = sum(v * p for v, p in zip(lt_vals, lt_probs))
        st.caption(f"Expected lead time: **{exp_lt:.2f} days** (range `{lt_range[0]}–{lt_range[1]}d`)")
        storage_cap = st.slider(
            "Warehouse Storage Capacity (units)",
            min_value=50.0,
            max_value=400.0,
            step=10.0,
            key="ood_cap",
        )

    with col_c:
        st.markdown("**Cost Structure**")
        fixed_cost = st.slider("Fixed Order Cost", 0.0, 120.0, step=5.0, key="ood_fixed")
        unit_cost = st.slider("Unit Order Cost", 0.0, 5.0, step=0.1, key="ood_unit")
        hold_cost = st.slider("Holding Cost / unit", 0.0, 4.0, step=0.1, key="ood_hold")
        short_cost = st.slider("Shortage Cost / unit", 1.0, 25.0, step=0.5, key="ood_short")
        overflow_cost = st.slider("Overflow Cost / unit", 0.0, 20.0, step=0.5, key="ood_overflow")

    return build_custom_scenario_spec(
        name="custom_unknown_scenario",
        display_name="Custom Unknown Scenario (Live Input)",
        description="Interactive ad-hoc scenario built live to probe RL generalization outside the 6 training scenarios.",
        demand_cfg=demand_cfg,
        lead_time_values=lt_vals,
        lead_time_probabilities=lt_probs,
        storage_capacity=storage_cap,
        costs_override={
            "fixed_order_cost": fixed_cost,
            "unit_order_cost": unit_cost,
            "holding_cost_per_unit": hold_cost,
            "shortage_cost_per_unit": short_cost,
            "overflow_cost_per_unit": overflow_cost,
        },
        config=config,
    )


def _render_unknown_scenario_tab(
    config: dict[str, Any],
    scenarios_cfg: dict[str, Any],
    unknown_cfg: dict[str, Any] | None,
    policies: dict[str, Any],
    missing_ppo_msg: str | None,
    overlay_all: bool,
    tuned_target: float,
    layout_mode: str,
    panel4_mode: str,
) -> None:
    st.subheader("Unknown / Out-of-Distribution (OOD) Scenario Stress Lab")
    st.warning(
        "**Strictly Unseen Testbed:** None of these scenarios appear in PPO's 6 training scenarios, "
        f"validation tuning (`S* = {tuned_target:.0f}`), or the 180-episode held-out benchmark. "
        "Test how the trained RL agent adapts to genuine surprises — including honest cases where baselines beat PPO."
    )
    if missing_ppo_msg:
        st.error(missing_ppo_msg)

    mode_options = ["Unseen Preset Scenarios (5 OOD)", "Custom Unknown Scenario Builder"]
    if unknown_cfg is None or not unknown_cfg.get("scenarios"):
        mode_options = ["Custom Unknown Scenario Builder"]

    ctrl1, ctrl2 = st.columns([2.2, 1])
    with ctrl1:
        ood_mode = st.radio(
            "Select Unknown Test Mode",
            options=mode_options,
            horizontal=True,
            key="ood_mode_radio",
        )
    with ctrl2:
        ood_seed = int(
            st.number_input(
                "Unseen Seed (disjoint from train/val/test)",
                min_value=5000,
                max_value=99999,
                value=9000,
                step=1,
                key="ood_seed_input",
            )
        )

    if ood_mode == "Unseen Preset Scenarios (5 OOD)" and unknown_cfg is not None:
        ood_names = list(unknown_cfg["scenarios"].keys())
        selected_ood_name = st.selectbox(
            "Select Unseen Preset Scenario",
            options=ood_names,
            format_func=lambda s: f"[UNSEEN] {unknown_cfg['scenarios'][s]['display_name']}",
            key="ood_preset_select",
        )
        ood_spec = resolve_scenario(selected_ood_name, config, unknown_cfg, is_ood=True)
    else:
        ood_spec = _build_custom_scenario_from_ui(config)

    ood_summary = _format_scenario_summary(ood_spec)
    st.info(
        f"**[UNSEEN / OOD] {ood_spec.display_name} (`{ood_spec.name}`):** {ood_spec.description}  \n"
        f"**Unseen Challenge:** {ood_spec.unseen_challenge}  \n"
        f"**Demand:** {ood_summary['demand_desc']} | **Lead Time:** {ood_summary['lt_desc']} | "
        f"**Storage:** {ood_summary['storage_cap']} | **Costs:** {ood_summary['cost_desc']}"
    )

    rollouts: dict[str, tuple[dict[str, float], pd.DataFrame, list[np.ndarray]]] = {}
    for pol_key in POLICY_ORDER:
        if pol_key not in policies:
            continue
        env = InventoryEnv(config=config, scenarios_cfg=scenarios_cfg, scenario_spec=ood_spec)
        rollouts[pol_key] = _rollout_episode_with_observations(env, policies[pol_key], seed=ood_seed)

    if not rollouts:
        st.warning("No policies available to simulate.")
        return

    primary_key = "ppo" if "ppo" in rollouts else next(iter(rollouts.keys()))
    primary_metrics = rollouts[primary_key][0]

    ranked = sorted(rollouts.items(), key=lambda kv: kv[1][0]["total_cost"])
    winner_key = ranked[0][0]
    if "ppo" in rollouts and len(rollouts) > 1:
        ppo_cost = rollouts["ppo"][0]["total_cost"]
        best_base_key, best_base_cost = min(
            ((k, v[0]["total_cost"]) for k, v in rollouts.items() if k != "ppo"),
            key=lambda kv: kv[1],
        )
        diff = ppo_cost - best_base_cost
        pct = (diff / best_base_cost * 100.0) if best_base_cost > 0 else 0.0
        if diff <= 0:
            st.success(
                f"**Generalization Result (Seed {ood_seed}):** **PPO Agent** achieved the lowest cost "
                f"(`{ppo_cost:,.2f}`), saving **`{abs(diff):,.2f}` (`{abs(pct):.1f}%`)** vs best baseline "
                f"**{UI_POLICY_LABELS[best_base_key]}** (`{best_base_cost:,.2f}`)."
            )
        else:
            st.warning(
                f"**Honest OOD Exception (Seed {ood_seed}):** **{UI_POLICY_LABELS[winner_key]}** beat PPO "
                f"on this unseen episode — PPO cost `{ppo_cost:,.2f}` vs **{UI_POLICY_LABELS[best_base_key]}** "
                f"`{best_base_cost:,.2f}` (**`+{diff:,.2f}` / `+{pct:.1f}%`** higher)."
            )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"{UI_POLICY_LABELS[primary_key]} Cost", f"{primary_metrics['total_cost']:,.2f}")
    c2.metric("Fulfillment Rate", f"{primary_metrics['fulfillment_rate']:.2f}%")
    c3.metric("Mean Backlog", f"{primary_metrics['mean_backlog']:.2f}")
    c4.metric("Final Backlog (d180)", f"{primary_metrics['final_backlog']:.2f}")
    if "ppo" in rollouts and len(rollouts) > 1:
        best_base_cost = min(v[0]["total_cost"] for k, v in rollouts.items() if k != "ppo")
        delta_val = rollouts["ppo"][0]["total_cost"] - best_base_cost
        delta_pct = (delta_val / best_base_cost * 100.0) if best_base_cost > 0 else 0.0
        c5.metric("PPO vs Best Baseline", f"{delta_val:+,.0f}", delta=f"{delta_pct:+.1f}% cost", delta_color="inverse")
    else:
        c5.metric("Episode Winner", UI_POLICY_LABELS[winner_key])

    tbl_col, bar_col = st.columns([1.35, 1.0])
    with tbl_col:
        ep_rows = []
        for pol_key, (m, df_p, _) in rollouts.items():
            ep_rows.append(
                {
                    "Policy": UI_POLICY_LABELS[pol_key],
                    "Total Cost": round(m["total_cost"], 2),
                    "Fulfill (%)": round(m["fulfillment_rate"], 2),
                    "Mean BL": round(m["mean_backlog"], 2),
                    "Final BL": round(m["final_backlog"], 2),
                    "Ordering": round(m["ordering_cost"], 0),
                    "Holding": round(m["holding_cost"], 0),
                    "Shortage": round(m["shortage_cost"], 0),
                    "Overflow": round(m["overflow_cost"], 0),
                    "Units Ord": int(round(df_p["order_quantity"].sum())),
                }
            )
        st.markdown("**Same-Episode Comparison (Identical Unseen Demand & Delays):**")
        st.dataframe(pd.DataFrame(ep_rows), width="stretch", hide_index=True)
    with bar_col:
        _render_cost_breakdown_chart(rollouts, title=f"Cost Breakdown — Seed {ood_seed}")

    st.markdown("#### Day-by-Day Supply Chain Control Room & OOD Feature Monitor")
    default_day = 38 if ood_spec.demand_cfg.get("type") == "double_surge" else 65
    inspected_day = _render_decision_inspector(
        rollouts=rollouts,
        primary_key=primary_key,
        config=config,
        default_day=default_day,
        key_prefix="ood",
        show_ood_flags=True,
    )

    st.markdown("#### Interactive 180-Day Trajectory Explorer")
    plot_keys = [k for k in POLICY_ORDER if k in rollouts] if overlay_all else [primary_key]
    _render_interactive_trajectories(
        rollouts=rollouts,
        plot_keys=plot_keys,
        primary_key=primary_key,
        scenario_spec=ood_spec,
        selected_day=inspected_day,
        layout_mode=layout_mode,
        panel4_mode=panel4_mode,
    )

    st.divider()
    st.markdown("#### Multi-Seed OOD Generalization Sweep (Avoid Single-Seed Luck)")
    b1, b2, b3 = st.columns([1.0, 1.5, 1.1])
    with b1:
        n_ood_seeds = st.selectbox("Fresh unseen seeds/scenario", options=[10, 20, 30], index=1, key="ood_n_seeds")
    with b2:
        run_suite = st.checkbox("Include all 5 unseen presets in sweep", value=True, key="ood_include_suite")
    with b3:
        trigger_sweep = st.button("🚀 Run Multi-Seed OOD Test", type="primary", key="run_ood_sweep_btn", width="stretch")

    if trigger_sweep:
        sweep_seeds = list(range(9000, 9000 + int(n_ood_seeds)))
        specs_to_run = [ood_spec]
        if run_suite and unknown_cfg is not None:
            for preset_name in unknown_cfg["scenarios"]:
                if preset_name != ood_spec.name:
                    specs_to_run.append(resolve_scenario(preset_name, config, unknown_cfg, is_ood=True))

        raw_parts, sum_parts = [], []
        with st.spinner(f"Evaluating {len(specs_to_run)} unseen scenario(s) × {len(sweep_seeds)} seeds × {len(policies)} policies..."):
            for sp in specs_to_run:
                r_df, s_df = _evaluate_spec_multi_seed(sp, config, scenarios_cfg, policies, sweep_seeds)
                raw_parts.append(r_df)
                sum_parts.append(s_df)

        st.session_state["ood_sweep_raw"] = pd.concat(raw_parts, ignore_index=True)
        st.session_state["ood_sweep_summary"] = pd.concat(sum_parts, ignore_index=True)
        st.session_state["ood_sweep_seeds"] = len(sweep_seeds)

    if "ood_sweep_summary" in st.session_state and "ood_sweep_raw" in st.session_state:
        sweep_sum_all = st.session_state["ood_sweep_summary"]
        sweep_raw = st.session_state["ood_sweep_raw"]
        n_used = st.session_state["ood_sweep_seeds"]

        avail_pols = [k for k in POLICY_ORDER if k in set(sweep_sum_all["policy_key"])]
        sweep_chart = (
            alt.Chart(sweep_sum_all)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("Scenario:N", title=None, axis=alt.Axis(labelAngle=-15)),
                xOffset=alt.XOffset("Policy:N", sort=[UI_POLICY_LABELS[k] for k in avail_pols]),
                y=alt.Y("Mean Cost:Q", title="Mean Episode Cost"),
                color=alt.Color("Policy:N", scale=_policy_color_scale(avail_pols), legend=alt.Legend(orient="top", title=None)),
                tooltip=["Scenario:N", "Policy:N", alt.Tooltip("Mean Cost:Q", format=",.2f"), alt.Tooltip("Std Cost:Q", format=",.2f"), alt.Tooltip("Fulfillment (%):Q", format=".2f"), alt.Tooltip("Mean Backlog:Q", format=".2f")],
            )
            .properties(height=310, title=f"Out-of-Distribution Mean Cost Across Fresh Unseen Seeds (N={n_used}/scenario)")
        )
        st.altair_chart(sweep_chart, width="stretch")

        if "ppo" in set(sweep_raw["policy"]):
            win_rows = []
            for scn_disp, grp in sweep_raw.groupby("scenario_display", sort=False):
                piv = grp.pivot(index="seed", columns="policy", values="total_cost")
                row: dict[str, Any] = {"Unseen Scenario": scn_disp, "Seeds": len(piv)}
                if "tuned_order_up_to" in piv.columns:
                    dt = piv["ppo"] - piv["tuned_order_up_to"]
                    row["PPO vs Tuned Diff"] = round(float(dt.mean()), 2)
                    row["PPO Beats Tuned (%)"] = round(float((dt < 0).mean() * 100.0), 1)
                if "fixed_base_stock" in piv.columns:
                    dfx = piv["ppo"] - piv["fixed_base_stock"]
                    row["PPO vs Fixed Diff"] = round(float(dfx.mean()), 2)
                    row["PPO Beats Fixed (%)"] = round(float((dfx < 0).mean() * 100.0), 1)
                win_rows.append(row)
            st.markdown("**PPO Win Rate & Mean Cost Difference vs Baselines (Negative = PPO Cheaper):**")
            st.dataframe(pd.DataFrame(win_rows), width="stretch", hide_index=True)

        clean_sum = sweep_sum_all.drop(columns=["policy_key"], errors="ignore")
        st.dataframe(clean_sum, width="stretch", hide_index=True)
        st.download_button(
            label="Download Multi-Seed OOD Summary (CSV)",
            data=clean_sum.to_csv(index=False).encode("utf-8"),
            file_name="ood_multi_seed_summary.csv",
            mime="text/csv",
            key="ood_dl_summary",
        )


# ---------------------------------------------------------------------------
# Benchmark & Training Interactive Charts (Tab 3)
# ---------------------------------------------------------------------------

def _render_benchmark_tab(bundle: dict[str, Any] | None) -> None:
    if bundle is None:
        st.info("No saved evaluation run found. Run `python scripts/run_all.py` to generate benchmark results.")
        return

    overall_df = bundle["overall"].copy()
    overall_df["Policy Label"] = overall_df["policy"].map(lambda p: UI_POLICY_LABELS.get(p, p))
    scenario_df = bundle["scenario"].copy()
    scenario_df["Policy Label"] = scenario_df["policy"].map(lambda p: UI_POLICY_LABELS.get(p, p))

    st.subheader("Overall Held-Out Performance (180 Episodes per Policy)")
    metric_choice = st.radio(
        "Explore Overall & Scenario Metric",
        options=["Mean Cost", "Fulfillment (%)", "Mean Backlog", "Final Backlog"],
        horizontal=True,
        key="bench_metric_radio",
    )
    metric_map = {
        "Mean Cost": ("mean_cost", "Mean Episode Cost"),
        "Fulfillment (%)": ("mean_fulfillment_rate", "Fulfillment Rate (%)"),
        "Mean Backlog": ("mean_backlog", "Mean Daily Backlog (units)"),
        "Final Backlog": ("mean_final_backlog", "Final Backlog Day 180 (units)"),
    }
    col_name, axis_label = metric_map[metric_choice]
    avail_pols = [k for k in POLICY_ORDER if k in set(overall_df["policy"])]

    c_left, c_right = st.columns([1.0, 1.45])
    with c_left:
        ov_chart = (
            alt.Chart(overall_df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Policy Label:N", sort=[UI_POLICY_LABELS[k] for k in avail_pols], title=None),
                y=alt.Y(f"{col_name}:Q", title=axis_label),
                color=alt.Color("Policy Label:N", scale=_policy_color_scale(avail_pols), legend=None),
                tooltip=["Policy Label:N", alt.Tooltip(f"{col_name}:Q", format=",.2f"), alt.Tooltip("std_cost:Q", title="Cost SD", format=",.2f")],
            )
            .properties(height=285, title=f"Overall {metric_choice}")
        )
        st.altair_chart(ov_chart, width="stretch")
    with c_right:
        scn_chart = (
            alt.Chart(scenario_df)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("scenario:N", title=None, axis=alt.Axis(labelAngle=-16)),
                xOffset=alt.XOffset("Policy Label:N", sort=[UI_POLICY_LABELS[k] for k in avail_pols]),
                y=alt.Y(f"{col_name}:Q", title=axis_label),
                color=alt.Color("Policy Label:N", scale=_policy_color_scale(avail_pols), legend=alt.Legend(orient="top", title=None)),
                tooltip=["scenario:N", "Policy Label:N", alt.Tooltip(f"{col_name}:Q", format=",.2f")],
            )
            .properties(height=285, title=f"{metric_choice} Across All 6 Benchmark Scenarios")
        )
        st.altair_chart(scn_chart, width="stretch")

    if not bundle["scenario_paired"].empty:
        sp = bundle["scenario_paired"].copy()
        sp["Comparison Label"] = sp["comparison"].map(
            {
                "ppo_minus_tuned_order_up_to": "PPO vs Tuned Order-Up-To",
                "ppo_minus_fixed_base_stock": "PPO vs Fixed Base-Stock",
            }
        ).fillna(sp["comparison"])
        sp["Outcome"] = sp["pct_difference_vs_b"].apply(lambda v: "PPO Cheaper" if float(v) < 0 else "Baseline Cheaper")
        div_chart = (
            alt.Chart(sp)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("scenario:N", title=None, axis=alt.Axis(labelAngle=-16)),
                xOffset=alt.XOffset("Comparison Label:N"),
                y=alt.Y("pct_difference_vs_b:Q", title="PPO Cost Change vs Baseline (%)"),
                color=alt.Color(
                    "Comparison Label:N",
                    scale=alt.Scale(
                        domain=["PPO vs Tuned Order-Up-To", "PPO vs Fixed Base-Stock"],
                        range=["#f59e0b", "#ef4444"],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    "scenario:N",
                    "Comparison Label:N",
                    alt.Tooltip("mean_paired_difference:Q", title="Mean Cost Diff", format=",.2f"),
                    alt.Tooltip("pct_difference_vs_b:Q", title="Change (%)", format="+.2f"),
                    alt.Tooltip("ci_low:Q", title="95% CI Low", format=",.2f"),
                    alt.Tooltip("ci_high:Q", title="95% CI High", format=",.2f"),
                    "Outcome:N",
                ],
            )
            .properties(height=285, title="Paired Cost Difference by Scenario (Negative = PPO Cheaper, Positive = Exception)")
        )
        zero_rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#64748b", strokeWidth=1.4).encode(y="y:Q")
        st.altair_chart(div_chart + zero_rule, width="stretch")

    # Interactive PPO Training Progression
    hist_df, val_df = _load_training_logs()
    if not hist_df.empty:
        st.subheader("Interactive PPO Training Progression")
        tr_df = hist_df.copy()
        tr_df["Rolling Cost (50 ep)"] = tr_df["episode_cost"].rolling(window=50, min_periods=1).mean()
        raw_pts = (
            alt.Chart(tr_df)
            .mark_circle(size=16, opacity=0.22, color="#64748b")
            .encode(
                x=alt.X("timesteps:Q", title="Training Timesteps"),
                y=alt.Y("episode_cost:Q", title="Episode Cost"),
                tooltip=["episode:Q", "timesteps:Q", "scenario:N", alt.Tooltip("episode_cost:Q", format=",.1f"), alt.Tooltip("fulfillment_rate:Q", format=".2f")],
            )
        )
        ma_line = (
            alt.Chart(tr_df)
            .mark_line(color="#10b981", strokeWidth=2.5)
            .encode(x="timesteps:Q", y="Rolling Cost (50 ep):Q")
        )
        layers_tr = [raw_pts, ma_line]
        if not val_df.empty:
            val_line = (
                alt.Chart(val_df)
                .mark_line(color="#3b82f6", strokeWidth=2.0, point=True)
                .encode(
                    x="timesteps:Q",
                    y="mean_validation_cost:Q",
                    tooltip=["timesteps:Q", alt.Tooltip("mean_validation_cost:Q", title="Val Mean Cost", format=",.1f"), alt.Tooltip("mean_validation_fulfillment:Q", title="Val Fulfill (%)", format=".2f")],
                )
            )
            layers_tr.append(val_line)
        st.altair_chart(
            alt.layer(*layers_tr)
            .properties(
                height=290,
                title=alt.TitleParams(
                    text="PPO Training Cost Curve (Green = 50-ep Rolling Mean, Blue = Validation Checkpoints)",
                    subtitle="Drag to zoom in on early exploration vs converged policy",
                ),
            )
            .interactive(bind_y=False),
            width="stretch",
        )

    with st.expander("Full Statistical Tables (Overall, Paired CIs & 6 Scenarios)"):
        st.markdown("**Overall Metrics (180 episodes/policy):**")
        st.dataframe(overall_df.drop(columns=["Policy Label"]), width="stretch", hide_index=True)
        st.markdown("**Overall Paired Comparisons (N=180):**")
        st.dataframe(bundle["paired"], width="stretch", hide_index=True)
        if not bundle["scenario_paired"].empty:
            st.markdown("**Scenario-Wise Paired Comparisons (N=30):**")
            st.dataframe(bundle["scenario_paired"], width="stretch", hide_index=True)
        st.markdown("**All 6 Scenarios Detailed Breakdown:**")
        st.dataframe(scenario_df.drop(columns=["Policy Label"]), width="stretch", hide_index=True)

    with st.expander("Prior External Reference Benchmarks (Context Only — Not Used in Computed Outputs)"):
        ref_df = pd.DataFrame(
            [
                {"Policy": "PPO", "Mean Cost": 30133.30, "Fulfillment (%)": 94.08, "Mean Backlog": 4.93, "Final Backlog": 3.53},
                {"Policy": "Tuned Order-Up-To", "Mean Cost": 40548.90, "Fulfillment (%)": 92.45, "Mean Backlog": 7.08, "Final Backlog": 5.27},
                {"Policy": "Fixed Base-Stock", "Mean Cost": 57920.05, "Fulfillment (%)": 77.55, "Mean Backlog": 24.06, "Final Backlog": 23.49},
            ]
        )
        st.dataframe(ref_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Dynamic Inventory RL — Interactive Demo",
        page_icon="📦",
        layout="wide",
    )
    _inject_custom_css()

    try:
        config, scenarios_cfg = load_experiment_config()
    except Exception as exc:
        st.error(f"Failed to load configuration files: {exc}")
        return

    unknown_cfg: dict[str, Any] | None = None
    try:
        unknown_cfg = load_unknown_scenarios_config(config)
    except Exception as exc:
        st.warning(f"Could not load preset unknown scenarios: {exc}")

    results_root = resolve_project_path(config["outputs"]["root"])
    models_root = resolve_project_path(config["outputs"]["models"])
    default_model_path = models_root / "ppo_inventory.zip"
    default_model_meta = models_root / "ppo_inventory_metadata.json"
    run_dirs = _discover_run_dirs(results_root)

    with st.sidebar:
        st.header("🎛️ Demo Controls")
        scenario_names = list(config["evaluation"]["scenarios"])
        selected_scenario = st.selectbox(
            "1. Select Benchmark Scenario",
            options=scenario_names,
            format_func=lambda s: f"{scenarios_cfg['scenarios'][s]['display_name']} ({s})",
        )

        policy_options = list(POLICY_ORDER)
        selected_policy = st.selectbox(
            "2. Primary Policy",
            options=policy_options,
            format_func=lambda p: UI_POLICY_LABELS[p],
        )

        test_seeds = [int(s) for s in config["evaluation"]["test_seeds"]]
        selected_seed = st.selectbox("3. Held-Out Seed", options=test_seeds, index=0)

        st.divider()
        st.header("📈 Chart Preferences")
        overlay_all = st.checkbox("Overlay all 3 policies", value=True)
        layout_mode = st.radio(
            "Trajectory Layout",
            options=["2×2 Interactive Grid", "Full-Width Stacked"],
            index=0,
        )
        panel4_mode = st.radio(
            "4th Trajectory Panel",
            options=["Cumulative Cost Race", "Backlog Trajectory"],
            index=0,
        )

        st.divider()
        st.header("🗂️ Benchmark Run")
        if run_dirs:
            selected_run = st.selectbox(
                "Results Run ID",
                options=run_dirs,
                format_func=lambda p: p.name,
            )
        else:
            selected_run = None
            st.warning("No saved evaluation runs found under results/.")

        with st.expander("📋 Live Demo Script (7 Steps)"):
            st.markdown(
                "1. Point out the hero stats & active scenario banner.\n"
                "2. Compare the 3 policies & stacked cost breakdown.\n"
                "3. Step through days or click **Peak Demand / Top PPO Gain**.\n"
                "4. Show the **11-slot PPO Action Gauge** & 14-feature vector.\n"
                "5. Open **2. Unknown / OOD Stress Lab**, click a Quick-Load shock, or drag sliders.\n"
                "6. Click **Run Multi-Seed OOD Test** to show 4/5 wins & 1 honest exception.\n"
                "7. Open **3. Performance & Training** for zoomable training & paired CI charts."
            )

    bundle: dict[str, Any] | None = None
    if selected_run is not None:
        try:
            bundle = _load_run_bundle(selected_run)
        except Exception as exc:
            st.error(f"Failed to load run '{selected_run.name}': {exc}")

    policies, missing_ppo_msg, tuned_target, active_model_path = _build_policies(
        config, bundle, default_model_path
    )

    _render_hero_banner(
        config=config,
        bundle=bundle,
        has_ppo="ppo" in policies,
        active_model_name=active_model_path.name,
        tuned_target=tuned_target,
        n_ood_presets=len(unknown_cfg["scenarios"]) if unknown_cfg else 0,
    )

    scenario_spec = resolve_scenario(selected_scenario, config, scenarios_cfg)
    scn_summary = _format_scenario_summary(scenario_spec)

    # Active benchmark scenario banner (kept as index 0 info box for automated tests)
    st.info(
        f"**Active Benchmark Scenario — {scenario_spec.display_name} (`{scenario_spec.name}`):** "
        f"{scenario_spec.description}  \n"
        f"**Demand:** {scn_summary['demand_desc']} | **Lead Time:** {scn_summary['lt_desc']} | "
        f"**Storage Capacity:** {scn_summary['storage_cap']} | **Costs:** {scn_summary['cost_desc']}"
    )

    tab_sim, tab_ood, tab_results, tab_figures, tab_config = st.tabs(
        [
            "🚀 1. Live 180-Day Demo",
            "🧪 2. Unknown / OOD Stress Lab",
            "📊 3. Performance & Training",
            "🖼️ 4. Saved High-Res Figures",
            "⚙️ 5. Methodology & Protocol",
        ]
    )

    with tab_sim:
        if missing_ppo_msg and selected_policy == "ppo":
            st.warning(missing_ppo_msg)
        else:
            if missing_ppo_msg:
                st.warning(missing_ppo_msg + " Showing available baseline policies.")

            rollouts: dict[str, tuple[dict[str, float], pd.DataFrame, list[np.ndarray]]] = {}
            for pol_key in policy_options:
                if pol_key not in policies:
                    continue
                env = InventoryEnv(scenario=selected_scenario, config=config, scenarios_cfg=scenarios_cfg)
                rollouts[pol_key] = _rollout_episode_with_observations(env, policies[pol_key], seed=int(selected_seed))

            primary_key = selected_policy if selected_policy in rollouts else next(iter(rollouts.keys()))
            primary_metrics, primary_df, _ = rollouts[primary_key]
            avg_order = float(primary_df["order_quantity"].mean())

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total Episode Cost", f"{primary_metrics['total_cost']:,.2f}")
            c2.metric("Fulfillment Rate", f"{primary_metrics['fulfillment_rate']:.2f}%")
            c3.metric("Mean Daily Backlog", f"{primary_metrics['mean_backlog']:.2f}")
            c4.metric("Final Backlog (Day 180)", f"{primary_metrics['final_backlog']:.2f}")
            c5.metric("Avg Daily Order", f"{avg_order:.1f} units")

            tbl_col, bar_col = st.columns([1.35, 1.0])
            with tbl_col:
                ep_comp_rows = []
                for pol_key, (m, df_p, _) in rollouts.items():
                    ep_comp_rows.append(
                        {
                            "Policy": UI_POLICY_LABELS[pol_key],
                            "Total Cost": round(m["total_cost"], 2),
                            "Fulfill (%)": round(m["fulfillment_rate"], 2),
                            "Mean BL": round(m["mean_backlog"], 2),
                            "Final BL": round(m["final_backlog"], 2),
                            "Ordering": round(m["ordering_cost"], 0),
                            "Holding": round(m["holding_cost"], 0),
                            "Shortage": round(m["shortage_cost"], 0),
                            "Overflow": round(m["overflow_cost"], 0),
                            "Units Ord": int(round(df_p["order_quantity"].sum())),
                        }
                    )
                st.markdown(f"**Same-Episode Comparison (`{selected_scenario}`, Seed `{selected_seed}`):**")
                st.dataframe(pd.DataFrame(ep_comp_rows), width="stretch", hide_index=True)
            with bar_col:
                _render_cost_breakdown_chart(
                    rollouts,
                    title=f"Episode Cost Breakdown — Seed {selected_seed}",
                )

            st.markdown("#### Day-by-Day Supply Chain Control Room")
            default_day = 65 if selected_scenario in ("sudden_demand_surge", "compound_stress") else 30
            inspected_day = _render_decision_inspector(
                rollouts=rollouts,
                primary_key=primary_key,
                config=config,
                default_day=default_day,
                key_prefix=f"known_{selected_scenario}",
                show_ood_flags=False,
            )

            st.markdown("#### Interactive 180-Day Trajectory Explorer")
            plot_keys = [k for k in policy_options if k in rollouts] if overlay_all else [primary_key]
            _render_interactive_trajectories(
                rollouts=rollouts,
                plot_keys=plot_keys,
                primary_key=primary_key,
                scenario_spec=scenario_spec,
                selected_day=inspected_day,
                layout_mode=layout_mode,
                panel4_mode=panel4_mode,
            )

            if bundle is not None:
                with st.expander(f"30-Seed Benchmark Stats for `{selected_scenario}` (Run: `{selected_run.name}`)"):
                    scn_sub = bundle["scenario"][bundle["scenario"]["scenario"] == selected_scenario].copy()
                    scn_sub["policy"] = scn_sub["policy"].map(lambda p: UI_POLICY_LABELS.get(p, p))
                    st.dataframe(scn_sub, width="stretch", hide_index=True)
                    if not bundle["scenario_paired"].empty:
                        sp_sub = bundle["scenario_paired"][bundle["scenario_paired"]["scenario"] == selected_scenario]
                        if not sp_sub.empty:
                            st.dataframe(sp_sub, width="stretch", hide_index=True)

    with tab_ood:
        _render_unknown_scenario_tab(
            config=config,
            scenarios_cfg=scenarios_cfg,
            unknown_cfg=unknown_cfg,
            policies=policies,
            missing_ppo_msg=missing_ppo_msg,
            overlay_all=overlay_all,
            tuned_target=tuned_target,
            layout_mode=layout_mode,
            panel4_mode=panel4_mode,
        )

    with tab_results:
        _render_benchmark_tab(bundle)

    with tab_figures:
        if selected_run is None:
            st.info("Run `python scripts/run_all.py` to generate evaluation figures.")
        else:
            figs_dir = selected_run / "figures"
            pngs = sorted(figs_dir.glob("*.png")) if figs_dir.exists() else []
            if not pngs:
                st.warning(f"No figures found in `{figs_dir}`.")
            else:
                cols = st.columns(2)
                for idx, fig_file in enumerate(pngs):
                    with cols[idx % 2]:
                        st.image(str(fig_file), caption=fig_file.name, width="stretch")

    with tab_config:
        st.subheader("Daily Transition Order & 14 Canonical State Features")
        st.markdown("\n".join(f"- {step}" for step in DAILY_EVENT_ORDER))
        feat_ref = [
            {"Index": i, "Feature": name, "Description": STATE_FEATURE_DESCRIPTIONS[name]}
            for i, name in enumerate(STATE_FEATURE_NAMES)
        ]
        st.dataframe(pd.DataFrame(feat_ref), width="stretch", hide_index=True)

        st.subheader("Active Configuration, Model & Seed Isolation")
        st.markdown(
            f"**Implementation Label:** `{config['project'].get('implementation_label', 'new_provisional_implementation')}`  \n"
            f"**Active Local Model Checkpoint:** `{active_model_path}`  \n"
            f"**Seed Isolation:** Training seed `{config['training']['seed']}` (episodes `{config['training']['episode_seed_start']}+`) · "
            f"Validation seeds `{config['baselines']['order_up_to']['validation_seeds'][0]}–{config['baselines']['order_up_to']['validation_seeds'][-1]}` · "
            f"Held-out test seeds `{config['evaluation']['test_seeds'][0]}–{config['evaluation']['test_seeds'][-1]}` · "
            f"OOD demo seeds `9000+`."
        )
        if bundle is not None:
            st.caption("Archived paths in `manifest.json` reflect the original Dec 14, 2026 run machine; local checkpoint paths are resolved automatically.")
            st.json(
                {
                    "manifest": bundle["manifest"],
                    "baseline_tuning_summary": {
                        k: v for k, v in bundle["tuning"].items() if k != "candidate_results"
                    },
                }
            )
        elif default_model_meta.exists():
            st.json(json.loads(default_model_meta.read_text(encoding="utf-8")))
        else:
            st.info("No saved model metadata or evaluation manifest found yet.")


if __name__ == "__main__":
    main()
