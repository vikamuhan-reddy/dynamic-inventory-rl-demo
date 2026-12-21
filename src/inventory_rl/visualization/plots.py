"""Generate publication-quality Matplotlib figures and report-ready CSV tables from saved run data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

POLICY_LABELS: dict[str, str] = {
    "ppo": "PPO Agent",
    "tuned_order_up_to": "Tuned Order-Up-To",
    "fixed_base_stock": "Fixed Base-Stock",
}

POLICY_COLORS: dict[str, str] = {
    "ppo": "#1f77b4",
    "tuned_order_up_to": "#2ca02c",
    "fixed_base_stock": "#d62728",
}

SCENARIO_LABELS: dict[str, str] = {
    "normal_demand": "Normal\nDemand",
    "sudden_demand_surge": "Sudden\nSurge",
    "supplier_delays": "Supplier\nDelays",
    "changing_demand": "Changing\nDemand",
    "compound_stress": "Compound\nStress",
    "limited_storage_cost_shift": "Limited Storage\n& Cost Shift",
}


def _policy_order(policies: list[str]) -> list[str]:
    preferred = ["ppo", "tuned_order_up_to", "fixed_base_stock"]
    ordered = [p for p in preferred if p in policies]
    for p in policies:
        if p not in ordered:
            ordered.append(p)
    return ordered


def generate_summary_tables(run_dir: str | Path) -> dict[str, Path]:
    """Build formatted, report-ready CSV tables in results/<run_id>/tables/ from processed data."""
    run_path = Path(run_dir)
    processed_dir = run_path / "processed"
    tables_dir = run_path / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    overall_df = pd.read_csv(processed_dir / "overall_metrics.csv")
    scenario_df = pd.read_csv(processed_dir / "scenario_metrics.csv")
    paired_df = pd.read_csv(processed_dir / "paired_cost_comparisons.csv")
    scenario_paired_path = processed_dir / "scenario_paired_comparisons.csv"
    scenario_paired_df = (
        pd.read_csv(scenario_paired_path) if scenario_paired_path.exists() else pd.DataFrame()
    )

    # 1. Overall comparison table
    overall_table = pd.DataFrame(
        {
            "Policy": overall_df["policy"].map(lambda p: POLICY_LABELS.get(p, p)),
            "Episodes": overall_df["n_succeeded"].astype(int),
            "Failed Episodes": overall_df["n_failed"].astype(int),
            "Mean Cost": overall_df["mean_cost"].round(2),
            "Std Cost": overall_df["std_cost"].round(2),
            "Median Cost": overall_df["median_cost"].round(2),
            "Mean Fulfillment (%)": overall_df["mean_fulfillment_rate"].round(2),
            "Mean Backlog (units)": overall_df["mean_backlog"].round(2),
            "Mean Final Backlog (units)": overall_df["mean_final_backlog"].round(2),
            "Mean Ordering Cost": overall_df["mean_ordering_cost"].round(2),
            "Mean Holding Cost": overall_df["mean_holding_cost"].round(2),
            "Mean Shortage Cost": overall_df["mean_shortage_cost"].round(2),
            "Mean Overflow Cost": overall_df["mean_overflow_cost"].round(2),
        }
    )
    overall_table_path = tables_dir / "overall_comparison.csv"
    overall_table.to_csv(overall_table_path, index=False)

    # 2. Scenario comparison table
    scenario_table = pd.DataFrame(
        {
            "Scenario": scenario_df["scenario"],
            "Policy": scenario_df["policy"].map(lambda p: POLICY_LABELS.get(p, p)),
            "Episodes": scenario_df["n_succeeded"].astype(int),
            "Mean Cost": scenario_df["mean_cost"].round(2),
            "Std Cost": scenario_df["std_cost"].round(2),
            "Median Cost": scenario_df["median_cost"].round(2),
            "Mean Fulfillment (%)": scenario_df["mean_fulfillment_rate"].round(2),
            "Mean Backlog (units)": scenario_df["mean_backlog"].round(2),
            "Mean Final Backlog (units)": scenario_df["mean_final_backlog"].round(2),
        }
    )
    scenario_table_path = tables_dir / "scenario_comparison.csv"
    scenario_table.to_csv(scenario_table_path, index=False)

    # 3. Statistical comparison table (overall + scenario-wise paired results)
    combined_stats = (
        pd.concat([paired_df, scenario_paired_df], ignore_index=True)
        if not scenario_paired_df.empty
        else paired_df
    )
    stat_table = pd.DataFrame(
        {
            "Comparison": combined_stats["comparison"],
            "Scope": combined_stats["scenario"],
            "Paired Episodes": combined_stats["n_paired_episodes"].astype(int),
            "PPO Mean Cost": combined_stats["mean_cost_a"].round(2),
            "Baseline Mean Cost": combined_stats["mean_cost_b"].round(2),
            "Mean Paired Diff (PPO - Baseline)": combined_stats["mean_paired_difference"].round(2),
            "Pct Diff (%)": combined_stats["pct_difference_vs_b"].round(2),
            "95% Bootstrap CI Low": combined_stats["ci_low"].round(2),
            "95% Bootstrap CI High": combined_stats["ci_high"].round(2),
            "95% t-CI Low": combined_stats["t_ci_low"].round(2),
            "95% t-CI High": combined_stats["t_ci_high"].round(2),
            "Paired t-stat": combined_stats["paired_t_stat"].round(3),
            "p-value": combined_stats["paired_p_value"].map(lambda x: f"{x:.4e}"),
        }
    )
    stat_table_path = tables_dir / "statistical_comparison.csv"
    stat_table.to_csv(stat_table_path, index=False)

    return {
        "overall_comparison": overall_table_path,
        "scenario_comparison": scenario_table_path,
        "statistical_comparison": stat_table_path,
    }


def _plot_training_curve(
    training_history_csv: Path | None,
    out_path: Path,
    dpi: int,
) -> Path:
    fig, ax1 = plt.subplots(figsize=(9, 5))
    if training_history_csv is not None and training_history_csv.exists() and training_history_csv.stat().st_size > 0:
        hist = pd.read_csv(training_history_csv)
        if not hist.empty and "episode_cost" in hist.columns:
            x = hist["timesteps"]
            cost = hist["episode_cost"]
            window = max(5, min(25, len(hist) // 10))
            rolling_cost = cost.rolling(window=window, min_periods=1).mean()
            ax1.plot(x, cost, alpha=0.22, color="#1f77b4", label="Episode Cost (raw)")
            ax1.plot(x, rolling_cost, color="#1f77b4", linewidth=2.0, label=f"Episode Cost ({window}-ep MA)")
            ax1.set_xlabel("Training Timesteps")
            ax1.set_ylabel("Episode Cost (cost units)", color="#1f77b4")
            ax1.tick_params(axis="y", labelcolor="#1f77b4")

            if "episode_reward" in hist.columns:
                ax2 = ax1.twinx()
                rolling_rew = hist["episode_reward"].rolling(window=window, min_periods=1).mean()
                ax2.plot(x, rolling_rew, color="#ff7f0e", linewidth=1.8, linestyle="--", label=f"Episode Reward ({window}-ep MA)")
                ax2.set_ylabel("Episode Reward (scaled)", color="#ff7f0e")
                ax2.tick_params(axis="y", labelcolor="#ff7f0e")

            lines1, labels1 = ax1.get_legend_handles_labels()
            if "episode_reward" in hist.columns:
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=True)
            else:
                ax1.legend(loc="center right", frameon=True)
            ax1.set_title("PPO Training Learning Curve (Cost and Reward vs. Timesteps)")
            ax1.grid(alpha=0.25)
        else:
            ax1.text(0.5, 0.5, "No training history records available", ha="center", va="center")
            ax1.set_title("PPO Training Learning Curve")
    else:
        ax1.text(0.5, 0.5, "Training history CSV not found", ha="center", va="center")
        ax1.set_title("PPO Training Learning Curve")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_overall_bar(
    overall_df: pd.DataFrame,
    metric_col: str,
    err_col: str | None,
    title: str,
    ylabel: str,
    out_path: Path,
    dpi: int,
    ylim: tuple[float, float] | None = None,
) -> Path:
    policies = _policy_order(overall_df["policy"].tolist())
    df = overall_df.set_index("policy").loc[policies].reset_index()

    labels = [POLICY_LABELS.get(p, p) for p in df["policy"]]
    values = df[metric_col].to_numpy(dtype=float)
    colors = [POLICY_COLORS.get(p, "#7f7f7f") for p in df["policy"]]
    yerr = df[err_col].to_numpy(dtype=float) if err_col and err_col in df.columns else None

    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(labels, values, yerr=yerr, capsize=5 if yerr is not None else 0, color=colors, alpha=0.9, edgecolor="black", linewidth=0.7)
    for bar, val in zip(bars, values):
        y_pos = bar.get_height()
        label_kwargs: dict[str, Any] = {
            "ha": "center",
            "va": "bottom",
            "fontsize": 9,
            "fontweight": "bold",
        }
        if yerr is not None:
            label_kwargs["bbox"] = {"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.5}
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{val:,.2f}",
            **label_kwargs,
        )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Policy")
    if ylim is not None:
        ax.set_ylim(*ylim)
    elif np.all(values >= 0):
        ax.set_ylim(bottom=0.0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_scenario_grouped(
    scenario_df: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
    out_path: Path,
    dpi: int,
    ylim: tuple[float, float] | None = None,
) -> Path:
    scenarios = list(dict.fromkeys(scenario_df["scenario"].tolist()))
    policies = _policy_order(list(dict.fromkeys(scenario_df["policy"].tolist())))

    x = np.arange(len(scenarios))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for idx, pol in enumerate(policies):
        sub = scenario_df[scenario_df["policy"] == pol].set_index("scenario")
        vals = [float(sub.loc[s, metric_col]) if s in sub.index else 0.0 for s in scenarios]
        offset = (idx - (len(policies) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            vals,
            width=width,
            label=POLICY_LABELS.get(pol, pol),
            color=POLICY_COLORS.get(pol, "#7f7f7f"),
            edgecolor="black",
            linewidth=0.6,
            alpha=0.9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABELS.get(s, s) for s in scenarios])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Evaluation Scenario")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_cost_distributions(episode_df: pd.DataFrame, out_path: Path, dpi: int) -> Path:
    valid = episode_df[episode_df["status"] == "success"]
    policies = _policy_order(list(dict.fromkeys(valid["policy"].tolist())))
    data = [valid[valid["policy"] == p]["total_cost"].to_numpy(dtype=float) for p in policies]
    labels = [POLICY_LABELS.get(p, p) for p in policies]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    box = ax.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True)
    for patch, pol in zip(box["boxes"], policies):
        patch.set_facecolor(POLICY_COLORS.get(pol, "#cccccc"))
        patch.set_alpha(0.55)

    ax.set_title("Episode Total Cost Distribution Across Held-Out Episodes (N=180 per Policy)")
    ax.set_ylabel("Total Episode Cost (cost units)")
    ax.set_xlabel("Policy")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_representative_time_series(traj_df: pd.DataFrame, out_path: Path, dpi: int) -> Path:
    if traj_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No representative trajectory records saved", ha="center", va="center")
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return out_path

    # Prefer compound_stress or limited_storage_cost_shift if available to illustrate uncertainty handling
    available_scenarios = list(dict.fromkeys(traj_df["scenario"].tolist()))
    chosen_scenario = (
        "compound_stress"
        if "compound_stress" in available_scenarios
        else available_scenarios[0]
    )
    sub = traj_df[traj_df["scenario"] == chosen_scenario]
    policies = _policy_order(list(dict.fromkeys(sub["policy"].tolist())))
    rep_seed = int(sub["seed"].iloc[0])

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    ppo_sub = sub[sub["policy"] == policies[0]]
    axes[0].plot(ppo_sub["day"], ppo_sub["demand"], color="#444444", linewidth=1.4, label="Realized Demand (units/day)")
    axes[0].set_ylabel("Demand\n(units)")
    axes[0].set_title(
        f"Representative 180-Day Trajectory — Scenario: {chosen_scenario} (Seed {rep_seed})"
    )
    axes[0].legend(loc="upper right", frameon=True)
    axes[0].grid(alpha=0.25)

    for pol in policies:
        p_df = sub[sub["policy"] == pol]
        lbl = POLICY_LABELS.get(pol, pol)
        col = POLICY_COLORS.get(pol, "#7f7f7f")
        axes[1].plot(p_df["day"], p_df["on_hand"], label=lbl, color=col, linewidth=1.4)
        axes[2].plot(p_df["day"], p_df["order_quantity"], label=lbl, color=col, linewidth=1.2, alpha=0.85)
        axes[3].plot(p_df["day"], p_df["backlog"], label=lbl, color=col, linewidth=1.4)

    cap = float(ppo_sub["storage_capacity"].iloc[0])
    axes[1].axhline(cap, color="black", linestyle=":", linewidth=1.1, label=f"Storage Capacity ({cap:.0f})")
    axes[1].set_ylabel("On-Hand\n(units)")
    axes[1].legend(loc="upper right", ncol=2, frameon=True)
    axes[1].grid(alpha=0.25)

    axes[2].set_ylabel("Order Qty\n(units)")
    axes[2].legend(loc="upper right", ncol=3, frameon=True)
    axes[2].grid(alpha=0.25)

    axes[3].set_ylabel("Backlog\n(units)")
    axes[3].set_xlabel("Simulation Day (1 to 180)")
    axes[3].legend(loc="upper right", ncol=3, frameon=True)
    axes[3].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    run_dir: str | Path,
    training_history_csv: str | Path | None = None,
    dpi: int = 300,
) -> dict[str, Path]:
    """Generate all 8 required figures strictly from saved evaluation and training files."""
    run_path = Path(run_dir)
    raw_dir = run_path / "raw"
    processed_dir = run_path / "processed"
    figures_dir = run_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    episode_df = pd.read_csv(raw_dir / "episode_results.csv")
    traj_path = raw_dir / "representative_trajectories.csv"
    traj_df = pd.read_csv(traj_path) if traj_path.exists() else pd.DataFrame()
    overall_df = pd.read_csv(processed_dir / "overall_metrics.csv")
    scenario_df = pd.read_csv(processed_dir / "scenario_metrics.csv")

    if training_history_csv is None:
        manifest_path = run_path / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            meta_path_str = manifest.get("policies", {}).get("ppo", {}).get("model_metadata_path")
            candidate_meta = Path(meta_path_str) if meta_path_str else None
            project_root = Path(__file__).resolve().parents[3]
            if candidate_meta is None or not candidate_meta.exists():
                local_meta = project_root / "models" / "ppo_inventory_metadata.json"
                candidate_meta = local_meta if local_meta.exists() else None
            if candidate_meta is not None:
                model_meta = json.loads(candidate_meta.read_text(encoding="utf-8"))
                hist_str = model_meta.get("training_history_csv")
                if hist_str and Path(hist_str).exists():
                    training_history_csv = Path(hist_str)
                elif hist_str:
                    local_hist = project_root / "logs" / Path(hist_str).name
                    if local_hist.exists():
                        training_history_csv = local_hist

    hist_path = Path(training_history_csv) if training_history_csv is not None else None

    return {
        "training_curve": _plot_training_curve(
            hist_path, figures_dir / "training_curve.png", dpi=dpi
        ),
        "overall_cost_comparison": _plot_overall_bar(
            overall_df,
            metric_col="mean_cost",
            err_col="std_cost",
            title="Overall Mean Episode Cost by Policy (Error Bars = 1 SD)",
            ylabel="Mean Episode Cost (cost units)",
            out_path=figures_dir / "overall_cost_comparison.png",
            dpi=dpi,
        ),
        "fulfillment_comparison": _plot_overall_bar(
            overall_df,
            metric_col="mean_fulfillment_rate",
            err_col="std_fulfillment_rate",
            title="Overall Mean Demand Fulfillment Rate by Policy",
            ylabel="Fulfillment Rate (%)",
            out_path=figures_dir / "fulfillment_comparison.png",
            dpi=dpi,
            ylim=(0.0, 108.0),
        ),
        "backlog_comparison": _plot_overall_bar(
            overall_df,
            metric_col="mean_backlog",
            err_col=None,
            title="Overall Mean Daily Backlog by Policy",
            ylabel="Mean Daily Backlog (units)",
            out_path=figures_dir / "backlog_comparison.png",
            dpi=dpi,
        ),
        "scenario_cost_comparison": _plot_scenario_grouped(
            scenario_df,
            metric_col="mean_cost",
            title="Scenario-Wise Mean Episode Cost Comparison",
            ylabel="Mean Episode Cost (cost units)",
            out_path=figures_dir / "scenario_cost_comparison.png",
            dpi=dpi,
        ),
        "scenario_fulfillment_comparison": _plot_scenario_grouped(
            scenario_df,
            metric_col="mean_fulfillment_rate",
            title="Scenario-Wise Mean Fulfillment Rate Comparison",
            ylabel="Fulfillment Rate (%)",
            out_path=figures_dir / "scenario_fulfillment_comparison.png",
            dpi=dpi,
            ylim=(0.0, 108.0),
        ),
        "episode_cost_distribution": _plot_cost_distributions(
            episode_df, figures_dir / "episode_cost_distribution.png", dpi=dpi
        ),
        "representative_time_series": _plot_representative_time_series(
            traj_df, figures_dir / "representative_time_series.png", dpi=dpi
        ),
    }


def generate_all_reports_and_figures(
    run_dir: str | Path,
    training_history_csv: str | Path | None = None,
    dpi: int = 300,
) -> dict[str, dict[str, Path]]:
    """Generate both summary CSV tables and high-resolution figures from saved run outputs."""
    tables = generate_summary_tables(run_dir)
    figures = generate_all_figures(run_dir, training_history_csv=training_history_csv, dpi=dpi)
    return {"tables": tables, "figures": figures}
