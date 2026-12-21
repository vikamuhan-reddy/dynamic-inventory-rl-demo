"""Headless smoke and scenario-switching tests for the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"

SCENARIOS = [
    "normal_demand",
    "sudden_demand_surge",
    "supplier_delays",
    "changing_demand",
    "compound_stress",
    "limited_storage_cost_shift",
]


def test_dashboard_renders_without_exceptions() -> None:
    """Dashboard loads cleanly and renders simulator, metrics, figures, and config."""
    at = AppTest.from_file(str(DASHBOARD_PATH))
    at.run(timeout=30)
    assert not at.exception
    assert not at.error
    assert len(at.metric) >= 5
    assert len(at.dataframe) >= 4


def test_dashboard_updates_when_switching_across_all_six_scenarios() -> None:
    """Switching from scenario to scenario updates banner, episode metrics, and tables immediately."""
    at = AppTest.from_file(str(DASHBOARD_PATH))
    at.run(timeout=30)
    assert not at.exception

    observed_costs: dict[str, str] = {}
    observed_banners: dict[str, str] = {}

    for scenario in SCENARIOS:
        at.sidebar.selectbox[0].set_value(scenario).run(timeout=30)
        assert not at.exception
        assert not at.error
        banner_text = at.info[0].value
        assert scenario in banner_text
        observed_banners[scenario] = banner_text
        observed_costs[scenario] = at.metric[0].value

    # Every scenario must produce its own distinct active banner and cost metrics
    assert len(set(observed_banners.values())) == 6
    assert len(set(observed_costs.values())) >= 5

    # Switching primary policy updates KPI metrics cleanly as well
    at.sidebar.selectbox[0].set_value("compound_stress").run(timeout=30)
    ppo_cost = at.metric[0].value
    at.sidebar.selectbox[1].set_value("fixed_base_stock").run(timeout=30)
    assert not at.exception
    fixed_cost = at.metric[0].value
    assert ppo_cost != fixed_cost


def test_dashboard_unknown_ood_controls_and_custom_builder() -> None:
    """Unknown/OOD preset switching and Custom Scenario Builder execute without exceptions."""
    at = AppTest.from_file(str(DASHBOARD_PATH))
    at.run(timeout=30)
    assert not at.exception
    assert not at.error

    # Switch preset OOD scenario
    at.selectbox(key="ood_preset_select").set_value("ood_disruption_blackout").run(timeout=30)
    assert not at.exception
    assert not at.error

    # Switch to Custom Unknown Scenario Builder
    at.radio(key="ood_mode_radio").set_value("Custom Unknown Scenario Builder").run(timeout=30)
    assert not at.exception
    assert not at.error
    assert any("Custom Unknown Scenario" in msg.value for msg in at.info)
