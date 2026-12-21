# Antigravity End-to-End Project Build Guide

## Uncertainty-Aware Deep Reinforcement Learning for Dynamic Inventory Optimization

This guide instructs Google Antigravity to build the project from scratch as a modular, tested Python application. Build in stages; do not generate the entire application in one unreviewed step.

## 1. Project objective

Build a research-oriented single-item inventory simulator and decision-support application. A Proximal Policy Optimization (PPO) agent selects daily order quantities to manage inventory under uncertain demand, supplier delays, and storage constraints. Compare PPO against:

1. Fixed base-stock policy.
2. Validation-tuned order-up-to policy.

Evaluate all policies across six scenarios:

1. Normal demand.
2. Sudden demand surge.
3. Supplier delays.
4. Changing demand.
5. Compound stress.
6. Limited storage with cost shift.

This is a synthetic simulation project. Do not claim real-world deployment or universal superiority.

## 2. Confirmed project specification

| Item | Specification |
| :--- | :--- |
| Environment | Synthetic, single-item inventory simulator |
| Episode horizon | 180 days |
| Observation/state | 14 features |
| Action space | 11 discrete actions |
| Order quantities | 0, 20, 40, ..., 200 units |
| Scenarios | 6 listed above |
| Held-out evaluation seeds | 30 per scenario |
| Evaluation episodes | 180 per policy |
| RL algorithm | PPO |
| Baselines | Fixed base-stock; validation-tuned order-up-to |

**Do not invent missing experimental details.** The exact state-feature definitions, demand distributions, cost coefficients, lead-time rules, storage values, PPO hyperparameters, baseline target values, and seed lists must be recovered from the original notebook/configuration if available. If unavailable, define transparent provisional assumptions in configuration and label the resulting experiment as a new implementation, not an exact reproduction.

### Previously reported results (reference only)

These values are prior reported results, not guaranteed outputs of a fresh implementation:

| Policy | Mean cost | Fulfillment | Mean backlog | Final backlog |
| :--- | ---: | ---: | ---: | ---: |
| PPO | 30,133.30 | 94.08% | 4.93 | 3.53 |
| Tuned order-up-to | 40,548.90 | 92.45% | 7.08 | 5.27 |
| Fixed base-stock | 57,920.05 | 77.55% | 24.06 | 23.49 |

Previously reported cost reduction: PPO was approximately 25.69% lower-cost than tuned order-up-to and 47.97% lower-cost than fixed base-stock overall. PPO had lower mean cost than tuned order-up-to in all six scenarios, but beat fixed base-stock in only four of six; fixed base-stock was cheaper under normal demand and sudden demand surge. Tuned order-up-to had higher fulfillment in five of six scenarios; PPO was higher only under compound stress.

Never hard-code these values into generated evaluation outputs or charts. Recalculate all results from actual runs.

## 3. Recommended technology

- Python 3.10+
- NumPy, pandas, and SciPy (for paired confidence intervals / statistical tests)
- Gymnasium
- Stable-Baselines3 (PPO)
- Matplotlib
- Streamlit
- pytest
- PyYAML
- TensorBoard (optional, for training logs)

Use compatible package versions, record them, and remove unused dependencies.

## 4. Required project structure

```text
inventory-optimization/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml
│   └── scenarios.yaml
├── src/
│   └── inventory_rl/
│       ├── __init__.py
│       ├── environment/
│       │   ├── __init__.py
│       │   ├── inventory_env.py
│       │   ├── dynamics.py
│       │   └── scenarios.py
│       ├── agents/
│       │   ├── __init__.py
│       │   └── train_ppo.py
│       ├── policies/
│       │   ├── __init__.py
│       │   ├── base_stock.py
│       │   └── order_up_to.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── evaluate.py
│       │   ├── metrics.py
│       │   └── statistics.py
│       ├── visualization/
│       │   ├── __init__.py
│       │   └── plots.py
│       └── utils/
│           ├── __init__.py
│           ├── config.py
│           ├── reproducibility.py
│           └── logging_utils.py
├── app/
│   └── dashboard.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── run_all.py
│   └── validate_environment.py
├── tests/
│   ├── test_environment.py
│   ├── test_scenarios.py
│   ├── test_policies.py
│   ├── test_ppo.py
│   ├── test_metrics.py
│   ├── test_evaluation.py
│   └── test_reproducibility.py
├── models/
├── results/
│   └── <run_id>/
│       ├── raw/
│       ├── processed/
│       ├── tables/
│       └── figures/
├── logs/
└── docs/
    ├── methodology.md
    ├── experiment_protocol.md
    └── limitations.md
```

Include a `pyproject.toml` so `src/inventory_rl` can be installed cleanly in editable mode (`pip install -e .`), ensuring imports work reliably across `scripts/`, `app/`, and `tests/`.

Create missing output directories automatically. Use timestamped experiment folders or run IDs (`results/<run_id>/`) so previous results are not overwritten.

## 5. Functional requirements

### 5.1 Inventory environment

Implement a Gymnasium-compatible environment with:

- 180-step episodes.
- Exactly 14 observation features.
- `Discrete(11)` actions.
- Action indices mapped to order quantities 0, 20, ..., 200.
- Reproducible `reset(seed=...)`.
- Valid `step()` return values: `observation, reward, terminated, truncated, info`.
- Finite observations that match the declared observation space.
- A documented daily transition order.

Document the exact 14 state features in one location. Do not silently change their meaning or count.

Document a consistent daily event order, for example:

1. Agent chooses order.
2. Supplier pipeline is updated.
3. Due orders arrive.
4. Demand is realized.
5. Demand is fulfilled and backlog is updated.
6. Inventory and pipeline are updated.
7. Cost is calculated.
8. Next observation is generated.

This is an implementation sequence to confirm, not a claim about the original simulator. Use the same transition logic for training, baselines, and evaluation.

Track cost components separately, such as ordering, holding, and shortage/backlog costs, but include only cost terms supported by the original experiment or explicitly documented as new assumptions. Return cost components through `info`.

### 5.2 Six scenarios

Define each scenario in `config/scenarios.yaml` and `scenarios.py`.

| Scenario | Behavior to represent |
| :--- | :--- |
| Normal demand | Configured normal operating demand process |
| Sudden demand surge | Sharp demand increase during a configured episode period |
| Supplier delays | Longer or less reliable supplier lead times |
| Changing demand | Demand characteristics change during the episode |
| Compound stress | Multiple adverse conditions occur together |
| Limited storage with cost shift | Restricted storage capacity and changed cost parameters |

All scenario values must be configurable. Do not invent dates, distributions, probabilities, capacity, or cost shifts and describe them as original settings. Add tests proving each scenario changes its intended behavior.

### 5.3 PPO agent

Use Stable-Baselines3 PPO with the Gymnasium environment. Requirements:

- Discrete 11-action output.
- Correct action-index-to-order-quantity mapping.
- Training and evaluation environments kept separate.
- Save model, configuration snapshot, random seed, package versions, and logs.
- Support model loading and inference.
- Run Gymnasium's environment checker (`gymnasium.utils.env_checker.check_env`).
- Record training parameters.

A previously discussed draft mentioned 250,000 training timesteps and reward `-C_t / 100`. These are **provisional until checked against the original notebook or experiment**. Keep them configurable; do not silently replace them with other values.

### 5.4 Baseline policies

**Fixed base-stock:** Use a fixed target inventory level and calculate the required order based on a clearly defined inventory position. Convert the desired order to the nearest permitted action.

**Validation-tuned order-up-to:** Select its target using validation data only. Never tune using held-out test seeds. Save the selected target and tuning procedure in experiment metadata.

Both baselines must use the same environment transition logic and action constraints as PPO.

### 5.5 Evaluation protocol

For each policy, run:

- 6 scenarios.
- 30 held-out seeds per scenario.
- 180 episodes per policy.

Use matching scenario-seed pairs for every policy to enable paired comparisons. Training, validation, and test seeds must be separate.

Save episode-level fields:

- Policy
- Scenario
- Seed
- Total episode cost
- Fulfillment rate
- Mean backlog
- Final backlog
- Cost components
- Episode length
- Model/run identifier

Do not silently drop failed episodes. Record and explain failures.

### 5.6 Metrics

Use documented definitions:

**Total episode cost**

$$C_{\mathrm{episode}} = \sum_{t=1}^{T} C_t$$

**Fulfillment rate**

$$\mathrm{Fulfillment\ Rate} = \frac{\mathrm{Units\ fulfilled}}{\mathrm{Units\ demanded}} \times 100$$

Define treatment of backlogged demand and zero-demand episodes consistently.

**Mean backlog**

$$\mathrm{Mean\ Backlog} = \frac{1}{T} \sum_{t=1}^{T} B_t$$

**Final backlog**

$$\mathrm{Final\ Backlog} = B_T$$

Report overall and scenario-wise metrics. Identify whether each aggregate is a mean, median, or another statistic.

### 5.7 Statistical comparison

Perform paired episode-level comparisons using matching scenario-seed combinations. For each PPO-versus-baseline cost comparison:

- Calculate paired differences.
- Report mean paired difference.
- Calculate a 95% confidence interval using a documented method (e.g., paired bootstrap or paired $t$-interval).
- Report the number of paired episodes.

Prior reported reference comparisons were:

- PPO minus fixed base-stock: -27,786.76; 95% CI [-36,015.80, -20,105.25].
- PPO minus tuned order-up-to: -10,415.61; 95% CI [-11,958.01, -8,956.05].

Recalculate these from the new run; never paste them into fresh result files.

### 5.8 Visualizations

Generate figures from actual saved evaluation data:

1. PPO training reward or cost curve.
2. Overall mean cost by policy.
3. Fulfillment rate by policy.
4. Mean backlog by policy.
5. Scenario-wise mean cost.
6. Scenario-wise fulfillment.
7. Episode cost distributions.
8. Representative inventory, demand, order, and backlog time series.

Use titles, axis labels, units, legends, and high-resolution image export.

### 5.9 Streamlit dashboard

Create a dashboard that:

- Selects scenario and policy.
- Runs a single simulation episode.
- Displays inventory, demand, order quantity, and backlog over time.
- Compares policy metrics.
- Displays overall and scenario-wise results.
- Shows the configuration and model associated with the results.

Do not retrain PPO on every dashboard refresh. If model/results are missing, show clear instructions.

## 6. Configuration

Keep simulator and experiment parameters out of hard-coded source logic. Validate configuration invariants on load (for example, asserting that `(maximum_order - minimum_order) / order_step + 1 == action_count`).

Example `config/default.yaml`:

```yaml
project:
  name: "Uncertainty-Aware Deep Reinforcement Learning for Dynamic Inventory Optimization"
  horizon: 180
  state_features: 14

action_space:
  type: "discrete"
  action_count: 11
  minimum_order: 0
  maximum_order: 200
  order_step: 20

evaluation:
  seeds_per_scenario: 30
  scenarios:
    - normal_demand
    - sudden_demand_surge
    - supplier_delays
    - changing_demand
    - compound_stress
    - limited_storage_cost_shift

training:
  algorithm: "PPO"
  total_timesteps: 250000  # provisional; verify
  reward_scale: 100        # provisional; reward = -daily_cost / reward_scale
  seed: 42

outputs:
  root: "results"
  models: "models"
  logs: "logs"
```

The above training timestep, reward scale, and seed are examples/provisional values, not confirmed original settings. Add verified simulator costs, demand parameters, lead-time rules, capacity, and PPO hyperparameters after checking the original experiment.

## 7. Build in Antigravity — staged prompts

Do not ask Antigravity to create everything at once. Complete one stage, inspect the code, run tests, and then proceed.

### Stage 1 — Project foundation

Prompt Antigravity:

> Read this entire build guide. Create the directory structure, Python package layout, `pyproject.toml`, `requirements.txt`, `.gitignore`, configuration placeholders, and `README.md`. Do not implement the simulator yet. Ensure the project can be installed in a clean virtual environment (`pip install -e .`) and imports work. Show the created files and setup commands. Identify all experiment parameters that are still unknown.

Check:

- Structure matches this guide.
- Dependencies and local package install cleanly.
- Imports work.
- No machine-specific absolute paths.

### Stage 2 — Inventory environment

> Implement the Gymnasium inventory environment. It must have a 180-step horizon, exactly 14 observation features, and `Discrete(11)` actions mapped to order quantities 0–200 in steps of 20. Implement seeded reset, step, documented event order, cost components, and useful `info` fields. Keep uncertain parameters configurable and mark unverified values as provisional. Add unit tests for observation shape, action mapping, reset, termination, finite values, inventory accounting, and reproducibility.

Check:

- `reset(seed=...)` returns a valid observation.
- Observation shape is exactly `(14,)`.
- Observations are finite and in the declared space.
- All 11 actions map correctly.
- `step()` returns the Gymnasium five-value result.
- Episode ends at 180 steps.
- Identical seed/configuration produces identical trajectories.

### Stage 3 — Six scenarios

> Implement the six scenarios in `scenarios.py` and `config/scenarios.yaml`. Make each scenario configurable and document its behavior. Do not invent exact experimental parameters. Add tests proving that each scenario changes the intended dynamics and that all scenarios remain reproducible under fixed seeds.

Check all scenario names load, invalid names fail clearly, and scenario configuration is recorded with each run.

### Stage 4 — Baselines

> Implement fixed base-stock and validation-tuned order-up-to policies. Use a consistent inventory-position definition and the same 11-action mapping. Tune the order-up-to target using validation data only. Never use held-out test seeds for tuning. Save the selected target and tuning procedure. Add policy tests.

Check policies always return valid actions and tuning does not access test seeds.

### Stage 5 — PPO

> Implement PPO training using Stable-Baselines3 and the Gymnasium environment. Use the configured discrete action space and reward definition. Save the model, training metadata, configuration snapshot, seed, package versions, and logs. Add a training CLI and model-loading support. Verify training timesteps and reward scaling against the original experiment before finalizing them.

Check environment checker, short training smoke test, model save/load, valid predictions, and separation of training/evaluation environments.

### Stage 6 — Evaluation and statistics

> Evaluate PPO and both baselines across all six scenarios and 30 held-out seeds per scenario. Use identical scenario-seed pairs for each policy. Save raw episode data, aggregate CSV/JSON, overall and scenario-wise metrics, paired cost differences, and 95% confidence intervals. Do not hard-code reference results.

Check 180 episodes per policy, paired seed matching, raw data retention, and reproducible aggregate calculations.

### Stage 7 — Figures and tables

> Generate all required Matplotlib figures and CSV tables from saved result files. Include training curve, overall policy comparison, scenario-wise comparison, fulfillment, backlog, episode cost distributions, and representative time-series plots. Use labels, units, titles, legends, and high-resolution output. Never hard-code the prior reference metrics.

Check chart values match result tables and plots can be regenerated without retraining.

### Stage 8 — Dashboard

> Build the Streamlit dashboard with scenario/policy selectors, single-episode simulation, inventory/demand/order/backlog charts, policy metrics, and scenario-wise comparisons. Load saved models and results. Do not retrain automatically. Handle missing artifacts gracefully.

Check dashboard launch, selectors, charts, and clear missing-artifact messages.

### Stage 9 — Testing and debugging

> Run `pytest`, Gymnasium environment checks, a short PPO training test, baseline tests, and a small evaluation test. Fix root causes; do not weaken or delete tests to make them pass. Report commands, outcomes, and unresolved issues.

### Stage 10 — Final experiment

> Verify all configuration values, training/validation/test seed separation, baseline tuning, model checkpoint, and package versions. Train PPO, evaluate all three policies on six scenarios and 30 held-out seeds per scenario, generate tables and figures, and save an experiment manifest. Do not claim exact reproduction unless the original settings have been verified.

## 8. Setup and commands

### Windows (PowerShell)

From the project root:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### macOS / Linux (Bash/Zsh)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Supported CLI commands

The project should support:

```powershell
python scripts/validate_environment.py
python scripts/train.py
python scripts/evaluate.py
python scripts/run_all.py
streamlit run app/dashboard.py
pytest -q
```

Scripts should accept a configuration path where practical, print progress, and return a non-zero exit code on failure.

## 9. Expected outputs

All run-specific artifacts should be saved under a unique run directory (`results/<run_id>/`) so previous experiments are never overwritten:

```text
results/<run_id>/
├── manifest.json
├── raw/
│   └── episode_results.csv
├── processed/
│   ├── overall_metrics.csv
│   ├── scenario_metrics.csv
│   └── paired_cost_comparisons.csv
├── tables/
│   ├── overall_comparison.csv
│   ├── scenario_comparison.csv
│   └── statistical_comparison.csv
└── figures/
    ├── training_curve.png
    ├── overall_cost_comparison.png
    ├── fulfillment_comparison.png
    ├── backlog_comparison.png
    ├── scenario_cost_comparison.png
    ├── scenario_fulfillment_comparison.png
    ├── episode_cost_distribution.png
    └── representative_time_series.png
```

- `processed/` stores full machine-readable aggregate metrics and statistical outputs.
- `tables/` stores formatted, report-ready summary tables.

Also save the PPO model, model metadata, configuration snapshot, training logs, baseline tuning output, evaluation seed list, and experiment manifest. Never overwrite prior experiment outputs without warning.

## 10. Test plan

| Test ID | Test | Expected result |
| :--- | :--- | :--- |
| ENV-01 | Environment reset | Valid 14-feature observation |
| ENV-02 | Observation space | Observation belongs to declared space |
| ENV-03 | Action mapping | 11 actions map to 0–200 by 20 |
| ENV-04 | Environment step | Valid Gymnasium return values |
| ENV-05 | Episode horizon | Ends after 180 steps |
| ENV-06 | Reproducibility | Same seed gives same trajectory |
| SCN-01 | Scenario loading | All six scenarios load |
| SCN-02 | Scenario behavior | Intended dynamics change |
| POL-01 | Fixed base-stock | Valid action returned |
| POL-02 | Order-up-to | Valid action returned |
| PPO-01 | PPO smoke training | Training completes |
| PPO-02 | Model inference | Loaded model returns valid action |
| EVAL-01 | Paired evaluation | Same scenario-seed pairs per policy |
| EVAL-02 | Full evaluation | 180 episodes per policy |
| MET-01 | Metrics | Match hand-calculated examples |
| STAT-01 | Paired statistics | Correct difference and confidence interval |
| VIS-01 | Plot generation | Figures generated from result files |

Also test zero demand, zero inventory, maximum order, capacity constraints, high backlog, and supplier delays.

## 11. Research integrity and limitations

The final report must:

- Identify the environment as a synthetic single-item simulator.
- Avoid claiming real-world deployment.
- Avoid claiming PPO wins in every scenario.
- Report scenario-level exceptions.
- Separate training, validation, and test seeds.
- Never tune baselines on test data.
- Preserve episode-level results and disclose failures.
- State the number of PPO training seeds. The earlier experiment used one training seed; do not imply multi-seed robustness unless more runs are performed.
- State limitations: synthetic environment, single-item setting, limited training-seed evidence if unchanged, no explicit production yield/capacity uncertainty unless implemented, and no formal robust-optimization baseline unless added.
- Never invent citations, datasets, hardware specifications, or results.

## 12. Final definition of done

- [ ] Installs in a clean Python environment (`pip install -e .`).
- [ ] Simulator runs for 180 days.
- [ ] Observation has exactly 14 features.
- [ ] Action space has exactly 11 valid ordering actions.
- [ ] All six scenarios work.
- [ ] Both baseline policies work.
- [ ] PPO trains, saves, loads, and predicts.
- [ ] All policies use identical environment transition logic.
- [ ] Evaluation uses 30 held-out seeds per scenario.
- [ ] Full evaluation has 180 episodes per policy.
- [ ] Raw episode metrics are saved.
- [ ] Overall and scenario-wise comparisons are generated.
- [ ] Paired cost differences and confidence intervals are generated.
- [ ] Figures and tables are saved from actual data.
- [ ] Streamlit dashboard works.
- [ ] Automated tests pass.
- [ ] README and experiment documentation are complete.
- [ ] Assumptions and limitations are documented.

## 13. Master instruction to paste into Antigravity

> Read the complete `ANTIGRAVITY_PROJECT_BUILD_GUIDE.md` before coding. You are the lead Python, reinforcement-learning, simulation, testing, and dashboard engineer for this project.
>
> Build in the stages described in this document. Start with Stage 1 only. Before coding, summarize the architecture and list experiment parameters that are unknown. Do not invent missing experimental details or present assumptions as verified facts.
>
> After each stage, run relevant tests, show files created or changed, explain how to execute the stage, and wait for my approval before moving to the next major stage.
>
> Maintain modular code, useful type hints and docstrings, reproducible seeds, configuration-driven parameters, and clear errors. Never hard-code reported research results into evaluation outputs. Keep training, validation, and test data separate.
>
> The final deliverable is a working, tested Python project with PPO training, two baseline policies, six scenarios, a 180-day simulation, 14 state features, 11 discrete ordering actions, 180 held-out evaluation episodes per policy, statistical analysis, visualizations, and a Streamlit dashboard.
>
> Begin with **Stage 1 — Create the project foundation**. Do not skip ahead.

## 14. Verify before the final full run

Before launching the complete experiment, verify from the original notebook or code:

- Exact definitions of the 14 state features.
- Daily inventory transition order.
- Demand distributions and scenario change rules.
- Supplier lead-time model.
- Ordering, holding, shortage, and other cost coefficients.
- Storage-capacity behavior.
- PPO hyperparameters and total training timesteps.
- Reward scaling (`-C_t / 100` was previously mentioned but needs verification).
- Fixed base-stock target.
- Validation procedure for the order-up-to target.
- Training seed and held-out evaluation seeds.

If the original implementation is unavailable, document assumptions, use a new configuration, and describe the results as a new implementation rather than an exact reproduction.

**Recommended order:** simulator → scenario tests → baseline policies → PPO training → evaluation → statistics → plots → dashboard. Do not start expensive full training until the environment and baseline tests pass.