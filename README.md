# Uncertainty-Aware Deep Reinforcement Learning for Dynamic Inventory Optimization

A modular, tested Python simulator, reinforcement-learning benchmark, statistical evaluation suite, and Streamlit decision-support dashboard comparing Proximal Policy Optimization (PPO) against fixed base-stock and validation-tuned order-up-to replenishment policies across six synthetic inventory stress scenarios.

> **Implementation Notice:** Because original experimental notebooks/configurations were not present in the repository, all simulator dynamics, 14 state features, cost coefficients, lead-time rules, storage capacities, PPO hyperparameters, and seed partitions are defined transparently in `config/default.yaml` and `config/scenarios.yaml` as a **new provisional implementation**, not an exact reproduction of prior reported numbers.

## Project Structure

```text
├── config/                  # Experiment & scenario YAML configurations
├── src/inventory_rl/        # Core library package (editable install)
│   ├── environment/         # Gymnasium env, transition dynamics, 6 scenarios
│   ├── agents/              # Stable-Baselines3 PPO training & loading
│   ├── policies/            # Fixed base-stock & validation-tuned order-up-to
│   ├── evaluation/          # Episode runner, metrics, paired bootstrap/t statistics
│   ├── visualization/       # High-DPI Matplotlib figures and summary CSV tables
│   └── utils/               # Config validation, seeding, logging
├── app/                     # Streamlit interactive dashboard
├── scripts/                 # CLI entry points
├── tests/                   # Automated pytest suite
├── docs/                    # Methodology, experiment protocol, limitations
├── models/                  # Saved PPO artifacts & metadata
├── results/                 # Timestamped run outputs (results/<run_id>/)
└── logs/                    # Training & run logs
```

## Setup

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If PowerShell blocks script activation:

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

## CLI Commands

```powershell
python scripts/validate_environment.py
python scripts/train.py
python scripts/evaluate.py
python scripts/run_all.py
streamlit run app/dashboard.py
pytest -q
```

## Documentation

- [Methodology](docs/methodology.md): 14 state features, daily transition order, cost formulation, and policies.
- [Experiment Protocol](docs/experiment_protocol.md): Seed partitioning, six scenarios, evaluation metrics, and paired inference.
- [Limitations](docs/limitations.md): Synthetic single-item boundaries, provisional assumptions, and single-seed RL scope.

## Interactive Demo & Unknown / OOD Stress Test

Run `streamlit run app/dashboard.py` to launch the interactive demo dashboard featuring:

- **1. Live 180-Day Demo:** Switch across all 6 benchmark scenarios, policies, and held-out seeds with cost breakdown, synchronized trajectory charts, and PPO's day-by-day 14-feature decision inspector.
- **2. Unknown / OOD Stress Test:** Evaluate PPO against **5 unseen preset scenarios** defined in `config/unknown_scenarios.yaml` (strictly disjoint from training and validation tuning) or build **any custom scenario live** with interactive sliders, including multi-seed generalization win rates (`seeds 9000+`) and honest reporting of cases where baselines outperform PPO.
- **3. Overall Performance & Statistics:** Full 180-episode benchmark summary, paired confidence intervals, and scenario-level cost-difference chart.

## Latest Recorded Experiment (`eval_20261214_182217_790371`, Provisional Implementation)

Evaluated across all 6 scenarios × 30 held-out seeds (`180` episodes per policy, `0` failed episodes; single PPO training seed `42` for `251,904` actual timesteps; validation-tuned order-up-to `S* = 260.0` vs fixed base-stock `160.0`):

- **PPO Agent:** Mean cost `34,702.63`, fulfillment `99.96%`, mean backlog `6.19`, final backlog `3.38`.
- **Tuned Order-Up-To (`S* = 260`):** Mean cost `58,172.11`, fulfillment `99.94%`, mean backlog `13.05`, final backlog `5.64`.
- **Fixed Base-Stock (`160`):** Mean cost `88,722.80`, fulfillment `99.63%`, mean backlog `39.02`, final backlog `30.51`.
- **Paired Cost Differences (N = 180):**
  - PPO minus Fixed Base-Stock: `-54,020.17` (`-60.89%`), 95% Bootstrap CI `[-67,206.61, -41,519.66]`.
  - PPO minus Tuned Order-Up-To: `-23,469.48` (`-40.34%`), 95% Bootstrap CI `[-28,030.75, -19,313.57]`.
- **Scenario-Level Exceptions:** Fixed Base-Stock had lower mean cost than PPO under `limited_storage_cost_shift` (`34,718.21` vs `39,838.04`), and Tuned Order-Up-To had lower mean cost than PPO under `supplier_delays` (`25,180.79` vs `26,568.41`).

