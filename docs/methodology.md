# Methodology

## 1. Implementation Provenance

Because original experiment notebooks and baseline parameter files were not available in the workspace, this repository defines a **new provisional implementation** (`implementation_label: new_provisional_implementation`) with all simulator dynamics, cost coefficients, scenario parameters, PPO hyperparameters, and seed partitions documented transparently in `config/default.yaml` and `config/scenarios.yaml`. Results produced by this codebase should be interpreted as outcomes of this new configuration rather than an exact reproduction of prior reported runs.

## 2. Single-Item Dynamic Inventory Simulator

- **Horizon:** $T = 180$ daily steps per episode (`terminated = True` at step 180; `truncated = False`).
- **Action space:** `Discrete(11)` actions $a_t \in \{0, 1, \dots, 10\}$ mapped linearly to order quantities:
  $$q_t = 0 + 20 \cdot a_t \in \{0, 20, 40, \dots, 200\}\ \text{units}.$$
- **Daily transition order** (defined canonically in `src/inventory_rl/environment/dynamics.py`):
  1. Agent selects discrete action mapped to order quantity $q_t$.
  2. Supplier pipeline advances by 1 day; if $q_t > 0$, supplier lead time $L_t \ge 1$ is sampled from the active scenario distribution and $q_t$ is scheduled to arrive in $L_t$ days.
  3. Due orders scheduled for the current day arrive into on-hand inventory.
  4. Daily demand $D_t \ge 0$ is realized from the active scenario demand process.
  5. Available on-hand stock fulfills prior backlog plus today's demand ($\text{fulfilled}_t = \min(\text{on\_hand}_t, B_{t-1} + D_t)$); unmet demand updates end-of-day backlog $B_t$.
  6. Storage overflow $\max(0, \text{on\_hand}_t - \text{storage\_capacity})$ and rolling demand/lead-time histories are updated.
  7. Daily cost components are evaluated:
     $$C_t = C^{\mathrm{order}}_t + C^{\mathrm{hold}}_t + C^{\mathrm{short}}_t + C^{\mathrm{overflow}}_t$$
     where:
     - $C^{\mathrm{order}}_t = \mathbb{I}(q_t > 0)\,c_{\mathrm{fixed}} + c_{\mathrm{unit}}\,q_t$
     - $C^{\mathrm{hold}}_t = c_{\mathrm{hold}}\,\text{on\_hand}_t$
     - $C^{\mathrm{short}}_t = c_{\mathrm{short}}\,B_t$
     - $C^{\mathrm{overflow}}_t = c_{\mathrm{overflow}}\,\max(0, \text{on\_hand}_t - K)$
  8. The 14-feature observation vector is computed and returned with reward $r_t = -C_t / \text{reward\_scale}$.

Unit conservation holds identically at every step under `excess_handling: penalty`:
$$\text{initial\_inventory} + \sum_{\tau=1}^{t} q_\tau = \text{on\_hand}_t + \text{pipeline\_total}_t + \sum_{\tau=1}^{t} \text{fulfilled}_\tau.$$

## 3. Canonical 14 State Features

Defined in `STATE_FEATURE_NAMES` (`src/inventory_rl/environment/dynamics.py`):

| Index | Feature Name | Definition |
| :---: | :--- | :--- |
| 0 | `on_hand_norm` | End-of-day on-hand inventory / `inventory_scale` |
| 1 | `backlog_norm` | End-of-day backlog / `inventory_scale` |
| 2 | `inventory_position_norm` | `(on_hand + pipeline_total - backlog) / inventory_scale` |
| 3 | `pipeline_due_1_norm` | Pipeline arriving on next transition step / `inventory_scale` |
| 4 | `pipeline_due_2_norm` | Pipeline arriving in 2 steps / `inventory_scale` |
| 5 | `pipeline_due_3plus_norm` | Pipeline arriving in $\ge 3$ steps / `inventory_scale` |
| 6 | `last_demand_norm` | Most recent realized daily demand / `demand_scale` |
| 7 | `demand_ma_7_norm` | 7-day rolling mean demand / `demand_scale` |
| 8 | `demand_std_7_norm` | 7-day rolling std of demand / `demand_scale` |
| 9 | `last_lead_time_norm` | Most recent realized lead time / `max_lead_time` |
| 10 | `lead_time_ma_5_norm` | Rolling mean of last 5 lead times / `max_lead_time` |
| 11 | `storage_capacity_norm` | Active storage capacity $K$ / `inventory_scale` |
| 12 | `storage_utilization` | `on_hand / storage_capacity` |
| 13 | `day_fraction` | Normalized episode progress `day_index / horizon` in `[0, 1]` |

## 4. Policies Compared

1. **PPO Agent (`ppo`):** Trained with Stable-Baselines3 `PPO` (`MlpPolicy`, `[128, 128]` MLP, provisional `250,000` timesteps, reward `-C_t / 100`) on a mixed-scenario training wrapper with deterministic training seeds strictly disjoint from validation and test seeds.
2. **Fixed Base-Stock (`fixed_base_stock`):** Uses fixed inventory-position target `160.0` (provisional) and snaps `max(0, target - inventory_position)` to the nearest valid discrete action in `{0, 20, ..., 200}`.
3. **Validation-Tuned Order-Up-To (`tuned_order_up_to`):** Searches candidate target levels `[80, 100, ..., 300]` exclusively on `validation_seeds` across all six scenarios to select `S*` minimizing mean validation episode cost.
