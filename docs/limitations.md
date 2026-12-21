# Research Integrity and Limitations

## 1. Synthetic Scope and Non-Reproduction Notice

- This project implements a **synthetic, single-item dynamic inventory simulator** for controlled policy benchmarking. It does **not** represent a real-world enterprise ERP deployment, and experimental findings should not be generalized to live supply chains without domain validation.
- Original experimental notebooks and exact simulator/hyperparameter artifacts were unavailable. Accordingly, all scenario distributions, cost parameters, storage constraints, the 14 state features, daily event ordering, baseline targets, and PPO settings in `config/default.yaml` and `config/scenarios.yaml` constitute a **new provisional implementation** (`new_provisional_implementation`), not an exact reproduction of any prior published or reported numbers.

## 2. Methodological Safeguards

- **Strict Seed Separation:** Training episode seeds (`100000+`, master seed `42`), baseline validation seeds (`1000..1014`), and held-out test seeds (`2000..2029`) are strictly disjoint and programmatically verified at configuration load time.
- **No Test Leakage:** Validation-tuned order-up-to (`tuned_order_up_to`) selects its target `S*` exclusively on validation seeds and never accesses held-out test seeds.
- **Identical Dynamics:** PPO, fixed base-stock, and validation-tuned order-up-to execute against the exact same `InventoryEnv` transition dynamics, 11 discrete order actions (`0..200` by `20`), and cost accounting.
- **Episode-Level Transparency:** All 180 held-out `(scenario, seed)` outcomes per policy (540 total episodes) are retained in `raw/episode_results.csv` with explicit `status` and `error_message` fields; failed episodes are never silently dropped.
- **Scenario-Level Honesty:** Overall aggregate superiority does not imply dominance in every scenario; scenario-wise comparisons and paired confidence intervals are reported separately so scenario-level exceptions are visible.

## 3. Known Limitations

1. **Single Training Seed:** The default PPO run uses **one training seed (`42`)**. Results reflect that trained checkpoint and do not establish multi-seed RL training variance or robustness across random initializations without running additional training seeds.
2. **Single-Item Setting:** Models only one SKU with no multi-item cross-elasticity, budget coupling, or multi-echelon network effects.
3. **No Production Yield or Order Capacity Uncertainty:** Order quantities up to `200` units/day are always accepted by the supplier (subject only to stochastic lead-time delay); partial fulfillment by suppliers or manufacturing yield defects are not modeled.
4. **Heuristic Baselines Only:** Comparisons are against a fixed base-stock rule and a single validation-tuned order-up-to target (`S*`), without a formal robust-optimization, stochastic dynamic programming, or scenario-adaptive oracle baseline.
5. **Provisional Reward Scaling and Hyperparameters:** PPO uses provisional defaults (`total_timesteps = 250000`, `reward_scale = 100.0`) unless calibrated against verified domain specifications.
