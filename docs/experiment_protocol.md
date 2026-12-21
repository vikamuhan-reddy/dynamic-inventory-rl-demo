# Experiment Protocol

## 1. Seed Partitioning and Leakage Prevention

All random seeds are strictly partitioned and enforced programmatically in `validate_config()` and `tune_order_up_to()`:

- **Training:** Master seed `42` (1 training seed); episode seeds start at `100000` (`SeededTrainingWrapper`), avoiding all validation and held-out test seeds.
- **Validation (baseline tuning only):** 15 seeds `[1000..1014]` across the 6 scenarios (90 validation episodes per candidate target).
- **Held-out Evaluation (test):** 30 seeds `[2000..2029]` per scenario across 6 scenarios = **180 paired episodes per policy** (540 total episodes).

## 2. Six Evaluation Scenarios

Configured in `config/scenarios.yaml`:

1. `normal_demand`: Stationary Normal demand (mean 35, std 8) with lead times 2–3 days and capacity 260.
2. `sudden_demand_surge`: Baseline demand (mean 35, std 8) with a sharp surge window (days 60–89, mean 80, std 15).
3. `supplier_delays`: Normal demand paired with delayed lead times (`[3, 4, 5, 6, 7]` days, mean 4.85 days).
4. `changing_demand`: Three-phase non-stationary regime (mean 25 -> mean 55 -> cyclical mean `32 + 16*sin(...)`).
5. `compound_stress`: Elevated baseline demand + surge (45 -> 85), delayed lead times (`[3..7]`, mean 5.15 days), capacity 240, and higher shortage cost (10.0/unit).
6. `limited_storage_cost_shift`: Tight storage capacity (`120` units) paired with higher holding (1.2), overflow (6.0), shortage (12.0), unit order (1.8), and fixed setup (50.0) costs.

## 3. Evaluation Metrics and Statistical Inference

- **Total episode cost:** $C_{\mathrm{episode}} = \sum_{t=1}^{180} C_t$.
- **Fulfillment rate (%):** $\frac{\sum_{t=1}^{180} \mathrm{fulfilled}_t}{\sum_{t=1}^{180} D_t} \times 100$ (defined as `100.0%` if total demand is `0`).
- **Mean backlog:** $\frac{1}{180} \sum_{t=1}^{180} B_t$.
- **Final backlog:** $B_{180}$.
- **Paired Comparisons:** Matched `(scenario, seed)` differences $d_i = C_{\mathrm{PPO}, i} - C_{\mathrm{Baseline}, i}$ across all $N=180$ pairs overall (and $N=30$ per scenario), reporting mean paired difference, percent difference, 95% paired bootstrap percentile CI (5,000 resamples), paired Student $t$-interval, and two-sided paired $t$-test $p$-value.
