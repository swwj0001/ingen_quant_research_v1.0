# Week 5 Engine Validation

This run uses development data. The holdout remains locked.

The engine spread is gross portfolio return less the return on collateral cash. The portfolio uses open-to-open prices. Published MOM is compounded from the entry session through the session before the exit and uses close-to-close returns.

| Replication | Months | Monthly correlation | Configured minimum | Status | Mean spread | Mean MOM | NW t (spread) | NW t (MOM) | Sign agreement | Volatility ratio |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| momentum_equal_weight | 167 | 0.8429 | 0.60 | pass | -0.2372% | 0.1926% | -0.609 | 0.772 | 80.84% | 1.559 |
| momentum_value_weight | 167 | 0.8277 | 0.60 | pass | 0.0135% | 0.1926% | 0.030 | 0.772 | 77.25% | 1.765 |

## Reconciliation

| Portfolio | Cost view | Maximum absolute error |
|---|---|---:|
| momentum_equal_weight | gross | 1.055e-14 |
| momentum_equal_weight | net_flat | 1.021e-14 |
| momentum_equal_weight | net_full | 1.055e-14 |
| momentum_value_weight | gross | 3.264e-14 |
| momentum_value_weight | net_flat | 2.531e-14 |
| momentum_value_weight | net_full | 7.883e-15 |
| h3_rf_top_quintile | gross | 3.109e-14 |
| h3_rf_top_quintile | net_flat | 3.775e-14 |
| h3_rf_top_quintile | net_full | 2.132e-14 |
| h3_ols3_top_quintile | gross | 2.531e-14 |
| h3_ols3_top_quintile | net_flat | 2.354e-14 |
| h3_ols3_top_quintile | net_full | 2.265e-14 |
| rf_decile_long_short | gross | 6.217e-15 |
| rf_decile_long_short | net_flat | 7.105e-15 |
| rf_decile_long_short | net_full | 2.609e-15 |
| rf_hrp | gross | 3.508e-14 |
| rf_hrp | net_flat | 2.798e-14 |
| rf_hrp | net_full | 2.465e-14 |
| mandate_conservative_rf | gross | 1.954e-14 |
| mandate_conservative_rf | net_flat | 1.066e-14 |
| mandate_conservative_rf | net_full | 3.086e-14 |
| mandate_balanced_rf | gross | 2.354e-14 |
| mandate_balanced_rf | net_flat | 2.220e-14 |
| mandate_balanced_rf | net_full | 1.377e-14 |
| mandate_growth_thematic_rf | gross | 2.398e-14 |
| mandate_growth_thematic_rf | net_flat | 2.220e-14 |
| mandate_growth_thematic_rf | net_full | 1.510e-14 |
| mandate_balanced_ols3 | gross | 3.109e-14 |
| mandate_balanced_ols3 | net_flat | 2.487e-14 |
| mandate_balanced_ols3 | net_full | 3.242e-14 |
| h3_rf_haircut | gross | 3.109e-14 |
| h3_rf_haircut | net_flat | 3.775e-14 |
| h3_rf_haircut | net_full | 2.132e-14 |
| h3_ols3_haircut | gross | 2.531e-14 |
| h3_ols3_haircut | net_flat | 2.354e-14 |
| h3_ols3_haircut | net_full | 2.265e-14 |
| mandate_balanced_rf_haircut | gross | 2.354e-14 |
| mandate_balanced_rf_haircut | net_flat | 2.220e-14 |
| mandate_balanced_rf_haircut | net_full | 1.377e-14 |
| mandate_growth_thematic_shrinkage | gross | 1.998e-14 |
| mandate_growth_thematic_shrinkage | net_flat | 2.309e-14 |
| mandate_growth_thematic_shrinkage | net_full | 1.377e-14 |
| SPY | gross | 4.130e-14 |
| SPY | net_flat | 4.130e-14 |
| SPY | net_full | 4.130e-14 |
| cash | gross | 2.665e-15 |
| cash | net_flat | 2.665e-15 |
| cash | net_full | 2.665e-15 |
| growth_benchmark | gross | 2.753e-14 |
| growth_benchmark | net_flat | 2.753e-14 |
| growth_benchmark | net_full | 3.864e-14 |
| cap_weighted | gross | 2.576e-14 |
| cap_weighted | net_flat | 2.576e-14 |
| cap_weighted | net_full | 1.998e-14 |

Pytest checks passed in the accompanying test run — 215.
