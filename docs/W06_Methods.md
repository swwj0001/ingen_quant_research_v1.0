# Week 6 research notes

## Run

From the checkout that produced the corrected Week 5 run, use the following commands.

```text
uv run --locked python scripts/run_week6.py --check
uv run --locked python scripts/run_week6.py
```

A clean checkout containing the formal dashboard snapshot needs only the following command.

```text
uv run --locked streamlit run scripts/week6_dashboard.py
```

The dashboard reads docs/week6/dashboard. The optional smoke run writes to data/week6_smoke. The research scripts use local files only. Data preparation, network access to market sources, and NLP inference are outside this stage.

## Scope and timing

The frozen Week 2 sample determines the 95 monthly folds from January 2016 to November 2023. Each fold keeps the original purging and embargo rules. The analysis ends before January 2024. The formal run logs the data and code fingerprint, split hash, configuration and fold metrics to the local MLflow experiment ingen_qr_week6. The diagnostic run does not search for hyperparameters or add strategy trials to the historical count.

Use timing_audit.csv to check filing and panel availability. The macro series retain the first-vintage, next-session availability assumption from Week 2. True publication timestamps remain unverified. The forecast cutoff is the previous session close plus one hour. Neither a timestamp check nor a sensible feature sign establishes causality.

## Model scopes

| Model | Inputs and score |
| --- | --- |
| RF | Week 5 corrected core. Apply market_cap_corrections.csv to log size and the five valuation ratios before redoing the original cross-sectional transformations. |
| LightGBM | Original Week 3 GBDT with the annual validation winners from the frozen experiment log. |
| Ensemble | Exact three members recorded in each Week 3 validation fold. Average their cross-sectional percentile ranks. |
| Text RF | Refit the separate Week 4 all-text experiment on its original features, missing flags and annual RF settings. |
| OLS-3 | Saved corrected comparison signal. Used for IC and portfolio comparisons. |

The portfolio analysis always uses the saved Week 5 ledgers. Only the core RF and OLS-3 signals use the share correction. The ensemble is a historical diagnostic. Text RF does not drive the mandates. In model_audit.csv the RF and LightGBM refits must agree with their saved predictions within 1e-8. Ensemble checks allow one cross-sectional rank step for ties. The text refit has no archived-score check.

## Attribution

The default sample is 32 randomly selected scored names per month, drawn with a fixed seed. Tree SHAP is computed on the fitted forest and LightGBM models. The ensemble uses 32 sampled feature orderings with training rows as backgrounds. Member scores are compared with that month's fixed peer distributions using average ranks for ties. Contributions sum to the explained score. Ensemble contributions are in rank units. The other models predict 21-session excess return.

Permutation importance is the drop in monthly Rank IC after shuffling one column within the full test cross-section, averaged over three shuffles. The ensemble reranks every perturbed cross-section. Rank stability is the Spearman correlation of feature rankings in successive windows. The two-month smoke preview spans the first and last windows only.

The top five features per model are selected by mean absolute SHAP across months. Each partial dependence curve replaces one model input by its observed monthly percentile values, holds other inputs fixed and averages predictions across the sampled stocks. Partial dependence can create unusual combinations of related columns. Economic priors are screening assumptions. Review sign conflicts and unstable directions against timestamps, reporting flags, interactions and correlated columns before using the features in an investment thesis. The dashboard shows the high and low forecast in each monthly sample with eight leading signed contributions and the remaining sum.

## Market states

At each rebalance, standardize VIX, term spread, credit spread and 63-session SPY trend using earlier observations only. Fit three K-means clusters with ten initializations, then classify the current observation. Order centers by standardized VIX plus credit spread minus trend. The descriptive names are relative to the available history.

The conditional forecast screen asks if the state improves next-period RF Rank IC estimates. It compares the expanding mean to the mean in the current state on identical dates with at least 24 mature observations overall and six in that state. A month's IC enters the reference sample only after its latest label is available. Positive pooled minus conditional squared error favors conditioning. The research rule calls for further investigation when the average gain is positive and its six-lag Newey–West t-statistic exceeds 1.96. This screen does not estimate the performance of a traded switching strategy.

## Portfolio risk

The three mandates use the full-cost ledger as the main view. The H3 RF and OLS-3 equal-weight top quintiles use the flat 10 bp per side view for the primary comparison. Balanced RF and Balanced OLS-3 provide a second matched comparison. The growth benchmark is the Week 5 blend of 80% SPY and 20% equal-weight thematic stocks. Other portfolios use SPY. The strategy comparison reports RF minus OLS-3. A positive drawdown difference means the RF loss was shallower.

Monthly returns run from one entry open to the next. Drawdown and one-day risk use daily closes. Historical VaR is the inverse empirical loss CDF. Historical CVaR integrates the worst tail with fractional weight at its boundary. The normal estimates use the sample mean and standard deviation. Both 95% and 99% levels are reported. Stress results compound daily returns for March 2020, calendar 2022 and March 2023 with a fresh initial peak in each window.

Ex-ante volatility uses a single-index SPY model fit on up to 252 earlier daily returns with at least 189 matched observations. Market variance equals squared portfolio beta times SPY variance. Specific variance sums squared weights times the individual residual variances, assuming zero residual cross-covariance. Annualization uses 252 trading days. Estimates use actual opening holdings with prior-close data. When a holding lacks adequate history, covered risk and unmodeled weight remain visible, while full-book risk is unavailable.

Concentration uses post-trade holdings, excludes cash and normalizes HHI by invested value. The thematic sleeve is reconstructed from the frozen transfer ranking and equal-weight rule. The combined weight in selected names includes overlaps with the core. Liquidity uses the Week 5 paper AUM of $100 million, a 21-session split-adjusted ADV with at least 17 observations, the previous raw close and 10% participation. Positions liquidate in parallel. The slowest holding sets the fractional exit horizon. One-day capacity scales that horizon to one day. Unknown volume prevents a complete estimate. The summary lists the number of fully covered months.
