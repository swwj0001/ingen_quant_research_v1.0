# Week 5 backtest decisions

## Forecast and trade timing

Rank securities and freeze target weights at the prior month's final XNYS
session close plus one hour. Forecast-time turnover uses those closing marks.
Apply orders at the first session's open. Record executed one-way turnover
separately because the opening marks and available quotes can change. Resolve
score ties by ticker and round the number selected upward. Long-short portfolios
hold +100% in the top decile and -100% in the bottom decile, with no borrow
charge. Normalize their reported one-way turnover by gross exposure.

The previous month closes at the next rebalance's pretrade opening NAV. The
Week 2 label shares the entry open and ends at session 21's close. The terminal
checkpoint is an opening mark without trades. Return periods stay before the
sealed holdout. The factor table is used only for ex-post evaluation and is
compounded from the entry session through the session before the exit. Published
factors are close-to-close, while portfolio periods are open-to-open.

## Prices and costs

A missing open blocks orders in that security. Keep the existing units and mark
them at the last available close. Sell before buying. If available cash cannot
cover all buy orders, reduce only the buy orders proportionally. Keep unused
cash in the portfolio. Calculate targets once using the gross ledger at the
preceding close. Apply those targets separately to the pretrade NAV of each
cost view. Each view carries its own units, cash and NAV and pays only its own
fees on current fills. Gross uses a zero fee. Flat uses the fixed ten-basis-point
rate. Full-model buy sizing solves for the cash available after sell fees and
the buy fees at the resulting trade sizes. Cash earns the forecast-known
first-vintage DGS3MO annual rate pro-rated by elapsed calendar time.

A missing close uses the last available close. At a rebalance, after at least
ten completed XNYS sessions without a close and an unavailable current open,
convert the stale holding at its last close with the configured haircut. The
proceeds are available for this rebalance. Long proceeds receive a haircut;
short liabilities increase by the same percentage. This is a modeling
assumption without observed delisting events or transaction costs on the
synthetic exit. The zero and thirty percent cases are separate trial scenarios.

Flat fees are ten basis points per absolute dollar filled in the base config.
The full view adds the estimated half-spread and a separate market impact proxy.
For the spread, take valid adjacent pairs in the trailing 21 XNYS sessions.
Drop pairs spanning a split or missing high or low. Use the Corwin-Schultz
two-day estimate, floor each pair at zero, take the mean and halve it. Cap the
half-spread at 100 bps. Use the monthly cross-sectional medians for missing
spread and Amihud and report the count. Impact is 0.5 times known Amihud times
absolute filled dollar size in millions at the configured paper AUM, capped
at 50 bps. Cap and median conventions are config driven. The base fee applies
to the initial cash-to-stock trades.

Each ledger uses a pretrade opening mark and a session-close mark. Stock and
cash P&L, including that ledger's fees, reconcile to each open-to-open return.
Close-to-close returns chain to the session-close marks. Open-to-open returns
chain to the opening marks. Trades, weights, fees and turnover are reported by
cost view. A fully investable target without blocked trades uses available cash
net of current fees. A cash target or unfilled orders can leave cash in any
view. Volatility and annualized return metrics use monthly returns. Daily marks
support drawdowns and Week 6.

## Benchmarks and risk

Use SPY total return as the common performance benchmark. The Growth/Thematic
mandate also has a benchmark that rebalances monthly to 80% SPY and 20% of the
forecast-time thematic universe equally weighted. The cap-weighted investable
S&P 500 proxy generates name and sector limits; report its return and coverage
against SPY. SEC SIC classifications reuse the Week 3 snapshot and are not
historical point-in-time classifications.

Use 252 trailing close-to-close returns ending before the trade day. Retain
names with at least 189 observations, demean and zero-fill missing residuals.
Estimate the stock covariance Sigma with Ledoit-Wolf on the risk-eligible
stocks and annualize it by 252. Rebase the cap-weight benchmark b over eligible
names with a known market cap. Names with missing caps remain eligible at
zero benchmark weight, including in the sector benchmark. Their name limit
is the active name cap.

Calculate the daily gap as b' r_t minus the SPY return. Estimate g, the stock
covariance vector with that gap, and s2, the gap variance, as sample moments
on the same window and annualize both by 252. For active weights d = w - b,
SPY tracking error squared is d' Sigma d + 2 d' g + s2. At w = b, tracking
error is sqrt(s2). Record it as `benchmark_spy_tracking_error` in the monthly
benchmark coverage report. Calculate SPY beta as w' beta, where each stock's
beta is its sample covariance with SPY divided by SPY's sample variance.
Use the same estimates for allocation and realized constraint diagnostics.
For display, floor the estimated variance at zero before taking its square
root.

For optimization, factor Sigma = L L' and solve L h = g. With active weights
d = w - b, the tracking-error constraint is the second-order cone
`norm(L' d + h) <= sqrt(cap^2 - s2 + h'h)`. A negative squared radius is
infeasible. If Cholesky fails, log a retry using diagonal jitter of
`1e-12 * trace(Sigma) / n`. The NumPy post-solve check uses the original
quadratic tracking-error calculation.

Test turnover at the prior close. Relax the turnover limit once after an
infeasible attempt or a CLARABEL solver error. If the relaxed attempt also
fails, carry the positions forward. The initial rebalance has no turnover
cap and uses a single attempt. An optimal-inaccurate result requires a NumPy
check of every active constraint at tolerance 1e-6. Each solver error is
reported in `constraint_binding.csv` and `infeasible_months.csv` with the
attempt and `solver_status = solver_error`.

For Growth/Thematic, solve the core subject to the residual per-name limit
after the equal-weight thematic sleeve, so overlap stays within the aggregate
five percent target cap. Allocate prior actual holdings between sleeves in
proportion to their last target contributions for core turnover accounting.
A theme with zero eligible scores leaves its budget in cash. An equal-weight
theme already breaching the aggregate name limit is infeasible for the month.
If the shrinkage sensitivity has yet to reach its frozen mature training
minimum, use the transfer-only scores until shrinkage becomes available. The
source prediction table identifies the months where shrinkage is produced.
With too few HRP names to invest fully under the five percent cap, leave
the residual in cash.

## Statistics and trial accounting

CAGR compounds monthly returns and raises growth to 12 divided by the number
of months. Annualized volatility and tracking error are their sample monthly
standard deviations multiplied by square root of 12. Sharpe uses monthly
cash-excess returns; Sortino uses the root mean squared negative cash-excess
return. Drawdown is the daily loss from the running peak, including inception.
Calmar divides CAGR by the absolute maximum drawdown. Annualized IR equals
sqrt(12) times the mean monthly active return divided by its sample standard
deviation. Report direct annual fee drag and gross minus net CAGR. Annualize
factor regression alpha and its standard error by multiplying by 12. Report
six-lag HAC inference with the same correction as Weeks 3 and 4.

The H3 criterion compares RF and OLS-3 net IR at the fixed flat fee, with
top-quintile equal weights and SPY as the common performance benchmark.
The six-lag paired Newey-West result is descriptive. The Week 7 holdout is the
single formal test. Treat the configured momentum replication threshold as a
development validation target. Report both equal-weight and value-weight
replications and any failure. Published MOM differs in universe, weighting
and intraday timing. Remove collateral cash return from the gross long-short
series for the MOM comparison.

The frozen Week 4 remedy cache verifies the historical labeled comparisons.
Select the sole remedy file matching its completion receipt checksum. Skip
only the shrinkage sensitivity and report why if a unique compatible cache
cannot be verified.
Recreate the same thematic-only fits and ranks on the full forecast-time set
using the frozen training rows, random seed and hyperparameters. Keep Week 1
through Week 4 implementation files intact. Track smoke trials separately from
the cumulative formal export.
