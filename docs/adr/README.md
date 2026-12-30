# Research design decisions

The three Week 1 records come from the [research landscape brief](../W01_Research_Landscape_Brief.pdf), pages 10–13. Each transcription keeps the original wording, date and status. The notes below document later work separately.

## Week 1 decisions

| Record | Question | Source pages |
| --- | --- | --- |
| [0001 · Universe and survivorship](0001-universe-and-survivorship.md) | Which companies could enter the monthly ranking? | 10–11 |
| [0002 · Target and horizon](0002-target-and-horizon.md) | Which return does the model predict, and when does the holding period end? | 11–12 |
| [0003 · Validation scheme](0003-validation-scheme.md) | How are tuning, monthly evaluation and the final holdout separated? | 12–13 |

The [research design](../W01_Research_Design.pdf) gives the hypotheses, decision rules and time split.

## Implementation and later findings

| Stage | Record | Detail |
| --- | --- | --- |
| Week 2 | [Market data availability](W02-01-market-series-availability.md) | The first archived values of four macro series enter at the next market open under an explicit timing assumption. |
| Week 2 | [Eligibility and financial statements](W02-02-eligibility-fundamentals.md) | Missing company identifiers restrict coverage even with historical index membership. |
| Week 2 | [Labels, validation and benchmarks](W02-03-labels-validation-benchmarks.md) | The implementation specifies the forecast cutoff, return endpoints, purge rule and one-month embargo. |
| Week 5 | [Backtest execution and costs](W05-01-backtest-execution-and-costs.md) | This record documents trading and cost assumptions for portfolio evaluation. |
| Week 7 | [Model card](../W07_Model_Card.md) | Later checks corrected share counts and excluded ambiguous company matches. The card reports the single holdout evaluation and the sensitivity to the backtest start date. |
| Week 7 | [Reproduction](../W07_Reproduction.md) | Docker recomputes the development period and redraws holdout figures from saved result tables. The holdout stays closed during reproduction. |

For research only. This material does not constitute investment advice.
