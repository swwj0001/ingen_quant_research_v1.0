# ADR 0003: Separate Tuning and Evaluation in Rolling Forecasts

Status: Proposed

Date: 2026-11-14

Context and Alternatives: The expanding window retains more historical samples, and the fixed-length rolling window pays more attention to recent data, but will discard early samples. Ordinary K folds may mix past and future data. If the same batch of months is used for both tuning and model evaluation, the results are likely to be high, so it is necessary to separate tuning from the evaluation of the following months.

Decision and Consequences: This project uses expanding window rolling forward validation, and the development period is 2010-2023. The first round of candidate training period is from 2010 to 2014, 2015 is used for tuning, and January 2016 is the first month of out-of-sample evaluation. After that, each time moved forward by 1 month, the validation window was maintained for 12 months, and each round only evaluated the forecast of the next month. The training sample eliminates overlapping labels and retains a one-month isolation period from the validation period. The tuning only uses the labels that have completed the return calculation before the forecast. This can form one out-of-sample prediction per stock per month, but the model needs to be trained repeatedly. From 2024-01-01 to 2026-09-30 is the sealed evaluation period, which will be unlocked once after the fixed configuration in the 7th week.
