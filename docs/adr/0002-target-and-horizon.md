# ADR 0002: Predict Excess Returns over 21 Trading Days

Status: Proposed

Date: 2026-11-14

Context and Alternatives: The forecast target can choose the raw return, the excess return of the next 21 trading days, or the weekly return. The weekly period is relatively short, which is easily affected by short-term fluctuations, and may also increase the number of position adjustments and transaction costs. 21 trading days are close to one month, which is convenient to cooperate with the monthly position adjustment. After subtracting the same risk-free returns from stock returns on the same date, the order will not change. The selection of excess returns is mainly to unify the basis for return evaluation.

Decision and Consequences: This project takes the excess returns including dividends in the next 21 trading days as the regression target, and then sorts according to the forecast results, and uses rank IC to evaluate the sorting effect. Before the opening of the first trading day of each month, use the market price of the previous trading day and other information released at that time to generate forecasts. The label is calculated according to the return from the opening of the day to the closing of the 21st trading day, minus the risk-free return of the same period. The DGS3MO available at the time of the forecast is converted according to the actual calendar days. The portfolio is adjusted every month, and the actual holding period is not necessarily exactly 21 trading days, so the label and portfolio returns are calculated according to their respective real dates.
