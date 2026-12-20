## 1. Purpose and intended use

Each month, the random forest ranks eligible S&P 500 stocks by their predicted return above the three-month Treasury bill rate over the next 21 trading days. The rankings support portfolio research and paper trading.

## 2. Data and assumptions

The model uses prices, trading volume, SEC financial statements and macroeconomic data available at each forecast date. Features include momentum, valuation, profitability, volatility, liquidity and company size. Size is log market capitalization, calculated as ln(closing price × split-adjusted shares outstanding). The dataset incorporates corrected share counts and excludes dates with ambiguous ticker-to-company matches.

## 3. Model and portfolio construction

The forest averages predictions from 200 trees, each with a maximum depth of five and at least 43 observations per leaf. Monthly refits use an expanding training window, a one-month embargo and only fully observed returns. The portfolio weights the top 20% of stocks equally and charges 10 basis points per purchase or sale.

## 4. Validation and holdout results

The single holdout run used the frozen configuration tagged `pre-holdout-v0.9` after 1,528 recorded trials. The forest earned 10.39% annually after costs in validation (January 2016–November 2023) and 12.39% in the holdout (January 2024–September 2026). Its mean rank correlation with realized returns (Rank IC) fell from 0.0030 to −0.0116. Only H3 passed. The forest’s information ratio against SPY exceeded OLS-3’s (−0.90 versus −1.76), though both portfolios trailed SPY. Neither the ensemble versus OLS-3 (H1) nor adding SEC filing sentiment to the forest (H2) cleared the preset t-statistic threshold of 2 for gains in Rank IC.

## 5. Known limitations

The comparison with OLS-3 depends on the backtest period. Moving the start from January 2016 to January 2018 turned the forest’s 0.21 information ratio lead into a 0.13 deficit at the same trading cost.

## 6. Monitoring thresholds

Monthly alerts flag a 12-month mean Rank IC below zero, a feature’s population stability index (PSI) above 0.20 relative to January 2022–November 2023, or portfolio turnover above 50%. September 2026 triggered all three. Rolling Rank IC was −0.0148, PSI for the size × VIX interaction was 1.01, and turnover reached 65.61%.

## 7. Ownership and review

Shujun Yao. 
