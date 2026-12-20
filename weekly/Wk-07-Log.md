I spent the first part of this week going back over numbers I thought I was done with.

The share count corrections I’d made in Week 5 affected 100 monthly records across 21 tickers. I checked how they changed market cap, valuation ratios and turnover. I also kept last week’s exclusions for dates when I couldn’t reliably match a ticker to the right company. Then I reran the backtests and compared the results with my earlier ones.

I ran 32 scenarios. The first thing I wanted to know was whether the random forest could keep its lead if trading costs went up fivefold. The random forest portfolio had an average monthly turnover of about 44%, compared with 18% for OLS-3. With that much extra trading, I figured OLS-3 would catch up. At 10 basis points each way, the random forest’s information ratio against SPY was 0.21 higher than OLS-3’s. I raised the cost to 50 basis points, and the random forest was still ahead by 0.14.

What finally flipped the result was leaving out the first two years.

I put the cost back at 10 basis points and moved the start date from January 2016 to January 2018. The random forest fell behind by 0.13. At first I wondered if it had just stopped working as well in later years. But when I started in 2020, it pulled ahead again. Starting in 2022 put OLS-3 back on top. I’d spent so much time looking at the average over 95 months that I hadn’t stopped to ask how much those first two years mattered.

Before I opened the holdout, I recorded the data version, features, model settings, portfolio rules and how I’d judge each hypothesis. I tagged the code in Git, ran the January 2024 to September 2026 evaluation once and verified the run in MLflow.

Only H3 passed. The random forest had a higher information ratio than OLS-3, though both portfolios lagged SPY.

The model that used sentiment from SEC filings earned 15.76% a year after costs, the best of the four. So why didn’t H2 pass? I’d written the test around how well the model ranked stocks. Adding sentiment helped on average, but the improvement fell short of the threshold I’d set. The ensemble also fell short against OLS-3 on the ranking test for H1.

I finished by rerunning the development backtest in Docker. Some scores differed from the Windows results in the last decimal places. Every stock kept its rank, and the same stocks made the top 20% each month.

I’m confident I can reproduce this backtest. I’m less sure the random forest would still beat OLS-3 over a different stretch of years.
