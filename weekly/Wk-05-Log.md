\# Week 5 Log



In my first backtest, all six versions had the same problem. In 13 months, the optimizer could not find new holdings that met the portfolio rules, so it kept the old holdings. Since the same months showed up in all six versions, I looked at the benchmark weights they shared. One number stood out. In March 2020, a single stock, EIX, made up 99.92% of the benchmark used to set the stock and industry limits.



I could have loosened the portfolio limits or capped the largest benchmark weights. A looser limit would have let the portfolios take more risk. A cap would have reduced the weight of EIX, but the incorrect share count would still have affected the data used to rank stocks. I checked the original SEC filings and corrected the share counts I could verify. After the correction, the weight of EIX in March 2020 fell from 99.92% to 0.12%.



To see how much this change mattered, I kept the original stock predictions and portfolio rules and ran the backtest again with the corrected market values. The number of months in which the optimizer had to keep the old holdings fell from 13 to zero in each of the six versions. I then used the corrected data to train the models again for the core stocks and ran the full 95-month backtest. All six versions found a target portfolio each month using the original limits.



The repeated failures across all six versions helped me figure out where to look. The portfolios had different rules and inputs, but they were failing in the same months. Checking the largest benchmark weights gave me a way to trace the problem to a specific stock and a specific piece of data. Next time I build a market-cap-weighted benchmark, I will check the largest weights by month before running the portfolios. If one looks unusually large, I will check the stock price and share count that went into it.
