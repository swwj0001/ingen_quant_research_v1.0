While I was putting the slides together this week, I kept thinking about a question I might get during the presentation. If the random forest with filing sentiment earned 15.76% a year after costs, why would I pick the version that earned 12.39%?

I went back to the validation table and tried the simplest rule I could think of. If I had picked whichever of the four portfolios earned the most after costs, which one would I have chosen before January 2024?

I would have picked the ensemble. It earned 11.66% a year during validation. The two random forests were close to each other. The one with sentiment earned 10.54%, compared with 10.39% for the one without it. That gap of 0.15 percentage points grew to 3.37 points in the holdout. I could see why the text model looked so appealing once I had both tables in front of me.

The problem was that I'd already seen all 33 months of holdout results. If I used those months to pick the model, I'd need new data to find out how well that choice worked. I also went back to what I'd written down for H2. I wanted to know whether adding sentiment improved the ranking of all eligible stocks. The improvement in the holdout fell short of the cutoff I'd set. The portfolio, though, only held the top 20% each month. Those stocks could do well even if the model did a poor job of ranking the rest.

I decided to limit my recommendation to the two models I compared in H3. For paper trading, I'd choose the random forest without sentiment over OLS-3. It had a higher information ratio against SPY in both periods. I'd still keep SPY on the same chart. It earned 20.45% a year in the holdout, well ahead of either portfolio.

I'd like to give the text model another test. This time I'd write down the question before the first trade. If I use the same portfolio rules and trading costs for both forests, does adding sentiment help me pick a better top 20%? I'd save both lists each month and look at the stocks that made it onto only one of them. Those are the picks I'd want to understand.
