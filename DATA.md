# Data sources and terms

I used public sources to study monthly stock selection from 2010 through September 2026. The [pipeline settings](configs/pipeline.yaml) list the series and study dates. Some downloads start in 2008 so the first forecasts have enough price history.

## What is in Git

I did not commit the raw files downloaded from the providers. I kept the price files, filings, factor returns, macroeconomic series, dictionary and replay inputs under `data/`. The model caches, local credentials and MLflow runs also stay outside Git.

The [monthly comparisons](docs/results/monthly_comparisons.csv) contain two differences in ranking accuracy and two portfolio returns relative to SPY after costs. The [results table](docs/results/hypotheses_comparison.csv) gives the six comparisons from Week 7. You can check those numbers without downloading any data.

The [Week 6 dashboard](docs/week6/dashboard/) uses research tables. They include portfolio and benchmark returns, examples of individual stock predictions and monthly market conditions. The market conditions use the VIX level, two yield spreads and the recent SPY return. The sources below also apply to those figures.

## Stocks and filings

| Source | What I used | Terms |
| --- | --- | --- |
| [Historical S&P 500 membership](https://github.com/fja05680/sp500) | I used the constituents on each date. The [loader](src/ingen_qr/data/universe.py) checks the file against a fixed revision and checksum. The last membership date was September 7, 2026. | Farrell J. Aultman publishes the repository under the [MIT License](https://github.com/fja05680/sp500/blob/master/LICENSE). Check any separate rights in the underlying index data before reuse. |
| [Yahoo Finance](https://finance.yahoo.com/) | Daily stock and SPY prices, volume, dividends and splits, retrieved through [yfinance](https://github.com/ranaroussi/yfinance). | The yfinance code uses Apache 2.0. Yahoo sets the terms for its data. Its [terms](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html) require prior express permission for automated collection. Check your access before running the downloader. |
| [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) | Ticker and CIK matches, SIC codes, XBRL Company Facts, submissions and the text of 10-K, 10-Q and 8-K filings. | The SEC explains [reuse of public filings](https://www.sec.gov/about/webmaster-frequently-asked-questions) and [fair access](https://www.sec.gov/about/developer-resources). Identify the client and give a contact email. The text downloader limits all four workers together to eight requests per second, below the SEC limit of ten. |
| [exchange_calendars](https://github.com/gerrymanoim/exchange_calendars) | New York Stock Exchange sessions (XNYS) for forecast dates, filing availability and trading dates. | Apache License 2.0. |

I treated filing text as available in the next trading session after acceptance. When a financial fact had only a filing date, I used the next session as an estimate. A current ticker or industry code can be a poor match for an earlier company. The [ticker review](docs/W02_Ticker_Rename_Review.csv) records proposed matches. The [thematic list](configs/week4_thematic_universe.csv) and [issuer exclusions](configs/week7_issuers.csv) record study decisions.

## Rates and volatility

I retrieved observations and their vintage dates from FRED and ALFRED at the Federal Reserve Bank of St. Louis. The [API terms](https://fred.stlouisfed.org/docs/api/terms_of_use.html) and [data terms](https://fred.stlouisfed.org/legal/) apply. Each series page gives its own credit and reuse conditions.

| Series retrieved through FRED | Source and citation terms | Use |
| --- | --- | --- |
| [DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) and [DGS10](https://fred.stlouisfed.org/series/DGS10) | Board of Governors of the Federal Reserve System (US). Public domain, citation requested. | Three-month and ten-year Treasury yields. I used the three-month rate for the excess return target. |
| [DBAA](https://fred.stlouisfed.org/series/DBAA) | Moody’s and its licensors. Copyrighted, citation required. | Baa corporate bond yield. |
| [VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) | Chicago Board Options Exchange, Inc. Copyrighted, citation required. | Closing level of the CBOE Volatility Index. |
| [T10Y3M](https://fred.stlouisfed.org/series/T10Y3M) and [BAA10Y](https://fred.stlouisfed.org/series/BAA10Y) | Federal Reserve Bank of St. Louis. BAA10Y also uses Moody’s data. Copyrighted, citation required. | The pipeline downloads both series. I calculated the two spreads from the underlying yields for the models. |

I matched the dates before subtracting the three-month yield from the ten-year yield and the ten-year yield from the Baa yield. I took the first available value in the archive for each date and assumed it was known by the next NYSE open. The [timing note](docs/adr/W02-01-market-series-availability.md) explains the limits of that assumption.

## Factors and industries

I used the daily US five factors (2×3), the accompanying risk-free rate and daily momentum from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). I used these series to explain portfolio returns after the backtest. Eugene F. Fama and Kenneth R. French permit academic-style analysis and publication of summary statistics and figures. They prohibit redistribution of the data, including in software.

The [industry mapping](configs/week3_ff12_sic.csv) uses SIC ranges from the [12 industry definitions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_12_ind_port.html). It contains classification rules. The daily factor files stay local.

## Filing text

The [text settings](configs/week4_text.yaml) give the model revisions and the dictionary path. I downloaded the following inputs separately.

- [Loughran–McDonald Master Dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/). I counted financial sentiment words in the filings. Tim Loughran and Bill McDonald allow free academic research use. Contact them for a commercial license.
- [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert). I used the model to score sentences. The weights use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Use them for noncommercial purposes, give credit and share any adaptations you distribute under the same license.
- [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). I used the model to turn sentences into numeric vectors. The model card lists the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Reproducing the study

The [source credits](NOTICE) identify the models and datasets. The [MIT License](LICENSE) covers the original project code. Each provider sets its own rules for use and redistribution.

Run `python scripts/reproduce_headlines.py` to check the published comparisons offline. For a new data build, first check that you can use each source for your purpose. Then follow the [reproduction instructions](docs/W08_Reproduction.md#rebuild-the-input-data) in a separate checkout. A later download may include corrections to historical observations.

For research only. This project does not provide investment advice.
