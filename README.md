# Machine learning for S&P 500 stock selection

[![Code checks](https://github.com/swwj0001/ingen_quant_research_v1.0/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/swwj0001/ingen_quant_research_v1.0/actions/workflows/ci.yml)

I wanted to know whether machine learning could rank stocks better than a simple linear model and help a portfolio earn more after costs. Each month, I ranked the companies in the S&P 500 at the time. The target was each stock's return over the next 21 trading days minus the Treasury bill return for the same period.

The random forest portfolio earned 12.39% a year after costs in the holdout. The three-variable linear model (OLS-3) earned 5.64%. Both trailed SPY. For the next paper trading test, I would use the random forest to select stocks and keep OLS-3 as the benchmark model. I would wait for more evidence before trading with real money.

The [working paper](docs/W08_Working_Paper.pdf) reports the validation and holdout results. The [capstone deck](docs/W08_Capstone_Deck.pdf) summarizes the findings in ten slides. The [paper notes](docs/paper/README.md) explain how to check the results and export the ten tables and seven figures.

## Results

I used 2010–2014 for the first training window and 2015 for the first round of tuning. The development results cover 95 monthly forecasts from January 2016 through November 2023. December 2023 drops out because the 21-day return ends in 2024. I then evaluated the frozen setup once over 33 months from January 2024 through September 2026.

| Test | Development | Holdout | Decision in both periods |
| --- | ---: | ---: | --- |
| H1. Ensemble minus OLS-3, mean Rank IC | +0.016883 (t = 0.92) | +0.010698 (t = 0.34) | Not supported |
| H2. Random forest with filing sentiment minus the same model without it, mean Rank IC | −0.004687 (t = −0.53) | +0.011978 (t = 1.20) | Not supported |
| H3. Random forest minus OLS-3, annualized information ratio after costs | +0.210498 | +0.858034 | Supported under the specified rule |

OLS-3 uses company size, book-to-market and momentum. Rank IC measures how closely the predicted stock ranking matches the ranking of realized returns. H1 and H2 required a positive average improvement and a paired Newey–West t statistic above 2. Adding sentiment produced the highest holdout return of the four portfolios, 15.76% a year after costs. H2 tested the stock ranking, so that return alone could not settle the question.

For H3, I bought the top 20% of stocks in each ranking, weighted them equally and rebalanced monthly. I charged 10 basis points on each purchase and sale. I measured each portfolio's information ratio against SPY. The random forest had a higher ratio in the holdout (−0.898 versus −1.756). That was the rule I set for H3. It does not establish statistical significance.

I counted 1,526 development trials and two initial benchmarks for the multiple-testing adjustment. The [holdout report](docs/W07_Holdout_Report.docx) gives the final comparisons. The [robustness report](docs/W07_Robustness_Report.docx) shows how the results changed with trading costs, start dates and model settings.

## Reproduce the main results

This check uses Python's standard library and [monthly results](docs/results/monthly_comparisons.csv) saved from the study. You can run it offline without an API key. It recalculates the statistics from the monthly observations and compares them with the [Week 7 results](docs/results/hypotheses_comparison.csv).

1. Clone the repository and enter its root directory. If you already have this revision, start at step 2.

   ```sh
   git clone https://github.com/swwj0001/ingen_quant_research_v1.0.git
   cd ingen_quant_research_v1.0
   ```

   You should see `README.md`, `scripts/` and `docs/` in this directory.

2. Check the Python version. I used Python 3.11.18.

   ```sh
   python --version
   ```

   The result check runs with Python 3.11 or later. The full project uses the Python version in [`.python-version`](.python-version).

3. Recalculate the three tests for both periods.

   ```sh
   python scripts/reproduce_headlines.py
   ```

   The output should show 95 development months, 33 holdout months and a holdout IR difference of `+0.858034`. The final line should read `PASS: all six comparisons match the Week 7 results.`

For the model fits and backtests, see [How to reproduce the study](docs/W08_Reproduction.md). That procedure uses Docker and a separate input snapshot. It refits the development models and redraws the holdout charts from previously saved results. The holdout stays closed.

## How the code fits together

```mermaid
flowchart TD
    A["Prices, index membership and macro data"] --> C["Monthly stock features"]
    B["SEC filings"] --> C
    B --> D["Changes in filing sentiment"]
    C --> E["Walk-forward model fits"]
    D --> E
    E --> F["Monthly stock rankings"]
    F --> G["Rank IC and paired tests"]
    F --> H["Portfolios and trading costs"]
    H --> I["Returns, risk and factor attribution"]
    G --> J["Research reports"]
    I --> J
```

The [source code](src/ingen_qr/) follows these steps. The [evaluation code](src/ingen_qr/evaluation/) removes overlapping labels and leaves a one-month gap before validation. The [backtest](src/ingen_qr/backtest/) records trades and costs. The [Week 7 code](src/ingen_qr/week7/) runs the final comparisons.

## Data and settings

This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of St. Louis.

I used historical membership from [fja05680/sp500](https://github.com/fja05680/sp500), prices and volume from Yahoo Finance through yfinance, company filings from SEC EDGAR, and macro data from FRED and ALFRED. I used the Kenneth French factors to explain portfolio returns. The text analysis uses the Loughran–McDonald dictionary, FinBERT and sentence embeddings.

Before downloading anything, check the [data sources and terms](DATA.md) and [source credits](NOTICE). If you have permission to use the data, follow the [data build instructions](docs/W08_Reproduction.md#rebuild-the-input-data) in a separate checkout. The repository excludes local credentials, raw downloads, model caches and the MLflow database.

| Settings | What they control |
| --- | --- |
| [Pipeline](configs/pipeline.yaml) and [Week 2](configs/week2.yaml) | Study dates, data series, database path, feature eligibility and label dates |
| [Week 3 models](configs/week3.yaml) and [evaluation](configs/week3_evaluation.yaml) | Model families, tuning budget, random seed and evaluation settings |
| [Text](configs/week4_text.yaml) and [thematic stocks](configs/week4_thematic.yaml) | Filing dates, model versions, sentiment inputs and thematic coverage |
| [Week 5](configs/week5.yaml) | Trading costs and the conservative, balanced and thematic growth portfolios |
| [Week 6](configs/week6.yaml) | Feature explanations, market states, stress tests and liquidity assumptions |
| [Week 7](configs/week7.yaml) and [issuer exclusions](configs/week7_issuers.csv) | Test rules, cost and start-date checks, company matches, holdout dates and monitoring thresholds |

## Run the checks and dashboard

Install [uv](https://docs.astral.sh/uv/) for the full project. From the repository root, run the following commands.

```sh
uv sync --locked
uv run --locked python scripts/check.py
uv run --locked streamlit run scripts/week6_dashboard.py
```

The second command runs Ruff, Black, mypy and pytest. The dashboard opens in a browser and uses the [Week 6 tables](docs/week6/dashboard/). These cover development only. Use the Week 7 reports for the final test. Press Ctrl+C to stop the dashboard.

## Secret scan

Before my first Week 8 commit, I ran Gitleaks 8.30.1 with `HEAD` at `9346befa5e5f`. The scan covered 22 local commits, commit and tag messages, and 224 files in my working tree, including 13 untracked files. Gitleaks reported no findings.

## Limits and next steps

- The start date mattered. When I moved the start of the development backtest from January 2016 to January 2018, the random forest's IR advantage changed from +0.21 to −0.13 at the same cost.
- Some delisted companies lacked price histories or reliable identifiers. I excluded ambiguous matches. The [data quality report](docs/W02_Data_Quality_Report.md) and [decision records](docs/adr/README.md) explain the coverage and timing assumptions.
- The holdout covers only 33 months. In September 2026, the model triggered alerts for ranking performance, changes in the input data and turnover. I would check these monthly in a paper portfolio and compare both models with SPY on new observations.

The original [study design](docs/W01_Research_Design.pdf), [model comparison](docs/W03_Model_Comparison_Report.docx), [text analysis](docs/W04_Text_Signal_Report.docx), [portfolio results](docs/W05_Portfolio_Report.docx), [risk report](docs/W06_Risk_Report.docx) and [model card](docs/W07_Model_Card.md) document the work. I recorded the main decisions in the [weekly logs](weekly/).

The original project code uses the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and tests.

For research only. This project does not provide investment advice.
