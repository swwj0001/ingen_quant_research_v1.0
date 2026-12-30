# How to reproduce the study

There are two ways to check the results. The first uses the monthly figures in the repository. The second repeats the development backtest in Docker. Only the second needs the private input snapshot.

## Check the reported comparisons

From the repository root, run the following command with Python 3.11.

```sh
python scripts/reproduce_headlines.py
```

The [script](../scripts/reproduce_headlines.py) reads [monthly_comparisons.csv](results/monthly_comparisons.csv). Each row gives the month, the sample period and four values calculated from saved Week 7 results. The file contains no stock prices, company identifiers or filing text.

| Column | Calculation for one month |
| --- | --- |
| `h1_ic_diff` | Ensemble Rank IC minus OLS-3 Rank IC |
| `h2_ic_diff` | Random forest Rank IC with six sentiment changes minus Rank IC without them |
| `rf_active` | Random forest portfolio return after costs minus the SPY return |
| `ols3_active` | OLS-3 portfolio return after costs minus the SPY return |

The reference file is [hypotheses_comparison.csv](results/hypotheses_comparison.csv) from the final Week 7 report tables. The label `final` refers to the holdout. The script computes each test before comparing it with the reference. A missing month, a repeated month or a difference larger than `1e-10` stops the check.

For H1 and H2, I averaged the monthly differences and used a Newey–West t statistic with six lags, Bartlett weights and the small-sample correction. For H3, I calculated each annualized information ratio as the mean monthly active return divided by its sample standard deviation, times the square root of 12. I then subtracted the OLS-3 ratio from the random forest ratio. The paired t statistic in the H3 row describes the monthly return difference. It did not determine the H3 decision.

| Period | Months | H1 mean difference | H2 mean difference | RF information ratio | OLS-3 information ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 95 | +0.016883 | −0.004687 | −0.032954 | −0.243452 |
| Holdout | 33 | +0.010698 | +0.011978 | −0.897741 | −1.755775 |

If you have the two original output folders, you can also check all four values for every month. For each folder, the command reads only `rank_ic.csv` and `returns.csv` in those folders.

```sh
python scripts/reproduce_headlines.py --tables data/week7/development data/week7/final
```

The first line should confirm that all 128 months match. The last line should confirm that all six comparisons match. Neither command downloads data, fits models or opens the holdout.

## Repeat the development backtest in Docker

I froze the code and settings at [pre-holdout-v0.9](https://github.com/swwj0001/ingen_quant_research_v1.0/tree/pre-holdout-v0.9). The [w07 tag](https://github.com/swwj0001/ingen_quant_research_v1.0/tree/w07) adds the final reports. The Week 8 check script belongs to the later checkout.

Use Git and Docker Desktop in Linux container mode. The commands below use Windows Command Prompt. Start in the checkout that contains this guide. Leave that checkout in place so you can return to it for the last step.

1. Set the paths. Point `INPUTS` at an existing private snapshot and choose new directories for the checkout and output.

   ```cmd
   set "REPORT_REPO=%CD%"
   set "INPUTS=%CD%\data\week7\replay_inputs"
   set "FROZEN=%CD%\..\ingen_frozen_replay"
   set "OUT=%CD%\..\ingen_replay_output"
   dir "%INPUTS%\manifest.json"
   dir "%INPUTS%\data\week7\final\*.csv"
   ```

   You should see a manifest and four saved final tables named `hypotheses.csv`, `rank_ic.csv`, `returns.csv` and `robustness.csv`. The snapshot is stored separately from Git. If it is unavailable, the public comparison check above still works.

2. Get the exact code used before the final evaluation.

   ```cmd
   git clone --branch pre-holdout-v0.9 --single-branch https://github.com/swwj0001/ingen_quant_research_v1.0.git "%FROZEN%"
   cd /d "%FROZEN%"
   git rev-parse HEAD
   git status --short
   ```

   The commit should be `ffc9a26318c890dc1199a5e8d1461df225ea47b1`. Git may report a detached HEAD because the checkout uses a tag. The status command should print no changed files.

3. Build the image while online.

   ```cmd
   docker build -t ingen-week7 .
   ```

   Docker should create the image `ingen-week7` with Python 3.11.18, uv and GNU Make.

4. Run the backtest with the input folder mounted read-only and networking disabled. Use an empty output folder.

   ```cmd
   mkdir "%OUT%"
   docker run --rm --network none -e UV_OFFLINE=1 -v "%INPUTS%:/inputs:ro" -v "%OUT%:/research/data/week7" ingen-week7 make reproduce
   echo %ERRORLEVEL%
   dir /b "%OUT%\reproduced"
   ```

   A successful run returns 0. The container checks the input files against the manifest, rebuilds the development features, refits the models and runs the backtests. It uses the four saved final tables to redraw the holdout charts. It does not repeat the final evaluation.

5. Check the output from the Week 8 checkout. The folder below is the one from my recorded run. Use the folder printed in step 4 if your snapshot has another identifier.

   ```cmd
   cd /d "%REPORT_REPO%"
   set "RESULT=%OUT%\reproduced\e0fe44adb1b4"
   type "%RESULT%\complete.json"
   python scripts\reproduce_headlines.py --tables "%RESULT%" "%RESULT%\published_final"
   ```

   The development charts are `growth.png`, `rank_ic.png` and `robustness.png`. The corresponding holdout charts are under `published_final`. The monthly check should pass for both folders. If it fails, check the commit, input manifest and chosen output directory before using the numbers.

My Week 7 Docker run took 5,521 seconds on Linux under WSL 2 with 12 logical CPUs. This excludes the image build and the final chart export. Across 44,258 stock-months, the Windows and Docker scores agreed within an absolute tolerance of `1e-12`. The rankings and the stocks in the top fifth matched each month. The [original run notes](W07_Reproduction.md) give the machine details.

## Check the final evaluation record

The tag and MLflow record identify the one evaluation of January 2024 through September 2026. All times below are UTC on December 19, 2026.

| Item | Recorded value |
| --- | --- |
| Configuration frozen | 03:50:41 |
| Holdout opened | 03:53:12 |
| Evaluation finished | 12:38:37 |
| MLflow run ID | `fb2b8a05f5694cac9e3c23a3070c08df` |
| Random forest | 200 trees, maximum depth 5, minimum 43 observations per leaf |
| Final ensemble | Elastic Net, random forest and Ridge |
| Cost assumption | 10 basis points per purchase or sale |
| Trial count for the deflated Sharpe ratio | 1,528, including two initial benchmarks |

The ledger contains 1,526 development trials. The count used for the deflated Sharpe ratio includes two earlier benchmarks. The table shows annualized returns before and after costs. DSR is the probability reported by the deflated Sharpe calculation.

| Period | Portfolio | Gross return | Net return | Sharpe | DSR |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | OLS-3 | 11.01% | 10.52% | 0.522 | 0.885 |
| Development | Random forest | 11.55% | 10.39% | 0.465 | 0.840 |
| Holdout | OLS-3 | 6.13% | 5.64% | 0.149 | 0.544 |
| Holdout | Random forest | 13.71% | 12.39% | 0.639 | 0.829 |
| Holdout | Random forest with sentiment | 17.65% | 15.76% | 0.881 | 0.912 |
| Holdout | Ensemble | 12.74% | 11.76% | 0.602 | 0.809 |

I estimated the probability of backtest overfitting at 66.27% using 16 development strategies. I used the last 90 months to form ten equal blocks and evaluated all 252 ways to choose five blocks. This estimate concerns the set of strategies I tried during development.

The return and Sharpe figures come from the Week 7 robustness tables. The public script checks the three hypotheses. It does not recalculate the full robustness study.

## Rebuild the input data

Use a separate checkout for new downloads. This process writes local data and may regenerate reports. Providers can revise historical observations, so a new download may differ from the snapshot used in the study.

1. Install the dependencies with `uv sync --locked`. Copy `.env.example` to a new `.env` and enter a FRED key and a descriptive SEC user agent with a contact email. Keep this file local.

2. Run `uv run --locked python -m ingen_qr.pipeline`. The loaders fetch historical constituents, market data, financial statements, macro series and factor returns. They write Parquet files and DuckDB views to `data/`. The database is `data/ingen_qr.duckdb`. See the [pipeline notes](PIPELINE.md) for the source rules. The optional `--smoke` flag replaces processed panels with a small test sample. Use a separate directory for that check.

3. Run the Week 2 commands below against the full database. The first sets up local exclusions. The second builds the features, labels and benchmark results under `data/week2/` and records the run in MLflow.

   ```sh
   uv run --locked python scripts/prepare_week2.py
   uv run --locked python scripts/run_week2.py
   ```

4. Check the [feature dictionary](W02_Feature_Dictionary.md), the [data quality report](W02_Data_Quality_Report.md) and [benchmark results](W02_Benchmark_Report.md). Each forecast uses information available at the cutoff. I removed overlapping labels, kept one full month between training and validation and used only completed returns for fitting. I treated filing text as available at the next trading session after acceptance. For the 21-day target, I used the three-month Treasury bill rate known at the forecast date and the actual days in the return period.

The original Week 3 training code checks the saved Week 2 MLflow run and split. A new download and a new tracking database will have different identifiers. The table below lists the original stages for readers who have those inputs. Use the Docker procedure to repeat the development study from the saved snapshot.

| Stage | Entry point and inputs |
| --- | --- |
| Model comparison | `scripts/run_week3.py` uses the stored Week 2 benchmark. `scripts/evaluate_week3.py` takes the resulting run directory. |
| Filing sentiment | `scripts/run_week4_text.py` runs `baseline`, `pilot`, `full` and `incremental` in that order. The text models use the `week4-text` dependency group. The dictionary belongs at `data/reference/Loughran-McDonald_MasterDictionary.csv`. |
| Thematic study | `scripts/run_week4_thematic.py` runs `prepare`, `diagnose` and `apply` with the verified model cache. |
| Portfolio tests | `scripts/run_week5.py` builds the first backtest. `scripts/refit_w05_h3.py` prepares the share-count correction for `scripts/run_week5.py --share-fix`. |
| Explanations and risk | `scripts/run_week6.py` uses the corrected portfolio results. The [methods](W06_Methods.md) describe the analysis. |
| Final comparisons | `make reproduce` invokes `scripts/run_week7.py reproduce` in the frozen checkout. It reads the saved inputs and leaves the original results in place. |

For research only. This material does not constitute investment advice.
