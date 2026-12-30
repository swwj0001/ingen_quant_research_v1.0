# Tables and figures for the working paper

The [working paper](../W08_Working_Paper.pdf) and [capstone deck](../W08_Capstone_Deck.pdf) are the final exports. The commands below leave both PDFs in place. They use results already saved from the study, so they need no API keys, model training or new holdout run. Run them at the repository root.

## Check the results

```sh
python scripts/build_week8_paper.py --check
```

This takes Python 3.11 and the standard library. The script recalculates the six hypothesis comparisons using 95 validation months and 33 holdout months. It checks compounded returns, information ratios, sample counts, ensemble selections and 252 cross-validation splits before assembling the tables in memory. This check covers the supporting numbers. It does not read the text or layout of the PDFs.

## Export the exhibits

```sh
uv run --locked python scripts/build_week8_paper.py
```

Open `data/week8/paper/` for ten CSV tables and seven PNG figures. The numbers in the filenames follow the paper. Rerunning the command replaces only these 17 outputs. Git ignores this folder. The script preserves the text, typesetting and figures embedded in both final PDFs.

| Paper exhibit | Source and calculation |
| --- | --- |
| Tables 1, 4 and 6 | Descriptions of the sources, model families and portfolio rules in the [data notes](../../DATA.md), [model settings](../../configs/week3.yaml) and [portfolio settings](../../configs/week5.yaml). |
| Tables 2 and 5, Figure 1 | Monthly fold dates and counts in [estimates.json](estimates.json). The two periods contain 40,835 and 16,043 stock-months. |
| Table 3 | The [feature report](../W02_Data_Quality_Report.md) and Week 3 input count give 68 inputs. Three measures of change in each of two [filing groups](../../src/ingen_qr/week4/text_features.py) add six signals and six missing indicators. |
| Figure 2 | The original [Week 2 coverage heatmap](../figures/W02_Feature_Coverage.png) produced by the [Week 2 reporting code](../../src/ingen_qr/evaluation/reporting.py). The public export reuses this file. See below to redraw it locally. |
| Figure 3 | [Monthly ensemble members](ensemble_members.csv) come from the date and members columns of the Week 7 development folds. Each month contributes three selections. |
| Figure 4 | The [plotting code](../../scripts/week8_figures.py) illustrates the first four forecasts using 21-session return end dates and the [one-month embargo](../../src/ingen_qr/evaluation/splitters.py). |
| Tables 7 and 8, Figures 5 and 6 | The [saved estimates](estimates.json) supply model summaries and monthly portfolio returns. The script recovers SPY from each portfolio and its [active returns](../results/monthly_comparisons.csv), checks that they agree, then compounds from $1. |
| Table 9 and Figure 7 | The Week 7 robustness results include separate backtests for each trading cost, rebalancing frequency and start date. The gap is the random forest information ratio less the OLS-3 ratio. |
| Table 10 | The two Week 7 robustness tables provide the annualized Sharpe ratios and the deflated Sharpe ratios for 1,528 trials. |

## Optional checks with local files

With the two original Week 7 folders, compare the saved extracts and monthly comparisons against their source tables.

```sh
python scripts/build_week8_paper.py --check --tables data/week7/development data/week7/final
```

To redraw Figure 2, supply the monthly quality table from the [Week 2 data build](../W08_Reproduction.md#rebuild-the-input-data). This file stays local. The chart uses coverage before imputation for 43 features over 168 months.

```sh
uv run --locked python scripts/build_week8_paper.py --coverage data/week2/reports/feature_quality.csv
```

The [reproduction guide](../W08_Reproduction.md) also covers the separate Docker replay. The development run was `a93ed7109ca9499c8430fee33fdaed10`. The final solver check was `f3ff2b58118340e98dbaa1c82bf8c5a3`. The holdout run was `fb2b8a05f5694cac9e3c23a3070c08df` on `pre-holdout-v0.9`.
