"""Reproduce the final paper tables and figures under data/week8/paper/."""

import argparse
import csv
import json
import math
import os
import statistics as st
from collections import Counter
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import reproduce_headlines as checks

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"
PAPER = DOC / "paper"
RESULTS = DOC / "results"
HEATMAP = DOC / "figures" / "W02_Feature_Coverage.png"
OUT = ROOT / "data" / "week8" / "paper"
PERIODS = ["development", "final"]
MODELS = {
    "ols3": "OLS-3",
    "rf": "Random Forest",
    "text": "Random Forest with Text",
    "ensemble": "Ensemble",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(a, b):
    require(
        math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-11),
        f"Mismatch: {a} != {b}",
    )


def extract(dev, final):
    """Reduce archived tables to derived statistics. No stock or provider records."""
    data = {}
    for period, folder in zip(PERIODS, (dev, final), strict=True):
        rows = read(folder / "robustness.csv")
        stats = {
            r["scenario"]: {
                k: float(r[k])
                for k in (
                    "mean_rank_ic",
                    "gross_cagr",
                    "net_cagr",
                    "sharpe",
                    "dsr",
                    "ir",
                    "turnover",
                    "max_drawdown",
                    "annual_hurdle",
                    "months",
                    "trials",
                )
            }
            for r in rows
        }
        folds = [
            [r["date"], int(r["train"]), int(r["test"]), r["latest_label"][:10]]
            for r in read(folder / "folds.csv")
        ]
        returns = read(folder / "returns.csv")
        ret = {}
        for model in MODELS:
            records = [r for r in returns if r["scenario"] == model]
            require(
                [r["date"] for r in records] == [f[0] for f in folds],
                "Monthly date mismatch",
            )
            ret[model] = [float(r["net"]) for r in records]
            for field in ("gross", "net"):
                value = (
                    math.prod(1 + float(r[field]) for r in records)
                    ** (12 / len(records))
                    - 1
                )
                close(value, stats[model][field + "_cagr"])
        data[period] = {"summary": stats, "folds": folds, "after_cost": ret}
    c = read(dev / "cscv.csv")
    m = read(dev / "multiple_testing.csv")[0]
    data["selection"] = {
        "strategies": int(m["strategies"]),
        "months": int(m["used_months"]),
        "logits": [float(r["logit"]) for r in c],
        "pbo": float(m["pbo"]),
        "sd": float(m["monthly_sharpe_sd"]),
    }
    data["earlier_ir"] = [
        float(r["net_ir_difference"])
        for r in read(dev / "h3_history.csv")
        if r["run"] != "archived"
    ]
    data["share_edits"] = {
        r["feature"]: [int(r["changed"]), int(r["tickers"])]
        for r in read(dev / "raw_changes.csv")
        if r["feature"] in ("shares_outstanding", "book_to_market")
    }
    data["sample"] = {}
    for file, fields in [
        ("cik_exclusions", ["original_pool", "mapped_cik", "no_cik_excluded"]),
        ("research_pool_coverage", ["research_pool", "forecast_price_covered"]),
    ]:
        series = read(final / (file + ".csv"))
        for key in fields:
            data["sample"][key] = sum(int(r[key]) for r in series)
    latest = read(final / "monitoring.csv")[-1]
    size = next(
        r
        for r in read(final / "feature_psi.csv")
        if r["date"] == latest["date"] and r["feature"] == "size_x_vix"
    )
    data["last"] = [
        float(latest["rolling_ic"]),
        float(latest["turnover"]),
        float(size["psi"]),
    ]
    return data


def growth(returns):
    out = [1.0]
    for r in returns:
        out.append(out[-1] * (1 + r))
    return out


def calc(data):
    monthly = read(RESULTS / "monthly_comparisons.csv")
    checks.check_months(monthly)
    checks.report(monthly)
    benchmarks = {}
    for period in PERIODS:
        box = data[period]
        stats = box["summary"]
        rows = [x for x in monthly if x["period"] == period]
        dates = [f[0][:7] for f in box["folds"]]
        require(
            dates == [r["month"] for r in rows], "Score and return dates do not match"
        )
        require(all(x["trials"] == 1528 for x in stats.values()), "Trial count")
        close(
            st.mean(float(r["h1_ic_diff"]) for r in rows),
            stats["ensemble"]["mean_rank_ic"] - stats["ols3"]["mean_rank_ic"],
        )
        close(
            st.mean(float(r["h2_ic_diff"]) for r in rows),
            stats["text"]["mean_rank_ic"] - stats["rf"]["mean_rank_ic"],
        )
        for model in MODELS:
            vals = box["after_cost"][model]
            require(len(vals) == len(rows), "Return count")
            close(growth(vals)[-1] ** (12 / len(vals)) - 1, stats[model]["net_cagr"])
        active = {k: [float(r[k + "_active"]) for r in rows] for k in ("rf", "ols3")}
        spy = [
            x - y for x, y in zip(box["after_cost"]["rf"], active["rf"], strict=True)
        ]
        for i, r in enumerate(spy):
            close(r, box["after_cost"]["ols3"][i] - active["ols3"][i])
        for k in MODELS:
            x = [a - b for a, b in zip(box["after_cost"][k], spy, strict=True)]
            close(checks.information_ratio(x), stats[k]["ir"])
        benchmarks[period] = spy
    sel = data["selection"]
    require(
        (len(sel["logits"]), sel["strategies"], sel["months"]) == (252, 16, 90),
        "CSCV dimensions",
    )
    close(sum(x <= 0 for x in sel["logits"]) / len(sel["logits"]), sel["pbo"])
    close(
        sum(x[2] for x in data["final"]["folds"]),
        data["sample"]["forecast_price_covered"],
    )
    return benchmarks


def validate(data, original):
    if original:
        obs = extract(*original)
        require(data == obs, "The paper extracts differ from the archived inputs.")
        for p, f in zip(PERIODS, original, strict=True):
            orig = checks.monthly_rows(f, p)
            local = [
                r for r in read(RESULTS / "monthly_comparisons.csv") if r["period"] == p
            ]
            require(len(orig) == len(local), "Archived months")
            for a, b in zip(orig, local, strict=True):
                require(a["month"] == b["month"], "Month alignment")
                for col in checks.FIELDS:
                    close(a[col], b[col])
        print("PASS: paper inputs agree with both archived Week 7 folders.")


CANDIDATES = {
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
    "lightgbm": "LightGBM",
    "mlp": "MLP",
    "elastic_net": "Elastic Net",
    "ridge": "Ridge",
}


def selection_counts(rows):
    # Each model can be selected at most once in each forecast month.
    expected = {f"{2016 + i // 12}-{1 + i % 12:02d}" for i in range(95)}
    seen = set()
    counts = Counter()
    for row in rows:
        month = row["date"][:7]
        members = row["members"].split("|")
        if month in seen or month not in expected:
            raise ValueError(f"Repeated or unexpected month: {month}")
        if len(members) != 3 or len(set(members)) != 3:
            raise ValueError(f"Expected three different models in {month}")
        if not set(members).issubset(CANDIDATES):
            raise ValueError(f"Unrecognized model in {month}")
        counts.update(members)
        seen.add(month)
    if seen != expected:
        raise ValueError(f"Missing months: {sorted(expected - seen)}")
    order = sorted(CANDIDATES, key=lambda key: (-counts[key], CANDIDATES[key]))
    return {CANDIDATES[key]: counts[key] for key in order}


def feature_counts():
    report = (DOC / "W02_Data_Quality_Report.md").read_text(encoding="utf-8")
    block = report.split("| feature | mean_coverage |", 1)[1].split("\n\n", 1)[0]
    rows = [line.split("|") for line in block.splitlines()[2:] if line.startswith("|")]
    coverage = {row[1].strip(): float(row[2]) for row in rows}
    close(coverage["volatility_21d"], 0.97698)
    close(coverage["gross_margin"], 0.48578)
    interactions = sum("_x_" in feature for feature in coverage)
    firm = len(coverage) - interactions
    config = (ROOT / "configs" / "week3.yaml").read_text(encoding="utf-8")
    columns = int(
        next(
            line.split(":")[1]
            for line in config.splitlines()
            if line.startswith("expected_model_columns:")
        )
    )
    flags = columns - len(coverage)
    require((firm, interactions, flags) == (38, 5, 25), "Feature count mismatch")
    # Three changes for each of the two filing groups in week4/text_features.py.
    changes = len(("lm", "finbert", "embedding")) * len(("periodic", "8k"))
    return [
        ["Feature Category", "Without Text", "With Text"],
        ["Firm characteristics", firm, firm],
        ["Macroeconomic interactions", interactions, interactions],
        ["Financial reporting indicators", flags, flags],
        ["Sentiment changes", 0, changes],
        ["Missing text indicators", 0, changes],
        ["Total", columns, columns + 2 * changes],
    ]


def compose(data):
    """Assemble the ten CSVs in the same order as the submitted paper."""
    tables = {}
    tables[1] = [
        ["Data", "Source", "Application"],
        [
            "Historical S&P 500 constituents",
            "Farrell Aultman's S&P 500 Historical Components dataset",
            "Monthly stock universe construction",
        ],
        [
            "Stock and SPY prices, trading volume, dividends and splits",
            "Yahoo Finance (yfinance)",
            "Feature calculation and portfolio backtesting",
        ],
        [
            "Corporate financial statements",
            "SEC EDGAR (XBRL Company Facts)",
            "Fundamental feature construction",
        ],
        [
            "Annual, quarterly and current reports (10-K, 10-Q and 8-K)",
            "SEC EDGAR",
            "Textual sentiment analysis",
        ],
        [
            "Treasury yields, Baa corporate bond yields and VIX",
            "FRED and ALFRED",
            "Macroeconomic features and excess return calculation",
        ],
        [
            "Fama-French five factors and momentum factor",
            "Kenneth R. French Data Library",
            "Portfolio performance attribution",
        ],
    ]
    periods = []
    for p in PERIODS:
        folds = data[p]["folds"]
        n = [row[2] for row in folds]
        periods.append(
            [
                folds[0][0][:7],
                folds[-1][0][:7],
                len(n),
                sum(n),
                f"{st.mean(n):.2f}",
                min(n),
                max(n),
            ]
        )
    labels = [
        "Start date",
        "End date",
        "Number of months",
        "Stock-month observations",
        "Average number of stocks per month",
        "Minimum number of stocks per month",
        "Maximum number of stocks per month",
    ]
    tables[2] = [
        ["Measure", "Validation Period", "Holdout Period"],
        *zip(labels, *periods, strict=True),
    ]
    tables[3] = feature_counts()
    tables[4] = [
        ["Model Type", "Models"],
        ["Benchmark", "OLS-3"],
        ["Regularized linear models", "Ridge, Elastic Net"],
        ["Tree-based models", "Random Forest, LightGBM, AdaBoost"],
        ["Neural network", "Single-hidden-layer MLP"],
        ["Ensemble model", "Top-3 Ensemble"],
        ["Text-enhanced model", "Random Forest with Text"],
    ]
    tables[5] = [
        [
            "Rebalancing Date",
            "Latest Training Label Date",
            "Training Observations",
            "Stocks Scored",
        ]
    ]
    for p in PERIODS:
        for day, train, scored, latest in (data[p]["folds"][0], data[p]["folds"][-1]):
            require(latest < day, "Label date cannot reach the trade date.")
            tables[5].append([day, latest, train, scored])
    tables[6] = [
        ["Method", "Construction Rule"],
        [
            "Decile Long-Short",
            "Buy the top 10% and short the bottom 10% of ranked stocks",
        ],
        [
            "Top Quintile Equal Weight",
            "Assign equal weights to the top 20% of ranked stocks",
        ],
        [
            "Mean-Variance Optimization",
            "Allocate weights subject to risk, turnover and position limits",
        ],
        [
            "Hierarchical Risk Parity",
            "Allocate weights among the top 20% of stocks based on correlations and risk",
        ],
    ]
    for number, p in enumerate(PERIODS, 7):
        rows = [["Model", "Mean Rank IC", "Gross CAGR", "Net CAGR", "Annualized IR"]]
        for key, name in MODELS.items():
            r = data[p]["summary"][key]
            rows.append(
                [
                    name,
                    f"{r['mean_rank_ic']:.4f}",
                    f"{r['gross_cagr']:.2%}",
                    f"{r['net_cagr']:.2%}",
                    f"{r['ir']:.4f}",
                ]
            )
        tables[number] = rows
    tables[9] = [
        [
            "Rebalancing",
            "Cost per Side",
            "RF Net CAGR",
            "OLS-3 Net CAGR",
            "IR Difference",
        ]
    ]
    for suffix, cost in [
        ("_0bps", 0),
        ("", 10),
        ("_25bps", 25),
        ("_50bps", 50),
        ("_quarterly", 10),
    ]:
        dev = data["development"]["summary"]
        rf, ols = dev["rf" + suffix], dev["ols3" + suffix]
        frequency = "Quarterly" if suffix == "_quarterly" else "Monthly"
        tables[9].append(
            [
                frequency,
                f"{cost/10000:.2%}",
                f"{rf['net_cagr']:.2%}",
                f"{ols['net_cagr']:.2%}",
                f"{rf['ir']-ols['ir']:.4f}",
            ]
        )
    tables[10] = [
        [
            "Model",
            "Validation Sharpe",
            "Validation DSR",
            "Holdout Sharpe",
            "Holdout DSR",
        ]
    ]
    for key, name in MODELS.items():
        row = [name]
        for p in PERIODS:
            r = data[p]["summary"][key]
            row.extend([f"{r['sharpe']:.4f}", f"{r['dsr']:.2%}"])
        tables[10].append(row)
    return tables


def figure_inputs(data, benchmarks, original):
    members = read(PAPER / "ensemble_members.csv")
    if original:
        source = read(original[0] / "folds.csv")
        require(
            members == [{"date": r["date"], "members": r["members"]} for r in source],
            "Model selections differ from development folds.",
        )
    require(
        [m["date"] for m in members] == [r[0] for r in data["development"]["folds"]],
        "Model selections are out of order.",
    )
    models = selection_counts(members)
    require(
        models["Random Forest"] == 61 and models["AdaBoost"] == 58,
        "Model selection counts",
    )
    require(
        HEATMAP.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "Missing Week 2 heatmap"
    )
    counts = []
    curves = []
    for period, end, total in [
        ("development", date(2023, 12, 1), 40835),
        ("final", date(2026, 9, 30), 16043),
    ]:
        box = data[period]
        counts.append([(r[0], r[2]) for r in box["folds"]])
        require(sum(r[2] for r in box["folds"]) == total, "Stock count")
        dates = [date.fromisoformat(r[0]) for r in box["folds"]] + [end]
        curves.append(
            (
                dates,
                {
                    "rf": growth(box["after_cost"]["rf"]),
                    "ols3": growth(box["after_cost"]["ols3"]),
                    "spy": growth(benchmarks[period]),
                },
            )
        )
    gaps = []
    stats = data["development"]["summary"]
    for year in [2016, 2018, 2020, 2022]:
        suffix = "" if year == 2016 else f"_{year}-01"
        rf, ols = stats["rf" + suffix], stats["ols3" + suffix]
        require(
            rf["months"] == ols["months"] == 12 * (2023 - year) + 11,
            "Start date test length",
        )
        gaps.append((year, rf["ir"] - ols["ir"]))
    return {"counts": counts, "models": models, "growth": curves, "gaps": gaps}


def export(tables, inputs, coverage):
    """Write only generated assets under the ignored data directory."""
    from week8_figures import render

    require(
        OUT.resolve() == OUT, "Output directory points outside its expected location."
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        for number, rows in tables.items():
            with (folder / f"table_{number:02}.csv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as file:
                csv.writer(file).writerows(rows)
        render(folder, inputs, HEATMAP, coverage)
        names = [f"table_{i:02}.csv" for i in range(1, 11)] + [
            f"figure_{i:02}.png" for i in range(1, 8)
        ]
        for name in names:
            require((folder / name).stat().st_size > 0, f"Missing {name}")
        for name in names:
            os.replace(folder / name, OUT / name)
    print("PASS: 10 CSV tables and 7 PNG figures in data/week8/paper/.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--tables",
        nargs=2,
        type=Path,
        metavar=("DEVELOPMENT", "FINAL"),
        help="Compare with two saved Week 7 output folders.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check",
        action="store_true",
        help="Check inputs in memory with the standard library.",
    )
    group.add_argument(
        "--coverage",
        type=Path,
        help="Redraw Figure 2 from the Week 2 feature_quality.csv.",
    )
    args = parser.parse_args()
    data = json.loads((PAPER / "estimates.json").read_text(encoding="utf-8"))
    validate(data, args.tables)
    benchmarks = calc(data)
    tables = compose(data)
    inputs = figure_inputs(data, benchmarks, args.tables)
    require(
        [len(tables[i]) - 1 for i in range(1, 11)] == [6, 7, 6, 6, 4, 4, 4, 4, 5, 4],
        "Table dimensions",
    )
    print("PASS: checked 10 tables and both monthly return histories.")
    if not args.check:
        export(tables, inputs, args.coverage)


if __name__ == "__main__":
    main()
