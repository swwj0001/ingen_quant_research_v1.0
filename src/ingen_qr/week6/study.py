from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from time import perf_counter

import pandas as pd

from ingen_qr.backtest.market import read_development
from ingen_qr.week4 import baseline
from ingen_qr.week4.common import atomic_path, config
from ingen_qr.week6 import inputs, regimes, risk
from ingen_qr.week6.explain import aggregate


def market_tables(macro, predictions, ic, week5, settings):
    root = inputs.W5
    monthly = read_development(root / "returns_monthly.parquet")
    daily = read_development(root / "returns_daily.parquet")
    reports = root / "reports"
    costs = pd.read_csv(reports / "turnover_costs.csv", parse_dates=["date"])
    results = risk.ledgers(monthly, daily, costs, settings["risk"])
    results["reconciliation"] = risk.check_performance(
        results["performance"], pd.read_csv(reports / "performance_summary.csv")
    )
    columns = [
        "date",
        "ticker",
        "available_at",
        "adjusted_close",
        "raw_close",
        "volume",
        "split_ratio",
    ]
    prices = pd.concat(
        [read_development(p, columns=columns) for p in inputs.PRICES], ignore_index=True
    ).drop_duplicates(["date", "ticker"])
    weights = read_development(
        root / "weights.parquet",
        columns=["date", "portfolio", "view", "ticker", "actual"],
    )
    weights = weights.loc[
        weights.portfolio.isin(risk.FUNDS) & weights.view.isin(risk.VIEWS)
    ]
    dates = pd.DatetimeIndex(sorted(results["monthly"].date.unique()))
    if tuple(dates.to_period("M").astype(str)) != baseline.MONTHS:
        raise ValueError("Expected 95 corrected entry months.")
    for panel in [ic, weights]:
        pd.testing.assert_index_equal(
            dates.as_unit("ns"),
            pd.DatetimeIndex(sorted(panel.date.unique())).as_unit("ns"),
        )
    rules = settings["regime"]
    conditions = regimes.conditions(
        macro, prices.loc[prices.ticker.eq("SPY")], rules["trend_sessions"]
    )
    states = regimes.walk_forward(
        conditions, dates, rules["minimum_history"], settings["seed"]
    )
    results.update(regimes.summarize(states, ic, results["monthly"], rules))
    print("Estimating market exposures and liquidity.", flush=True)
    results.update(
        risk.holdings(weights, prices, predictions, macro, week5, settings["risk"])
    )
    summary = results["performance"].merge(
        results["concentration"], on=["portfolio", "view"], validate="one_to_one"
    )
    results["risk_summary"] = summary
    results["strategy_comparison"] = risk.compare(summary)
    return results


def cached_month(directory, compute):
    names = ["shap", "partial", "importance", "model_audit"]
    if (directory / "complete").exists():
        return {name: pd.read_parquet(directory / f"{name}.parquet") for name in names}
    result = compute()
    for name in names:
        with atomic_path(directory / f"{name}.parquet") as path:
            result[name].to_parquet(path, index=False)
    (directory / "complete").touch()
    return result


def explain_history(data, panels, members, reference, settings, folder, smoke, tracker):
    annual = inputs.annual_options()
    folds = [data.folds[0], data.folds[-1]] if smoke else data.folds
    batches = []
    for i, fold in enumerate(folds, 1):
        start = perf_counter()
        month = fold.test_month
        location = folder / f"{month:%Y-%m}"
        status = "cached" if (location / "complete").exists() else "fit"
        print(f"[{i:02d}/{len(folds)}] {month:%Y-%m} {status}", flush=True)

        def calculate(fold=fold, month=month):
            return inputs.fit_month(
                data, fold, panels, annual, members.loc[month], reference, settings
            )

        result = cached_month(location, calculate)
        if tracker is not None:
            for row in result["model_audit"].itertuples():
                tracker.log_metric(
                    "rank_ic_" + row.model.replace(" ", "_"), row.rank_ic, step=i
                )
        batches.append(result)
        print(f"  {perf_counter()-start:.1f}s", flush=True)
    combined = {
        key: pd.concat([batch[key] for batch in batches], ignore_index=True)
        for key in batches[0]
    }
    combined.update(aggregate(combined["importance"], combined.pop("partial")))
    cases = combined["shap"]
    keys = ["date", "model", "ticker"]
    names = cases.drop_duplicates(keys).sort_values(
        ["date", "model", "prediction", "ticker"]
    )
    g = names.groupby(["date", "model"])
    selected = pd.concat([g.head(1), g.tail(1)]).drop_duplicates()
    combined["cases"] = cases.merge(selected[keys], on=keys, validate="many_to_one")
    return combined


def tracking():
    mlflow = import_module("mlflow")
    mlflow.set_tracking_uri("sqlite:///" + inputs.DATABASE.resolve().as_posix())
    mlflow.set_experiment("ingen_qr_week6")
    return mlflow


def run(smoke=False, check=False):
    files = inputs.preflight()
    settings = config(inputs.CONFIG)
    week5 = config(Path("configs/week5.yaml"))
    print("Verifying the frozen development sample.", flush=True)
    data = baseline.sample()
    predictions = read_development(inputs.W5 / "predictions_full.parquet")
    members, reference, ic = inputs.archived(data, predictions)
    macro = read_development(inputs.W2 / "macro_conditions.parquet")
    print(
        f"{len(data.folds)} folds | {len(files)} inputs | {data.split_sha256[:12]}",
        flush=True,
    )
    if check:
        return
    from ingen_qr.week6.output import publish

    fingerprints, signature = inputs.fingerprints(files)
    output = Path("data/week6_smoke" if smoke else "data/week6")
    folder = Path("data/week6/cache") / signature[:20]
    tracker = None if smoke else tracking()
    session = (
        nullcontext()
        if smoke
        else tracker.start_run(
            run_name=f"Diagnostics {signature[:10]}",
            tags={"run_kind": "diagnostic", "holdout_locked": "true"},
        )
    )
    with session:
        if tracker is not None:
            tracker.log_params(
                {
                    "split_sha256": data.split_sha256,
                    "input_sha256": signature,
                    "seed": settings["seed"],
                    "folds": len(data.folds),
                    "new_trials": 0,
                    "week3_run": inputs.WEEK3_REPORT_RUN,
                    "core": "week5_corrected",
                }
            )
            tracker.log_artifact(str(inputs.CONFIG))
        tables = market_tables(macro, predictions, ic, week5, settings)
        print("Rebuilding corrected and text-augmented matrices.", flush=True)
        panels, tables["timing_audit"] = inputs.matrices(data, macro)
        tables.update(
            explain_history(
                data, panels, members, reference, settings, folder, smoke, tracker
            )
        )
        tables["inputs"] = fingerprints
        tables["run"] = pd.DataFrame(
            [
                {
                    "scope": "Smoke" if smoke else "Development",
                    "input_sha256": signature,
                    "split_sha256": data.split_sha256,
                    "folds": tables["model_audit"].date.nunique(),
                    "seed": settings["seed"],
                    "aum": week5["cost"]["paper_aum"],
                    "new_trials": 0,
                }
            ]
        )
        publish(output, tables, smoke)
        if tracker is not None:
            tracker.log_artifact(str(output / "tables/model_audit.csv"))
            tracker.log_artifact(str(output / "tables/inputs.csv"))
            tracker.log_metric(
                "pooled_rmse", tables["regime_decision"].iloc[0].pooled_rmse
            )
            tracker.log_metric(
                "conditional_rmse", tables["regime_decision"].iloc[0].conditional_rmse
            )
    print(f"Completed: {output}", flush=True)
