"""Recompute the development H3 comparison using verified share corrections."""

from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ingen_qr.backtest.market import Market, guard_dates, read_development
from ingen_qr.features.panel import FIRM_FEATURES
from ingen_qr.features.preprocessing import preprocess_panel
from ingen_qr.models.linear import ols_predict
from ingen_qr.week4 import baseline
from ingen_qr.week4.common import KEYS, config, require_baseline
from ingen_qr.week5 import SCENARIOS, Study, months
from ingen_qr.week5_inputs import (
    BASELINE,
    Inputs,
    full_matrix,
    ols_months,
    predict_frame,
)
from ingen_qr.week5_reports import h3_table
from ingen_qr.week5_shares import rebuild_caps

CAP_RATIOS = [
    "book_to_market",
    "earnings_yield",
    "sales_to_price",
    "cashflow_yield",
    "free_cashflow_yield",
]
WEEK2 = Path("data/week2")
ORIGINAL = Path("data/week5")
OUTPUT = Path("data/week5_h3_share_fix")


def in_sample(processed, sample):
    return sample.meta[KEYS].merge(
        processed, on=KEYS, how="left", validate="one_to_one"
    )[sample.matrix.columns]


def correct_features(core, prices, market, database, first_use, last_use):
    changes = rebuild_caps(core, prices, market, database, first_use, last_use)
    cap = changes.set_index(KEYS)
    scales = cap["old_market_cap"] / cap["new_market_cap"]
    row_keys = pd.MultiIndex.from_frame(core[KEYS])
    scale_by_row = scales.reindex(row_keys, fill_value=1.0).to_numpy()
    core[CAP_RATIOS] = core[CAP_RATIOS].mul(scale_by_row, axis="index")
    return changes


def checkpoint_directory(training, targets, forecast, folds, signature):
    digest = sha256(Path(__file__).read_bytes())
    digest.update(signature.encode())
    for table in (training, targets, forecast):
        digest.update(pd.util.hash_pandas_object(table).to_numpy().tobytes())
    for fold in folds:
        digest.update(np.asarray(fold.refit, dtype=np.int64).tobytes())
    return OUTPUT / "checkpoints" / digest.hexdigest()[:16]


def new_forecasts(sample, folds, entries, training, score_matrix, signature):
    joblib = import_module("joblib")
    targets = sample.meta["label_excess_return"]
    cache = checkpoint_directory(
        training,
        sample.meta[KEYS].assign(target=targets),
        score_matrix,
        folds,
        signature,
    )
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Forecast checkpoints: {cache}", flush=True)
    parts = []
    for i, (date, fold) in enumerate(zip(entries, folds, strict=True), 1):
        path = cache / f"{date:%Y-%m}.parquet"
        if path.is_file():
            print(f"[{i}/{len(folds)}] {date:%Y-%m} resumed", flush=True)
            parts.append(read_development(path))
            continue
        started = perf_counter()
        train = sample.meta.iloc[fold.refit]
        matrix = training.iloc[fold.refit]
        label = targets.iloc[fold.refit]
        scores = score_matrix.loc[score_matrix.index.get_level_values("date") == date]
        rf = joblib.load(BASELINE / signature / path.with_suffix(".joblib").name)
        rf.fit(matrix, label, train)
        rf_scores = predict_frame(rf, scores)
        ols_scores = rf_scores[KEYS].assign(
            prediction=ols_predict(matrix, label, scores)
        )
        part = pd.concat(
            [
                rf_scores.assign(universe="core", model="random_forest"),
                ols_scores.assign(universe="core", model="ols3"),
            ],
            ignore_index=True,
        )
        if not np.isfinite(part["prediction"]).all():
            raise ValueError(f"Non-finite prediction for {date:%Y-%m}.")
        temporary = path.with_name(f"{path.stem}.tmp.parquet")
        part.to_parquet(temporary, index=False)
        temporary.replace(path)
        parts.append(part)
        elapsed = perf_counter() - started
        print(f"[{i}/{len(folds)}] {date:%Y-%m} fitted in {elapsed:.2f}s", flush=True)
    return pd.concat(parts, ignore_index=True)


def compare_h3(settings, market, core, predictions, database, report):
    development = settings["development"]
    development["momentum_first"] = development["first"]
    study = Study(
        Inputs(
            market,
            core,
            core.iloc[:0],
            predictions,
            pd.DataFrame(),
            database,
            WEEK2 / "market_first_vintage.parquet",
        ),
        settings,
        development["last"],
    )
    names = {"h3_rf_top_quintile", "h3_ols3_top_quintile"}
    results = {
        scenario.name: study.execute(study.weights(scenario))
        for scenario in SCENARIOS
        if scenario.name in names
    }

    def spy_target(date, drift, first):
        return pd.Series({"SPY": 1.0})

    spy = study.execute(spy_target, charge=False).monthly["gross"]
    corrected, monthly = h3_table(results, spy, development["newey_west_lags"])
    if int(corrected.iloc[0]["months"]) != len(study.entries):
        raise ValueError("H3 is missing development months.")
    comparison = pd.concat(
        [
            report.assign(run="original_forecasts"),
            corrected.assign(run="corrected_refit"),
        ],
        ignore_index=True,
    )
    return comparison, monthly


def main() -> None:
    settings = config(Path("configs/week5.yaml"))
    development = settings["development"]
    database = Path(config(Path("configs/week2.yaml"))["database"])
    original_result = pd.read_csv(ORIGINAL / "reports" / "h3_result.csv")
    signature = require_baseline(BASELINE.parent)["signature"]
    sample = baseline.sample()
    guard_dates(sample.meta["date"], "archived model sample")
    core = read_development(WEEK2 / "features_raw.parquet")
    conditions = read_development(WEEK2 / "macro_conditions.parquet")
    prices = read_development(WEEK2 / "prices_development.parquet")
    market = Market(prices)
    periods = months(development["first"], development["last"])
    entries = pd.DatetimeIndex([market.entry(period) for period in periods])
    folds = [
        fold
        for fold in sample.folds
        if pd.Period(fold.test_month, freq="M") in periods
    ]
    fold_entries = pd.DatetimeIndex(
        [sample.meta.iloc[fold.test]["date"].iloc[0] for fold in folds]
    )
    pd.testing.assert_index_equal(fold_entries.as_unit("ns"), entries.as_unit("ns"))
    evaluation = core["date"].isin(entries)
    frozen_processed = read_development(WEEK2 / "features_processed.parquet")
    pd.testing.assert_frame_equal(
        in_sample(frozen_processed, sample),
        sample.matrix.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-14,
    )
    print("Checking that raw features reproduce archived model inputs.", flush=True)
    untouched, _ = preprocess_panel(core, FIRM_FEATURES, conditions)
    pd.testing.assert_frame_equal(
        in_sample(untouched, sample),
        sample.matrix.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-14,
    )
    pd.testing.assert_frame_equal(
        full_matrix(core.loc[evaluation], untouched, sample.matrix.columns),
        full_matrix(core.loc[evaluation], frozen_processed, sample.matrix.columns),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-14,
    )

    print("Rebuilding point-in-time market caps and financial ratios.", flush=True)
    changes = correct_features(
        core, prices, market, database, sample.meta["date"].min(), entries[-1]
    )
    processed, _ = preprocess_panel(core, FIRM_FEATURES, conditions)
    training = in_sample(processed, sample)
    score_matrix = full_matrix(core.loc[evaluation], processed, sample.matrix.columns)
    if not entries.isin(ols_months(core.loc[evaluation])).all():
        raise ValueError("An evaluation month is missing an OLS characteristic.")
    print(
        f"Corrected {len(changes)} rows across {changes['date'].nunique()} months.",
        flush=True,
    )
    predictions = new_forecasts(
        sample, folds, entries, training, score_matrix, signature
    )
    results, monthly = compare_h3(
        settings, market, core, predictions, database, original_result
    )
    changes.to_csv(OUTPUT / "market_cap_corrections.csv", index=False)
    predictions.to_parquet(OUTPUT / "predictions_core.parquet", index=False)
    results.to_csv(OUTPUT / "h3_comparison.csv", index=False)
    monthly.reset_index().to_csv(OUTPUT / "h3_monthly_active.csv", index=False)
    print(results.drop(columns="scope").round(6).to_string(index=False))
    print(f"Corrected development H3 written to {OUTPUT}.")


if __name__ == "__main__":
    main()
