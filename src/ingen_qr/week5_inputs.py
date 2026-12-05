"""Frozen input files and full forecast-time scores for Week 5."""

import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from ingen_qr.backtest.market import Market, guard_dates, read_development
from ingen_qr.evaluation.week3_industry import classify_sic
from ingen_qr.evaluation.week3_samples import file_sha256
from ingen_qr.features.panel import FIRM_FEATURES
from ingen_qr.features.preprocessing import preprocess_panel
from ingen_qr.models.linear import OLS_FEATURES, ols_predict
from ingen_qr.models.week3 import Regressor
from ingen_qr.week4 import baseline, thematic
from ingen_qr.week4.common import (
    DATABASE,
    KEYS,
    WEEK2,
    WEEK3_REPORT_RUN,
    config,
    require_baseline,
)

THEME_SETTINGS = Path("configs/week4_thematic.yaml")
SIC_BINS = Path("configs/week3_ff12_sic.csv")
CORE = Path("data/week2")
THEME = Path("data/week4/thematic")
W03_OUTPUT = Path("data/week3") / WEEK3_REPORT_RUN
BASELINE = Path("data/week4/baseline")


@dataclass
class Inputs:
    market: Market
    core: pd.DataFrame
    theme: pd.DataFrame
    predictions: pd.DataFrame
    coverage: pd.DataFrame
    market_path: Path
    rate_path: Path
    shrinkage_skip_reason: str | None = None


def investable(frame: pd.DataFrame) -> pd.DataFrame:
    """Eligibility uses only the price flag known at the forecast."""
    return frame.loc[frame["price_at_forecast"]].copy()


def ols_months(frame: pd.DataFrame) -> pd.Index:
    eligibility = investable(frame)
    observed = eligibility.groupby("date")[OLS_FEATURES].count().gt(0).all(axis=1)
    return observed.index[observed]


def compare_scores(
    actual: pd.DataFrame, reference: pd.DataFrame, description: str
) -> None:
    keys = [*KEYS, "prediction"]
    matched = reference[keys].merge(
        actual[keys],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("_saved", "_new"),
    )
    if matched.empty or not np.allclose(
        matched["prediction_saved"], matched["prediction_new"], rtol=1e-12, atol=1e-14
    ):
        raise ValueError(f"Regenerated scores disagree with {description}.")


def full_matrix(
    raw: pd.DataFrame, processed: pd.DataFrame, columns: pd.Index
) -> pd.DataFrame:
    known = investable(raw)[KEYS]
    matched = known.merge(processed, on=KEYS, how="left", validate="one_to_one")
    matrix = matched.set_index(KEYS)
    pd.testing.assert_index_equal(matrix.columns, columns)
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("Regenerated forecast features contain non-finite values.")
    return matrix


def predict_frame(model, matrix: pd.DataFrame) -> pd.DataFrame:
    return matrix.index.to_frame(index=False).assign(
        prediction=model.predict(matrix.reset_index(drop=True))
    )


def scores_for_month(model, matrix: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    return predict_frame(
        model, matrix.loc[matrix.index.get_level_values("date") == date]
    )


def saved_industry(path: Path | None, ciks: pd.Series) -> pd.Series:
    if path is None:
        matches = sorted(W03_OUTPUT.glob("**/industry/current_sec_sic.parquet"))
        if len(matches) != 1:
            matches = sorted(
                Path("data/week3").glob("**/industry/current_sec_sic.parquet")
            )
        if len(matches) != 1:
            raise ValueError(
                "Specify --sic-snapshot with the existing Week 3 SIC parquet path."
            )
        path = matches[0]
    saved = pd.read_parquet(path).set_index("cik")
    bins = pd.read_csv(SIC_BINS)
    by_cik = {
        int(str(cik)): classify_sic(sic, bins)[1] for cik, sic in saved["sic"].items()
    }
    return ciks.map(by_cik).fillna("Other")


def shrinkage_cache(directory: Path) -> tuple[Path | None, str | None]:
    """Select the sole cache whose parquet matches its recorded checksum."""
    matches = []
    for receipt in sorted(directory.glob("*/completed.json")):
        payload = receipt.with_name("remedy_predictions.parquet")
        if not payload.is_file():
            continue
        try:
            metadata = json.loads(receipt.read_text(encoding="utf-8"))
            if isinstance(metadata, dict) and metadata.get("sha256") == file_sha256(
                payload
            ):
                matches.append(payload)
        except (OSError, ValueError):
            continue
    if len(matches) != 1:
        return (
            None,
            f"Expected one verified Week 4 shrinkage cache; found {len(matches)} in {directory}.",
        )
    return matches[0], None


def source_inputs(last: str, sic: Path | None) -> Inputs:
    """Read only local development artifacts and the frozen model cache."""
    if not DATABASE.is_file():
        raise FileNotFoundError(DATABASE)
    marker = require_baseline(BASELINE.parent)
    sample = baseline.sample()
    settings = config(WEEK2)
    core = read_development(CORE / "features_raw.parquet")
    theme = read_development(THEME / "features_raw.parquet")
    core_features = read_development(CORE / "features_processed.parquet")
    theme_conditions = read_development(THEME / "macro_conditions.parquet")
    theme_processed, _ = preprocess_panel(theme, FIRM_FEATURES, theme_conditions)
    theme_meta = read_development(THEME / "meta.parquet")
    guard_dates(theme_meta["label_end"], "thematic mature labels")
    theme_saved = read_development(THEME / "matrix.parquet")
    rebuilt = theme_meta[KEYS].merge(theme_processed, on=KEYS, validate="one_to_one")
    pd.testing.assert_frame_equal(
        rebuilt.reset_index(drop=True),
        theme_saved.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-14,
    )

    def scoring_dates(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[
            frame["date"].dt.strftime("%Y-%m").between(baseline.MONTHS[0], last)
        ]

    core_full = full_matrix(scoring_dates(core), core_features, sample.matrix.columns)
    theme_full = full_matrix(
        scoring_dates(theme), theme_processed, sample.matrix.columns
    )
    theme_matrix = theme_saved.drop(columns=KEYS)
    theme_options = config(THEME_SETTINGS)
    shrinkage_model = {
        fold.test_month: (test, train)
        for fold, test, train, _ in thematic.forecast_plan(
            sample, theme_meta, int(theme_options["minimum_training_rows"]), "shrinkage"
        )
    }
    parameters = baseline.annual_parameters()
    joblib = import_module("joblib")
    coverage = []
    predictions = []
    saved_rf = read_development(BASELINE / "predictions.parquet")
    saved_ols = pd.read_csv(
        CORE / "reports" / "benchmark_predictions.csv", parse_dates=["date"]
    )
    saved_ols = saved_ols.loc[saved_ols["model"].eq("ols3")]
    saved_theme = read_development(THEME / "transfer_predictions.parquet")
    original_rf = read_development(W03_OUTPUT / "predictions.parquet")
    original_rf = original_rf.loc[original_rf["model"].eq("random_forest")]
    compare_scores(saved_rf, original_rf, "the original Week 3 random forest")
    remedy, skip_reason = shrinkage_cache(THEME / "remedies")
    saved_shrink = None
    if remedy is not None:
        try:
            candidate = read_development(remedy)
        except (KeyError, OSError, ValueError) as error:
            skip_reason = f"Cannot read Week 4 shrinkage cache {remedy}: {error}"
        else:
            if {"ticker", "model", "prediction"}.issubset(candidate) and set(
                candidate["model"]
            ) == {"shrinkage"}:
                saved_shrink = candidate
            else:
                skip_reason = f"Verified Week 4 cache does not contain shrinkage scores: {remedy}."
    sensitivity_predictions = []
    ols_eligible = ols_months(core)
    dates = []
    for fold in sample.folds:
        if f"{fold.test_month:%Y-%m}" > last:
            break
        date = pd.Timestamp(sample.meta.iloc[fold.test]["date"].iloc[0])
        dates.append(date)
        print(f"Forecast-time predictions {date:%Y-%m}", flush=True)
        rf = joblib.load(BASELINE / marker["signature"] / f"{date:%Y-%m}.joblib")
        rf_scores = scores_for_month(rf, core_full, date)
        predictions.append(rf_scores.assign(universe="core", model="random_forest"))
        if date not in ols_eligible:
            raise ValueError(
                f"An OLS-3 characteristic is wholly missing on {date.date()}."
            )
        month_matrix = core_full.loc[core_full.index.get_level_values("date") == date]
        ols = ols_predict(
            sample.matrix.iloc[fold.refit],
            sample.meta.iloc[fold.refit]["label_excess_return"],
            month_matrix,
        )
        predictions.append(
            rf_scores[KEYS].assign(prediction=ols, universe="core", model="ols3")
        )
        theme_scores = scores_for_month(rf, theme_full, date)
        predictions.append(
            theme_scores.assign(universe="thematic", model="sp500_rf_transfer")
        )

        if saved_shrink is not None and fold.test_month in shrinkage_model:
            test, train = shrinkage_model[fold.test_month]
            fitted = Regressor("random_forest", parameters[date.year], 1)
            fitted.fit(
                theme_matrix.iloc[train],
                theme_meta.iloc[train]["label_excess_return"],
                theme_meta.iloc[train],
            )
            local = scores_for_month(fitted, theme_full, date)
            weight = len(train) / (
                len(train) + float(theme_options["shrink_prior_rows"])
            )
            mix = local.merge(
                theme_scores,
                on=KEYS,
                validate="one_to_one",
                suffixes=("_local", "_transfer"),
            )
            historical = test[KEYS].merge(mix, on=KEYS, validate="one_to_one")
            previous = historical.assign(prediction=blend(historical, weight))
            try:
                compare_scores(
                    previous,
                    saved_shrink.loc[saved_shrink["date"].eq(date)],
                    "Week 4 shrinkage",
                )
            except ValueError as error:
                skip_reason = f"{error} Month: {date:%Y-%m}. Cache: {remedy}."
                saved_shrink = None
            else:
                sensitivity_predictions.append(
                    mix[KEYS].assign(
                        prediction=blend(mix, weight),
                        universe="thematic",
                        model="shrinkage",
                    )
                )
        for universe, current, scored in (
            ("core", rf_scores, saved_rf),
            ("thematic", theme_scores, saved_theme),
        ):
            check = current[KEYS].merge(
                scored.loc[scored["date"].eq(date), KEYS],
                on=KEYS,
                how="left",
                indicator=True,
                validate="one_to_one",
            )
            coverage.append(
                {
                    "date": date,
                    "universe": universe,
                    "investable_rows": len(current),
                    "previously_scored": int(check["_merge"].eq("both").sum()),
                    "added_rows": int(check["_merge"].eq("left_only").sum()),
                }
            )

    if skip_reason is None:
        predictions.extend(sensitivity_predictions)
    output = pd.concat(predictions, ignore_index=True)
    for model, reference in (
        ("random_forest", saved_rf),
        ("ols3", saved_ols),
        ("sp500_rf_transfer", saved_theme),
    ):
        compare_scores(
            output.loc[output["model"].eq(model)],
            reference.loc[reference["date"].isin(dates)],
            model,
        )
    baseline.assess(saved_rf)
    yearly = pd.DataFrame(coverage)
    yearly["year"] = yearly["date"].dt.year
    yearly = yearly.groupby(["year", "universe"], as_index=False)[
        ["investable_rows", "previously_scored", "added_rows"]
    ].sum()
    core["sector"] = saved_industry(sic, core["cik"])
    theme_prices = read_development(THEME / "prices_development.parquet")
    if not set(investable(theme)["ticker"]).issubset(set(theme_prices["ticker"])):
        raise ValueError(
            "Week 4 thematic price panel does not cover its investable tickers."
        )
    prices = pd.concat(
        [read_development(CORE / "prices_development.parquet"), theme_prices],
        ignore_index=True,
    ).drop_duplicates(["date", "ticker"], keep="first")
    return Inputs(
        Market(prices),
        core,
        theme,
        output,
        yearly,
        Path(settings["database"]),
        CORE / "market_first_vintage.parquet",
        skip_reason,
    )


def blend(values: pd.DataFrame, weight: float) -> pd.Series:
    return weight * values["prediction_local"].rank(pct=True) + (1.0 - weight) * values[
        "prediction_transfer"
    ].rank(pct=True)
