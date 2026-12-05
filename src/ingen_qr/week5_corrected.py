"""Load the corrected core forecasts and the frozen Week 4 thematic signals."""

from pathlib import Path

import numpy as np
import pandas as pd

from ingen_qr.backtest.market import Market, guard_dates, read_development
from ingen_qr.week4.common import KEYS, WEEK2, config
from ingen_qr.week5_inputs import CORE, THEME, Inputs, investable, saved_industry
from ingen_qr.week5_shares import rebuild_caps

ARCHIVE = Path("data/week5")
REFIT = Path("data/week5_h3_share_fix")


def check_scores(scores: pd.DataFrame, expected: pd.DataFrame, model: str) -> None:
    rows = scores.loc[scores["model"].eq(model)]
    aligned = expected[KEYS].merge(
        rows[KEYS], on=KEYS, how="outer", indicator=True, validate="one_to_one"
    )
    if (
        not aligned["_merge"].eq("both").all()
        or not np.isfinite(rows["prediction"]).all()
    ):
        raise ValueError(f"Incomplete or non-finite development forecasts for {model}.")


def corrected_inputs(development: dict, sic: Path | None) -> Inputs:
    database = Path(config(WEEK2)["database"])
    core = read_development(CORE / "features_raw.parquet")
    core["sector"] = saved_industry(sic, core["cik"])
    theme = read_development(THEME / "features_raw.parquet")
    prices = read_development(CORE / "prices_development.parquet")
    theme_prices = read_development(THEME / "prices_development.parquet")
    market = Market(
        pd.concat([prices, theme_prices], ignore_index=True).drop_duplicates(
            ["date", "ticker"], keep="first"
        )
    )
    periods = pd.period_range(development["first"], development["last"], freq="M")
    entries = pd.DatetimeIndex([market.entry(period) for period in periods])
    guard_dates(entries, "corrected development forecasts")
    core_keys = investable(core.loc[core["date"].isin(entries)])[KEYS]
    theme_keys = investable(theme.loc[theme["date"].isin(entries)])[KEYS]
    corrected = read_development(REFIT / "predictions_core.parquet")
    if set(corrected["universe"]) != {"core"} or set(corrected["model"]) != {
        "random_forest",
        "ols3",
    }:
        raise ValueError(f"Unexpected models in {REFIT}/predictions_core.parquet.")
    for model in ("random_forest", "ols3"):
        check_scores(corrected, core_keys, model)

    archive = read_development(ARCHIVE / "predictions_full.parquet")
    thematic = archive.loc[archive["universe"].eq("thematic")]
    check_scores(thematic, theme_keys, "sp500_rf_transfer")
    shrink = thematic.loc[thematic["model"].eq("shrinkage")]
    skipped = pd.read_csv(ARCHIVE / "reports/skipped_scenarios.csv")
    skip_reason = None
    if shrink.empty:
        reason = skipped.loc[
            skipped["portfolio"].eq("mandate_growth_thematic_shrinkage"), "reason"
        ]
        skip_reason = str(reason.iloc[0]) if len(reason) else "No shrinkage scores."
    else:
        expected = theme_keys.loc[theme_keys["date"].isin(shrink["date"])]
        check_scores(thematic, expected, "shrinkage")

    start = market.entry(pd.Period(development["momentum_first"], freq="M"))
    print("Rebuilding market caps for momentum and mandates.", flush=True)
    changes = rebuild_caps(core, prices, market, database, start, entries[-1])
    # These rows must agree with the corrections already used for the H3 refit.
    saved = pd.read_csv(REFIT / "market_cap_corrections.csv", parse_dates=["date"])
    on_entries = saved.loc[saved["date"].isin(entries)]
    actual = changes.loc[changes["date"].isin(entries)]
    pd.testing.assert_frame_equal(
        actual.sort_values(KEYS).reset_index(drop=True),
        on_entries[actual.columns].sort_values(KEYS).reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
    )
    coverage = pd.read_csv(ARCHIVE / "reports/prediction_coverage.csv")
    print(f"Using saved forecasts for {len(entries)} months.", flush=True)
    return Inputs(
        market,
        core,
        theme,
        pd.concat([corrected, thematic], ignore_index=True),
        coverage,
        database,
        CORE / "market_first_vintage.parquet",
        skip_reason,
    )


def verify_h3_months(results, benchmarks) -> None:
    saved = pd.read_csv(REFIT / "h3_monthly_active.csv", parse_dates=["date"])
    spy = benchmarks["SPY"].monthly["gross"]
    for model, name in (("rf", "h3_rf_top_quintile"), ("ols3", "h3_ols3_top_quintile")):
        active = (results[name].monthly["net_flat"] - spy).rename(model)
        expected = saved.set_index("date")[model].reindex(active.index)
        if len(active) != len(saved) or not np.allclose(
            active, expected, rtol=0.0, atol=1e-10
        ):
            raise ValueError(f"H3 monthly returns disagree with {REFIT} for {model}.")
