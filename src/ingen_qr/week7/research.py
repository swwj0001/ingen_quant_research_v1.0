"""Build revised features, align information sets and fit the archived model family."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning  # type: ignore[import-untyped]

from ingen_qr.backtest.market import guard_dates
from ingen_qr.evaluation.splitters import training_indices
from ingen_qr.features.panel import FIRM_FEATURES
from ingen_qr.features.preprocessing import preprocess, preprocess_panel
from ingen_qr.models.linear import OLS_FEATURES, ols_predict
from ingen_qr.models.week3 import Regressor
from ingen_qr.week4.common import KEYS, WEEK3_REPORT_RUN, config, parquet
from ingen_qr.week4.text_features import (
    FILING_TIMESTAMPS,
    SENTIMENT_CHANGES,
    asof_features,
    supervised,
)

from .paths import (
    ARCHIVE,
    LOG,
    PATCH,
    SET,
    TEXT,
    TH,
    W2,
    W3,
    align,
    csv,
    dated_exclusions,
    read,
)

VALUE = [
    "book_to_market",
    "earnings_yield",
    "sales_to_price",
    "cashflow_yield",
    "free_cashflow_yield",
]
TURN = ["turnover_21d", "turnover_60d"]
TEXT_COLS = SENTIMENT_CHANGES + ["missing_" + c for c in SENTIMENT_CHANGES]


def correct(df, patch):
    x = df.set_index(KEYS)
    p = patch.set_index(KEYS)
    if not x.index.is_unique or not p.index.is_unique:
        raise ValueError("Duplicate correction key.")
    if (
        p.empty
        or not np.isfinite(p[["new_market_cap", "old_market_cap"]]).all().all()
        or (p[["new_market_cap", "old_market_cap"]] <= 0).any().any()
    ):
        raise ValueError("Invalid share patch.")
    np.testing.assert_allclose(
        np.exp(x.loc[p.index, "log_market_cap"]), p.old_market_cap, rtol=1e-9
    )
    scale = p.new_market_cap / p.old_market_cap
    x.loc[p.index, "log_market_cap"] = np.log(p.new_market_cap)
    x.loc[p.index, "shares_outstanding"] = x.loc[p.index, "shares_outstanding"] * scale
    x.loc[p.index, VALUE + TURN] = x.loc[p.index, VALUE + TURN].div(scale, axis=0)
    return x.reset_index()


def development(out):
    raw = read(W2 / "features_raw.parquet")
    macro = read(W2 / "macro_conditions.parquet")
    patch = csv(PATCH)
    fixed = correct(raw, patch)
    mask = dated_exclusions(fixed)
    excluded = fixed.loc[mask, [*KEYS, "cik"]]
    excluded.to_csv(out / "issuer_exclusions.csv", index=False)
    patch.groupby("ticker").date.agg(["min", "max", "size"]).to_csv(
        out / "share_windows.csv"
    )
    delta = []
    for c in ["shares_outstanding", "log_market_cap", *VALUE, *TURN]:
        valid = ~np.isclose(raw[c], fixed[c], equal_nan=True, atol=0, rtol=1e-10)
        delta.append(
            {
                "feature": c,
                "changed": valid.sum(),
                "tickers": raw.loc[valid, "ticker"].nunique(),
            }
        )
    pd.DataFrame(delta).to_csv(out / "raw_changes.csv", index=False)
    core = fixed.loc[~mask].reset_index(drop=True)
    parquet(core, out / "corrected_core.parquet")
    theme = read(TH / "features_raw.parquet")
    overlap = patch.merge(theme[KEYS + ["log_market_cap"]], on=KEYS)
    if len(overlap):
        needs = overlap.loc[
            np.isclose(
                np.exp(overlap.log_market_cap), overlap.old_market_cap, rtol=1e-9
            )
        ]
        if len(needs):
            theme = correct(theme, needs)
    theme = theme.loc[~dated_exclusions(theme)].reset_index(drop=True)
    docs = pd.read_parquet(ARCHIVE)
    if pd.to_datetime(docs.accepted_utc, utc=True).max() >= pd.Timestamp(
        "2024-01-01", tz="America/New_York"
    ):
        raise PermissionError("Unexpected post-development filing.")
    return (
        core,
        macro,
        read(W2 / "labels.parquet"),
        docs,
        theme,
        read(TH / "macro_conditions.parquet"),
        csv(TH / "label_availability.csv"),
    )


def matrices(raw, macro, labels, docs=None):
    if (
        pd.to_datetime(raw.available_at, utc=True)
        > pd.to_datetime(raw.forecast_at, utc=True)
    ).any():
        raise ValueError("Late firm feature.")
    processed, _ = preprocess_panel(raw, FIRM_FEATURES, macro)
    cohort = raw.loc[
        raw.price_at_forecast, KEYS + ["cik", "forecast_at", *OLS_FEATURES]
    ].reset_index(drop=True)
    meta = align(cohort, labels).merge(
        cohort[KEYS + ["cik"]], on=KEYS, validate="one_to_one"
    )
    meta["forecast_at"] = pd.to_datetime(meta.forecast_at, utc=True)
    if not (meta.forecast_at == pd.to_datetime(cohort.forecast_at, utc=True)).all():
        raise ValueError("Forecast times disagree.")
    meta["eligible"] = cohort.groupby("date")[OLS_FEATURES].transform("count").gt(
        0
    ).all(axis=1) & meta.label_status.eq("ok")
    x = align(cohort, processed).drop(columns=KEYS)
    if not np.isfinite(x).all().all():
        raise ValueError("Nonfinite firm characteristics.")
    if docs is not None:
        text = asof_features(meta, docs, TEXT["max_filing_age_days"])
        train = meta.copy()
        train.loc[~train.eligible, "label_excess_return"] = np.nan
        text, _ = supervised(text, train, docs, TEXT)
        text = align(meta, text)
        if text[FILING_TIMESTAMPS].gt(meta.forecast_at, axis=0).any().any():
            raise ValueError("Future filing.")
        if not text[SENTIMENT_CHANGES].notna().any().any():
            raise ValueError("No sentiment changes.")
        norm, _ = preprocess(text, SENTIMENT_CHANGES)
        x = pd.concat(
            [
                x,
                norm[SENTIMENT_CHANGES],
                text[SENTIMENT_CHANGES].isna().astype(float).add_prefix("missing_"),
            ],
            axis=1,
        )
    return meta, x


def options():
    spec = config(LOG.parents[1] / "configs/week3.yaml")
    df = pd.read_csv(LOG, float_precision="round_trip")
    df = df.loc[
        df["tags.mlflow.parentRunId"].eq(WEEK3_REPORT_RUN)
        & df["tags.run_kind"].eq("trial")
        & df.status.eq("FINISHED")
        & df["metrics.validation_rank_ic"].notna()
    ]
    best = df.sort_values(
        ["metrics.validation_rank_ic", "params.trial_number"], ascending=[False, True]
    ).drop_duplicates(["params.tuning_month", "params.model"])
    params = {}
    for _, r in best.iterrows():
        model = r["params.model"]
        cfg = spec["models"][model]
        opt = dict(cfg["fixed"])
        for key, setting in cfg["search"].items():
            cast = float if setting["type"] == "float" else int
            opt[key] = cast(r["params.model." + key])
        if model == "elastic_net":
            opt["max_iter"] = 20000
        params.setdefault(r["params.tuning_month"][:4], {})[model] = opt
    df = pd.read_csv(W3 / "validation_by_fold.csv", parse_dates=["test_month"])
    guard_dates(df.test_month, "Week 3 model selection")
    members = {
        str(pd.Timestamp(day).to_period("M")): sorted(group.model.tolist())
        for day, group in df.loc[df.selected_for_ensemble].groupby("test_month")
    }
    for m in pd.period_range(SET["first"], SET["last"], freq="M"):
        if len(members[str(m)]) != 3:
            raise ValueError(f"Missing ensemble members at {m}.")
        for k in [*members[str(m)], "random_forest", "lightgbm"]:
            if k not in params[str(m.year)]:
                raise ValueError(f"Missing {k} settings.")
    return params, members


def features_without(columns, remove):
    return [
        c
        for c in columns
        if c not in remove and c.removeprefix("unreported_") not in remove
    ]


def fit_month(meta, x, day, params, members, theme=None):
    is_dev = theme is not None
    test = meta.index[meta.date.eq(day)]
    train = training_indices(
        meta, day.replace(day=1), meta.loc[test, "forecast_at"].min(), 1
    )
    train = train[meta.eligible.iloc[train].to_numpy()]
    history = meta.iloc[train]
    y = history.label_excess_return
    if len(train) < 30 or not np.isfinite(y).all():
        raise ValueError("Incomplete training fold.")
    matrix = x.drop(columns=TEXT_COLS)
    basis = matrix.iloc[train]
    target = matrix.iloc[test]
    frame = meta.loc[test, KEYS + ["label_excess_return"]].copy()
    frame["ols3"] = ols_predict(basis, y, target)

    def model(name, data, seed=1):
        reg = Regressor(name, params[name], seed)
        with warnings.catch_warnings():
            if name == "elastic_net":
                warnings.simplefilter("error", ConvergenceWarning)
            reg.fit(data.iloc[train], y, history)
        return reg

    rf = model("random_forest", matrix)
    frame["rf"] = rf.predict(target)
    frame["text"] = model("random_forest", x).predict(x.iloc[test])
    preds = {"random_forest": frame.rf.to_numpy()}
    for name in sorted(
        set(members + (["lightgbm"] if is_dev else [])) - {"random_forest"}
    ):
        preds[name] = model(name, matrix).predict(target)
    frame["ensemble"] = (
        pd.DataFrame({k: preds[k] for k in members})
        .rank(pct=True)
        .mean(axis=1)
        .to_numpy()
    )
    if is_dev:
        frame["lightgbm"] = preds["lightgbm"]
        for group in ["drop_value", "drop_momentum"]:
            reduced = matrix[features_without(matrix.columns, SET[group])]
            frame[group] = model("random_forest", reduced).predict(reduced.iloc[test])
        for seed in SET["seeds"][1:]:
            frame[f"seed_{seed}"] = model("random_forest", matrix, seed).predict(target)
        th, tx = theme
        pos = th.index[th.date.eq(day)]
        if len(pos) == 0:
            raise ValueError(f"No thematic rows for {day}.")
        extra = th.loc[pos, KEYS + ["label_excess_return"]].copy()
        extra["rf"] = rf.predict(tx.loc[pos, matrix.columns])
        extra["ols3"] = ols_predict(basis, y, tx.loc[pos, matrix.columns])
        extra["universe"] = "thematic"
    frame["universe"] = "core"
    if (
        not np.isfinite(frame.drop(columns=[*KEYS, "label_excess_return", "universe"]))
        .all()
        .all()
    ):
        raise ValueError("Nonfinite score.")
    return (
        pd.concat([frame, extra], ignore_index=True)
        if is_dev
        else frame.reset_index(drop=True)
    )


def forecast(meta, x, params, members, out, theme=None):
    is_dev = theme is not None
    periods = (
        pd.period_range(SET["first"], SET["last"], freq="M")
        if is_dev
        else pd.period_range("2024-01", "2026-09", freq="M")
    )
    dates = meta.date.drop_duplicates().sort_values()
    lookup = dict(zip(dates.dt.to_period("M"), dates, strict=True))
    frames = []
    splits = []
    for i, period in enumerate(periods, 1):
        point = str(period) if is_dev else SET["last"]
        path = out / "folds" / f"{period}.parquet"
        print(f"[{i}/{len(periods)}] {period}", flush=True)
        if is_dev and path.exists():
            frame = read(path)
        else:
            frame = fit_month(
                meta, x, lookup[period], params[point[:4]], members[point], theme
            )
            parquet(frame, path)
        day = lookup[period]
        current = meta.loc[meta.date.eq(day)]
        cutoff = current.forecast_at.min()
        train = training_indices(meta, day.replace(day=1), cutoff, 1)
        history = meta.iloc[train]
        history = history.loc[history.eligible]
        split_hash = pd.util.hash_pandas_object(
            history[KEYS], index=False
        ).values.tobytes()
        split_hash += pd.util.hash_pandas_object(
            current[KEYS], index=False
        ).values.tobytes()
        import hashlib

        if (
            len(frame.loc[frame.universe.eq("core")]) != len(current)
            or not frame.date.eq(day).all()
        ):
            raise ValueError("Invalid checkpoint membership.")
        splits.append(
            {
                "date": day,
                "cutoff": cutoff,
                "train": len(history),
                "test": len(current),
                "latest_label": history.label_available_at.max(),
                "split_sha256": hashlib.sha256(split_hash).hexdigest(),
                "members": "|".join(members[point]),
            }
        )
        frames.append(frame)
    pd.DataFrame(splits).to_csv(out / "folds.csv", index=False)
    return pd.concat(frames, ignore_index=True)
