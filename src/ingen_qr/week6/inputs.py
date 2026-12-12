from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from ingen_qr.backtest.market import guard_dates, read_development
from ingen_qr.evaluation.signal_metrics import monthly_metrics
from ingen_qr.evaluation.week3_samples import file_sha256
from ingen_qr.features.panel import FIRM_FEATURES
from ingen_qr.features.preprocessing import preprocess_panel
from ingen_qr.models.week3 import Regressor
from ingen_qr.week4 import baseline
from ingen_qr.week4.common import DATABASE, KEYS, WEEK3, WEEK3_REPORT_RUN, config
from ingen_qr.week4.incremental import model_matrix
from ingen_qr.week4.text_features import FEATURES, FILING_TIMESTAMPS
from ingen_qr.week6.explain import Ensemble, Predictor, explain

W2 = Path("data/week2")
W3 = Path("data/week3") / WEEK3_REPORT_RUN
W4 = Path("data/week4")
W5 = Path("data/week5_corrected")
CONFIG = Path("configs/week6.yaml")
CORRECTIONS = Path("data/week5_h3_share_fix/market_cap_corrections.csv")
TEXT = W4 / "full/firm_month_features.parquet"
PRICES = [p / "prices_development.parquet" for p in (W2, W4 / "thematic")]
RATIOS = [
    "book_to_market",
    "earnings_yield",
    "sales_to_price",
    "cashflow_yield",
    "free_cashflow_yield",
]


def preflight():
    files = [
        CONFIG,
        DATABASE,
        TEXT,
        CORRECTIONS,
        *PRICES,
        baseline.LOG,
        Path("configs/week5.yaml"),
        Path("configs/week2.yaml"),
        WEEK3,
        Path("uv.lock"),
        W3 / "validation_by_fold.csv",
        W3 / "predictions.parquet",
        W2 / "reports/benchmark_predictions.csv",
        W2 / "reports/walk_forward_folds.csv",
        W5 / "reports/performance_summary.csv",
        W5 / "reports/turnover_costs.csv",
        *(
            W2 / f"{n}.parquet"
            for n in [
                "features_raw",
                "features_processed",
                "macro_conditions",
                "labels",
            ]
        ),
        *(
            W5 / f"{n}.parquet"
            for n in ["predictions_full", "weights", "returns_monthly", "returns_daily"]
        ),
    ]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing Week 6 inputs:\n" + "\n".join(missing))
    return files


def fingerprints(files):
    code = sorted(Path("src/ingen_qr").rglob("*.py"))
    rows = [
        {"file": p.as_posix(), "sha256": file_sha256(p)}
        for p in files + code
        if p != DATABASE
    ]
    digest = sha256("".join(r["sha256"] for r in rows).encode()).hexdigest()
    return pd.DataFrame(rows), digest


def annual_options():
    spec = config(WEEK3)
    log = pd.read_csv(baseline.LOG, float_precision="round_trip")
    rows = log.loc[
        log["tags.mlflow.parentRunId"].eq(WEEK3_REPORT_RUN)
        & log["tags.run_kind"].eq("trial")
        & log.status.eq("FINISHED")
        & log["metrics.validation_rank_ic"].notna()
    ]
    best = rows.sort_values(
        ["metrics.validation_rank_ic", "params.trial_number"], ascending=[False, True]
    ).drop_duplicates(["params.tuning_month", "params.model"])
    settings = {}
    for _, row in best.iterrows():
        year = int(row["params.tuning_month"][:4])
        name = row["params.model"]
        model = spec["models"][name]
        params = dict(model["fixed"])
        for key, item in model["search"].items():
            cast = float if item["type"] == "float" else int
            params[key] = cast(row["params.model." + key])
        settings[year, name] = params
    for year, params in baseline.annual_parameters().items():
        settings[year, "random_forest"] = params
    return settings


def corrected_matrix(raw, macro, data, changes):
    guard_dates(changes.date, "share corrections")
    old = raw.set_index(KEYS)
    patch = changes.set_index(KEYS, verify_integrity=True)
    np.testing.assert_allclose(
        np.exp(old.loc[patch.index, "log_market_cap"]), patch.old_market_cap, rtol=1e-9
    )
    old.loc[patch.index, "log_market_cap"] = np.log(patch.new_market_cap)
    old.loc[patch.index, RATIOS] = old.loc[patch.index, RATIOS].mul(
        patch.old_market_cap / patch.new_market_cap, axis=0
    )
    processed, _ = preprocess_panel(old.reset_index(), FIRM_FEATURES, macro)
    return data.meta[KEYS].merge(processed, on=KEYS, validate="one_to_one")[
        data.matrix.columns
    ]


def archived(data, predictions):
    w3 = read_development(W3 / "predictions.parquet")
    components = pd.read_csv(W3 / "validation_by_fold.csv", parse_dates=["test_month"])
    guard_dates(components.test_month, "ensemble membership")
    selected = (
        components.loc[components.selected_for_ensemble]
        .groupby("test_month")["model"]
        .agg(list)
    )
    core = predictions.loc[predictions.universe.eq("core")]
    scored = data.meta.iloc[np.concatenate([f.test for f in data.folds])]
    ready = (
        pd.to_datetime(scored.label_available_at, utc=True).groupby(scored.date).max()
    )
    names = {
        "lightgbm": "LightGBM",
        "ensemble_top3": "Ensemble",
        "random_forest": "RF",
        "ols3": "OLS-3",
    }
    frames = []
    for source, name in names.items():
        block = w3 if name in {"LightGBM", "Ensemble"} else core
        ref = block.loc[block.model.eq(source), [*KEYS, "prediction"]]
        joined = scored[[*KEYS, "label_excess_return"]].merge(
            ref, on=KEYS, how="left", validate="one_to_one"
        )
        if not np.isfinite(joined.prediction).all():
            raise ValueError(f"Missing {name} forecasts on the frozen sample.")
        frames.append(joined.assign(model=name))
    reference = pd.concat(frames, ignore_index=True)
    metrics = monthly_metrics(reference)
    metrics["ready"] = metrics.date.map(ready)
    if len(metrics) != len(names) * len(data.folds):
        raise ValueError("Incomplete signal IC history.")
    return selected, reference, metrics


def timing(raw, text):
    rows = []
    for panel, cols in [(raw, ["available_at"]), (text, FILING_TIMESTAMPS)]:
        for col in cols:
            time = pd.to_datetime(panel[col], utc=True)
            cutoff = pd.to_datetime(panel.forecast_at, utc=True)
            late = int((time > cutoff).sum())
            if late:
                raise ValueError(f"{late} observations after cutoff in {col}.")
            rows.append(
                {
                    "field": col,
                    "observed": time.count(),
                    "late": late,
                    "latest": time.max(),
                }
            )
    return pd.DataFrame(rows)


def matrices(data, macro):
    raw = read_development(W2 / "features_raw.parquet")
    changes = pd.read_csv(
        CORRECTIONS, parse_dates=["date"], float_precision="round_trip"
    )
    text = read_development(TEXT)
    audit = timing(raw, text)
    corrected = corrected_matrix(raw, macro, data, changes)
    features = data.meta[KEYS].merge(
        text, on=KEYS, validate="one_to_one", how="left", indicator=True
    )
    if not features["_merge"].eq("both").all():
        raise ValueError("Incomplete Week 4 text panel.")
    augmented = model_matrix(data, features[FEATURES], FEATURES)
    return {
        "RF": corrected,
        "LightGBM": data.matrix,
        "Ensemble": data.matrix,
        "Text RF": augmented,
    }, audit


def fit_month(data, fold, panels, options, members, reference, settings):
    train, test = data.meta.iloc[fold.refit], data.meta.iloc[fold.test]
    date = test.date.iloc[0]
    at = pd.to_datetime(test.forecast_at, utc=True).min()
    if not (pd.to_datetime(train.label_available_at, utc=True) <= at).all():
        raise ValueError(f"Immature training labels for {date}.")
    if len(members) != 3:
        raise ValueError("The archived ensemble needs three members.")

    def fitted(name, panel):
        reg = Regressor(name, options[date.year, name], 1)
        reg.fit(panel.iloc[fold.refit], train.label_excess_return, train)
        if name == "random_forest":
            reg.pipeline.named_steps["model"].n_jobs = 1
        return Predictor(reg)

    shared = {
        name: fitted(name, data.matrix) for name in sorted(set(members) | {"lightgbm"})
    }
    models = {
        "RF": fitted("random_forest", panels["RF"]),
        "LightGBM": shared["lightgbm"],
        "Ensemble": Ensemble(
            [shared[name] for name in members],
            data.matrix.iloc[fold.test].to_numpy(dtype=float),
        ),
        "Text RF": fitted("random_forest", panels["Text RF"]),
    }
    tables, checks = {}, []
    for name, model in models.items():
        panel = panels[name]
        sample = panel.iloc[fold.test]
        score = model(sample.to_numpy(dtype=float))
        error = np.nan
        if name != "Text RF":
            prior = reference.loc[
                reference.date.eq(date) & reference.model.eq(name)
            ].set_index("ticker")
            saved = prior.prediction.reindex(test.ticker).to_numpy()
            error = np.max(np.abs(saved - score))
            tolerance = 1e-8 if name != "Ensemble" else 1 / len(score)
            if not error <= tolerance:
                raise ValueError(
                    f"Archived {name} predictions differ at {date}: {error:.8g}."
                )
        result = explain(
            model,
            panel.iloc[fold.refit],
            sample,
            test.label_excess_return.to_numpy(),
            test.ticker,
            settings["explain"],
            settings["seed"] + date.year * 100 + date.month,
        )
        for table, frame in result.items():
            tables.setdefault(table, []).append(frame.assign(date=date, model=name))
        checks.append(
            {
                "date": date,
                "model": name,
                "train_rows": len(train),
                "test_rows": len(test),
                "forecast_at": at,
                "latest_label": train.label_end.max(),
                "members": "|".join(members) if name == "Ensemble" else name,
                "max_prediction_error": error,
                "rank_ic": pd.Series(score)
                .rank()
                .corr(test.label_excess_return.reset_index(drop=True).rank()),
            }
        )
    result = {
        key: pd.concat(frames, ignore_index=True) for key, frames in tables.items()
    }
    result["model_audit"] = pd.DataFrame(checks)
    return result
