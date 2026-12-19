"""Shared paths, fingerprints and read-only development inputs."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from ingen_qr.backtest.market import guard_dates, read_development
from ingen_qr.evaluation.week3_samples import file_sha256
from ingen_qr.week4.common import DATABASE, KEYS, WEEK3_REPORT_RUN, config

ROOT = Path("data/week7")
DEV = ROOT / "development"
FINAL = ROOT / "final"
W2 = Path("data/week2")
W3 = Path("data/week3") / WEEK3_REPORT_RUN
W4 = Path("data/week4")
TH = W4 / "thematic"
OLD = Path("data/week5")
FIX = Path("data/week5_corrected")
PATCH = Path("data/week5_h3_share_fix/market_cap_corrections.csv")
LOG = Path("docs/W03_Experiment_Log.csv")
ISSUERS = Path("configs/week7_issuers.csv")
SET = config(Path("configs/week7.yaml"))
W5 = config(Path("configs/week5.yaml"))
TEXT = config(Path("configs/week4_text.yaml"))
ARCHIVE = W4 / "full/filing_scores.parquet"
DB = Path(config(Path("configs/week2.yaml"))["database"])
TAG = "pre-holdout-v0.9"
NOTICE = "For research only. No investment advice."
REQUIRED = [
    PATCH,
    ISSUERS,
    LOG,
    ARCHIVE,
    W3 / "validation_by_fold.csv",
    W3 / "predictions.parquet",
    W4 / "full/firm_month_features.parquet",
    W2 / "reports/benchmark_predictions.csv",
    W2 / "market_first_vintage.parquet",
    *(
        p / (n + ".parquet")
        for p in [W2, TH]
        for n in ["features_raw", "prices_development", "macro_conditions"]
    ),
    W2 / "labels.parquet",
    TH / "label_availability.csv",
    *(
        p / n
        for p in [OLD, FIX]
        for n in [
            "predictions_full.parquet",
            "reports/h3_result.csv",
            "reports/performance_summary.csv",
        ]
    ),
]


def csv(p):
    x = pd.read_csv(p, parse_dates=["date"], float_precision="round_trip")
    guard_dates(x.date, str(p))
    return x


def read(p):
    x = read_development(p)
    if x.date.isna().any():
        raise ValueError(f"Undated rows: {p}")
    return x


def dated_exclusions(df):
    period = df.date.dt.to_period("M")
    mask = pd.Series(False, index=df.index)
    for row in pd.read_csv(ISSUERS).itertuples():
        mask |= (
            df.ticker.eq(row.ticker)
            & df.cik.astype("Int64").eq(row.cik)
            & period.between(pd.Period(row.first_month), pd.Period(row.last_month))
        ).fillna(False)
    return mask


def hashes(paths):
    return {p.as_posix(): file_sha256(p) for p in sorted(paths)}


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()


def sources():
    return hashes(
        [
            *REQUIRED,
            *(W4 / "incremental/rf_sentiment_change").glob("*/predictions.parquet"),
            *Path("data").glob("week6*/tables/h3_comparison.csv"),
            *Path("data").glob("week6*/tables/model_audit.csv"),
            *Path("src/ingen_qr").rglob("*.py"),
            *Path("configs").glob("*.yaml"),
            Path("scripts/run_week7.py"),
            Path("uv.lock"),
            Path("pyproject.toml"),
        ]
    )


def previous_trials():
    with closing(
        sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        trials = pd.read_sql_query(
            """SELECT r.run_uuid run_id,e.name experiment,r.status,
             CAST(p.value AS INTEGER) number FROM runs r JOIN experiments e USING(experiment_id)
             JOIN tags t ON t.run_uuid=r.run_uuid AND t.key='run_kind' AND t.value='trial'
             LEFT JOIN params p ON p.run_uuid=r.run_uuid AND p.key='cumulative_trial'
             WHERE e.name IN ('ingen_qr_week3','ingen_qr_week4','ingen_qr_week5','ingen_qr_week6','ingen_qr_week7')
             ORDER BY r.start_time,r.run_uuid""",
            db,
        )
    logged = pd.read_csv(LOG)
    ids = set(logged.loc[logged["tags.run_kind"].eq("trial"), "run_id"])
    if not ids.issubset(set(trials.run_id)):
        raise ValueError("MLflow database does not match the archived Week 3 trials.")
    return trials


def preflight():
    missing = [str(p) for p in [*REQUIRED, DATABASE] if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing local development inputs:\n" + "\n".join(missing)
        )
    if (
        SET["seeds"] != list(range(1, 11))
        or W5["cost"]["flat_bps"] != 10
        or W5["construction"]["top_fraction"] != 0.2
    ):
        raise ValueError("Inconsistent H3 or seed specification.")
    if SET["holdout"]["start"] != "2024-01-01" or SET["holdout"]["end"] != "2026-09-30":
        raise ValueError("Invalid sealed period.")
    if pd.Period(SET["last"]) > pd.Period("2023-11"):
        raise ValueError("Invalid development endpoint.")
    print(
        f"MLflow development trials: {len(previous_trials())}. Holdout locked.",
        flush=True,
    )


def align(keys, frame):
    result = keys[KEYS].merge(
        frame, on=KEYS, how="left", validate="one_to_one", indicator=True
    )
    if not result.pop("_merge").eq("both").all():
        raise ValueError("Unmatched date/ticker.")
    return result
