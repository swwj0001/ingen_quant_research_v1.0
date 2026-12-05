"""Week 5 MLflow attempts and the combined experiment export."""

import os
import sqlite3
from contextlib import closing, contextmanager
from importlib import import_module
from pathlib import Path

import pandas as pd

from ingen_qr.week4.common import DATABASE, atomic_path, stage_lock

EXPERIMENT = "ingen_qr_week5"


@contextmanager
def trial(name: str, metadata: dict, smoke: bool):
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "true"
    mlflow = import_module("mlflow")
    mlflow.set_tracking_uri("sqlite:///" + DATABASE.resolve().as_posix())
    mlflow.set_experiment(EXPERIMENT + ("_smoke" if smoke else ""))
    with (
        stage_lock(DATABASE.parent / "week5_trial_lock.db"),
        mlflow.start_run(
            run_name=name,
            tags={
                "run_kind": "trial",
                "research_only": "true",
                "holdout_locked": "true",
            },
        ),
    ):
        if not smoke:
            with closing(sqlite3.connect(DATABASE)) as connection:
                previous = connection.execute(
                    "SELECT MAX(CAST(p.value AS INTEGER)) FROM params p "
                    "JOIN runs r ON r.run_uuid = p.run_uuid "
                    "JOIN experiments e ON e.experiment_id = r.experiment_id "
                    "WHERE p.key = 'cumulative_trial' AND "
                    "e.name IN ('ingen_qr_week3','ingen_qr_week4','ingen_qr_week5')"
                ).fetchone()[0]
            mlflow.log_param("cumulative_trial", max(1470, previous or 0) + 1)
        mlflow.log_params(metadata)
        yield mlflow


def file_params(path: Path, scenario: dict) -> dict:
    from ingen_qr.evaluation.week3_samples import file_sha256

    return {
        "config_sha256": file_sha256(path),
        **scenario,
        "holdout_start": "2024-01-01",
    }


def export(path: Path) -> None:
    mlflow = import_module("mlflow")
    mlflow.set_tracking_uri("sqlite:///" + DATABASE.resolve().as_posix())
    current = mlflow.search_runs(
        experiment_names=[EXPERIMENT], filter_string="tags.run_kind = 'trial'"
    )
    if current.empty:
        return
    current = (
        current.assign(_trial=current["params.cumulative_trial"].astype(int))
        .sort_values("_trial")
        .drop(columns="_trial")
    )
    prior = pd.read_csv("docs/W04_Experiment_Log.csv")
    cumulative = current["params.cumulative_trial"].astype(int)
    if (
        cumulative.duplicated().any()
        or cumulative.min() <= prior["params.cumulative_trial"].max()
    ):
        raise ValueError("Week 5 trial numbers overlap the frozen experiment history.")
    with atomic_path(path) as temporary:
        pd.concat([prior, current], ignore_index=True).to_csv(temporary, index=False)
