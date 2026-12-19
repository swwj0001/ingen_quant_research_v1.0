"""Stage orchestration. Only the explicit, tagged final command can read the sealed period."""

import argparse
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ingen_qr.week4.common import parquet, read_json, stage_lock, write_json

from .paths import (
    DATABASE,
    DEV,
    FINAL,
    NOTICE,
    ROOT,
    SET,
    TAG,
    TEXT,
    TH,
    W2,
    digest,
    hashes,
    preflight,
    previous_trials,
    read,
    sources,
)
from .reports import compare, figures, historical, report
from .research import TEXT_COLS, development, fit_month, forecast, matrices, options

PERMIT = object()
OPENED = ROOT / "opened.json"
FREEZE = ROOT / "freeze.json"
PLAN = DEV / "plan.json"
EXPERIMENT = "ingen_qr_week7"


def now():
    return datetime.now(UTC).isoformat()


def hardware(start):
    return {
        "seconds": round(time.monotonic() - start, 2),
        "cpu": platform.processor() or platform.machine(),
        "cpus": os.cpu_count(),
        "system": platform.platform(),
        "python": platform.python_version(),
        "timestamp": now(),
        "notice": NOTICE,
    }


def tracker():
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "true"
    import mlflow

    mlflow.set_tracking_uri("sqlite:///" + DATABASE.resolve().as_posix())
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


@contextmanager
def tracking(kind, signature, record=True):
    if not record:
        yield None
        return
    m = tracker()
    with m.start_run(
        run_name=kind,
        tags={
            "run_kind": kind,
            "research_only": "true",
            "holdout_locked": str(kind != "sealed_evaluation").lower(),
        },
    ) as r:
        m.log_params(
            {
                "input_sha256": signature,
                "config_sha256": digest(SET),
                "split_sha256": digest(
                    [SET["first"], SET["last"], SET["holdout"], signature]
                ),
            }
        )
        yield r.info.run_id


def model_plan(x, params, members):
    return {
        "notice": NOTICE,
        "settings": SET,
        "firm_columns": [c for c in x if c not in TEXT_COLS],
        "text_columns": TEXT_COLS,
        "annual_options": params,
        "ensemble_members": members,
        "final_ensemble": members[SET["last"]],
        "final_model_options": params["2023"],
        "benchmark": "OLS-3",
        "portfolio": "RF top quintile; equal weights; SPY; 10 bps per side",
        "size": "log(raw_close * split-adjusted shares outstanding)",
        "pipeline": "rank per date after dated issuer exclusions and revised shares; exclude missing endpoints only from scoring and training",
    }


def bundle(out):
    from zipfile import ZIP_DEFLATED, ZipFile

    from ingen_qr.week4.common import atomic_path

    target = ROOT / ("W07_" + out.name.title() + "_Results.zip")
    with atomic_path(target) as temp, ZipFile(temp, "w", ZIP_DEFLATED) as archive:
        for item in sorted(out.iterdir()):
            if (
                item.suffix == ".png"
                or (
                    item.suffix == ".csv"
                    and item.name
                    not in {
                        "trial_ledger.csv",
                        "prior_trials.csv",
                        "filing_counts.csv",
                    }
                )
                or item.name in {"complete.json", "plan.json"}
            ):
                archive.write(item, item.name)
    print(f"Results: {target}", flush=True)


def audit_history(out):
    from .paths import FIX, OLD

    values = []
    for label, folder in [("original", OLD), ("share_corrected", FIX)]:
        frame = pd.read_csv(folder / "reports/h3_result.csv")
        values.append(frame.assign(stage=label))
    pd.concat(values, ignore_index=True).to_csv(
        out / "h3_before_after.csv", index=False
    )
    from .reports import compare_portfolios

    compare_portfolios(out)
    bundle(out)


def audit(out):
    out.mkdir(parents=True, exist_ok=True)
    params, members = options()
    print("Checking share changes and dated issuer mappings.", flush=True)
    raw, macro, labels, docs, theme, tm, tl = development(out)
    print(f"Development rows: {len(raw):,}. Filing scores: {len(docs):,}.", flush=True)
    if len(raw) == 0 or len(docs) == 0:
        raise ValueError("Development inputs are empty.")
    return params, members, raw, macro, labels, docs, theme, tm, tl


def market():
    prices = pd.concat(
        [read(p / "prices_development.parquet") for p in [W2, TH]], ignore_index=True
    )
    return prices.drop_duplicates(["ticker", "date"])


def trial_count(pred, signature, out, run_id):
    m = tracker()
    previous = previous_trials()
    next_number = max(len(previous), int(previous.number.fillna(0).max()))
    candidates = [
        k
        for k in pred.columns
        if k not in ["date", "ticker", "label_excess_return", "universe"]
    ]
    names = (
        candidates
        + ["thematic_rf", "thematic_ols3"]
        + [
            f"{k}_{s}"
            for k in ["rf", "ols3"]
            for s in ["0bps", "25bps", "50bps", "quarterly", *SET["starts"]]
        ]
    )
    for name in names:
        next_number += 1
        with m.start_run(
            run_name=name,
            nested=True,
            tags={
                "run_kind": "trial",
                "research_only": "true",
                "holdout_locked": "true",
            },
        ):
            m.log_params(
                {
                    "scenario": name,
                    "cumulative_trial": next_number,
                    "development_run": run_id,
                    "input_sha256": signature,
                    "split_sha256": digest([signature, SET["first"], SET["last"]]),
                    "config_sha256": digest(SET),
                }
            )
    current = previous_trials()
    current.to_csv(out / "trial_ledger.csv", index=False)
    return max(len(current), int(current.number.max()))


def run_development(mode, out=DEV, replay_count=None):
    start = time.monotonic()
    record = replay_count is None
    fingerprint = sources()
    sig = digest(fingerprint)
    if record and (FREEZE.exists() or OPENED.exists()):
        raise PermissionError("Frozen project. Use reproduce in a separate directory.")
    if mode == "audit":
        out = ROOT / "audit"
        audit(out)
        previous_trials().to_csv(out / "prior_trials.csv", index=False)
        audit_history(out)
        print("Share and issuer audit complete. Holdout locked.")
        return
    if mode == "smoke":
        out = ROOT / "smoke"
    state = out / "inputs.json"
    if state.exists() and read_json(state) != fingerprint:
        raise RuntimeError(
            f"Changed inputs or code. Preserve {out} under a new name before starting a new development run."
        )
    write_json(fingerprint, state)
    if record and (out / "complete.json").exists():
        print("Already complete. No experiments repeated.")
        return
    with tracking(mode, sig, record) as run_id:
        params, members, raw, macro, labels, docs, theme, tm, tl = audit(out)
        if mode == "smoke":
            # Exercise actual model constructors on a reduced history.
            selected = raw.date.between("2014-01-01", "2016-01-31")
            raw = raw.loc[selected].reset_index(drop=True)
            docs = docs.loc[
                docs.cik.isin(raw.cik)
                & (
                    pd.to_datetime(docs.available_at, utc=True)
                    < pd.Timestamp("2016-02-01", tz="UTC")
                )
            ]
            theme = theme.loc[
                theme.date.between("2015-10-01", "2016-01-31")
            ].reset_index(drop=True)
        print("Building forecast-time features.", flush=True)
        meta, x = matrices(raw, macro, labels, docs)
        thematic = matrices(theme, tm, tl)
        plan = model_plan(x, params, members)
        write_json(plan, out / "plan.json")
        if mode == "smoke":
            for value in params["2016"].values():
                if "n_estimators" in value:
                    value["n_estimators"] = 3
            pred = fit_month(
                meta, x, meta.date.max(), params["2016"], members["2016-01"], thematic
            )
            parquet(pred, out / "smoke.parquet")
            print("Smoke passed. No final data loaded.")
            return
        pred = forecast(meta, x, params, members, out, thematic)
        parquet(pred, out / "scores.parquet")
        historical(pred, out)
        if record:
            tracker().log_artifact(str(out / "folds.csv"))
        trials = trial_count(pred, sig, out, run_id) if record else replay_count
        table = report(pred, market(), macro, meta, x, out, trials)
        compare(out)
        figures(out)
        if record:
            m = tracker()
            m.log_metrics(
                {
                    "trial_count": trials,
                    "net_ir_rf": float(table.set_index("scenario").loc["rf", "ir"]),
                }
            )
            for name in [
                "plan.json",
                "robustness.csv",
                "hypotheses.csv",
                "multiple_testing.csv",
                "trial_ledger.csv",
            ]:
                m.log_artifact(str(out / name))
        write_json(
            dict(**hardware(start), input_sha256=sig, run_id=run_id, trials=trials),
            out / "complete.json",
        )
        if record:
            bundle(out)
        print(f"Development complete: {out}. Holdout locked.", flush=True)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def clean_head():
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise PermissionError(
            "Commit the reviewed code and configuration before freezing. Keep all data and secrets ignored."
        )
    return git("rev-parse", "HEAD")


def locked_inputs():
    items = [
        DEV / n
        for n in [
            "complete.json",
            "inputs.json",
            "plan.json",
            "scores.parquet",
            "corrected_core.parquet",
            "multiple_testing.csv",
            "robustness.csv",
            "hypotheses.csv",
            "trial_ledger.csv",
        ]
    ]
    return hashes([*items, Path(TEXT["dictionary"])])


def reserve(path, record):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2)
        f.flush()
        os.fsync(f.fileno())


def verify_permit(token):
    if (
        token is not PERMIT
        or not OPENED.is_file()
        or (FINAL / "complete.json").exists()
    ):
        raise PermissionError("Sealed evaluation is not authorized.")


def verify_dev():
    if sources() != read_json(DEV / "inputs.json"):
        raise PermissionError("Development inputs or source files changed.")
    ledger = pd.read_csv(DEV / "trial_ledger.csv")
    if set(previous_trials().run_id) != set(ledger.run_id):
        raise PermissionError("Trial history changed after development.")
    if read_json(PLAN)["settings"] != SET:
        raise PermissionError("Review the plan before freezing.")


def freeze():
    if OPENED.exists() or FREEZE.exists():
        raise PermissionError("A freeze or evaluation already exists.")
    head = clean_head()
    verify_dev()
    fingerprint = locked_inputs()
    if git("tag", "-l", TAG):
        raise PermissionError("Pre-holdout tag already exists.")
    stamp = now()
    git(
        "tag",
        "-a",
        TAG,
        "-m",
        f"Reviewed pre-holdout freeze {stamp} {digest(fingerprint)}",
        head,
    )
    reserve(
        FREEZE, {"head": head, "timestamp": stamp, "tag": TAG, "files": fingerprint}
    )
    print("Frozen locally. Evaluation has not started.")


def evaluate():
    if OPENED.exists() or FINAL.exists():
        raise PermissionError("An evaluation was already attempted.")
    freeze_info = read_json(FREEZE)
    head = clean_head()
    if head != freeze_info["head"] or head != git("rev-list", "-1", TAG):
        raise PermissionError("Tag and commit disagree.")
    verify_dev()
    if locked_inputs() != freeze_info["files"] or digest(
        freeze_info["files"]
    ) not in git("tag", "-l", TAG, "--format=%(contents)"):
        raise PermissionError("Frozen input mismatch.")
    from . import final_data

    m = tracker()
    runs = m.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string="tags.run_kind = 'sealed_evaluation'",
    )
    if len(runs):
        raise PermissionError("An earlier MLflow evaluation exists.")
    plan = read_json(PLAN)
    stats = pd.read_csv(DEV / "multiple_testing.csv").iloc[0]
    client, scorer = final_data.prerequisites()
    start = time.monotonic()
    with tracking("sealed_evaluation", digest(freeze_info)) as run_id:
        stamp = now()
        reserve(
            OPENED, {"timestamp": stamp, "run_id": run_id, "commit": head, "tag": TAG}
        )
        FINAL.mkdir()
        m.log_params(
            {
                "commit": head,
                "opened_utc": stamp,
                "tag": TAG,
                "trials": int(stats.trials),
            }
        )
        m.log_artifact(str(OPENED))
        m.log_artifact(str(FREEZE))
        raw, macro, labels, docs, prices = final_data.load(PERMIT, client, scorer)
        meta, x = matrices(raw, macro, labels, docs)
        if list(x) != plan["firm_columns"] + plan["text_columns"]:
            raise ValueError("Column mismatch.")
        scores = forecast(
            meta, x, plan["annual_options"], plan["ensemble_members"], FINAL
        )
        parquet(scores, FINAL / "scores.parquet")
        report(
            scores,
            prices,
            macro,
            meta,
            x,
            FINAL,
            int(stats.trials),
            float(stats.monthly_sharpe_sd),
        )
        figures(FINAL)
        m.log_artifact(str(FINAL / "folds.csv"))
        for name in ["hypotheses", "robustness"]:
            pd.concat(
                [
                    pd.read_csv(folder / (name + ".csv")).assign(period=folder.name)
                    for folder in [DEV, FINAL]
                ]
            ).to_csv(FINAL / (name + "_comparison.csv"), index=False)
            m.log_artifact(str(FINAL / (name + "_comparison.csv")))
        write_json(
            dict(**hardware(start), run_id=run_id, commit=head), FINAL / "complete.json"
        )
        bundle(FINAL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=[
            "check",
            "audit",
            "smoke",
            "develop",
            "freeze",
            "holdout",
            "figures",
            "reproduce",
            "snapshot",
        ],
    )
    parser.add_argument("--unlock", action="store_true")
    parser.add_argument("--confirm", default="")
    a = parser.parse_args()
    if a.mode == "holdout" and not (a.unlock and a.confirm == "RUN-ONCE"):
        parser.error("Explicit unlock and confirmation required.")
    if a.mode == "freeze" and a.confirm != "FREEZE":
        parser.error("Review the development plan before freezing.")
    if a.mode not in ["holdout", "freeze"] and (a.unlock or a.confirm):
        parser.error("Unexpected unlock or confirmation.")
    print(NOTICE, flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

    with stage_lock(ROOT / "stage.db"), threadpool_limits(limits=1, user_api="blas"):
        if a.mode in ["snapshot", "reproduce"]:
            from .replay import reproduce, snapshot

            return snapshot() if a.mode == "snapshot" else reproduce()
        if a.mode == "figures":
            figures(DEV)
            if (FINAL / "complete.json").is_file():
                figures(FINAL)
            return
        preflight()
        if a.mode == "check":
            options()
            print(
                "Week 7 input files and historical model settings verified. Holdout locked."
            )
            return
        if a.mode == "freeze":
            return freeze()
        if a.mode == "holdout":
            return evaluate()
        run_development(a.mode)
