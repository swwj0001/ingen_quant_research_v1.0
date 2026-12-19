"""Explicit evaluation-only data path. No dependency on a prebuilt test panel."""

from pathlib import Path

import duckdb
import exchange_calendars as xcals  # type: ignore[import-untyped]
import pandas as pd

from ingen_qr.evaluation.labels import make_labels
from ingen_qr.week4.common import parquet
from ingen_qr.week4.filings import filings_for, retrieve, sec_client
from ingen_qr.week4.sentiment import Scorers, dictionary, nlp_runtime
from ingen_qr.week4.text_pipeline import DOCUMENT_COLUMNS, deduplicate

from .evaluation_panel import evaluation_panel
from .paths import ARCHIVE, DB, DEV, FINAL, SET, TEXT, W2, read


def prerequisites():
    if not DB.is_file():
        raise FileNotFoundError(DB)
    from ingen_qr.week4.filings import soup

    soup(b"<html></html>")
    lex = dictionary(Path(TEXT["dictionary"]))
    device, _, batch = nlp_runtime(TEXT)
    client = sec_client(TEXT, str(FINAL.parent / "edgar_cache"))
    scorer = Scorers({**TEXT, "nlp_device": device, "nlp_batch_size": batch}, lex)
    return client, scorer


def score_filings(raw, client, scorer, permit):
    from .run import verify_permit

    verify_permit(permit)
    calendar = xcals.get_calendar("XNYS", start="2023-10-01", end="2026-11-30")
    data = []
    counts = []
    ciks = sorted(raw.cik.unique())
    for i, cik in enumerate(ciks, 1):
        print(f"Filing scores {i}/{len(ciks)}", flush=True)
        docs = [
            retrieve(
                f,
                client,
                calendar,
                TEXT["minimum_section_words"],
                SET["holdout"]["start"],
                SET["holdout"]["end"],
            )
            for f in filings_for(client, int(cik), "2023-12-25", "2026-09-30")
        ]
        corpus = deduplicate(pd.DataFrame(docs, columns=DOCUMENT_COLUMNS))
        counts.append(
            {"cik": cik, "total": len(corpus), "used": corpus.status.eq("ok").sum()}
        )
        for row in corpus.loc[corpus.status.eq("ok")].to_dict("records"):
            values = scorer.score(row.pop("text"))
            row.pop("sections")
            data.append({**row, **values})
    pd.DataFrame(counts).to_csv(FINAL / "filing_counts.csv", index=False)
    if not data:
        raise ValueError("No new usable filings for H2.")
    added = pd.DataFrame(data)
    added["accession"] = added.cik.astype(str) + ":" + added.accession
    for col in ["accepted_utc", "available_at"]:
        added[col] = pd.to_datetime(added[col], utc=True)
    if added.accession.duplicated().any():
        raise ValueError("Duplicate filings.")
    parquet(added, FINAL / "new_scores.parquet")
    return pd.concat([pd.read_parquet(ARCHIVE), added], ignore_index=True)


def load(permit, client, scorer):
    from .run import verify_permit

    verify_permit(permit)
    with duckdb.connect(str(DB), read_only=True) as con:
        raw, cohort, market, prices, macro = evaluation_panel(con, FINAL, permit)
    labels = make_labels(
        cohort, prices, market, SET["holdout"]["end"], unlock_holdout=True
    )
    docs = score_filings(raw, client, scorer, permit)

    def combine(a, b):
        return pd.concat(
            [
                a[b.columns.intersection(a.columns)],
                b[a.columns.intersection(b.columns)],
            ],
            ignore_index=True,
        )

    history = read(DEV / "corrected_core.parquet")
    return (
        combine(history, raw),
        combine(read(W2 / "macro_conditions.parquet"), macro),
        combine(read(W2 / "labels.parquet"), labels),
        docs,
        prices,
    )
