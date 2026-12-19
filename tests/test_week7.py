"""Synthetic-only regression checks for the Week 7 overlay."""

from math import comb

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

from ingen_qr.features.macro import FEATURES
from ingen_qr.features.panel import FIRM_FEATURES
from ingen_qr.week4.text_features import SENTIMENT_CHANGES
from ingen_qr.week7 import reports, research, run, stats
from ingen_qr.week7.evaluation_panel import evaluation_panel
from ingen_qr.week7.paths import dated_exclusions, read
from ingen_qr.week7.portfolios import Opens


def test_seal(tmp_path):
    p = tmp_path / "dates.parquet"
    pd.DataFrame({"date": [pd.Timestamp("2024-01-02")]}).to_parquet(p)
    with pytest.raises(PermissionError):
        read(p)
    with pytest.raises(PermissionError):
        evaluation_panel(None, None, None)
    with pytest.raises(PermissionError):
        run.verify_permit(None)


def test_once(tmp_path):
    p = tmp_path / "stamp"
    run.reserve(p, {"id": 1})
    with pytest.raises(FileExistsError):
        run.reserve(p, {"id": 2})
    assert run.read_json(p) == {"id": 1}


@pytest.mark.parametrize(
    "args", [["holdout"], ["holdout", "--unlock"], ["develop", "--unlock"], ["freeze"]]
)
def test_flags(monkeypatch, args):
    monkeypatch.setattr("sys.argv", ["test", *args])
    with pytest.raises(SystemExit):
        run.main()


def test_issuer():
    d = pd.DataFrame(
        {
            "date": pd.to_datetime(["2019-12-01", "2019-12-01", "2020-01-01"]),
            "ticker": "BBT",
            "cik": [1108134, 42, 1108134],
        }
    )
    assert dated_exclusions(d).tolist() == [True, False, False]


def test_patch():
    x = pd.DataFrame(
        {
            "date": [pd.Timestamp("2012-01-03")],
            "ticker": "A",
            "log_market_cap": np.log(500),
            "shares_outstanding": 50,
        }
    )
    for name in research.VALUE + research.TURN:
        x[name] = 2.0
    patch = x[["date", "ticker"]].assign(old_market_cap=500, new_market_cap=50)
    d = research.correct(x, patch)
    assert np.isclose(d.shares_outstanding.iloc[0], 5)
    assert np.isclose(d.turnover_21d.iloc[0], 20)
    assert np.isclose(d.book_to_market.iloc[0], 20)
    with pytest.raises(AssertionError):
        research.correct(d, patch)


def test_stats():
    x = np.random.default_rng(1).normal(0.01, 0.04, (95, 7))
    assert stats.dsr(x[:, 0], 1, 0.12)[0] > stats.dsr(x[:, 0], 1500, 0.12)[0]
    s = stats.cscv(pd.DataFrame(x), 10)
    assert len(s) == comb(10, 5) and s.months.eq(90).all()
    with pytest.raises(ValueError):
        stats.cscv(pd.DataFrame(x), 5)
    assert np.isnan(stats.dsr(np.ones(30), 20, 0.1)[0])


def test_ablation():
    assert research.features_without(
        ["book_to_market", "unreported_book_to_market", "value_x_term", "x"],
        ["book_to_market", "value_x_term"],
    ) == ["x"]


def inputs():
    rng = np.random.default_rng(40)
    cal = xcals.get_calendar("XNYS", start="2013-01-01", end="2023-12-31")
    dates = pd.DatetimeIndex(
        [
            cal.date_to_session(d, "next")
            for d in pd.date_range("2014-01-01", "2023-11-01", freq="MS")
        ]
    )
    names = ["T" + str(i) for i in range(16)]
    raw = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"]).to_frame(
        index=False
    )
    raw["forecast_at"] = raw.date.dt.tz_localize("UTC") - pd.Timedelta(hours=2)
    raw["available_at"] = raw.forecast_at
    raw["price_at_forecast"] = True
    raw["cik"] = raw.ticker.str.slice(1).astype(int) + 1
    for name in FIRM_FEATURES:
        raw[name] = rng.normal(size=len(raw))
    macro = pd.DataFrame({"date": dates})
    for name in FEATURES:
        macro[name] = rng.normal(size=len(dates))
    macro["risk_free_3m"] = 0.03
    labels = raw[["date", "ticker", "forecast_at"]].copy()
    labels["label_excess_return"] = rng.normal(size=len(labels))
    labels["label_status"] = "ok"
    labels["label_end"] = labels.date + pd.Timedelta(days=28)
    labels["label_available_at"] = labels.label_end.dt.tz_localize("UTC")
    docs = []
    for i, day in enumerate(dates[::3]):
        for cik in range(1, 17):
            docs.append(
                {
                    "cik": cik,
                    "accession": f"{i}_{cik}",
                    "available_at": day.tz_localize("UTC") - pd.Timedelta(days=2),
                    "accepted_utc": day.tz_localize("UTC") - pd.Timedelta(days=4),
                    "form": "10-Q",
                    "items": "",
                    "report_date": str(day.date()),
                    "lm_tone": rng.normal(),
                    "finbert_tone": rng.normal(),
                    "lm_uncertainty": 0,
                    "lm_litigious": 0,
                    "embedding": rng.normal(size=3),
                }
            )
    prices = pd.MultiIndex.from_product(
        [cal.sessions, ["SPY", *names]], names=["date", "ticker"]
    ).to_frame(index=False)
    prices["adjusted_open"] = (
        np.exp(rng.normal(0, 0.01, len(prices)))
        .reshape(-1, 17)
        .cumprod(axis=0)
        .flatten()
        * 100
    )
    prices["adjusted_close"] = prices.adjusted_open.copy()
    return raw, macro, labels, pd.DataFrame(docs), prices


def test_training_and_text():
    raw, macro, labels, docs, _ = inputs()
    raw = raw.head(400)
    meta, x = research.matrices(raw, macro, labels, docs)
    assert len(x) == 400 and len(SENTIMENT_CHANGES) == 6
    assert x.finbert_tone_change_periodic.std() > 0
    args = {
        "random_forest": {"n_estimators": 3, "max_depth": 3},
        "ridge": {},
        "elastic_net": {},
        "lightgbm": {"n_estimators": 3, "verbosity": -1, "n_jobs": 1},
    }
    pred = research.fit_month(
        meta,
        x,
        meta.date.max(),
        args,
        ["ridge", "elastic_net", "random_forest"],
        (meta, x.drop(columns=research.TEXT_COLS)),
    )
    assert len(pred) == 32 and pred.seed_10.notna().sum() == 16
    assert pred.ensemble.dropna().between(0, 1).all()


def test_backtest_and_outputs(tmp_path):
    raw, macro, labels, _, prices = inputs()
    dates = macro.loc[macro.date.dt.year >= 2016, "date"]
    ledger = Opens(prices, dates, macro, False)
    p = labels.loc[
        labels.date.isin(dates), ["date", "ticker", "label_excess_return"]
    ].copy()
    rng = np.random.default_rng(2)
    for col in [
        "rf",
        "text",
        "ols3",
        "ensemble",
        "lightgbm",
        "drop_value",
        "drop_momentum",
        *[f"seed_{i}" for i in range(2, 11)],
    ]:
        p[col] = rng.normal(size=len(p))
    score = p.pivot(index="date", columns="ticker", values="rf")
    gross = ledger.run(score, 0)
    net = ledger.run(score, 10, True)
    assert net.turnover.iloc[1:3].eq(0).all() and net.fee.iloc[0] > 0
    assert gross.net.iloc[0] > net.net.iloc[0]
    df = pd.concat(
        [
            p.assign(universe="core"),
            p[["date", "ticker", "label_excess_return", "rf", "ols3"]].assign(
                universe="thematic"
            ),
        ],
        ignore_index=True,
    )
    t = reports.report(df, prices, macro, raw, raw[["log_market_cap"]], tmp_path, 1500)
    assert np.isfinite(t.dsr).all()
    assert "rf_50bps" in set(t.scenario)
    assert len(pd.read_csv(tmp_path / "hypotheses.csv")) == 3
    assert len(pd.read_csv(tmp_path / "cscv.csv")) == 252
    reports.figures(tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 3


def test_private_outputs(monkeypatch, tmp_path):
    from zipfile import ZipFile

    monkeypatch.setattr(run, "ROOT", tmp_path)
    d = tmp_path / "audit"
    d.mkdir()
    for name in [
        ".env",
        "secret.parquet",
        "h3_before_after.csv",
        "old.md",
        "trial_ledger.csv",
    ]:
        (d / name).write_bytes(b"hello")
    run.bundle(d)
    with ZipFile(tmp_path / "W07_Audit_Results.zip") as z:
        assert z.namelist() == ["h3_before_after.csv"]


def test_reopening(monkeypatch, tmp_path):
    marker = tmp_path / "opened.json"
    marker.touch()
    monkeypatch.setattr(run, "OPENED", marker)
    with pytest.raises(PermissionError):
        run.evaluate()


def test_hypotheses():
    rng = np.random.default_rng(101)
    ic = pd.DataFrame(
        {
            "rf": np.zeros(30),
            "ols3": np.zeros(30),
            "ensemble": rng.normal(0.02, 0.005, 30),
            "text": rng.normal(-0.02, 0.005, 30),
        }
    )
    portfolio = {
        k: pd.DataFrame({"spy": np.zeros(30), "net": rng.normal(mean, 0.01, 30)})
        for k, mean in [("rf", 0.01), ("ols3", -0.01)]
    }
    assert stats.verdict(ic, portfolio).decision.tolist() == [
        "supported",
        "not_supported",
        "supported",
    ]
