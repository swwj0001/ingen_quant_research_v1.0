# mypy: disable-error-code=import-untyped

"""Development-only market data, XNYS sessions and forecast-known trading inputs."""

from pathlib import Path
from typing import Any

import duckdb
import exchange_calendars as xcals
import numpy as np
import pandas as pd

from ingen_qr.data.factors import FACTORS
from ingen_qr.evaluation.splitters import HOLDOUT_START

PRICE_FIELDS = (
    "adjusted_open",
    "adjusted_close",
    "raw_close",
    "raw_high",
    "raw_low",
    "split_ratio",
    "available_at",
)


def guard_dates(dates, source: str) -> None:
    values = pd.DatetimeIndex(dates)
    cutoff = HOLDOUT_START.tz_localize(values.tz)
    if (values >= cutoff).any():
        raise PermissionError(f"Sealed holdout date in {source}: {values.max()}.")


def read_development(path: Path, columns=None) -> pd.DataFrame:
    dates = pd.read_parquet(path, columns=["date"])
    guard_dates(pd.to_datetime(dates["date"]), str(path))
    frame = pd.read_parquet(path, columns=columns)
    frame["date"] = pd.to_datetime(frame["date"]).dt.tz_localize(None)
    return frame


def read_factors(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    with duckdb.connect(str(path), read_only=True) as connection:
        rows = connection.execute(
            f"SELECT date, {', '.join(FACTORS)} FROM factors "
            "WHERE date < ?::DATE ORDER BY date",
            [HOLDOUT_START.date()],
        ).df()
    guard_dates(rows["date"], str(path))
    return rows.set_index("date").astype(float)


def corwin_schultz(high: pd.DataFrame, low: pd.DataFrame, splits: pd.DataFrame):
    """One spread estimate per adjacent session pair; skip split boundaries."""
    high = high.where(high > 0)
    low = low.where((low > 0) & (low <= high))
    one_day = pd.DataFrame(
        np.log(high / low) ** 2, index=high.index, columns=high.columns
    )
    beta = one_day + one_day.shift()
    high_two = high.where(high >= high.shift(), high.shift())
    low_two = low.where(low <= low.shift(), low.shift())
    gamma = np.log(high_two / low_two) ** 2
    denominator = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = ((np.sqrt(2.0 * beta) - np.sqrt(beta)) / denominator) - np.sqrt(
        gamma / denominator
    )
    return (2.0 * np.tanh(alpha.clip(lower=0.0) / 2.0)).where(splits.eq(1.0))


class Market:
    """Wide price matrices indexed on the actual exchange calendar."""

    def __init__(self, prices: pd.DataFrame):
        guard_dates(prices["date"], "market prices")
        self.calendar = xcals.get_calendar(
            "XNYS",
            start=prices["date"].min(),
            end=HOLDOUT_START - pd.Timedelta(days=1),
        )
        self.schedule = self.calendar.schedule.loc[:"2023-12-31"]
        self.sessions = pd.DatetimeIndex(self.schedule.index)
        self.tickers = pd.Index(sorted(prices["ticker"].astype(str).unique()))
        self.fields = {
            name: prices.pivot(index="date", columns="ticker", values=name).reindex(
                index=self.sessions, columns=self.tickers
            )
            for name in PRICE_FIELDS
        }
        self.fields["available_at"] = self.fields["available_at"].apply(
            pd.to_datetime, utc=True
        )

    def entry(self, month: pd.Period) -> pd.Timestamp:
        guard_dates([month.start_time], "rebalance month")
        return pd.Timestamp(self.calendar.date_to_session(month.start_time, "next"))

    def cutoff(self, entry: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        previous = self.calendar.previous_session(entry)
        return previous, self.calendar.session_close(previous) + pd.Timedelta(hours=1)

    def history(
        self, entry: pd.Timestamp, names: pd.Index, window: int
    ) -> pd.DataFrame:
        origin, cutoff = self.cutoff(entry)
        closes = (
            self.fields["adjusted_close"]
            .loc[:origin]
            .tail(window + 1)
            .reindex(columns=names)
        )
        available = self.fields["available_at"].reindex_like(closes)
        return (
            closes.where(available.apply(lambda column: column.le(cutoff)))
            .pct_change(fill_method=None)
            .tail(window)
        )

    def spreads(
        self, entry: pd.Timestamp, names: pd.Index, cost: dict[str, Any]
    ) -> pd.Series:
        origin, cutoff = self.cutoff(entry)
        high = self.fields["raw_high"].loc[:origin].tail(cost["spread_window"])
        high = high.reindex(columns=names)
        known = (
            self.fields["available_at"]
            .reindex_like(high)
            .apply(lambda column: column.le(cutoff))
        )
        low = self.fields["raw_low"].reindex_like(high)
        splits = self.fields["split_ratio"].reindex_like(high)
        spread = corwin_schultz(high.where(known), low.where(known), splits)
        return (spread.mean() / 2.0).clip(upper=cost["half_spread_cap_bps"] / 1e4)


def cash_rates(path: Path, market: Market, entries: pd.DatetimeIndex) -> pd.Series:
    source = read_development(path)
    source = source.loc[source["series_id"].eq("DGS3MO")].sort_values("date")
    known = pd.to_datetime(source["available_at"], utc=True)
    rates = {}
    for entry in entries:
        rows = source.loc[known.le(market.cutoff(entry)[1]), "value"]
        if rows.empty:
            raise ValueError(f"No forecast-known DGS3MO at {entry.date()} in {path}.")
        rates[entry] = float(rows.iloc[-1])
    return pd.Series(rates, dtype=float)
