"""Rebuild archived development market caps using the verified SEC filings."""

import duckdb
import numpy as np
import pandas as pd

from ingen_qr.data.storage import as_of
from ingen_qr.features.financial import financial_features
from ingen_qr.features.share_corrections import SHARE_CORRECTIONS


def corrected_caps(panel, facts, prices, cutoff):
    corrected = panel["log_market_cap"].copy()
    by_cik = {int(cik): group for cik, group in facts.groupby("cik")}
    for row in panel.itertuples():
        if pd.isna(row.log_market_cap):
            continue
        group = by_cik.get(int(row.cik))
        if group is None:
            continue
        group = group.loc[pd.to_datetime(group["end"]).eq(row.shares_date)]
        if group.empty:
            continue
        values, _, details = financial_features(
            group, prices[row.Index], row.Index, cutoff
        )
        new_cap = values["log_market_cap"]
        ratio = details["shares_outstanding"] / row.shares_outstanding
        expected = row.log_market_cap + np.log(ratio)
        if not np.isclose(new_cap, expected, rtol=0, atol=1e-9):
            raise ValueError(f"{row.Index} at {cutoff}: rebuilt prices disagree.")
        corrected.loc[row.Index] = new_cap
    return corrected


def rebuild_caps(core, prices, market, database, first_entry, last_entry):
    core["cik"] = core["cik"].astype("Int64")
    core["shares_date"] = pd.to_datetime(core["shares_date"])
    keys = {(int(cik), pd.Timestamp(day)) for cik, _, day, _, _ in SHARE_CORRECTIONS}
    candidate = core.loc[
        core["price_at_forecast"]
        & core["date"].between(first_entry, last_entry)
        & pd.MultiIndex.from_frame(core[["cik", "shares_date"]]).isin(keys)
    ]
    if candidate.empty:
        raise ValueError("No archived market caps matched the verified filing dates.")
    tickers = candidate["ticker"].unique()
    stock_prices = prices.loc[prices["ticker"].isin(tickers)].copy()
    available_at = stock_prices["available_at"]
    stock_prices["available_at"] = pd.to_datetime(available_at, utc=True)
    prices_by_ticker = dict(tuple(stock_prices.groupby("ticker")))

    with duckdb.connect(str(database), read_only=True) as source:
        selected_keys = candidate[["cik", "shares_date"]].drop_duplicates()
        source.register("share_keys", selected_keys)
        facts = source.execute(
            "SELECT f.* FROM company_facts f JOIN share_keys k ON f.cik = k.cik "
            'AND f."end" = k.shares_date WHERE f."start" IS NULL AND f.unit = ? '
            "AND f.tag IN (?, ?) AND f.available_at < ?::TIMESTAMPTZ",
            [
                "shares",
                "EntityCommonStockSharesOutstanding",
                "CommonStockSharesOutstanding",
                "2024-01-01T00:00:00Z",
            ],
        ).df()

    changes = []
    with duckdb.connect() as snapshot:
        snapshot.register("company_facts", facts)
        for date in sorted(candidate["date"].unique()):
            keep = core["date"].eq(date) & core["price_at_forecast"]
            month = core.loc[keep].set_index("ticker")
            _, cutoff = market.cutoff(date)
            available = as_of(snapshot, "company_facts", cutoff.isoformat())
            updated = corrected_caps(month, available, prices_by_ticker, cutoff)
            old = month["log_market_cap"]
            changed = ~np.isclose(old, updated, rtol=0, atol=1e-9, equal_nan=True)
            changes.append(
                pd.DataFrame(
                    {
                        "old_market_cap": np.exp(old[changed]),
                        "new_market_cap": np.exp(updated[changed]),
                    }
                )
                .reset_index()
                .assign(date=date)
            )
            core.loc[keep, "log_market_cap"] = updated.reindex(
                core.loc[keep, "ticker"]
            ).to_numpy()
    result = pd.concat(changes, ignore_index=True)
    if result.empty:
        raise ValueError("No archived caps matched the verified corrections.")
    return result[["date", "ticker", "old_market_cap", "new_market_cap"]]
