# mypy: disable-error-code=import-untyped

"""Monthly execution with independent open/close ledgers by cost view."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ingen_qr.backtest.market import Market, guard_dates

VIEWS = ["gross", "net_flat", "net_full"]
CASH = "__CASH__"
EVENT_COLUMNS = {
    "exit_events": ["date", "ticker", "last_price_date", "weight", "haircut_effect"],
    "stale_prices": ["date", "ticker", "last_price_date", "weight"],
    "untradeable_events": ["date", "ticker", "side", "unfilled_weight"],
    "extreme_returns": ["date", "ticker", "raw_return", "adjusted_return", "weight"],
    "corporate_action_check": [
        "date",
        "ticker",
        "split_ratio",
        "adjusted_return",
        "exception",
    ],
}


@dataclass
class Result:
    monthly: pd.DataFrame
    daily: pd.DataFrame
    nav: pd.DataFrame
    weights: pd.DataFrame
    costs: pd.DataFrame
    events: dict[str, pd.DataFrame]


def cost_rates(
    traded: np.ndarray,
    amihud: np.ndarray,
    spread: np.ndarray,
    nav: float,
    settings: dict[str, Any],
) -> tuple[np.ndarray, int, int]:
    """Per-dollar full costs based on the scenario's fixed paper AUM."""
    active = traded != 0.0
    missing_amihud = active & ~np.isfinite(amihud)
    missing_spread = active & ~np.isfinite(spread)
    amihud = np.where(np.isfinite(amihud), amihud, np.nanmedian(amihud))
    spread = np.where(np.isfinite(spread), spread, np.nanmedian(spread))
    if not np.isfinite(amihud[active]).all() or not np.isfinite(spread[active]).all():
        raise ValueError(
            "No forecast-known cross-sectional cost proxy for this rebalance."
        )
    dollars = np.abs(traded) / nav * settings["paper_aum"]
    impact = np.minimum(
        settings["impact_cap_bps"] / 1e4,
        settings["impact_multiplier"] * amihud * dollars / 1e6,
    )
    rates = np.where(active, settings["flat_bps"] / 1e4 + spread + impact, 0.0)
    return rates, int(missing_amihud.sum()), int(missing_spread.sum())


def fill_orders(
    orders: np.ndarray,
    cash: float,
    nav: float,
    view: str,
    proxy: pd.DataFrame | None,
    cost: dict[str, Any],
    long_only: bool,
) -> tuple[np.ndarray, float, int, int]:
    """Size one ledger's buys using its own sell proceeds and trade fees."""
    flat = 0.0 if view == "gross" else cost["flat_bps"] / 1e4

    def fee(trades: np.ndarray) -> tuple[float, int, int]:
        if proxy is None or not trades.any():
            return float(np.abs(trades).sum()) * flat, 0, 0
        rates, amihud_missing, spread_missing = cost_rates(
            trades,
            proxy["amihud"].to_numpy(dtype=float),
            proxy["half_spread"].to_numpy(dtype=float),
            nav,
            cost,
        )
        return float(np.abs(trades) @ rates), amihud_missing, spread_missing

    buys = np.maximum(orders, 0.0)
    sells = np.minimum(orders, 0.0)
    if long_only and buys.any():
        budget = max(cash - float(sells.sum()) - fee(sells)[0], 0.0)
        required = float(buys.sum()) + fee(buys)[0]
        if required > budget:
            if not budget or proxy is None:
                buys *= budget / required
            else:

                def shortfall(scale: float) -> float:
                    scaled = buys * scale
                    return float(scaled.sum()) + fee(scaled)[0] - budget

                buys *= brentq(shortfall, 0.0, 1.0, xtol=1e-14)
    fills = buys + sells
    return fills, *fee(fills)


def run_engine(
    market: Market,
    entries: pd.DatetimeIndex,
    terminal: pd.Timestamp,
    target: Callable[[pd.Timestamp, pd.Series, bool], pd.Series | None],
    cash_rates: pd.Series,
    proxies: dict[pd.Timestamp, pd.DataFrame],
    cost: dict[str, Any],
    execution: dict[str, Any],
    *,
    haircut: float,
    long_only: bool = True,
    charge: bool = True,
) -> Result:
    """Apply the same forecast target to separate holdings, cash and NAV."""
    guard_dates([*entries, terminal], "execution checkpoints")
    names = market.tickers
    sessions = market.sessions
    start, end = sessions.get_indexer(pd.DatetimeIndex([entries[0], terminal])).tolist()
    if not 0 < start < end:
        raise ValueError(
            "Rebalance endpoints need an earlier close and a later XNYS open."
        )
    opens = market.fields["adjusted_open"].to_numpy(dtype=float)
    closes = market.fields["adjusted_close"].to_numpy(dtype=float)
    raw = market.fields["raw_close"].to_numpy(dtype=float)
    splits = market.fields["split_ratio"].to_numpy(dtype=float)
    times = market.schedule
    entry_set = set(entries)
    units = np.zeros((len(VIEWS), len(names)))
    historical = np.isfinite(closes[:start]) & (closes[:start] > 0)
    last_seen = np.where(historical, np.arange(start)[:, None], -1).max(axis=0)
    last_close = np.where(last_seen >= 0, closes[last_seen, np.arange(len(names))], 0.0)
    mark = last_close.copy()
    cash = np.ones(len(VIEWS))
    rate, previous_gross = 0.0, 1.0
    last_time = pd.Timestamp(times.iloc[start - 1]["close"])
    nav_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    events: dict[str, list[dict[str, Any]]] = {name: [] for name in EVENT_COLUMNS}
    pnl = np.zeros_like(units)
    cash_pnl = np.zeros(len(VIEWS))
    prev_open_nav = cash.copy()
    reconciliation = []
    tolerance = execution["reconciliation_tolerance"]

    def value() -> np.ndarray:
        return cash + units @ mark

    def accrue(timestamp: pd.Timestamp) -> None:
        nonlocal last_time
        factor = rate * (timestamp - last_time).total_seconds() / (365.0 * 86400.0)
        interest = cash * factor
        cash[:] += interest
        cash_pnl[:] += interest
        last_time = timestamp

    def mark_at(price: np.ndarray) -> None:
        nonlocal mark
        observed = np.isfinite(price) & (price > 0)
        next_mark = np.where(observed, price, mark)
        pnl[:] += units * (next_mark - mark)
        mark = next_mark

    def snapshot(date, point: Literal["close", "open_pre"]) -> None:
        totals = value()
        if np.any(totals <= 0):
            raise ValueError(f"Nonpositive NAV at {point} on {date.date()}.")
        nav_rows.append({"date": date, "checkpoint": point, **dict(zip(VIEWS, totals))})

    snapshot(sessions[start - 1], "close")
    for i in range(start, end + 1):
        date = sessions[i]
        opening = opens[i]
        rebalance = date in entry_set
        if rebalance:
            print(f"  {date:%Y-%m} rebalance", flush=True)
            prior = units[0] * mark / previous_gross
            wanted = target(
                date, pd.Series(prior, index=names).loc[prior != 0], i == start
            )
        accrue(pd.Timestamp(times.iloc[i]["open"]))
        if rebalance or i == end:
            mark_at(np.where(np.isfinite(opening) & (opening > 0), opening, last_close))
            snapshot(date, "open_pre")
            nav_before = value()
            if i > start:
                expected = pnl.sum(axis=1) + cash_pnl
                error = np.abs((nav_before - prev_open_nav) - expected)
                if np.any(error > tolerance):
                    raise ArithmeticError(
                        f"Open-to-open holdings reconciliation failed on {date}."
                    )
                reconciliation.append(error)
            prev_open_nav = nav_before
            pnl[:] = 0.0
            cash_pnl[:] = 0.0
        if i == end:
            break

        if rebalance:
            rate = float(cash_rates.loc[date])
            tradable = np.isfinite(opening) & (opening > 0)
            stale = ~tradable & (i - 1 - last_seen >= execution["stale_sessions"])
            shared_target = (
                wanted.reindex(names, fill_value=0.0).to_numpy(dtype=float)
                if wanted is not None
                else None
            )
            for k, view in enumerate(VIEWS):
                before = float(prev_open_nav[k])
                held_stale = stale & (units[k] != 0.0)
                for j in np.flatnonzero(held_stale):
                    old_value = units[k, j] * last_close[j]
                    loss = old_value * haircut
                    cash[k] += old_value - loss
                    pnl[k, j] -= loss
                    events["exit_events"].append(
                        {
                            "date": date,
                            "view": view,
                            "ticker": names[j],
                            "last_price_date": sessions[last_seen[j]],
                            "weight": old_value / before,
                            "haircut_effect": -loss / before,
                        }
                    )
                units[k, held_stale] = 0.0
                drifted = units[k] * mark / before
                desired = drifted if shared_target is None else shared_target
                order = (desired - drifted) * before
                active = np.abs(order) > 1e-12
                for j in np.flatnonzero(~tradable & active):
                    events["untradeable_events"].append(
                        {
                            "date": date,
                            "view": view,
                            "ticker": names[j],
                            "side": "buy" if order[j] > 0 else "sell",
                            "unfilled_weight": abs(order[j]) / before,
                        }
                    )
                orders = np.where(tradable & active, order, 0.0)
                charged_view = view if charge else "gross"
                proxy = (
                    proxies[date].reindex(names)
                    if charged_view == "net_full" and orders.any()
                    else None
                )
                fills, debit, missing_amihud, missing_spread = fill_orders(
                    orders, float(cash[k]), before, charged_view, proxy, cost, long_only
                )
                units[k] += np.divide(
                    fills, mark, out=np.zeros_like(fills), where=mark > 0.0
                )
                cash[k] -= float(fills.sum()) + debit
                cash_pnl[k] -= debit
                after = cash[k] + float(units[k] @ mark)
                if (
                    after <= 0
                    or abs(after - before - pnl[k].sum() - cash_pnl[k]) > tolerance
                ):
                    raise ArithmeticError(
                        f"{view} trades do not reconcile to pretrade NAV on {date}."
                    )
                gross_exposure = float(np.abs(desired).sum())
                scale = (
                    1.0
                    if long_only
                    else max(gross_exposure, np.abs(drifted).sum(), 1.0)
                )
                cost_rows.append(
                    {
                        "date": date,
                        "view": view,
                        "turnover": 0.5 * np.abs(fills).sum() / before / scale,
                        "fee": debit / before,
                        "fee_amount": debit,
                        "missing_amihud": missing_amihud,
                        "missing_spread": missing_spread,
                        "gross_exposure": gross_exposure,
                        "cash": cash[k],
                        "cash_weight": cash[k] / after,
                    }
                )
                actual = units[k] * mark / after
                for j in np.flatnonzero((desired != 0) | (drifted != 0) | (fills != 0)):
                    weight_rows.append(
                        {
                            "date": date,
                            "view": view,
                            "ticker": names[j],
                            "target": desired[j],
                            "drifted": drifted[j],
                            "trade": fills[j] / before,
                            "actual": actual[j],
                        }
                    )
                weight_rows.append(
                    {
                        "date": date,
                        "view": view,
                        "ticker": CASH,
                        "target": 1.0 - desired.sum(),
                        "drifted": 1.0 - drifted.sum(),
                        "trade": -(fills.sum() + debit) / before,
                        "actual": cash[k] / after,
                    }
                )

        accrue(pd.Timestamp(times.iloc[i]["close"]))
        closing = closes[i]
        observed = np.isfinite(closing) & (closing > 0)
        previous = closes[i - 1]
        adjusted_return = (
            np.divide(
                closing, previous, out=np.full(len(names), np.nan), where=previous > 0
            )
            - 1.0
        )
        raw_return = (
            np.divide(
                raw[i],
                raw[i - 1],
                out=np.full(len(names), np.nan),
                where=raw[i - 1] > 0,
            )
            - 1.0
        )
        mark_at(np.where(observed, closing, last_close))
        totals = value()
        for k, view in enumerate(VIEWS):
            held = units[k] != 0.0
            for j in np.flatnonzero(held & ~observed):
                events["stale_prices"].append(
                    {
                        "date": date,
                        "view": view,
                        "ticker": names[j],
                        "last_price_date": sessions[last_seen[j]],
                        "weight": units[k, j] * mark[j] / totals[k],
                    }
                )
            for j in np.flatnonzero(
                held & (np.abs(adjusted_return) > execution["extreme_return"])
            ):
                events["extreme_returns"].append(
                    {
                        "date": date,
                        "view": view,
                        "ticker": names[j],
                        "raw_return": raw_return[j],
                        "adjusted_return": adjusted_return[j],
                        "weight": units[k, j] * mark[j] / totals[k],
                    }
                )
            split_day = held & np.isfinite(splits[i]) & (splits[i] != 1.0)
            for j in np.flatnonzero(split_day):
                jump = abs(1.0 / splits[i, j] - 1.0)
                assessed = np.isfinite(adjusted_return[j])
                events["corporate_action_check"].append(
                    {
                        "date": date,
                        "view": view,
                        "ticker": names[j],
                        "split_ratio": splits[i, j],
                        "adjusted_return": adjusted_return[j],
                        "exception": bool(
                            not assessed or abs(adjusted_return[j]) >= 0.5 * jump
                        ),
                    }
                )
        last_close = np.where(observed, closing, last_close)
        last_seen = np.where(observed, i, last_seen)
        previous_gross = float(totals[0])
        snapshot(date, "close")

    nav = pd.DataFrame(nav_rows)
    opened = nav.loc[nav["checkpoint"].eq("open_pre")].set_index("date")[VIEWS]
    closed = nav.loc[nav["checkpoint"].eq("close")].set_index("date")[VIEWS]
    monthly = (
        opened.iloc[1:].set_axis(entries).div(opened.iloc[:-1].set_axis(entries)) - 1.0
    )
    monthly["next_open"] = opened.index[1:]
    daily = closed.pct_change().iloc[1:]
    for name, returns, values in (
        ("monthly", monthly, opened),
        ("daily", daily, closed),
    ):
        reconstructed = (1.0 + returns[VIEWS]).cumprod().to_numpy() * values.iloc[
            0
        ].to_numpy()
        error = np.max(np.abs(reconstructed - values.iloc[1:].to_numpy()), axis=0)
        if np.any(error > tolerance):
            raise ArithmeticError(
                f"{name.capitalize()} return chain failed to match NAV."
            )
        reconciliation.append(error)
    by_view = np.max(reconciliation, axis=0)
    monthly.attrs["reconciliation_error"] = float(by_view.max())
    monthly.attrs["reconciliation_by_view"] = dict(zip(VIEWS, by_view.tolist()))
    monthly.index.name = daily.index.name = "date"
    return Result(
        monthly,
        daily,
        nav,
        pd.DataFrame(weight_rows),
        pd.DataFrame(cost_rows),
        {
            name: pd.DataFrame(rows, columns=[*EVENT_COLUMNS[name], "view"])
            for name, rows in events.items()
        },
    )
