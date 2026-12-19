"""Use Week 5 fills on actual open-to-open marks, with independent ledgers."""

from math import ceil

import exchange_calendars as xcals  # type: ignore[import-untyped]
import numpy as np
import pandas as pd

from ingen_qr.backtest.engine import fill_orders

from .paths import SET, W5


class Opens:
    def __init__(self, prices, dates, macro, final):
        dates = pd.DatetimeIndex(sorted(dates))
        end = pd.Timestamp("2026-09-30" if final else "2023-12-31")
        cal = xcals.get_calendar(
            "XNYS", start=dates[0] - pd.Timedelta(days=50), end=end
        )
        terminal = (
            end
            if final
            else cal.date_to_session(dates[-1] + pd.offsets.MonthBegin(1), "next")
        )
        steps = dates.append(pd.DatetimeIndex([terminal]))
        sessions = cal.sessions
        p = prices.loc[prices.date.between(sessions[0], terminal)]
        close = p.pivot(
            index="date", columns="ticker", values="adjusted_close"
        ).reindex(sessions)
        close = close.where(close > 0)
        op = p.pivot(index="date", columns="ticker", values="adjusted_open").reindex(
            index=steps, columns=close.columns
        )
        if final:
            op.loc[terminal] = close.loc[terminal]
        self.names = close.columns
        self.dates = dates
        self.tradable = (op.gt(0) & np.isfinite(op)).to_numpy()
        self.stale = (
            close.rolling(W5["execution"]["stale_sessions"], min_periods=1)
            .count()
            .shift()
            .reindex(steps)
            .eq(0)
            .to_numpy()
        )
        self.price = (
            op.where(op > 0)
            .fillna(close.ffill().shift().reindex(steps))
            .fillna(0)
            .to_numpy()
        )
        if not self.tradable[:, self.names.get_loc("SPY")].all():
            raise ValueError("Missing SPY endpoint.")
        self.spy = op.SPY.pct_change(fill_method=None).iloc[1:].to_numpy()
        rates = macro.set_index("date").loc[dates, "risk_free_3m"].to_numpy()
        times = [cal.session_open(day) for day in dates] + [
            cal.session_close(end) if final else cal.session_open(terminal)
        ]
        self.interest = np.array(
            [
                rate * (b - a).total_seconds() / (365 * 86400)
                for rate, a, b in zip(rates, times[:-1], times[1:], strict=True)
            ]
        )
        if not np.isfinite(self.interest).all():
            raise ValueError("Missing forecast-known risk-free rate.")

    def run(self, scores, bps, quarterly=False, start=0):
        units = np.zeros(len(self.names))
        cash = 1.0
        rows = []
        for i in range(start, len(self.dates)):
            day = self.dates[i]
            p = self.price[i]
            before = cash + units @ p
            stale = self.stale[i] & ~self.tradable[i] & (units != 0)
            cash += units[stale] @ p[stale]
            units[stale] = 0
            fee = turnover = 0.0
            if not quarterly or (i - start) % 3 == 0:
                rank = (
                    scores.loc[day]
                    .dropna()
                    .sort_index()
                    .sort_values(ascending=False, kind="stable")
                )
                n = ceil(len(rank) * W5["construction"]["top_fraction"])
                idx = self.names.get_indexer(rank.index[:n])
                if n == 0 or (idx < 0).any():
                    raise ValueError(f"Missing names for {day}.")
                target = np.zeros(len(units))
                target[idx] = before / n
                orders = np.where(self.tradable[i], target - units * p, 0.0)
                fills, fee, _, _ = fill_orders(
                    orders, cash, before, "net_flat", None, {"flat_bps": bps}, True
                )
                cash -= fills.sum() + fee
                units += np.divide(
                    fills, p, out=np.zeros_like(p, dtype=float), where=p > 0
                )
                turnover = np.abs(fills).sum() / (2 * before)
            if cash < -1e-9 or not np.isclose(
                cash + units @ p + fee, before, atol=1e-10, rtol=1e-10
            ):
                raise ValueError("Unreconciled holdings.")
            cash *= 1 + self.interest[i]
            nav = cash + units @ self.price[i + 1]
            if nav <= 0:
                raise ValueError("Nonpositive NAV.")
            rows.append(
                {
                    "date": day,
                    "net": nav / before - 1,
                    "spy": self.spy[i],
                    "cash_return": self.interest[i],
                    "turnover": turnover,
                    "fee": fee / before,
                    "stale_exits": stale.sum(),
                }
            )
        return pd.DataFrame(rows).set_index("date")


def scenarios(pred, prices, macro, final):
    ledger = {}
    for pool, frame in pred.groupby("universe"):
        market = Opens(prices, frame.date.unique(), macro, final)
        signals = frame.set_index(["date", "ticker"])
        if signals.index.has_duplicates:
            raise ValueError("Duplicate forecast key.")
        for col in signals.drop(columns=["universe", "label_excess_return"]).dropna(
            axis=1, how="all"
        ):
            scores = signals[col].unstack()
            key = col if pool == "core" else "thematic_" + col
            ledger[key] = market.run(scores, 10)
            ledger[key]["gross"] = market.run(scores, 0).net
        if final or pool != "core":
            continue
        for name in ["rf", "ols3"]:
            scores = signals[name].unstack()
            for bps in SET["bps"]:
                if bps == 10:
                    continue
                table = market.run(scores, bps)
                table["gross"] = ledger[name].gross
                ledger[f"{name}_{bps}bps"] = table
            for suffix, args in [
                ("quarterly", {"quarterly": True}),
                *(
                    (d, {"start": int(market.dates.searchsorted(pd.Timestamp(d)))})
                    for d in SET["starts"]
                ),
            ]:
                table = market.run(scores, 10, **args)
                table["gross"] = market.run(scores, 0, **args).net
                ledger[name + "_" + suffix] = table
    return ledger
