import numpy as np
import pandas as pd
from scipy.stats import norm  # type: ignore[import-untyped]

from ingen_qr.backtest.engine import CASH
from ingen_qr.backtest.market import guard_dates
from ingen_qr.portfolio.construction import ranked
from ingen_qr.week5_reports import performance

GROWTH = "mandate_growth_thematic_rf"
FUNDS = {
    "mandate_conservative_rf": "Conservative",
    "mandate_balanced_rf": "Balanced",
    GROWTH: "Growth / thematic",
    "h3_rf_top_quintile": "RF top quintile",
    "h3_ols3_top_quintile": "OLS-3 top quintile",
    "mandate_balanced_ols3": "Balanced OLS-3",
}
VIEWS = ["net_full", "net_flat"]


def drawdown(returns):
    nav = (1 + returns).cumprod()
    return nav / nav.cummax().clip(lower=1) - 1


def tail_loss(returns, level):
    losses = -np.asarray(returns, dtype=float)
    mass = len(losses) * (1 - level)
    weights = np.clip(mass - np.arange(len(losses)), 0, 1)
    z = norm.ppf(level)
    mean, sd = losses.mean(), losses.std(ddof=1)
    return {
        "confidence": level,
        "days": len(losses),
        "historical_var": np.quantile(losses, level, method="inverted_cdf"),
        "historical_cvar": np.sort(losses)[::-1] @ weights / mass,
        "normal_var": mean + sd * z,
        "normal_cvar": mean + sd * norm.pdf(z) / (1 - level),
    }


def stress(returns, baseline, periods):
    rows = []
    for event, (start, end) in periods.items():
        guard_dates([start, end], "stress dates")
        sample = returns.loc[start:end]
        ref = baseline.reindex(sample.index)
        if sample.empty or ref.isna().any():
            raise ValueError(f"Incomplete event window: {event}")
        total, benchmark = (1 + sample).prod() - 1, (1 + ref).prod() - 1
        rows.append(
            {
                "event": event,
                "first": sample.index.min(),
                "last": sample.index.max(),
                "days": len(sample),
                "total": total,
                "benchmark_return": benchmark,
                "active": total - benchmark,
                "max_drawdown": drawdown(sample).min(),
                "worst_day": sample.min(),
            }
        )
    return rows


def ledgers(monthly, daily, costs, cfg):
    flows, tails, events, stats, curves = [], [], [], [], []
    m = {k: g.set_index("date").sort_index() for k, g in monthly.groupby("portfolio")}
    d = {k: g.set_index("date").sort_index() for k, g in daily.groupby("portfolio")}
    for fund in FUNDS:
        ref = "growth_benchmark" if fund == GROWTH else "SPY"
        base, close = m[ref]["gross"], d[ref]["gross"]
        for view in VIEWS:
            net, history = m[fund][view], d[fund][view]
            trades = costs.loc[
                costs.portfolio.eq(fund) & costs.view.eq(view)
            ].set_index("date")
            part = pd.DataFrame(
                {
                    "net": net,
                    "benchmark_return": base,
                    "turnover": trades.turnover,
                    "next_open": m[fund].next_open,
                    "active": net - base,
                }
            )
            if (
                part.isna().any().any()
                or history.isna().any()
                or not close.index.equals(history.index)
            ):
                raise ValueError(f"Misaligned {fund} ledgers.")
            guard_dates(part.next_open, "exit dates")
            key = {"portfolio": fund, "view": view, "benchmark": ref}
            flows.append(part.reset_index().assign(**key))
            dd = drawdown(history)
            curves.append(
                pd.DataFrame(
                    {
                        "drawdown": dd,
                        "nav": (1 + history).cumprod(),
                        "reference_nav": (1 + close).cumprod(),
                    }
                )
                .reset_index()
                .assign(**key)
            )
            measures = performance(
                net, history, base, m["cash"].gross.reindex(net.index)
            )
            stats.append(
                dict(
                    **key,
                    **measures,
                    months=len(net),
                    trough=dd.idxmin(),
                    turnover=part.turnover.mean(),
                    annual_turnover=part.turnover.mean() * 12,
                )
            )
            tails.extend(
                dict(**key, **tail_loss(history, p)) for p in cfg["confidence"]
            )
            events.extend(
                dict(**key, **x) for x in stress(history, close, cfg["stresses"])
            )
    return {
        "monthly": pd.concat(flows, ignore_index=True),
        "daily": pd.concat(curves, ignore_index=True),
        "tail_risk": pd.DataFrame(tails),
        "stress": pd.DataFrame(events),
        "performance": pd.DataFrame(stats),
    }


def check_performance(actual, saved):
    audit = []
    for row in actual.itertuples():
        prior = saved.loc[
            saved.portfolio.eq(row.portfolio) & saved.benchmark.eq(row.benchmark)
        ].squeeze(axis=0)
        for name in [
            "maximum_drawdown",
            "cagr",
            "volatility",
            "turnover",
            "tracking_error",
        ]:
            metric = "mean_monthly_turnover" if name == "turnover" else name
            err = abs(getattr(row, name) - float(prior[f"{metric}_{row.view}"]))
            if not err <= 1e-9:
                raise ValueError(
                    f"Week 5 mismatch: {row.portfolio} / {row.view} / {metric}."
                )
            audit.append(
                {
                    "portfolio": row.portfolio,
                    "view": row.view,
                    "metric": name,
                    "abs_error": err,
                }
            )
    return pd.DataFrame(audit)


def price_grid(prices):
    prices = prices.drop_duplicates(["date", "ticker"]).copy()
    prices["available_at"] = pd.to_datetime(prices.available_at, utc=True)
    return {
        f: prices.pivot(index="date", columns="ticker", values=f).sort_index()
        for f in [
            "adjusted_close",
            "raw_close",
            "volume",
            "split_ratio",
            "available_at",
        ]
    }


def exposure(grid, date, cutoff, names, rules, cfg):
    window = rules["risk_window"]
    index = grid["adjusted_close"].index
    dates = index[index < date][-window - 1 :]
    symbols = names.union(pd.Index(["SPY"]))
    known = grid["available_at"].loc[dates, symbols].le(cutoff)
    close = grid["adjusted_close"].loc[dates, symbols].where(known)
    returns = close.pct_change(fill_method=None).iloc[1:]
    spy = returns["SPY"]
    if len(dates) != window + 1 or spy.isna().any():
        raise ValueError(f"Incomplete SPY history before {date}.")
    stock = returns[names]
    x = pd.DataFrame(
        np.broadcast_to(spy.to_numpy()[:, None], stock.shape),
        index=stock.index,
        columns=names,
    ).where(stock.notna())
    centered, market = stock - stock.mean(), x - x.mean()
    beta = (centered * market).sum() / market.pow(2).sum()
    n = stock.count()
    residual = (centered - market * beta).pow(2).sum() / (n - 2).where(
        n >= rules["minimum_returns"]
    )
    days = dates[-cfg["adv_sessions"] :]
    valid = known.loc[days, names]
    splits = grid["split_ratio"].loc[days, names].replace(0, 1).where(valid)
    units = splits.iloc[::-1].cumprod(skipna=False).iloc[::-1] / splits
    volume = grid["volume"].loc[days, names].where(valid) * units
    adv = volume.mean().where(volume.count() >= cfg["minimum_adv_observations"])
    last = grid["raw_close"].loc[days[-1], names].where(valid.iloc[-1])
    dollars = adv * last
    return pd.DataFrame(
        {
            "beta": beta.where(residual.notna()),
            "residual_var": residual,
            "spy_var": spy.var(),
            "n": n,
            "adv_shares": adv,
            "reference_price": last,
            "daily_budget": dollars.where(dollars > 0) * cfg["participation"],
            "asof": dates[-1],
        },
        index=names,
    )


def book_risk(p, aum):
    w = p.actual
    valid = p.beta.notna()
    loading = float(w[valid].dot(p.beta[valid]))
    common = 252 * loading**2 * p.spy_var.iloc[0]
    specific = 252 * (w[valid] ** 2).dot(p.residual_var[valid])
    days = aum * w / p.daily_budget
    worst = days.max() if days.notna().all() else np.nan
    hhi = ((w / w.sum()) ** 2).sum()
    missing = w[~valid].sum()
    return {
        "holdings": len(w),
        "invested": w.sum(),
        "hhi": hhi,
        "effective_names": 1 / hhi,
        "largest": w.max(),
        "top10": w.nlargest(10).sum(),
        "beta_covered": loading,
        "annual_market_vol": np.sqrt(common),
        "annual_specific_vol": np.sqrt(specific),
        "covered_vol": np.sqrt(common + specific),
        "ex_ante_vol": np.sqrt(common + specific) if missing <= 1e-10 else np.nan,
        "unmodeled_weight": missing,
        "unknown_liquidity": w[days.isna()].sum(),
        "days_to_exit": worst,
        "max_known_days": days.max(),
        "bottleneck": days.idxmax() if days.notna().any() else None,
        "one_day_capacity": aum / worst if worst > 0 else np.nan,
    }


def theme_risk(scores, positions, rule):
    picked = ranked(scores.set_index("ticker").prediction, rule["theme_fraction"])
    total = positions.set_index("ticker").actual.reindex(picked, fill_value=0.0)
    n = len(picked)
    return {
        "sleeve_names": n,
        "target_weight": 1 - rule["core_weight"],
        "sleeve_hhi": 1 / n,
        "sleeve_top5_share": min(5, n) / n,
        "actual_in_selected": total.sum(),
        "largest_combined": total.max(),
        "selected_names": "|".join(picked),
    }


def holdings(weights, prices, predictions, macro, week5, cfg):
    rule = week5["construction"]
    size = week5["cost"]["paper_aum"]
    known = pd.to_datetime(macro.set_index("date").forecast_at, utc=True)
    grid = price_grid(prices)
    theme = predictions.loc[predictions.model.eq("sp500_rf_transfer")]
    rows, sleeves, details = [], [], []
    for date, block in weights.groupby("date"):
        totals = block.groupby(["portfolio", "view"]).actual.sum()
        if len(totals) != len(VIEWS) * len(FUNDS) or not np.allclose(
            totals, 1, rtol=0, atol=1e-8
        ):
            raise ValueError(f"Unreconciled post-trade weights at {date}.")
        block = block.loc[block.ticker.ne(CASH) & block.actual.gt(1e-12)]
        estimates = exposure(
            grid, date, known.loc[date], pd.Index(block.ticker.unique()), rule, cfg
        )
        book = block.join(estimates, on="ticker", validate="many_to_one")
        book["days"] = size * book.actual / book.daily_budget
        details.append(book)
        for (fund, view), group in book.groupby(["portfolio", "view"]):
            key = {"date": date, "portfolio": fund, "view": view}
            rows.append(dict(**key, **book_risk(group.set_index("ticker"), size)))
            if fund == GROWTH:
                sleeves.append(
                    dict(
                        **key, **theme_risk(theme.loc[theme.date.eq(date)], group, rule)
                    )
                )
    report = pd.DataFrame(rows)
    average = (
        report.groupby(["portfolio", "view"])
        .agg(
            avg_hhi=("hhi", "mean"),
            avg_top10=("top10", "mean"),
            avg_names=("holdings", "mean"),
            avg_ex_ante=("ex_ante_vol", "mean"),
            factor_months=("ex_ante_vol", "count"),
            max_unmodeled=("unmodeled_weight", "max"),
            max_unknown_adv=("unknown_liquidity", "max"),
            liquidity_months=("days_to_exit", "count"),
            worst_days=("days_to_exit", "max"),
            min_capacity=("one_day_capacity", "min"),
        )
        .reset_index()
    )
    return {
        "holdings_risk": report,
        "concentration": average,
        "theme": pd.DataFrame(sleeves),
        "positions": pd.concat(details, ignore_index=True),
    }


def compare(summary):
    rows = []
    for first, second in [
        ("h3_rf_top_quintile", "h3_ols3_top_quintile"),
        ("mandate_balanced_rf", "mandate_balanced_ols3"),
    ]:
        for view in VIEWS:
            group = summary.loc[summary.view.eq(view)].set_index("portfolio")
            for metric in [
                "maximum_drawdown",
                "turnover",
                "avg_hhi",
                "avg_top10",
                "volatility",
                "cagr",
                "tracking_error",
                "worst_days",
            ]:
                a, b = group.at[first, metric], group.at[second, metric]
                rows.append(
                    {
                        "view": view,
                        "rf_portfolio": first,
                        "ols_portfolio": second,
                        "metric": metric,
                        "rf": a,
                        "ols3": b,
                        "rf_minus_ols3": a - b,
                    }
                )
    return pd.DataFrame(rows)
