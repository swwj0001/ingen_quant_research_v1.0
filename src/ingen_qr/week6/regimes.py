from importlib import import_module

import numpy as np
import pandas as pd

from ingen_qr.backtest.market import guard_dates
from ingen_qr.evaluation.signal_metrics import newey_west

FEATURES = ["vix_level", "term_spread", "credit_spread", "trend"]
STATES = ["Quiet", "Intermediate", "Stressed"]


def conditions(macro, spy, window):
    panel = macro.set_index("date").sort_index().copy()
    guard_dates(panel.index, "macro panel")
    cutoff = pd.to_datetime(panel.forecast_at, utc=True)
    known = pd.to_datetime(panel.available_at, utc=True)
    if not (known.le(cutoff) & cutoff.lt(panel.index.tz_localize("UTC"))).all():
        raise ValueError("Late macro inputs.")
    spy = spy.sort_values("date").copy()
    spy["available_at"] = pd.to_datetime(spy.available_at, utc=True)
    trend = []
    for date, at in cutoff.items():
        recent = spy.loc[spy.date.lt(date)].tail(window + 1)
        close = recent.adjusted_close
        valid = len(close) == window + 1 and recent.available_at.le(at).all()
        trend.append(close.iloc[-1] / close.iloc[0] - 1 if valid else np.nan)
    return panel.assign(trend=trend, forecast_at=cutoff)[
        [*FEATURES, "forecast_at"]
    ].dropna()


def walk_forward(panel, dates, minimum, seed):
    cluster = import_module("sklearn.cluster")
    scale = import_module("sklearn.preprocessing").StandardScaler
    rows = []
    for date in dates:
        past = panel.loc[panel.index < date, FEATURES]
        if len(past) < minimum:
            raise ValueError(f"Insufficient history before {date}.")
        standard = scale().fit(past)
        fit = cluster.KMeans(n_clusters=3, random_state=seed, n_init=10).fit(
            standard.transform(past)
        )
        c = fit.cluster_centers_
        stress = c[:, 0] + c[:, 2] - c[:, 3]
        group = fit.predict(standard.transform(panel.loc[[date], FEATURES]))[0]
        state = STATES[np.argsort(stress).tolist().index(group)]
        rows.append(
            dict(
                date=date,
                state=state,
                training_end=past.index.max(),
                history=len(past),
                centroid_score=stress[group],
                **panel.loc[date].to_dict(),
            )
        )
    return pd.DataFrame(rows)


def regime_test(series, cfg):
    data = series.sort_values("date")
    rows = []
    for r in data.itertuples():
        past = data.loc[(data.date < r.date) & (data.ready <= r.forecast_at)]
        same = past.loc[past.state.eq(r.state)]
        if len(past) < cfg["minimum_mature"] or len(same) < cfg["minimum_per_state"]:
            continue
        a, b = past.rank_ic.mean(), same.rank_ic.mean()
        rows.append(
            {
                "date": r.date,
                "state": r.state,
                "observed": r.rank_ic,
                "pooled": a,
                "conditional": b,
                "n_pool": len(past),
                "n_state": len(same),
                "last_available": past.ready.max(),
                "mse_gain": (r.rank_ic - a) ** 2 - (r.rank_ic - b) ** 2,
            }
        )
    df = pd.DataFrame(rows)
    t = newey_west(df.mse_gain, lags=cfg["nw_lags"])
    gain = df.mse_gain.mean()
    decision = (
        "Investigate a conditional signal"
        if gain > 0 and t > cfg["critical_t"]
        else "Retain the pooled signal"
    )
    summary = {
        "months": len(df),
        "mse_gain": gain,
        "nw_t": t,
        "decision": decision,
        "pooled_rmse": np.sqrt(((df.observed - df.pooled) ** 2).mean()),
        "conditional_rmse": np.sqrt(((df.observed - df.conditional) ** 2).mean()),
    }
    return df, pd.DataFrame([summary])


def summarize(states, scores, monthly, cfg):
    by_date = scores.merge(
        states[["date", "state", "forecast_at"]], on="date", validate="many_to_one"
    )
    ic = (
        by_date.groupby(["model", "state"])
        .agg(
            months=("rank_ic", "size"),
            ic=("ic", "mean"),
            rank_ic=("rank_ic", "mean"),
            positive_share=("rank_ic", lambda v: v.gt(0).mean()),
            rank_ic_sd=("rank_ic", "std"),
        )
        .reset_index()
    )
    port = monthly.merge(states[["date", "state"]], on="date", validate="many_to_one")
    returns = (
        port.groupby(["portfolio", "view", "state"])
        .agg(
            months=("net", "size"),
            mean_return=("net", "mean"),
            benchmark_mean=("benchmark_return", "mean"),
            mean_active=("active", "mean"),
            volatility=("net", "std"),
            tracking_error=("active", "std"),
            beat_share=("active", lambda v: v.gt(0).mean()),
        )
        .reset_index()
    )
    returns["annualized_ir"] = (
        np.sqrt(12) * returns.mean_active / returns.tracking_error.replace(0, np.nan)
    )
    detail, verdict = regime_test(by_date.loc[by_date.model.eq("RF")], cfg)
    return {
        "regimes": states,
        "signal_ic": by_date,
        "regime_ic": ic,
        "regime_performance": returns,
        "regime_forecasts": detail,
        "regime_decision": verdict,
    }
