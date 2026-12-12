import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from ingen_qr.week6.risk import FUNDS, GROWTH

ROOT = Path(
    "data/week6_smoke/dashboard" if "--smoke" in sys.argv else "docs/week6/dashboard"
)
PORTFOLIOS = FUNDS.copy()
PORTFOLIOS[GROWTH] = "Growth (thematic)"
COSTS = {"net_full": "Full transaction costs", "net_flat": "10 bp per side"}
SIGNALS = {
    "RF": "Corrected RF",
    "LightGBM": "LightGBM",
    "Ensemble": "Rank ensemble",
    "OLS-3": "OLS-3",
}
STATES = ["Quiet", "Intermediate", "Stressed"]
FONT_SIZE = 16


def chart(fig, title, x_label, y_label, height=365):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        title_text=title,
        title_font_size=FONT_SIZE,
        font_family="Times New Roman",
        font_size=FONT_SIZE,
        font_color="black",
        font_weight=700,
        legend_font_size=FONT_SIZE,
        legend_orientation="h",
        legend_y=-0.22,
        hoverlabel_font_family="Times New Roman",
        hoverlabel_font_size=FONT_SIZE,
        hoverlabel_font_color="black",
        hoverlabel_font_weight=700,
        hoverlabel_bgcolor="white",
        hoverlabel_bordercolor="black",
        height=height,
        margin={"l": 15, "r": 15, "t": 50, "b": 15},
    )
    fig.update_xaxes(
        title_text=x_label,
        title_font_size=FONT_SIZE,
        tickfont_size=FONT_SIZE,
        color="black",
        automargin=True,
    )
    fig.update_yaxes(
        title_text=y_label,
        title_font_size=FONT_SIZE,
        tickfont_size=FONT_SIZE,
        color="black",
        automargin=True,
    )
    st.plotly_chart(fig, theme=None)


def shade_states(fig, months):
    colors = pio.templates["plotly"].layout.colorway
    bands = []
    for i, state in enumerate(STATES):
        periods = months[months.state == state]
        for j, row in enumerate(periods.itertuples()):
            bands.append(
                {
                    "type": "rect",
                    "x0": row.date,
                    "x1": row.next_open,
                    "y0": 0,
                    "y1": 1,
                    "yref": "paper",
                    "name": state,
                    "legendgroup": state,
                    "showlegend": (j == 0),
                    "layer": "below",
                    "fillcolor": colors[i],
                    "opacity": 0.13,
                    "line_width": 0,
                }
            )
    fig.update_layout(shapes=bands)


def table(frame, title=None):
    if title:
        st.markdown(title, text_alignment="center")
    if st.query_params.get("tables") == "interactive":
        columns = {name: st.column_config.Column(alignment="center") for name in frame}
        st.dataframe(frame, column_config=columns, hide_index=True, height="content")
        return

    lines = [" | ".join(frame.columns), " | ".join([":---:"] * len(frame.columns))]
    for row in frame.itertuples(index=False, name=None):
        lines.append(" | ".join(map(str, row)))
    with st.container(horizontal_alignment="center"):
        st.markdown("\n".join(lines), width="content")


def pct(value):
    return f"{value:.2%}" if pd.notna(value) else "N/A"


st.set_page_config(page_title="Week 6 Dashboard", layout="wide")
st.title("Week 6 Dashboard - Model Explainability and Portfolio Risk", anchor=False)

if not (ROOT / "run.csv").is_file():
    st.write(f"Dashboard CSV files are missing from {ROOT}.")
    st.stop()

db = {path.stem: pd.read_csv(path) for path in ROOT.glob("*.csv")}
for frame in db.values():
    for col in ["date", "next_open"]:
        if col in frame:
            frame[col] = pd.to_datetime(frame[col])

summary = db["risk_summary"]
states = db["regimes"]
overview, drivers, markets, risk = st.tabs(
    ["Overview", "Model drivers", "Market states", "Portfolio risk"]
)

with overview:
    a, b, c, d = st.columns([1.2, 1.2, 1, 1], vertical_alignment="center")
    fund = a.selectbox(
        "Portfolio", list(PORTFOLIOS), index=1, format_func=PORTFOLIOS.get
    )
    view = b.selectbox("Trading costs", list(COSTS), format_func=COSTS.get)
    signal = c.selectbox("Signal", list(SIGNALS), format_func=SIGNALS.get)
    shading = d.checkbox("Show market states")

    # Portfolio returns and signal scores have separate selectors.
    monthly = db["monthly"]
    returns = monthly[(monthly.portfolio == fund) & (monthly.view == view)]
    returns = returns.merge(states[["date", "state"]], on="date").sort_values("date")
    scores = db["signal_ic"]
    series = scores[scores.model == signal].sort_values("date")
    record = summary[(summary.portfolio == fund) & (summary.view == view)].iloc[0]
    benchmark = (
        "80% SPY + 20% thematic" if record.benchmark == "growth_benchmark" else "SPY"
    )
    table(
        pd.DataFrame(
            [
                {
                    "Net CAGR": pct(record.cagr),
                    "Max drawdown": pct(record.maximum_drawdown),
                    "Tracking error": pct(record.tracking_error),
                    "Mean Rank IC": f"{series.rank_ic.mean():+.4f}",
                }
            ]
        ),
    )

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for column, label in [
            ("net", PORTFOLIOS[fund]),
            ("benchmark_return", benchmark),
        ]:
            # Start at one before applying the first monthly return.
            fig.add_scatter(
                x=[returns.date.iloc[0], *returns.next_open],
                y=[1.0, *(1 + returns[column]).cumprod()],
                mode="lines",
                name=label,
                hovertemplate="%{y:.3f}",
            )
        if shading:
            shade_states(fig, returns)
        chart(
            fig,
            f"{PORTFOLIOS[fund]} vs {benchmark}",
            "Date",
            "Portfolio value (base 1)",
            390,
        )
    with right:
        fig = go.Figure()
        fig.add_bar(
            x=series.date, y=series.rank_ic, name="Monthly", hovertemplate="%{y:.3f}"
        )
        fig.add_scatter(
            x=series.date,
            y=series.rank_ic.rolling(12).mean(),
            name="12-month mean",
            mode="lines",
            hovertemplate="%{y:.3f}",
        )
        if shading:
            shade_states(fig, returns)
        chart(fig, f"Monthly Rank IC for {SIGNALS[signal]}", "Date", "Rank IC", 390)

with drivers:
    models = {**SIGNALS, "Text RF": "Text-augmented RF"}
    a, b, c = st.columns(3)
    model = a.selectbox(
        "Model", ["RF", "LightGBM", "Ensemble", "Text RF"], format_func=models.get
    )
    cases = db["cases"]
    cases = cases[cases.model == model]
    date = b.selectbox(
        "Rebalance date",
        sorted(cases.date.unique(), reverse=True),
        format_func=lambda x: x.strftime("%Y-%m-%d"),
    )
    sample = cases[cases.date == date].sort_values("prediction", ascending=False)
    ticker = c.selectbox("Stock", list(sample.ticker.unique()))
    local = sample[sample.ticker == ticker].copy()
    local["magnitude"] = local.contribution.abs()
    local = local.sort_values("magnitude", ascending=False)
    units = "Mean percentile rank" if model == "Ensemble" else "Predicted excess return"

    left, right = st.columns(2)
    with left:
        importance = db["global_importance"]
        top = importance[importance.model == model].head(10).iloc[::-1]
        fig = go.Figure(
            go.Bar(
                x=top.shap,
                y=top.feature.str.replace("_", " "),
                orientation="h",
                hovertemplate="%{x:.5f}<extra></extra>",
            )
        )
        chart(fig, "Feature importance", "Mean absolute SHAP value", "Feature", 380)
    with right:
        base, prediction = local.baseline.iloc[0], local.prediction.iloc[0]
        fig = go.Figure(
            go.Waterfall(
                orientation="h",
                measure=["relative"] * len(local),
                x=local.contribution,
                y=local.feature.str.replace("_", " "),
                base=base,
                hovertemplate="%{y} %{x:+.5f}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed")
        chart(
            fig,
            f"{ticker} on {date:%Y-%m-%d} (baseline {base:.4f}, forecast {prediction:.4f})",
            units,
            "Feature",
            380,
        )

    review = db["economic_review"]
    choices = review[review.model == model]
    feature = st.selectbox(
        "Feature",
        list(choices.feature),
        format_func=lambda x: x.replace("_", " "),
        width=350,
    )
    left, right = st.columns(2)
    with left:
        curves = db["curves"]
        curve = curves[(curves.model == model) & (curves.feature == feature)]
        fig = go.Figure(
            go.Scatter(x=curve.percentile, y=curve.response, mode="lines+markers")
        )
        chart(
            fig,
            f"Partial dependence of {feature.replace('_', ' ')}",
            "Within-month percentile",
            units,
            315,
        )
    with right:
        stability = db["stability"]
        history = stability[stability.model == model]
        fig = go.Figure()
        for column, name in [
            ("mean_abs_shap_rho", "SHAP"),
            ("permutation_rho", "Permutation"),
        ]:
            fig.add_scatter(x=history.date, y=history[column], mode="lines", name=name)
        chart(
            fig,
            "Month-to-month feature rank stability",
            "Date",
            "Spearman correlation",
            315,
        )
    row = choices[choices.feature == feature].iloc[0]
    st.write(f"{row.review}. {row.rationale}")

with markets:
    left, right = st.columns(2, vertical_alignment="center")
    with left:
        ic = db["regime_ic"]
        fig = go.Figure()
        for state in STATES:
            group = ic[ic.state == state]
            fig.add_bar(
                x=group.model.map(SIGNALS),
                y=group.rank_ic,
                name=state,
                hovertemplate="%{y:.4f}",
            )
        chart(fig, "Mean Rank IC by market state", "Signal", "Mean Rank IC", 355)
    with right:
        counts = states.groupby("state", as_index=False).agg(
            Months=("date", "size"), VIX=("vix_level", "mean"), Trend=("trend", "mean")
        )
        counts["Trend"] = counts.Trend.map(pct)
        counts["VIX"] = counts.VIX.round(2)
        table(counts.rename(columns={"state": "State"}), "Market conditions")
    performance = db["regime_performance"]
    funds = performance.portfolio.isin(list(PORTFOLIOS)[:3])
    perf = performance[funds & (performance.view == "net_full")]
    table(
        pd.DataFrame(
            {
                "Portfolio": perf.portfolio.map(PORTFOLIOS),
                "State": perf.state,
                "Months": perf.months,
                "Net return": perf.mean_return.map(pct),
                "Active return": perf.mean_active.map(pct),
                "Beat benchmark": perf.beat_share.map(pct),
            }
        ),
        "Mean monthly returns after full trading costs",
    )

with risk:
    a, b = st.columns(2)
    cost = a.selectbox("Cost model", list(COSTS), format_func=COSTS.get)
    confidence = b.selectbox(
        "One-day confidence level", [0.95, 0.99], format_func=lambda x: f"{x:.0%}"
    )
    stats = summary[summary.view == cost]
    table(
        pd.DataFrame(
            {
                "Portfolio": stats.portfolio.map(PORTFOLIOS),
                "Max drawdown": stats.maximum_drawdown.map(pct),
                "Trough date": stats.trough.str[:10],
                "Monthly turnover": stats.turnover.map(pct),
                "Top 10 weight": stats.avg_top10.map(pct),
                "HHI": stats.avg_hhi.map("{:.4f}".format),
                "Forecast vol.": stats.avg_ex_ante.map(pct),
                "Max exit days": stats.worst_days.map(
                    lambda x: f"{x:.2f}" if pd.notna(x) else "N/A"
                ),
                "Volatility months": stats.factor_months,
                "ADV months": stats.liquidity_months,
            }
        ),
    )
    left, right = st.columns(2)
    with left:
        stress = db["stress"]
        events = stress[stress.view == cost]
        grid = events.pivot(index="portfolio", columns="event", values="total")
        grid = grid.reindex(index=list(PORTFOLIOS), columns=events.event.unique())
        fig = go.Figure(
            go.Heatmap(
                x=grid.columns,
                y=grid.index.map(PORTFOLIOS),
                z=grid.values,
                zmid=0,
                opacity=0.32,
                showscale=False,
                hovertemplate="%{z:.2%}<extra></extra>",
            )
        )
        for portfolio in grid.index:
            for event in grid.columns:
                fig.add_annotation(
                    x=event,
                    y=PORTFOLIOS[portfolio],
                    text=f"{grid.at[portfolio, event]:.1%}",
                    showarrow=False,
                    font_size=FONT_SIZE,
                )
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        chart(fig, "Portfolio returns during stress periods", "Event", "Portfolio", 335)
    with right:
        tail = db["tail_risk"]
        losses = tail[(tail.view == cost) & (tail.confidence == confidence)]
        table(
            pd.DataFrame(
                {
                    "Portfolio": losses.portfolio.map(PORTFOLIOS),
                    "VaR": losses.historical_var.map(pct),
                    "CVaR": losses.historical_cvar.map(pct),
                    "Normal VaR": losses.normal_var.map(pct),
                    "Normal CVaR": losses.normal_cvar.map(pct),
                }
            ),
            f"One-day losses at {confidence:.0%} confidence",
        )
    theme = db["theme"]
    growth = theme[theme.view == cost]
    st.write(
        f"The thematic allocation had a mean target HHI of {growth.sleeve_hhi.mean():.3f}. "
        f"Selected stocks averaged {growth.actual_in_selected.mean():.2%} of Growth, including core holdings."
    )
