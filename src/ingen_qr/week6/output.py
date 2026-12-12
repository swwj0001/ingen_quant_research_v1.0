from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ingen_qr.week4.common import atomic_path
from ingen_qr.week6.risk import FUNDS

COLORS = ["#12695f", "#355687", "#c06538", "#775c92"]
STATES = {"Quiet": "#d6e9e0", "Intermediate": "#f2e6c8", "Stressed": "#f3c9c2"}
MODELS = {
    "RF": "Corrected forest",
    "LightGBM": "LightGBM",
    "Ensemble": "Rank ensemble",
    "Text RF": "Text forest",
}


def snapshot(tables):
    names = [
        "run",
        "regimes",
        "signal_ic",
        "regime_ic",
        "regime_decision",
        "regime_performance",
        "monthly",
        "global_importance",
        "stability",
        "economic_review",
        "risk_summary",
        "stress",
        "tail_risk",
        "theme",
    ]
    display = {key: tables[key] for key in names}
    display["curves"] = (
        tables["pdp"]
        .groupby(["model", "feature", "percentile"])
        .response.mean()
        .reset_index()
    )
    cases = tables["cases"].copy()
    keys = ["date", "model", "ticker", "baseline", "prediction"]
    order = (
        cases.contribution.abs()
        .groupby([cases[k] for k in keys[:3]])
        .rank(method="first", ascending=False)
    )
    cases.loc[order.gt(8), "feature"] = "Other features"
    display["cases"] = (
        cases.groupby([*keys, "feature"])
        .agg(contribution=("contribution", "sum"), value=("value", "first"))
        .reset_index()
    )
    display["cases"].loc[
        display["cases"].feature.eq("Other features"), "value"
    ] = np.nan
    return display


def figures(t, folder):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, title, name):
        fig.suptitle(
            title, x=0.01, ha="left", fontsize=16, fontweight="bold", color="#153349"
        )
        for ax in fig.axes:
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#d9e2e3")
            ax.tick_params(length=0, labelsize=8, pad=5)
            ax.grid(axis="y", color="#e3ebea", linewidth=0.6)
            ax.set_axisbelow(True)
        fig.tight_layout(pad=1.3)
        dest = folder / f"W06_{name}.png"
        fig.savefig(dest, dpi=175, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(dest)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (model, label), color in zip(
        axes.flat, MODELS.items(), COLORS, strict=True
    ):
        frame = t["global_importance"]
        top = frame.loc[frame.model.eq(model)].head(10).iloc[::-1]
        ax.barh(top.feature, top.shap, color=color, height=0.66)
        ax.set_title(label, loc="left", fontsize=11)
        ax.set_xlabel("Mean absolute SHAP in model output units", fontsize=8)
    save(fig, "Global feature importance", "Importance")
    fig, axes = plt.subplots(4, 5, figsize=(16, 9), squeeze=False)
    for row, (model, label), color in zip(axes, MODELS.items(), COLORS, strict=True):
        curves = t["curves"]
        leaders = t["economic_review"]
        for j, (ax, feature) in enumerate(
            zip(row, leaders.loc[leaders.model.eq(model), "feature"], strict=True)
        ):
            line = curves.loc[curves.model.eq(model) & curves.feature.eq(feature)]
            ax.plot(line.percentile, line.response, color=color, marker="o", ms=2)
            ax.set_title(feature.replace("_", " "), fontsize=8, loc="left")
            ax.set_xticks([0, 50, 100])
            if j == 0:
                ax.set_ylabel(label, fontsize=9)
    save(
        fig,
        "Partial dependence by within-month feature percentile",
        "Partial_Dependence",
    )
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for (model, label), color in zip(MODELS.items(), COLORS, strict=True):
        series = t["stability"].loc[t["stability"].model.eq(model)]
        ax.plot(
            series.date,
            series.mean_abs_shap_rho.rolling(6, min_periods=1).mean(),
            color=color,
            label=label,
            lw=1.65,
        )
    ax.axhline(0, color="#677889", lw=0.6)
    ax.legend(ncols=4, frameon=False, fontsize=9)
    ax.set_ylabel("Spearman correlation")
    save(fig, "Month-to-month importance stability  /  6-month mean", "Stability")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for record in t["regimes"].itertuples():
        for ax in axes:
            ax.axvspan(
                record.date,
                record.date + pd.offsets.MonthBegin(1),
                color=STATES[record.state],
                linewidth=0,
                alpha=0.7,
            )
    core = t["signal_ic"].loc[t["signal_ic"].model.eq("RF")]
    axes[0].plot(
        core.date, core.rank_ic, color="#88929b", label="RF monthly Rank IC", lw=1
    )
    axes[0].plot(
        core.date,
        core.rank_ic.rolling(12).mean(),
        color="#103751",
        label="12-month mean",
        lw=2,
    )
    axes[0].axhline(0, color="#526b7c", linewidth=0.6)
    monthly = t["monthly"]
    for fund, color in zip(list(FUNDS)[:3], COLORS):
        data = monthly.loc[monthly.portfolio.eq(fund) & monthly.view.eq("net_full")]
        axes[1].plot(
            data.next_open, (1 + data.net).cumprod(), label=FUNDS[fund], color=color
        )
        if fund == "mandate_balanced_rf":
            axes[1].plot(
                data.next_open,
                (1 + data.benchmark_return).cumprod(),
                ls="--",
                color="#576075",
                label="SPY",
            )
    for ax in axes:
        ax.legend(frameon=False, ncols=4, fontsize=8, loc="upper left")
    axes[1].set_ylabel("Growth of $1")
    save(
        fig,
        "Signal and net asset value  /  green quiet, gold intermediate, red stressed",
        "Regimes",
    )
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    daily = t["daily"]
    for ax, group, view in zip(
        axes, [list(FUNDS)[:3], list(FUNDS)[3:5]], ["net_full", "net_flat"], strict=True
    ):
        for fund, color in zip(group, COLORS):
            path = daily.loc[daily.portfolio.eq(fund) & daily.view.eq(view)]
            ax.plot(
                path.date, 100 * path.drawdown, color=color, label=FUNDS[fund], lw=1.15
            )
        ax.set_ylabel("Drawdown (%)")
        ax.legend(frameon=False, ncols=3, fontsize=9, loc="lower left")
    save(fig, "Daily drawdowns  /  mandates at full cost and H3 at 10 bp", "Drawdowns")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    events = t["stress"].loc[t["stress"].view.eq("net_full")]
    for ax, (event, group) in zip(
        axes, events.groupby("event", sort=False), strict=True
    ):
        ax.barh(
            group.portfolio.map(FUNDS), group.total * 100, color=COLORS[0], height=0.48
        )
        ax.scatter(
            group.benchmark_return * 100,
            group.portfolio.map(FUNDS),
            color=COLORS[2],
            s=36,
            zorder=3,
        )
        ax.axvline(0, color="#526b7c", lw=0.7)
        ax.set_title(event, fontsize=11)
        ax.set_xlabel("Return (%)")
    axes[0].invert_yaxis()
    save(
        fig,
        "Historical stress windows  /  full costs, orange dots mark benchmarks",
        "Stress",
    )
    return paths


def publish(output, tables, smoke):
    directory = output / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    snapshot_dir = output / "dashboard" if smoke else Path("docs/week6/dashboard")
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    display = snapshot(tables)
    reports = []
    for name, frame in tables.items():
        if name in {"positions", "shap", "daily"}:
            frame.to_parquet(output / f"{name}.parquet", index=False)
        else:
            path = directory / f"{name}.csv"
            frame.to_csv(path, index=False)
            reports.append(path)
    reports.extend(figures({**tables, "curves": display["curves"]}, output / "figures"))
    for name, frame in display.items():
        with atomic_path(snapshot_dir / f"{name}.csv") as path:
            frame.to_csv(path, index=False, float_format="%.12g")
    if not smoke:
        archive = Path("data/W06_Report_Inputs.zip")
        with (
            atomic_path(archive) as tmp,
            ZipFile(tmp, "w", compression=ZIP_DEFLATED) as package,
        ):
            for item in reports:
                package.write(item, item.relative_to(output).as_posix())
        print(f"Report inputs: {archive}", flush=True)
