# mypy: disable-error-code=import-untyped

"""Monthly risk and performance, inference tables, figures, and validation report."""

import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from ingen_qr.backtest.engine import VIEWS, Result
from ingen_qr.backtest.market import guard_dates
from ingen_qr.data.factors import FACTORS
from ingen_qr.evaluation.signal_metrics import newey_west
from ingen_qr.week4.common import parquet

ATTRIBUTION = FACTORS[:-1]
COLOR = ("black", "#1755a0", "#b02b31")
STYLE = ("-", "--", "-.")


def annual_ir(active: pd.Series) -> float:
    """Annualized mean monthly active return divided by annualized tracking error."""
    std = float(active.std(ddof=1))
    return float(active.mean()) * np.sqrt(12.0) / std if std > 0 else np.nan


def performance(
    values: pd.Series, daily: pd.Series, benchmark: pd.Series, cash: pd.Series
) -> dict[str, float]:
    """Month-based annualization (12); drawdown uses close-to-close net asset values."""
    excess = values - cash
    active = values - benchmark
    cagr = float(
        np.prod(1.0 + values.to_numpy(dtype=float)) ** (12.0 / len(values)) - 1.0
    )
    vol = float(values.std(ddof=1) * np.sqrt(12.0))
    excess_std = float(excess.std(ddof=1))
    downside = float(np.sqrt(excess.clip(upper=0.0).pow(2).mean()))
    curve = (1.0 + daily).cumprod()
    drawdown = float((curve / curve.cummax().clip(lower=1.0) - 1.0).min())
    return {
        "cagr": cagr,
        "volatility": vol,
        "sharpe": (
            float(excess.mean() * np.sqrt(12) / excess_std)
            if excess_std > 0
            else np.nan
        ),
        "sortino": (
            float(excess.mean() * np.sqrt(12) / downside) if downside > 0 else np.nan
        ),
        "maximum_drawdown": drawdown,
        "calmar": cagr / abs(drawdown) if drawdown < 0 else np.nan,
        "information_ratio": annual_ir(active),
        "tracking_error": float(active.std(ddof=1) * np.sqrt(12.0)),
    }


def factor_windows(factors: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Compound published close-to-close factors from entry session through the prior-to-exit session."""
    guard_dates(windows.index, "factor entry")
    guard_dates(windows["next_open"], "factor exit")
    guard_dates(factors.index, "factor rows")
    return pd.DataFrame(
        [
            (1.0 + factors.loc[(factors.index >= date) & (factors.index < end)]).prod(
                min_count=1
            )
            - 1.0
            for date, end in windows["next_open"].items()
        ],
        index=windows.index,
    )


def attribution(response: pd.Series, factors: pd.DataFrame, lags: int) -> pd.DataFrame:
    data = factors[ATTRIBUTION].join(response.rename("response"), how="inner").dropna()
    if len(data) <= len(ATTRIBUTION) + 1:
        raise ValueError(
            "Factor attribution has too few complete monthly observations."
        )
    fit = sm.OLS(data["response"], sm.add_constant(data[ATTRIBUTION])).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
    )
    bounds = fit.conf_int()
    multiplier = pd.Series(1.0, index=fit.params.index)
    multiplier.loc["const"] = 12.0
    table = pd.DataFrame(
        {
            "coefficient": fit.params * multiplier,
            "standard_error": fit.bse * multiplier,
            "nw_t": fit.tvalues,
            "low_95": bounds[0] * multiplier,
            "high_95": bounds[1] * multiplier,
            "r_squared": fit.rsquared,
            "months": len(data),
        },
        index=fit.params.index,
    )
    return (
        table.rename(index={"const": "alpha_annualized"})
        .rename_axis("term")
        .reset_index()
    )


def h3_table(
    results: dict[str, Result], spy: pd.Series, lags: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    active = pd.DataFrame(
        {
            "rf": results["h3_rf_top_quintile"].monthly["net_flat"] - spy,
            "ols3": results["h3_ols3_top_quintile"].monthly["net_flat"] - spy,
        }
    ).dropna()
    active["difference"] = active["rf"] - active["ols3"]
    rf, ols = annual_ir(active["rf"]), annual_ir(active["ols3"])
    difference = rf - ols
    if not np.isfinite(difference):
        raise ValueError("H3 needs finite net information ratios for both portfolios.")
    nw_t = newey_west(active["difference"], lags)
    return (
        pd.DataFrame(
            [
                {
                    "net_ir_rf": rf,
                    "net_ir_ols3": ols,
                    "net_ir_difference": difference,
                    "paired_nw_t": nw_t,
                    "paired_nw_p": 2.0 * norm.sf(abs(nw_t)),
                    "months": len(active),
                    "verdict": "supported" if difference > 0 else "rejected",
                    "scope": "Development evidence; formal test in the single Week 7 holdout run.",
                }
            ]
        ),
        active,
    )


def momentum_validation(
    results: dict[str, Result],
    cash: pd.Series,
    factors: pd.DataFrame,
    settings: dict[str, Any],
):
    windows = results["momentum_equal_weight"].monthly
    published = factor_windows(factors, windows)["mom"].rename("published_mom")
    joined = pd.DataFrame({"published_mom": published})
    summaries = []
    for name in ("momentum_equal_weight", "momentum_value_weight"):
        spread = results[name].monthly["gross"] - cash.reindex(windows.index)
        joined[name] = spread
        paired = joined[["published_mom", name]].dropna()
        actual, mom = paired[name], paired["published_mom"]
        correlation = float(actual.corr(mom))
        threshold = settings["minimum_momentum_correlation"]
        summaries.append(
            {
                "portfolio": name,
                "correlation": correlation,
                "minimum_correlation": threshold,
                "status": "pass" if correlation >= threshold else "fail",
                "months": len(paired),
                "mean_monthly_spread": actual.mean(),
                "mean_monthly_mom": mom.mean(),
                "nw_t_spread": newey_west(actual, settings["newey_west_lags"]),
                "nw_t_mom": newey_west(mom, settings["newey_west_lags"]),
                "sign_agreement": float((np.sign(actual) == np.sign(mom)).mean()),
                "sign_of_mean_agrees": bool(
                    np.sign(actual.mean()) == np.sign(mom.mean())
                ),
                "volatility_ratio": actual.std(ddof=1) / mom.std(ddof=1),
            }
        )
    return pd.DataFrame(summaries), joined


def long_form(results, attribute):
    return pd.concat(
        [
            getattr(result, attribute).assign(portfolio=name)
            for name, result in results.items()
        ]
    )


def all_performance(results, benchmarks, factors, lags):
    perf, estimates = [], []
    cash = benchmarks["cash"].monthly["gross"]
    spy = benchmarks["SPY"].monthly["gross"]
    for name, result in results.items():
        index = result.monthly.index
        momentum = name.startswith("momentum_")
        published = factor_windows(factors, result.monthly)
        bench_name = "published_mom" if momentum else "SPY"
        benchmark = published["mom"] if momentum else spy.reindex(index)
        comparators = {bench_name: benchmark}
        if name.startswith("mandate_growth_"):
            comparators = {
                "growth_benchmark": benchmarks["growth_benchmark"]
                .monthly["gross"]
                .reindex(index),
                **comparators,
            }
        gross_cagr = float(
            (1.0 + result.monthly["gross"]).prod() ** (12.0 / len(index)) - 1.0
        )
        for view in VIEWS:
            view_costs = result.costs.loc[result.costs["view"].eq(view)]
            monthly_turnover = float(view_costs["turnover"].mean())
            annual_cost = float(view_costs["fee"].mean()) * 12e4
            values = result.monthly[view]
            for comparator, reference in comparators.items():
                row = performance(
                    values, result.daily[view], reference, cash.reindex(index)
                )
                perf.append(
                    dict(
                        portfolio=name,
                        view=view,
                        benchmark=comparator,
                        **row,
                        mean_monthly_turnover=monthly_turnover,
                        annualized_turnover=12 * monthly_turnover,
                        annual_cost_drag_bps=annual_cost,
                        cagr_cost_drag=gross_cagr - row["cagr"],
                    )
                )
                if view != "net_flat":
                    response = (
                        values
                        if momentum or name == "rf_decile_long_short"
                        else values - reference
                    )
                    estimates.append(
                        attribution(response, published, lags).assign(
                            portfolio=name,
                            view=view,
                            benchmark=comparator,
                            response=(
                                "raw"
                                if momentum or name == "rf_decile_long_short"
                                else "active"
                            ),
                        )
                    )
    return pd.DataFrame(perf), pd.concat(estimates, ignore_index=True)


def format_axes(axis):
    axis.tick_params(top=True, right=True, direction="in")
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(True)


def report_figures(folder, results, benchmarks, momentum, attribution_table):
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]}
    )

    def draw(ax, values: pd.Series, label: str, index: int):
        ax.plot(
            values.index,
            values,
            color=COLOR[index % 3],
            linestyle=STYLE[index % 3],
            label=label,
        )

    def save(fig, name):
        for axis in fig.axes:
            format_axes(axis)
        fig.tight_layout()
        fig.savefig(folder / f"W05_{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, (column, label) in enumerate(
        (
            ("published_mom", "Published MOM"),
            ("momentum_equal_weight", "Equal-weight spread"),
            ("momentum_value_weight", "Value-weight spread"),
        )
    ):
        draw(axes[0], (1.0 + momentum[column]).cumprod(), label, i)
    axes[0].set(ylabel="Growth of one dollar", title="Momentum replication")
    axes[0].legend(frameon=False)
    axes[1].scatter(
        momentum["published_mom"],
        momentum["momentum_equal_weight"],
        s=10,
        color=COLOR[1],
    )
    axes[1].set(
        xlabel="Published MOM return",
        ylabel="Equal-weight spread",
        title="Monthly alignment",
    )
    save(fig, "Momentum_Replication")

    mandates = (
        "mandate_conservative_rf",
        "mandate_balanced_rf",
        "mandate_growth_thematic_rf",
    )
    labels = ("Conservative", "Balanced", "Growth/Thematic")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for name, label, ax in zip(mandates, labels, axes, strict=True):
        comparator = "growth_benchmark" if name == mandates[-1] else "SPY"
        draw(
            ax,
            (1.0 + results[name].monthly["net_full"]).cumprod(),
            "Net of full costs",
            1,
        )
        draw(
            ax,
            (1.0 + benchmarks[comparator].monthly["gross"]).cumprod(),
            "Benchmark",
            0,
        )
        ax.set(title=label, ylabel="Monthly NAV")
        ax.legend(frameon=False, fontsize=8)
    save(fig, "Mandate_NAV")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for name, label, ax in zip(
        ("rf_decile_long_short", "h3_rf_top_quintile", "mandate_balanced_rf", "rf_hrp"),
        ("Decile long-short", "Top-quintile", "Mean-variance", "HRP"),
        axes.flat,
        strict=True,
    ):
        for j, (view, legend) in enumerate(
            zip(VIEWS, ("Gross", "Flat cost", "Full cost"), strict=True)
        ):
            draw(ax, (1.0 + results[name].monthly[view]).cumprod(), legend, j)
        ax.set(title=label, ylabel="Monthly NAV")
        ax.legend(frameon=False, fontsize=8)
    save(fig, "Gross_and_Net")

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (name, label) in enumerate(zip(mandates, labels, strict=True)):
        curve = (1.0 + results[name].daily["net_full"]).cumprod()
        draw(ax, curve / curve.cummax().clip(lower=1.0) - 1.0, label, i)
    ax.set(ylabel="Daily drawdown")
    ax.legend(frameon=False)
    save(fig, "Drawdowns")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for i, (name, label) in enumerate(zip(mandates, labels, strict=True)):
        costs = results[name].costs
        data = costs.loc[costs["view"].eq("net_full")].set_index("date")
        draw(axes[0], 100.0 * data["turnover"], label, i)
        draw(axes[1], 1.0e4 * data["fee"], label, i)
    axes[0].set(ylabel="One-way turnover (%)")
    axes[1].set(ylabel="Full cost (bps)")
    axes[0].legend(frameon=False)
    save(fig, "Turnover_and_Costs")

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (name, label) in enumerate(zip(mandates, labels, strict=True)):
        comparator = "growth_benchmark" if name == mandates[-1] else "SPY"
        data = (
            attribution_table.loc[
                attribution_table["portfolio"].eq(name)
                & attribution_table["view"].eq("net_full")
                & attribution_table["benchmark"].eq(comparator)
            ]
            .set_index("term")
            .loc[ATTRIBUTION]
        )
        y = np.arange(len(ATTRIBUTION)) + (i - 1) * 0.19
        ax.errorbar(
            data["coefficient"],
            y,
            xerr=[
                data["coefficient"] - data["low_95"],
                data["high_95"] - data["coefficient"],
            ],
            color=COLOR[i],
            fmt="o",
            markersize=4,
            label=label,
        )
    ax.set(
        yticks=np.arange(len(ATTRIBUTION)),
        yticklabels=ATTRIBUTION,
        xlabel="Factor beta with 95% HAC interval",
    )
    ax.axvline(0.0, color="black", linewidth=0.7)
    ax.legend(frameon=False)
    save(fig, "Factor_Betas")


def pytest_count(path: Path | None) -> int:
    if path is None:
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "tests", "-q"],
            check=True,
            capture_output=True,
            text=True,
        )
        output = run.stdout
    else:
        output = path.read_text(encoding="utf-8")
    matches = re.findall(r"\b(\d+) passed\b", output)
    if not matches or re.search(r"\b\d+ failed\b", output):
        raise ValueError("The test log does not contain a passing pytest summary.")
    return int(matches[-1])


def validation_markdown(path: Path, table, reconciliation, count: int, smoke: bool):
    lines = [
        "# Week 5 Engine Validation",
        "",
        (
            "This run uses development data. Week 5 smoke mode was used."
            if smoke
            else "This run uses development data. The holdout remains locked."
        ),
        "",
        (
            "The engine spread is gross portfolio return less the return on collateral cash. "
            "The portfolio uses open-to-open prices. Published MOM is compounded from the "
            "entry session through the session before the exit and uses close-to-close returns."
        ),
        "",
        (
            "| Replication | Months | Monthly correlation | Configured minimum | Status "
            "| Mean spread | Mean MOM | NW t (spread) | NW t (MOM) | Sign agreement | Volatility ratio |"
        ),
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            f"| {row.portfolio} | {row.months} | {row.correlation:.4f} | "
            f"{row.minimum_correlation:.2f} | {row.status} | {row.mean_monthly_spread:.4%} | "
            f"{row.mean_monthly_mom:.4%} | {row.nw_t_spread:.3f} | {row.nw_t_mom:.3f} | "
            f"{row.sign_agreement:.2%} | {row.volatility_ratio:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Reconciliation",
            "",
            "| Portfolio | Cost view | Maximum absolute error |",
            "|---|---|---:|",
        ]
    )
    for row in reconciliation.itertuples(index=False):
        lines.append(
            f"| {row.portfolio} | {row.view} | {row.maximum_absolute_error:.3e} |"
        )
    lines.extend(
        ["", f"Pytest checks passed in the accompanying test run — {count}.", ""]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_output(
    output,
    smoke,
    settings,
    coverage,
    results,
    benchmarks,
    factors,
    constraints,
    infeasible,
    benchmark_coverage,
    realized,
    test_log,
):
    checks = pytest_count(test_log)
    reports = output / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    lags = settings["development"]["newey_west_lags"]
    spy = benchmarks["SPY"].monthly["gross"]
    cash = benchmarks["cash"].monthly["gross"]
    h3, h3_monthly = h3_table(results, spy, lags)
    validation, momentum = momentum_validation(
        results, cash, factors, settings["development"]
    )
    perf, estimates = all_performance(results, benchmarks, factors, lags)
    combined = {**results, **benchmarks}
    reconciliation = pd.DataFrame(
        [
            {
                "portfolio": name,
                "view": view,
                "maximum_absolute_error": error,
            }
            for name, result in combined.items()
            for view, error in result.monthly.attrs["reconciliation_by_view"].items()
        ]
    )
    binding = pd.DataFrame(
        constraints,
        columns=[
            "date",
            "portfolio",
            "constraint",
            "slack",
            "binding",
            "status",
            "solver_status",
            "solver_attempt",
        ],
    )
    missed = pd.DataFrame(
        infeasible,
        columns=["date", "portfolio", "status", "solver_status", "solver_attempt"],
    )
    mandate_names = [name for name in results if name.startswith("mandate_")]
    failures = (
        missed.groupby(["portfolio", "status"])
        .size()
        .unstack(fill_value=0)
        .reindex(
            index=mandate_names,
            columns=[
                "turnover_relaxed",
                "hold_infeasible",
                "hold_infeasible_thematic_cap",
                "solver_error",
            ],
            fill_value=0,
        )
        .rename_axis("portfolio")
        .reset_index()
    )
    cap = (
        pd.DataFrame(benchmark_coverage)
        .set_index("date")
        .join(benchmarks["cap_weighted"].monthly["gross"].rename("cap_weighted_return"))
        .join(spy.rename("spy_return"))
    )
    cap["active_return"] = cap["cap_weighted_return"] - cap["spy_return"]
    event_tables = {
        name: pd.concat(
            [
                result.events[name].assign(portfolio=label)
                for label, result in results.items()
            ],
            ignore_index=True,
        )
        for name in next(iter(results.values())).events
    }
    identifiers = ["portfolio", "benchmark"]
    wide = perf.pivot(index=identifiers, columns="view")
    wide.columns = [f"{metric}_{view}" for metric, view in wide.columns]
    tables = {
        "prediction_coverage": coverage,
        "performance_summary": wide.reset_index(),
        "performance_by_cost_view": perf,
        "h3_result": h3,
        "h3_monthly_active": h3_monthly.reset_index(),
        "factor_attribution": estimates,
        "turnover_costs": long_form(results, "costs"),
        "constraint_binding": binding,
        "realized_constraints": realized,
        "constraint_binding_summary": binding.loc[binding["binding"].notna()]
        .groupby(["portfolio", "constraint"], as_index=False)["binding"]
        .agg(months="size", binding_frequency="mean"),
        "infeasible_months": missed,
        "infeasible_summary": failures,
        "benchmark_coverage": cap.reset_index(),
        "engine_validation": validation,
        "momentum_monthly": momentum.reset_index(),
        "reconciliation": reconciliation,
        **event_tables,
    }
    for name, table in tables.items():
        table.to_csv(reports / f"{name}.csv", index=False)
    for name, attr in (
        ("weights", "weights"),
        ("returns_monthly", "monthly"),
        ("returns_daily", "daily"),
        ("nav_ledger", "nav"),
    ):
        frame = long_form(combined if attr != "weights" else results, attr)
        if attr in {"monthly", "daily"}:
            frame = frame.reset_index()
        parquet(frame, output / f"{name}.parquet")
    doc = output if smoke else Path("docs")
    report_figures(doc / "figures", results, benchmarks, momentum, estimates)
    validation_markdown(
        doc / "W05_Engine_Validation.md",
        validation,
        reconciliation,
        checks,
        smoke,
    )
    row = h3.iloc[0]
    print(
        f"Development H3 {row['verdict']}: net IR RF minus OLS-3 = {row['net_ir_difference']:.6f}."
    )
    print(
        f"Engine momentum replication: {validation.iloc[0]['status']}. Output: {output}."
    )
