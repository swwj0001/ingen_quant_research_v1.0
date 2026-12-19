"""Numeric outputs and reproducible figures only."""

from pathlib import Path

import numpy as np
import pandas as pd

from ingen_qr.week4.common import KEYS

from .paths import FIX, NOTICE, OLD, SET, W2, W3, W4, csv, read
from .portfolios import scenarios
from .stats import cscv, dsr, ratio, verdict


def ic_table(frame):
    results = {}
    for pool, block in frame.groupby("universe"):
        for col in block.drop(
            columns=[*KEYS, "universe", "label_excess_return"]
        ).dropna(axis=1, how="all"):
            name = col if pool == "core" else "thematic_" + col
            scores = block[["date", col, "label_excess_return"]].dropna()
            ranks = scores.groupby("date")[[col, "label_excess_return"]].rank()
            results[name] = (
                ranks[col].groupby(scores.date).corr(ranks.label_excess_return)
            )
    return pd.DataFrame(results).sort_index()


def historical(pred, out):
    data = pred.loc[pred.universe.eq("core")]
    baseline = csv(W2 / "reports/benchmark_predictions.csv")
    history = [("W02", "ols3", baseline.loc[baseline.model.eq("ols3")])]
    for stage, folder in [("W05_original", OLD), ("W05_share_patch", FIX)]:
        table = read(folder / "predictions_full.parquet")
        for model, col in [("random_forest", "rf"), ("ols3", "ols3")]:
            history.append(
                (
                    stage,
                    col,
                    table.loc[table.universe.eq("core") & table.model.eq(model)],
                )
            )
    w3 = read(W3 / "predictions.parquet")
    for model, col in [("ensemble_top3", "ensemble"), ("lightgbm", "lightgbm")]:
        history.append(("W03", col, w3.loc[w3.model.eq(model)]))
    for p in sorted(
        (W4 / "incremental/rf_sentiment_change").glob("*/predictions.parquet")
    ):
        history.append(("W04_" + p.parent.name[:8], "text", read(p)))
    rows = []
    for source, col, prior in history:
        joined = (
            data[KEYS + [col, "label_excess_return"]]
            .merge(prior[KEYS + ["prediction"]], on=KEYS, validate="one_to_one")
            .dropna()
        )
        if joined.empty:
            raise ValueError("No common observations for " + source)
        old = ic_table(joined.assign(universe="core"))
        rows.append(
            {
                "source": source,
                "model": col,
                "matched": len(joined),
                "max_abs_delta": (joined[col] - joined.prediction).abs().max(),
                "old_rank_ic": old.prediction.mean(),
                "revised_rank_ic": old[col].mean(),
                "delta": (old[col] - old.prediction).mean(),
            }
        )
    pd.DataFrame(rows).to_csv(out / "matched_history.csv", index=False)


def compare(out):
    tabs = []
    models = {
        "RF": "rf",
        "Ensemble": "ensemble",
        "LightGBM": "lightgbm",
        "OLS-3": "ols3",
    }
    obs = []
    revised = csv(out / "rank_ic.csv").set_index("date")
    for source in Path("data").glob("week6*/tables/model_audit.csv"):
        if "smoke" in source.parts[1]:
            continue
        prior = csv(source)
        for name, model in models.items():
            old = prior.loc[prior.model.eq(name)].set_index("date").rank_ic
            both = pd.concat(
                [old.rename("old"), revised[model].rename("revised")], axis=1
            ).dropna()
            if len(both):
                obs.append(
                    {
                        "source": source.parts[1],
                        "model": model,
                        "common_months": len(both),
                        "old": both.old.mean(),
                        "revised": both.revised.mean(),
                        "difference": (both.revised - both.old).mean(),
                        "comparison": "monthly aggregate; cohorts may differ",
                    }
                )
    if obs:
        pd.DataFrame(obs).to_csv(out / "w06_reconciliation.csv", index=False)
    for source, folder in [("W05_original", OLD), ("W05_share_patch", FIX)]:
        tabs.append(
            pd.read_csv(folder / "reports/h3_result.csv").assign(version=source)
        )
    for p in Path("data").glob("week6*/tables/h3_comparison.csv"):
        tabs.append(pd.read_csv(p).assign(version=p.parts[1]))
    v = pd.read_csv(out / "robustness.csv").set_index("scenario")
    a, b = v.loc["rf", "ir"], v.loc["ols3", "ir"]
    tabs.append(
        pd.DataFrame(
            [
                {
                    "version": "W07_revised",
                    "net_ir_rf": a,
                    "net_ir_ols3": b,
                    "net_ir_difference": a - b,
                    "months": v.loc["rf", "months"],
                }
            ]
        )
    )
    pd.concat(tabs, ignore_index=True).to_csv(out / "h3_history.csv", index=False)
    compare_portfolios(out)


def compare_portfolios(out):
    keys = ["portfolio", "benchmark"]
    a, b = [
        pd.read_csv(p / "reports/performance_summary.csv").set_index(keys)
        for p in (OLD, FIX)
    ]
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Duplicate portfolio and benchmark combination.")
    if len(a.index.symmetric_difference(b.index)):
        raise ValueError("Week 5 portfolio or benchmark coverage changed.")
    b = b.reindex(a.index)
    cols = [
        "cagr_net_flat",
        "information_ratio_net_flat",
        "mean_monthly_turnover_net_flat",
        "maximum_drawdown_net_flat",
    ]
    pd.concat(
        [
            a[cols].add_suffix("_original"),
            b[cols].add_suffix("_corrected"),
            (b[cols] - a[cols]).add_suffix("_delta"),
        ],
        axis=1,
    ).to_csv(out / "w05_reconciliation.csv")


def monitor(meta, x, ic, ledger, out):
    cfg = SET["monitor"]
    ref = meta.date.between("2022-01-01", "2023-11-30")
    if not ref.any():
        return
    rows = []
    for name in x:
        base = x.loc[ref, name]
        edges = np.unique(np.r_[-np.inf, base.quantile(np.arange(0.1, 1, 0.1)), np.inf])

        def freq(a, edges=edges):
            counts = np.histogram(a, bins=edges)[0] + 0.5
            return counts / counts.sum()

        b = freq(base)
        for day, grp in x.loc[meta.date.isin(ic.index), name].groupby(meta.date):
            g = freq(grp)
            psi = ((g - b) * np.log(g / b)).sum()
            rows.append(
                {"date": day, "feature": name, "psi": psi, "alert": psi > cfg["psi"]}
            )
    pd.DataFrame(rows).to_csv(out / "feature_psi.csv", index=False)
    roll = ic.rf.rolling(cfg["ic_window"]).mean()
    turnover = ledger["rf"].turnover
    pd.DataFrame(
        {
            "rolling_ic": roll,
            "ic_alert": roll < cfg["min_ic"],
            "turnover": turnover,
            "turnover_alert": turnover > cfg["turnover"],
        }
    ).to_csv(out / "monitoring.csv")


def report(pred, prices, macro, meta, x, out, trials, dispersion=None):
    final = dispersion is not None
    ic = ic_table(pred)
    ic.to_csv(out / "rank_ic.csv")
    ledger = scenarios(pred, prices, macro, final)
    combined = pd.concat(ledger, names=["scenario", "date"]).reset_index()
    combined.to_csv(out / "returns.csv", index=False)
    if not final:
        names = [
            "rf",
            "text",
            "ensemble",
            "ols3",
            "lightgbm",
            "drop_momentum",
            "drop_value",
            *[f"seed_{i}" for i in SET["seeds"][1:]],
        ]
        panel = (
            pd.DataFrame({k: ledger[k].net - ledger[k].cash_return for k in names})
            .T.drop_duplicates()
            .T
        )
        dispersion = float((panel.mean() / panel.std()).std(ddof=1))
        splits = cscv(panel, SET["cscv_blocks"])
        splits.to_csv(out / "cscv.csv", index=False)
        pd.DataFrame(
            [
                {
                    "pbo": splits.logit.le(0).mean(),
                    "splits": len(splits),
                    "strategies": panel.shape[1],
                    "used_months": splits.months.iloc[0],
                    "discarded_earliest": len(panel) - splits.months.iloc[0],
                    "trials": trials,
                    "monthly_sharpe_sd": dispersion,
                }
            ]
        ).to_csv(out / "multiple_testing.csv", index=False)
    rows = []
    for k, t in ledger.items():
        base = k if k in ic else k.split("_")[0]
        excess = t.net - t.cash_return
        net = (1 + t.net).cumprod()
        prob, hurdle = dsr(excess, trials, dispersion)
        rows.append(
            {
                "scenario": k,
                "months": len(t),
                "start": t.index[0],
                "trials": trials,
                "mean_rank_ic": ic.loc[t.index, base].mean(),
                "gross_cagr": (1 + t.gross).prod() ** (12 / len(t)) - 1,
                "net_cagr": net.iloc[-1] ** (12 / len(t)) - 1,
                "sharpe": ratio(excess),
                "dsr": prob,
                "annual_hurdle": hurdle,
                "ir": ratio(t.net - t.spy),
                "turnover": t.turnover.mean(),
                "max_drawdown": (net / net.cummax().clip(lower=1) - 1).min(),
            }
        )
    table = pd.DataFrame(rows)
    detail = table.set_index("scenario")
    if not final:
        pairs = [
            ("drop_momentum", "rf", "drop_momentum"),
            ("drop_value", "rf", "drop_value"),
            ("drop_text", "text", "rf"),
        ]
        changes = []
        for group, full, ablated in pairs:
            a, b = detail.loc[full], detail.loc[ablated]
            changes.append(
                {
                    "removed": group,
                    "baseline": full,
                    "reduced": ablated,
                    "rank_ic_delta": b.mean_rank_ic - a.mean_rank_ic,
                    "net_ir_delta": b.ir - a.ir,
                }
            )
        pd.DataFrame(changes).to_csv(out / "ablation.csv", index=False)
        selection = ["rf"] + [f"seed_{i}" for i in SET["seeds"][1:]]
        detail.loc[selection].assign(seed=SET["seeds"]).to_csv(out / "seeds.csv")
    table.to_csv(out / "robustness.csv", index=False)
    verdict(ic, ledger).to_csv(out / "hypotheses.csv", index=False)
    monitor(meta, x, ic, ledger, out)
    return table


def figures(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = pd.read_csv(out / "returns.csv", parse_dates=["date"])
    t = pd.read_csv(out / "robustness.csv").set_index("scenario")
    palette = ["#17446b", "#947048", "#238178", "#a9424a"]
    for plot in ["growth", "rank_ic", "robustness"]:
        fig, ax = plt.subplots(figsize=(10, 7 if plot == "robustness" else 5))
        keys = ["rf", "ols3", "ensemble", "text"]
        if plot == "growth":
            series = (
                1 + data.pivot(index="date", columns="scenario", values="net")[keys]
            ).cumprod()
            series.plot(ax=ax, color=palette)
            title = "Growth of $1 after one-way costs of 10 bps"
        elif plot == "rank_ic":
            ic = pd.read_csv(out / "rank_ic.csv", index_col=0, parse_dates=True)
            ic[keys].rolling(12).mean().plot(ax=ax, color=palette)
            title = "12-month mean Rank IC"
            ax.axhline(0, color="gray", lw=0.7)
        else:
            t.ir.plot.barh(ax=ax, color=palette[0], fontsize=8)
            title = "Annualized information ratio against SPY"
            ax.axvline(0, color="gray", lw=0.7)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(xlabel="", ylabel="")
        fig.text(
            0.015,
            0.01,
            NOTICE + "   |   " + str(int(t.trials.iloc[0])) + " trials",
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(out / (plot + ".png"), dpi=180)
        plt.close(fig)
