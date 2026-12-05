"""Week 5 signal portfolios, mandates, benchmark ledgers and trial sequence."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ingen_qr.backtest.engine import CASH, Result, run_engine
from ingen_qr.backtest.market import cash_rates, guard_dates, read_factors
from ingen_qr.portfolio.construction import (
    RiskModel,
    cap_weights,
    covariances,
    decile,
    equal,
    estimate_risk,
    hrp,
    optimize,
    ranked,
    risk_returns,
)
from ingen_qr.week4.common import config, parquet
from ingen_qr.week5_corrected import corrected_inputs, verify_h3_months
from ingen_qr.week5_inputs import Inputs, investable, source_inputs
from ingen_qr.week5_reports import write_output
from ingen_qr.week5_trials import export, file_params, trial

CONFIG = Path("configs/week5.yaml")


@dataclass(frozen=True)
class Scenario:
    name: str
    method: str
    signal: str
    mandate: str = ""
    sensitivity: str = ""

    @property
    def growth(self) -> bool:
        return self.mandate == "growth_thematic"


SCENARIOS = [
    Scenario("h3_rf_top_quintile", "top", "random_forest"),
    Scenario("h3_ols3_top_quintile", "top", "ols3"),
    Scenario("rf_decile_long_short", "decile", "random_forest"),
    Scenario("rf_hrp", "hrp", "random_forest"),
    Scenario("mandate_conservative_rf", "mvo", "random_forest", "conservative"),
    Scenario("mandate_balanced_rf", "mvo", "random_forest", "balanced"),
    Scenario("mandate_growth_thematic_rf", "mvo", "random_forest", "growth_thematic"),
    Scenario("mandate_balanced_ols3", "mvo", "ols3", "balanced"),
    Scenario("h3_rf_haircut", "top", "random_forest", sensitivity="haircut"),
    Scenario("h3_ols3_haircut", "top", "ols3", sensitivity="haircut"),
    Scenario(
        "mandate_balanced_rf_haircut", "mvo", "random_forest", "balanced", "haircut"
    ),
    Scenario(
        "mandate_growth_thematic_shrinkage",
        "mvo",
        "random_forest",
        "growth_thematic",
        "shrinkage",
    ),
]


def months(first: str, last: str) -> pd.PeriodIndex:
    values = pd.period_range(first, last, freq="M")
    guard_dates(values.to_timestamp(), "Week 5 configured months")
    if values.empty:
        raise ValueError("The Week 5 date range is empty.")
    return values


class Study:
    """Keep forecasts separate from execution and reuse common monthly risk inputs."""

    def __init__(self, inputs: Inputs, settings: dict[str, Any], last: str):
        self.settings = settings
        self.market = inputs.market
        self.rules = settings["construction"]
        periods = months(settings["development"]["first"], last)
        validation = months(settings["development"]["momentum_first"], last)
        self.entries = pd.DatetimeIndex([self.market.entry(month) for month in periods])
        self.validation_entries = pd.DatetimeIndex(
            [self.market.entry(month) for month in validation]
        )
        self.terminal = self.market.entry(periods[-1] + 1)
        self.rates = cash_rates(inputs.rate_path, self.market, self.validation_entries)
        self.core = self.by_month(investable(inputs.core))
        self.theme = self.by_month(investable(inputs.theme))
        self.scores = {
            (date, model): frame.set_index("ticker")["prediction"]
            for (date, model), frame in inputs.predictions.groupby(["date", "model"])
        }
        self.constraints: list[dict[str, Any]] = []
        self.infeasible: list[dict[str, Any]] = []
        self.coverage: list[dict[str, Any]] = []
        self.risks: dict[
            pd.Timestamp, tuple[pd.Index, RiskModel, pd.Series, pd.Series]
        ] = {}
        self.proxies = {}
        self.cap_weights = {}
        for date in self.validation_entries:
            core = self.core[date]
            caps = np.exp(core["log_market_cap"]).dropna()
            self.cap_weights[date] = caps / caps.sum()
            panel = pd.concat([core, self.theme.get(date, pd.DataFrame())])
            panel = panel.loc[~panel.index.duplicated()]
            amihud = panel["amihud_21d"].where(panel["amihud_21d"].ge(0.0))
            self.proxies[date] = pd.DataFrame(
                {
                    "amihud": amihud,
                    "half_spread": self.market.spreads(
                        date, panel.index, settings["cost"]
                    ),
                }
            )

    @staticmethod
    def by_month(frame: pd.DataFrame) -> dict[pd.Timestamp, pd.DataFrame]:
        return {
            pd.Timestamp(str(date)): group.set_index("ticker").sort_index()
            for date, group in frame.groupby("date")
        }

    def risk(self, date: pd.Timestamp):
        if date not in self.risks:
            cap = self.cap_weights[date]
            benchmark_returns = risk_returns(
                self.market,
                date,
                self.core[date].index.append(pd.Index(["SPY"])),
                self.rules,
            )
            if "SPY" not in benchmark_returns or benchmark_returns["SPY"].var() <= 0:
                raise ValueError(f"SPY risk history is insufficient at {date.date()}.")
            names = benchmark_returns.columns.drop("SPY")
            eligible_cap = cap.reindex(names, fill_value=0.0)
            covered = eligible_cap.sum()
            benchmark = eligible_cap / covered if covered > 0.0 else eligible_cap
            risk = estimate_risk(
                benchmark_returns.loc[:, names], benchmark_returns["SPY"], benchmark
            )
            self.coverage.append(
                {
                    "date": date,
                    "investable_names": len(self.core[date]),
                    "market_cap_names": len(cap),
                    "market_cap_name_share": len(cap) / len(self.core[date]),
                    "risk_eligible_names": len(names),
                    "missing_market_cap_names": len(self.core[date]) - len(cap),
                    "risk_eligible_missing_market_cap": int(
                        (~names.isin(cap.index)).sum()
                    ),
                    "risk_excluded_names": len(self.core[date]) - len(names),
                    "covered_benchmark_weight": covered,
                    "benchmark_spy_tracking_error": float(np.sqrt(risk.gap_variance)),
                }
            )
            sectors = self.core[date]["sector"].reindex(names)
            self.risks[date] = names, risk, benchmark, sectors
        return self.risks[date]

    def weights(self, scenario: Scenario):
        split_core = pd.Series(dtype=float)
        split_theme = pd.Series(dtype=float)

        def allocate(
            date: pd.Timestamp, drift: pd.Series, first: bool
        ) -> pd.Series | None:
            nonlocal split_core, split_theme
            signal = self.scores[(date, scenario.signal)]
            if scenario.method == "top":
                return equal(ranked(signal, self.rules["top_fraction"]))
            if scenario.method == "decile":
                return decile(signal, self.rules["decile_fraction"])
            if scenario.method == "hrp":
                selected = ranked(signal, self.rules["top_fraction"])
                returns = risk_returns(self.market, date, selected, self.rules)
                if returns.shape[1] == 0:
                    raise ValueError(f"HRP has no eligible stocks at {date.date()}.")
                covariance = pd.DataFrame(
                    covariances(returns), index=returns.columns, columns=returns.columns
                )
                weights = cap_weights(hrp(covariance), self.rules["hrp_name_cap"])
                slack = float(self.rules["hrp_name_cap"] - weights.max())
                self.constraints.append(
                    {
                        "date": date,
                        "portfolio": scenario.name,
                        "constraint": "absolute_name",
                        "slack": slack,
                        "binding": abs(slack) <= self.rules["binding_tolerance"],
                        "status": "allocated",
                    }
                )
                return weights

            names, risk, benchmark, sectors = self.risk(date)
            scores = signal.reindex(names)
            if scores.isna().any():
                raise ValueError(f"Missing optimizer scores at {date.date()}.")
            ranks = scores.rank()
            alpha = (ranks - ranks.mean()) / max(float(ranks.std(ddof=0)), 1e-12)
            mandate = self.settings["mandates"][
                scenario.mandate if not scenario.growth else "balanced"
            ].copy()
            core_weight = self.rules["core_weight"]
            caps = None
            theme = pd.Series(dtype=float)
            if scenario.growth:
                model = (
                    "shrinkage"
                    if scenario.sensitivity == "shrinkage"
                    else "sp500_rf_transfer"
                )
                theme_score = self.scores.get((date, model))
                if theme_score is None and model == "shrinkage":
                    # The Week 4 remedy is unavailable before its mature training minimum.
                    theme_score = self.scores.get((date, "sp500_rf_transfer"))
                if theme_score is not None:
                    theme = equal(ranked(theme_score, self.rules["theme_fraction"])) * (
                        1.0 - core_weight
                    )
                if theme.gt(self.rules["growth_name_cap"]).any():
                    self.infeasible.append(
                        {
                            "date": date,
                            "portfolio": scenario.name,
                            "status": "hold_infeasible_thematic_cap",
                        }
                    )
                    return None
                caps = (
                    self.rules["growth_name_cap"] - theme.reindex(names, fill_value=0.0)
                ) / core_weight
                previous_total = split_core.add(split_theme, fill_value=0.0)
                active = previous_total.loc[previous_total.gt(0.0)]
                core_share = split_core.reindex(active.index, fill_value=0.0) / active
                drift = (
                    drift
                    * core_share.reindex(drift.index, fill_value=0.0)
                    / core_weight
                )
                mandate["tracking_error"] = self.settings["mandates"][
                    "growth_thematic"
                ]["core_tracking_error"]
            answer = optimize(
                alpha, risk, benchmark, sectors, drift, mandate, first, caps
            )
            for attempt in answer.solver_error_attempts:
                failure = {
                    "date": date,
                    "portfolio": scenario.name,
                    "status": "solver_error",
                    "solver_status": "solver_error",
                    "solver_attempt": attempt,
                }
                self.infeasible.append(failure)
                self.constraints.append({**failure, "constraint": "solver_attempt"})
            if answer.status not in {"optimal", "optimal_inaccurate"}:
                self.infeasible.append(
                    {
                        "date": date,
                        "portfolio": scenario.name,
                        "status": answer.status,
                        "solver_status": answer.solver_status,
                    }
                )
            for constraint, slack in answer.slacks.items():
                self.constraints.append(
                    {
                        "date": date,
                        "portfolio": scenario.name,
                        "constraint": constraint,
                        "slack": slack,
                        "binding": abs(slack) <= self.rules["binding_tolerance"],
                        "status": answer.status,
                        "solver_status": answer.solver_status,
                    }
                )
            if answer.weights is None:
                return None
            if scenario.growth:
                split_core, split_theme = answer.weights * core_weight, theme
                return split_core.add(split_theme, fill_value=0.0)
            return answer.weights

        return allocate

    def execute(
        self,
        target: Callable,
        *,
        validation=False,
        long_only=True,
        charge=True,
        haircut=None,
    ) -> Result:
        entries = self.validation_entries if validation else self.entries
        return run_engine(
            self.market,
            entries,
            self.terminal,
            target,
            self.rates,
            self.proxies,
            self.settings["cost"],
            self.settings["execution"],
            haircut=(
                self.settings["execution"]["base_haircut"]
                if haircut is None
                else haircut
            ),
            long_only=long_only,
            charge=charge,
        )

    def benchmarks(self):
        def spy(date, drift, first):
            return pd.Series({"SPY": 1.0})

        def cash(date, drift, first):
            return pd.Series(dtype=float)

        def growth(date, drift, first):
            names = self.theme[date].index
            weight = self.rules["core_weight"]
            return pd.concat(
                [pd.Series({"SPY": weight}), equal(names) * (1.0 - weight)]
            )

        def capitalization(date, drift, first):
            return self.cap_weights[date]

        return {
            "SPY": self.execute(spy, charge=False),
            "cash": self.execute(cash, validation=True, charge=False),
            "growth_benchmark": self.execute(growth, charge=False),
            "cap_weighted": self.execute(capitalization, charge=False),
        }

    def momentum(self, value_weighted: bool):
        def target(date, drift, first):
            raw = self.core[date]
            signal = raw["momentum_252_21d"]
            cap = np.exp(raw["log_market_cap"]) if value_weighted else None
            if cap is not None:
                signal = signal.loc[cap.notna()]
            return decile(signal, self.rules["decile_fraction"], cap)

        return target

    def realized_constraints(self, results):
        rows = []
        for scenario in SCENARIOS:
            if not scenario.mandate or scenario.name not in results:
                continue
            if scenario.growth:
                for (date, view), group in results[scenario.name].weights.groupby(
                    ["date", "view"]
                ):
                    maximum = group.loc[~group["ticker"].eq(CASH), "actual"].max()
                    rows.append(
                        {
                            "date": date,
                            "portfolio": scenario.name,
                            "view": view,
                            "max_name_weight": maximum,
                            "absolute_name_cap": self.rules["growth_name_cap"],
                        }
                    )
                continue
            settings = self.settings["mandates"][scenario.mandate]
            for (date, view), group in results[scenario.name].weights.groupby(
                ["date", "view"]
            ):
                index, risk, benchmark, sectors = self.risk(date)
                positions = group.set_index("ticker")["actual"].drop(
                    index=CASH, errors="ignore"
                )
                aligned = positions.reindex(index, fill_value=0.0).to_numpy(dtype=float)
                unmatched = float(
                    positions.loc[~positions.index.isin(index)].abs().sum()
                )
                if unmatched > 1e-10:
                    te, beta = np.nan, np.nan
                else:
                    te = risk.tracking_error(aligned - benchmark.to_numpy(dtype=float))
                    beta = risk.beta(aligned)
                actual = positions.reindex(index, fill_value=0.0)
                sector_active = (actual - benchmark).groupby(sectors).sum().abs().max()
                rows.append(
                    {
                        "date": date,
                        "portfolio": scenario.name,
                        "view": view,
                        "tracking_error": te,
                        "beta": beta,
                        "unmodeled_weight": unmatched,
                        "max_name_active": float((actual - benchmark).max()),
                        "max_sector_active": float(sector_active),
                        "tracking_error_cap": settings["tracking_error"],
                        "name_cap": settings["active_name_cap"],
                        "sector_cap": settings["sector_cap"],
                    }
                )
        return pd.DataFrame(rows)


def planned_scenarios(skip_reason: str | None) -> tuple[list[Scenario], pd.DataFrame]:
    selected, skipped = [], []
    for scenario in SCENARIOS:
        if scenario.sensitivity == "shrinkage" and skip_reason is not None:
            skipped.append({"portfolio": scenario.name, "reason": skip_reason})
        else:
            selected.append(scenario)
    return selected, pd.DataFrame(skipped, columns=["portfolio", "reason"])


def run(
    config_path: Path,
    smoke: bool,
    sic: Path | None,
    test_log: Path | None,
    corrected: bool = False,
) -> None:
    settings = config(config_path)
    development = settings["development"]
    last = development["smoke_last"] if smoke else development["last"]
    guard_dates([(pd.Period(last, "M") + 1).start_time], "terminal rebalance")
    output = Path("data/week5_smoke" if smoke else "data/week5")
    if corrected:
        if smoke:
            raise ValueError("Use --share-fix for the full development run.")
        output = Path("data/week5_corrected")
        print("Loading saved corrected core and frozen thematic scores.", flush=True)
        inputs = corrected_inputs(development, sic)
    else:
        inputs = source_inputs(last, sic)
    output.mkdir(parents=True, exist_ok=True)
    run_params = {"input_set": "corrected_core_frozen_theme"} if corrected else {}
    parquet(inputs.predictions, output / "predictions_full.parquet")
    selected, skipped = planned_scenarios(inputs.shrinkage_skip_reason)
    reports = output / "reports"
    reports.mkdir(exist_ok=True)
    skipped.to_csv(reports / "skipped_scenarios.csv", index=False)
    for row in skipped.itertuples(index=False):
        print(f"Skipping {row.portfolio}: {row.reason}", flush=True)
    factors = read_factors(inputs.market_path)
    study = Study(inputs, settings, last)
    factor_sessions = study.market.sessions[
        (study.market.sessions >= study.validation_entries[0])
        & (study.market.sessions < study.terminal)
    ]
    incomplete = factors.reindex(factor_sessions).isna().any(axis=1)
    if incomplete.any():
        first_missing = incomplete.index[incomplete][0]
        raise ValueError(
            f"Incomplete development factors on {first_missing.date()} in {inputs.market_path}."
        )
    results: dict[str, Result] = {}
    try:
        with trial(
            "engine_validation_momentum",
            file_params(config_path, {"period_end": last, **run_params}),
            smoke,
        ) as log:
            results["momentum_equal_weight"] = study.execute(
                study.momentum(False), validation=True, long_only=False
            )
            results["momentum_value_weight"] = study.execute(
                study.momentum(True), validation=True, long_only=False
            )
            log.log_metric("months", len(study.validation_entries))
        for scenario in selected:
            print(f"Running {scenario.name}", flush=True)
            with trial(
                scenario.name,
                file_params(config_path, {**scenario.__dict__, **run_params}),
                smoke,
            ) as log:
                results[scenario.name] = study.execute(
                    study.weights(scenario),
                    long_only=scenario.method != "decile",
                    haircut=(
                        settings["execution"]["haircut_sensitivity"]
                        if scenario.sensitivity == "haircut"
                        else None
                    ),
                )
                log.log_metric("months", len(study.entries))
                log.log_metric(
                    "reconciliation_error",
                    results[scenario.name].monthly.attrs["reconciliation_error"],
                )
        benchmarks = study.benchmarks()
        if corrected:
            verify_h3_months(results, benchmarks)
        write_output(
            output,
            smoke,
            settings,
            inputs.coverage,
            results,
            benchmarks,
            factors,
            study.constraints,
            study.infeasible,
            study.coverage,
            study.realized_constraints(results),
            test_log,
        )
    finally:
        if not smoke:
            export(Path("docs/W05_Experiment_Log.csv"))
