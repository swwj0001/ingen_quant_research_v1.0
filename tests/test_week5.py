"""Price-free and small synthetic checks for the Week 5 research engine."""

import json
from pathlib import Path
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from ingen_qr.backtest.engine import CASH, cost_rates, run_engine
from ingen_qr.backtest.market import (
    Market,
    corwin_schultz,
    guard_dates,
    read_development,
)
from ingen_qr.evaluation.week3_samples import file_sha256
from ingen_qr.portfolio.construction import (
    RiskModel,
    cap_weights,
    covariances,
    estimate_risk,
    hrp,
    optimize,
    ranked,
)
from ingen_qr.week4.common import config
from ingen_qr.week5 import SCENARIOS, Study, planned_scenarios
from ingen_qr.week5_inputs import (
    compare_scores,
    full_matrix,
    investable,
    ols_months,
    predict_frame,
    shrinkage_cache,
)
from ingen_qr.week5_reports import factor_windows, performance

SETTINGS = config(Path("configs/week5.yaml"))


def session_prices(names=("A", "B"), end="2020-04-30"):
    import exchange_calendars as xcals

    calendar = xcals.get_calendar("XNYS", start="2019-12-01", end=end)
    schedule = calendar.schedule
    frame = pd.DataFrame(
        {
            "date": schedule.index,
            "adjusted_open": 100.0,
            "adjusted_close": 100.0,
            "raw_high": 103.0,
            "raw_low": 97.0,
            "raw_close": 100.0,
            "split_ratio": 1.0,
            "available_at": schedule["close"] + pd.Timedelta(minutes=30),
        }
    )
    return pd.concat(
        [frame.assign(ticker=ticker) for ticker in names], ignore_index=True
    )


def execute(prices, targets, charge=False, haircut=0.0, half_spread=0.0, amihud=0.0):
    market = Market(prices)
    entries = pd.DatetimeIndex([pd.Timestamp(date) for date in targets])
    terminal = market.entry(entries[-1].to_period("M") + 1)
    rates = pd.Series(0.0, index=entries)
    proxies = {
        date: pd.DataFrame(
            {"amihud": amihud, "half_spread": half_spread}, index=market.tickers
        )
        for date in entries
    }

    def select(date, drift, first):
        wanted = targets[str(date.date())]
        return None if wanted is None else pd.Series(wanted, dtype=float)

    return run_engine(
        market,
        entries,
        terminal,
        select,
        rates,
        proxies,
        SETTINGS["cost"],
        SETTINGS["execution"],
        haircut=haircut,
        charge=charge,
    )


def test_cutoff_errors(tmp_path):
    with pytest.raises(PermissionError, match="Sealed holdout"):
        guard_dates(["2024-01-01"], "fixture")
    path = tmp_path / "market.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2023-12-29", "2024-01-02"])}).to_parquet(
        path
    )
    with pytest.raises(PermissionError, match="market.parquet"):
        read_development(path)


def test_forecast_coverage_ignores_labels_and_reproduces_scores():
    raw = pd.DataFrame(
        {
            "date": pd.Timestamp("2020-01-02"),
            "ticker": ["A", "B", "C"],
            "price_at_forecast": [True, True, False],
            "log_market_cap": [0.1, 0.2, 3],
            "book_to_market": [np.nan, 0.2, 3],
            "momentum_252_21d": [0.1, 0.2, 3],
            "label_status": ["ok", "missing_endpoint_price", "ok"],
        }
    )
    processed = raw[["date", "ticker"]].assign(rank=[0.0, 1.0, 2.0])

    class FixedPredictor:
        def predict(self, matrix):
            return 0.5 + 0.2 * matrix["rank"]

    matrix = full_matrix(raw, processed, pd.Index(["rank"]))
    actual = predict_frame(FixedPredictor(), matrix)
    assert actual["ticker"].tolist() == ["A", "B"]
    assert actual["prediction"].tolist() == pytest.approx([0.5, 0.7])
    assert ols_months(raw).tolist() == [pd.Timestamp("2020-01-02")]
    assert investable(raw.drop(columns="label_status"))["ticker"].tolist() == ["A", "B"]
    compare_scores(actual, actual.iloc[:1], "fixture")
    with pytest.raises(ValueError, match="fixture"):
        compare_scores(actual, actual.iloc[:1].assign(prediction=2.0), "fixture")


def test_open_to_open_and_close_to_close_with_costs():
    prices = session_prices()
    jan, feb = pd.Timestamp("2020-01-02"), pd.Timestamp("2020-02-03")
    prices.loc[(prices["ticker"] == "A") & prices["date"].eq(feb), "adjusted_open"] = (
        110.0
    )
    result = execute(prices, {str(jan.date()): {"A": 0.5}}, charge=True)
    assert result.monthly.loc[jan, "gross"] == pytest.approx(0.05)
    assert result.monthly.loc[jan, "net_flat"] == pytest.approx(0.0495)
    assert result.daily.loc[jan, "net_flat"] == pytest.approx(-0.0005)
    assert (1.0 + result.daily["net_flat"]).prod() == pytest.approx(0.9995)
    assert result.costs.iloc[0]["turnover"] == pytest.approx(0.25)
    assert result.monthly.attrs["reconciliation_error"] < 1e-10


def test_drift_order_and_buying_power():
    prices = session_prices()
    prices.loc[
        (prices["ticker"] == "A") & prices["date"].between("2020-01-03", "2020-02-03"),
        ["adjusted_open", "adjusted_close"],
    ] = 200.0
    # Cannot sell A at the February open, so only the free cash can buy B.
    prices.loc[
        (prices["ticker"] == "A") & prices["date"].eq("2020-02-03"), "adjusted_open"
    ] = np.nan
    result = execute(prices, {"2020-01-02": {"A": 0.5}, "2020-02-03": {"B": 1.0}})
    feb = result.weights.loc[
        result.weights["date"].eq("2020-02-03") & result.weights["view"].eq("gross")
    ].set_index("ticker")
    assert feb.loc["A", "drifted"] == pytest.approx(2 / 3)
    assert feb.loc["A", "trade"] == 0
    assert feb.loc["B", "actual"] == pytest.approx(1 / 3)
    assert feb.loc[CASH, "actual"] == pytest.approx(0.0)
    assert result.events["untradeable_events"].iloc[0]["side"] == "sell"


def test_missing_buy_reserves_cash_and_stale_exit_hits_the_next_month():
    prices = session_prices()
    prices.loc[
        prices["ticker"].eq("B") & prices["date"].eq("2020-01-02"), "adjusted_open"
    ] = np.nan
    missing = prices["ticker"].eq("A") & prices["date"].between(
        "2020-01-17", "2020-02-03"
    )
    prices.loc[missing, ["adjusted_open", "adjusted_close"]] = np.nan
    result = execute(
        prices,
        {"2020-01-02": {"A": 0.5, "B": 0.5}, "2020-02-03": {"B": 1.0}},
        haircut=0.30,
    )
    jan = result.weights.loc[
        result.weights["date"].eq("2020-01-02") & result.weights["view"].eq("gross")
    ].set_index("ticker")
    assert jan.loc[CASH, "actual"] == pytest.approx(0.5)
    assert jan.loc["B", "trade"] == 0
    assert result.monthly["gross"].tolist() == pytest.approx([0.0, -0.15])
    assert result.events["exit_events"].iloc[0]["ticker"] == "A"
    assert result.events["stale_prices"].shape[0] >= 10


def test_cost_proxy_arithmetic_and_split_pairs():
    trades = np.array([0.25, -0.25, 0.0])
    full, ami_count, spread_count = cost_rates(
        trades,
        np.array([0.0001, np.nan, 0.0001]),
        np.array([0.002, np.nan, 0.002]),
        1.0,
        SETTINGS["cost"],
    )
    np.testing.assert_allclose(full, [0.00425, 0.00425, 0.0])
    assert (ami_count, spread_count) == (1, 1)
    high = pd.DataFrame({"A": [11.0, 11.0, 5.5]})
    low = pd.DataFrame({"A": [10.0, 10.0, 5.0]})
    splits = pd.DataFrame({"A": [1.0, 1.0, 2.0]})
    values = corwin_schultz(high, low, splits)["A"]
    assert values.iloc[1] == pytest.approx(2.0 / 21.0)
    assert values.iloc[[0, 2]].isna().all()


def optimizer_problem():
    names = pd.Index(list("ABC"))
    beta = np.array([1.2, 1.1, 0.75, 1.0])
    joint = np.outer(beta, beta) * 0.04 + np.diag([0.1, 0.1, 0.1, 0.0])
    bench = pd.Series([0.3, 0.3, 0.4], index=names)
    b = bench.to_numpy()
    cov = joint[:-1, :-1]
    cross, spy_variance = joint[:-1, -1], joint[-1, -1]
    risk = RiskModel(
        cov,
        cov @ b - cross,
        float(b @ cov @ b - 2 * b @ cross + spy_variance),
        cross / spy_variance,
    )
    sectors = pd.Series(["Tech", "Tech", "Health"], index=names)
    alpha = pd.Series([3.0, 2.0, 0.0], index=names)
    limits = {
        "active_name_cap": 1.0,
        "sector_cap": 1.0,
        "tracking_error": 0.9,
        "turnover_cap": 1.0,
    }
    return alpha, risk, bench, sectors, limits


@pytest.mark.parametrize(
    ("constraint", "changes", "reverse"),
    [
        ("name", {"active_name_cap": 0.1}, False),
        ("sector", {"sector_cap": 0.15}, False),
        ("tracking_error", {"tracking_error": 0.20}, False),
        ("beta_upper", {"beta": [0.90, 1.00]}, False),
        ("beta_lower", {"beta": [0.90, 1.00]}, True),
        ("turnover", {"turnover_cap": 0.07}, False),
    ],
)
def test_optimizer_binding(constraint, changes, reverse):
    alpha, risk, bench, sectors, limits = optimizer_problem()
    weights = optimize(
        -alpha if reverse else alpha,
        risk,
        bench,
        sectors,
        bench,
        {**limits, **changes},
        False,
    )
    assert weights.status == "optimal"
    assert weights.slacks[constraint] == pytest.approx(0.0, abs=1e-6)


def test_optimizer_slack_relaxation_and_hold():
    alpha, risk, bench, sectors, limits = optimizer_problem()
    normal = optimize(alpha, risk, bench, sectors, bench, limits, True)
    assert min(normal.slacks.values()) > 0.0
    relaxed = optimize(
        alpha,
        risk,
        bench,
        sectors,
        pd.Series({"Z": 1.0}),
        {**limits, "turnover_cap": 0.05},
        False,
    )
    assert relaxed.status == "turnover_relaxed"
    infeasible = optimize(
        alpha, risk, bench, sectors, bench, {**limits, "tracking_error": 0.01}, False
    )
    assert infeasible.status == "hold_infeasible"
    assert infeasible.weights is None


def test_hrp_hand_example_and_deterministic_ties():
    covariance = pd.DataFrame(
        np.diag([0.04, 0.16]), index=["A", "B"], columns=["A", "B"]
    )
    weights = hrp(covariance)
    assert weights.to_dict() == pytest.approx({"A": 0.8, "B": 0.2})
    assert cap_weights(weights, 0.6).to_dict() == pytest.approx({"A": 0.6, "B": 0.4})
    assert ranked(pd.Series({"B": 0.2, "A": 0.2}), 0.5).tolist() == ["A"]


def test_performance_and_factor_window():
    dates = pd.DatetimeIndex(["2020-01-02", "2020-02-03"])
    monthly = pd.Series([0.10, -0.10], index=dates)
    stats = performance(monthly, monthly, monthly * 0.0, monthly * 0.0)
    assert stats["maximum_drawdown"] == pytest.approx(-0.10)
    assert stats["cagr"] == pytest.approx(0.99**6 - 1.0)
    assert stats["information_ratio"] == pytest.approx(0.0)
    daily = pd.DataFrame(
        {"mom": [0.05, 0.10, -0.05]},
        index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-02-03"]),
    )
    windows = pd.DataFrame(
        {"next_open": pd.to_datetime(["2020-02-03", "2020-03-02"])}, index=dates
    )
    assert factor_windows(daily, windows)["mom"].tolist() == pytest.approx(
        [0.155, -0.05]
    )


def test_cost_view_isolation_for_24_full_rotations():
    prices = session_prices(end="2022-01-10")
    market = Market(prices)
    months = pd.period_range("2020-01", "2022-01", freq="M")
    marks = pd.DatetimeIndex([market.entry(month) for month in months])
    targets = {
        str(date.date()): {"AB"[i % 2]: 1.0} for i, date in enumerate(marks[:-1])
    }
    growth = 1.657 ** (1.0 / 24)
    days = pd.DatetimeIndex(prices["date"]).asi8
    path = np.exp(np.interp(days, marks.asi8, np.arange(25) * np.log(growth)))
    prices[["adjusted_open", "adjusted_close"]] = np.column_stack((path, path))

    result = execute(prices, targets, charge=True, half_spread=0.003)
    expensive = execute(prices, targets, charge=True, half_spread=0.005, amihud=1e-3)
    np.testing.assert_allclose(
        result.monthly["gross"], growth - 1.0, atol=1e-10, rtol=0
    )
    for view, rate in (("gross", 0), ("net_flat", 0.001), ("net_full", 0.004)):
        costs = result.costs.loc[result.costs["view"].eq(view)].set_index("date")
        orders = result.weights.loc[
            result.weights["view"].eq(view) & result.weights["ticker"].ne(CASH)
        ]
        own_traded = orders.groupby("date")["trade"].apply(
            lambda series: series.abs().sum()
        )
        np.testing.assert_allclose(costs["fee"], rate * own_traded, atol=1e-10, rtol=0)
        # Fees leave cash at the open, so the debited fraction earns no asset return.
        expected = growth * (1 - rate * own_traded) - 1
        np.testing.assert_allclose(result.monthly[view], expected, atol=1e-10, rtol=0)
        np.testing.assert_allclose(costs["cash"], 0.0, atol=1e-10, rtol=0)
        assert (costs["cash"] <= costs["fee_amount"] + 1e-10).all()
        assert result.monthly.attrs["reconciliation_by_view"][view] <= 1e-10

    pd.testing.assert_frame_equal(
        result.monthly[["gross", "net_flat"]], expensive.monthly[["gross", "net_flat"]]
    )
    assert expensive.monthly["net_full"].sum() < result.monthly["net_full"].sum()


def test_shrinkage_cache_resolution_and_optional_scenario(tmp_path):
    found, reason = shrinkage_cache(tmp_path)
    assert found is None and reason and "found 0" in reason

    def save(directory, hash_matches):
        cache = tmp_path / directory
        cache.mkdir()
        payload = cache / "remedy_predictions.parquet"
        payload.write_bytes(b"fixture")
        receipt = {"sha256": file_sha256(payload) if hash_matches else "invalid"}
        (cache / "completed.json").write_text(json.dumps(receipt), encoding="utf-8")
        return payload

    valid = save("earlier-version", True)
    save("mismatched", False)
    assert shrinkage_cache(tmp_path) == (valid, None)
    save("additional-valid-cache", True)
    found, reason = shrinkage_cache(tmp_path)
    assert found is None and reason and "found 2" in reason
    selected, skipped = planned_scenarios(reason)
    assert any(scenario.name == "h3_rf_top_quintile" for scenario in selected)
    assert len(skipped) == 1 and len(selected) + len(skipped) == len(
        planned_scenarios(None)[0]
    )
    assert skipped.iloc[0]["reason"] == reason
    assert skipped.iloc[0]["portfolio"] == "mandate_growth_thematic_shrinkage"


def test_risk_keeps_investable_name_with_missing_cap(monkeypatch):
    date = pd.Timestamp("2020-01-02")
    study = Study.__new__(Study)
    study.risks = {}
    study.market = None
    study.rules = {}
    study.coverage = []
    study.core = {date: pd.DataFrame({"sector": ["Tech", "Energy"]}, index=["A", "B"])}
    study.cap_weights = {date: pd.Series({"A": 1.0})}

    def returns(market, entry, names, rules):
        assert names.tolist() == ["A", "B", "SPY"]
        return pd.DataFrame(
            {"A": [0.1, -0.1, 0.0], "B": [0.01, 0.0, -0.01], "SPY": [-0.1, 0.0, 0.1]}
        )

    monkeypatch.setattr("ingen_qr.week5.risk_returns", returns)
    names, risk, benchmark, sectors = study.risk(date)
    assert names.tolist() == ["A", "B"]
    assert risk.stock_covariance.shape == (2, 2)
    assert benchmark.to_dict() == {"A": 1.0, "B": 0.0}
    assert sectors.tolist() == ["Tech", "Energy"]
    assert study.coverage[0]["risk_eligible_missing_market_cap"] == 1
    expected_gap_te = np.std([0.2, -0.1, -0.1], ddof=1) * np.sqrt(252)
    assert study.coverage[0]["benchmark_spy_tracking_error"] == pytest.approx(
        expected_gap_te
    )

    study.settings = SETTINGS
    realized = study.realized_constraints(
        {
            "mandate_conservative_rf": SimpleNamespace(
                weights=pd.DataFrame(
                    {
                        "date": date,
                        "view": "gross",
                        "ticker": ["A", "B", CASH],
                        "actual": [0.75, 0.1, 0.15],
                    }
                )
            )
        }
    ).iloc[0]
    np.testing.assert_allclose(
        [realized["tracking_error"], realized["beta"]],
        [risk.tracking_error(np.array([-0.25, 0.1])), risk.beta(np.array([0.75, 0.1]))],
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("candidate", "outcome", "attempts"),
    [
        ([0.35, 0.30, 0.35], "optimal_inaccurate", 1),
        ([0.50, 0.30, 0.20], "turnover_relaxed", 2),
        ([0.80, 0.10, 0.10], "hold_infeasible", 2),
    ],
)
def test_inaccurate_solver_checks_constraints(
    monkeypatch, candidate, outcome, attempts
):
    alpha, risk, bench, sectors, limits = optimizer_problem()
    calls = []

    def solve(problem, **kwargs):
        calls.append(problem)
        problem._status = cp.OPTIMAL_INACCURATE
        problem.variables()[0].save_value(np.array(candidate))

    monkeypatch.setattr(cp.Problem, "solve", solve)
    weights = optimize(
        alpha,
        risk,
        bench,
        sectors,
        bench,
        {**limits, "active_name_cap": 0.30, "turnover_cap": 0.07},
        False,
    )
    assert len(calls) == attempts
    assert weights.status == outcome
    assert weights.solver_status == cp.OPTIMAL_INACCURATE
    if outcome == "hold_infeasible":
        assert weights.weights is None
    else:
        np.testing.assert_allclose(weights.weights, candidate)


@pytest.fixture(scope="module")
def benchmark_risk_panel():
    rng = np.random.default_rng(451)
    factor = rng.normal(0.0, 0.009, 252)
    loadings = rng.uniform(0.85, 1.15, 500)
    loadings[-50:] += 0.08
    returns = factor[:, None] * loadings + rng.normal(0.0, 0.025, (252, 500))
    caps = rng.lognormal(0.0, 0.8, 500)
    names = pd.Index([f"S{i:03d}" for i in range(450)])
    stocks = pd.DataFrame(returns[:, :450], columns=names)
    spy = pd.Series(returns @ (caps / caps.sum()), name="SPY")
    benchmark = pd.Series(caps[:450] / caps[:450].sum(), index=names)
    risk = estimate_risk(stocks, spy, benchmark)
    return stocks, spy, benchmark, risk


def test_spy_risk_for_benchmark_and_equal_weight(benchmark_risk_panel):
    stocks, spy, benchmark, risk = benchmark_risk_panel
    b = benchmark.to_numpy()
    for weights in (b, np.full(len(b), 1.0 / len(b))):
        sample_te = float((stocks @ weights - spy).std(ddof=1) * np.sqrt(252))
        assert risk.tracking_error(weights - b) == pytest.approx(sample_te, abs=0.003)

    benchmark_returns = stocks @ b
    gap = benchmark_returns - spy
    sample_beta = float(benchmark_returns.cov(spy) / spy.var(ddof=1))
    assert risk.beta(b) == pytest.approx(sample_beta, abs=0.02)
    np.testing.assert_allclose(
        risk.gap_covariance,
        stocks.apply(lambda r: r.cov(gap)).to_numpy() * 252,
        rtol=1e-12,
        atol=1e-12,
    )
    assert risk.gap_variance == pytest.approx(float(gap.var(ddof=1) * 252), abs=1e-12)

    old = covariances(stocks.join(spy))
    old_variance = b @ old[:-1, :-1] @ b - 2 * (b @ old[:-1, -1]) + old[-1, -1]
    assert np.sqrt(old_variance) > SETTINGS["mandates"]["balanced"]["tracking_error"]


def test_conservative_mandate_is_feasible_on_broad_panel(benchmark_risk_panel):
    _, _, benchmark, risk = benchmark_risk_panel
    sectors = pd.Series(
        [f"Sector {i % 11}" for i in range(len(benchmark))], index=benchmark.index
    )
    alpha = pd.Series(
        np.random.default_rng(852).normal(size=len(benchmark)), index=benchmark.index
    )
    mandate = SETTINGS["mandates"]["conservative"]
    allocation = optimize(alpha, risk, benchmark, sectors, benchmark, mandate, True)
    assert allocation.status in {"optimal", "optimal_inaccurate"}
    weights = allocation.weights
    assert weights is not None
    active = weights - benchmark
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert weights.min() >= -1e-6
    assert active.max() <= mandate["active_name_cap"] + 1e-6
    assert active.groupby(sectors).sum().abs().max() <= mandate["sector_cap"] + 1e-6
    assert risk.tracking_error(active.to_numpy()) <= mandate["tracking_error"] + 1e-6
    lo, hi = mandate["beta"]
    assert lo - 1e-6 <= risk.beta(weights.to_numpy()) <= hi + 1e-6


def test_tracking_cone_matches_quadratic_tracking_error(benchmark_risk_panel):
    _, _, benchmark, risk = benchmark_risk_panel
    factor, shift, offset = risk.tracking_cone
    random_weights = np.random.default_rng(379).dirichlet(
        np.ones(len(benchmark)), size=30
    )
    for values in random_weights:
        active = values - benchmark.to_numpy()
        variance = np.linalg.norm(factor @ active + shift) ** 2 + offset
        assert np.sqrt(max(variance, 0)) == pytest.approx(
            risk.tracking_error(active), rel=0, abs=1e-10
        )


def test_tracking_cone_retries_cholesky_with_logged_jitter(caplog):
    covariance = np.diag([0.0, 0.08])
    risk = RiskModel(covariance, np.zeros(2), 0.0, np.ones(2))
    factor, _, _ = risk.tracking_cone
    assert "covariance diagonal jitter" in caplog.text
    assert "4e-14" in caplog.text
    assert factor[0, 0] ** 2 == pytest.approx(4e-14, rel=1e-12, abs=0)
    assert covariance[0, 0] == 0


def test_negative_squared_radius_is_infeasible():
    alpha, risk, bench, sectors, limits = optimizer_problem()
    no_covariance_with_gap = RiskModel(
        risk.stock_covariance, np.zeros(len(bench)), 0.04, risk.spy_betas
    )
    answer = optimize(
        alpha,
        no_covariance_with_gap,
        bench,
        sectors,
        bench,
        {**limits, "tracking_error": 0.1},
        False,
    )
    assert answer.weights is None
    assert answer.status == "hold_infeasible"
    assert answer.solver_status == cp.INFEASIBLE


@pytest.mark.parametrize(
    "first, expected",
    [
        (True, ("initial",)),
        (False, ("turnover_capped", "turnover_relaxed")),
    ],
)
def test_solver_error_holds_without_raising(monkeypatch, first, expected):
    alpha, risk, bench, sectors, limits = optimizer_problem()

    def fail(problem, **kwargs):
        raise cp.error.SolverError("Fixture solver failure")

    monkeypatch.setattr(cp.Problem, "solve", fail)
    answer = optimize(alpha, risk, bench, sectors, bench, limits, first)
    assert answer.weights is None
    assert answer.status == "hold_infeasible"
    assert answer.solver_status == "solver_error"
    assert answer.solver_error_attempts == expected


def test_solver_error_is_logged_even_if_retry_succeeds(monkeypatch):
    alpha, risk, bench, sectors, limits = optimizer_problem()
    date = pd.Timestamp("2020-01-02")
    scenario = next(
        case for case in SCENARIOS if case.name == "mandate_conservative_rf"
    )
    study = Study.__new__(Study)
    study.settings = {"mandates": {"conservative": limits}}
    study.rules = SETTINGS["construction"]
    study.scores = {(date, scenario.signal): alpha}
    study.risks = {date: (alpha.index, risk, bench, sectors)}
    study.constraints = []
    study.infeasible = []
    calls = []
    original_solve = cp.Problem.solve

    def fail_once(problem, **kwargs):
        calls.append(problem)
        if len(calls) == 1:
            raise cp.error.SolverError("Fixture solver failure")
        return original_solve(problem, **kwargs)

    monkeypatch.setattr(cp.Problem, "solve", fail_once)
    target = study.weights(scenario)(date, bench, False)
    assert target is not None
    assert len(calls) == 2
    for rows in (study.constraints, study.infeasible):
        error = [row for row in rows if row["solver_status"] == "solver_error"]
        assert len(error) == 1
        assert error[0]["solver_attempt"] == "turnover_capped"
    assert study.infeasible[-1]["status"] == "turnover_relaxed"
    assert study.infeasible[-1]["solver_status"] == cp.OPTIMAL


def test_conservative_sequential_solves_at_realistic_size():
    rng = np.random.default_rng(409)
    lookback, month_days, months = 252, 21, 30
    days = lookback + month_days * months
    factor = rng.normal(0.0, 0.009, (days, 1))
    loadings = rng.uniform(0.85, 1.15, 500)
    loadings[-50:] += 0.12
    returns = factor * loadings + rng.normal(0.0, 0.025, (days, 500))
    caps = rng.lognormal(0.0, 0.8, 500)
    names = pd.Index([f"S{i:03d}" for i in range(450)])
    stocks = pd.DataFrame(returns[:, :450], columns=names)
    sectors = pd.Series([f"Sector {i % 11}" for i in range(len(names))], index=names)
    benchmark = pd.Series(caps[:450] / caps[:450].sum(), index=names)
    mandate = SETTINGS["mandates"]["conservative"]
    drift = benchmark
    with threadpool_limits(limits=1, user_api="blas"):
        spy = pd.Series(returns @ (caps / caps.sum()))
        for month in range(months):
            start = month_days * month
            end = start + lookback
            risk = estimate_risk(stocks.iloc[start:end], spy.iloc[start:end], benchmark)
            alpha = pd.Series(rng.normal(size=len(names)), index=names)
            answer = optimize(alpha, risk, benchmark, sectors, drift, mandate, False)
            assert answer.solver_error_attempts == (), month + 1
            assert answer.status in {"optimal", "optimal_inaccurate"}, (
                month + 1,
                answer,
            )
            weights = answer.weights
            assert weights is not None, month + 1
            active = weights - benchmark
            assert (
                risk.tracking_error(active.to_numpy())
                <= mandate["tracking_error"] + 1e-6
            )
            lo, hi = mandate["beta"]
            assert lo - 1e-6 <= risk.beta(weights.to_numpy()) <= hi + 1e-6
            assert 0.5 * (weights - drift).abs().sum() <= mandate["turnover_cap"] + 1e-6
            grown = weights * (1.0 + stocks.iloc[end : end + month_days]).prod()
            drift = grown / grown.sum()
