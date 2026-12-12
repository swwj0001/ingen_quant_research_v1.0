from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from ingen_qr.backtest.market import read_development
from ingen_qr.models.week3 import Regressor
from ingen_qr.week4.common import config
from ingen_qr.week4.text_features import FILING_TIMESTAMPS
from ingen_qr.week6 import explain, regimes, risk
from ingen_qr.week6.inputs import CONFIG, timing
from ingen_qr.week6.study import cached_month


def test_future_market_data_cannot_change_labels():
    random = np.random.default_rng(6)
    index = pd.date_range("2012-01-01", "2017-03-01", freq="BMS")
    panel = pd.DataFrame(
        random.normal(size=(len(index), 4)), columns=regimes.FEATURES, index=index
    )
    panel["forecast_at"] = index.tz_localize("UTC") - pd.Timedelta(hours=3)
    late = panel.copy()
    late.loc[index[-10:], regimes.FEATURES] *= -500
    with threadpool_limits(limits=1):
        before = regimes.walk_forward(panel, index[-15:-10], 36, 6)
        after = regimes.walk_forward(late, index[-15:], 36, 6)
    pd.testing.assert_frame_equal(before, after.head(5))
    assert (after.training_end < after.date).all()
    assert after.history.iloc[-1] == len(index) - 1


def test_same_day_price_excluded_and_late_observation_rejected():
    days = pd.bdate_range("2019-10-01", periods=5)
    cutoff = days[-1].tz_localize("UTC") - pd.Timedelta(hours=2)
    prices = pd.DataFrame(
        {
            "date": days,
            "available_at": days.tz_localize("UTC"),
            "adjusted_close": [10, 20, 22, 25, 999],
        }
    )
    macro = pd.DataFrame(
        {
            "date": [days[-1]],
            "available_at": [cutoff],
            "forecast_at": [cutoff],
            "term_spread": [0.01],
            "credit_spread": [0.02],
            "vix_level": [22.0],
        }
    )
    assert regimes.conditions(macro, prices, 2).trend.iloc[0] == pytest.approx(0.25)
    prices.loc[3, "available_at"] = cutoff + pd.Timedelta(minutes=1)
    assert regimes.conditions(macro, prices, 2).empty
    macro["available_at"] = cutoff + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="macro"):
        regimes.conditions(macro, prices, 2)


def test_unreleased_ic_cannot_enter_regime_forecast():
    index = pd.date_range("2016-01-01", periods=48, freq="MS", tz="UTC")
    x = pd.DataFrame(
        {
            "date": index,
            "state": np.tile(regimes.STATES, 16),
            "rank_ic": np.linspace(-0.1, 0.1, len(index)),
            "ready": index + pd.Timedelta(days=38),
            "forecast_at": index - pd.Timedelta(days=1),
        }
    )
    rules = config(CONFIG)["regime"]
    past, _ = regimes.regime_test(x, rules)
    x.loc[46:, "rank_ic"] = 0.9
    changed, _ = regimes.regime_test(x, rules)
    pd.testing.assert_frame_equal(
        past[["pooled", "conditional"]], changed[["pooled", "conditional"]]
    )
    assert past.iloc[-1].n_pool == 46


def test_late_filing_rejected():
    cutoff = pd.Timestamp("2020-01-01", tz="UTC")
    raw = pd.DataFrame({"forecast_at": [cutoff], "available_at": [cutoff]})
    text = raw.assign(**{c: cutoff for c in FILING_TIMESTAMPS})
    assert timing(raw, text).late.sum() == 0
    text[FILING_TIMESTAMPS[-1]] = cutoff + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="after cutoff"):
        timing(raw, text)


def test_sealed_row_rejected(tmp_path):
    path = tmp_path / "prices.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2023-12-29", "2024-01-02"])}).to_parquet(
        path
    )
    with pytest.raises(PermissionError):
        read_development(path)


def test_tail_loss_uses_fractional_mass():
    loss = risk.tail_loss([-0.20, -0.10, 0, 0.1, 0.2], 0.7)
    assert loss["historical_cvar"] == pytest.approx((0.2 + 0.05) / 1.5)
    assert loss["historical_var"] == pytest.approx(0.1)
    assert loss["normal_cvar"] > loss["normal_var"]


def test_stress_counts_first_loss():
    days = pd.bdate_range("2020-03-02", periods=3)
    data = pd.Series([-0.1, 0.1, -0.02], index=days)
    stats = risk.stress(data, data * 0, {"Mar": ["2020-03-01", "2020-03-31"]})[0]
    assert stats["max_drawdown"] == pytest.approx(-0.10)
    assert stats["active"] == pytest.approx(0.90 * 1.1 * 0.98 - 1)


def test_factor_variance_and_liquidation():
    p = pd.DataFrame(
        {
            "actual": [0.6, 0.4],
            "beta": [1.0, 0.5],
            "spy_var": [0.0001] * 2,
            "residual_var": [0.0004, 0.0002],
            "daily_budget": [100.0, 1000.0],
        },
        index=["X", "Y"],
    )
    out = risk.book_risk(p, 1000)
    assert out["days_to_exit"] == 6
    assert out["one_day_capacity"] == pytest.approx(1000 / 6)
    assert out["hhi"] == pytest.approx(0.52)
    assert out["ex_ante_vol"] ** 2 == pytest.approx(
        252 * (0.8**2 * 0.0001 + 0.36 * 0.0004 + 0.16 * 0.0002)
    )
    p.loc["X", ["beta", "daily_budget"]] = np.nan
    out = risk.book_risk(p, 1000)
    assert np.isnan(out["days_to_exit"]) and np.isnan(out["ex_ante_vol"])
    assert out["unknown_liquidity"] == pytest.approx(0.6)


def test_split_adjusted_adv_and_beta_do_not_use_entry_day():
    days = pd.bdate_range("2021-02-01", periods=7)
    frames = []
    r = np.array([0, 0.01, -0.02, 0.02, 0.005, 0.008, 0.99])
    for name, beta in [("SPY", 1.0), ("X", 1.5)]:
        frames.append(
            pd.DataFrame(
                {
                    "ticker": name,
                    "date": days,
                    "available_at": days.tz_localize("UTC"),
                    "adjusted_close": (1 + beta * r).cumprod() * 100,
                    "raw_close": [100, 100, 100, 100, 50, 50, 200],
                    "volume": [50, 50, 50, 50, 100, 100, 50000],
                    "split_ratio": [1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0],
                }
            )
        )
    grid = risk.price_grid(pd.concat(frames))
    est = risk.exposure(
        grid,
        days[-1],
        days[-2].tz_localize("UTC"),
        pd.Index(["X"]),
        {"risk_window": 5, "minimum_returns": 4},
        {"adv_sessions": 4, "minimum_adv_observations": 4, "participation": 0.1},
    )
    assert est.at["X", "daily_budget"] == pytest.approx(500)
    assert est.at["X", "beta"] == pytest.approx(1.5)


def test_thematic_target_separates_core_overlap():
    picks = pd.DataFrame({"ticker": list("XYZW"), "prediction": [1.0, 2.0, 3.0, 4.0]})
    holdings = pd.DataFrame({"ticker": list("YZW"), "actual": [0.73, 0.13, 0.14]})
    out = risk.theme_risk(picks, holdings, {"theme_fraction": 0.5, "core_weight": 0.8})
    assert out["target_weight"] == pytest.approx(0.2)
    assert out["actual_in_selected"] == pytest.approx(0.27)
    assert out["sleeve_hhi"] == pytest.approx(0.5)


def test_rank_ensemble_ties_and_additivity():
    x = np.array([[0.0, 1.0], [0.0, 2.0], [3.0, 3.0], [1.0, 1.0]])
    models = [lambda v: v[:, 0], lambda v: v[:, 1], lambda v: -v[:, 1]]
    actual = explain.Ensemble(models, x)
    validation = (
        pd.DataFrame({i: f(x) for i, f in enumerate(models)})
        .rank(pct=True)
        .mean(axis=1)
    )
    np.testing.assert_allclose(actual(x), validation)
    base, phi = actual.shap(x, x, 16, np.random.default_rng(8))
    np.testing.assert_allclose(base + phi.sum(axis=1), validation)
    np.testing.assert_allclose(actual.score_blocks(x[None, :])[0], validation)


@pytest.mark.parametrize("name", ["lightgbm", "random_forest"])
def test_tree_attributions_and_window_permutation(name):
    rng = np.random.default_rng(2)
    x = pd.DataFrame(rng.normal(size=(260, 6)), columns=list("ABCDEF"))
    y = x.A * 0.02
    options = {"n_estimators": 12, "n_jobs": 1}
    if name == "lightgbm":
        options.update({"verbosity": -1, "min_child_samples": 5})
    reg = Regressor(name, options, 1)
    reg.fit(x.iloc[:200], y.iloc[:200], pd.DataFrame())
    model = explain.Predictor(reg)
    test = x.iloc[200:]
    cfg = {
        "names_per_month": 12,
        "ensemble_paths": 8,
        "permutation_repeats": 3,
        "pdp_percentiles": [0, 50, 100],
    }
    result = explain.explain(
        model, x.iloc[:200], test, y.iloc[200:].to_numpy(), test.index, cfg, 6
    )
    values = result["shap"].groupby("ticker")
    np.testing.assert_allclose(
        values.baseline.first() + values.contribution.sum(),
        values.prediction.first(),
        atol=1e-7,
    )
    assert result["importance"].nlargest(1, "permutation").feature.item() == "A"
    assert len(result["partial"]) == 18


def test_completed_month_resumes_without_refitting(tmp_path: Path):
    def work():
        return {
            name: pd.DataFrame({"n": [1]})
            for name in ["shap", "partial", "importance", "model_audit"]
        }

    initial = cached_month(tmp_path, work)
    restored = cached_month(tmp_path, lambda: pytest.fail("repeated fit"))
    for key, frame in initial.items():
        pd.testing.assert_frame_equal(frame, restored[key])
