# mypy: disable-error-code=import-untyped

"""Signal weights, SPY-relative constrained allocation and hierarchical risk parity."""

import logging
from dataclasses import dataclass
from functools import cached_property
from math import ceil
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.linalg import solve_triangular
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from ingen_qr.backtest.market import Market

LOGGER = logging.getLogger(__name__)


def ranked(signal: pd.Series, fraction: float, ascending: bool = False) -> pd.Index:
    return (
        signal.dropna()
        .sort_index()
        .sort_values(ascending=ascending, kind="stable")
        .head(ceil(signal.notna().sum() * fraction))
        .index
    )


def equal(names: pd.Index) -> pd.Series:
    if names.empty:
        return pd.Series(dtype=float)
    return pd.Series(1.0 / len(names), index=names, dtype=float)


def decile(
    signal: pd.Series, fraction: float, cap: pd.Series | None = None
) -> pd.Series:
    long = ranked(signal, fraction)
    short = ranked(signal, fraction, ascending=True).difference(long, sort=False)

    def leg(names):
        if cap is None:
            return equal(names)
        weights = cap.reindex(names).dropna()
        return weights / weights.sum()

    return pd.concat([leg(long), -leg(short)])


def risk_returns(
    market: Market, entry: pd.Timestamp, names: pd.Index, settings: dict[str, Any]
) -> pd.DataFrame:
    returns = market.history(entry, names, settings["risk_window"])
    eligible = returns.count().ge(settings["minimum_returns"])
    returns = returns.loc[:, eligible]
    return (returns - returns.mean()).fillna(0.0)


def covariances(returns: pd.DataFrame) -> np.ndarray:
    return np.asarray(LedoitWolf().fit(returns).covariance_ * 252.0)


@dataclass(frozen=True)
class RiskModel:
    """Annualized stock covariance and sample moments of the benchmark gap."""

    stock_covariance: np.ndarray
    gap_covariance: np.ndarray
    gap_variance: float
    spy_betas: np.ndarray

    @cached_property
    def tracking_cone(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Return the norm matrix, shift and constant of the TE variance."""
        covariance = self.stock_covariance
        try:
            lower = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            n = covariance.shape[0]
            jitter = float(1e-12 * np.trace(covariance) / n)
            LOGGER.warning(
                "Retrying Cholesky with covariance diagonal jitter %.6g.", jitter
            )
            lower = np.linalg.cholesky(covariance + jitter * np.eye(n))
        shift = solve_triangular(lower, self.gap_covariance, lower=True)
        return lower.T, shift, self.gap_variance - float(shift @ shift)

    def tracking_error(self, active_weights: np.ndarray) -> float:
        variance = (
            active_weights @ self.stock_covariance @ active_weights
            + 2.0 * (active_weights @ self.gap_covariance)
            + self.gap_variance
        )
        return float(np.sqrt(max(variance, 0.0)))

    def beta(self, weights: np.ndarray) -> float:
        return float(weights @ self.spy_betas)


def estimate_risk(
    stock_returns: pd.DataFrame, spy_returns: pd.Series, benchmark: pd.Series
) -> RiskModel:
    """Shrink stock covariance; estimate the SPY moments on the same sample."""
    stocks = stock_returns.to_numpy(dtype=float)
    stocks = stocks - stocks.mean(axis=0)
    spy = spy_returns.to_numpy(dtype=float)
    spy = spy - spy.mean()
    spy_sum_squares = float(spy @ spy)
    if spy_sum_squares <= 0.0:
        raise ValueError("The SPY risk window has zero variance.")

    benchmark_weights = benchmark.reindex(stock_returns.columns).to_numpy(dtype=float)
    gap = stocks @ benchmark_weights - spy
    scale = 252.0 / (len(spy) - 1)
    return RiskModel(
        stock_covariance=(
            covariances(stock_returns) if stock_returns.shape[1] else np.empty((0, 0))
        ),
        gap_covariance=(stocks.T @ gap) * scale,
        gap_variance=float(gap @ gap) * scale,
        spy_betas=(stocks.T @ spy) / spy_sum_squares,
    )


def cap_weights(weights: pd.Series, cap: float) -> pd.Series:
    """Redistribute excess proportionally; leave the infeasible residual in cash."""
    active = weights.copy()
    result = pd.Series(0.0, index=weights.index)
    remaining = 1.0
    while not active.empty:
        proposed = active / active.sum() * remaining
        hit = proposed.gt(cap)
        if not hit.any():
            result.loc[proposed.index] = proposed
            break
        binding = proposed.index[hit]
        result.loc[binding] = cap
        remaining -= cap * len(binding)
        active = active.drop(index=binding)
    return result


def hrp(covariance: pd.DataFrame) -> pd.Series:
    """Single linkage on correlation distance, followed by recursive bisection."""
    diagonal = np.sqrt(np.diag(covariance))
    correlation = covariance.to_numpy() / np.outer(diagonal, diagonal)
    distance = np.sqrt(np.clip((1.0 - correlation) / 2.0, 0.0, 1.0))
    np.fill_diagonal(distance, 0.0)
    order = (
        covariance.index[
            leaves_list(linkage(squareform(distance, checks=False), "single"))
        ]
        if len(covariance) > 1
        else covariance.index
    )
    weights = pd.Series(1.0, index=order)

    def cluster_variance(names: pd.Index) -> float:
        values = covariance.loc[names, names].to_numpy(dtype=float)
        inverse = 1.0 / np.diag(values)
        within = inverse / inverse.sum()
        return float(within @ values @ within)

    groups = [order]
    while groups:
        children = []
        for cluster in groups:
            if len(cluster) < 2:
                continue
            half = len(cluster) // 2
            left, right = cluster[:half], cluster[half:]
            vl, vr = cluster_variance(left), cluster_variance(right)
            weights.loc[left] *= vr / (vl + vr)
            weights.loc[right] *= vl / (vl + vr)
            children.extend([left, right])
        groups = children
    return weights


@dataclass
class Allocation:
    weights: pd.Series | None
    slacks: dict[str, float]
    status: str
    solver_status: str | None = None
    solver_error_attempts: tuple[str, ...] = ()


def optimize(
    alpha: pd.Series,
    risk: RiskModel,
    benchmark: pd.Series,
    sectors: pd.Series,
    drift: pd.Series,
    mandate: dict[str, Any],
    first: bool,
    extra_name_cap: pd.Series | None = None,
) -> Allocation:
    """Constrain benchmark-relative risk against SPY; relax turnover once."""
    names = alpha.index
    if names.empty:
        return Allocation(None, {}, "hold_infeasible")
    bench = benchmark.reindex(names, fill_value=0.0)
    benchmark_weights = bench.to_numpy(dtype=float)
    caps = bench + mandate["active_name_cap"]
    if extra_name_cap is not None:
        caps = np.minimum(caps, extra_name_cap.reindex(names))
    weights = cp.Variable(len(names), nonneg=True)
    sector_names = sectors.reindex(names)
    indicators = pd.get_dummies(sector_names, dtype=float).to_numpy(dtype=float).T
    sector_bench = indicators @ benchmark_weights
    try:
        factor, shift, variance_offset = risk.tracking_cone
    except np.linalg.LinAlgError:
        return Allocation(None, {}, "hold_infeasible", "cholesky_failed")
    radius_squared = mandate["tracking_error"] ** 2 - variance_offset
    if radius_squared < 0.0:
        return Allocation(None, {}, "hold_infeasible", cp.INFEASIBLE)
    active = weights - benchmark_weights
    tracking_norm = cp.norm(factor @ active + shift, 2)
    beta = risk.spy_betas @ weights
    constraints = [
        cp.sum(weights) == 1,
        weights <= caps.to_numpy(dtype=float),
        cp.abs(indicators @ weights - sector_bench) <= mandate["sector_cap"],
        tracking_norm <= np.sqrt(radius_squared),
    ]
    if "beta" in mandate:
        low, high = mandate["beta"]
        constraints.extend([beta >= low, beta <= high])

    before = drift.reindex(names, fill_value=0.0).to_numpy(dtype=float)
    outside = float(drift.loc[~drift.index.isin(names)].abs().sum())
    turnover = 0.5 * (cp.norm1(weights - before) + outside)
    objective = cp.Maximize(alpha.to_numpy(dtype=float) @ weights)

    def measure(values: np.ndarray) -> dict[str, float]:
        te = risk.tracking_error(values - benchmark_weights)
        beta_value = risk.beta(values)
        slacks = {
            "name": float(np.min(caps.to_numpy(dtype=float) - values)),
            "sector": float(
                mandate["sector_cap"]
                - np.max(np.abs(indicators @ values - sector_bench))
            ),
            "tracking_error": float(mandate["tracking_error"] - te),
        }
        if "beta" in mandate:
            beta_low, beta_high = mandate["beta"]
            slacks["beta_lower"] = beta_value - beta_low
            slacks["beta_upper"] = beta_high - beta_value
        if not first:
            slacks["turnover"] = float(
                mandate["turnover_cap"]
                - 0.5 * (np.abs(values - before).sum() + outside)
            )
        return slacks

    def feasible(values: np.ndarray, enforce_turnover: bool) -> bool:
        tolerance = 1e-6
        if (
            not np.isfinite(values).all()
            or values.min() < -tolerance
            or abs(values.sum() - 1.0) > tolerance
        ):
            return False
        return all(
            slack >= -tolerance
            for name, slack in measure(values).items()
            if name != "turnover" or enforce_turnover
        )

    solver_status = None
    solver_errors = []
    for enforce_turnover in (False,) if first else (True, False):
        current = (
            constraints + [turnover <= mandate["turnover_cap"]]
            if enforce_turnover
            else constraints
        )
        problem = cp.Problem(objective, current)
        try:
            problem.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            solver_status = "solver_error"
            attempt = "turnover_capped" if enforce_turnover else "turnover_relaxed"
            solver_errors.append("initial" if first else attempt)
            continue
        solver_status = problem.status
        if solver_status in {cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE}:
            continue
        inaccurate = solver_status == cp.OPTIMAL_INACCURATE
        if inaccurate and weights.value is None:
            continue
        if (
            solver_status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
            or weights.value is None
        ):
            raise RuntimeError(f"CLARABEL did not certify an optimum: {solver_status}.")

        values = np.asarray(weights.value, dtype=float)
        if inaccurate and not feasible(values, enforce_turnover):
            continue
        values = np.maximum(values, 0.0)
        values /= values.sum()
        if inaccurate and not feasible(values, enforce_turnover):
            continue
        if not first and not enforce_turnover:
            status = "turnover_relaxed"
        else:
            status = "optimal_inaccurate" if inaccurate else "optimal"
        return Allocation(
            pd.Series(values, index=names),
            measure(values),
            status,
            solver_status,
            tuple(solver_errors),
        )
    return Allocation(None, {}, "hold_infeasible", solver_status, tuple(solver_errors))
