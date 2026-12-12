from importlib import import_module

import numpy as np
import pandas as pd
from scipy.stats import rankdata  # type: ignore[import-untyped]


def rank_ic(predictions, y):
    a = rankdata(predictions, axis=-1)
    b = rankdata(y)
    a -= a.mean(axis=-1, keepdims=True)
    b -= b.mean()
    scale = np.linalg.norm(a, axis=-1) * np.linalg.norm(b)
    return (a @ b) / np.where(scale > 0, scale, np.nan)


class Predictor:
    def __init__(self, estimator):
        self.estimator = estimator
        self.model = estimator.pipeline.named_steps["model"]

    def __call__(self, x):
        return self.estimator.predict(pd.DataFrame(x))

    def score_blocks(self, x):
        return self(x.reshape(-1, x.shape[-1])).reshape(x.shape[:2])

    def shap(self, x, training, paths, rng):
        sample = self.estimator.pipeline.named_steps["impute"].transform(x)
        if hasattr(self.model, "booster_"):
            values = self.model.booster_.predict(
                sample, pred_contrib=True, num_threads=2
            )
            return values[:, -1], values[:, :-1]
        tree = import_module("shap").TreeExplainer(
            self.model, feature_perturbation="tree_path_dependent"
        )
        phi = tree.shap_values(sample, check_additivity=False)
        return np.full(len(x), np.asarray(tree.expected_value).item()), phi


def peer_rank(values, reference):
    left = np.searchsorted(reference, np.round(values, 12), side="left")
    right = np.searchsorted(reference, np.round(values, 12), side="right")
    return (left + right + (right > left)) / (2 * len(reference))


class Ensemble:
    def __init__(self, components, universe):
        self.components = components
        self.reference = [np.sort(np.round(fn(universe), 12)) for fn in components]

    def __call__(self, x):
        return np.mean(
            [
                peer_rank(fn(x), ref)
                for fn, ref in zip(self.components, self.reference, strict=True)
            ],
            axis=0,
        )

    def score_blocks(self, x):
        flat = x.reshape(-1, x.shape[-1])
        return np.mean(
            [
                rankdata(np.round(fn(flat), 12).reshape(x.shape[:2]), axis=1)
                / x.shape[1]
                for fn in self.components
            ],
            axis=0,
        )

    def shap(self, x, training, paths, rng):
        n, d = x.shape
        baseline = np.zeros(n)
        phi = np.zeros_like(x)
        for start in range(0, paths, 8):
            count = min(8, paths - start)
            source = training[rng.integers(len(training), size=count)]
            order = np.argsort(
                np.stack([rng.permutation(d) for _ in range(count)]), axis=1
            )
            mask = order[:, None, None, :] < np.arange(d + 1)[None, None, :, None]
            points = np.where(mask, x[None, :, None, :], source[:, None, None, :])
            predictions = self(points.reshape(-1, d)).reshape(count, n, d + 1)
            baseline += predictions[:, :, 0].sum(axis=0)
            delta = np.diff(predictions, axis=2)
            phi += np.take_along_axis(delta, order[:, None, :], axis=2).sum(axis=0)
        return baseline / paths, phi / paths


def permutation(predict, x, y, repeats, rng):
    base = rank_ic(predict(x), y)
    indices = np.repeat(np.arange(x.shape[1]), repeats)
    drops = []
    for start in range(0, len(indices), 32):
        cols = indices[start : start + 32]
        blocks = np.repeat(x[None, :, :], len(cols), axis=0)
        for sample, j in zip(blocks, cols, strict=True):
            sample[:, j] = x[rng.permutation(len(x)), j]
        drops.extend(base - rank_ic(predict.score_blocks(blocks), y))
    values = np.asarray(drops).reshape(x.shape[1], repeats)
    return values.mean(axis=1), values.std(axis=1)


def partial(predict, x, subset, percentiles):
    p = np.asarray(percentiles)
    grid = np.quantile(x, p / 100, axis=0, method="nearest").T
    dimensions = np.arange(x.shape[1])
    output = []
    for start in range(0, len(dimensions), 16):
        cols = dimensions[start : start + 16]
        points = np.tile(subset, (len(cols), len(p), 1, 1))
        for i, col in enumerate(cols):
            points[i, :, :, col] = grid[col, :, None]
        output.append(
            predict(points.reshape(-1, x.shape[1]))
            .reshape(points.shape[:3])
            .mean(axis=2)
        )
    return grid, np.vstack(output)


def explain(predict, train, sample, target, tickers, options, seed):
    rng = np.random.default_rng(seed)
    x = sample.to_numpy(dtype=float)
    scores = predict(x)
    chosen = rng.choice(len(x), min(len(x), options["names_per_month"]), replace=False)
    sub = x[chosen]
    base, phi = predict.shap(
        sub, train.to_numpy(dtype=float), options["ensemble_paths"], rng
    )
    np.testing.assert_allclose(
        base + phi.sum(axis=1), scores[chosen], rtol=1e-6, atol=1e-8
    )
    perm, spread = permutation(predict, x, target, options["permutation_repeats"], rng)
    p = options["pdp_percentiles"]
    grid, curves = partial(predict, x, sub, p)
    features = sample.columns.to_numpy()
    importance = pd.DataFrame(
        {
            "feature": features,
            "mean_abs_shap": np.abs(phi).mean(axis=0),
            "permutation": perm,
            "permutation_sd": spread,
            "pdp_change": curves[:, -1] - curves[:, 0],
            "observed_min": x.min(axis=0),
            "observed_max": x.max(axis=0),
        }
    )
    dependence = pd.DataFrame(
        {
            "feature": np.repeat(features, len(p)),
            "percentile": np.tile(p, len(features)),
            "value": grid.ravel(),
            "response": curves.ravel(),
        }
    )
    parts = pd.DataFrame(
        {
            "ticker": np.repeat(np.asarray(tickers)[chosen], len(features)),
            "feature": np.tile(features, len(chosen)),
            "value": sub.ravel(),
            "contribution": phi.ravel(),
            "baseline": np.repeat(base, len(features)),
            "prediction": np.repeat(scores[chosen], len(features)),
        }
    )
    return {"importance": importance, "partial": dependence, "shap": parts}


def hypothesis(feature):
    if feature.startswith(("missing_", "unreported_")):
        return (
            0,
            "Reporting coverage may proxy for size. Check availability and selection.",
        )
    if "_x_" in feature:
        return 0, "Inspect the macro level and the firm rank at the forecast cutoff."
    if feature.startswith(("momentum_", "reversal_")):
        return (
            1,
            "The signal increases with prior strength or short-term reversal potential.",
        )
    if feature in {
        "earnings_yield",
        "sales_to_price",
        "book_to_market",
        "cashflow_yield",
        "free_cashflow_yield",
    }:
        return 1, "Higher yields or book-to-market ratios represent cheaper valuations."
    if feature in {
        "roa",
        "roe",
        "gross_profitability",
        "gross_margin",
        "operating_cashflow_to_assets",
    }:
        return 1, "Higher ranks indicate greater profitability or cash generation."
    if feature in {
        "max_return_21d",
        "idio_volatility_252d",
        "accruals",
        "asset_growth",
    }:
        return (
            -1,
            "Check for a discount on extreme returns, idiosyncratic risk or aggressive investment.",
        )
    if feature.startswith(("finbert_tone", "lm_tone")):
        return (
            1,
            "More positive language can signal improving expectations. Check filing times.",
        )
    return 0, "No signed prior. Inspect timing, coverage and correlated predictors."


def aggregate(importance, partial_frame):
    metrics = ["mean_abs_shap", "permutation"]
    ranks = importance.groupby(["model", "date"])[metrics].rank(ascending=False)
    raw = importance.join(ranks.add_suffix("_rank"))
    previous = raw.sort_values(["model", "feature", "date"]).copy()
    for metric in metrics:
        previous[metric + "_previous"] = previous.groupby(["model", "feature"])[
            metric + "_rank"
        ].shift()
    stability = []
    for (model, date), g in previous.groupby(["model", "date"]):
        row = {"model": model, "date": date}
        for metric in metrics:
            a, b = g[metric + "_rank"], g[metric + "_previous"]
            row[metric + "_rho"] = (
                a.corr(b) if a.nunique() > 1 and b.nunique() > 1 else np.nan
            )
        stability.append(row)
    full = (
        raw.groupby(["model", "feature"])
        .agg(
            shap=("mean_abs_shap", "mean"),
            permutation=("permutation", "mean"),
            permutation_sd=("permutation", "std"),
            top5_frequency=("mean_abs_shap_rank", lambda v: v.le(5).mean()),
            avg_rank=("mean_abs_shap_rank", "mean"),
            rank_sd=("mean_abs_shap_rank", "std"),
            pdp_change=("pdp_change", "mean"),
            positive_share=("pdp_change", lambda v: v.gt(0).mean()),
        )
        .reset_index()
        .sort_values(["model", "shap", "feature"], ascending=[True, False, True])
    )
    full["rank"] = full.groupby("model").cumcount() + 1
    leaders = full.loc[full["rank"].le(5)].copy()
    leaders["prior"] = [hypothesis(f)[0] for f in leaders.feature]
    leaders["rationale"] = [hypothesis(f)[1] for f in leaders.feature]
    leaders["review"] = np.select(
        [
            leaders.prior.eq(0),
            leaders.prior * leaders.pdp_change <= 0,
            leaders.permutation.le(0),
        ],
        [
            "Check timing and proxies",
            "Opposes prior. Inspect correlated inputs",
            "Weak permutation support",
        ],
        default="Direction consistent with prior",
    )
    curves = partial_frame.merge(
        leaders[["model", "feature", "rank"]],
        on=["model", "feature"],
        validate="many_to_one",
    )
    annual = (
        raw.assign(year=raw.date.dt.year)
        .groupby(["model", "year", "feature"])[
            ["mean_abs_shap", "permutation", "pdp_change"]
        ]
        .mean()
        .reset_index()
    )
    annual["rank"] = annual.groupby(["model", "year"]).mean_abs_shap.rank(
        ascending=False
    )
    return {
        "importance": raw,
        "global_importance": full,
        "stability": pd.DataFrame(stability),
        "economic_review": leaders,
        "pdp": curves,
        "annual_importance": annual,
    }
