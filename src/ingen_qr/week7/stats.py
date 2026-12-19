"""Monthly units throughout. DSR is a probability, not an annual return."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, rankdata, skew  # type: ignore[import-untyped]

from ingen_qr.evaluation.signal_metrics import newey_west


def ratio(x):
    s = x.std(ddof=1)
    return float(np.sqrt(12) * x.mean() / s) if s > 0 else np.nan


def dsr(x, trials, dispersion):
    x = np.asarray(x, float)
    if trials < 1 or dispersion < 0 or not np.isfinite(dispersion):
        raise ValueError("Invalid trial distribution.")
    if len(x) < 3 or not np.isfinite(x).all() or x.std(ddof=1) == 0:
        return np.nan, np.nan
    s = x.mean() / x.std(ddof=1)
    hurdle = (
        0.0
        if trials == 1
        else dispersion
        * (
            (1 - np.euler_gamma) * norm.isf(1 / trials)
            + np.euler_gamma * norm.isf(1 / (trials * np.e))
        )
    )
    variance = (
        1
        - skew(x, bias=False) * s
        + (kurtosis(x, fisher=False, bias=False) - 1) * s * s / 4
    )
    return (
        float(norm.cdf((s - hurdle) * np.sqrt((len(x) - 1) / variance)))
        if variance > 0
        else np.nan
    ), hurdle * np.sqrt(12)


def cscv(panel, blocks):
    if (
        blocks < 2
        or blocks % 2
        or len(panel) < blocks * 2
        or panel.shape[1] < 2
        or not np.isfinite(panel).all().all()
    ):
        raise ValueError("CSCV requires aligned returns and even blocks.")
    n = len(panel) // blocks * blocks
    a = panel.tail(n).to_numpy()
    groups = np.arange(n).reshape(blocks, -1)
    rows = []

    def scores(x):
        sd = x.std(axis=0, ddof=1)
        if np.any(sd <= 0):
            raise ValueError("Constant strategy in a CSCV split.")
        return x.mean(axis=0) / sd

    for selected in combinations(range(blocks), blocks // 2):
        mask = np.isin(np.arange(blocks), selected)
        ins = scores(a[groups[mask].ravel()])
        out = scores(a[groups[~mask].ravel()])
        winner = int(ins.argmax())
        omega = rankdata(out)[winner] / (len(out) + 1)
        rows.append(
            {
                "train_blocks": ",".join(map(str, selected)),
                "winner": panel.columns[winner],
                "logit": np.log(omega / (1 - omega)),
                "months": n,
                "strategies": len(out),
            }
        )
    return pd.DataFrame(rows)


def verdict(ic, ledger):
    out = []
    for key, a, b in [
        ("H1", "ensemble", "ols3"),
        ("H2", "text", "rf"),
        ("H3", "rf", "ols3"),
    ]:
        if key == "H3":
            left, right = (ledger[v].net - ledger[v].spy for v in [a, b])
            effect = ratio(left) - ratio(right)
        else:
            left, right = ic[a], ic[b]
            effect = (left - right).mean()
        pair = pd.concat([left, right], axis=1).dropna()
        d = pair.iloc[:, 0] - pair.iloc[:, 1]
        t = newey_west(d, 6)
        valid = np.isfinite(effect) and (key == "H3" or np.isfinite(t))
        decision = (
            "inconclusive"
            if not valid
            else (
                "supported"
                if effect > 0 and (key == "H3" or t > 2)
                else "not_supported"
            )
        )
        out.append(
            {
                "hypothesis": key,
                "months": len(pair),
                "difference": effect,
                "model_value": ratio(left) if key == "H3" else pair.iloc[:, 0].mean(),
                "benchmark_value": (
                    ratio(right) if key == "H3" else pair.iloc[:, 1].mean()
                ),
                "comparison": "annualized active IR" if key == "H3" else "mean Rank IC",
                "t_series": (
                    "monthly active return spread"
                    if key == "H3"
                    else "monthly Rank IC spread"
                ),
                "paired_mean_t": t,
                "abs_t_gt_3": abs(t) > 3,
                "decision": decision,
            }
        )
    return pd.DataFrame(out)
