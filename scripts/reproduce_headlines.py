"""Recalculate H1, H2 and H3 from the monthly results. No model is fitted."""

import argparse
import csv
import math
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results"
PERIODS = {"development": (2016, 95), "final": (2024, 33)}
FIELDS = ("h1_ic_diff", "h2_ic_diff", "rf_active", "ols3_active")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def monthly_rows(folder, period):
    """Reduce the original Week 7 tables to four portfolio or signal measures."""
    active = {}
    for row in read_csv(folder / "returns.csv"):
        model = row["scenario"]
        if model in ("rf", "ols3"):
            key = row["date"], model
            if key in active:
                raise ValueError(f"Duplicate return for {key}")
            active[key] = float(row["net"]) - float(row["spy"])

    rows = []
    for row in read_csv(folder / "rank_ic.csv"):
        date = row["date"]
        rows.append(
            {
                "period": period,
                "month": date[:7],
                "h1_ic_diff": float(row["ensemble"]) - float(row["ols3"]),
                "h2_ic_diff": float(row["text"]) - float(row["rf"]),
                "rf_active": active.pop((date, "rf")),
                "ols3_active": active.pop((date, "ols3")),
            }
        )
    if active:
        raise ValueError(f"Unmatched portfolio returns in {folder}")
    return rows


def check_months(rows):
    expected = []
    for period, (year, count) in PERIODS.items():
        for i in range(count):
            expected.append((period, f"{year + i // 12}-{i % 12 + 1:02d}"))
    if [(r["period"], r["month"]) for r in rows] != expected:
        raise ValueError(
            "Expected 95 development months and 33 holdout months in order."
        )
    for row in rows:
        for field in FIELDS:
            if not math.isfinite(float(row[field])):
                raise ValueError(f"Invalid {field} in {row['month']}")


def newey_west_t(values):
    """Intercept-only HAC t statistic with six Bartlett lags and df correction."""
    n = len(values)
    mean = statistics.mean(values)
    errors = [value - mean for value in values]
    total = sum(e * e for e in errors)
    for lag in range(1, 7):
        cross = sum(errors[i] * errors[i - lag] for i in range(lag, n))
        total += 2 * (1 - lag / 7) * cross
    return mean / math.sqrt(total / (n * (n - 1)))


def information_ratio(active):
    return math.sqrt(12) * statistics.mean(active) / statistics.stdev(active)


def check_number(actual, expected, label):
    if not math.isclose(float(actual), float(expected), abs_tol=1e-10, rel_tol=0):
        raise ValueError(f"{label}: computed {actual}, expected {expected}")


def report(rows):
    references = read_csv(RESULTS / "hypotheses_comparison.csv")
    saved = {(r["period"], r["hypothesis"]): r for r in references}
    if len(saved) != 6 or len(references) != 6:
        raise ValueError("Expected six distinct reference results.")
    for period in PERIODS:
        part = [r for r in rows if r["period"] == period]
        label = "Holdout" if period == "final" else "Development"
        print(f"{label} ({len(part)} months)")
        for key, field in [("H1", "h1_ic_diff"), ("H2", "h2_ic_diff"), ("H3", "")]:
            ref = saved[period, key]
            if int(ref["months"]) != len(part):
                raise ValueError(f"{key}: incorrect month count.")
            if key == "H3":
                left = [float(r["rf_active"]) for r in part]
                right = [float(r["ols3_active"]) for r in part]
                rf = information_ratio(left)
                ols = information_ratio(right)
                check_number(rf, ref["model_value"], "RF information ratio")
                check_number(ols, ref["benchmark_value"], "OLS-3 information ratio")
                effect = rf - ols
                # The paired t is for the return spread. H3 only compares IRs.
                t = newey_west_t([a - b for a, b in zip(left, right)])
                passed = effect > 0
                detail = f"IR difference {effect:+.6f} (RF {rf:.6f}, OLS-3 {ols:.6f})"
            else:
                spread = [float(r[field]) for r in part]
                effect = statistics.mean(spread)
                t = newey_west_t(spread)
                passed = effect > 0 and t > 2
                detail = f"Rank IC difference {effect:+.6f}, t {t:.4f}"
            check_number(effect, ref["difference"], f"{period} {key} effect")
            check_number(t, ref["paired_mean_t"], f"{period} {key} t")
            decision = "supported" if passed else "not_supported"
            if decision != ref["decision"]:
                raise ValueError(f"{period} {key}: verdict differs from Week 7.")
            print(f"  {key}  {detail}  {decision.replace('_', ' ')}")
    print("PASS: all six comparisons match the Week 7 results.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables",
        nargs=2,
        type=Path,
        metavar=("DEVELOPMENT", "FINAL"),
        help="Also compare the two saved Week 7 output folders, month by month.",
    )
    args = parser.parse_args()
    rows = read_csv(RESULTS / "monthly_comparisons.csv")
    check_months(rows)
    if args.tables:
        local = []
        for folder, period in zip(args.tables, PERIODS):
            local.extend(monthly_rows(folder, period))
        check_months(local)
        for row, saved in zip(local, rows):
            for field in FIELDS:
                check_number(row[field], saved[field], f"{row['month']} {field}")
        rows = local
        print("PASS: all 128 months match the saved Week 7 tables.")
    report(rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, ArithmeticError, csv.Error) as exc:
        raise SystemExit(f"Check failed: {exc}") from exc
