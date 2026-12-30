"""Draw the seven exhibits in the submitted paper from saved research results."""

import shutil
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

# NYSE closing dates on the 21st trading day, counting the entry day as day 1.
# One date per entry month, November 2014 through April 2016. The calendar
# follows src/ingen_qr/evaluation/labels.py. The earlier months are grouped.
RETURN_END = [
    date.fromisoformat(day)
    for day in (
        "2014-12-02",
        "2014-12-30",
        "2015-02-02",
        "2015-03-03",
        "2015-03-30",
        "2015-04-30",
        "2015-06-01",
        "2015-06-29",
        "2015-07-30",
        "2015-08-31",
        "2015-09-30",
        "2015-10-29",
        "2015-12-01",
        "2015-12-30",
        "2016-02-02",
        "2016-03-01",
        "2016-03-30",
        "2016-04-29",
    )
]
MONTHS = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]
INK = "#172229"
BLUE = "#125874"
RUST = "#A54321"
PALETTE = {
    "train": "#B7D6E3",
    "excluded": "#F0F3F5",
    "embargo": "#F2C58F",
    "validation": BLUE,
    "forecast": RUST,
}


def month(i):
    """Return the first day of the month at offset i from November 2014."""
    year, m = divmod(10 + i, 12)
    return date(2014 + year, m + 1, 1)


def label(i):
    d = month(i)
    return f"{MONTHS[d.month-1]} {d.year}"


def role(i, forecast):
    # Mirror the timing rules of evaluation/splitters.py. A 21-session
    # training return must end before the start of the full embargo month.
    start = forecast - 12
    if i < 0:
        return "train"
    if i < start - 1:
        return "train" if RETURN_END[i] < month(start - 1) else "excluded"
    if i == start - 1:
        return "embargo"
    if i < forecast:
        # Only validation returns known at the forecast cutoff can be scored.
        return "validation" if RETURN_END[i] < month(forecast) else "excluded"
    if i == forecast:
        return "forecast"
    return "blank"


def style(key):
    if key == "excluded":
        return {
            "facecolor": PALETTE[key],
            "hatch": "////",
            "edgecolor": "#647784",
            "linewidth": 0.4,
        }
    return {"facecolor": PALETTE[key], "edgecolor": "none"}


def draw_windows(output, dpi):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "text.color": INK,
            "hatch.linewidth": 0.55,
        }
    )
    fig, ax = plt.subplots(figsize=(7.4, 3.15))
    fig.subplots_adjust(left=0.137, right=0.988, bottom=0.045, top=0.82)
    ax.set_xlim(-4.5, 18.15)
    ax.set_ylim(4.75, -0.50)
    ax.axis("off")
    labels = ["Training", "Excluded", "1-month embargo", "Validation", "Forecast"]
    handles = [
        Patch(label=title, **style(key))
        for key, title in zip(PALETTE, labels, strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.971),
        ncol=5,
        fontsize=9.2,
        handlelength=1.35,
        handletextpad=0.48,
        columnspacing=1.5,
        frameon=False,
    )

    ax.text(
        -7.36,
        1.5,
        "Forecast month",
        rotation=90,
        ha="center",
        va="center",
        fontsize=9.2,
        clip_on=False,
    )
    for row, forecast in enumerate(range(14, 18)):
        ax.text(
            -4.59,
            row,
            label(forecast),
            ha="right",
            va="center",
            fontsize=9.1,
            clip_on=False,
        )
        # All cohorts through October 2014 are eligible in these four folds.
        ax.add_patch(Rectangle((-4.26, row - 0.315), 4.22, 0.63, **style("train")))
        for i in range(18):
            key = role(i, forecast)
            if key == "blank":
                continue
            ax.add_patch(Rectangle((i + 0.033, row - 0.315), 0.934, 0.63, **style(key)))
    for i in range(18):
        ax.text(
            i + 0.5,
            3.76,
            MONTHS[month(i).month - 1],
            ha="center",
            va="center",
            fontsize=7.7,
        )
    ax.text(
        -2.15,
        4.05,
        "Jan 2010\nto Oct 2014",
        ha="center",
        va="center",
        fontsize=8.4,
        linespacing=1.5,
    )
    for start, stop, year in [(0, 2, 2014), (2, 14, 2015), (14, 18, 2016)]:
        ax.plot([start + 0.085, stop - 0.085], [4.04, 4.04], color="#9EADB5", lw=0.65)
        ax.text(
            (start + stop) / 2, 4.39, str(year), ha="center", va="center", fontsize=8.6
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


def draw_counts(counts_by_period, output, dpi):
    periods = [
        ("Validation Period", "#125874", 2016, 95, 40835),
        ("Holdout Period", "#A54321", 2024, 33, 16043),
    ]
    ink = "#172229"
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": ink}
    )
    fig, ax = plt.subplots(figsize=(7.4, 3.15))
    fig.subplots_adjust(left=0.106, right=0.98, bottom=0.19, top=0.84)
    for rows, (label, color, year, n, total) in zip(
        counts_by_period, periods, strict=True
    ):
        dates = [date.fromisoformat(row[0]) for row in rows]
        counts = [row[1] for row in rows]
        if [12 * (d.year - year) + d.month - 1 for d in dates] != list(range(n)) or sum(
            counts
        ) != total:
            raise ValueError(f"{label} does not match the archived monthly counts.")
        ax.plot(
            dates,
            counts,
            color=color,
            label=label,
            linewidth=1.85,
            solid_capstyle="round",
        )
        ax.scatter(
            [dates[0], dates[-1]], [counts[0], counts[-1]], color=color, s=14, zorder=4
        )
    ax.set(xlim=(date(2015, 11, 1), date(2026, 11, 1)), ylim=(348, 510))
    ax.set_yticks(range(350, 501, 25))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlabel("Year", labelpad=6, color=ink, fontsize=10)
    ax.set_ylabel("Number of Stocks", labelpad=8, color=ink, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#c9d3d8", linewidth=0.55)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(axis="both", length=0, pad=5, colors=ink, labelsize=9)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.025),
        ncol=2,
        frameon=False,
        handlelength=2.8,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


def draw_models(counts, output, dpi):
    ink = "#172229"
    blue = "#125874"  # Validation period in Figure 1
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": ink}
    )
    fig, ax = plt.subplots(figsize=(7.4, 3.15))
    fig.subplots_adjust(left=0.106, right=0.98, bottom=0.19, top=0.84)

    bars = ax.bar(
        list(counts),
        list(counts.values()),
        width=0.60,
        color=blue,
        label="Validation Period (95 months)",
    )
    ax.bar_label(
        bars,
        padding=3,
        fontsize=9.5,
        color=ink,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.65},
    )
    ax.set_xlim(-0.52, len(counts) - 0.48)
    ax.set_ylim(0, 70)
    ax.set_yticks(range(0, 71, 10))
    ax.set_xlabel("Model", labelpad=6, color=ink, fontsize=10)
    ax.set_ylabel("Number of Months", labelpad=8, color=ink, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#c9d3d8", linewidth=0.55)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(axis="both", length=0, pad=5, colors=ink, labelsize=9)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.025), frameon=False, handlelength=1.8
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


SERIES = [
    ("rf", "Random Forest", BLUE, "-"),
    ("ols3", "OLS-3", RUST, "-"),
    ("spy", "SPY", INK, (0, (3, 2))),
]


def draw_growth(dates, values, holdout, output, dpi):
    # Match Figure 1's canvas, layout, typeface, axes and portfolio colors.
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK}
    )
    fig, ax = plt.subplots(figsize=(7.4, 3.15))
    fig.subplots_adjust(left=0.106, right=0.98, bottom=0.19, top=0.84)
    for key, label, color, style in SERIES:
        ax.plot(
            dates,
            values[key],
            color=color,
            label=label,
            linestyle=style,
            linewidth=1.85 if key != "spy" else 1.45,
            solid_capstyle="round",
            zorder=3 if key != "spy" else 2,
        )
        ax.scatter(dates[-1], values[key][-1], s=12, color=color, zorder=4)
    ax.scatter(dates[0], 1.0, s=14, color=INK, zorder=4)
    if holdout:
        ax.set(xlim=(date(2023, 12, 15), date(2026, 10, 12)), ylim=(0.95, 1.72))
        ax.set_yticks([i / 10 for i in range(10, 18)])
        ax.yaxis.set_major_formatter("{x:.2f}")
        months = {1: "Jan", 5: "May", 9: "Sep"}
        ticks = [date(y, m, 1) for y in range(2024, 2027) for m in months]
        ax.set_xticks(ticks, [f"{months[d.month]} {d.year}" for d in ticks])
        ax.set_xlabel("Date", labelpad=6, color=INK, fontsize=10)
    else:
        ax.set(xlim=(date(2015, 11, 16), date(2023, 12, 31)), ylim=(0.88, 2.80))
        ax.set_yticks([i / 4 for i in range(4, 12)])
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlabel("Year", labelpad=6, color=INK, fontsize=10)
    ax.set_ylabel("Portfolio Value (USD)", labelpad=8, color=INK, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#c9d3d8", linewidth=0.55)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(axis="both", length=0, pad=5, colors=INK, labelsize=9)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.025),
        ncol=3,
        frameon=False,
        handlelength=2.8,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


def draw_gaps(table, output, dpi):
    # Use the same canvas, margins, type, colors and grid as Figure 6.
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK}
    )
    fig, ax = plt.subplots(figsize=(7.4, 3.15))
    fig.subplots_adjust(left=0.106, right=0.98, bottom=0.19, top=0.84)
    for i, (_, gap) in enumerate(table):
        color = BLUE if gap > 0 else RUST
        ax.bar(i, gap, width=0.48, color=color, linewidth=0)
        ax.annotate(
            f"{gap:+.4f}".replace("-", "−"),
            xy=(i, gap),
            xytext=(0, 3 if gap > 0 else -3),
            textcoords="offset points",
            ha="center",
            va="bottom" if gap > 0 else "top",
            fontsize=9.3,
            color=color,
            bbox={
                "boxstyle": "square,pad=0.06",
                "facecolor": "white",
                "edgecolor": "none",
            },
        )
    ax.set(xlim=(-0.52, 3.52), ylim=(-0.42, 0.32))
    ax.set_yticks([i / 10 for i in range(-4, 4)])
    ax.set_xticks(range(len(table)), [f"Jan {r[0]}" for r in table])
    ax.set_xlabel("Backtest Start Date", labelpad=6, color=INK, fontsize=10)
    ax.set_ylabel("Annualized IR Difference", labelpad=8, color=INK, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#c9d3d8", linewidth=0.55)
    ax.axhline(0, color=INK, linewidth=0.85)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(axis="both", length=0, pad=5, colors=INK, labelsize=9)
    ax.legend(
        handles=[
            Patch(facecolor=BLUE, label="Higher IR for Random Forest"),
            Patch(facecolor=RUST, label="Higher IR for OLS-3"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.025),
        ncol=2,
        frameon=False,
        handlelength=1.5,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


def draw_coverage(coverage, output):
    """Use the same dimensions, palette and labels as Week 2 create_reports."""
    import numpy as np
    import pandas as pd

    table = pd.read_csv(coverage, parse_dates=["date"])
    coverage = table.pivot(index="feature", columns="date", values="coverage")
    if (
        coverage.shape != (43, 168)
        or not coverage.columns.to_period("M").equals(
            pd.period_range("2010-01", "2023-12", freq="M")
        )
        or not coverage.apply(lambda col: col.between(0, 1)).all().all()
    ):
        raise ValueError("Expected 43 features by 168 development months.")
    for name, reference in [("volatility_21d", 0.97698), ("gross_margin", 0.48578)]:
        if round(coverage.loc[name].mean(), 5) != reference:
            raise ValueError(f"Week 2 coverage differs for {name}.")
    with plt.rc_context(
        {
            "figure.dpi": 130,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, ax = plt.subplots(figsize=(12, max(8, len(coverage) * 0.22)))
        heat = ax.imshow(
            coverage.to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="YlGnBu"
        )
        ticks = np.linspace(0, len(coverage.columns) - 1, 10, dtype=int)
        ax.set_xticks(
            ticks,
            [coverage.columns[i].strftime("%Y-%m") for i in ticks],
            rotation=45,
            ha="right",
        )
        ax.set_yticks(range(len(coverage)), coverage.index)
        ax.set_title("Development feature coverage before imputation")
        fig.colorbar(heat, ax=ax, label="Observed fraction")
        fig.tight_layout()
        fig.savefig(output)
        plt.close(fig)


def render(folder, inputs, archived, coverage=None):
    """All filenames are fixed relative to a fresh build directory."""
    dpi = 400
    with plt.rc_context():
        draw_counts(inputs["counts"], folder / "figure_01.png", dpi)
    if coverage is None:
        shutil.copyfile(archived, folder / "figure_02.png")
        print("Figure 2 uses the saved Week 2 heatmap.")
    else:
        draw_coverage(coverage, folder / "figure_02.png")
        print("Figure 2 was redrawn from the Week 2 coverage table.")
    with plt.rc_context():
        draw_models(inputs["models"], folder / "figure_03.png", dpi)
    with plt.rc_context():
        draw_windows(folder / "figure_04.png", dpi)
    for i, (dates, series) in enumerate(inputs["growth"], start=5):
        with plt.rc_context():
            draw_growth(dates, series, i == 6, folder / f"figure_{i:02}.png", dpi)
    with plt.rc_context():
        draw_gaps(inputs["gaps"], folder / "figure_07.png", dpi)
