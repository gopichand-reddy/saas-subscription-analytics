"""Run the whole analysis and write the summary tables and charts to reports/."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.ab_test import evaluate
from src.churn_model import train_and_score
from src.warehouse import connect, run_model

REPORTS = Path(__file__).resolve().parents[1] / "reports"
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#338ced", "#0e3d7e"])
plt.switch_backend("Agg")
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "grid.color": GRID,
    "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlepad": 12, "figure.dpi": 150, "savefig.bbox": "tight",
})


def plot_mrr(mrr):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(mrr["month"], mrr["closing_mrr"], color=BLUE, lw=2)
    ax.fill_between(mrr["month"], mrr["closing_mrr"], color=BLUE, alpha=0.1, lw=0)
    last = mrr.iloc[-1]
    ax.annotate(f"${last['closing_mrr'] / 1000:,.0f}K", (last["month"], last["closing_mrr"]),
                xytext=(6, 0), textcoords="offset points", va="center", weight="bold")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K"))
    ax.set_ylim(0)
    ax.grid(True, axis="y")
    ax.tick_params(length=0)
    ax.set_title("Monthly recurring revenue")
    fig.savefig(REPORTS / "mrr.png")


def plot_cohorts(cohorts):
    table = cohorts.pivot(index="cohort", columns="months_since_signup", values="retention")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    mesh = ax.pcolormesh(table, cmap=BLUES, vmin=0, vmax=1, edgecolor="white", lw=1.5)
    ax.set_xticks([c + 0.5 for c in table.columns], table.columns)
    ax.set_yticks([i + 0.5 for i in range(len(table))],
                  [f"{d.year} Q{d.quarter}" for d in table.index])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Months since signup")
    ax.set_title("Customers still active, by signup quarter")
    bar = fig.colorbar(mesh, ax=ax, format=PercentFormatter(1), pad=0.02)
    bar.outline.set_visible(False)
    fig.savefig(REPORTS / "cohort_retention.png")


def plot_usage_churn(drivers):
    usage = drivers[drivers["driver"] == "Sessions per month"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bars = ax.bar(usage["level"], usage["monthly_churn_rate"], width=0.35, color=BLUE)
    ax.bar_label(bars, [f"{v:.1%}" for v in usage["monthly_churn_rate"]], padding=3, color=INK)
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.set_xlabel("Sessions in the month")
    ax.set_title("Customers who churn the following month")
    fig.savefig(REPORTS / "churn_by_usage.png")


def main():
    REPORTS.mkdir(exist_ok=True)
    con = connect()
    mrr = run_model(con, "mrr_movement")
    segments = run_model(con, "customer_segments")
    drivers = run_model(con, "churn_drivers")
    economics = run_model(con, "unit_economics")
    ab = evaluate(con.table("onboarding_experiment").df())
    churn_metrics, scores = train_and_score(con)

    segment_summary = (
        segments.merge(scores[["customer_id", "churn_risk"]], on="customer_id")
        .groupby("segment")
        .agg(customers=("customer_id", "size"), mrr=("current_mrr", "sum"),
             avg_sessions=("avg_sessions_3m", "mean"), avg_churn_risk=("churn_risk", "mean"))
        .sort_values("mrr", ascending=False).reset_index())

    tables = {"mrr_movement": mrr, "churn_drivers": drivers,
              "unit_economics": economics, "segment_summary": segment_summary}
    for name, frame in tables.items():
        frame.to_csv(REPORTS / f"{name}.csv", index=False, float_format="%.4f")
    summary = {
        "closing_mrr": float(mrr["closing_mrr"].iloc[-1]),
        "active_customers": len(segments),
        "avg_monthly_net_revenue_retention_last_12m": float(
            mrr["net_revenue_retention"].tail(12).mean()),
        "ab_test": {**{k: float(v) for k, v in vars(ab).items()}, "decision": ab.decision},
        "churn_model": {k: float(v) for k, v in churn_metrics.items()},
    }
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_mrr(mrr)
    plot_cohorts(run_model(con, "cohort_retention"))
    plot_usage_churn(drivers)
    print(json.dumps(summary, indent=2))
    for frame in (segment_summary, drivers, economics):
        print(frame.to_string(index=False, float_format="%.3f"), "\n")


if __name__ == "__main__":
    main()
