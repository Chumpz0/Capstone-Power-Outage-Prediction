"""Render local comparison charts from recorded aggregate results only.

Run from any directory with the project's Python environment. No fitting,
prediction, or row-level test-data access is performed.
"""

from pathlib import Path
import csv
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
FINAL_SOURCE = ROOT / "reports/final_evaluation/2026-11-25/results.json"
NOTEBOOK_SOURCE = ROOT / "notebooks/03_modeling.ipynb"
OPT_SOURCE = ROOT / "reports/optimization/2026-11-24/results.json"
BLUE, GRAY, TEAL = "#2364AA", "#8A96A3", "#008578"
BG, INK = "#FAFBFD", "#172B42"


def save(fig, name):
    for extension in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=220, facecolor=BG)
    plt.close(fig)


def heading(fig, title, subtitle):
    fig.suptitle(title, x=0.07, y=0.965, ha="left", fontsize=21, weight="bold")
    fig.text(0.07, 0.89, subtitle, color="#526578", fontsize=11)


def historical_baselines():
    """Read the notebook's recorded display precision, without executing it."""
    notebook = json.loads(NOTEBOOK_SOURCE.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            plain = "".join(output.get("data", {}).get("text/plain", []))
            if "always_train_rate" in plain and "logistic_regression" in plain:
                rows = re.findall(
                    r"^\s*\d+\s+(\w+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
                    plain, re.MULTILINE,
                )
                assert len(rows) == 5, "Expected five recorded historical baselines"
                return [(name, dict(zip(("pr_auc", "brier", "recall_top10"), map(float, values))))
                        for name, *values in rows]
    raise ValueError("Recorded baseline table not found")


def main():
    OUT.mkdir(exist_ok=True)
    result = json.loads(FINAL_SOURCE.read_text(encoding="utf-8"))
    metrics, validation = result["metrics"], result["validation"]
    optimized = json.loads(OPT_SOURCE.read_text(encoding="utf-8"))["nested"]["metrics"]
    history = historical_baselines()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "figure.facecolor": BG, "axes.facecolor": BG,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": "#CFD8E3",
        "axes.axisbelow": True, "svg.fonttype": "none",
    })

    # Primary apples-to-apples comparison: identical held-out 2025 rows.
    fig, axes = plt.subplots(1, 4, figsize=(15, 6))
    heading(fig, "Final model vs. benchmark", "Held-out 2025 | 32,098 county/episode rows | frozen sigmoid-calibrated gradient boosting")
    specs = [("pr_auc", "Average precision", "Higher is better", 0.7),
             ("brier", "Brier score", "Lower is better", 0.15),
             ("recall_top10", "Recall in top 10%", "Higher is better", 0.55),
             ("brier_skill", "Brier skill", "Higher is better · diagnostic", 0.36)]
    for ax, (key, title, direction, upper) in zip(axes, specs):
        baseline, final = metrics[f"reference_{key}"], metrics[key]
        bars = ax.bar([0, 1], [baseline, final], color=[GRAY, BLUE], width=0.58)
        labels = [f"{v:.2%}" if key == "recall_top10" else f"{v:.4f}" for v in [baseline, final]]
        ax.bar_label(bars, labels=labels, padding=7, fontsize=12, weight="bold")
        ax.set(xticks=[0, 1], xticklabels=["Benchmark", "Final model"], ylim=(0, upper))
        ax.set_title(f"{title}\n{direction}", fontsize=12, loc="left", pad=18)
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(axis="both", length=0)
        if key == "recall_top10":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    gain = metrics["pr_auc"] - metrics["reference_pr_auc"]
    fig.text(0.07, 0.12, f"AP gain: +{gain:.4f}  |  paired 95% bootstrap interval: [{metrics['pr_auc_gain_ci_low']:.4f}, {metrics['pr_auc_gain_ci_high']:.4f}]", fontsize=12, weight="bold")
    fig.text(0.07, 0.065, "1,000 whole-episode resamples; frozen predictions only. All three primary benchmark-relative criteria passed.", fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.71, bottom=0.27, wspace=0.45)
    save(fig, "01_final_vs_reference")

    # Historical development evidence stays visibly separate from final testing.
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.5))
    heading(fig, "From historical baselines to final evaluation", "2024 development and 2025 test results use different populations; differences across years are descriptive.")
    names = ["Constant training rate", "Storm-family rate", "County history", "Family × history", "Logistic regression", "Selected boosting", "2025 benchmark", "2025 final model"]
    records = [m for _, m in history] + [optimized, {k: metrics[f"reference_{k}"] for k in ("pr_auc", "brier", "recall_top10")}, metrics]
    positions = np.array([0, 1, 2, 3, 4, 5, 7, 8])
    colors = [GRAY] * 5 + [TEAL, GRAY, BLUE]
    for ax, key, title, upper in zip(axes, ["pr_auc", "brier", "recall_top10"], ["Average precision ↑", "Brier score ↓", "Recall in top 10% ↑"], [0.75, 0.18, 0.52]):
        ax.axhspan(6.25, 8.7, color="#EAF1FB", zorder=0)
        bars = ax.barh(positions, [r[key] for r in records], color=colors, height=0.62)
        labels = [f"{r[key]:.2%}" if key == "recall_top10" else f"{r[key]:.4f}" for r in records]
        ax.bar_label(bars, labels=labels, padding=6, fontsize=10)
        ax.set(yticks=positions, yticklabels=names if ax is axes[0] else [], xlim=(0, upper), ylim=(8.7, -0.7))
        ax.set_title(title, loc="left", pad=16, weight="bold")
        ax.grid(axis="x", alpha=0.2)
        ax.tick_params(length=0)
        if key == "recall_top10":
            ax.xaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(handles=[Patch(color=GRAY, label="Baseline / benchmark"), Patch(color=TEAL, label="2024 selected model"), Patch(color=BLUE, label="2025 final model")], loc="lower center", bbox_to_anchor=(0.57, 0.09), ncol=3, frameon=False)
    fig.text(0.07, 0.06, "Upper block: 2024 validation (31,064 rows). Shaded block: held-out 2025 (32,098 rows).", fontsize=10)
    fig.text(0.07, 0.025, "Historical notebook baselines are recorded to 6 decimals. AP is average precision. Retrospective evaluation, not demonstrated forecasting.", fontsize=9, color="#526578")
    fig.subplots_adjust(left=0.205, right=0.97, top=0.78, bottom=0.22, wspace=0.22)
    save(fig, "02_historical_baselines_and_final")

    fig, ax = plt.subplots(figsize=(11, 6.5))
    heading(fig, "More outages caught at the same risk budget", f"Held-out 2025 | top {validation['flagged_rows']:,} ranked rows flagged for each predictor")
    caught = [validation["reference_caught_positives"], validation["caught_positives"]]
    missed = [validation["positive_rows"] - v for v in caught]
    ax.barh([1, 0], caught, color=[GRAY, BLUE], height=0.52)
    ax.barh([1, 0], missed, left=caught, color="#E1E7EF", height=0.52)
    for y, hit, miss in zip([1, 0], caught, missed):
        ax.text(hit / 2, y, f"{hit:,} caught", va="center", ha="center", color="white", weight="bold", fontsize=13)
        ax.text(hit + miss / 2, y, f"{miss:,} missed", va="center", ha="center", color=INK, fontsize=12)
    ax.set(yticks=[1, 0], yticklabels=["Benchmark", "Final model"], xlim=(0, validation["positive_rows"]), ylim=(-0.65, 1.65), xlabel="Positive county/episode rows (4,961 total)")
    ax.grid(axis="x", alpha=0.2)
    ax.tick_params(length=0)
    additional = caught[1] - caught[0]
    recall_delta = 100 * (metrics["recall_top10"] - metrics["reference_recall_top10"])
    fig.text(0.17, 0.14, f"{additional:,} additional positive rows caught  |  recall +{recall_delta:.2f} percentage points", fontsize=14, weight="bold", color=BLUE)
    fig.text(0.17, 0.07, "Top-10% ranking is an illustrative risk budget, not a demonstrated operational capacity.", fontsize=10)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.77, bottom=0.28)
    save(fig, "03_outages_caught")

    with (OUT / "comparison_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["evaluation_year", "predictor", "pr_auc", "brier", "recall_top10", "source", "precision"])
        for name, record in history:
            writer.writerow([2024, name, record["pr_auc"], record["brier"], record["recall_top10"], str(NOTEBOOK_SOURCE.relative_to(ROOT)), "6 decimal notebook display"])
        for year, name, record, source in [(2024, "selected_boosting", optimized, OPT_SOURCE), (2025, "benchmark", {k: metrics[f"reference_{k}"] for k in ("pr_auc", "brier", "recall_top10")}, FINAL_SOURCE), (2025, "final_model", metrics, FINAL_SOURCE)]:
            writer.writerow([year, name, record["pr_auc"], record["brier"], record["recall_top10"], str(source.relative_to(ROOT)), "JSON full precision"])
    (OUT / "NOTES.txt").write_text(
        "Comparison visualizations\n\n"
        "Each chart is exported as a high-resolution PNG and an editable SVG.\n"
        "01: Same-row 2025 final model versus training-derived benchmark.\n"
        "02: Historical 2024 baselines and selected boosting, separated from 2025 results.\n"
        "03: Positive rows caught/missed at the identical top-10% flagging budget.\n\n"
        "Values come from recorded notebook outputs and aggregate report JSON; no models are rerun.\n"
        "Historical baseline values are available to six decimals in the notebook.\n"
        "AP denotes sklearn average precision, not trapezoidal PR integration.\n"
        "Brier skill uses evaluation prevalence. Bootstrap uncertainty excludes retraining/selection.\n"
        "2024 versus 2025 changes are not like-for-like improvement estimates.\n"
        "All results describe retrospective performance, not proven forecasting.\n\n"
        "Regenerate from repository root:\n"
        "  .venv\\Scripts\\python.exe visualizations\\generate_comparisons.py\n\n"
        "This entire folder, including the script, is intentionally ignored by Git.\n",
        encoding="utf-8",
    )
    print(f"Created 3 charts (PNG + SVG), comparison_metrics.csv, and NOTES.txt in {OUT}")


if __name__ == "__main__":
    main()
