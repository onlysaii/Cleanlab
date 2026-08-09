"""
analyze_results.py
==================
Reads results_detailed.csv from run_experiments.py and produces:

  summary_metrics.csv        — mean, std, 95 % bootstrap CI per
                               (dataset, method, noise_rate)
  trend_summary.csv          — linear slope of each metric vs noise rate
  cleanlab_vs_baseline.csv   — head-to-head comparison table
  cleanlab_<metric>.png      — line plot per metric  (6 plots)
  heatmap_gain_<metric>.png  — gain heatmap per key metric (3 plots)

Usage
-----
    python analyze_results.py --input_csv outputs/results_detailed.csv
    python analyze_results.py --input_csv outputs/results_detailed.csv --output_dir outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

METRICS: List[str] = [
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "accuracy",
    "specificity",
    "mcc",
    "self_confidence_gap",
]

METRIC_LABELS: Dict[str, str] = {
    "precision":            "Precision",
    "recall":               "Recall",
    "f1":                   "F1-Score",
    "roc_auc":              "ROC-AUC",
    "average_precision":    "Average Precision (AP)",
    "accuracy":             "Accuracy",
    "specificity":          "Specificity",
    "mcc":                  "Matthews Correlation Coefficient (MCC)",
    "self_confidence_gap":  "Self-Confidence Gap (clean − corrupted)",
}

# Colour-blind-safe palette — one colour per dataset
DATASET_COLORS: Dict[str, str] = {
    "adult":          "#0072B2",   # blue
    "bank_marketing": "#E69F00",   # orange  (kept in case CSV contains it)
    "breast_cancer":  "#009E73",   # green
}

METHOD_STYLES: Dict[str, Dict] = {
    "cleanlab": {"linestyle": "-",  "marker": "o", "linewidth": 2.2, "markersize": 6},
    "baseline": {"linestyle": "--", "marker": "s", "linewidth": 1.6, "markersize": 5},
}

PLOT_METRICS: List[str] = [
    "precision", "recall", "f1",
    "roc_auc", "average_precision", "self_confidence_gap",
]

HEATMAP_METRICS: List[str] = ["f1", "precision", "roc_auc"]


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 5000,
    alpha:  float = 0.05,
    seed:   int   = 123,
) -> Tuple[float, float]:
    """Return (lo, hi) 95 % bootstrap confidence interval of the mean."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return float(values[0]), float(values[0])

    rng = np.random.default_rng(seed)
    boot = [
        float(np.mean(rng.choice(values, size=len(values), replace=True)))
        for _ in range(n_boot)
    ]
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return lo, hi


# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------

def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-seed rows into mean, std, and 95 % CI for every metric.
    Groups by (dataset, method, noise_rate).
    """
    rows: List[Dict] = []
    for (dataset, method, noise_rate), group in df.groupby(
        ["dataset", "method", "noise_rate"]
    ):
        row: Dict = {
            "dataset":    dataset,
            "method":     method,
            "noise_rate": noise_rate,
            "n_runs":     len(group),
        }
        for metric in METRICS:
            if metric not in group.columns:
                continue
            vals = group[metric].astype(float).to_numpy()
            mean = float(np.nanmean(vals))
            std  = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
            lo, hi = bootstrap_ci(vals)
            row[f"{metric}_mean"]      = mean
            row[f"{metric}_std"]       = std
            row[f"{metric}_ci95_low"]  = lo
            row[f"{metric}_ci95_high"] = hi

        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values(["dataset", "method", "noise_rate"])
        .reset_index(drop=True)
    )


def slope_summary(summary_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    Fit metric_mean ~ noise_rate (simple linear regression) per
    (dataset, method).  Returns slope, intercept, start/end values,
    and relative percentage drop from lowest to highest noise level.
    """
    rows = []
    for (dataset, method), group in summary_df.groupby(["dataset", "method"]):
        group = group.sort_values("noise_rate")
        x = group["noise_rate"].to_numpy(dtype=float)
        col = f"{metric}_mean"
        if col not in group.columns:
            continue
        y = group[col].to_numpy(dtype=float)

        slope, intercept = (np.polyfit(x, y, 1) if len(x) >= 2 else (np.nan, np.nan))

        start_val = float(y[0])
        end_val   = float(y[-1])
        rel_drop  = (
            (start_val - end_val) / abs(start_val) * 100
            if start_val not in (0.0,) and not np.isnan(start_val)
            else np.nan
        )

        rows.append({
            "dataset":               dataset,
            "method":                method,
            "metric":                metric,
            "slope_per_noise_unit":  float(slope)     if not np.isnan(slope)     else np.nan,
            "intercept":             float(intercept) if not np.isnan(intercept) else np.nan,
            "start_value":           start_val,
            "end_value":             end_val,
            "relative_drop_percent": float(rel_drop)  if not np.isnan(rel_drop)  else np.nan,
        })

    return pd.DataFrame(rows)


def comparison_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Side-by-side Cleanlab vs baseline for precision, recall, F1, ROC-AUC,
    and AP; includes absolute gain = cleanlab − baseline.
    """
    rows: List[Dict] = []
    for (dataset, noise_rate), group in summary_df.groupby(["dataset", "noise_rate"]):
        clean = group[group["method"] == "cleanlab"]
        base  = group[group["method"] == "baseline"]
        if clean.empty or base.empty:
            continue

        row: Dict = {"dataset": dataset, "noise_rate": noise_rate}
        for m in ["precision", "recall", "f1", "roc_auc", "average_precision"]:
            col = f"{m}_mean"
            if col not in group.columns:
                continue
            c_val = float(clean[col].iloc[0])
            b_val = float(base[col].iloc[0])
            row[f"cleanlab_{m}"] = round(c_val, 4)
            row[f"baseline_{m}"] = round(b_val, 4)
            row[f"gain_{m}"]     = round(c_val - b_val, 4)

        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _apply_style() -> None:
    """Publication-ready matplotlib style — no external dependencies."""
    plt.rcParams.update({
        "figure.facecolor":   "white",
        "axes.facecolor":     "#F7F7F7",
        "axes.edgecolor":     "#CCCCCC",
        "axes.grid":          True,
        "grid.color":         "white",
        "grid.linewidth":     1.0,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "font.family":        "DejaVu Sans",
        "font.size":          11,
        "axes.titlesize":     13,
        "axes.titleweight":   "bold",
        "axes.labelsize":     11,
        "legend.fontsize":    9,
        "legend.framealpha":  0.92,
        "xtick.direction":    "out",
        "ytick.direction":    "out",
        "figure.dpi":         100,
    })


def plot_metric(summary_df: pd.DataFrame, metric: str, out_path: Path) -> None:
    """
    Line plot: metric vs noise rate.
    - One colour per dataset; solid/dashed for cleanlab/baseline.
    - Error bars = ±1 std across seeds.
    - Shaded band = ±1 std region (alpha 0.10).
    """
    _apply_style()

    datasets = sorted(summary_df["dataset"].unique())
    methods  = sorted(summary_df["method"].unique())

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for dataset in datasets:
        colour = DATASET_COLORS.get(dataset, "#888888")
        for method in methods:
            style  = METHOD_STYLES.get(method, {})
            subset = (
                summary_df[
                    (summary_df["dataset"] == dataset)
                    & (summary_df["method"] == method)
                ]
                .sort_values("noise_rate")
            )
            if subset.empty:
                continue

            col_mean = f"{metric}_mean"
            col_std  = f"{metric}_std"
            if col_mean not in subset.columns:
                continue

            x    = subset["noise_rate"].to_numpy()
            y    = subset[col_mean].to_numpy()
            yerr = subset[col_std].fillna(0).to_numpy() if col_std in subset.columns else np.zeros_like(y)
            label = f"{dataset.replace('_', ' ').title()} · {method}"

            ax.errorbar(
                x, y, yerr=yerr,
                label=label,
                color=colour,
                capsize=4, capthick=1.4, elinewidth=1.2,
                **style,
            )
            ax.fill_between(x, y - yerr, y + yerr, alpha=0.10, color=colour)

    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_xlabel("Injected Label Noise Rate", labelpad=8)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric), labelpad=8)
    ax.set_title(f"{METRIC_LABELS.get(metric, metric)} vs Label Noise Rate", pad=12)
    ax.legend(loc="best")
    ax.set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap_gain(
    comparison_df: pd.DataFrame,
    metric: str,
    out_path: Path,
) -> None:
    """
    Heatmap of Cleanlab gain over baseline for one metric.
    Rows = datasets, columns = noise levels.
    Green = Cleanlab better, red = worse.
    """
    _apply_style()

    gain_col = f"gain_{metric}"
    if gain_col not in comparison_df.columns or comparison_df.empty:
        return

    pivot = comparison_df.pivot(index="dataset", columns="noise_rate", values=gain_col)
    if pivot.empty:
        return

    valid_vals = pivot.values[~np.isnan(pivot.values)]
    vmax = float(np.abs(valid_vals).max()) if len(valid_vals) else 0.2

    fig, ax = plt.subplots(figsize=(8, max(2.5, len(pivot.index) * 1.0 + 1.5)))
    im = ax.imshow(
        pivot.values,
        cmap=plt.get_cmap("RdYlGn"),
        vmin=-vmax, vmax=vmax,
        aspect="auto",
    )

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{v:.0%}" for v in pivot.columns], fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(
        [d.replace("_", " ").title() for d in pivot.index], fontsize=10
    )
    ax.set_xlabel("Noise Rate")
    ax.set_title(
        f"Cleanlab Gain over Baseline — {METRIC_LABELS.get(metric, metric)}",
        pad=10,
    )

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(
                    j, i, f"{val:+.3f}",
                    ha="center", va="center",
                    fontsize=9, color="black",
                )

    plt.colorbar(im, ax=ax, label="Gain (Cleanlab − Baseline)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def make_all_outputs(input_csv: Path, output_dir: Path) -> None:
    df = pd.read_csv(input_csv)

    # Validate required columns
    required = {"dataset", "method", "noise_rate", "seed"} | {
        m for m in METRICS if m != "self_confidence_gap"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")

    print(f"\n  Input : {input_csv.name}  ({len(df):,} rows)")
    print(f"  Datasets : {sorted(df['dataset'].unique())}")
    print(f"  Methods  : {sorted(df['method'].unique())}")
    print(f"  Noise %%  : {[f'{v:.0%}' for v in sorted(df['noise_rate'].unique())]}")
    print(f"  Seeds    : {sorted(df['seed'].unique())}")
    print()

    # 1. Summary metrics (mean / std / CI per group)
    summary      = summarize_results(df)
    summary_path = output_dir / "summary_metrics.csv"
    summary.to_csv(summary_path, index=False)
    print(f"  [✓] summary_metrics.csv        ({len(summary)} rows)")

    # 2. Trend slopes
    slope_metrics = ["precision", "recall", "f1", "roc_auc", "average_precision", "self_confidence_gap"]
    trends = pd.concat(
        [slope_summary(summary, m) for m in slope_metrics if f"{m}_mean" in summary.columns],
        ignore_index=True,
    )
    trend_path = output_dir / "trend_summary.csv"
    trends.to_csv(trend_path, index=False)
    print(f"  [✓] trend_summary.csv")

    # 3. Cleanlab vs baseline comparison
    comp      = comparison_table(summary)
    comp_path = output_dir / "cleanlab_vs_baseline.csv"
    comp.to_csv(comp_path, index=False)
    print(f"  [✓] cleanlab_vs_baseline.csv")

    # 4. Line plots — one per metric
    for metric in PLOT_METRICS:
        if f"{metric}_mean" not in summary.columns:
            continue
        path = output_dir / f"cleanlab_{metric}.png"
        plot_metric(summary, metric, path)
        print(f"  [✓] cleanlab_{metric}.png")

    # 5. Gain heatmaps
    for metric in HEATMAP_METRICS:
        if f"gain_{metric}" not in comp.columns:
            continue
        path = output_dir / f"heatmap_gain_{metric}.png"
        plot_heatmap_gain(comp, metric, path)
        print(f"  [✓] heatmap_gain_{metric}.png")

    # 6. Console summary
    _print_summary(summary, comp)


def _print_summary(summary: pd.DataFrame, comp: pd.DataFrame) -> None:
    """Print a readable results table to stdout."""
    print("\n" + "=" * 70)
    print("  KEY RESULTS — F1-Score by method and noise level")
    print("=" * 70)

    for dataset in sorted(summary["dataset"].unique()):
        print(f"\n  {dataset.replace('_', ' ').upper()}")
        sub = summary[summary["dataset"] == dataset]
        noise_vals = sorted(sub["noise_rate"].unique())

        # Header row
        header = f"  {'Method':<12}" + "".join(f"  {v:.0%}  " for v in noise_vals)
        print(header)
        print("  " + "-" * (len(header) - 2))

        for method in ["cleanlab", "baseline"]:
            m_sub = sub[sub["method"] == method].sort_values("noise_rate")
            if m_sub.empty:
                continue
            vals = "".join(
                f"  {v:.3f} " for v in m_sub["f1_mean"].to_numpy()
            )
            print(f"  {method:<12}{vals}")

    if not comp.empty and "gain_f1" in comp.columns:
        print("\n  Cleanlab avg F1 gain over baseline (across noise levels):")
        for dataset in sorted(comp["dataset"].unique()):
            gain = comp[comp["dataset"] == dataset]["gain_f1"].mean()
            print(f"    {dataset:<22}  avg gain = {gain:+.4f}")

    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyse Cleanlab experiment results and produce plots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input_csv",  type=str, required=True,
        help="Path to results_detailed.csv from run_experiments.py",
    )
    parser.add_argument(
        "--output_dir", type=str, default="outputs",
        help="Directory to save summaries and plots.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    make_all_outputs(Path(args.input_csv), output_dir)


if __name__ == "__main__":
    main()