"""Create 2x2 metric panels for the hard-system simulation results.

The script uses the same result files as the support-recovery comparison:
Duffing, Forced Duffing, Coupled Forced Duffing, and Quadratic Drag Projectile.
It intentionally excludes rollout NRMSE and coefficient error, and plots the
other common metrics across oracle queries.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "final_result" / "extra_metric_panels"

SYSTEM_SOURCES = [
    (
        "duffing",
        "Duffing oscillator",
        ROOT / "final_result" / "core_run" / "raw_results.csv",
    ),
    (
        "forcedduffing",
        "Forced Duffing",
        ROOT / "final_result" / "forced_duffing_budget8" / "raw_results.csv",
    ),
    (
        "coupledduffing",
        "Coupled Forced Duffing",
        ROOT / "final_result" / "coupled_duffing_budget6" / "raw_results.csv",
    ),
    (
        "dragprojectile",
        "Quadratic Drag Projectile",
        ROOT / "final_result" / "drag_projectile_noise005_budget2" / "raw_results.csv",
    ),
]

POLICY_ORDER = ["random", "fisher", "tvq_plus"]
POLICY_LABELS = {
    "random": "Random",
    "fisher": "Fisher",
    "tvq_plus": "TVQ+",
}
POLICY_COLORS = {
    "random": "#7f8c8d",
    "fisher": "#2f80c0",
    "tvq_plus": "#cf3637",
}
POLICY_MARKERS = {
    "random": "o",
    "fisher": "s",
    "tvq_plus": "^",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.28,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
        }
    )


def support_exact_to_float(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(float)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0})
    )


def normalize_policy(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .replace(
            {
                "tvq_full": "tvq_plus",
                "tvq_tuned": "tvq_plus",
                "tvq+": "tvq_plus",
            }
        )
    )


def load_results() -> pd.DataFrame:
    frames = []
    for system_key, system_title, path in SYSTEM_SOURCES:
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        if "system" in df.columns:
            system_mask = df["system"].astype(str).str.lower() == system_key
            df = df[system_mask].copy()
        if "policy" not in df.columns and "method" in df.columns:
            df["policy"] = df["method"]
        df["policy"] = normalize_policy(df["policy"])
        df["system_key"] = system_key
        df["system_title"] = system_title
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True, sort=False)
    all_df = all_df[all_df["policy"].isin(POLICY_ORDER)].copy()
    all_df["support_exact_rate"] = support_exact_to_float(all_df["support_exact"])

    numeric_columns = [
        "t",
        "support_exact_rate",
        "support_f1",
        "support_precision",
        "support_recall",
        "n_active_terms",
        "n_true_terms",
        "q_norm",
        "select_time",
    ]
    for col in numeric_columns:
        if col in all_df.columns:
            all_df[col] = pd.to_numeric(all_df[col], errors="coerce")

    return all_df


def aggregate_metric(
    df: pd.DataFrame,
    metric: str,
    agg_func: str | Callable[[pd.Series], float] = "mean",
) -> pd.DataFrame:
    return (
        df.dropna(subset=[metric])
        .groupby(["system_key", "system_title", "policy", "t"], as_index=False)[metric]
        .agg(value=agg_func)
    )


def plot_metric_panel(
    df: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    filename: str,
    ylim: tuple[float, float] | None = None,
    agg_func: str | Callable[[pd.Series], float] = "mean",
    add_true_terms: bool = False,
) -> None:
    setup_style()
    agg = aggregate_metric(df, metric, agg_func=agg_func)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=ylim is not None)
    axes = axes.flatten()

    for ax, (system_key, system_title, _path) in zip(axes, SYSTEM_SOURCES):
        system_df = agg[agg["system_key"] == system_key]
        for policy in POLICY_ORDER:
            policy_df = system_df[system_df["policy"] == policy].sort_values("t")
            if policy_df.empty:
                continue
            ax.plot(
                policy_df["t"],
                policy_df["value"],
                color=POLICY_COLORS[policy],
                marker=POLICY_MARKERS[policy],
                label=POLICY_LABELS[policy],
            )

        if add_true_terms:
            true_terms = (
                df[df["system_key"] == system_key]["n_true_terms"].dropna().median()
            )
            if pd.notna(true_terms):
                ax.axhline(
                    true_terms,
                    color="#222222",
                    linestyle="--",
                    linewidth=1.25,
                    alpha=0.75,
                    label="True terms",
                )

        ax.set_title(system_title)
        ax.set_xlabel("Oracle queries")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(framealpha=0.9)

    fig.suptitle(title, fontsize=15, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    png_path = OUTPUT_DIR / f"{filename}.png"
    pdf_path = OUTPUT_DIR / f"{filename}.pdf"
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path.relative_to(ROOT)}")
    print(f"Saved {pdf_path.relative_to(ROOT)}")


def write_summary(df: pd.DataFrame) -> None:
    metrics = [
        "support_exact_rate",
        "support_f1",
        "support_precision",
        "support_recall",
        "n_active_terms",
        "q_norm",
        "select_time",
    ]
    summary_frames = []
    for metric in metrics:
        summary = aggregate_metric(df, metric)
        summary["metric"] = metric
        summary_frames.append(summary)

    out = pd.concat(summary_frames, ignore_index=True)
    out = out[["metric", "system_key", "system_title", "policy", "t", "value"]]
    out.to_csv(OUTPUT_DIR / "extra_metric_panel_summary.csv", index=False)
    print(f"Saved {(OUTPUT_DIR / 'extra_metric_panel_summary.csv').relative_to(ROOT)}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_results()
    write_summary(df)

    plot_metric_panel(
        df,
        "support_exact_rate",
        "Sparse law recovery across queries",
        "Exact support recovery rate",
        "support_exact_recovery_panel",
        ylim=(-0.05, 1.05),
    )
    plot_metric_panel(
        df,
        "support_f1",
        "Support F1 across queries",
        "Support F1",
        "support_f1_panel",
        ylim=(-0.05, 1.05),
    )
    plot_metric_panel(
        df,
        "support_precision",
        "Support precision across queries",
        "Support precision",
        "support_precision_panel",
        ylim=(-0.05, 1.05),
    )
    plot_metric_panel(
        df,
        "support_recall",
        "Support recall across queries",
        "Support recall",
        "support_recall_panel",
        ylim=(-0.05, 1.05),
    )
    plot_metric_panel(
        df,
        "n_active_terms",
        "Recovered model size across queries",
        "Recovered active terms",
        "active_terms_panel",
        agg_func="mean",
        add_true_terms=True,
    )
    plot_metric_panel(
        df,
        "q_norm",
        "Selected query norm across queries",
        "Query norm",
        "query_norm_panel",
    )
    plot_metric_panel(
        df,
        "select_time",
        "Query selection time across queries",
        "Selection time (s)",
        "selection_time_panel",
    )


if __name__ == "__main__":
    main()
