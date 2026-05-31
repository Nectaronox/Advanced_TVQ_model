"""
visualization.py — NeurIPS-quality publication figures for Active-SINDy-TVQ.

Generates:
  Fig 1: Query efficiency curves (NRMSE vs oracle calls)
  Fig 2: Support recovery heatmap
  Fig 3: Noise robustness curves
  Fig 4: Phase portraits with selected queries
  Fig 5: Coefficient convergence
  Fig 6: TVQ+ component ablation
  Fig 7: Recovered equations table (LaTeX)
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec


# ─── Style setup ──────────────────────────────────────────────────────

def setup_style():
    """NeurIPS-quality plot style."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.2,
        "lines.linewidth": 2.0,
        "lines.markersize": 7,
    })


# Color palette (carefully chosen for accessibility + aesthetics)
COLORS = {
    "random": "#8B8B8B",
    "fisher": "#E8863A",
    "max_variance": "#9B59B6",
    "max_disagreement": "#3498DB",
    "support_entropy": "#27AE60",
    "tvq_plus": "#E74C3C",
}

MARKERS = {
    "random": "s",
    "fisher": "D",
    "max_variance": "^",
    "max_disagreement": "v",
    "support_entropy": "P",
    "tvq_plus": "o",
}

LABELS = {
    "random": "Random",
    "fisher": "Fisher D-opt",
    "max_variance": "Max Variance",
    "max_disagreement": "Max Disagreement",
    "support_entropy": "Support Entropy",
    "tvq_plus": "TVQ+ (Ours)",
}

SYS_TITLES = {
    "duffing": "Duffing Oscillator",
    "lotka": "Lotka–Volterra",
    "lorenz": "Lorenz System",
    "linear": "Linear Oscillator",
    "vanderpol": "Van der Pol",
}


# ─── Figure 1: Query Efficiency ──────────────────────────────────────

def plot_query_efficiency(df, output_dir, systems=None):
    """
    x-axis: oracle queries, y-axis: median NRMSE (log scale).
    One subplot per system.
    """
    setup_style()
    if systems is None:
        systems = sorted(df["system"].unique())

    n_sys = len(systems)
    fig, axes = plt.subplots(1, n_sys, figsize=(5.5 * n_sys, 4.5), sharey=True)
    if n_sys == 1:
        axes = [axes]

    for ax, sys_name in zip(axes, systems):
        sub = df[df["system"] == sys_name]
        agg = sub.groupby(["policy", "t"]).agg(
            median=("rollout_nrmse", "median"),
            q25=("rollout_nrmse", lambda x: np.percentile(x, 25)),
            q75=("rollout_nrmse", lambda x: np.percentile(x, 75)),
        ).reset_index()

        for policy in sorted(agg["policy"].unique()):
            s = agg[agg["policy"] == policy]
            color = COLORS.get(policy, "#333")
            marker = MARKERS.get(policy, "o")
            label = LABELS.get(policy, policy)
            ax.plot(s["t"], s["median"], marker=marker, color=color,
                    label=label, zorder=5)
            ax.fill_between(s["t"], s["q25"], s["q75"],
                            alpha=0.12, color=color, zorder=2)

        ax.set_xlabel("Oracle Queries")
        ax.set_yscale("log")
        ax.set_title(SYS_TITLES.get(sys_name, sys_name))
        ax.legend(loc="upper right", framealpha=0.9)

    axes[0].set_ylabel("Median Target NRMSE")
    fig.suptitle("Active Question Selection Accelerates Governing Equation Discovery",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(output_dir, "fig1_query_efficiency.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 2: Support Recovery Heatmap ──────────────────────────────

def plot_support_heatmap(df, output_dir, systems=None):
    """Heatmap: rows = (system, policy), columns = query step t."""
    setup_style()
    if systems is None:
        systems = sorted(df["system"].unique())

    agg = df.groupby(["system", "policy", "t"])["support_exact"].mean().reset_index()
    policies = sorted(agg["policy"].unique())
    t_vals = sorted(agg["t"].unique())

    n_rows = len(systems) * len(policies)
    data = np.zeros((n_rows, len(t_vals)))
    labels = []

    for i, sys_name in enumerate(systems):
        for j, pol in enumerate(policies):
            row_idx = i * len(policies) + j
            labels.append(f"{SYS_TITLES.get(sys_name, sys_name)[:8]} / {LABELS.get(pol, pol)}")
            for k, t in enumerate(t_vals):
                mask = (agg["system"] == sys_name) & (agg["policy"] == pol) & (agg["t"] == t)
                vals = agg.loc[mask, "support_exact"]
                data[row_idx, k] = vals.values[0] if len(vals) > 0 else 0

    cmap = LinearSegmentedColormap.from_list("support", ["#2c3e50", "#e74c3c", "#2ecc71"])
    fig, ax = plt.subplots(figsize=(max(8, len(t_vals)*1.2), max(4, n_rows*0.45)))
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)

    ax.set_xticks(range(len(t_vals)))
    ax.set_xticklabels([str(t) for t in t_vals])
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Oracle Queries")
    ax.set_title("Exact Support Recovery Rate", fontweight="bold")

    # Annotate cells
    for i in range(n_rows):
        for j in range(len(t_vals)):
            val = data[i, j]
            color = "white" if val < 0.5 else "black"
            ax.text(j, i, f"{val:.0%}", ha="center", va="center",
                    fontsize=7, color=color)

    fig.colorbar(im, ax=ax, label="Recovery Rate", shrink=0.8)
    fig.tight_layout()
    path = os.path.join(output_dir, "fig2_support_heatmap.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 3: Noise Robustness ──────────────────────────────────────

def plot_noise_robustness(df, output_dir, systems=None, fixed_t=None):
    """x-axis: noise σ, y-axis: support recovery rate at budget end."""
    setup_style()
    if systems is None:
        systems = sorted(df["system"].unique())
    noise_levels = sorted(df["noise"].unique())
    if len(noise_levels) < 2:
        print("  Skipping noise robustness (only one noise level)")
        return

    if fixed_t is None:
        fixed_t = df["t"].max()

    sub = df[df["t"] == fixed_t]
    n_sys = len(systems)
    fig, axes = plt.subplots(1, n_sys, figsize=(5.5*n_sys, 4.5), sharey=True)
    if n_sys == 1:
        axes = [axes]

    for ax, sys_name in zip(axes, systems):
        s = sub[sub["system"] == sys_name]
        agg = s.groupby(["policy", "noise"])["support_exact"].mean().reset_index()

        for policy in sorted(agg["policy"].unique()):
            ps = agg[agg["policy"] == policy]
            ax.plot(ps["noise"], ps["support_exact"],
                    marker=MARKERS.get(policy, "o"),
                    color=COLORS.get(policy, "#333"),
                    label=LABELS.get(policy, policy))

        ax.set_xlabel("Noise σ")
        ax.set_xscale("log")
        ax.set_title(SYS_TITLES.get(sys_name, sys_name))
        ax.legend()

    axes[0].set_ylabel("Exact Support Recovery Rate")
    fig.suptitle("Noise Robustness at Final Query Step", fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(output_dir, "fig3_noise_robustness.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 5: Coefficient Convergence ────────────────────────────────

def plot_coefficient_convergence(df, output_dir, systems=None):
    """Coefficient error convergence over queries."""
    setup_style()
    if systems is None:
        systems = sorted(df["system"].unique())

    n_sys = len(systems)
    fig, axes = plt.subplots(1, n_sys, figsize=(5.5*n_sys, 4.5), sharey=True)
    if n_sys == 1:
        axes = [axes]

    for ax, sys_name in zip(axes, systems):
        sub = df[df["system"] == sys_name]
        agg = sub.groupby(["policy", "t"])["coeff_error"].agg(
            ["mean", "std"]
        ).reset_index()

        for policy in sorted(agg["policy"].unique()):
            s = agg[agg["policy"] == policy]
            ax.plot(s["t"], s["mean"],
                    marker=MARKERS.get(policy, "o"),
                    color=COLORS.get(policy, "#333"),
                    label=LABELS.get(policy, policy))
            ax.fill_between(s["t"],
                            s["mean"] - s["std"],
                            s["mean"] + s["std"],
                            alpha=0.1, color=COLORS.get(policy, "#333"))

        ax.set_xlabel("Oracle Queries")
        ax.set_title(SYS_TITLES.get(sys_name, sys_name))
        ax.legend()

    axes[0].set_ylabel("Relative Coefficient Error")
    fig.suptitle("Coefficient Convergence", fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(output_dir, "fig5_coeff_convergence.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 7: Summary Table ─────────────────────────────────────────

def generate_latex_table(df, output_dir, fixed_t=None):
    """Generate a LaTeX results table for the paper."""
    if fixed_t is None:
        fixed_t = df["t"].max()

    sub = df[df["t"] == fixed_t]
    agg = sub.groupby(["system", "policy"]).agg(
        nrmse_mean=("rollout_nrmse", "mean"),
        nrmse_std=("rollout_nrmse", "std"),
        recovery=("support_exact", "mean"),
        coeff_err=("coeff_error", "mean"),
        f1=("support_f1", "mean"),
    ).reset_index()

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Final performance after all oracle queries. "
        r"Bold indicates best per system.}",
        r"\label{tab:results}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"System & Method & NRMSE$\downarrow$ & Recovery$\uparrow$ "
        r"& Coeff. Err$\downarrow$ & F1$\uparrow$ \\",
        r"\midrule",
    ]

    for sys_name in sorted(agg["system"].unique()):
        s = agg[agg["system"] == sys_name]
        best_nrmse = s["nrmse_mean"].min()
        best_rec = s["recovery"].max()
        best_ce = s["coeff_err"].min()
        best_f1 = s["f1"].max()

        for _, row in s.iterrows():
            def fmt(val, best, lower_better=True):
                s_val = f"{val:.3f}"
                if (lower_better and abs(val - best) < 1e-6) or \
                   (not lower_better and abs(val - best) < 1e-6):
                    return r"\textbf{" + s_val + "}"
                return s_val

            sn = SYS_TITLES.get(row["system"], row["system"])
            pn = LABELS.get(row["policy"], row["policy"])
            lines.append(
                f"  {sn} & {pn} "
                f"& {fmt(row['nrmse_mean'], best_nrmse)} "
                f"& {fmt(row['recovery'], best_rec, False)} "
                f"& {fmt(row['coeff_err'], best_ce)} "
                f"& {fmt(row['f1'], best_f1, False)} \\\\"
            )
        lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines.extend([
        r"\end{tabular}",
        r"\end{table}",
    ])

    path = os.path.join(output_dir, "table_results.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Saved: {path}")


# ─── Master figure generator ─────────────────────────────────────────

def generate_all_figures(df, output_dir="results"):
    """Generate all publication figures from raw results DataFrame."""
    os.makedirs(output_dir, exist_ok=True)
    print("Generating publication figures...")

    plot_query_efficiency(df, output_dir)
    plot_support_heatmap(df, output_dir)
    plot_noise_robustness(df, output_dir)
    plot_coefficient_convergence(df, output_dir)
    generate_latex_table(df, output_dir)

    print("All figures generated!")
