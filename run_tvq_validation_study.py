"""
Run TVQ+ validation experiments for the paper:

1. TVQ+ component ablations.
2. Representative recovered equations.
3. Query-efficiency statistics with paired tests.

The script intentionally writes a self-contained result folder so the paper can
refer to a single reproducibility artifact.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from acquisition import TVQConfig, score_candidates_tvq_plus, select_query
from integrator import oracle_query
from metrics import compute_all_metrics, query_to_recovery
from sindy_engine import stlsq
from systems import get_system


SYSTEM_CONFIGS: dict[str, dict[str, Any]] = {
    "duffing": {
        "label": "Duffing oscillator",
        "budget": 4,
        "noise": 0.01,
    },
    "forcedduffing": {
        "label": "Forced Duffing",
        "budget": 8,
        "noise": 0.01,
    },
    "coupledduffing": {
        "label": "Coupled Forced Duffing",
        "budget": 6,
        "noise": 0.01,
    },
    "dragprojectile": {
        "label": "Quadratic Drag Projectile",
        "budget": 2,
        "noise": 0.05,
    },
}


OUTPUT_NAMES: dict[str, list[str]] = {
    "duffing": ["x", "v"],
    "forcedduffing": ["x", "v", "c", "s"],
    "coupledduffing": ["x1", "v1", "x2", "v2", "c", "s"],
    "dragprojectile": ["px", "py", "vx", "vy"],
}


@dataclass(frozen=True)
class MethodSpec:
    name: str
    label: str
    policy: str
    weight_overrides: dict[str, float] | None = None
    use_sig: bool = True


METHODS: list[MethodSpec] = [
    MethodSpec("tvq_full", "TVQ+ full", "tvq_custom", None, True),
    MethodSpec(
        "tvq_tuned",
        "TVQ+ tuned",
        "tvq_custom",
        {
            "lambda_T": 0.38,
            "lambda_F": 0.36,
            "lambda_S": 0.20,
            "lambda_M": 0.03,
            "lambda_C": 0.02,
            "lambda_U": 0.01,
        },
        True,
    ),
    MethodSpec("wo_epig", "TVQ+ w/o EPIG", "tvq_custom", {"lambda_T": 0.0}, True),
    MethodSpec("wo_fisher", "TVQ+ w/o Fisher", "tvq_custom", {"lambda_F": 0.0}, True),
    MethodSpec("wo_support", "TVQ+ w/o support", "tvq_custom", {"lambda_S": 0.0}, False),
    MethodSpec("wo_mdl", "TVQ+ w/o MDL", "tvq_custom", {"lambda_M": 0.0}, True),
    MethodSpec("wo_risk", "TVQ+ w/o risk", "tvq_custom", {"lambda_U": 0.0}, True),
    MethodSpec("fisher", "Fisher", "fisher", None, False),
    MethodSpec("random", "Random", "random", None, False),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TVQ+ ablation/statistics study.")
    parser.add_argument("--output", default="final_result/tvq_validation_study")
    parser.add_argument("--systems", nargs="+", default=list(SYSTEM_CONFIGS))
    parser.add_argument("--methods", nargs="+", default=[m.name for m in METHODS])
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--n-candidates", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.07)
    parser.add_argument("--support-ensemble", type=int, default=6)
    parser.add_argument("--max-equations-per-system", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def tvq_config(
    method: MethodSpec,
    noise: float,
    threshold: float,
    support_ensemble: int,
) -> TVQConfig:
    cfg = TVQConfig(
        threshold=threshold,
        sigma=noise if noise > 0 else 0.01,
        use_sig=method.use_sig,
        n_ensemble=support_ensemble,
    )
    for key, value in (method.weight_overrides or {}).items():
        setattr(cfg, key, value)
    return cfg


def select_method_query(
    method: MethodSpec,
    system,
    data: tuple[np.ndarray, np.ndarray],
    candidates: list[tuple[float, ...]],
    rng: np.random.Generator,
    cfg: TVQConfig,
) -> tuple[int, dict[str, float]]:
    if method.policy == "tvq_custom":
        scores = score_candidates_tvq_plus(system, data, candidates, config=cfg, rng=rng)
        idx = int(np.argmax(scores.tvq_plus))
        return idx, {
            "selected_score": float(scores.tvq_plus[idx]),
            "selected_epig": float(scores.epig[idx]),
            "selected_fisher": float(scores.fisher_gain[idx]),
            "selected_sig": float(scores.sig[idx]),
            "selected_mdl": float(scores.mdl_gain[idx]),
            "selected_cost": float(scores.cost[idx]),
            "selected_risk": float(scores.verifier_risk[idx]),
        }
    idx, _scores = select_query(method.policy, system, data, candidates, rng, config=cfg)
    return idx, {
        "selected_score": math.nan,
        "selected_epig": math.nan,
        "selected_fisher": math.nan,
        "selected_sig": math.nan,
        "selected_mdl": math.nan,
        "selected_cost": math.nan,
        "selected_risk": math.nan,
    }


def run_one(
    system_name: str,
    method: MethodSpec,
    seed: int,
    budget: int,
    noise: float,
    n_candidates: int,
    threshold: float,
    support_ensemble: int,
) -> tuple[list[dict[str, Any]], np.ndarray, list[tuple[float, ...]]]:
    rng = np.random.default_rng(seed)
    system = get_system(system_name)
    data = None
    for q0 in system.initial_queries():
        x, xdot = oracle_query(system, q0, noise_std=noise, rng=rng)
        if data is None:
            data = (x, xdot)
        else:
            data = (np.vstack([data[0], x]), np.vstack([data[1], xdot]))
    if data is None:
        raise RuntimeError("system returned no initial queries")

    candidates = system.candidate_pool(rng, n=n_candidates)
    selected_queries: list[tuple[float, ...]] = []
    cfg = tvq_config(method, noise, threshold, support_ensemble)
    rows: list[dict[str, Any]] = []

    for t in range(budget + 1):
        xi = stlsq(system.library(data[0]), data[1], threshold=threshold)
        metrics = compute_all_metrics(xi, system)
        row: dict[str, Any] = {
            "system": system_name,
            "system_label": SYSTEM_CONFIGS[system_name]["label"],
            "method": method.name,
            "method_label": method.label,
            "seed": seed,
            "noise": noise,
            "budget": budget,
            "t": t,
            "n_candidates": n_candidates,
            "support_ensemble": support_ensemble,
            **metrics,
        }
        for i in range(system.state_dim):
            row[f"q{i}"] = math.nan
        row.update(
            {
                "q_norm": math.nan,
                "select_time": math.nan,
                "selected_score": math.nan,
                "selected_epig": math.nan,
                "selected_fisher": math.nan,
                "selected_sig": math.nan,
                "selected_mdl": math.nan,
                "selected_cost": math.nan,
                "selected_risk": math.nan,
            }
        )
        rows.append(row)

        if t == budget or not candidates:
            return rows, xi, selected_queries

        t0 = time.time()
        idx, score_info = select_method_query(method, system, data, candidates, rng, cfg)
        elapsed = time.time() - t0
        q = candidates.pop(idx)
        selected_queries.append(q)

        q_arr = np.asarray(q, dtype=float)
        rows[-1]["q_norm"] = float(np.linalg.norm(q_arr))
        rows[-1]["select_time"] = float(elapsed)
        for i, value in enumerate(q_arr):
            rows[-1][f"q{i}"] = float(value)
        rows[-1].update(score_info)

        x_new, xdot_new = oracle_query(system, q, noise_std=noise, rng=rng)
        data = (np.vstack([data[0], x_new]), np.vstack([data[1], xdot_new]))

    raise AssertionError("loop should return from inside")


def format_equations(system_name: str, xi: np.ndarray, tol: float = 0.10) -> str:
    system = get_system(system_name)
    names = OUTPUT_NAMES.get(system_name, [f"x{i}" for i in range(system.state_dim)])
    lines = []
    for out_idx in range(system.state_dim):
        terms = []
        for feat_idx, coef in enumerate(xi[:, out_idx]):
            if abs(coef) <= tol:
                continue
            feature = system.feature_names[feat_idx].replace("²", "^2").replace("³", "^3")
            sign = "+" if coef >= 0 else "-"
            terms.append(f"{sign} {abs(coef):.4g}*{feature}")
        rhs = " ".join(terms).lstrip("+ ").strip()
        if not rhs:
            rhs = "0"
        lhs = names[out_idx] if out_idx < len(names) else f"x{out_idx}"
        lines.append(f"d{lhs}/dt = {rhs}")
    return "\n".join(lines)


def run_matrix(args: argparse.Namespace, methods: list[MethodSpec]) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    raw_path = output / "raw_results.csv"
    equation_path = output / "equation_examples.csv"
    if raw_path.exists() and equation_path.exists() and not args.overwrite:
        return pd.read_csv(raw_path), pd.read_csv(equation_path)

    all_rows: list[dict[str, Any]] = []
    eq_rows: list[dict[str, Any]] = []
    total = len(args.systems) * len(methods) * args.seeds
    done = 0
    for system_name in args.systems:
        if system_name not in SYSTEM_CONFIGS:
            raise ValueError(f"unknown configured system: {system_name}")
        sys_cfg = SYSTEM_CONFIGS[system_name]
        for method in methods:
            for seed in range(args.seeds):
                done += 1
                print(
                    f"[{done:04d}/{total:04d}] {system_name}/{method.name}/seed={seed}",
                    flush=True,
                )
                rows, final_xi, selected_queries = run_one(
                    system_name=system_name,
                    method=method,
                    seed=seed,
                    budget=int(sys_cfg["budget"]),
                    noise=float(sys_cfg["noise"]),
                    n_candidates=args.n_candidates,
                    threshold=args.threshold,
                    support_ensemble=args.support_ensemble,
                )
                all_rows.extend(rows)
                final_metrics = rows[-1]
                eq_rows.append(
                    {
                        "system": system_name,
                        "system_label": sys_cfg["label"],
                        "method": method.name,
                        "method_label": method.label,
                        "seed": seed,
                        "final_support_exact": final_metrics["support_exact"],
                        "final_rollout_nrmse": final_metrics["rollout_nrmse"],
                        "final_coeff_error": final_metrics["coeff_error"],
                        "selected_queries": json.dumps(selected_queries),
                        "equation": format_equations(system_name, final_xi, tol=args.threshold),
                    }
                )

                if done % 12 == 0:
                    pd.DataFrame(all_rows).to_csv(raw_path, index=False)
                    pd.DataFrame(eq_rows).to_csv(equation_path, index=False)

    raw_df = pd.DataFrame(all_rows)
    eq_df = pd.DataFrame(eq_rows)
    raw_df.to_csv(raw_path, index=False)
    eq_df.to_csv(equation_path, index=False)
    return raw_df, eq_df


def summarize_runs(raw: pd.DataFrame, eq: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    final = raw.sort_values("t").groupby(["system", "method", "seed"], as_index=False).tail(1)

    final_summary = (
        final.groupby(["system_label", "method_label", "system", "method", "noise", "budget"])
        .agg(
            n_seeds=("seed", "nunique"),
            median_nrmse=("rollout_nrmse", "median"),
            mean_nrmse=("rollout_nrmse", "mean"),
            support_rate=("support_exact", "mean"),
            mean_f1=("support_f1", "mean"),
            coeff_error=("coeff_error", "mean"),
            mean_terms=("n_active_terms", "mean"),
        )
        .reset_index()
        .sort_values(["system_label", "median_nrmse"])
    )
    final_summary.to_csv(output / "final_ablation_summary.csv", index=False)

    run_stats = []
    for (system, method, seed), group in raw.groupby(["system", "method", "seed"]):
        group = group.sort_values("t")
        support_hist = [bool(x) for x in group["support_exact"].tolist()]
        first = query_to_recovery(support_hist)
        if first < 0:
            first = int(group["budget"].iloc[0]) + 1
        run_stats.append(
            {
                "system": system,
                "system_label": group["system_label"].iloc[0],
                "method": method,
                "method_label": group["method_label"].iloc[0],
                "seed": seed,
                "budget": int(group["budget"].iloc[0]),
                "final_nrmse": float(group["rollout_nrmse"].iloc[-1]),
                "final_support": bool(group["support_exact"].iloc[-1]),
                "final_coeff_error": float(group["coeff_error"].iloc[-1]),
                "first_support_t": int(first),
                "auc_nrmse": float(np.trapezoid(np.clip(group["rollout_nrmse"].to_numpy(), 0, 100), group["t"].to_numpy())),
                "auc_support": float(np.trapezoid(group["support_exact"].astype(float).to_numpy(), group["t"].to_numpy())),
            }
        )
    stats_df = pd.DataFrame(run_stats)
    stats_df.to_csv(output / "run_query_efficiency_stats.csv", index=False)

    efficiency_summary = (
        stats_df.groupby(["system_label", "method_label", "system", "method"])
        .agg(
            n_seeds=("seed", "nunique"),
            median_final_nrmse=("final_nrmse", "median"),
            support_rate=("final_support", "mean"),
            median_first_support_t=("first_support_t", "median"),
            mean_first_support_t=("first_support_t", "mean"),
            median_auc_nrmse=("auc_nrmse", "median"),
            median_auc_support=("auc_support", "median"),
            mean_coeff_error=("final_coeff_error", "mean"),
        )
        .reset_index()
        .sort_values(["system_label", "median_auc_nrmse"])
    )
    efficiency_summary.to_csv(output / "query_efficiency_summary.csv", index=False)

    paired = paired_tests(stats_df)
    paired.to_csv(output / "paired_tests.csv", index=False)

    chosen_eq = choose_equation_examples(eq, max_per_system=3)
    chosen_eq.to_csv(output / "selected_equation_examples.csv", index=False)
    write_markdown_report(final_summary, efficiency_summary, paired, chosen_eq, output)


def paired_tests(stats_df: pd.DataFrame) -> pd.DataFrame:
    try:
        from scipy import stats
    except Exception:
        stats = None

    rows = []
    baselines = ["random", "fisher"]
    reference_methods = ["tvq_full", "tvq_tuned"]
    metrics = [
        ("final_nrmse", "lower"),
        ("auc_nrmse", "lower"),
        ("first_support_t", "lower"),
        ("auc_support", "higher"),
        ("final_coeff_error", "lower"),
    ]
    for system in sorted(stats_df["system"].unique()):
        system_df = stats_df[stats_df["system"] == system]
        for reference in reference_methods:
            ref_df = system_df[system_df["method"] == reference].set_index("seed")
            if ref_df.empty:
                continue
            for baseline in baselines:
                base = system_df[system_df["method"] == baseline].set_index("seed")
                common = sorted(set(ref_df.index).intersection(base.index))
                if not common:
                    continue
                for metric, direction in metrics:
                    a = ref_df.loc[common, metric].astype(float).to_numpy()
                    b = base.loc[common, metric].astype(float).to_numpy()
                    diff = a - b
                    if direction == "higher":
                        improvement = diff
                    else:
                        improvement = b - a
                    p_t = math.nan
                    p_w = math.nan
                    if stats is not None and len(common) >= 2:
                        try:
                            p_t = float(stats.ttest_rel(a, b).pvalue)
                        except Exception:
                            p_t = math.nan
                        try:
                            if np.allclose(diff, 0):
                                p_w = 1.0
                            else:
                                p_w = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
                        except Exception:
                            p_w = math.nan
                    rows.append(
                        {
                            "system": system,
                            "system_label": SYSTEM_CONFIGS[system]["label"],
                            "comparison": f"{reference}_vs_{baseline}",
                            "metric": metric,
                            "direction": direction,
                            "n_pairs": len(common),
                            "tvq_mean": float(np.mean(a)),
                            "baseline_mean": float(np.mean(b)),
                            "mean_improvement": float(np.mean(improvement)),
                            "median_improvement": float(np.median(improvement)),
                            "paired_t_p": p_t,
                            "wilcoxon_p": p_w,
                        }
                    )
    return pd.DataFrame(rows)


def choose_equation_examples(eq: pd.DataFrame, max_per_system: int) -> pd.DataFrame:
    rows = []
    for system in sorted(eq["system"].unique()):
        sys_eq = eq[eq["system"] == system].copy()
        desired = ["tvq_full", "fisher", "random"]
        for method in desired[:max_per_system]:
            subset = sys_eq[sys_eq["method"] == method].copy()
            if subset.empty:
                continue
            subset["rank_key"] = np.where(
                subset["final_support_exact"].astype(bool),
                subset["final_coeff_error"].astype(float),
                subset["final_coeff_error"].astype(float) + 1000.0,
            )
            chosen = subset.sort_values(["rank_key", "final_rollout_nrmse"]).iloc[0]
            rows.append(chosen.drop(labels=["rank_key"]).to_dict())
    return pd.DataFrame(rows)


def fmt_float(x: Any, ndigits: int = 4) -> str:
    try:
        if not np.isfinite(float(x)):
            return "n/a"
        return f"{float(x):.{ndigits}g}"
    except Exception:
        return str(x)


def markdown_table(df: pd.DataFrame, cols: list[str]) -> str:
    out = []
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in df.iterrows():
        values = []
        for col in cols:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                value = fmt_float(value)
            values.append(str(value).replace("\n", "<br>"))
        out.append("| " + " | ".join(values) + " |")
    return "\n".join(out)


def write_markdown_report(
    final_summary: pd.DataFrame,
    efficiency_summary: pd.DataFrame,
    paired: pd.DataFrame,
    chosen_eq: pd.DataFrame,
    output: Path,
) -> None:
    lines = [
        "# TVQ+ Validation Study",
        "",
        "This report was generated by `run_tvq_validation_study.py`.",
        "",
        "## Final Ablation Summary",
        "",
        markdown_table(
            final_summary[
                [
                    "system_label",
                    "method_label",
                    "n_seeds",
                    "median_nrmse",
                    "support_rate",
                    "mean_f1",
                    "coeff_error",
                    "mean_terms",
                ]
            ],
            [
                "system_label",
                "method_label",
                "n_seeds",
                "median_nrmse",
                "support_rate",
                "mean_f1",
                "coeff_error",
                "mean_terms",
            ],
        ),
        "",
        "## Query-Efficiency Summary",
        "",
        markdown_table(
            efficiency_summary[
                [
                    "system_label",
                    "method_label",
                    "n_seeds",
                    "median_first_support_t",
                    "median_auc_nrmse",
                    "median_auc_support",
                    "mean_coeff_error",
                ]
            ],
            [
                "system_label",
                "method_label",
                "n_seeds",
                "median_first_support_t",
                "median_auc_nrmse",
                "median_auc_support",
                "mean_coeff_error",
            ],
        ),
        "",
        "## Paired Tests",
        "",
        (
            markdown_table(
                paired[
                    [
                        "system_label",
                        "comparison",
                        "metric",
                        "n_pairs",
                        "mean_improvement",
                        "paired_t_p",
                        "wilcoxon_p",
                    ]
                ],
                [
                    "system_label",
                    "comparison",
                    "metric",
                    "n_pairs",
                    "mean_improvement",
                    "paired_t_p",
                    "wilcoxon_p",
                ],
            )
            if not paired.empty
            else "No paired baseline comparisons were available in this run."
        ),
        "",
        "## Selected Equation Examples",
        "",
    ]
    for _, row in chosen_eq.iterrows():
        lines.extend(
            [
                f"### {row['system_label']} / {row['method_label']} / seed {row['seed']}",
                "",
                f"- final support exact: {row['final_support_exact']}",
                f"- final NRMSE: {fmt_float(row['final_rollout_nrmse'])}",
                f"- coefficient error: {fmt_float(row['final_coeff_error'])}",
                "",
                "```text",
                str(row["equation"]),
                "```",
                "",
            ]
        )
    (output / "summary_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    method_by_name = {m.name: m for m in METHODS}
    methods = [method_by_name[name] for name in args.methods]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "systems": {k: SYSTEM_CONFIGS[k] for k in args.systems},
                "methods": [asdict(m) for m in methods],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    raw, eq = run_matrix(args, methods)
    summarize_runs(raw, eq, output)
    print(f"Saved validation study to {output}")


if __name__ == "__main__":
    main()
