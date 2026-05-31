"""
Compare old-style direct inference with the verifier-grounded TVQ pipeline.

Old version:
    Fit or ask a model from the initial low-amplitude data only.

New version:
    Start from the same data, let TVQ+ choose verified follow-up questions,
    then fit the governing equation from the augmented data.

The script also writes prompt/data packs that can be given to a local LLM.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acquisition import TVQConfig, select_query
from integrator import oracle_query
from metrics import compute_all_metrics
from sindy_engine import stlsq
from systems import get_system


def override_integration_params(system, T: float | None, dt: float | None) -> None:
    """Override a system instance's default integration params for one run."""
    if T is None and dt is None:
        return
    base = system.default_integration_params()
    if T is not None:
        base["T"] = float(T)
    if dt is not None:
        base["dt"] = float(dt)

    def default_integration_params() -> dict[str, float]:
        return dict(base)

    system.default_integration_params = default_integration_params


def state_names(system) -> list[str]:
    names = list(system.feature_names[1 : 1 + system.state_dim])
    if len(names) != system.state_dim or len(set(names)) != len(names):
        return [f"s{i}" for i in range(system.state_dim)]
    return [str(name).replace(" ", "_") for name in names]


def derivative_names(names: list[str]) -> list[str]:
    return [f"d{name}_dt" for name in names]


def output_equation_names(names: list[str]) -> list[str]:
    return [f"d{name}/dt" for name in names]


def append_data(
    data: tuple[np.ndarray, np.ndarray] | None,
    X: np.ndarray,
    Xdot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if data is None:
        return X, Xdot
    return np.vstack([data[0], X]), np.vstack([data[1], Xdot])


def observation_frame(
    system,
    X: np.ndarray,
    Xdot: np.ndarray,
    trajectory_id: str,
    query: tuple[float, ...],
) -> pd.DataFrame:
    names = state_names(system)
    derivs = derivative_names(names)
    params = system.default_integration_params()
    t = np.arange(len(X), dtype=float) * float(params["dt"])
    rows: dict[str, Any] = {
        "trajectory_id": trajectory_id,
        "t": t,
    }
    for i, name in enumerate(names):
        rows[name] = X[:, i]
    for i, name in enumerate(derivs):
        rows[name] = Xdot[:, i]
    for i, value in enumerate(query):
        rows[f"q{i}"] = float(value)
    return pd.DataFrame(rows)


def collect_initial_data(system, rng, noise_std: float):
    data = None
    frames = []
    for i, q0 in enumerate(system.initial_queries()):
        X, Xdot = oracle_query(system, q0, noise_std=noise_std, rng=rng)
        data = append_data(data, X, Xdot)
        frames.append(observation_frame(system, X, Xdot, f"initial_{i}", q0))
    return data, pd.concat(frames, ignore_index=True)


def fit_and_score(
    system,
    data,
    threshold: float,
    metric_T: float | None = None,
    metric_dt: float | None = None,
):
    Xi = stlsq(system.library(data[0]), data[1], threshold=threshold)
    params = system.default_integration_params()
    T_pred = metric_T if metric_T is not None else 3.5
    dt_pred = metric_dt if metric_dt is not None else params["dt"]
    return Xi, compute_all_metrics(Xi, system, T_pred=T_pred, dt=dt_pred)


def coefficients_to_text(system, Xi: np.ndarray, tol: float = 0.10) -> str:
    out_names = output_equation_names(state_names(system))
    lines = []
    for j, out_name in enumerate(out_names):
        terms = []
        for feature, coef in zip(system.feature_names, Xi[:, j]):
            if abs(float(coef)) >= tol:
                terms.append(f"{float(coef):+.4f}*{feature}")
        rhs = " ".join(terms).replace("+", "+ ").replace("-", "- ")
        lines.append(f"{out_name} = {rhs if rhs else '0'}")
    return "\n".join(lines)


def coefficient_json_template(system, seed: int) -> dict[str, Any]:
    return {
        "challenge": f"old_new_seed_{seed}",
        "feature_names": list(system.feature_names),
        "state_derivatives": output_equation_names(state_names(system)),
        "coefficient_matrix_shape": [
            len(system.feature_names),
            system.state_dim,
        ],
        "coefficients": [
            [0.0 for _ in range(system.state_dim)]
            for _ in system.feature_names
        ],
        "notes": "Rows follow feature_names; columns follow state_derivatives.",
    }


def make_prompt(
    *,
    title: str,
    system,
    observations: pd.DataFrame,
    seed: int,
    query_log: pd.DataFrame | None,
    budget: int,
) -> str:
    csv_text = observations.to_csv(
        index=False, float_format="%.6g", lineterminator="\n"
    )
    query_text = ""
    if query_log is not None and len(query_log) > 0:
        query_text = (
            "\nSelected verified questions used by the pipeline:\n\n"
            "```csv\n"
            + query_log.to_csv(index=False, float_format="%.6g", lineterminator="\n")
            + "```\n"
        )
    template = json.dumps(
        coefficient_json_template(system, seed),
        ensure_ascii=False,
        indent=2,
    )
    return f"""# {title}

You are given verified observations from an unknown autonomous dynamical
system. Infer the sparse governing equations.

Rules:
- Use only the data in this prompt.
- The candidate library is: {list(system.feature_names)}
- The coefficient matrix rows must follow the library order above.
- The coefficient matrix columns must follow:
  {output_equation_names(state_names(system))}
- Prefer a sparse equation if several explanations fit the data similarly.
- Return JSON only, using the schema below.
- Do not include prose outside the JSON.

Experiment metadata:
- challenge_seed: {seed}
- observation_count: {len(observations)}
- active_follow_up_budget: {budget}

{query_text}
Observations:

```csv
{csv_text}```

Required JSON schema:

```json
{template}
```
"""


def write_prompt_pack(
    output_dir: Path,
    system,
    seed: int,
    initial_obs: pd.DataFrame,
    augmented_obs: pd.DataFrame,
    query_log: pd.DataFrame,
    candidate_pool: pd.DataFrame,
    budget: int,
) -> None:
    initial_csv = output_dir / f"old_version_initial_data_seed{seed}.csv"
    augmented_csv = output_dir / f"new_version_pipeline_data_seed{seed}.csv"
    candidates_csv = output_dir / f"candidate_questions_seed{seed}.csv"
    initial_prompt = output_dir / f"old_version_prompt_seed{seed}.md"
    new_prompt = output_dir / f"new_version_prompt_seed{seed}.md"
    guess_template = output_dir / f"ai_guess_template_seed{seed}.json"

    initial_obs.to_csv(initial_csv, index=False)
    augmented_obs.to_csv(augmented_csv, index=False)
    candidate_pool.to_csv(candidates_csv, index=False)
    initial_prompt.write_text(
        make_prompt(
            title="Old Version Challenge: direct inference from initial data",
            system=system,
            observations=initial_obs,
            seed=seed,
            query_log=None,
            budget=0,
        ),
        encoding="utf-8",
    )
    new_prompt.write_text(
        make_prompt(
            title="New Version Challenge: inference after TVQ verified questions",
            system=system,
            observations=augmented_obs,
            seed=seed,
            query_log=query_log,
            budget=budget,
        ),
        encoding="utf-8",
    )
    guess_template.write_text(
        json.dumps(coefficient_json_template(system, seed), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_seed(
    *,
    system_name: str,
    seed: int,
    budget: int,
    noise_std: float,
    n_candidates: int,
    threshold: float,
    use_sig: bool,
    sim_T: float | None,
    sim_dt: float | None,
    metric_T: float | None,
    metric_dt: float | None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    system = get_system(system_name)
    override_integration_params(system, sim_T, sim_dt)
    initial_data, initial_obs = collect_initial_data(system, rng, noise_std)

    old_Xi, old_metrics = fit_and_score(
        system, initial_data, threshold, metric_T=metric_T, metric_dt=metric_dt
    )
    rows = [
        {
            "seed": seed,
            "version": "old_naive_data_only",
            "policy": "none",
            "t": 0,
            "oracle_queries": 0,
            **old_metrics,
            "q_norm": np.nan,
        }
    ]

    data = (initial_data[0].copy(), initial_data[1].copy())
    candidates = system.candidate_pool(rng, n=n_candidates)
    candidate_pool = pd.DataFrame(
        [
            {
                "candidate_index": i,
                "q_norm": float(np.linalg.norm(np.asarray(q, dtype=float))),
                **{f"q{j}": float(value) for j, value in enumerate(q)},
            }
            for i, q in enumerate(candidates)
        ]
    )
    tvq_cfg = TVQConfig(
        threshold=threshold,
        sigma=noise_std if noise_std > 0 else 0.01,
        use_sig=use_sig,
        n_ensemble=20,
    )

    query_rows = []
    augmented_frames = [initial_obs]
    final_new_Xi = None

    for t in range(budget + 1):
        Xi, metrics = fit_and_score(
            system, data, threshold, metric_T=metric_T, metric_dt=metric_dt
        )
        final_new_Xi = Xi
        row = {
            "seed": seed,
            "version": "new_tvq_pipeline",
            "policy": "tvq_plus",
            "t": t,
            "oracle_queries": t,
            **metrics,
            "q_norm": np.nan,
        }
        rows.append(row)

        if t == budget or len(candidates) == 0:
            break

        idx, scores = select_query(
            "tvq_plus", system, data, candidates, rng, config=tvq_cfg
        )
        q = candidates.pop(idx)
        q_arr = np.asarray(q, dtype=float)
        q_cols = [f"q{i}" for i in range(system.state_dim)]
        candidate_values = candidate_pool[q_cols].to_numpy(dtype=float)
        same_q = np.isclose(candidate_values, q_arr[None, :]).all(axis=1)
        if np.any(same_q):
            original_candidate_index = int(
                candidate_pool.loc[same_q, "candidate_index"].iloc[0]
            )
        else:
            original_candidate_index = idx
        query_row = {
            "seed": seed,
            "t": t + 1,
            "selected_index_in_remaining_pool": idx,
            "candidate_index": original_candidate_index,
            "q_norm": float(np.linalg.norm(q_arr)),
        }
        for i, value in enumerate(q_arr):
            query_row[f"q{i}"] = float(value)
        if scores is not None:
            query_row["tvq_plus_score"] = float(scores.tvq_plus[idx])
            query_row["epig_norm"] = float(scores.epig[idx])
            query_row["fisher_norm"] = float(scores.fisher_gain[idx])
            query_row["mdl_norm"] = float(scores.mdl_gain[idx])
            query_row["cost_norm"] = float(scores.cost[idx])
            query_row["risk_norm"] = float(scores.verifier_risk[idx])
        query_rows.append(query_row)

        X_new, Xdot_new = oracle_query(system, q, noise_std=noise_std, rng=rng)
        augmented_frames.append(
            observation_frame(system, X_new, Xdot_new, f"tvq_query_{t + 1}", q)
        )
        data = append_data(data, X_new, Xdot_new)

    return {
        "rows": rows,
        "query_rows": query_rows,
        "initial_obs": initial_obs,
        "augmented_obs": pd.concat(augmented_frames, ignore_index=True),
        "candidate_pool": candidate_pool,
        "old_Xi": old_Xi,
        "new_Xi": final_new_Xi,
    }


def summarize(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    def ci95(series: pd.Series) -> float:
        n = int(series.count())
        if n <= 1:
            return 0.0
        return float(1.96 * series.std(ddof=1) / np.sqrt(n))

    summary = (
        raw.groupby(["version", "policy", "t", "oracle_queries"])
        .agg(
            n_runs=("seed", "nunique"),
            mean_nrmse=("rollout_nrmse", "mean"),
            median_nrmse=("rollout_nrmse", "median"),
            ci95_nrmse=("rollout_nrmse", ci95),
            support_rate=("support_exact", "mean"),
            ci95_support=("support_exact", ci95),
            mean_support_f1=("support_f1", "mean"),
            mean_coeff_error=("coeff_error", "mean"),
            ci95_coeff_error=("coeff_error", ci95),
            mean_terms=("n_active_terms", "mean"),
        )
        .reset_index()
        .sort_values(["version", "t"])
    )
    old = raw[raw["version"] == "old_naive_data_only"]
    new = raw[
        (raw["version"] == "new_tvq_pipeline")
        & (raw["t"] == raw["t"].max())
    ]
    final = (
        pd.concat([old, new], ignore_index=True)
        .groupby(["version", "policy", "oracle_queries"])
        .agg(
            n_runs=("seed", "nunique"),
            mean_nrmse=("rollout_nrmse", "mean"),
            median_nrmse=("rollout_nrmse", "median"),
            ci95_nrmse=("rollout_nrmse", ci95),
            support_rate=("support_exact", "mean"),
            ci95_support=("support_exact", ci95),
            mean_coeff_error=("coeff_error", "mean"),
            ci95_coeff_error=("coeff_error", ci95),
            mean_support_f1=("support_f1", "mean"),
        )
        .reset_index()
    )
    return summary, final


def write_plot(summary: pd.DataFrame, output_dir: Path) -> None:
    new = summary[summary["version"] == "new_tvq_pipeline"]
    old = summary[summary["version"] == "old_naive_data_only"]
    old_nrmse = float(old["median_nrmse"].iloc[0])
    old_support = float(old["support_rate"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(new["t"], new["median_nrmse"], marker="o", label="new: TVQ pipeline")
    axes[0].axhline(old_nrmse, color="tab:red", linestyle="--", label="old: data only")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Verified follow-up questions")
    axes[0].set_ylabel("Median target rollout NRMSE")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(new["t"], new["support_rate"], marker="o", label="new: TVQ pipeline")
    axes[1].axhline(old_support, color="tab:red", linestyle="--", label="old: data only")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_xlabel("Verified follow-up questions")
    axes[1].set_ylabel("Exact support recovery rate")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "old_vs_new_comparison.png", dpi=180)
    plt.close(fig)


def frame_to_markdown(df: pd.DataFrame) -> str:
    """Small dependency-free markdown table writer."""
    if df.empty:
        return "_No rows._"
    string_df = df.astype(str)
    headers = list(string_df.columns)
    rows = string_df.values.tolist()
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]

    def render_row(values: list[str]) -> str:
        cells = [str(value).ljust(widths[i]) for i, value in enumerate(values)]
        return "| " + " | ".join(cells) + " |"

    sep = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([render_row(headers), sep, *[render_row(row) for row in rows]])


def write_report(
    output_dir: Path,
    system,
    summary: pd.DataFrame,
    final: pd.DataFrame,
    prompt_seed: int,
    old_Xi: np.ndarray,
    new_Xi: np.ndarray,
) -> None:
    final_md = final.copy()
    for col in [
        "mean_nrmse",
        "median_nrmse",
        "ci95_nrmse",
        "support_rate",
        "ci95_support",
        "mean_coeff_error",
        "ci95_coeff_error",
        "mean_support_f1",
    ]:
        final_md[col] = final_md[col].map(lambda x: f"{x:.4g}")
    summary_md = summary.copy()
    for col in [
        "mean_nrmse",
        "median_nrmse",
        "ci95_nrmse",
        "support_rate",
        "ci95_support",
        "mean_support_f1",
        "mean_coeff_error",
        "ci95_coeff_error",
        "mean_terms",
    ]:
        summary_md[col] = summary_md[col].map(lambda x: f"{x:.4g}")

    text = f"""# Old vs New Experiment Report

## Design

- old version: initial verified data only, then direct sparse-law inference.
- new version: same initial data, then TVQ+ chooses follow-up questions that are
  answered by the oracle/verifier before sparse-law inference.
- system: {system.name}
- local-model challenge seed: {prompt_seed}

## Final comparison

{frame_to_markdown(final_md)}

## Query curve

{frame_to_markdown(summary_md)}

## Example equations for seed {prompt_seed}

Old data-only automated proxy:

```text
{coefficients_to_text(system, old_Xi)}
```

New TVQ pipeline automated proxy:

```text
{coefficients_to_text(system, new_Xi)}
```

Use `old_version_prompt_seed{prompt_seed}.md` before reading this report if you
want a blind local-model run.
"""
    (output_dir / "comparison_report.md").write_text(text, encoding="utf-8")


def score_guess(args: argparse.Namespace) -> None:
    system = get_system(args.system)
    with open(args.score_guess, "r", encoding="utf-8") as f:
        payload = json.load(f)
    Xi = np.asarray(payload["coefficients"], dtype=float)
    if Xi.shape != system.true_Xi.shape:
        raise ValueError(
            f"Expected coefficients with shape {system.true_Xi.shape}, got {Xi.shape}"
        )
    metrics = compute_all_metrics(Xi, system)
    out = pd.DataFrame([{**metrics, "guess_path": args.score_guess}])
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_dir / "ai_guess_score.csv", index=False)
    print(out.round(6).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare direct data-only inference with the TVQ pipeline."
    )
    parser.add_argument("--system", default="duffing")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--noise", type=float, default=0.012)
    parser.add_argument("--n-candidates", type=int, default=48)
    parser.add_argument("--threshold", type=float, default=0.07)
    parser.add_argument("--sim-T", type=float, default=None)
    parser.add_argument("--sim-dt", type=float, default=None)
    parser.add_argument("--metric-T", type=float, default=None)
    parser.add_argument("--metric-dt", type=float, default=None)
    parser.add_argument("--prompt-seed", type=int, default=0)
    parser.add_argument("--output", default="old_new_results")
    parser.add_argument("--use-sig", action="store_true")
    parser.add_argument(
        "--score-guess",
        default=None,
        help="Optional JSON coefficient guess to score against the hidden truth.",
    )
    args = parser.parse_args()

    if args.score_guess:
        score_guess(args)
        return

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    all_query_rows = []
    prompt_payload = None
    prompt_seed_mod = args.prompt_seed % max(args.seeds, 1)

    for seed in range(args.seeds):
        result = run_seed(
            system_name=args.system,
            seed=seed,
            budget=args.budget,
            noise_std=args.noise,
            n_candidates=args.n_candidates,
            threshold=args.threshold,
            use_sig=args.use_sig,
            sim_T=args.sim_T,
            sim_dt=args.sim_dt,
            metric_T=args.metric_T,
            metric_dt=args.metric_dt,
        )
        all_rows.extend(result["rows"])
        all_query_rows.extend(result["query_rows"])
        if seed == prompt_seed_mod:
            prompt_payload = result

    raw = pd.DataFrame(all_rows)
    queries = pd.DataFrame(all_query_rows)
    summary, final = summarize(raw)

    raw.to_csv(output_dir / "comparison_raw.csv", index=False)
    queries.to_csv(output_dir / "new_version_query_log.csv", index=False)
    summary.to_csv(output_dir / "comparison_summary.csv", index=False)
    final.to_csv(output_dir / "final_comparison.csv", index=False)
    write_plot(summary, output_dir)

    system = get_system(args.system)
    if prompt_payload is not None:
        seed_queries = queries[queries["seed"] == prompt_seed_mod].copy()
        write_prompt_pack(
            output_dir,
            system,
            prompt_seed_mod,
            prompt_payload["initial_obs"],
            prompt_payload["augmented_obs"],
            seed_queries,
            prompt_payload["candidate_pool"],
            args.budget,
        )
        write_report(
            output_dir,
            system,
            summary,
            final,
            prompt_seed_mod,
            prompt_payload["old_Xi"],
            prompt_payload["new_Xi"],
        )

    print(final.round(4).to_string(index=False))
    print(f"\nFiles written to {output_dir}")


if __name__ == "__main__":
    main()
