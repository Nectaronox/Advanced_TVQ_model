"""
experiment_runner.py — Full experiment pipeline for Active-SINDy-TVQ.

Runs: Systems × Policies × Seeds × Noise levels
Outputs: per-run logs, aggregated statistics, recovered equations
"""
from __future__ import annotations
import os, json, time
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
import numpy as np
import pandas as pd

from systems import get_system, DynamicalSystem
from integrator import oracle_query
from sindy_engine import stlsq, fit_ensemble_sindy
from acquisition import select_query, TVQConfig, POLICIES
from metrics import compute_all_metrics, query_to_recovery


@dataclass
class RunConfig:
    """Configuration for a single experiment run."""
    system_name: str = "duffing"
    policy: str = "tvq_plus"
    seed: int = 0
    budget: int = 6           # max oracle queries
    noise_std: float = 0.01
    n_candidates: int = 48    # candidate pool size
    threshold: float = 0.07   # STLSQ threshold
    use_sig: bool = False     # SIG is expensive; off by default for speed


def run_single(cfg: RunConfig) -> List[Dict]:
    """
    Run one experiment: system + policy + seed.
    Returns a list of dicts (one per query step).
    """
    rng = np.random.default_rng(cfg.seed)
    system = get_system(cfg.system_name)
    # --- Initial data (low-amplitude seed trajectories) ---
    data = None
    for q0 in system.initial_queries():
        X, Xdot = oracle_query(system, q0, noise_std=cfg.noise_std, rng=rng)
        if data is None:
            data = (X, Xdot)
        else:
            data = (np.vstack([data[0], X]), np.vstack([data[1], Xdot]))

    # --- Candidate pool ---
    candidates = system.candidate_pool(rng, n=cfg.n_candidates)

    # --- TVQ config ---
    tvq_cfg = TVQConfig(
        threshold=cfg.threshold,
        sigma=cfg.noise_std if cfg.noise_std > 0 else 0.01,
        use_sig=cfg.use_sig,
        n_ensemble=20,
    )

    # --- Main loop ---
    history = []
    for t in range(cfg.budget + 1):
        Theta = system.library(data[0])
        Xi = stlsq(Theta, data[1], threshold=cfg.threshold)
        m = compute_all_metrics(Xi, system)

        row = {
            "system": cfg.system_name,
            "policy": cfg.policy,
            "seed": cfg.seed,
            "noise": cfg.noise_std,
            "t": t,
            **m,
            "qx": np.nan,
            "qv": np.nan,
            "q_norm": np.nan,
            "q_dim": system.state_dim,
        }
        for i in range(system.state_dim):
            row[f"q{i}"] = np.nan
        history.append(row)

        if t == cfg.budget or len(candidates) == 0:
            break

        # Select query
        t0 = time.time()
        idx, scores = select_query(
            cfg.policy, system, data, candidates, rng, config=tvq_cfg,
        )
        elapsed = time.time() - t0
        q = candidates.pop(idx)

        q_arr = np.asarray(q, dtype=float)
        row["qx"] = float(q_arr[0])
        if len(q_arr) > 1:
            row["qv"] = float(q_arr[1])
        row["q_norm"] = float(np.linalg.norm(q_arr))
        for i, value in enumerate(q_arr):
            row[f"q{i}"] = float(value)
        row["select_time"] = elapsed

        # Query oracle
        X_new, Xdot_new = oracle_query(
            system, q, noise_std=cfg.noise_std, rng=rng,
        )
        data = (np.vstack([data[0], X_new]), np.vstack([data[1], Xdot_new]))

    return history


def run_experiment_matrix(
    systems: List[str] = None,
    policies: List[str] = None,
    seeds: int = 20,
    noise_levels: List[float] = None,
    budget: int = 6,
    output_dir: str = "results",
) -> pd.DataFrame:
    """
    Run the full experiment matrix and return aggregated results.
    """
    if systems is None:
        systems = ["duffing", "lotka", "lorenz"]
    if policies is None:
        policies = ["random", "fisher", "tvq_plus"]
    if noise_levels is None:
        noise_levels = [0.01]

    os.makedirs(output_dir, exist_ok=True)
    all_rows = []
    total = len(systems) * len(policies) * seeds * len(noise_levels)
    count = 0

    for sys_name in systems:
        for policy in policies:
            for noise in noise_levels:
                for seed in range(seeds):
                    count += 1
                    cfg = RunConfig(
                        system_name=sys_name,
                        policy=policy,
                        seed=seed,
                        budget=budget,
                        noise_std=noise,
                        use_sig=(policy == "support_entropy"),
                    )
                    try:
                        hist = run_single(cfg)
                        all_rows.extend(hist)
                    except Exception as e:
                        print(f"  [FAIL] {sys_name}/{policy}/s{seed}: {e}")

                    if count % 20 == 0:
                        print(f"  Progress: {count}/{total}")

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(output_dir, "raw_results.csv"), index=False)

    # Aggregate
    if len(df) > 0:
        agg = (
            df.groupby(["system", "policy", "noise", "t"])
            .agg(
                mean_nrmse=("rollout_nrmse", "mean"),
                median_nrmse=("rollout_nrmse", "median"),
                std_nrmse=("rollout_nrmse", "std"),
                support_rate=("support_exact", "mean"),
                mean_f1=("support_f1", "mean"),
                mean_coeff_err=("coeff_error", "mean"),
                mean_n_terms=("n_active_terms", "mean"),
            )
            .reset_index()
        )
        agg.to_csv(os.path.join(output_dir, "aggregated_results.csv"), index=False)
        print(f"\nResults saved to {output_dir}/")
        print(agg.to_string(index=False))

    return df


def run_noise_ablation(
    systems: List[str] = None,
    policies: List[str] = None,
    seeds: int = 15,
    noise_levels: List[float] = None,
    budget: int = 6,
    output_dir: str = "results",
) -> pd.DataFrame:
    """Run noise ablation study."""
    if noise_levels is None:
        noise_levels = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
    return run_experiment_matrix(
        systems=systems,
        policies=policies,
        seeds=seeds,
        noise_levels=noise_levels,
        budget=budget,
        output_dir=output_dir,
    )
