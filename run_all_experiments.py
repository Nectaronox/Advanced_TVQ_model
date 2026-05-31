"""
run_all_experiments.py — Single entry point for all Active-SINDy-TVQ experiments.

Usage:
    python run_all_experiments.py                          # Quick run (3 sys, 3 policies, 12 seeds)
    python run_all_experiments.py --full                   # Full run (3 sys, 5 policies, 30 seeds)
    python run_all_experiments.py --noise-ablation         # Noise ablation study
    python run_all_experiments.py --quick                  # Minimal test run (2 seeds)
"""
from __future__ import annotations
import argparse, os, sys, time

import numpy as np
import pandas as pd

from experiment_runner import run_experiment_matrix, run_noise_ablation
from visualization import generate_all_figures
from validate_claims import run_all_validations


def main():
    parser = argparse.ArgumentParser(description="Active-SINDy-TVQ Experiments")
    parser.add_argument("--full", action="store_true", help="Full experiment run")
    parser.add_argument("--noise-ablation", action="store_true", help="Noise ablation")
    parser.add_argument("--quick", action="store_true", help="Quick test (2 seeds)")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--seeds", type=int, default=None, help="Number of seeds")
    parser.add_argument("--systems", nargs="+", default=None)
    parser.add_argument("--policies", nargs="+", default=None)
    parser.add_argument("--budget", type=int, default=6, help="Query budget")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    systems = args.systems or ["duffing", "lotka", "lorenz"]
    budget = args.budget

    if args.quick:
        seeds = 2
        policies = ["random", "fisher", "tvq_plus"]
    elif args.full:
        seeds = args.seeds or 30
        policies = args.policies or [
            "random", "fisher", "max_variance",
            "max_disagreement", "tvq_plus",
        ]
    else:
        seeds = args.seeds or 12
        policies = args.policies or ["random", "fisher", "tvq_plus"]

    t0 = time.time()

    # ── Main experiments ──
    print(f"{'='*60}")
    print(f"Active-SINDy-TVQ Experiments")
    print(f"Systems:  {systems}")
    print(f"Policies: {policies}")
    print(f"Seeds:    {seeds}")
    print(f"Budget:   {budget}")
    print(f"{'='*60}\n")

    df = run_experiment_matrix(
        systems=systems,
        policies=policies,
        seeds=seeds,
        budget=budget,
        output_dir=args.output,
    )

    # ── Noise ablation (if requested) ──
    if args.noise_ablation:
        print(f"\n{'='*60}")
        print("Running noise ablation...")
        print(f"{'='*60}\n")
        df_noise = run_noise_ablation(
            systems=systems,
            policies=policies,
            seeds=max(seeds // 2, 2),
            budget=budget,
            output_dir=args.output,
        )
        df = pd.concat([df, df_noise], ignore_index=True)
        df.to_csv(os.path.join(args.output, "raw_results.csv"), index=False)

    # ── Generate figures ──
    if len(df) > 0:
        print(f"\n{'='*60}")
        print("Generating publication figures...")
        print(f"{'='*60}\n")
        generate_all_figures(df, args.output)

    # ── Statistical validation ──
    print(f"\n{'='*60}")
    print("Running statistical validation...")
    print(f"{'='*60}\n")
    run_all_validations(os.path.join(args.output, "raw_results.csv"))

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"All done in {elapsed:.1f}s. Results in: {args.output}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
