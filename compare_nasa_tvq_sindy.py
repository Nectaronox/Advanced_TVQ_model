"""
Multi-seed comparison for NASA C-MAPSS TVQ + SINDy policies.

Example:
    .\\.venv\\Scripts\\python.exe compare_nasa_tvq_sindy.py --seeds 5 --rounds 6
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare NASA TVQ-SINDy query policies.")
    parser.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["tvq_sindy_rul", "tvq_sindy", "random", "fisher", "disagreement"],
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output", default="nasa_compare_fd001")
    parser.add_argument("--data-root", default="NASA_data")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--initial-windows", type=int, default=32)
    parser.add_argument("--query-size", type=int, default=32)
    parser.add_argument("--score-pool-size", type=int, default=1500)
    parser.add_argument("--max-candidate-windows", type=int, default=5000)
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--latent-dim", type=int, default=3)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--sindy-threshold", type=float, default=0.06)
    parser.add_argument("--sindy-ridge", type=float, default=1e-4)
    parser.add_argument("--rul-ridge", type=float, default=5.0)
    parser.add_argument("--sigma", type=float, default=0.10)
    parser.add_argument("--max-rul", type=float, default=125.0)
    parser.add_argument("--reuse", action="store_true", help="Reuse existing run folders when summary.json exists.")
    return parser.parse_args()


def run_command(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def load_results(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    history_rows = []
    for path in sorted(root.glob("*_s*/summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        outdir = path.parent
        policy, seed = outdir.name.rsplit("_s", 1)
        summary_rows.append(
            {
                "policy": policy,
                "seed": int(seed),
                "rmse": data["final_rmse"],
                "mae": data["final_mae"],
                "nasa_score": data["final_nasa_score"],
                "verified": data["final_verified_windows"],
                "output": str(outdir),
            }
        )
        hist = pd.read_csv(outdir / "history.csv")
        hist["policy"] = policy
        hist["seed"] = int(seed)
        history_rows.append(hist)
    summary = pd.DataFrame(summary_rows)
    history = pd.concat(history_rows, ignore_index=True) if history_rows else pd.DataFrame()
    return summary, history


def write_aggregates(root: Path, summary: pd.DataFrame, history: pd.DataFrame) -> None:
    summary.to_csv(root / "comparison_raw.csv", index=False)
    agg = (
        summary.groupby("policy")
        .agg(
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            mean_nasa_score=("nasa_score", "mean"),
            std_nasa_score=("nasa_score", "std"),
            n=("seed", "count"),
        )
        .reset_index()
        .sort_values("mean_rmse")
    )
    agg.to_csv(root / "comparison_summary.csv", index=False)
    if not history.empty:
        history.to_csv(root / "comparison_history_raw.csv", index=False)
        hist_agg = (
            history.groupby(["policy", "round"])
            .agg(
                mean_rmse=("rmse", "mean"),
                std_rmse=("rmse", "std"),
                mean_mae=("mae", "mean"),
                mean_nasa_score=("nasa_score", "mean"),
            )
            .reset_index()
        )
        hist_agg.to_csv(root / "comparison_history_summary.csv", index=False)
        plot_history(root, hist_agg)
    plot_bars(root, agg)
    print("\nComparison summary")
    print(agg.round(3).to_string(index=False))


def plot_bars(root: Path, agg: pd.DataFrame) -> None:
    if agg.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(agg["policy"], agg["mean_rmse"], yerr=agg["std_rmse"].fillna(0), capsize=4)
    ax.set_ylabel("Final RMSE")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "comparison_final_rmse.png", dpi=180)
    plt.close(fig)


def plot_history(root: Path, hist_agg: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for policy, group in hist_agg.groupby("policy"):
        ax.plot(group["round"], group["mean_rmse"], marker="o", label=policy)
    ax.set_xlabel("Active round")
    ax.set_ylabel("Mean RMSE")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "comparison_rmse_by_round.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    for policy in args.policies:
        for seed in range(args.seeds):
            out = root / f"{policy}_s{seed}"
            if args.reuse and (out / "summary.json").exists():
                continue
            cmd = [
                py,
                "train_nasa_tvq_sindy.py",
                "--data-root",
                args.data_root,
                "--subset",
                args.subset,
                "--policy",
                policy,
                "--rounds",
                str(args.rounds),
                "--initial-windows",
                str(args.initial_windows),
                "--query-size",
                str(args.query_size),
                "--score-pool-size",
                str(args.score_pool_size),
                "--max-candidate-windows",
                str(args.max_candidate_windows),
                "--window-size",
                str(args.window_size),
                "--stride",
                str(args.stride),
                "--latent-dim",
                str(args.latent_dim),
                "--degree",
                str(args.degree),
                "--sindy-threshold",
                str(args.sindy_threshold),
                "--sindy-ridge",
                str(args.sindy_ridge),
                "--rul-ridge",
                str(args.rul_ridge),
                "--sigma",
                str(args.sigma),
                "--max-rul",
                str(args.max_rul),
                "--seed",
                str(seed),
                "--output",
                str(out),
            ]
            run_command(cmd)
    summary, history = load_results(root)
    write_aggregates(root, summary, history)


if __name__ == "__main__":
    main()
