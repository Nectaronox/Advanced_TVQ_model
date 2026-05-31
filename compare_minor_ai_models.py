"""
Run TVQ active learning, random active learning, and a supervised CNN baseline.

The script writes one comparison table and plot under --output. It calls the
three training scripts with matched dataset and label-budget settings.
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
    parser = argparse.ArgumentParser(description="Compare TVQ, random, and CNN baselines.")
    parser.add_argument("--dataset", default="mnist")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", default="minor_ai_comparison")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--initial-per-class", type=int, default=10)
    parser.add_argument("--query-size", type=int, default=128)
    parser.add_argument("--score-pool-size", type=int, default=4096)
    parser.add_argument("--mc-passes", type=int, default=8)
    parser.add_argument("--epochs-per-round", type=int, default=10)
    parser.add_argument("--cnn-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--skip-tvq", action="store_true")
    parser.add_argument("--skip-random", action="store_true")
    parser.add_argument("--skip-cnn-full", action="store_true")
    parser.add_argument(
        "--cnn-same-label-budget",
        action="store_true",
        help="Also train a supervised CNN on the same final active-label count.",
    )
    return parser.parse_args()


def run_command(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def maybe_flag(flag: str, enabled: bool) -> list[str]:
    return [flag] if enabled else []


def load_summary(path: Path, model_name: str) -> dict:
    summary_path = path / "summary.json"
    if not summary_path.exists():
        return {
            "model": model_name,
            "best_test_acc": float("nan"),
            "final_test_acc": float("nan"),
            "final_labeled_count": float("nan"),
            "label_count": float("nan"),
            "output": str(path),
        }
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "model": model_name,
        "best_test_acc": data.get("best_test_acc", float("nan")),
        "final_test_acc": data.get("final_test_acc", float("nan")),
        "final_labeled_count": data.get("final_labeled_count", data.get("label_count", float("nan"))),
        "label_count": data.get("label_count", data.get("final_labeled_count", float("nan"))),
        "output": str(path),
    }


def plot_comparison(rows: list[dict], out_path: Path) -> None:
    df = pd.DataFrame(rows)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(df["model"], df["best_test_acc"])
    ax.set_ylabel("Best test accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.25)
    for i, row in df.iterrows():
        ax.text(
            i,
            min(float(row["best_test_acc"]) + 0.02, 0.98),
            f"{float(row['best_test_acc']):.3f}\nlabels={int(row['label_count'])}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    shared = [
        "--dataset",
        args.dataset,
        "--data-dir",
        args.data_dir,
        "--seed",
        str(args.seed),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--dropout",
        str(args.dropout),
        "--device",
        args.device,
        "--num-workers",
        str(args.num_workers),
        "--train-limit",
        str(args.train_limit),
        "--test-limit",
        str(args.test_limit),
    ]
    download = maybe_flag("--download", args.download)
    amp = maybe_flag("--amp", args.amp)

    active_common = shared + download + amp + [
        "--rounds",
        str(args.rounds),
        "--initial-per-class",
        str(args.initial_per_class),
        "--query-size",
        str(args.query_size),
        "--score-pool-size",
        str(args.score_pool_size),
        "--mc-passes",
        str(args.mc_passes),
        "--epochs-per-round",
        str(args.epochs_per_round),
    ]

    if not args.skip_tvq:
        run_command(
            [
                py,
                "train_minor_ai_tvq.py",
                *active_common,
                "--policy",
                "tvq",
                "--output",
                str(root / "tvq_active"),
            ]
        )
    if not args.skip_random:
        run_command(
            [
                py,
                "train_random_active_ai.py",
                *active_common,
                "--output",
                str(root / "random_active"),
            ]
        )

    budget_source = root / "tvq_active" / "summary.json"
    if not budget_source.exists():
        budget_source = root / "random_active" / "summary.json"
    if budget_source.exists():
        budget_summary = json.loads(budget_source.read_text(encoding="utf-8"))
        final_active_labels = int(budget_summary.get("final_labeled_count", 0))
    else:
        final_active_labels = args.rounds * args.query_size
    if not args.skip_cnn_full:
        run_command(
            [
                py,
                "train_cnn_baseline.py",
                *shared,
                *download,
                *amp,
                "--epochs",
                str(args.cnn_epochs),
                "--output",
                str(root / "cnn_full"),
            ]
        )
    if args.cnn_same_label_budget:
        run_command(
            [
                py,
                "train_cnn_baseline.py",
                *shared,
                *download,
                *amp,
                "--epochs",
                str(args.epochs_per_round * (args.rounds + 1)),
                "--label-limit",
                str(final_active_labels),
                "--output",
                str(root / "cnn_same_label_budget"),
            ]
        )

    rows = []
    if not args.skip_tvq:
        rows.append(load_summary(root / "tvq_active", "tvq_active"))
    if not args.skip_random:
        rows.append(load_summary(root / "random_active", "random_active"))
    if not args.skip_cnn_full:
        rows.append(load_summary(root / "cnn_full", "cnn_full"))
    if args.cnn_same_label_budget:
        rows.append(load_summary(root / "cnn_same_label_budget", "cnn_same_label_budget"))

    df = pd.DataFrame(rows)
    df.to_csv(root / "comparison_summary.csv", index=False)
    plot_comparison(rows, root / "comparison_summary.png")
    print("\nComparison summary")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
