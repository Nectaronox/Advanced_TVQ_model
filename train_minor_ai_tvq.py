"""
Train a small neural classifier with TVQ-based active learning.

Default run needs no downloaded data:
    python train_minor_ai_tvq.py --dataset synthetic --rounds 3

Image datasets are optional:
    python train_minor_ai_tvq.py --dataset mnist --download --rounds 5 --amp
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

INSTALL_HINT = """
PyTorch is not installed in this environment.

For the RTX notebook, install PyTorch from the official selector:
  https://pytorch.org/get-started/locally/

Typical Windows CUDA 12.8 command:
  .\\.venv\\Scripts\\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
"""

try:
    import matplotlib.pyplot as plt
    import pandas as pd
    import torch
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        raise SystemExit(INSTALL_HINT) from exc
    raise

try:
    from minor_ai.tvq_active_learning import (
        TVQWeights,
        balanced_initial_indices,
        choose_device,
        dataset_targets,
        evaluate,
        fit_for_epochs,
        load_dataset,
        make_loader,
        make_model,
        select_queries,
        set_seed,
    )
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        raise SystemExit(INSTALL_HINT) from exc
    raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the TVQ minor AI.")
    parser.add_argument("--dataset", default="synthetic", help="synthetic, mnist, fashionmnist, or cifar10")
    parser.add_argument("--data-dir", default="data", help="Dataset cache directory")
    parser.add_argument("--download", action="store_true", help="Download torchvision data if needed")
    parser.add_argument("--output", default="minor_ai_results", help="Output directory")
    parser.add_argument("--policy", default="tvq", choices=["tvq", "entropy", "bald", "random"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=3, help="Active query rounds after initial training")
    parser.add_argument("--initial-per-class", type=int, default=8)
    parser.add_argument("--query-size", type=int, default=48)
    parser.add_argument("--score-pool-size", type=int, default=2048)
    parser.add_argument("--mc-passes", type=int, default=8)
    parser.add_argument("--epochs-per-round", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--train-limit", type=int, default=0, help="0 means full/default")
    parser.add_argument("--test-limit", type=int, default=0, help="0 means full/default")
    parser.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    parser.add_argument("--amp", action="store_true", help="Use mixed precision on CUDA")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lambda-target", type=float, default=0.42)
    parser.add_argument("--lambda-epistemic", type=float, default=0.30)
    parser.add_argument("--lambda-balance", type=float, default=0.14)
    parser.add_argument("--lambda-diversity", type=float, default=0.12)
    parser.add_argument("--lambda-cost", type=float, default=0.02)
    return parser.parse_args()


def clean_limit(value: int) -> int | None:
    return None if value <= 0 else int(value)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def plot_history(history: list[dict], out_path: Path) -> None:
    if not history:
        return
    df = pd.DataFrame(history)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(df["round"], df["test_acc"], marker="o", label="test accuracy")
    ax1.plot(df["round"], df["train_acc"], marker="o", label="labeled train accuracy")
    ax1.set_xlabel("Active round")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(True, alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(df["round"], df["labeled_count"], color="tab:gray", linestyle="--", label="labels")
    ax2.set_ylabel("Verified labels")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def checkpoint_payload(
    model: torch.nn.Module,
    info,
    args: argparse.Namespace,
    labeled_indices: list[int],
    history: list[dict],
    best_acc: float,
    round_idx: int,
) -> dict:
    return {
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "dataset_info": asdict(info),
        "args": vars(args),
        "labeled_indices": list(map(int, labeled_indices)),
        "history": history,
        "best_acc": float(best_acc),
        "round": int(round_idx),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    train_ds, test_ds, info = load_dataset(
        name=args.dataset,
        data_dir=args.data_dir,
        seed=args.seed,
        train_limit=clean_limit(args.train_limit),
        test_limit=clean_limit(args.test_limit),
        download=args.download,
    )

    targets = dataset_targets(train_ds)
    labeled_indices = balanced_initial_indices(
        targets=targets,
        num_classes=info.num_classes,
        per_class=args.initial_per_class,
        seed=args.seed,
    )
    labeled_set = set(labeled_indices)
    unlabeled_indices = [idx for idx in range(len(train_ds)) if idx not in labeled_set]

    model = make_model(info, hidden=args.hidden, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    weights = TVQWeights(
        target_entropy=args.lambda_target,
        epistemic=args.lambda_epistemic,
        class_balance=args.lambda_balance,
        diversity=args.lambda_diversity,
        cost=args.lambda_cost,
    )

    config = {
        "dataset_info": asdict(info),
        "args": vars(args),
        "tvq_weights": asdict(weights),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    write_json(out_dir / "run_config.json", config)

    history: list[dict] = []
    all_query_rows: list[dict] = []
    best_acc = -1.0
    test_loader = make_loader(
        test_ds,
        indices=None,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    print(f"Dataset: {info.name} train={info.train_size} test={info.test_size}")
    print(f"Device: {device}")
    print(f"Initial verified labels: {len(labeled_indices)}")

    for round_idx in range(args.rounds + 1):
        train_logs = fit_for_epochs(
            model=model,
            dataset=train_ds,
            labeled_indices=labeled_indices,
            epochs=args.epochs_per_round,
            batch_size=args.batch_size,
            optimizer=optimizer,
            device=device,
            amp=args.amp,
            num_workers=args.num_workers,
        )
        train_last = train_logs[-1] if train_logs else {"train_loss": float("nan"), "train_acc": float("nan")}
        test_metrics = evaluate(model, test_loader, device)
        row = {
            "round": round_idx,
            "policy": args.policy,
            "labeled_count": len(labeled_indices),
            "unlabeled_count": len(unlabeled_indices),
            "train_loss": float(train_last["train_loss"]),
            "train_acc": float(train_last["train_acc"]),
            "test_loss": float(test_metrics.loss),
            "test_acc": float(test_metrics.accuracy),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "active_history.csv", index=False)
        plot_history(history, out_dir / "active_history.png")

        payload = checkpoint_payload(
            model, info, args, labeled_indices, history, best_acc, round_idx
        )
        torch.save(payload, out_dir / "checkpoint_last.pt")
        if test_metrics.accuracy > best_acc:
            best_acc = test_metrics.accuracy
            payload = checkpoint_payload(
                model, info, args, labeled_indices, history, best_acc, round_idx
            )
            torch.save(payload, out_dir / "checkpoint_best.pt")

        print(
            f"round={round_idx:02d} labels={len(labeled_indices):04d} "
            f"train_acc={row['train_acc']:.3f} test_acc={row['test_acc']:.3f}"
        )
        if round_idx == args.rounds or not unlabeled_indices:
            break

        selected, query_rows = select_queries(
            model=model,
            dataset=train_ds,
            unlabeled_indices=unlabeled_indices,
            labeled_indices=labeled_indices,
            num_classes=info.num_classes,
            query_size=args.query_size,
            policy=args.policy,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed + round_idx * 10_003,
            score_pool_size=args.score_pool_size,
            mc_passes=args.mc_passes,
            weights=weights,
            num_workers=args.num_workers,
        )
        selected_set = set(selected)
        for qrow in query_rows:
            idx = int(qrow["idx"])
            true_label = int(targets[idx])
            qrow["round"] = round_idx
            qrow["true_label"] = true_label
            qrow["true_name"] = info.class_names[true_label]
            all_query_rows.append(qrow)
        pd.DataFrame(all_query_rows).to_csv(out_dir / "query_log.csv", index=False)

        labeled_indices.extend(selected)
        unlabeled_indices = [idx for idx in unlabeled_indices if idx not in selected_set]

    summary = {
        "best_test_acc": best_acc,
        "final_test_acc": history[-1]["test_acc"],
        "final_labeled_count": history[-1]["labeled_count"],
        "checkpoint_best": str(out_dir / "checkpoint_best.pt"),
        "checkpoint_last": str(out_dir / "checkpoint_last.pt"),
    }
    write_json(out_dir / "summary.json", summary)
    print("Done.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
