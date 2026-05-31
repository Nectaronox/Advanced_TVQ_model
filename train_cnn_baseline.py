"""
Train a conventional supervised CNN/MLP baseline.

Unlike train_minor_ai_tvq.py, this script does not ask active questions. It
uses all available training labels by default. Use --label-limit for a fair
fixed-label-budget baseline.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        raise SystemExit(
            "PyTorch is not installed. See https://pytorch.org/get-started/locally/"
        ) from exc
    raise

from minor_ai.tvq_active_learning import (
    choose_device,
    dataset_targets,
    evaluate,
    fit_for_epochs,
    load_dataset,
    make_loader,
    make_model,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a conventional CNN baseline.")
    parser.add_argument("--dataset", default="mnist", help="synthetic, mnist, fashionmnist, or cifar10")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", default="minor_ai_results_cnn_full")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--train-limit", type=int, default=0, help="0 means full/default")
    parser.add_argument("--test-limit", type=int, default=0, help="0 means full/default")
    parser.add_argument(
        "--label-limit",
        type=int,
        default=0,
        help="Use a random balanced subset of this many labels; 0 uses all labels.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def clean_limit(value: int) -> int | None:
    return None if value <= 0 else int(value)


def balanced_subset_indices(targets: np.ndarray, label_limit: int, num_classes: int, seed: int) -> list[int]:
    if label_limit <= 0 or label_limit >= len(targets):
        return list(range(len(targets)))
    rng = np.random.default_rng(seed)
    per_class = max(label_limit // num_classes, 1)
    selected: list[int] = []
    for cls in range(num_classes):
        cls_indices = np.flatnonzero(targets == cls)
        if len(cls_indices) == 0:
            continue
        take = min(per_class, len(cls_indices))
        selected.extend(rng.choice(cls_indices, size=take, replace=False).tolist())
    remaining = label_limit - len(selected)
    if remaining > 0:
        selected_set = set(selected)
        rest = np.array([idx for idx in range(len(targets)) if idx not in selected_set], dtype=int)
        selected.extend(rng.choice(rest, size=min(remaining, len(rest)), replace=False).tolist())
    rng.shuffle(selected)
    return list(map(int, selected[:label_limit]))


def plot_history(history: list[dict], out_path: Path) -> None:
    if not history:
        return
    df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["epoch"], df["train_acc"], marker="o", label="train accuracy")
    ax.plot(df["epoch"], df["test_acc"], marker="o", label="test accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def checkpoint_payload(
    model: torch.nn.Module,
    info,
    args: argparse.Namespace,
    train_indices: list[int],
    history: list[dict],
    best_acc: float,
    epoch: int,
) -> dict:
    return {
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "dataset_info": asdict(info),
        "args": vars(args),
        "labeled_indices": list(map(int, train_indices)),
        "history": history,
        "best_acc": float(best_acc),
        "round": int(epoch),
        "baseline": "supervised_cnn",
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
    train_indices = balanced_subset_indices(
        targets=targets,
        label_limit=args.label_limit,
        num_classes=info.num_classes,
        seed=args.seed,
    )

    model = make_model(info, hidden=args.hidden, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    test_loader = make_loader(
        test_ds,
        indices=None,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    config = {
        "dataset_info": asdict(info),
        "args": vars(args),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "train_label_count": len(train_indices),
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print(f"Dataset: {info.name} train={info.train_size} test={info.test_size}")
    print(f"Device: {device}")
    print(f"Supervised labels: {len(train_indices)}")

    history: list[dict] = []
    best_acc = -1.0
    for epoch in range(args.epochs):
        train_log = fit_for_epochs(
            model=model,
            dataset=train_ds,
            labeled_indices=train_indices,
            epochs=1,
            batch_size=args.batch_size,
            optimizer=optimizer,
            device=device,
            amp=args.amp,
            num_workers=args.num_workers,
        )[-1]
        test_metrics = evaluate(model, test_loader, device)
        row = {
            "epoch": epoch + 1,
            "model": "supervised_cnn",
            "label_count": len(train_indices),
            "train_loss": float(train_log["train_loss"]),
            "train_acc": float(train_log["train_acc"]),
            "test_loss": float(test_metrics.loss),
            "test_acc": float(test_metrics.accuracy),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "cnn_history.csv", index=False)
        plot_history(history, out_dir / "cnn_history.png")

        payload = checkpoint_payload(
            model, info, args, train_indices, history, best_acc, epoch + 1
        )
        torch.save(payload, out_dir / "checkpoint_last.pt")
        if test_metrics.accuracy > best_acc:
            best_acc = test_metrics.accuracy
            payload = checkpoint_payload(
                model, info, args, train_indices, history, best_acc, epoch + 1
            )
            torch.save(payload, out_dir / "checkpoint_best.pt")

        print(
            f"epoch={epoch + 1:02d} labels={len(train_indices):05d} "
            f"train_acc={row['train_acc']:.3f} test_acc={row['test_acc']:.3f}"
        )

    summary = {
        "model": "supervised_cnn",
        "best_test_acc": best_acc,
        "final_test_acc": history[-1]["test_acc"],
        "label_count": len(train_indices),
        "checkpoint_best": str(out_dir / "checkpoint_best.pt"),
        "checkpoint_last": str(out_dir / "checkpoint_last.pt"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print("Done.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
