"""
Evaluate a trained TVQ minor AI checkpoint.

Example:
    python test_minor_ai_tvq.py --checkpoint minor_ai_results/checkpoint_best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

INSTALL_HINT = """
PyTorch is not installed in this environment.

Install PyTorch from the official selector:
  https://pytorch.org/get-started/locally/
"""

try:
    import pandas as pd
    import torch
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        raise SystemExit(INSTALL_HINT) from exc
    raise

try:
    from minor_ai.tvq_active_learning import (
        DatasetInfo,
        choose_device,
        collect_predictions,
        evaluate,
        load_dataset,
        make_loader,
        make_model,
        set_seed,
    )
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        raise SystemExit(INSTALL_HINT) from exc
    raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a TVQ minor AI checkpoint.")
    parser.add_argument("--checkpoint", default="minor_ai_results/checkpoint_best.pt")
    parser.add_argument("--output", default="minor_ai_results/test_eval")
    parser.add_argument("--dataset", default=None, help="Override dataset stored in checkpoint")
    parser.add_argument("--data-dir", default=None, help="Override data dir stored in checkpoint")
    parser.add_argument("--download", action="store_true", help="Download torchvision data if missing")
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sample-predictions", type=int, default=64)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def torch_load(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def clean_limit(value: int | None) -> int | None:
    if value is None or value <= 0:
        return None
    return int(value)


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch_load(ckpt_path)
    saved_args = ckpt.get("args", {})
    seed = args.seed if args.seed is not None else int(saved_args.get("seed", 7))
    set_seed(seed)

    dataset_name = args.dataset or saved_args.get("dataset", "synthetic")
    data_dir = args.data_dir or saved_args.get("data_dir", "data")
    test_limit = clean_limit(
        args.test_limit if args.test_limit is not None else int(saved_args.get("test_limit", 0))
    )
    train_limit = clean_limit(int(saved_args.get("train_limit", 0)))
    batch_size = args.batch_size or int(saved_args.get("batch_size", 128))
    device = choose_device(args.device)

    _, test_ds, loaded_info = load_dataset(
        name=dataset_name,
        data_dir=data_dir,
        seed=seed,
        train_limit=train_limit,
        test_limit=test_limit,
        download=args.download,
    )
    info_dict = dict(ckpt["dataset_info"])
    info_dict["input_shape"] = tuple(info_dict["input_shape"])
    info = DatasetInfo(**info_dict)
    if info.num_classes != loaded_info.num_classes:
        raise SystemExit(
            f"Checkpoint classes ({info.num_classes}) do not match dataset ({loaded_info.num_classes})."
        )

    model = make_model(
        info,
        hidden=int(saved_args.get("hidden", 128)),
        dropout=float(saved_args.get("dropout", 0.18)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    loader = make_loader(
        test_ds,
        indices=None,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    metrics = evaluate(model, loader, device)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(ckpt_path),
        "dataset": dataset_name,
        "test_size": len(test_ds),
        "test_loss": metrics.loss,
        "test_acc": metrics.accuracy,
        "device": str(device),
    }
    (out_dir / "test_metrics.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    n_pred = min(args.sample_predictions, len(test_ds))
    if n_pred > 0:
        generator = torch.Generator().manual_seed(seed + 123)
        perm = torch.randperm(len(test_ds), generator=generator)[:n_pred].tolist()
        pred_rows = collect_predictions(
            model=model,
            dataset=test_ds,
            indices=perm,
            batch_size=batch_size,
            device=device,
            class_names=info.class_names,
            num_workers=args.num_workers,
        )
        pd.DataFrame(pred_rows).to_csv(out_dir / "test_predictions.csv", index=False)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
