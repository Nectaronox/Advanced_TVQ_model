"""
TVQ-based active learning utilities for a small neural classifier.

Mapping to the paper:
  q                 = an unlabeled sample to ask about
  verifier V(q)    = dataset label returned for q
  knowledge D_t    = currently labeled subset
  TVQ(q)           = target uncertainty + epistemic disagreement
                     + label-balance value + diversity - query cost

The code is intentionally small enough to run as a "minor AI" experiment,
while still using a real PyTorch model, checkpointing, and held-out testing.
"""
from __future__ import annotations

import math
import random
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset


@dataclass
class DatasetInfo:
    name: str
    input_shape: tuple[int, ...]
    num_classes: int
    class_names: list[str]
    train_size: int
    test_size: int


@dataclass
class TVQWeights:
    target_entropy: float = 0.42
    epistemic: float = 0.30
    class_balance: float = 0.14
    diversity: float = 0.12
    cost: float = 0.02


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float


class TensorClassDataset(Dataset):
    """Tensor dataset that exposes a `.targets` attribute like torchvision."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, class_names: list[str]):
        self.x = x.float()
        self.y = y.long()
        self.targets = self.y.cpu().numpy().astype(int).tolist()
        self.class_names = class_names

    def __len__(self) -> int:
        return int(self.y.numel())

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class TargetSubset(Dataset):
    """Subset wrapper that keeps remapped targets available."""

    def __init__(self, base: Dataset, indices: Sequence[int]):
        self.base = base
        self.indices = list(map(int, indices))
        base_targets = dataset_targets(base)
        self.targets = base_targets[self.indices].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.base[self.indices[idx]]


class IndexedSubset(Dataset):
    """Returns original train index together with sample and label."""

    def __init__(self, base: Dataset, indices: Sequence[int]):
        self.base = base
        self.indices = list(map(int, indices))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor, int]:
        original_idx = self.indices[idx]
        x, y = self.base[original_idx]
        return original_idx, x, int(y)


class MinorMLP(nn.Module):
    """Small MLP for the synthetic spiral dataset."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden: int = 128,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = x.flatten(1) if x.ndim > 2 else x
        features = self.encoder(x)
        logits = self.head(self.dropout(features))
        if return_features:
            return logits, features
        return logits


class MinorCNN(nn.Module):
    """Small CNN for MNIST/FashionMNIST/CIFAR10-sized images."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Dropout2d(dropout * 0.5),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(128, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(x).flatten(1)
        logits = self.head(self.dropout(features))
        if return_features:
            return logits, features
        return logits


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dataset_targets(dataset: Dataset) -> np.ndarray:
    if hasattr(dataset, "targets"):
        targets = getattr(dataset, "targets")
        if isinstance(targets, torch.Tensor):
            return targets.detach().cpu().numpy().astype(int)
        return np.asarray(targets, dtype=int)
    if hasattr(dataset, "labels"):
        labels = getattr(dataset, "labels")
        if isinstance(labels, torch.Tensor):
            return labels.detach().cpu().numpy().astype(int)
        return np.asarray(labels, dtype=int)
    raise ValueError("Dataset must expose targets or labels for active learning.")


def robust_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x)
    filled = x.copy()
    filled[~finite] = np.min(filled[finite])
    lo, hi = np.percentile(filled[finite], [5, 95])
    if hi - lo < 1e-12:
        return np.zeros_like(filled)
    return np.clip((filled - lo) / (hi - lo), 0.0, 1.0)


def make_spiral_tensors(
    n_samples: int,
    num_classes: int = 3,
    noise: float = 0.18,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    n_per_class = int(math.ceil(n_samples / num_classes))
    xs = []
    ys = []
    for cls in range(num_classes):
        r = np.linspace(0.05, 1.0, n_per_class)
        theta = np.linspace(cls * 4.0, (cls + 1) * 4.0, n_per_class)
        theta = theta + rng.normal(0.0, noise, n_per_class)
        x0 = r * np.sin(theta)
        x1 = r * np.cos(theta)
        points = np.stack([x0, x1], axis=1)
        points += rng.normal(0.0, noise * 0.16, points.shape)
        xs.append(points)
        ys.append(np.full(n_per_class, cls, dtype=np.int64))
    x = np.concatenate(xs, axis=0)[:n_samples]
    y = np.concatenate(ys, axis=0)[:n_samples]
    order = rng.permutation(len(y))
    x = x[order]
    y = y[order]
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-8)
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def maybe_limit_dataset(dataset: Dataset, limit: int | None, seed: int) -> Dataset:
    if limit is None or limit <= 0 or limit >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=int(limit), replace=False)
    return TargetSubset(dataset, indices)


def load_dataset(
    name: str,
    data_dir: str = "data",
    seed: int = 0,
    train_limit: int | None = None,
    test_limit: int | None = None,
    download: bool = False,
) -> tuple[Dataset, Dataset, DatasetInfo]:
    """Load built-in synthetic data or an optional torchvision dataset."""
    name = name.lower()
    if name in {"synthetic", "spiral"}:
        n_train = train_limit or 6000
        n_test = test_limit or 1500
        class_names = ["spiral_0", "spiral_1", "spiral_2"]
        train_x, train_y = make_spiral_tensors(n_train, seed=seed)
        test_x, test_y = make_spiral_tensors(n_test, seed=seed + 10_000)
        train_ds = TensorClassDataset(train_x, train_y, class_names)
        test_ds = TensorClassDataset(test_x, test_y, class_names)
        info = DatasetInfo(
            name="spiral",
            input_shape=(2,),
            num_classes=3,
            class_names=class_names,
            train_size=len(train_ds),
            test_size=len(test_ds),
        )
        return train_ds, test_ds, info

    try:
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torchvision is required for MNIST/FashionMNIST/CIFAR10."
        ) from exc

    if name == "mnist":
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )
        train_ds = datasets.MNIST(data_dir, train=True, download=download, transform=transform)
        test_ds = datasets.MNIST(data_dir, train=False, download=download, transform=transform)
        class_names = [str(i) for i in range(10)]
        input_shape = (1, 28, 28)
    elif name in {"fashion", "fashionmnist", "fashion_mnist"}:
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))]
        )
        train_ds = datasets.FashionMNIST(
            data_dir, train=True, download=download, transform=transform
        )
        test_ds = datasets.FashionMNIST(
            data_dir, train=False, download=download, transform=transform
        )
        class_names = [
            "t-shirt",
            "trouser",
            "pullover",
            "dress",
            "coat",
            "sandal",
            "shirt",
            "sneaker",
            "bag",
            "ankle_boot",
        ]
        input_shape = (1, 28, 28)
    elif name == "cifar10":
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465),
                    (0.2470, 0.2435, 0.2616),
                ),
            ]
        )
        train_ds = datasets.CIFAR10(data_dir, train=True, download=download, transform=transform)
        test_ds = datasets.CIFAR10(data_dir, train=False, download=download, transform=transform)
        class_names = list(train_ds.classes)
        input_shape = (3, 32, 32)
    else:
        raise ValueError(
            "Unknown dataset. Use one of: synthetic, mnist, fashionmnist, cifar10."
        )

    train_ds = maybe_limit_dataset(train_ds, train_limit, seed=seed)
    test_ds = maybe_limit_dataset(test_ds, test_limit, seed=seed + 1)
    info = DatasetInfo(
        name=name,
        input_shape=tuple(input_shape),
        num_classes=len(class_names),
        class_names=class_names,
        train_size=len(train_ds),
        test_size=len(test_ds),
    )
    return train_ds, test_ds, info


def make_model(
    info: DatasetInfo,
    hidden: int = 128,
    dropout: float = 0.15,
) -> nn.Module:
    if len(info.input_shape) == 1:
        return MinorMLP(info.input_shape[0], info.num_classes, hidden=hidden, dropout=dropout)
    return MinorCNN(info.input_shape[0], info.num_classes, dropout=dropout)


def choose_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def balanced_initial_indices(
    targets: np.ndarray,
    num_classes: int,
    per_class: int,
    seed: int,
) -> list[int]:
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for cls in range(num_classes):
        cls_indices = np.flatnonzero(targets == cls)
        if len(cls_indices) == 0:
            continue
        take = min(per_class, len(cls_indices))
        selected.extend(rng.choice(cls_indices, size=take, replace=False).tolist())
    rng.shuffle(selected)
    return list(map(int, selected))


def make_loader(
    dataset: Dataset,
    indices: Sequence[int] | None,
    batch_size: int,
    shuffle: bool,
    indexed: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    if indexed:
        if indices is None:
            indices = list(range(len(dataset)))
        ds: Dataset = IndexedSubset(dataset, indices)
    elif indices is None:
        ds = dataset
    else:
        ds = Subset(dataset, list(map(int, indices)))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_grad_scaler(device: torch.device, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp: bool = False,
) -> EpochMetrics:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    use_amp = bool(amp and device.type == "cuda")
    scaler = make_grad_scaler(device, enabled=use_amp)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device).long()
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach().cpu()) * y.numel()
        total_correct += int((logits.argmax(dim=1) == y).sum().detach().cpu())
        total_seen += int(y.numel())
    return EpochMetrics(
        loss=total_loss / max(total_seen, 1),
        accuracy=total_correct / max(total_seen, 1),
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> EpochMetrics:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device).long()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        total_loss += float(loss.detach().cpu()) * y.numel()
        total_correct += int((logits.argmax(dim=1) == y).sum().detach().cpu())
        total_seen += int(y.numel())
    return EpochMetrics(
        loss=total_loss / max(total_seen, 1),
        accuracy=total_correct / max(total_seen, 1),
    )


def fit_for_epochs(
    model: nn.Module,
    dataset: Dataset,
    labeled_indices: Sequence[int],
    epochs: int,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp: bool = False,
    num_workers: int = 0,
) -> list[dict[str, float]]:
    logs = []
    loader = make_loader(
        dataset,
        labeled_indices,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    for epoch in range(epochs):
        metrics = train_one_epoch(model, loader, optimizer, device, amp=amp)
        logs.append({"epoch": epoch, "train_loss": metrics.loss, "train_acc": metrics.accuracy})
    return logs


def enable_dropout_for_mc(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


@torch.no_grad()
def feature_bank(
    model: nn.Module,
    dataset: Dataset,
    labeled_indices: Sequence[int],
    batch_size: int,
    device: torch.device,
    max_bank: int = 1024,
    num_workers: int = 0,
) -> torch.Tensor | None:
    if len(labeled_indices) == 0:
        return None
    bank_indices = list(map(int, labeled_indices))
    if len(bank_indices) > max_bank:
        rng = np.random.default_rng(0)
        bank_indices = rng.choice(bank_indices, size=max_bank, replace=False).tolist()
    loader = make_loader(
        dataset,
        bank_indices,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    model.eval()
    chunks = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        _, feat = model(x, return_features=True)
        chunks.append(F.normalize(feat.detach(), dim=1).cpu())
    if not chunks:
        return None
    return torch.cat(chunks, dim=0)


def batch_min_distance(features: torch.Tensor, bank: torch.Tensor | None) -> np.ndarray:
    if bank is None or bank.numel() == 0:
        return np.ones(features.shape[0], dtype=float)
    feat_cpu = F.normalize(features.detach(), dim=1).cpu()
    distances = torch.cdist(feat_cpu, bank)
    return distances.min(dim=1).values.numpy()


@torch.no_grad()
def score_pool_tvq(
    model: nn.Module,
    dataset: Dataset,
    pool_indices: Sequence[int],
    labeled_indices: Sequence[int],
    labeled_targets: np.ndarray,
    num_classes: int,
    batch_size: int,
    device: torch.device,
    mc_passes: int = 8,
    weights: TVQWeights | None = None,
    num_workers: int = 0,
) -> list[dict[str, Any]]:
    if weights is None:
        weights = TVQWeights()
    loader = make_loader(
        dataset,
        pool_indices,
        batch_size=batch_size,
        shuffle=False,
        indexed=True,
        num_workers=num_workers,
    )
    bank = feature_bank(
        model,
        dataset,
        labeled_indices,
        batch_size=batch_size,
        device=device,
        num_workers=num_workers,
    )
    class_counts = np.bincount(labeled_targets.astype(int), minlength=num_classes)
    inv_count = 1.0 / np.sqrt(class_counts + 1.0)
    inv_count = inv_count / (inv_count.max() + 1e-12)

    rows: list[dict[str, Any]] = []
    model.eval()
    enable_dropout_for_mc(model)
    for original_idx, x, y in loader:
        x = x.to(device, non_blocking=True)
        probs_passes = []
        features = None
        for _ in range(max(mc_passes, 1)):
            logits, feat = model(x, return_features=True)
            probs_passes.append(F.softmax(logits, dim=1).detach())
            if features is None:
                features = feat.detach()
        probs_stack = torch.stack(probs_passes, dim=0)
        mean_probs = probs_stack.mean(dim=0)
        entropy = -(mean_probs * (mean_probs + 1e-12).log()).sum(dim=1)
        pass_entropy = -(
            probs_stack * (probs_stack + 1e-12).log()
        ).sum(dim=2).mean(dim=0)
        bald = entropy - pass_entropy
        pred_class = mean_probs.argmax(dim=1)
        balance = inv_count[pred_class.detach().cpu().numpy()]
        diversity = batch_min_distance(features, bank)
        cost = x.flatten(1).pow(2).mean(dim=1).detach().cpu().numpy()

        for i in range(x.shape[0]):
            rows.append(
                {
                    "idx": int(original_idx[i]),
                    "true_label": int(y[i]),
                    "pred_class": int(pred_class[i].detach().cpu()),
                    "target_entropy": float(entropy[i].detach().cpu()),
                    "epistemic_bald": float(bald[i].detach().cpu()),
                    "class_balance": float(balance[i]),
                    "diversity": float(diversity[i]),
                    "cost": float(cost[i]),
                }
            )

    if not rows:
        return rows

    entropy_n = robust_norm(np.array([r["target_entropy"] for r in rows]))
    bald_n = robust_norm(np.array([r["epistemic_bald"] for r in rows]))
    balance_n = robust_norm(np.array([r["class_balance"] for r in rows]))
    diversity_n = robust_norm(np.array([r["diversity"] for r in rows]))
    cost_n = robust_norm(np.array([r["cost"] for r in rows]))
    for i, row in enumerate(rows):
        score = (
            weights.target_entropy * entropy_n[i]
            + weights.epistemic * bald_n[i]
            + weights.class_balance * balance_n[i]
            + weights.diversity * diversity_n[i]
            - weights.cost * cost_n[i]
        )
        row["tvq_score"] = float(score)
        row["target_entropy_n"] = float(entropy_n[i])
        row["epistemic_bald_n"] = float(bald_n[i])
        row["class_balance_n"] = float(balance_n[i])
        row["diversity_n"] = float(diversity_n[i])
        row["cost_n"] = float(cost_n[i])
    return rows


def select_queries(
    model: nn.Module,
    dataset: Dataset,
    unlabeled_indices: Sequence[int],
    labeled_indices: Sequence[int],
    num_classes: int,
    query_size: int,
    policy: str,
    batch_size: int,
    device: torch.device,
    seed: int,
    score_pool_size: int = 2048,
    mc_passes: int = 8,
    weights: TVQWeights | None = None,
    num_workers: int = 0,
) -> tuple[list[int], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    unlabeled = np.array(list(map(int, unlabeled_indices)), dtype=int)
    if len(unlabeled) == 0:
        return [], []
    query_size = min(int(query_size), len(unlabeled))
    if policy == "random":
        chosen = rng.choice(unlabeled, size=query_size, replace=False).astype(int).tolist()
        rows = [{"idx": int(idx), "tvq_score": float("nan"), "policy": policy} for idx in chosen]
        return chosen, rows

    if len(unlabeled) > score_pool_size:
        score_indices = rng.choice(unlabeled, size=int(score_pool_size), replace=False).tolist()
    else:
        score_indices = unlabeled.tolist()

    targets = dataset_targets(dataset)
    labeled_targets = targets[list(map(int, labeled_indices))] if labeled_indices else np.array([], dtype=int)
    rows = score_pool_tvq(
        model=model,
        dataset=dataset,
        pool_indices=score_indices,
        labeled_indices=labeled_indices,
        labeled_targets=labeled_targets,
        num_classes=num_classes,
        batch_size=batch_size,
        device=device,
        mc_passes=mc_passes,
        weights=weights,
        num_workers=num_workers,
    )
    if policy == "entropy":
        key = "target_entropy"
    elif policy == "bald":
        key = "epistemic_bald"
    elif policy == "tvq":
        key = "tvq_score"
    else:
        raise ValueError("Unknown policy. Use random, entropy, bald, or tvq.")

    rows_sorted = sorted(rows, key=lambda r: float(r[key]), reverse=True)
    selected_rows = rows_sorted[:query_size]
    for rank, row in enumerate(selected_rows, start=1):
        row["selected_rank"] = rank
        row["policy"] = policy
    selected = [int(row["idx"]) for row in selected_rows]
    return selected, selected_rows


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    dataset: Dataset,
    indices: Sequence[int],
    batch_size: int,
    device: torch.device,
    class_names: Sequence[str],
    num_workers: int = 0,
) -> list[dict[str, Any]]:
    loader = make_loader(
        dataset,
        indices,
        batch_size=batch_size,
        shuffle=False,
        indexed=True,
        num_workers=num_workers,
    )
    rows = []
    model.eval()
    for original_idx, x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        for i in range(x.shape[0]):
            pred_i = int(pred[i].detach().cpu())
            true_i = int(y[i])
            rows.append(
                {
                    "idx": int(original_idx[i]),
                    "true_label": true_i,
                    "pred_label": pred_i,
                    "true_name": class_names[true_i] if true_i < len(class_names) else str(true_i),
                    "pred_name": class_names[pred_i] if pred_i < len(class_names) else str(pred_i),
                    "confidence": float(conf[i].detach().cpu()),
                    "correct": bool(pred_i == true_i),
                }
            )
    return rows
