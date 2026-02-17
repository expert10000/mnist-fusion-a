from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import EnsembleConfig, TrainConfig, validate_all
from .data import build_dataloaders, build_transforms, load_datasets, split_train_val, Datasets
from .ema import EMA
from .eval import evaluate
from .models import build_model


def _set_seed(seed: int, deterministic: bool) -> None:
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def _resolve_device(device: str) -> str:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - dependency handling
        raise RuntimeError("torch is required for training") from exc

    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _train_one(
    model: Any,
    train_loader: Any,
    val_loader: Optional[Any],
    device: str,
    train_cfg: TrainConfig,
) -> Dict[str, Any]:
    try:
        import torch
        from torch import nn
    except Exception as exc:  # pragma: no cover - dependency handling
        raise RuntimeError("torch is required for training") from exc

    model.to(device)
    if train_cfg.optimizer == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
        )
    else:  # pragma: no cover - validation should prevent this
        raise ValueError(f"Unsupported optimizer: {train_cfg.optimizer}")
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=train_cfg.lr_decay)
    criterion = nn.CrossEntropyLoss()
    ema = EMA(model, decay=train_cfg.ema_decay) if train_cfg.use_ema else None

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for batch_idx, batch in enumerate(train_loader, start=1):
            inputs, labels = batch
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update()
            total_loss += float(loss.item()) * labels.size(0)
            pred = logits.argmax(dim=1)
            correct += int((pred == labels).sum().item())
            total += labels.size(0)
            if batch_idx % train_cfg.log_interval == 0:
                avg = total_loss / max(1, total)
                acc = correct / max(1, total)
                print(
                    f"epoch={epoch} step={batch_idx} "
                    f"loss={avg:.4f} acc={acc:.4f}"
                )

        scheduler.step()
        avg_loss = total_loss / max(1, total)
        acc = correct / max(1, total)
        history["train_loss"].append(avg_loss)
        history["train_accuracy"].append(acc)

        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs = inputs.to(device)
                    labels = labels.to(device)
                    logits = model(inputs)
                    loss = criterion(logits, labels)
                    val_loss += float(loss.item()) * labels.size(0)
                    pred = logits.argmax(dim=1)
                    val_correct += int((pred == labels).sum().item())
                    val_total += labels.size(0)
            history["val_loss"].append(val_loss / max(1, val_total))
            history["val_accuracy"].append(val_correct / max(1, val_total))

    if ema is not None:
        ema.apply_to()

    return {"model": model, "ema": ema, "history": history}


def train(train_cfg: TrainConfig, ensemble_cfg: EnsembleConfig) -> Dict[str, Any]:
    """Train Method A models and evaluate ensemble metrics."""

    validate_all(train_cfg, ensemble_cfg)
    device = _resolve_device(train_cfg.device)
    _set_seed(train_cfg.seed, train_cfg.deterministic)

    transforms = build_transforms(
        augment=train_cfg.augment,
        degrees=train_cfg.augment_degrees,
        translate=train_cfg.augment_translate,
    )
    datasets = load_datasets(
        train_cfg.data_dir, transforms=transforms, download=train_cfg.download
    )
    train_ds, val_ds = split_train_val(datasets.train, train_cfg.val_split, train_cfg.seed)
    datasets = Datasets(train=train_ds, val=val_ds, test=datasets.test)

    train_loader, val_loader, test_loader = build_dataloaders(
        datasets,
        batch_size=train_cfg.batch_size,
        num_workers=train_cfg.num_workers,
        pin_memory=train_cfg.pin_memory,
        persistent_workers=train_cfg.persistent_workers,
    )

    models: List[Any] = []
    histories: List[Dict[str, Any]] = []

    for kernel_size in ensemble_cfg.members:
        replicas = ensemble_cfg.group_size if ensemble_cfg.two_level else 1
        for replica_idx in range(replicas):
            seed = train_cfg.seed + replica_idx + kernel_size * 100
            _set_seed(seed, train_cfg.deterministic)
            model = build_model(
                kernel_size=kernel_size,
                num_classes=train_cfg.num_classes,
                channels=train_cfg.conv_channels,
            )
            result = _train_one(model, train_loader, val_loader, device, train_cfg)
            models.append(result["model"])
            histories.append(result["history"])

    eval_metrics = evaluate(
        models,
        test_loader,
        device=device,
        fusion=ensemble_cfg.fusion,
        two_level=ensemble_cfg.two_level,
        group_size=ensemble_cfg.group_size if ensemble_cfg.two_level else 1,
        tie_break=ensemble_cfg.tie_break,
    )

    return {
        "device": device,
        "train_histories": histories,
        "eval": eval_metrics,
    }


def _load_yaml(path: Path) -> Tuple[TrainConfig, EnsembleConfig]:
    try:
        import yaml
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("PyYAML is required to load config files") from exc

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    train = TrainConfig(**(data.get("train") or {}))
    ensemble = EnsembleConfig(**(data.get("ensemble") or {}))
    return train, ensemble


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Method A (An et al.) MNIST fusion training CLI"
    )
    parser.add_argument("--config", type=Path, help="Path to YAML config")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and exit",
    )
    parser.add_argument(
        "--print-metrics",
        action="store_true",
        help="Print evaluation metrics as JSON",
    )
    args = parser.parse_args(argv)

    if args.config:
        train_cfg, ensemble_cfg = _load_yaml(args.config)
    else:
        train_cfg = TrainConfig()
        ensemble_cfg = EnsembleConfig()

    validate_all(train_cfg, ensemble_cfg)

    if args.dry_run:
        return 0

    results = train(train_cfg, ensemble_cfg)
    if args.print_metrics:
        metrics = dict(results["eval"])
        metrics.pop("per_model", None)
        print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
