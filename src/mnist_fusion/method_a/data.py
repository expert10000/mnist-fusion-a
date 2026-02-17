from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple


@dataclass(frozen=True)
class DataTransforms:
    train: Any
    test: Any


@dataclass(frozen=True)
class Datasets:
    train: Any
    val: Optional[Any]
    test: Any


def build_transforms(
    augment: bool = True,
    degrees: float = 15.0,
    translate: float = 0.1,
) -> DataTransforms:
    """Return train/test transforms for MNIST ([-1, 1] scaling)."""

    try:
        from torchvision import transforms as T
    except Exception as exc:  # pragma: no cover - dependency handling
        raise RuntimeError("torchvision is required to build transforms") from exc

    normalize = T.Normalize((0.5,), (0.5,))
    train_ops = []
    if augment:
        train_ops.append(
            T.RandomAffine(
                degrees=degrees,
                translate=(translate, translate),
                fill=0,
            )
        )
    train_ops.extend([T.ToTensor(), normalize])
    train_tf = T.Compose(
        train_ops
    )
    test_tf = T.Compose(
        [
            T.ToTensor(),
            normalize,
        ]
    )
    return DataTransforms(train=train_tf, test=test_tf)


def split_train_val(dataset: Any, val_split: float, seed: int) -> Tuple[Any, Optional[Any]]:
    """Split dataset into train/val subsets."""

    if not (0.0 <= val_split < 1.0):
        raise ValueError("val_split must be in [0, 1)")
    if val_split == 0.0:
        return dataset, None
    try:
        from torch.utils.data import random_split
    except Exception as exc:  # pragma: no cover - dependency handling
        raise RuntimeError("torch is required to split datasets") from exc

    total = len(dataset)
    val_size = int(total * val_split)
    train_size = total - val_size
    generator = None
    try:
        import torch

        generator = torch.Generator().manual_seed(seed)
    except Exception:
        generator = None
    return random_split(dataset, [train_size, val_size], generator=generator)


def load_datasets(data_dir: str, transforms: DataTransforms, download: bool = True) -> Datasets:
    """Load MNIST datasets with provided transforms."""

    try:
        from torchvision.datasets import MNIST
    except Exception as exc:  # pragma: no cover - dependency handling
        raise RuntimeError("torchvision is required to load MNIST") from exc

    train = MNIST(root=data_dir, train=True, transform=transforms.train, download=download)
    test = MNIST(root=data_dir, train=False, transform=transforms.test, download=download)
    return Datasets(train=train, val=None, test=test)


def build_dataloaders(
    datasets: Datasets,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
) -> Tuple[Any, Optional[Any], Any]:
    """Create train/val/test dataloaders."""

    try:
        from torch.utils.data import DataLoader
    except Exception as exc:  # pragma: no cover - dependency handling
        raise RuntimeError("torch is required to build dataloaders") from exc

    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers and num_workers > 0,
    }
    train_loader = DataLoader(datasets.train, shuffle=True, drop_last=False, **kwargs)
    val_loader = None
    if datasets.val is not None:
        val_loader = DataLoader(datasets.val, shuffle=False, drop_last=False, **kwargs)
    test_loader = DataLoader(datasets.test, shuffle=False, drop_last=False, **kwargs)
    return train_loader, val_loader, test_loader
