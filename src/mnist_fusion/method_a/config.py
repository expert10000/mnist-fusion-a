from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence


@dataclass(frozen=True)
class TrainConfig:
    """Training configuration for Method A.

    This mirrors the Method A defaults from An et al.
    """

    epochs: int = 150
    batch_size: int = 120
    lr: float = 1e-3
    lr_decay: float = 0.98
    weight_decay: float = 0.0
    optimizer: str = "adam"
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True
    log_interval: int = 100
    val_split: float = 0.0
    data_dir: str = "data"
    download: bool = True
    augment: bool = True
    augment_degrees: float = 15.0
    augment_translate: float = 0.1
    conv_channels: int = 32
    num_classes: int = 10
    deterministic: bool = True
    use_ema: bool = True
    ema_decay: float = 0.999

    def validate(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be > 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.lr <= 0:
            raise ValueError("lr must be > 0")
        if self.lr_decay <= 0 or self.lr_decay > 1:
            raise ValueError("lr_decay must be in (0, 1]")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        if self.optimizer not in ("adam",):
            raise ValueError("optimizer must be 'adam'")
        if not (0.0 <= self.val_split < 1.0):
            raise ValueError("val_split must be in [0, 1)")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        if self.log_interval <= 0:
            raise ValueError("log_interval must be > 0")
        if self.augment_degrees < 0:
            raise ValueError("augment_degrees must be >= 0")
        if not (0.0 <= self.augment_translate < 1.0):
            raise ValueError("augment_translate must be in [0, 1)")
        if self.conv_channels <= 0:
            raise ValueError("conv_channels must be > 0")
        if self.num_classes <= 0:
            raise ValueError("num_classes must be > 0")
        if self.use_ema and not (0.0 < self.ema_decay < 1.0):
            raise ValueError("ema_decay must be in (0, 1) when use_ema is true")


@dataclass(frozen=True)
class EnsembleConfig:
    """Ensemble configuration for Method A."""

    members: Sequence[int] = field(default_factory=lambda: (3, 5, 7))
    fusion: str = "majority_vote"
    two_level: bool = False
    group_size: int = 3
    tie_break: str = "avg_logprob"

    def validate(self) -> None:
        if not self.members:
            raise ValueError("members must not be empty")
        if any(k not in (3, 5, 7) for k in self.members):
            raise ValueError("members must be a subset of {3, 5, 7}")
        if self.fusion not in ("majority_vote", "avg_logprob"):
            raise ValueError("fusion must be 'majority_vote' or 'avg_logprob'")
        if self.group_size <= 0:
            raise ValueError("group_size must be > 0")
        if self.tie_break not in ("avg_logprob", "first"):
            raise ValueError("tie_break must be 'avg_logprob' or 'first'")


def validate_all(train: TrainConfig, ensemble: EnsembleConfig) -> None:
    """Validate both configs together."""

    train.validate()
    ensemble.validate()


def ensure_members(members: Iterable[int]) -> tuple[int, ...]:
    """Normalize and validate model member kernel sizes."""

    normalized = tuple(int(k) for k in members)
    if not normalized:
        raise ValueError("members must not be empty")
    if any(k not in (3, 5, 7) for k in normalized):
        raise ValueError("members must be a subset of {3, 5, 7}")
    return normalized
