"""Method A (An et al.) MNIST fusion implementation."""

from .config import EnsembleConfig, TrainConfig, validate_all
from .data import (
    DataTransforms,
    Datasets,
    build_dataloaders,
    build_transforms,
    load_datasets,
    split_train_val,
)
from .ema import EMA, EMAState
from .ensemble import avg_logprob, majority_vote, two_level_fusion
from .eval import confusion_matrix, evaluate
from .models import ModelM3, ModelM5, ModelM7, build_model
from .train import main, train

__all__ = [
    "EnsembleConfig",
    "TrainConfig",
    "validate_all",
    "EMA",
    "EMAState",
    "DataTransforms",
    "Datasets",
    "build_dataloaders",
    "build_transforms",
    "load_datasets",
    "split_train_val",
    "avg_logprob",
    "majority_vote",
    "two_level_fusion",
    "confusion_matrix",
    "evaluate",
    "ModelM3",
    "ModelM5",
    "ModelM7",
    "build_model",
    "main",
    "train",
]
