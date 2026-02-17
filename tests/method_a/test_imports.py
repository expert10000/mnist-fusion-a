from __future__ import annotations


def test_public_imports() -> None:
    from mnist_fusion.method_a import (
        EMA,
        EMAState,
        EnsembleConfig,
        ModelM3,
        ModelM5,
        ModelM7,
        TrainConfig,
        avg_logprob,
        build_model,
        confusion_matrix,
        evaluate,
        majority_vote,
        two_level_fusion,
        validate_all,
    )

    assert TrainConfig is not None
    assert EnsembleConfig is not None
    assert validate_all is not None
    assert ModelM3 is not None
    assert ModelM5 is not None
    assert ModelM7 is not None
    assert build_model is not None
    assert EMA is not None
    assert EMAState is not None
    assert evaluate is not None
    assert confusion_matrix is not None
    assert majority_vote is not None
    assert avg_logprob is not None
    assert two_level_fusion is not None


def test_config_validation_contracts() -> None:
    from mnist_fusion.method_a import EnsembleConfig, TrainConfig

    train = TrainConfig()
    ensemble = EnsembleConfig()
    train.validate()
    ensemble.validate()
