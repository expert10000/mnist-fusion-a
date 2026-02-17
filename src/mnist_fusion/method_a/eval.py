from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

from .ensemble import avg_logprob, majority_vote, two_level_fusion


def _accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct / len(y_true)


def _predict(
    model: Any, dataloader: Iterable[Any], device: str
) -> Dict[str, Any]:
    try:
        import torch
        from torch import nn
    except Exception as exc:  # pragma: no cover - dependency handling
        raise RuntimeError("torch is required for evaluation") from exc

    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    preds: List[int] = []
    log_probs: List[List[float]] = []
    targets: List[int] = []
    with torch.no_grad():
        for batch in dataloader:
            inputs, labels = batch
            inputs = inputs.to(device)
            labels = labels.to(device)
            logits = model(inputs)
            total_loss += float(criterion(logits, labels).item())
            lp = torch.log_softmax(logits, dim=1)
            pred = torch.argmax(lp, dim=1)
            preds.extend(pred.detach().cpu().tolist())
            log_probs.extend(lp.detach().cpu().tolist())
            targets.extend(labels.detach().cpu().tolist())
    loss = total_loss / max(1, len(targets))
    return {
        "loss": loss,
        "predictions": preds,
        "log_probs": log_probs,
        "targets": targets,
        "accuracy": _accuracy(targets, preds),
    }


def evaluate(
    models: Sequence[Any],
    dataloader: Iterable[Any],
    device: str,
    fusion: str = "majority_vote",
    two_level: bool = False,
    group_size: int = 1,
    tie_break: str = "avg_logprob",
) -> Dict[str, Any]:
    """Evaluate models and ensemble fusion metrics."""

    if fusion not in ("majority_vote", "avg_logprob"):
        raise ValueError("fusion must be 'majority_vote' or 'avg_logprob'")
    if group_size <= 0:
        raise ValueError("group_size must be > 0")

    results = [_predict(model, dataloader, device) for model in models]
    if not results:
        raise ValueError("models must not be empty")

    targets = results[0]["targets"]
    for res in results[1:]:
        if res["targets"] != targets:
            raise ValueError("All models must be evaluated on the same targets")

    preds_list = [res["predictions"] for res in results]
    log_probs_list = [res["log_probs"] for res in results]

    if fusion == "avg_logprob":
        fused = avg_logprob(log_probs_list)
    else:
        fused = majority_vote(preds_list, tie_break=tie_break, log_probs=log_probs_list)

    error_count = sum(1 for t, p in zip(targets, fused) if t != p)
    output: Dict[str, Any] = {
        "per_model": results,
        "ensemble": {
            "fusion": fusion,
            "accuracy": _accuracy(targets, fused),
            "error_count": error_count,
            "confusion_matrix": confusion_matrix(targets, fused, num_classes=len(log_probs_list[0][0])),
        },
    }

    if two_level:
        if len(models) % group_size != 0:
            raise ValueError("models length must be divisible by group_size for two_level")
        group_preds = [
            preds_list[i : i + group_size] for i in range(0, len(preds_list), group_size)
        ]
        group_log_probs = [
            log_probs_list[i : i + group_size]
            for i in range(0, len(log_probs_list), group_size)
        ]
        group_votes = [
            majority_vote(group, tie_break=tie_break, log_probs=group_log_probs[idx])
            for idx, group in enumerate(group_preds)
        ]
        final_votes = two_level_fusion(
            group_preds, tie_break=tie_break, group_log_probs=group_log_probs
        )
        final_error_count = sum(1 for t, p in zip(targets, final_votes) if t != p)
        output["two_level"] = {
            "group_size": group_size,
            "group_accuracies": [_accuracy(targets, gv) for gv in group_votes],
            "accuracy": _accuracy(targets, final_votes),
            "error_count": final_error_count,
            "confusion_matrix": confusion_matrix(
                targets, final_votes, num_classes=len(log_probs_list[0][0])
            ),
        }
    return output


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> List[List[int]]:
    """Compute confusion matrix (placeholder)."""

    if num_classes <= 0:
        raise ValueError("num_classes must be > 0")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for true_label, pred_label in zip(y_true, y_pred):
        if not (0 <= true_label < num_classes):
            raise ValueError("y_true contains label out of range")
        if not (0 <= pred_label < num_classes):
            raise ValueError("y_pred contains label out of range")
        matrix[true_label][pred_label] += 1
    return matrix
