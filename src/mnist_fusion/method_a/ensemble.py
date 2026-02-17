from __future__ import annotations

from collections import Counter
from typing import List, Optional, Sequence


def _avg_logprob_scores(
    log_probs: Sequence[Sequence[Sequence[float]]],
) -> List[List[float]]:
    if not log_probs:
        raise ValueError("log_probs must not be empty")
    num_samples = len(log_probs[0])
    if any(len(p) != num_samples for p in log_probs):
        raise ValueError("all log_prob lists must have the same length")

    scores: List[List[float]] = []
    for idx in range(num_samples):
        sums: List[float] = []
        for model_probs in log_probs:
            if not sums:
                sums = [0.0 for _ in range(len(model_probs[idx]))]
            for cls_idx, value in enumerate(model_probs[idx]):
                sums[cls_idx] += float(value)
        scores.append(sums)
    return scores


def majority_vote(
    predictions: Sequence[Sequence[int]],
    tie_break: str = "first",
    log_probs: Optional[Sequence[Sequence[Sequence[float]]]] = None,
) -> List[int]:
    """Majority vote over model predictions."""

    if not predictions:
        raise ValueError("predictions must not be empty")
    num_samples = len(predictions[0])
    if any(len(p) != num_samples for p in predictions):
        raise ValueError("all prediction lists must have the same length")
    if tie_break not in ("first", "avg_logprob"):
        raise ValueError("tie_break must be 'first' or 'avg_logprob'")
    avg_scores = _avg_logprob_scores(log_probs) if log_probs is not None else None

    fused: List[int] = []
    for idx in range(num_samples):
        counts = Counter(pred[idx] for pred in predictions)
        best_count = max(counts.values())
        candidates = [label for label, count in counts.items() if count == best_count]
        if len(candidates) == 1:
            fused.append(candidates[0])
            continue
        if tie_break == "avg_logprob" and avg_scores is not None:
            scores = avg_scores[idx]
            best = max(candidates, key=lambda label: scores[label])
            fused.append(best)
        else:
            fused.append(min(candidates))
    return fused


def avg_logprob(log_probs: Sequence[Sequence[Sequence[float]]]) -> List[int]:
    """Average log-probabilities and select argmax."""

    scores = _avg_logprob_scores(log_probs)
    fused: List[int] = []
    for sums in scores:
        best = max(range(len(sums)), key=sums.__getitem__)
        fused.append(best)
    return fused


def two_level_fusion(
    group_predictions: Sequence[Sequence[Sequence[int]]],
    tie_break: str = "avg_logprob",
    group_log_probs: Optional[Sequence[Sequence[Sequence[Sequence[float]]]]] = None,
) -> List[int]:
    """Two-level fusion across groups."""

    if not group_predictions:
        raise ValueError("group_predictions must not be empty")
    if tie_break not in ("avg_logprob", "first"):
        raise ValueError("tie_break must be 'avg_logprob' or 'first'")

    group_votes: List[List[int]] = []
    group_vote_log_probs: List[List[List[float]]] = []
    for idx, group in enumerate(group_predictions):
        log_probs = None
        if group_log_probs is not None:
            log_probs = group_log_probs[idx]
            group_vote_log_probs.append(_avg_logprob_scores(log_probs))
        group_votes.append(majority_vote(group, tie_break=tie_break, log_probs=log_probs))

    if tie_break == "avg_logprob" and group_log_probs is not None:
        return majority_vote(
            group_votes, tie_break=tie_break, log_probs=group_vote_log_probs
        )
    return majority_vote(group_votes, tie_break="first")
