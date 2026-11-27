from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def resample_sequence(sequence: Sequence[np.ndarray], length: int) -> list[list[float]]:
    if not sequence:
        raise ValueError("A gesture recording must contain at least one frame.")
    if length < 1:
        raise ValueError("The target sequence length must be positive.")

    vectors = np.asarray(sequence, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError("Gesture frames must be one-dimensional embedding vectors.")
    if len(vectors) == 1:
        sampled = np.repeat(vectors, length, axis=0)
    else:
        positions = np.linspace(0, len(vectors) - 1, num=length)
        left = np.floor(positions).astype(int)
        right = np.minimum(left + 1, len(vectors) - 1)
        weights = (positions - left)[:, None]
        sampled = vectors[left] * (1 - weights) + vectors[right] * weights

    return sampled.tolist()


def dtw_distance(first: Sequence[Sequence[float]], second: Sequence[Sequence[float]]) -> float:
    """Return mean cosine distance along the lowest-cost DTW path."""
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or not len(a) or not len(b):
        raise ValueError("DTW inputs must be non-empty sequences of vectors.")
    if a.shape[1] != b.shape[1]:
        raise ValueError("Gesture embeddings have different dimensions.")

    a_norm = np.maximum(np.linalg.norm(a, axis=1), 1e-12)
    b_norm = np.maximum(np.linalg.norm(b, axis=1), 1e-12)
    local_cost = 1.0 - (a @ b.T) / np.outer(a_norm, b_norm)
    local_cost = np.clip(local_cost, 0.0, 2.0)

    costs = np.full((len(a) + 1, len(b) + 1), np.inf, dtype=np.float64)
    lengths = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    costs[0, 0] = 0.0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            previous = (
                (costs[i - 1, j], lengths[i - 1, j]),
                (costs[i, j - 1], lengths[i, j - 1]),
                (costs[i - 1, j - 1], lengths[i - 1, j - 1]),
            )
            best_cost, best_length = min(previous, key=lambda item: item[0])
            costs[i, j] = best_cost + local_cost[i - 1, j - 1]
            lengths[i, j] = best_length + 1

    return float(costs[-1, -1] / lengths[-1, -1])


def recognize(
    sequence: Sequence[Sequence[float]],
    templates: Mapping[str, Sequence[Sequence[Sequence[float]]]],
    threshold: float,
) -> tuple[str | None, float | None]:
    if not sequence or not templates:
        return None, None
    if not 0.0 <= threshold <= 2.0:
        raise ValueError("The similarity threshold must be between 0 and 2.")

    best_label: str | None = None
    best_distance = float("inf")
    for label, recordings in templates.items():
        for recording in recordings:
            distance = dtw_distance(sequence, recording)
            if distance < best_distance:
                best_label, best_distance = label, distance

    if best_distance > threshold:
        return None, best_distance
    return best_label, best_distance
