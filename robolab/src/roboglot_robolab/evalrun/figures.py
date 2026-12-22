"""The few figures everything here is told in."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

Z95 = 1.959963984540054
"""The normal distribution's 97.5% point, for an interval that holds 95%."""


def wilson(successes: int, total: int, z: float = Z95) -> tuple[float, float]:
    """The Wilson score interval of a share. Of nothing it is everything, 0 to 1."""
    if total <= 0:
        return 0.0, 1.0
    if not 0 <= successes <= total:
        raise ValueError(f"{successes} of {total} is no share")
    p = successes / total
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    middle = p + z * z / (2 * total)
    scale = 1 + z * z / total
    return max(0.0, (middle - spread) / scale), min(1.0, (middle + spread) / scale)


def percentile(values: Sequence[float], share: float) -> float:
    """The value below which `share` of them lie, on the straight line between the two nearest
    ranks, as numpy's `percentile` gives it."""
    if not values:
        raise ValueError("no values")
    ranked = sorted(values)
    at = share * (len(ranked) - 1)
    low = math.floor(at)
    high = min(low + 1, len(ranked) - 1)
    return ranked[low] + (ranked[high] - ranked[low]) * (at - low)


def mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0


def many(count: int, what: str) -> str:
    """`1 task`, `2 tasks`."""
    return f"{count} {what}{'' if count == 1 else 's'}"


def in_words(counts: Mapping[str, int]) -> str:
    """`2 engine died, 1 row lost`, the most frequent first."""
    ranked = sorted(counts.items(), key=lambda one: -one[1])
    return ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in ranked)


__all__ = ["in_words", "many", "mean", "percentile", "wilson"]
