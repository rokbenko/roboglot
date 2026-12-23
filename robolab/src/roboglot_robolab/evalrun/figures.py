"""The few figures everything here is told in."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

NAMED = 5
"""How many of something a line names before it counts the rest. `--json` names all of them."""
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


def sign_test(less: int, more: int) -> float:
    """How often chance alone sends that many pairs at least as unevenly one way, where each goes
    either way as easily: the exact sign test, two-sided. Of pairs that one side alone won it is
    McNemar's exact test."""
    total = less + more
    tail = sum(math.comb(total, k) for k in range(min(less, more) + 1))
    return min(1.0, 2 * tail / 2**total)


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


def cut_short(chains: Iterable[Mapping[str, Any]]) -> int:
    """How many chains of verbs a step ended that was not done, by a session's account of them. One
    that the end of the episode ended is none of these: it mostly did what it was for."""
    return sum(not (chain["done"] or chain.get("over")) for chain in chains)


def many(count: int, what: str) -> str:
    """`1 task`, `2 tasks`."""
    return f"{count} {what}{'' if count == 1 else 's'}"


def named(which: Sequence[str]) -> str:
    """The first of them by name, and how many more there are."""
    more = [f"{len(which) - NAMED:,} more"] if len(which) > NAMED else []
    return ", ".join([*which[:NAMED], *more])


def in_words(counts: Mapping[str, int]) -> str:
    """`2 engine died, 1 row lost`, the most frequent first."""
    ranked = sorted(counts.items(), key=lambda one: -one[1])
    return ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in ranked)


__all__ = ["in_words", "many", "mean", "named", "percentile", "sign_test", "wilson"]
