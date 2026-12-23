"""Small general movements that the pilot chains, each a policy of its own (`body.py` says what one
is). To add one: a file here with its params, its card and its loop, and a line in `MOVEMENTS`."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from roboglot.verbs.registry import VerbContext, VerbResult
from roboglot_robolab.movements import feel, measure


@dataclass(frozen=True)
class Movement:
    name: str
    card: str
    run: Callable[[VerbContext, Any], Awaitable[VerbResult]]
    params: type[BaseModel]
    looks: bool = False
    """Whether it only looks: it moves nothing and costs no simulated time."""


MOVEMENTS = (
    Movement("measure", measure.CARD, measure.measure, measure.Params, looks=True),
    Movement("feel", feel.CARD, feel.feel, feel.Params),
)
