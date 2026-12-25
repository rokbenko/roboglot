"""Small general movements that the pilot chains, each a policy of its own (`body.py` says what one
is). To add one: a file here with its params, its card and its loop, and a line in `MOVEMENTS`."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from roboglot.verbs.registry import VerbContext, VerbResult
from roboglot_robolab.movements import (
    carry,
    feel,
    give,
    hop,
    lay_down,
    look_at,
    measure,
    press,
    pull,
    push,
    room,
    set_down,
    stand_up,
    swing,
    take,
    tip_over,
    travel,
    twist,
    wipe,
)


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
    Movement("room", room.CARD, room.room, room.Params, looks=True),
    Movement("look_at", look_at.CARD, look_at.look_at, look_at.Params),
    Movement("travel", travel.CARD, travel.travel, travel.Params),
    Movement("feel", feel.CARD, feel.feel, feel.Params),
    Movement("take", take.CARD, take.take, take.Params),
    Movement("carry", carry.CARD, carry.carry, carry.Params),
    Movement("set_down", set_down.CARD, set_down.set_down, set_down.Params),
    Movement("lay_down", lay_down.CARD, lay_down.lay_down, lay_down.Params),
    Movement("stand_up", stand_up.CARD, stand_up.stand_up, stand_up.Params),
    Movement("hop", hop.CARD, hop.hop, hop.Params),
    Movement("give", give.CARD, give.give, give.Params),
    Movement("swing", swing.CARD, swing.swing, swing.Params),
    Movement("tip_over", tip_over.CARD, tip_over.tip_over, tip_over.Params),
    Movement("push", push.CARD, push.push, push.Params),
    Movement("press", press.CARD, press.press, press.Params),
    Movement("wipe", wipe.CARD, wipe.wipe, wipe.Params),
    Movement("pull", pull.CARD, pull.pull, pull.Params),
    Movement("twist", twist.CARD, twist.twist, twist.Params),
)
