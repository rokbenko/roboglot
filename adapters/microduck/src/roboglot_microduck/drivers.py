"""What Roboglot sends a robot that one of its own drivers has: one rule, for every verb and call.

robotd can drive its duck beside its clients, or without any: its autonomous mode, its soccer, its
laser tracking and its follower (`upstream_api.STATE_AUTONOMOUS`, `STATE_SOCCER`, `STATE_LASER`,
`STATE_FOLLOW`). The drivers are of two kinds and so are the verbs, and this is the one place that
tells either apart.

* **A driver gives way, or it does not** (`OwnDriver.past`). robotd puts what a client asks of the
  legs before the dot, the ball and whatever the follower follows, and none of those three stands a
  seated duck up. Autonomous mode is a client like any other, fifty twists a second to Roboglot's
  ten, and gives way to nothing Roboglot sends.
* **A verb does what it was asked, as it was asked** (`AS_ASKED`), **or it looks first and goes by
  what it saw.** A walk for a second and a sit are of the first kind: nothing in them depends on
  where the head points, or on where the duck was a moment ago. A walk to a ball, a look round, a
  gaze and a kick at where the ball is are of the second, and between two of their steps the head
  or the legs are the driver's.

So while a driver that gives way has the robot, a verb of the first kind goes through and one of the
second is refused, or ended where it finds out. While one that does not has it, or a state frame
says something there that nobody can read, everything that moves the robot is refused, and a stop
alone goes out. A verb added to the family later is of the second kind until `AS_ASKED` names it,
and so is a call made outside any verb.

Where the rule is asked: as a verb starts (`verbs.conditions_for`), before every call that moves the
robot is written, and on every state frame that comes while a verb walks
(`transports.jsonrpc_unix`).
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Sequence
from contextvars import ContextVar
from typing import Any, NamedTuple

from roboglot.verbs.registry import Verb, VerbContext, VerbResult

AS_ASKED = frozenset({"move", "sit", "stand", "stand_up"})
"""The verbs that do what they were asked, as it was asked, and go by nothing they saw: they go past
a driver that gives way. `move` is the one a nudge, a preset and every alias of it come to. What
`sit` does is what halts a duck a dot, a ball or the follower walks, except in roller mode, where
robotd does not sit a duck from daemon-v0.25.0. `stand` and `stand_up` get it on its feet, which
none of the three does, and both say what has it then."""

_AS_ASKED: ContextVar[bool] = ContextVar("roboglot_microduck_as_asked", default=False)
"""Whether the verb running now is one of `AS_ASKED`. The executor runs each verb in a task of its
own, so it is that verb's alone, and no call made beside it goes out on it."""


class Driver(NamedTuple):
    """One of the robot's own drivers that has it, as a state frame says, or a frame that leaves it
    open whether one has, or every one of them a frame names, as one (`joined`).
    `extras.own_driver` carries it, field by field."""

    name: str
    """The key its frame says it under: `autonomous`, `soccer`, `laser` or `follow`, or the keys of
    every one a frame names, joined by `+`."""
    what: str
    """What has the robot, in the body's words (`OwnDriver.what`), or the value nobody can read."""
    past: str
    """What Roboglot can still do with a robot it has (`OwnDriver.past`), or nothing for one that
    gives way to nothing Roboglot sends."""
    end: str
    """What ends it, for whoever the pilot can ask (`OwnDriver.end`)."""
    sure: bool = True
    """False where the robot's state leaves it open whether it has the robot. Nothing goes past one
    like that."""

    @property
    def gives_way(self) -> bool:
        return bool(self.past)

    @property
    def said(self) -> str:
        """What has the robot, and what can be done about it: what a stop that does not end it
        answers with, a walk that is over, and doctor."""
        return ". ".join(part for part in (self.what, self.past, self.end) if part)

    def refusal(self, noun: str) -> str:
        """Why a verb, or a call, is refused while it has the robot, whose name is `noun`."""
        so = (
            "so Roboglot runs nothing that looks first or goes by what it saw"
            if self.gives_way
            else f"so Roboglot sends nothing that moves {noun}"
        )
        return self._replace(what=f"{self.what}, {so}").said


def joined(first: Driver, *others: Driver) -> Driver:
    """Every driver of the robot's own that one state frame names, in the order they are told in,
    as one that tells them all: ending one of them leaves the others driving the robot, so whoever
    is beside it has to hear of each, and of what ends each.

    Each is said in its own words and with its own end, as one answer: the names joined by `+`, what
    each is joined by `, and`, and what Roboglot can still do past them, which is nothing unless
    every one of them gives way, so that what is refused goes by the one that lets the least
    through. What they share is said once (`_said_once`). It is sure where any of them is, since
    the robot drives itself then, whatever else the frame leaves open."""
    if not others:
        return first
    each = (first, *others)
    every_one_gives_way = all(driver.gives_way for driver in each)
    return Driver(
        "+".join(driver.name for driver in each),
        ", and ".join(driver.what for driver in each),
        _said_once([driver.past for driver in each]) if every_one_gives_way else "",
        _said_once([driver.end for driver in each]),
        sure=any(driver.sure for driver in each),
    )


SENTENCE = ". "
"""What ends one sentence of a driver's words and starts the next: they are full sentences each,
joined as `Driver.said` joins its parts."""


def _said_once(parts: Sequence[str]) -> str:
    """The same kind of words of several drivers, what goes past each or what ends each, as one
    passage that says what they share once: the first sentence of each in turn, then the second of
    each, and so on, a sentence two of them share said once. The requests each end makes of whoever
    is with the robot open alike, `Ask whoever is with the duck to`, so the sentences whose words
    before their first ` to ` are the same are one sentence, at the place of the last of them, each
    request in the parts' order and after the first one's with `, and` and the rest of its words."""
    said: list[tuple[str, int]] = []
    rows = itertools.zip_longest(*(part.split(SENTENCE) for part in parts), fillvalue="")
    for row in rows:
        for index, sentence in enumerate(row):
            if sentence and all(sentence != other for other, _ in said):
                said.append((sentence, index))
    leads = [_lead(sentence) for sentence, _ in said]
    passage: list[str] = []
    for place, (sentence, _) in enumerate(said):
        lead = leads[place]
        if lead is None:
            passage.append(sentence)
            continue
        alike = [other for other, its in enumerate(leads) if its == lead]
        if place == alike[-1]:
            first, *rest = sorted((said[other] for other in alike), key=lambda pair: pair[1])
            passage.append(", and ".join([first[0], *(asks[len(lead) :] for asks, _ in rest)]))
    return SENTENCE.join(passage)


def _lead(sentence: str) -> str | None:
    """The words a request opens with, up to its first ` to `, or None for a sentence with none."""
    words, to, _ = sentence.partition(" to ")
    return f"{words} " if to else None


def goes_past(driver: Driver, *, asked: bool | None = None) -> bool:
    """Whether what a verb sends goes past `driver`: the verb is one of `AS_ASKED`, as `asked` says
    or, left out, as the verb making this very call is, and the driver gives way."""
    return driver.gives_way and (runs_as_asked() if asked is None else asked)


def runs_as_asked() -> bool:
    """Whether the verb making this very call is one of `AS_ASKED`."""
    return _AS_ASKED.get()


def as_asked(verb: Verb) -> Verb:
    """`verb`, one of `AS_ASKED`, as a robot of this family runs it. What it sends is marked for
    what it is, and where a driver it went past has the robot on its feet once it is over, its
    answer says so: the walk was made, and the duck is walking again."""

    @functools.wraps(verb.execute)
    async def run(ctx: VerbContext, params: Any) -> VerbResult:
        mark = _AS_ASKED.set(True)
        try:
            result = await verb.execute(ctx, params)
        finally:
            _AS_ASKED.reset(mark)
        # A transport that reads no such thing has no such attribute, a mock among them.
        driver = getattr(ctx.transport, "driver_on_its_feet", None)
        if not isinstance(driver, Driver) or not driver.gives_way:
            return result
        summary = f"{result.summary.removesuffix('.')}, and now {driver.said}"
        return result.model_copy(update={"summary": summary})

    return dataclasses.replace(verb, execute=run)
