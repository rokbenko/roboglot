"""The arm's time in a dry run: the mock's kind of clock, with the world stepped inside its sleeps.

`MockClock` (roboglot_lerobot.mock) is time that passes only when something sleeps on it, which
keeps still while a runner thinks (`lockstep`), so a busy machine cannot starve a segment and a
segment of many seconds costs no wall time. This clock is that, and each sleep also steps the world
to the time it wakes at, in the world's own steps of 20 ms, whatever the rate the loop sends at:
ten sends a second make five steps between two sends. The world takes its own lock for each step,
and a runner reading it from its own thread takes the same lock.

In a segment only the policy loop sleeps (`policy.loop.PolicyLoop._pace`): `manipulate` waits on
the segment's task and not on this clock, so the world moves exactly as far as the loop's ticks.
"""

from __future__ import annotations

import asyncio

from roboglot_caap.so101.dryrun.world import World


class WorldClock:
    """`real.Clock` over a world: `now()` is the arm's time, and `sleep` moves it on by what it was
    asked for and steps `world` up to it. `sleeps` keeps every sleep, in order, as `MockClock`'s
    does."""

    lockstep = True

    def __init__(self, world: World) -> None:
        self.world = world
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if seconds > 0:
            self.t += seconds
            self.world.run_to(self.t)
        await asyncio.sleep(0)  # a turn for whatever waits beside the loop


__all__ = ["WorldClock"]
