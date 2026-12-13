"""The family's verbs: one per behaviour a robot of it ships, and a body takes the ones it has.

Each maps to an intent the transport understands (and, on hardware, to a VERIFIED upstream
method; see `roboglot_microduck/upstream_api.py`). These are the 0.3 built-ins that are not core
verbs, moved here unchanged, plus the Microduck's `say`: upstream has seven duck sounds and
no TTS, so text is mapped to the tone that fits the mood.

Each function takes the `Body` it speaks for first, and `verbs_for` and `conditions_for` bind it,
so a line a pilot acts on names the robot it is about, and two robots of the family cannot drift
apart in what a verb does. The names below the functions are the Microduck's.
"""

from __future__ import annotations

import dataclasses
import math
from functools import cache, partial
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from roboglot.safety import WHILE_PAUSED
from roboglot.transport.base import Intent, RobotState
from roboglot.verbs.core import CORE, SayParams, _ended_by, _waited_out, send_or_fail
from roboglot.verbs.registry import STOPPED, NoParams, Precondition, Verb, VerbContext, VerbResult
from roboglot.verbs.watch import HeadSpec, watch_verb
from roboglot_microduck import upstream_api as up
from roboglot_microduck.body import KICK_SKILLS, MICRODUCK, SIT_TOGGLE, Body
from roboglot_microduck.drivers import AS_ASKED, Driver, as_asked

MICRODUCK_HEAD = HeadSpec(
    # `gaze`'s own `left` and `right`, half the 90 its `bearing_deg` may ask for.
    yaw_deg=45.0,
    # Up as far as `gaze`'s `up` goes (atan 0.25), and down as far as robotd's own glances tilt it,
    # 0.2 rad (`up.IDLE_HEAD`). Wider than `gaze` downward, and nothing more until a duck is
    # measured: nobody has commanded a real Microduck's head further than either.
    pitch_up_deg=14.0,
    pitch_down_deg=11.5,
    step_yaw_deg=15.0,
    step_pitch_deg=8.0,
    # About 0.3 s for the head to get there, and 0.1 s more because mediad's PNG carries no
    # capture time, so a frame is taken for after the move only once its request is.
    settle_s=0.4,
    # Sent again at half of robotd's wait before it counts the duck still and glances
    # (`up.IDLE_HEAD`), as the transport holds a gaze (`GAZE_HOLD_S`). Against a robotd whose own
    # drivers take the head a second after a client's last word on it, the transport's hold of each
    # look goes out in between (`SHARED_GAZE_HOLD_S`).
    hold_s=up.IDLE_AFTER_S / 2,
    idle_after_s=up.IDLE_AFTER_S,
    source=(
        "gaze's own reach and robotd's idle glances, until a Microduck's head is measured "
        f"(up.IDLE_HEAD, read {up.READ_ON})"
    ),
)
"""The Microduck's head as `watch` holds it: starting values, until a duck is measured."""


class KickParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    leg: Literal["left", "right"] = Field(default="right", description="Which leg kicks.")


class QuackParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(
        default=None,
        max_length=200,
        description="What to say. The robot only has duck sounds; text is mapped to a tone.",
    )


GazeDirection = Literal["center", "left", "right", "up", "down"]


class GazeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    direction: GazeDirection = Field(default="center", description="Where to point the head.")
    bearing_deg: float | None = Field(
        default=None,
        ge=-90,
        le=90,
        description="Optional exact bearing (+ = left). Overrides direction.",
    )


# ── preconditions the manifest references by name ───────────────────────────────────────


def _blind(state: RobotState) -> bool:
    """True when nothing is reporting falls, so `state.fallen` is silence and not a verdict.

    `fall_detection` is absent on the backend that always knows (the mock), and
    False on a real robot whose state stream has stopped or never started.
    """
    return state.extras.get("fall_detection") is False


def _why_unknown(state: RobotState) -> str:
    """` (why)`, to follow the word `unknown`, when the transport said why posture is unknown;
    otherwise nothing. Only `jsonrpc` says, in `posture_reason`."""
    why = state.extras.get("posture_reason") if state.posture == "unknown" else None
    return f" ({why})" if why else ""


def _held(body: Body, state: RobotState) -> str | None:
    """Why nothing may move a duck that is in somebody's hands, or None when it is not.

    Read before `fallen` everywhere. A duck held at an angle reads as fallen, and "fallen"
    points the pilot at `stand_up`, which asks the policy to drive legs a person is holding.
    Only a robot whose pick-up detector says so sets `picked_up` (`jsonrpc`); every other
    backend leaves it out, which reads as nobody holding the duck, as it always has.
    """
    if state.extras.get("picked_up") is True:
        noun = body.words.noun
        return f"somebody is holding {noun}, and nothing that moves it is sent until it is down"
    return None


def _unread(state: RobotState) -> str | None:
    """Why the robot's own safety flags cannot be read just now, or None when they can. Only
    `jsonrpc` says, in `safety_unread`: a flag its peer sent that is neither a JSON boolean nor
    null, which also makes posture `unknown`, so every verb that walks refuses on it."""
    unread = state.extras.get("safety_unread")
    return str(unread) if unread else None


def _own_driver(state: RobotState) -> Driver | None:
    """Which of the robot's own drivers has it, as the state says, or None when none has. Only
    `jsonrpc` says, in `own_driver`: robotd's autonomous mode, its soccer, its laser tracking and
    its follower each drive the duck with no client, or beside them (`up.STATE_AUTONOMOUS`,
    `up.STATE_SOCCER`, `up.STATE_LASER`, `up.STATE_FOLLOW`), and the label goes on saying `walk`
    while they do."""
    driver = state.extras.get("own_driver")
    return Driver(**driver) if isinstance(driver, dict) else None


def _driven(body: Body, state: RobotState) -> str | None:
    """Why nothing that moves the robot is sent while a driver of its own that gives way to nothing
    has it, or None when none has (`drivers`).

    It is read after being held, which comes before everything, and before a fall and a posture.
    A duck in autonomous mode gets itself up, sits itself down and stands itself up again, so
    `run stand_up first` or `run stand first` would send a pilot into the middle of that. Every
    verb that moves the robot is refused on it and not only a walk: `sit_toggle` cannot be aimed
    while the duck's own brain sends it as well, and a kick or a scoop would go out from wherever
    its own mind had taken the duck. A `stop` is refused by nothing, and what only speaks goes on.

    A dot, a ball or the follower does none of that to the posture, so a duck one of them has is
    told by it like any other, and what those three keep a verb from is asked after it
    (`_not_driven`)."""
    driver = _own_driver(state)
    if driver is None or driver.gives_way:
        return None
    return driver.refusal(body.words.noun)


def _not_driven(body: Body, state: RobotState) -> str | None:
    """Why a verb that looks first or goes by what it saw does not start while one of the robot's
    own drivers has it, or None when none has. Every verb that moves the robot asks it but those
    that do what they were asked, as it was asked (`drivers.AS_ASKED`), beside what the manifest
    names for it and after that (`implementations_for`)."""
    driver = _own_driver(state)
    return None if driver is None else driver.refusal(body.words.noun)


def _walk_held(state: RobotState) -> str | None:
    """Why a walk is held back for a verb that is still running, or None when none is.

    `jsonrpc` holds `robot.move` back for a verb that was walking when the duck stopped standing
    or robotd stopped taking its twists, until that verb stops, and says so in `move_hold`. The
    duck may be standing again by then, and posture reads `unknown` for as long, so the refusal
    names the hold rather than a posture nobody could tell."""
    hold = state.extras.get("move_hold")
    if not hold:
        return None
    return f"a verb that was walking is still running, and Roboglot holds its walk back ({hold})"


def _answering_a_fall(body: Body, state: RobotState) -> str | None:
    """What the robot's own answer to a fall is doing with it, or None when it has none.

    A robotd whose `limp_fall` is on, as it is by default again from daemon-v0.16.2, takes a
    falling duck off its policy, lets it land limp, ramps it to its standing pose and only then
    hands it back (`up.LIMP_FALL`), and it labels every tick of that with one of two labels. The
    label is read whatever the posture says, since a duck that has landed reads `fallen` before
    any label is looked at. safety.limp is true on the first half's ticks and on no others, so
    the label covers it too. The mock never reports either label."""
    if state.policy not in up.LIMP_FALL_LABELS:
        return None
    return f"policy {state.policy!r}: {body.not_standing[state.policy]}"


def _not_fallen(body: Body, state: RobotState) -> str | None:
    noun = body.words.noun
    if _blind(state):
        return f"nothing is reporting falls, so Roboglot cannot tell whether {noun} is upright"
    if (held := _held(body, state)) is not None:
        return held
    if (unread := _unread(state)) is not None:
        # The flag nobody can read may be the one saying somebody holds it, which `_held` reads
        # only from a boolean. `gaze` and `watch` stand on this, and turned the head on one.
        return f"{unread}, so Roboglot cannot tell whether somebody is holding {noun}"
    if (driven := _driven(body, state)) is not None:
        return driven
    return f"{noun} has fallen; run stand_up first" if state.fallen else None


def _standing(body: Body, state: RobotState) -> str | None:
    """Standing, and known to be: `unknown` refuses, where it used to pass.

    The mock always knows its posture. On a real robot `unknown` is
    everything Roboglot cannot vouch for, a duck mid-skill, rising off its seat, limp, or
    reporting a policy label Roboglot has never read, and the transport says which in
    `posture_reason`, so the refusal can too.
    """
    noun = body.words.noun
    if _blind(state):
        return f"nothing is reporting posture, so Roboglot cannot tell whether {noun} is standing"
    if (held := _held(body, state)) is not None:
        return held
    # a flag nobody can read may say that somebody holds it, which the posture below quotes
    if _unread(state) is None and (driven := _driven(body, state)) is not None:
        return driven
    if state.fallen or state.posture == "fallen":
        return f"{noun} has fallen; run stand_up first"
    if state.posture == "sitting":
        return f"{noun} is sitting; run stand first"
    if state.posture == "unknown" and (walk := _walk_held(state)) is not None:
        return f"{walk}; wait for it to end"
    if state.posture == "unknown":
        return f"posture is unknown{_why_unknown(state)}, so Roboglot cannot tell it is standing"
    return None


def conditions_for(body: Body) -> dict[str, Precondition]:
    """The two preconditions a manifest of this family names, in that body's words."""
    return {"not_fallen": partial(_not_fallen, body), "standing": partial(_standing, body)}


def microduck_conditions() -> dict[str, Precondition]:
    return conditions_for(MICRODUCK)


# ── the verbs ───────────────────────────────────────────────────────────────────────────


async def _sit_toggle(
    body: Body, ctx: VerbContext, want: Literal["sitting", "standing"]
) -> VerbResult:
    """One upstream toggle, so posture is the only thing telling `sit` and `stand` apart.

    Upstream has `sit_toggle` and nothing that means "sit" or "stand" on its own: which way the
    robot goes is decided by which way it is currently facing. Firing it without reading posture
    is therefore a coin flip, and the losing side is `stand` sitting a standing duck down and
    reporting success. Refuse instead — a toggle nobody can aim is not a verb.
    """
    state = await ctx.transport.get_state()
    if state.posture == want:
        return VerbResult.success(f"already {want}")
    if state.posture == "unknown":
        return VerbResult.fail(
            f"cannot {('sit', 'stand')[want == 'standing']}: posture is unknown"
            f"{_why_unknown(state)}, and {body.words.sit_unknown}"
        )
    if (fail := await send_or_fail(ctx, Intent.do(SIT_TOGGLE))) is not None:
        return fail
    if (why := await _waited_out(ctx, 2.0)) is not None:
        stopped = f"the robot plays out the toggle it was sent, on its way to {want}"
        return await _ended_by(ctx, ("sit", "stand")[want == "standing"], why, stopped)
    state = await ctx.transport.get_state()
    if state.posture == want:
        return VerbResult.success(f"now {want}")
    return VerbResult.fail(
        f"asked to be {want} but posture is {state.posture}{_why_unknown(state)}"
    )


async def _sit(body: Body, ctx: VerbContext, _: NoParams) -> VerbResult:
    return await _sit_toggle(body, ctx, "sitting")


async def _stand(body: Body, ctx: VerbContext, _: NoParams) -> VerbResult:
    return await _sit_toggle(body, ctx, "standing")


async def kick(ctx: VerbContext, p: KickParams) -> VerbResult:
    """Says that the kick was sent and played out, and nothing of the ball: no body reports
    whether the ball moved, so a pilot looks again with a fresh frame or asks a person."""
    ack = await ctx.transport.send_intent(Intent.do(KICK_SKILLS[p.leg]))
    if not ack.accepted:
        return VerbResult.fail(f"kick missed or refused: {ack.reason or 'no reason given'}")
    if (why := await _waited_out(ctx, 1.5)) is not None:
        stopped = f"the robot plays out the kick it was sent with its {p.leg} leg"
        return await _ended_by(ctx, "kick", why, stopped)
    return VerbResult.success(f"kicked with {p.leg} leg")


async def grab(ctx: VerbContext, _: NoParams) -> VerbResult:
    if (fail := await send_or_fail(ctx, Intent.do("ground_pick"))) is not None:
        return fail
    if (why := await _waited_out(ctx, 3.0)) is not None:
        stopped = "the robot plays out the scoop it was sent, and nothing has read the beak"
        return await _ended_by(ctx, "grab", why, stopped)
    state = await ctx.transport.get_state()
    if state.holding:
        return VerbResult.success("scooped something up — it is in the beak", holding=True)
    return VerbResult.fail(
        "scooped at the floor but the beak is empty; reposition and retry", holding=False
    )


STAND_UP_POLL_S = 0.25
"""How often `stand_up` reads the duck while it waits for it to stand."""

STAND_UP_WAIT_S = 10.0
"""How long `stand_up` waits for the duck to read as standing after its request, on a robot that
does nothing of its own about a stand-up that stalls: well past the about 2.1 s robotd's own answer
to a fall takes by default (`up.LIMP_FALL`). How long the policy then takes to get a duck up nobody
has measured under Roboglot, which is why the verb reads the duck as it goes rather than once at a
guessed moment. On a robotd that tries again by itself, from daemon-v0.21.0, the wait is as long as
all of its tries can take (`GetUp.within_s`), since a duck judged in the middle of them may be up a
second later."""

STAND_UP_SLACK_S = 5.0
"""How much longer than its wait `stand_up` may take before its own timeout ends it: the state it
reads first, the request and the last reading, which robotd has the transport's two seconds each to
answer and answers at once."""

PARKED_LABEL = "held"
"""What robotd calls a duck it has parked, as it does any duck that nothing drives
(`up.STAND_UP_WATCH`, `up.POLICY_LABELS_NOT_DRIVEN`)."""

POSED_LABEL = "limp_pose"
"""What robotd calls a duck it is ramping to its standing pose, which it does to every duck it parks
before it parks it (`up.STAND_UP_WATCH`)."""


def _filter_settled(state: RobotState) -> bool:
    """Whether the robot's orientation filter has settled, as far as its health says
    (`up.ROBOT_HEALTH`), without which robotd starts no policy. One that does not say has."""
    health = state.extras.get("health")
    imu = health.get("imu") if isinstance(health, dict) else None
    return not (isinstance(imu, dict) and imu.get("ready") is False)


def _parked(state: RobotState, asked: RobotState) -> int | None:
    """Which run of `held` a reading is in, where robotd has parked the duck in it, or None where it
    has not: `asked` is the reading the request went out on.

    robotd says `held` of every tick nothing drives, and a duck it has given up on is only one of
    those. A policy somebody switched off is another, which is what Start on a gamepad does, and the
    request itself starts it again. So is one that has not started yet, because the orientation
    filter has not settled, and it starts by itself. What came before tells them apart. robotd ramps
    a duck to its standing pose before it parks it, so a `held` that follows `limp_pose` is a parked
    duck. And a parked duck's policy is enabled already, so the request changes nothing for it: a
    `held` that was there at the request and goes on through it is a parked one as well, unless the
    filter is what it waits for. Called parked after a second of any `held` there was, a duck about
    to stand up by itself was one somebody should take hold of."""
    run = state.extras.get("policy_run")
    if state.policy != PARKED_LABEL or not isinstance(run, dict):
        return None
    goes_on = run == asked.extras.get("policy_run") and _filter_settled(state)
    return run.get("number") if run.get("after") == POSED_LABEL or goes_on else None


def _upright(body: Body, state: RobotState) -> bool:
    """Whether a reading says the robot stands, and can be believed: something reports falls,
    nobody holds it, it has not fallen, and posture reads `standing`, which on `jsonrpc` is a
    fresh frame whose label is `walk` or `stand` and whose walk nothing holds back. On a robotd
    that tells a stand-up that worked by a measure of its own, that has to say so too
    (`extras.upright`): a duck lying on its front is not `fallen`, and reads `walk`."""
    return (
        not _blind(state)
        and _held(body, state) is None
        and not state.fallen
        and state.posture == "standing"
        and state.extras.get("upright") is not False
    )


async def _stand_up(body: Body, ctx: VerbContext, _: NoParams) -> VerbResult:
    """Ask the robot's policy to drive again, for a duck that is down and that nobody holds.

    `robot.enable` is policy execution rather than a flag, and upstream says it can bring a
    limp robot up as a side effect of being asked to drive, so it is motion, and the state is
    read before it goes out instead of only after. A duck in somebody's hands is refused first:
    held at an angle it reads as fallen, which is the very duck this verb is for, and enabling
    the policy then drives legs a person is holding. A duck already standing is told so and sent
    nothing. One upright on its seat is pointed at `stand`, the toggle that gets it up, which
    enabling the policy is not. A duck nothing reports on is refused too, since nobody can see
    whether it is held. Before the request goes out, two more are refused. One on a robot that
    does not report being held at all: a robotd from before its pick-up detector leaves
    `safety.picked_up` out of every frame, and an unknown pick-up is refused here as an unknown
    posture is refused a walk, where it used to read as nobody holding the duck. And one while a
    walk is held back for a verb still running, since the duck reads `unknown` for that while
    it may well be standing. A fallen duck, and one whose posture is `unknown` for any other
    reason, gets the request, and afterwards only a duck that reads standing is called upright.

    After the request the duck is read every `STAND_UP_POLL_S`, and nothing more is sent. It is
    called upright the moment a reading says it stands (`_upright`), and the wait ends at once on
    a duck somebody picks up, one that its own brain takes or one nothing reports on. A dot or a
    ball gets no duck up and keeps none down, so neither is asked about here, before the request or
    in the wait (`_driven`). It used to be read once, three seconds after the request, and a duck
    still down then was told it may need a hand even while the policy was getting it up. The wait
    is timed by the transport's clock, since
    a slow link stretches a read and a count of polls would then run past what the verb said it
    waited. Only once it is over is a duck that never stood judged: one that the robot's own answer
    to a fall still has (`_answering_a_fall`) is told so, and to run the verb again in a moment,
    since robotd hands the duck back to its policy once it has posed it, and one still down is told
    it may need a hand. A safety flag that cannot be read ends it as well, before the request and
    after, since nothing then says whether legs that may be in somebody's hands are being driven.

    How long the wait is depends on what the robot does of its own. A robotd from daemon-v0.21.0
    gives the policy three seconds, and if the duck is not up poses it and hands it over again,
    three times, and then parks it (`Body.get_up`, `up.STAND_UP_WATCH`). Ten seconds end in the
    middle of that, where a duck the last try was getting up was told it may need a hand, and one
    robotd had parked was told of a posture nobody could tell, and nothing of the hand it needed.
    The wait there lasts as long as all of it can (`GetUp.within_s`, 16.5 s), and ends sooner on a
    duck robotd has parked (`_parked`), once every reading of a whole second has said so, which is
    also how long robotd itself waits before it hands back a duck somebody stood on its feet. A
    duck nothing drives for any other reason is waited for like one that is still down. A robotd
    from before this is waited for and judged exactly as it was.
    """
    words = body.words
    state = asked_on = await ctx.transport.get_state()
    if (held := _held(body, state)) is not None:
        return VerbResult.fail(f"cannot stand_up: {held}")
    if _blind(state):
        return VerbResult.fail(
            f"cannot stand_up: nothing is reporting whether {words.noun} is down or in somebody's "
            f"hands, so Roboglot will not {words.ask}"
        )
    if (unread := _unread(state)) is not None:
        return VerbResult.fail(f"cannot stand_up: {unread}, so Roboglot will not {words.ask}")
    if state.posture == "standing" and state.extras.get("upright") is not False:
        return VerbResult.success("already upright")
    if (driven := _driven(body, state)) is not None:
        # robotd's autod gets its duck up itself: it cuts the policy for two seconds, so that the
        # duck settles, and gives it back, which a request in the middle of that would do too soon
        return VerbResult.fail(f"cannot stand_up: {driven}")
    if state.posture == "sitting":
        return VerbResult.fail(f"{words.noun} is upright and seated: run stand")
    if (walk := _walk_held(state)) is not None:
        return VerbResult.fail(f"cannot stand_up: {walk}; wait for it to end")
    if state.extras.get("pickup_detection") is False:
        # `jsonrpc` alone says this, from a fresh frame that has no `safety.picked_up`
        return VerbResult.fail(words.no_pickup)
    if (fail := await send_or_fail(ctx, Intent.enable(True))) is not None:
        return fail
    get_up = body.get_up if state.extras.get("retries_stand_up") is True else None
    wait_s = STAND_UP_WAIT_S if get_up is None else get_up.within_s
    asked = ctx.transport.now()
    parked, since = None, 0.0  # the run of `held` robotd has the duck parked in, and since when
    while True:
        await ctx.transport.sleep(STAND_UP_POLL_S)
        if ctx.interrupted() == STOPPED:
            what = "this stopped waiting for it to get up"
            return await _ended_by(ctx, "stand_up", STOPPED, what)
        state = await ctx.transport.get_state()
        waited = ctx.transport.now() - asked
        if _blind(state):
            # Reporting "upright" here is how a face-down duck used to pass: nothing was
            # reporting falls, so `fallen` was False, so this said it worked.
            return VerbResult.fail(f"{words.asked}, but nothing reports whether it is upright")
        if (held := _held(body, state)) is not None:
            return VerbResult.fail(f"{words.asked}, but {held}")
        if (unread := _unread(state)) is not None:
            return VerbResult.fail(f"{words.asked}, but {unread}")
        if (driven := _driven(body, state)) is not None:
            return VerbResult.fail(f"{words.asked}, but {driven}")
        if _upright(body, state):
            return VerbResult.success(f"upright after {waited:.1f} s", waited_s=round(waited, 2))
        if get_up is not None:
            run = _parked(state, asked_on)
            if run is None or run != parked:
                parked, since = run, waited
            elif waited - since >= up.STAND_UP_RESUME_S:
                return VerbResult.fail(get_up.parked.format(waited=f"{waited:.0f}"))
        if waited >= wait_s:
            break
    if (fall := _answering_a_fall(body, state)) is not None:
        # Read before `fallen`, which a duck robotd is posing on the floor reads too. robotd has
        # not handed it back to the policy yet, so it is too soon to say whether it gets up.
        still = words.fall if get_up is None else get_up.still
        return VerbResult.fail(still.format(fall=fall, waited=f"{waited:.0f}"))
    if state.fallen or state.extras.get("upright") is False:
        return VerbResult.fail(words.down.format(waited=f"{waited:.0f}"))
    # Never standing by now, or the wait above would have said so.
    return VerbResult.fail(
        f"{words.asked}, and {waited:.0f} s later posture is {state.posture}{_why_unknown(state)}"
    )


def quack_tag_for(text: str | None) -> str:
    """Upstream has seven duck sounds and no TTS. Pick the one that fits the mood."""
    if not text:
        return "chirp"
    t = text.lower()
    if any(w in t for w in ("hello", "hi ", "hi!", "hey", "greet")):
        return "greet"
    if "?" in t:
        return "inquire"
    if any(w in t for w in ("alarm", "intruder", "stop!", "warning", "alert")):
        return "alarm"
    if any(w in t for w in ("yay", "whee", "wooo", "success", "did it", "got it")):
        return "wheee"
    if any(w in t for w in ("hmm", "sad", "sorry", "oh no")):
        return "coo"
    if "!" in t:
        return "peck"
    return "chirp"


async def quack(ctx: VerbContext, p: QuackParams) -> VerbResult:
    tag = quack_tag_for(p.text)
    if (fail := await send_or_fail(ctx, Intent.sound(tag, p.text))) is not None:
        return fail
    shown = f" ({p.text!r})" if p.text else ""
    return VerbResult.success(f"quacked [{tag}]{shown}", tag=tag, text=p.text)


async def say(ctx: VerbContext, p: SayParams) -> VerbResult:
    """The Microduck's `say`: the same seven tones as `quack`, text required."""
    tag = quack_tag_for(p.text)
    if (fail := await send_or_fail(ctx, Intent.sound(tag, p.text))) is not None:
        return fail
    return VerbResult.success(f"said {p.text!r} as [{tag}]", tag=tag, text=p.text)


async def gaze(ctx: VerbContext, p: GazeParams) -> VerbResult:
    bearing = p.bearing_deg
    pitch = 0.0
    if bearing is None:
        bearing = {"center": 0.0, "left": 45.0, "right": -45.0, "up": 0.0, "down": 0.0}[p.direction]
        pitch = {"up": 0.25, "down": -0.15}.get(p.direction, 0.0)
    rad = math.radians(bearing)
    point = (math.cos(rad), math.sin(rad), pitch)
    if (fail := await send_or_fail(ctx, Intent.look(*point))) is not None:
        return fail
    return VerbResult.success(
        f"looking {p.direction if p.bearing_deg is None else f'{bearing:+.0f}°'}"
    )


_WATCH = watch_verb(MICRODUCK_HEAD)


def _fitted(body: Body, verb: Verb) -> Verb:
    """`verb` as this body runs it while one of its own drivers may have it, by the kind it is
    (`drivers`): one that does what it was asked goes past a driver that gives way, one that moves
    nothing goes on whatever has the robot, and any other, one added later among them, does not
    start while a driver has it."""
    if verb.name in AS_ASKED:
        return as_asked(verb)
    if verb.name in WHILE_PAUSED:
        return verb
    alone = partial(_not_driven, body)
    return dataclasses.replace(verb, preconditions=[*verb.preconditions, alone])


@cache
def verbs_for(body: Body) -> dict[str, Verb]:
    """The family's verbs this body has, in the family's order, which is the order its manifest
    declares them in, each speaking for it. One dict per body, shared: copy it to change it."""
    words = body.words
    family = (
        Verb("sit", "Sit down.", partial(_sit, body), NoParams, timeout_s=10),
        Verb("stand", "Stand up from sitting.", partial(_stand, body), NoParams, timeout_s=10),
        Verb(
            "kick",
            words.kick_text,
            kick,
            KickParams,
            timeout_s=10,
            done_condition=words.kick_done,
        ),
        Verb(
            "grab",
            "Scoop at the floor with the beak (open-loop). Works only with the object right "
            "under the beak.",
            grab,
            NoParams,
            timeout_s=10,
            done_condition="the scoop finished; the result says whether the beak holds something.",
        ),
        Verb(
            "stand_up",
            words.stand_up_text,
            partial(_stand_up, body),
            NoParams,
            timeout_s=STAND_UP_SLACK_S
            + (STAND_UP_WAIT_S if body.get_up is None else body.get_up.within_s),
        ),
        Verb(
            "quack",
            "Make a duck sound, optionally with text (mapped to a tone).",
            quack,
            QuackParams,
            timeout_s=5,
        ),
        Verb(
            "gaze", "Point the head in a direction or at a bearing.", gaze, GazeParams, timeout_s=5
        ),
        Verb(
            "say",
            "Say something: the text is mapped to one of the robot's seven duck tones.",
            say,
            SayParams,
            timeout_s=5,
            core=True,
        ),
        # Declared only on a duck with a camera (`microduck_manifest`), and offered only on a run
        # that can look through a decision LLM (`roboglot.verbs.watch.withdraw_watch`).
        _WATCH,
    )
    return {verb.name: _fitted(body, verb) for verb in family if verb.name in body.verbs}


@cache
def implementations_for(body: Body) -> dict[str, Verb]:
    """What runs this body's verbs: the family's, and of the core's every one that moves the robot,
    which run as they do on any body but for what one of the robot's own drivers leaves them
    (`_fitted`). The core's others need nothing of it. One dict per body, shared: copy it to change
    it."""
    movers = {
        name: _fitted(body, verb)
        for name, verb in CORE.items()
        if name not in WHILE_PAUSED and name not in body.verbs
    }
    return {**movers, **verbs_for(body)}


MICRODUCK_VERBS: dict[str, Verb] = verbs_for(MICRODUCK)

sit = MICRODUCK_VERBS["sit"].execute
stand = MICRODUCK_VERBS["stand"].execute
stand_up = MICRODUCK_VERBS["stand_up"].execute
