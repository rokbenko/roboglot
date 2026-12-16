"""An AlohaMini's own verbs: two arms, two grippers, and a lift that carries both.

The second bimanual body in Roboglot and the first with a vertical axis. As on the XLeRobot,
nothing in the manifest vocabulary names an arm, so the side lives in the joint keys
(`arm_left_*`, `arm_right_*`, upstream's own spelling) and in a `side` parameter on `gripper`
and `move_joints`. Per-hand holding lives in `RobotState.extras`.

Which joints exist depends on the SKU, and Roboglot derives that from the observed key set
rather than from a config: an `alohamini1` has six joints per arm, the two 6dof models have
seven, inserting `wrist_yaw` between `wrist_flex` and `wrist_roll`
(`upstream_api.ARM_PROFILE_JOINTS`). Positions are normalised, not degrees.

The lift is the reason this adapter exists in the shape it does. It is a velocity servo that
latches: an action carrying neither lift key writes nothing, so the servo keeps travelling
while the command itself refreshes the watchdog that would have stopped it. Every payload
Roboglot sends therefore carries a lift key, all but one to a newer host with no recent height to
hold the lift at, and `_payload()` in the backend is the only place that is allowed to build one.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from roboglot.transport.base import Intent, RobotState
from roboglot.verbs.core import (
    _ended_by,
    _goes_on,
    _left_going,
    _stop,
    _unstopped,
    _waited_out,
    send_or_fail,
)
from roboglot.verbs.registry import NoParams, Precondition, Verb, VerbContext, VerbResult

ARMS: tuple[str, ...] = ("left", "right")
"""Upstream's key prefixes are `arm_left_` and `arm_right_`."""

JOINTS_5DOF: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
JOINTS_6DOF: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
)
MODEL_JOINTS: dict[str, tuple[str, ...]] = {
    "alohamini1": JOINTS_5DOF,
    "alohamini2": JOINTS_6DOF,
    "alohamini2pro": JOINTS_6DOF,
}
DEFAULT_MODEL = "alohamini2"
MODELS: tuple[str, ...] = tuple(MODEL_JOINTS)

JOINT_NORM = 100.0
"""Body joints are -100..100 and grippers 0..100. Never degrees."""
GRIPPER_OPEN = 100.0
GRIPPER_CLOSED = 0.0
GRIPPER_S = 0.8

LIFT_MIN_MM = 5.0
"""Not 0: upstream refuses downward motion below its descent floor rather than clamping."""
LIFT_MAX_MM = 600.0
LIFT_TIMEOUT_S = 40.0
"""Generous on purpose. Nothing upstream states the lift's speed in mm/s."""
LIFT_TICK_S = 0.1
"""Ten hertz, well inside the robot's one second watchdog, and the rate its own proportional
controller expects: it takes one step per command received."""
LIFT_THERE_MM = 2.0
LIFT_THERE_READINGS = 2
"""How near its goal a reading has to find the lift for it to be there, and how many of them
running: one can find it as it passes, and a stop has little left to do for a lift at rest."""
LIFT_SWINGS_S = 1.0
"""How long after the first of them `lift` stops a lift that has not stayed: over a link too slow
for the robot's own law it can swing about its goal, and would until the time was up. Where it can
come to rest it has had many more steps than that takes."""

ARM_TICK_S = 0.1
"""How often an arm's goal is said again while its verb waits, as `move` says its twist and `lift`
its height."""
ARM_THERE = 5.0
"""How near its goal a body joint has to read to have got there, in normalised units: what the
LeRobot arm's verbs use (`TOL_DEG`), on servos of the same make with no integral term either
(`upstream_api.ARM_SERVO_GAINS`), so a loaded joint settles short of its goal and never closes the
last of it. A unit here is a hundredth of half the joint's travel, about a degree."""
ARM_STALL = 0.5
ARM_STALL_S = 0.5
"""An arm past its time that has not come this much nearer its goal for this long is not going to:
that arm's verbs' measure again (`STALL_DEG`, over `STALL_TICKS` tenths of a second)."""
ARM_LATE_S = 2.0
"""How much longer than it was given an arm that still comes nearer its goal is waited for. With the
longest `duration_s`, 10 s, and the stop that ends one that falls short, it leaves `move_joints`
inside the 15 s the executor gives it."""


def joints_for(model: str) -> tuple[str, ...]:
    """Every joint key this SKU has, both arms, in upstream's own spelling."""
    per_arm = MODEL_JOINTS.get(model, JOINTS_6DOF)
    return tuple(f"arm_{arm}_{joint}" for arm in ARMS for joint in per_arm)


def is_gripper(joint: str) -> bool:
    """Whether `joint` is a gripper, named in full (`arm_left_gripper`) or as `move_joints`
    names it, without the arm's prefix (`gripper`): read by its suffix alone, the bare name was
    a body joint, and a gripper goal of -50 passed a range check."""
    return joint == "gripper" or joint.endswith("_gripper")


def joint_range(joint: str) -> tuple[float, float]:
    return (0.0, JOINT_NORM) if is_gripper(joint) else (-JOINT_NORM, JOINT_NORM)


def goal_refused(joint: str, goal: float) -> str | None:
    """Why `goal` is no goal for `joint`, or None: one outside its normalised range
    (`joint_range`), which a NaN is too, since it compares with nothing. The verb, the transport
    and the mock refuse in these words, as the XLeRobot's `move_joints` does."""
    lo, hi = joint_range(joint)
    return None if lo <= goal <= hi else f"{joint}={goal} is outside {lo}..{hi}"


def height_refused(height_mm: float) -> str | None:
    """Why `height_mm` is no lift height, or None: one outside the travel `lift` takes,
    `LIFT_MIN_MM` to `LIFT_MAX_MM`, which a NaN is too. The transport and the mock refuse a `pose`
    in these words, since a height that is no number loses the whole command on either host."""
    if LIFT_MIN_MM <= height_mm <= LIFT_MAX_MM:
        return None
    return f"a lift height of {height_mm} mm is outside {LIFT_MIN_MM:g}..{LIFT_MAX_MM:g}"


def another_client(window_ms: float) -> str:
    """Why nothing reaches the robot while its host says another client has control
    (`upstream_api.CONTROL_OWNER`). The gate, the transport's refusal of an intent and its stop say
    it in the same words, so a verb that meets it twice says it once."""
    return (
        "another client has control of this robot, and its host takes commands from one client at "
        "a time: nothing Roboglot sends is taken, a stop included, until that client has sent "
        f"nothing for {window_ms:.0f} ms"
    )


def model_from_keys(keys: Iterable[object] | None) -> str:
    """Which SKU the host is running, from the observation's own key set.

    The host's config says alohamini2, its own `--robot_model` flag says alohamini1 and wins,
    upstream's client says alohamini1, and nothing cross-checks them
    (`upstream_api.ROBOT_MODEL_DEFAULTS_DISAGREE`), so a mismatch would silently zero-fill two
    joints. Reading the wire instead makes that impossible."""
    names = {str(k) for k in (keys or ())}
    return "alohamini2" if any("wrist_yaw" in n for n in names) else "alohamini1"


class MoveJointsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arm: Literal["left", "right"] = Field(..., description="Which arm to move.")
    positions: dict[str, float] = Field(
        ...,
        description=(
            "Joint -> goal in normalised units, NOT degrees: -100..100 for a body joint, "
            "0..100 for a gripper. Name joints without the arm prefix, e.g. shoulder_pan."
        ),
    )
    duration_s: float = Field(default=1.5, ge=0.2, le=10)

    @field_validator("positions")
    @classmethod
    def _goals(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("give at least one joint")
        for joint, goal in value.items():
            if (why := goal_refused(joint, goal)) is not None:
                raise ValueError(why)
        return value


class GripperParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    side: Literal["left", "right", "both"] = Field(default="right")
    open: bool = Field(
        ...,
        description=(
            "True opens the gripper, False closes it. Say which: opening lets go of what it holds."
        ),
    )


class LiftParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    height_mm: float = Field(
        ...,
        ge=LIFT_MIN_MM,
        le=LIFT_MAX_MM,
        description=(
            "Absolute height of the lift in millimetres, 5 to 600. The lift carries both arms, "
            "so it can pin things above and below itself."
        ),
    )


# ── preconditions the manifest references by name ───────────────────────────────────────


def _host_fresh(state: RobotState) -> str | None:
    """The host publishes only when asked and stamps nothing, so Roboglot stamps on arrival.

    It also exits by itself after 6000 seconds, and kills its own process on an over-current that
    lasts. Both look identical from here: the observation stops
    advancing. Saying so beats a verb that claims a move nobody made. A host whose observations
    are refused is said to be that, in the transport's words (`zmq_host.AlohaMiniZmq._refused`):
    it is running, and restarting it would help nothing.

    One that answers, and says another client has control, hears nothing Roboglot sends: the same
    claim of a move nobody made, so it is refused here too, before anybody is asked to confirm
    it."""
    stale_ms = state.extras.get("stale_ms")
    if stale_ms is None:
        return None
    limit = float(state.extras.get("stale_limit_ms") or 1000.0)
    if float(stale_ms) <= limit:
        return another_client(limit) if state.extras.get("another_client_in_control") else None
    late = f"no fresh observation from the robot for {float(stale_ms):.0f} ms (limit {limit:.0f})"
    if refused := state.extras.get("observations_refused"):
        return f"{late}. {refused}"
    return (
        f"{late}: the host is not answering. It exits by itself after about 100 minutes, and it "
        "also exits on an over-current trip, so it may need restarting on the robot."
    )


def _calibrated(state: RobotState) -> str | None:
    """An uncalibrated robot never had its lift put into velocity mode, because upstream's
    `lift.configure()` is commented out and only `home()` sets it, and `home()` runs only when
    calibrated. A velocity write to a servo that is not in velocity mode means nothing.

    Refused on a robot the host does not say is calibrated. Only Roboglot's own host wrapper
    says either way, as a JSON boolean, and a field that is there and not `true` (`false`, `0`,
    `null`, a string) vouches for nothing (`zmq_host._took`). A host that sends no field at all,
    upstream's own among them, leaves calibration unknown (None in the state, where its silence
    used to read as true), and the gate stays as open as it always was there, which the pages'
    bring-up on the stock host relies on."""
    if state.extras.get("calibrated") is not False:
        return None
    return (
        "this robot is not calibrated, so its lift was never put into velocity mode and its "
        "joint numbers have no fixed meaning. Run alohamini_calibrate on the robot first"
    )


def _arm_torque(state: RobotState) -> str | None:
    """As shipped, the arms are limp: upstream disables torque and both re-enable calls are
    commented out. Roboglot's own host wrapper turns it back on and says so in the state, as a
    JSON boolean, and nothing else is read as torque on."""
    if state.extras.get("arm_torque") is True:
        return None
    return (
        "the arms have no torque, so a joint command would move nothing and a stop could not "
        "hold them. This robot's stock host never enables arm torque; run Roboglot's own host "
        "wrapper on the robot instead (see docs/adapters/alohamini/README.md)"
    )


def alohamini_conditions() -> dict[str, Precondition]:
    return {"host_fresh": _host_fresh, "calibrated": _calibrated, "arm_torque": _arm_torque}


# ── the verbs ───────────────────────────────────────────────────────────────────────────


async def _after_a_stop(ctx: VerbContext) -> tuple[str, bool]:
    """What became of an arm a stop from beside its verb reached, in the words of the last stop,
    and whether that stop landed: asked here as well as in `_ended_by`, since one that had no
    recent reading to hold it from tries again (`zmq_host._hold_the_arms`). It goes through the
    core's own reading of a stop (`_stop`): one that did not land held nothing and stopped
    nothing, and the arm was said to be held where it stood over it."""
    if (missed := await _stop(ctx)) is not None:
        return f"is not known to be held: {missed.said('the stop')}: {missed.why}", False
    if (going := _goes_on(ctx.transport)) is not None:
        return going, True
    return "is held where it stood", True


@dataclass(frozen=True)
class _Swung:
    """How an arm's goals ended (`_swing`): `told` to end from beside it, and why; `refused` by the
    robot, with the result that says so; or on what the joints read (`joints`), with the goals of
    those that are not there (`short`)."""

    told: str | None = None
    refused: VerbResult | None = None
    joints: dict[str, Any] = field(default_factory=dict)
    short: dict[str, float] = field(default_factory=dict)


def _gaps(goals: Mapping[str, float], joints: Mapping[str, Any]) -> dict[str, float]:
    """How far each body joint of `goals` reads from its goal, infinitely where nothing reads it. A
    gripper's is no measure of anything: one that has closed on something stands short of it."""
    return {
        joint: abs(float(joints[joint]) - goal) if joint in joints else math.inf
        for joint, goal in goals.items()
        if not is_gripper(joint)
    }


async def _swing(ctx: VerbContext, verb: str, goals: dict[str, float], seconds: float) -> _Swung:
    """Say an arm's `goals` until it is there, and how that ended.

    They are said again every tick, as `move` says its twist: a host from 2026-09-08 on sends every
    arm joint to where it reads a second after the last command it took
    (`upstream_api.WATCHDOG_HOLDS_THE_ARMS`), and an arm told once was stopped on its way there and
    said to have arrived. That host and the ones before it cannot all be told apart, and the same
    goal again moves nothing on any.

    It takes the `seconds` it was given, and then for as long as an arm that is not there comes
    nearer, `ARM_LATE_S` at most: cut off to the tenth, one that needs a little longer would be
    stopped just short. What ends it is what the joints read, and whose the robot is by then: the
    goals of somebody else who has control of it are no work of this verb's."""
    intent = Intent.joint(goals, seconds)
    ticks = max(1, round(seconds / ARM_TICK_S))
    nearest, since, due = math.inf, 0.0, 0.0
    said = 0
    while True:
        if said and (why := ctx.interrupted()) is not None:
            return _Swung(told=why)
        if said >= ticks:
            state = await ctx.transport.get_state()
            if state.extras.get("another_client_in_control"):
                limit = float(state.extras.get("stale_limit_ms") or 1000.0)
                theirs = VerbResult.fail(f"{verb}: {another_client(limit)}")
                return _Swung(refused=_unstopped(verb, await _stop(ctx), theirs))
            now = ctx.transport.now()
            due = due if said > ticks else now
            joints = state.extras.get("joints", {})
            gaps = _gaps(goals, joints)
            short = {joint: goals[joint] for joint, gap in gaps.items() if gap > ARM_THERE}
            gap = max(gaps.values(), default=0.0)
            if gap < nearest - ARM_STALL:
                nearest, since = gap, now
            if not short or now - since >= ARM_STALL_S or now - due >= ARM_LATE_S:
                return _Swung(joints=joints, short=short)
        if (fail := await send_or_fail(ctx, intent, verb)) is not None:
            # nothing has moved where the first one is refused, so there is nothing to stop
            return _Swung(refused=_unstopped(verb, await _stop(ctx), fail) if said else fail)
        said += 1
        await ctx.transport.sleep(seconds / ticks)


async def _fell_short(
    ctx: VerbContext, verb: str, side: str, short: Mapping[str, float], after: str = "", **data: Any
) -> VerbResult:
    """Stop an arm whose joints did not get there, which holds it where it stands, and fail saying
    where each of them is, as `lift` does for the lift. Left to its goal it would set off again once
    what stopped it had gone."""
    unstopped = await _stop(ctx)
    unread, sent = _left_going(ctx.transport)
    left_going = bool(unread or sent)
    joints = (await ctx.transport.get_state()).extras.get("joints", {})
    is_at = "reads" if left_going or unstopped is not None else "stopped at"
    where = []
    for joint, goal in sorted(short.items()):
        name = joint.removeprefix(f"arm_{side}_")
        reading = joints.get(joint)
        where.append(
            f"nothing reads {name}"
            if reading is None
            else f"{name} {is_at} {float(reading):.0f} of {goal:.0f}"
        )
    if unread:
        where.append("with no recent reading to hold it from it goes on to the goal it was sent")
    if sent:
        where.append("it may go on to a goal sent while the stop went on")
    failed = f"the {side} arm did not get there: {', '.join(where)}{after}"
    return _unstopped(verb, unstopped, VerbResult.fail(failed, joints=joints, **data))


async def move_joints(ctx: VerbContext, p: MoveJointsParams) -> VerbResult:
    """Absolute joint goals for one arm. Also stops the base, as upstream does. A stop from beside
    it ends the wait and says what became of the arm, which it holds where it stands where a
    recent reading says where that is (`zmq_host`). It ends on what the joints read (`_swing`)."""
    goals = {f"arm_{p.arm}_{joint}": value for joint, value in p.positions.items()}
    data: dict[str, Any] = {"arm": p.arm, "goal": dict(p.positions), "base_stopped": True}
    swung = await _swing(ctx, "move_joints", goals, p.duration_s)
    if swung.refused is not None:
        return swung.refused
    if swung.told is not None:
        held, landed = await _after_a_stop(ctx)
        stopped = (
            "the base and the lift are stopped and the arm " if landed else "the arm "
        ) + held
        return await _ended_by(ctx, "move_joints", swung.told, stopped, **data)
    if swung.short:
        return await _fell_short(ctx, "move_joints", p.arm, swung.short, **data)
    return VerbResult.success(
        f"moved the {p.arm} arm: "
        + ", ".join(f"{k}={v:.0f}" for k, v in sorted(p.positions.items())),
        joints=swung.joints,
        **data,
    )


async def gripper(ctx: VerbContext, p: GripperParams) -> VerbResult:
    """Open or close one hand, or both.

    A 500 mA force limiter on the robot freezes a gripper that meets resistance, so closing on
    an object is safe. Nothing reports contact back, so `holding` is what Roboglot commanded."""
    sides = list(ARMS) if p.side == "both" else [p.side]
    goal = GRIPPER_OPEN if p.open else GRIPPER_CLOSED
    positions = {f"arm_{side}_gripper": goal for side in sides}
    intent = Intent(kind="gripper", params={"open": p.open, "side": p.side, "positions": positions})
    if (fail := await send_or_fail(ctx, intent, "gripper")) is not None:
        return fail
    if (why := await _waited_out(ctx, GRIPPER_S)) is not None:
        stopped = "the base and the lift are stopped and the gripper goes on to where it was sent"
        return await _ended_by(ctx, "gripper", why, stopped, side=p.side, open=p.open)
    state = await ctx.transport.get_state()
    what = "both grippers" if p.side == "both" else f"the {p.side} gripper"
    return VerbResult.success(
        f"{what} {'open' if p.open else 'closed'}",
        side=p.side,
        open=p.open,
        holding=state.extras.get("holding", {}),
        sensed=False,
    )


async def lift(ctx: VerbContext, p: LiftParams) -> VerbResult:
    """Drive the vertical axis to an absolute height and wait for it to settle.

    The robot closes this loop itself, but only **one proportional step per command received**,
    and its watchdog stops the lift after a second of silence. So a single command moves the
    lift a little and then the deadman ends it. Roboglot re-sends the target every tick for the
    same reason `move` re-sends a velocity, and watches the height rather than timing the
    travel: nothing upstream says how fast the lift moves. It hears a stop from beside it before
    each send, since the next one carried the lift on with the pilot told the brake had worked.

    The wait for a reading is in the tick and not on top of it. From about a fifth of a second
    between two commands the robot's step overshoots by as much as it corrects
    (`upstream_api.LIFT_CONTROL_GAINS`), and over a link that takes an eighth to answer the lift
    swung about its height, with both arms on it, until the time was up.

    It ends on a stop, as `move` does, once the lift stands at its goal. The step of the last
    command stands until something else is said, so a lift that one reading had found there as it
    passed went on for a second, and the next command that carried its target, a hand that closed,
    was one more step, by its target and on."""
    intent = Intent(kind="pose", params={"lift_height_mm": p.height_mm})
    if (fail := await send_or_fail(ctx, intent, "lift")) is not None:
        return fail
    t0 = said_at = ctx.transport.now()
    height = None
    there, passed_at = 0, math.inf
    while ctx.transport.now() - t0 < LIFT_TIMEOUT_S:
        await ctx.transport.sleep(max(0.0, said_at + LIFT_TICK_S - ctx.transport.now()))
        if (why := ctx.interrupted()) is not None:
            stopped = "the lift stopped where it was"
            return await _ended_by(ctx, "lift", why, stopped, goal_mm=p.height_mm)
        said_at = ctx.transport.now()
        if (fail := await send_or_fail(ctx, intent, "lift")) is not None:
            return fail
        state = await ctx.transport.get_state()
        height = state.extras.get("lift_height_mm")
        near = height is not None and abs(float(height) - p.height_mm) <= LIFT_THERE_MM
        there = there + 1 if near else 0
        if near:
            passed_at = min(passed_at, ctx.transport.now())
        swings = ctx.transport.now() - passed_at >= LIFT_SWINGS_S
        if height is not None and (there >= LIFT_THERE_READINGS or swings):
            unstopped = await _stop(ctx)
            # where it came to rest, which a stop of one that swings leaves a little off its goal
            rests = (await ctx.transport.get_state()).extras.get("lift_height_mm")
            height = float(height if rests is None else rests)
            return _unstopped(
                "lift",
                unstopped,
                VerbResult.success(
                    f"lift at {height:.0f} mm", height_mm=round(height, 1), goal_mm=p.height_mm
                ),
            )
    # through the core's own reading of a stop: one that did not land is said, where the lift was
    # said to have stopped over it
    unstopped = await _stop(ctx)
    where = f"{float(height):.0f} mm" if height is not None else "an unknown height"
    return _unstopped(
        "lift",
        unstopped,
        VerbResult.fail(
            f"the lift did not reach {p.height_mm:.0f} mm; it stopped at {where}",
            goal_mm=p.height_mm,
        ),
    )


async def home_arms(ctx: VerbContext, _: NoParams) -> VerbResult:
    """Return both arms to their rest pose, one arm at a time. A stop from beside it ends it before
    the next arm's goal: the other used to set off after the stop. So does an arm that did not get
    there, which is in the way of the other."""
    for n, arm in enumerate(ARMS, 1):
        goals = {
            f"arm_{arm}_{joint}": 0.0 for joint in ("shoulder_pan", "shoulder_lift", "elbow_flex")
        }
        swung = await _swing(ctx, "home_arms", goals, 2.0)
        if swung.refused is not None:
            return swung.refused
        if swung.told is not None:
            held, _landed = await _after_a_stop(ctx)
            stopped = f"the {arm} arm {held} and no arm was sent after it"
            return await _ended_by(ctx, "home_arms", swung.told, stopped, arms_sent=n)
        if swung.short:
            after = "" if n == len(ARMS) else f", and the {ARMS[n]} arm was not sent"
            return await _fell_short(ctx, "home_arms", arm, swung.short, after, arms_sent=n)
    return VerbResult.success("both arms returned to rest")


def alohamini_verbs(*, arms: bool = True) -> dict[str, Verb]:
    """`arms` is False on a `--no_follower` host, which runs the base and the lift alone."""
    verbs = [
        Verb(
            "lift",
            "Raise or lower the vertical axis to an absolute height in millimetres (5 to 600). "
            "It carries both arms.",
            lift,
            LiftParams,
            timeout_s=LIFT_TIMEOUT_S + 10,
            safety_class="confirm",
        ),
    ]
    if arms:
        verbs += [
            Verb(
                "move_joints",
                "Move one arm's joints to goal positions in normalised units (-100..100, "
                "grippers 0..100 - these are NOT degrees). Say which arm. This also stops the "
                "base.",
                move_joints,
                MoveJointsParams,
                timeout_s=15,
                safety_class="confirm",
            ),
            Verb(
                "gripper",
                "Open or close a gripper. Say which side: left, right, or both.",
                gripper,
                GripperParams,
                timeout_s=5,
            ),
            Verb(
                "home_arms",
                "Return both arms to their rest pose.",
                home_arms,
                NoParams,
                timeout_s=15,
                safety_class="confirm",
            ),
        ]
    return {v.name: v for v in verbs}


__all__ = [
    "ARMS",
    "DEFAULT_MODEL",
    "GRIPPER_CLOSED",
    "GRIPPER_OPEN",
    "JOINTS_5DOF",
    "JOINTS_6DOF",
    "JOINT_NORM",
    "LIFT_MAX_MM",
    "LIFT_MIN_MM",
    "MODELS",
    "MODEL_JOINTS",
    "GripperParams",
    "LiftParams",
    "MoveJointsParams",
    "alohamini_conditions",
    "alohamini_verbs",
    "goal_refused",
    "height_refused",
    "is_gripper",
    "joint_range",
    "joints_for",
    "model_from_keys",
]
