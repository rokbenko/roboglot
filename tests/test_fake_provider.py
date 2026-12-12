"""What the scripted pilot puts on the log's `think` line.

Every runnable example in the README uses `--llm fake`, so this line is the only
thinking most readers ever see. It has to be honest about being a rule, and it has to be
inert: the transcript is grepped elsewhere for quoted verb names.
"""

from __future__ import annotations

from typing import Any

import pytest

from roboglot.agent.providers.base import Decision, Exchange, Observation, ToolCall
from roboglot.agent.providers.fake import FakeProvider

SYSTEM = "You are the brain of a small duck robot."
ALLOWED = ["search_scan", "walk_to", "kick", "quack", "declare_success", "declare_failure"]


def _observation(
    *,
    detections: list[dict[str, Any]] | None = None,
    last_result: dict[str, Any] | None = None,
) -> Observation:
    return Observation(
        text="[step 0/12] state: posture=stand policy=walk",
        features={
            "state": {"posture": "stand", "policy": "walk"},
            "detections": detections or [],
            "last_result": last_result,
            "allowed": ALLOWED,
        },
    )


def _ball(distance: float = 0.58, bearing: float = 18.0) -> dict[str, Any]:
    return {
        "label": "ball",
        "cx": 0.4,
        "cy": 0.6,
        "area": 0.02,
        "bearing_deg": bearing,
        "est_distance_m": distance,
    }


def _scanned(verb: str = "search_scan") -> list[Exchange]:
    """Two turns already spent on `verb`, so the observation under test is really step 2."""
    return [
        Exchange(
            observation=_observation(),
            decision=Decision(tool_call=ToolCall(id=f"fake-{i}", name=verb, arguments={})),
        )
        for i in (1, 2)
    ]


async def test_the_scripted_pilot_says_what_it_saw_and_what_it_picked() -> None:
    """The line names the two inputs the rule branched on — the camera and the last verb —
    and the verb that fell out, which is the whole point of showing it."""
    history = [
        *_scanned(),
        Exchange(
            observation=_observation(
                detections=[_ball()],
                last_result={"verb": "search_scan", "ok": True, "summary": "found 1", "data": {}},
            )
        ),
    ]
    turn = await FakeProvider.for_glot("find-and-kick").step(SYSTEM, history, [])

    assert turn.thinking == (
        "[scripted] step 2: sees 1 ball (nearest 0.58 m, 18 deg left) after search_scan ok, "
        "so the rule picks walk_to"
    )
    assert turn.thinking.endswith(f"so the rule picks {turn.tool_calls[0].name}")


async def test_the_scripted_pilot_says_when_it_sees_nothing() -> None:
    """An empty camera and no verb behind it still produce a whole sentence: a blank think
    line would be indistinguishable from the bug this feature fixes."""
    history = [Exchange(observation=_observation())]
    turn = await FakeProvider.for_glot("find-and-kick").step(SYSTEM, history, [])

    assert (
        turn.thinking == "[scripted] step 0: sees nothing it knows, so the rule picks search_scan"
    )
    assert turn.tool_calls[0].name == "search_scan"


HOSTILE_LABEL = 'ball" ' + "with an implausibly long detector label " * 5


@pytest.mark.parametrize(
    ("provider", "observation"),
    [
        (FakeProvider.for_glot("hello-world"), _observation()),
        (
            FakeProvider.for_glot("find-and-kick"),
            _observation(
                detections=[_ball(0.22, 0.0)],
                last_result={"verb": 'walk_to "ball"', "ok": False, "summary": "", "data": {}},
            ),
        ),
        (FakeProvider(script=[ToolCall(name="kick")]), _observation(detections=[_ball()])),
        (
            FakeProvider.for_glot("find-and-kick"),
            _observation(
                detections=[
                    {"label": HOSTILE_LABEL, "cx": 0.5, "cy": 0.5, "area": 0.1, "bearing_deg": None}
                ]
            ),
        ),
    ],
    ids=["hello-world", "find-and-kick", "a fixed script", "a hostile label"],
)
async def test_scripted_thinking_never_contains_a_double_quote_or_stands_alone(
    provider: FakeProvider, observation: Observation
) -> None:
    """Three invariants the rest of the suite leans on. The quote matters most:
    `tests/test_cli.py` greps the raw transcript for `"kick"` to prove the duck was allowed
    to kick, and a quoted verb name in the thinking would make that pass vacuously.
    The prefix keeps the line from ever reading as an LLM's own words, and the log prints
    one `think` row per turn, so it stays a single line."""
    turn = await provider.step(SYSTEM, [Exchange(observation=observation)], [])

    assert turn.thinking is not None
    assert '"' not in turn.thinking
    assert turn.thinking.startswith("[scripted] step ")
    assert "\n" not in turn.thinking
    assert turn.thinking.endswith(f"so the rule picks {turn.tool_calls[0].name}")


async def test_the_scripted_pilot_has_no_text_and_no_reasoning_tokens() -> None:
    """A rule says nothing to the human and spends nothing thinking. Inventing either would
    make the log's token line lie about what a keyless run costs."""
    history = [Exchange(observation=_observation(detections=[_ball()]))]
    turn = await FakeProvider.for_glot("find-and-kick").step(SYSTEM, history, [])

    assert turn.text is None
    assert turn.usage.reasoning_tokens == 0
    assert turn.thinking  # but it does explain itself


def _kicked(
    before: dict[str, Any], after: list[dict[str, Any]], data: dict[str, Any] | None = None
) -> tuple[Observation, list[Exchange]]:
    """A kick chosen with `before` in view and taken by the body, and the turn after it, whose
    frame shows `after` and whose last result carries `data`."""
    chose = Exchange(
        observation=_observation(detections=[before]),
        decision=Decision(tool_call=ToolCall(id="fake-1", name="kick", arguments={"leg": "right"})),
    )
    took = {"verb": "kick", "ok": True, "summary": "kicked with right leg", "data": data or {}}
    now = _observation(detections=after, last_result=took)
    return now, [chose, Exchange(observation=now)]


def test_after_a_kick_the_scripted_pilot_judges_the_ball_by_the_camera() -> None:
    """No body reports whether a kick moved the ball. The rule used to read a `ball_moved_m`
    only the simulators wrote, and on a real duck declared success on any kick the body took.
    It goes by the frame after the kick now: a ball still where it was is kicked again, even
    under a result that says otherwise, and one the bound away, ahead or to the side, is a
    quack and then a success that says the camera saw it."""
    from roboglot.agent.providers.fake import KICK_MOVED_M, find_and_kick_strategy

    where = _ball(0.22, 0.0)
    still, history = _kicked(where, [where], data={"ball_moved_m": 10 * KICK_MOVED_M})
    assert find_and_kick_strategy(still, 1, history).name == "kick"

    beyond = _ball(where["est_distance_m"] + 2 * KICK_MOVED_M, 0.0)
    for before, after in ((where, beyond), (_ball(KICK_MOVED_M, 60.0), _ball(KICK_MOVED_M, -60.0))):
        moved, history = _kicked(before, [after])
        assert find_and_kick_strategy(moved, 1, history).name == "quack"

    quacked = Exchange(
        observation=moved,
        decision=Decision(tool_call=ToolCall(id="fake-2", name="quack", arguments={})),
    )
    took = {"verb": "quack", "ok": True, "summary": "quacked", "data": {}}
    after_quack = _observation(detections=[beyond], last_result=took)
    done = find_and_kick_strategy(
        after_quack, 2, [*history, quacked, Exchange(observation=after_quack)]
    )
    assert done.name == "declare_success"
    assert "camera saw the ball" in done.arguments["reason"]


def _looked(
    history: list[Exchange], found: list[dict[str, Any]], *, ok: bool = True
) -> tuple[Observation, list[Exchange]]:
    """`history` ending on the turn after a kick, that turn spent on one look around for the
    ball, and the turn after the look, whose frame shows `found`."""
    *before, now = history
    chose = Exchange(
        observation=now.observation,
        decision=Decision(
            tool_call=ToolCall(id="fake-2", name="search_scan", arguments={"target": "ball"})
        ),
    )
    summary = "found ball" if ok else "ball not found after 8 steps"
    took = {"verb": "search_scan", "ok": ok, "summary": summary, "data": {}}
    after = _observation(detections=found, last_result=took)
    return after, [*before, chose, Exchange(observation=after)]


def test_a_kick_the_camera_cannot_judge_ends_the_run_saying_so() -> None:
    """A ball gone from the frame after a kick may have gone far or nowhere the camera looks.
    The rule used to end the run there. It looks around once first now, and a ball still unseen
    after that ends the run saying the camera cannot tell, rather than declaring the kick a
    success or looking for ever. A ball in view both
    times that the camera gives no distance for cannot be judged either, and there is nothing to
    look for, so that ends the run at once."""
    from roboglot.agent.providers.fake import find_and_kick_strategy

    gone, history = _kicked(_ball(0.22, 0.0), [])
    assert find_and_kick_strategy(gone, 1, history).name == "search_scan"
    for ok in (True, False):
        still_gone, looked = _looked(history, [], ok=ok)
        call = find_and_kick_strategy(still_gone, 2, looked)
        assert call.name == "declare_failure"
        assert call.arguments == {
            "reason": "kicked, looked around once, and the camera cannot place the ball to tell"
        }

    unranged = {**_ball(0.22, 0.0), "est_distance_m": None}
    blurred, history = _kicked(_ball(0.22, 0.0), [unranged])
    call = find_and_kick_strategy(blurred, 1, history)
    assert call.name == "declare_failure"
    assert call.arguments == {"reason": "kicked, and the camera cannot place the ball to tell"}


def test_a_kick_whose_ball_leaves_the_frame_looks_around_for_it_exactly_once() -> None:
    """The frame after a kick is the rule's only judge, and a ball kicked hard may well leave it.
    So the rule looks around for the ball, once and for the ball, before it judges the kick: not
    zero times, which ended a run that may have kicked the ball well, and not again after a look
    that found nothing, which would sweep until the budget ran out."""
    from roboglot.agent.providers.fake import KICK_MOVED_M, find_and_kick_strategy

    gone, history = _kicked(_ball(0.22, 0.0), [])
    call = find_and_kick_strategy(gone, 1, history)
    assert (call.name, call.arguments) == ("search_scan", {"target": "ball"})
    for found in ([], [_ball(0.22 + 2 * KICK_MOVED_M, 0.0)]):
        for ok in (True, False):
            after, looked = _looked(history, found, ok=ok)
            assert find_and_kick_strategy(after, 2, looked).name != "search_scan", (found, ok)


def _posed(
    theta: float | None,
    balls: list[dict[str, Any]],
    last_result: dict[str, Any] | None = None,
) -> Observation:
    """A frame showing `balls`, from a body whose heading is `theta`, or that reports no pose."""
    seen = _observation(detections=balls, last_result=last_result)
    if theta is not None:
        seen.features["state"].update({"x": 0.0, "y": 0.0, "theta": theta})
    return seen


def _kicked_and_looked(
    before: dict[str, Any], turned: float | None, found: dict[str, Any]
) -> tuple[Observation, list[Exchange]]:
    """A kick chosen facing heading 0 with `before` in view and taken, a frame after it with no
    ball in it, a look around that turned the body `turned` radians to its left (None: a body
    that reports no pose), and the frame after the look, showing `found`."""
    start = None if turned is None else 0.0
    chose = Exchange(
        observation=_posed(start, [before]),
        decision=Decision(tool_call=ToolCall(id="fake-1", name="kick", arguments={"leg": "right"})),
    )
    kicked = {"verb": "kick", "ok": True, "summary": "kicked with right leg", "data": {}}
    looking = Exchange(
        observation=_posed(start, [], kicked),
        decision=Decision(
            tool_call=ToolCall(id="fake-2", name="search_scan", arguments={"target": "ball"})
        ),
    )
    took = {"verb": "search_scan", "ok": True, "summary": "found ball", "data": {}}
    now = _posed(turned, [found], took)
    return now, [chose, looking, Exchange(observation=now)]


def test_a_ball_the_look_finds_is_judged_with_the_turn_the_look_took() -> None:
    """A look around turns the body, so the bearing the camera gives after it is from another
    heading than the one the kick was chosen on. Read as if from the same heading, a ball that
    never moved reads as kicked a long way, and one kicked to where the look found it reads as
    never moved. The rule takes the turn off where the body reports a heading, and where it
    reports none goes by how much nearer or further the ball is, the least it can have moved,
    rather than by a bearing from a heading nobody knows."""
    import math

    from roboglot.agent.providers.fake import find_and_kick_strategy

    # the ball one metre ahead, never moved: after a look a sixth of a turn to the left, the
    # camera puts it sixty degrees to the right
    after, history = _kicked_and_looked(_ball(1.0, 0.0), math.radians(60), _ball(1.0, -60.0))
    assert find_and_kick_strategy(after, 2, history).name == "walk_to"

    # the ball kicked from one metre ahead to one metre to the left, where the look turned to
    after, history = _kicked_and_looked(_ball(1.0, 0.0), math.radians(90), _ball(1.0, 0.0))
    assert find_and_kick_strategy(after, 2, history).name == "quack"

    # no heading: 0.1 m further is not a kick that moved the ball, whatever the bearings say,
    # and 0.75 m further is
    after, history = _kicked_and_looked(_ball(1.0, 30.0), None, _ball(1.1, -30.0))
    assert find_and_kick_strategy(after, 2, history).name == "walk_to"
    after, history = _kicked_and_looked(_ball(0.25, 0.0), None, _ball(1.0, 0.0))
    assert find_and_kick_strategy(after, 2, history).name == "quack"


def _pose_obs(x: float, y: float, theta: float) -> Observation:
    """An observation carrying a pose, which the shape strategies steer on."""
    return Observation(
        text=f"[step] state: pose=({x:.2f}, {y:.2f}, {theta:.2f} rad)",
        features={
            "state": {"posture": "stand", "policy": "walk", "x": x, "y": y, "theta": theta},
            "detections": [],
            "last_result": None,
            "allowed": ["move", "stop", "declare_success", "declare_failure"],
        },
    )


def _drive(strategy: Any, poses: list[tuple[float, float, float]]) -> list[ToolCall]:
    return [strategy(_pose_obs(*p), i, []) for i, p in enumerate(poses)]


def test_the_square_walker_says_how_square_it_was_and_fails_when_it_is_not() -> None:
    """Four legs is a count, not a shape. Each leg ends when the pose says it has gone far
    enough, so an overshoot or a corner short of ninety degrees gives four legs that finish
    somewhere else."""
    from roboglot.agent.providers.fake import SHAPE_CLOSURE_M, square_strategy

    # a walk that wanders off: four legs, ending far from where it started
    wandering = square_strategy()
    calls = _drive(wandering, [(0.0, 0.0, 0.0)] + [(i * 1.0, 0.0, i * 1.6) for i in range(1, 14)])
    declared = [c for c in calls if c.name.startswith("declare_")]
    if declared:
        assert declared[0].name == "declare_failure"
        assert "from where it started" in declared[0].arguments["reason"]

    # and the check has teeth: one full side is loose, two metres out is not
    assert SHAPE_CLOSURE_M < 2.0, "four legs walked in a line must not pass as a square"


def test_a_true_square_is_judged_where_its_fourth_corner_ends() -> None:
    """A body that does exactly what it is told walks four legs and turns four corners, and the
    walker judges the shape there. It used to look one call late: a corner that ended went
    straight on to begin the next leg, so a square was judged from the end of a fifth leg, a
    whole side from where it started. This body passed that by a fraction of a millimetre,
    which is why the legs are counted: a leg is the moves between two corners, however many
    a leg takes."""
    import math

    from roboglot.agent.providers.fake import square_strategy

    strategy = square_strategy()
    x = y = theta = 0.0
    legs, walking = 0, False
    for step in range(60):
        call = strategy(_pose_obs(x, y, theta), step, [])
        if call.name != "move":
            break
        vx, wz, seconds = (call.arguments[k] for k in ("vx", "wz", "duration_s"))
        legs += vx > 0 and not walking
        walking = vx > 0
        x += vx * seconds * math.cos(theta)
        y += vx * seconds * math.sin(theta)
        theta = math.atan2(math.sin(theta + wz * seconds), math.cos(theta + wz * seconds))
    assert legs == 4, f"{legs} legs walked for one square"
    assert call.name == "declare_success", call.arguments


async def test_a_square_walks_its_first_leg_as_asked_when_the_verdict_goes_first() -> None:
    """Every run offers `assess_task` first, and the scripted pilot answers it as a rule. It
    used to ask the square walker for its move on that turn too and send the verdict in its
    place, so the walker noted a first leg that never went out, read on the next turn that the
    body had done a seventh of what it was told when it had stood still, and walked its real
    first leg the length of nearly two. On a body that does exactly what it is told, the first
    leg is one side."""
    import math

    from roboglot.agent.providers.fake import SHAPE_SIDE_M, SHAPE_VX, square_strategy

    pilot = FakeProvider(strategy=square_strategy(), llm_id="scripted:goal:square")
    tools = [{"name": "assess_task"}, {"name": "move"}, {"name": "declare_success"}]
    history: list[Exchange] = []
    x = y = theta = 0.0
    calls: list[ToolCall] = []
    while not any(c.name == "move" and c.arguments["wz"] for c in calls) and len(calls) < 12:
        history.append(Exchange(observation=_pose_obs(x, y, theta)))
        call = (await pilot.step(SYSTEM, history, tools)).tool_calls[0]
        history[-1] = Exchange(
            observation=history[-1].observation, decision=Decision(tool_call=call)
        )
        calls.append(call)
        if call.name == "move":
            vx, wz, seconds = (call.arguments[k] for k in ("vx", "wz", "duration_s"))
            x += vx * seconds * math.cos(theta)
            y += vx * seconds * math.sin(theta)
            theta += wz * seconds
    assert calls[0].name == "assess_task"
    assert calls[1].arguments == {
        "vx": SHAPE_VX,
        "wz": 0.0,
        "duration_s": round(SHAPE_SIDE_M / SHAPE_VX, 2),
    }
    assert math.dist((x, y), (0.0, 0.0)) == pytest.approx(SHAPE_SIDE_M), "the first leg"


def test_a_leg_a_hair_short_of_the_side_turns_rather_than_walk_again() -> None:
    """A body that walks exactly what it is told ends a leg a rounding error short of the side.
    The walker used to send one more of its shortest moves from there, and the leg came out a
    fifth too long, while the reason still said every leg was one side. A leg nearer its end than
    half of the shortest move ends there now, since one more move would leave it further off."""
    from roboglot.agent.providers.fake import (
        SHAPE_LEG_TOLERANCE_M,
        SHAPE_MIN_MOVE_S,
        SHAPE_SIDE_M,
        SHAPE_VX,
        SHAPE_WZ,
        square_strategy,
    )

    assert SHAPE_LEG_TOLERANCE_M == SHAPE_VX * SHAPE_MIN_MOVE_S / 2
    short = SHAPE_SIDE_M - 1e-12
    first, then = _drive(square_strategy(), [(0.0, 0.0, 0.0), (short, 0.0, 0.0)])
    assert first.name == "move" and first.arguments["vx"] > 0
    assert then.name == "move", then
    assert (then.arguments["vx"], then.arguments["wz"]) == (0.0, SHAPE_WZ), then.arguments

    # and a leg short by more than that walks on
    far = SHAPE_SIDE_M - 2 * SHAPE_LEG_TOLERANCE_M
    _, then = _drive(square_strategy(), [(0.0, 0.0, 0.0), (far, 0.0, 0.0)])
    assert then.arguments["vx"] > 0 and then.arguments["wz"] == 0.0, then.arguments


def test_a_circle_a_hair_short_of_a_whole_turn_is_a_circle() -> None:
    """The heading of a body that turns exactly as it is told comes round a rounding error short
    of a whole turn, and the circle walker used to turn one more shortest move from there, past
    the full circle by about twenty degrees. Nearer than half of the shortest move is a circle
    now."""
    import math

    from roboglot.agent.providers.fake import SHAPE_CIRCLE_TOLERANCE, circle_strategy

    whole = 2 * math.pi
    headings = [0.0, 2.0, 4.0, whole - 1e-12]
    done = _drive(circle_strategy(), [(0.0, 0.0, theta) for theta in headings])[-1]
    assert done.name == "declare_success", done
    assert "360 degrees" in done.arguments["reason"]

    # and a circle short by more than that turns on
    headings[-1] = whole - 2 * SHAPE_CIRCLE_TOLERANCE
    assert _drive(circle_strategy(), [(0.0, 0.0, t) for t in headings])[-1].name == "move"


def test_a_shape_walker_never_asks_for_a_turn_it_cannot_measure() -> None:
    """The strategy reads the heading once per move and not in between, so a turn past pi is
    indistinguishable from its complement and a whole revolution from standing still."""
    import math

    from roboglot.agent.providers.fake import circle_strategy, square_strategy

    for make in (square_strategy, circle_strategy):
        strategy = make()
        # poses that barely change, so the gait learner floors and asks for its longest move
        calls = _drive(strategy, [(0.0, 0.0, 0.0)] * 12)
        for call in calls:
            if call.name != "move":
                continue
            wz = abs(call.arguments.get("wz", 0.0))
            duration = call.arguments["duration_s"]
            assert wz * duration < math.pi, (
                f"a {duration}s move at {wz} rad/s turns {wz * duration:.1f} rad, and the "
                f"strategy cannot tell that from {wz * duration - 2 * math.pi:.1f}"
            )


def test_the_scripted_pilot_takes_vision_without_teaching_it_to_every_other_one() -> None:
    """`--vision` on the scripted pilot is set on the instance, not on the class, because the
    class attribute is the default every other `FakeProvider` in the suite reads. A `vision=`
    that wrote through to the class would quietly turn pictures on for every test that built
    one afterwards, including the goldens."""
    seeing = FakeProvider(vision=True)
    assert seeing.supports_vision is True
    assert FakeProvider.supports_vision is False, "the class default is untouched"
    assert FakeProvider().supports_vision is False, "and so is the next one built"
