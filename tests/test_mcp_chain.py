"""`robot_run_verbs` over MCP: several verbs in one call, each through every gate of its own, ending
at the first that does not do what it was asked.

An LLM that writes its next moves behind one that failed has them played all the same when each is a
call of its own: the calls were written before the failure was known. A chain ends there instead.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from roboglot.mcp_server import CHAIN_MAX, ChainStep, RobotSession
from roboglot.transport.base import RobotState
from roboglot.transport.mock import MockTransport
from roboglot.verbs.registry import (
    Verb,
    VerbContext,
    VerbRegistry,
    VerbResult,
    default_registry,
)
from tests.support import HANG_S
from tests.test_mcp_server import TwoCameraMock, _cleared, _data, _flat, connected


class Nudge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n: int
    slips: bool = False


def _registry(done: list[int]) -> VerbRegistry:
    """The core verbs and `nudge`, which moves the body in the test's name: it writes its number
    into `done`, and with `slips` says that it did not do what it was asked."""

    async def nudge(_ctx: VerbContext, params: Nudge) -> VerbResult:
        done.append(params.n)
        if params.slips:
            return VerbResult.fail(f"nudge {params.n} slipped.")
        return VerbResult.success(f"nudged {params.n}")

    registry = default_registry()
    registry.register(Verb(name="nudge", description="d", execute=nudge, params=Nudge))
    return registry


def _nudges(*numbers: int, slips: int | None = None) -> list[dict[str, Any]]:
    return [
        {"verb": "nudge", "params": {"n": n, **({"slips": True} if n == slips else {})}}
        for n in numbers
    ]


async def _chain(client: Any, steps: Any, **more: Any) -> tuple[dict[str, Any], Sequence[Any]]:
    """The report of a chain, and whatever content came after it."""
    result = await client.call_tool("robot_run_verbs", {"steps": steps, **more})
    assert not result.is_error, result
    return json.loads(result.content[0].text), result.content[1:]


def _steps_charged(session: RobotSession) -> int:
    assert session.executor.budget is not None
    return session.executor.budget.steps


async def test_a_chain_runs_its_steps_in_order_each_as_a_call_of_its_own() -> None:
    done: list[int] = []
    async with connected(registry=_registry(done)) as (client, session, _transport):
        await _cleared(client)
        report, more = await _chain(client, _nudges(1, 2, 3))
        assert done == [1, 2, 3]
        assert _steps_charged(session) == 3, "a step of the budget for each verb"
    log = _flat(report.pop("log"))
    assert report == {
        "ok": True,
        "summary": "3 of 3 done",
        "steps": [
            {"step": n, "verb": "nudge", "ok": True, "summary": f"nudged {n}"} for n in (1, 2, 3)
        ],
    }
    assert not more, "words only: no step of it looked"
    assert log.startswith("tool robot_run_verbs steps=")
    assert log.index("nudge(n=1") < log.index("nudge(n=2") < log.index("nudge(n=3")


@pytest.mark.parametrize(
    ("steps", "ran", "summary"),
    [
        (5, 3, "2 of 5 done; 3, nudge, did not do what was asked; 4 to 5 were "),
        (4, 3, "2 of 4 done; 3, nudge, did not do what was asked; 4 was "),
        (3, 3, "2 of 3 done; 3, nudge, did not do what was asked"),
    ],
)
async def test_a_chain_ends_at_the_first_step_that_does_not_do_what_it_was_asked(
    steps: int, ran: int, summary: str
) -> None:
    """Nothing after it is tried, and it is not tried again: what follows was planned for a body
    that is not where the plan has it."""
    done: list[int] = []
    async with connected(registry=_registry(done)) as (client, session, _transport):
        await _cleared(client)
        report, _ = await _chain(client, _nudges(*range(1, steps + 1), slips=3))
        assert done == list(range(1, ran + 1))
        assert _steps_charged(session) == ran
    assert report["ok"] is False
    assert report["summary"] == summary + ("not tried" if steps > ran else "")
    assert [(s["step"], s["ok"]) for s in report["steps"]] == [(1, True), (2, True), (3, False)]
    assert report["steps"][-1]["summary"] == "nudge 3 slipped."


@pytest.mark.parametrize(
    ("wrong", "gate", "why"),
    [
        ({"verb": "fly", "params": {}}, "allowlist", "'fly'"),
        ({"verb": "nudge"}, "params", "n: Field required"),
        ({"verb": "nudge", "params": {"n": "far"}}, "params", "n: Input should be a valid integer"),
        ({"verb": "nudge", "params": {"n": 3, "z": 1}}, "params", "z: Extra inputs"),
    ],
)
async def test_every_step_is_read_before_the_first_one_runs(
    wrong: dict[str, Any], gate: str, why: str
) -> None:
    done: list[int] = []
    async with connected(registry=_registry(done)) as (client, session, _transport):
        await _cleared(client)
        report, _ = await _chain(client, [*_nudges(1, 2), wrong, *_nudges(4)])
        assert done == [], "the body was half way through the chain when the fault was found"
        assert _steps_charged(session) == 0
    assert report["ok"] is False and report["steps"] == []
    assert report["summary"].startswith(f"nothing was run: step 3, {wrong['verb']}, was refused: ")
    assert why in report["summary"]
    assert f"gate {gate}: refused" in _flat(report["log"]), "in the executor's own words"


async def test_a_verb_the_contract_does_not_allow_refuses_the_whole_chain() -> None:
    async with connected() as (client, _session, transport):
        assert _data(await client.call_tool("robot_load_glotfile", {"path": "hello-world"}))["ok"]
        await _cleared(client)
        walk = {"verb": "walk", "params": {"vx": 0.1, "duration_s": 0.5}}
        report, _ = await _chain(client, [walk, {"verb": "kick"}])
        assert report["summary"].startswith("nothing was run: step 2, kick, was refused: ")
        assert "allowlist" in report["summary"]
        assert transport.intents == []


async def test_a_chain_refused_for_its_params_counts_as_the_verbs_failure() -> None:
    """The task's own rule ends the session at the third in a row, as it does for one call at a
    time: an LLM that sends the same broken chain for ever is stuck."""
    async with connected() as (client, session, _transport):
        assert _data(await client.call_tool("robot_load_glotfile", {"path": "hello-world"}))["ok"]
        await _cleared(client)
        broken = [{"verb": "quack"}, {"verb": "walk", "params": {"vx": "fast"}}]
        for _ in range(2):
            report, _ = await _chain(client, broken)
            assert "invalid params for walk" in report["summary"]
            assert not session.executor.abort.is_set()
        report, _ = await _chain(client, broken)
        assert "walk failed 3 times in a row" in report["summary"]
        assert session.executor.abort.is_set()


async def test_stop_cannot_wait_in_a_chain() -> None:
    done: list[int] = []
    async with connected(registry=_registry(done)) as (client, _session, transport):
        await _cleared(client)
        report, _ = await _chain(client, [*_nudges(1), {"verb": "stop"}, *_nudges(3)])
        assert done == [] and transport.intents == []
    assert report["ok"] is False
    assert report["summary"] == (
        "nothing was run: step 2 is stop, which would wait in a chain for the steps before it: "
        "send it on its own, with robot_run_verb"
    )


async def test_a_look_at_the_end_brings_its_pictures_with_the_answer() -> None:
    """The pictures come as `robot_observe` gives them, after the report on the steps."""
    done: list[int] = []
    async with connected(TwoCameraMock(), registry=_registry(done)) as (client, _s, _transport):
        await _cleared(client)
        report, seen = await _chain(client, [*_nudges(1), {"verb": "observe"}])
        alone = (await client.call_tool("robot_observe", {})).content
    assert report["ok"] and report["summary"] == "2 of 2 done" and done == [1]
    assert [c.type for c in seen] == ["text", "text", "image", "text", "image"]
    assert list(seen) == list(alone)[:-1], "all of a look on its own but its log"
    assert "observe ok" in _flat(report["log"])


async def test_a_look_can_only_be_the_last_step() -> None:
    done: list[int] = []
    async with connected(TwoCameraMock(), registry=_registry(done)) as (client, _s, _transport):
        await _cleared(client)
        report, seen = await _chain(client, [*_nudges(1), {"verb": "observe"}, *_nudges(3)])
    assert report["summary"] == (
        "nothing was run: step 2 is observe, which can only be the last step, since its pictures "
        "come back with the answer, once the chain has ended"
    )
    assert done == [] and not seen


@pytest.mark.parametrize(
    ("steps", "between"), [(2, ""), (3, "3 was not tried; "), (4, "3 to 4 were not tried; ")]
)
async def test_a_look_at_the_end_is_taken_wherever_the_chain_ended(
    steps: int, between: str
) -> None:
    """It moves nothing, and an LLM whose plan failed has to see where the body is now. Without it,
    each failure would cost it one more answer."""
    done: list[int] = []
    registry = _registry(done)
    async with connected(TwoCameraMock(), registry=registry) as (client, session, _transport):
        await _cleared(client)
        moves = _nudges(*range(1, steps + 1), slips=2)
        report, seen = await _chain(client, [*moves, {"verb": "observe"}])
        assert _steps_charged(session) == 3
    last = steps + 1
    assert done == [1, 2] and report["ok"] is False
    assert [(s["step"], s["ok"]) for s in report["steps"]] == [(1, True), (2, False), (last, True)]
    assert report["summary"] == (
        f"1 of {last} done; 2, nudge, did not do what was asked; {between}"
        f"{last}, observe, shows where it ended"
    )
    assert [c.type for c in seen] == ["text", "text", "image", "text", "image"]


async def test_an_answer_says_each_thing_once_and_on_one_line() -> None:
    """A chat gives its LLM every answer again with each one that follows it."""
    async with connected(TwoCameraMock(), registry=_registry([]), log=False) as (client, _s, _t):
        await _cleared(client)
        alone = (await client.call_tool("robot_observe", {})).content[0].text
        steps = [*_nudges(1, 2, slips=2), {"verb": "observe"}]
        answer = (await client.call_tool("robot_run_verbs", {"steps": steps})).content
        nobody = await client.call_tool("robot_run_verbs", {"steps": steps, "robot": "nobody"})
    report = json.loads(answer[0].text)
    assert [s["summary"] for s in report["steps"]] == [
        "nudged 1",
        "nudge 2 slipped.",
        "its pictures follow",
    ]
    assert answer[1].text == alone, "and what it saw stands beside them, as it does alone"
    words = "\n".join(c.text for c in answer if c.type == "text")
    assert [words.count(said) for said in ("nudged 1", "nudge 2 slipped.", alone)] == [1, 1, 1]
    for text in (answer[0].text, nobody.content[0].text):
        assert text == json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))


@pytest.mark.parametrize(
    "steps",
    [
        [],
        _nudges(*range(CHAIN_MAX + 1)),
        [{"params": {"n": 1}}],
        [{"verb": "nudge", "n": 1}],
        [{"verb": "nudge", "params": {"n": 1}, "robot": "another"}],
        [{"verb": "nudge", "params": [1]}],
        [{"verb": 7, "params": {"n": 1}}],
        ["nudge"],
        {"verb": "nudge", "params": {"n": 1}},
        "nudge",
        None,
    ],
)
async def test_a_chain_of_another_shape_is_refused_and_runs_nothing(steps: Any) -> None:
    done: list[int] = []
    async with connected(registry=_registry(done)) as (client, session, _transport):
        await _cleared(client)
        result = await client.call_tool("robot_run_verbs", {"steps": steps})
        assert result.is_error, result
        assert done == [] and session.calls == 0


async def test_the_longest_chain_runs_and_so_does_one_sent_as_text() -> None:
    """Some clients send a list as the JSON of it, which the SDK reads."""
    done: list[int] = []
    async with connected(registry=_registry(done)) as (client, _session, _transport):
        await _cleared(client)
        report, _ = await _chain(client, json.dumps(_nudges(*range(CHAIN_MAX))))
        assert report["ok"] and done == list(range(CHAIN_MAX))


async def test_the_tool_tells_a_client_the_shape_of_a_step() -> None:
    async with connected() as (client, _session, _transport):
        tools = {t.name: t for t in (await client.list_tools()).tools}
    tool = tools["robot_run_verbs"]
    steps = tool.input_schema["properties"]["steps"]
    assert (steps["minItems"], steps["maxItems"]) == (1, CHAIN_MAX)
    step = tool.input_schema["$defs"][steps["items"]["$ref"].rsplit("/", 1)[1]]
    assert set(step["properties"]) == {"verb", "params"} and step["required"] == ["verb"]
    assert step["additionalProperties"] is False
    assert f"up to {CHAIN_MAX}" in (tool.description or "")


async def test_a_dry_run_of_a_chain_sends_nothing_and_says_so() -> None:
    async with connected(dry_run=True) as (client, _session, transport):
        await _cleared(client)
        move = {"verb": "move", "params": {"vx": 0.2, "duration_s": 1.0}}
        report, _ = await _chain(client, [move, {"verb": "kick"}])
        assert transport.intents == []
    assert report["ok"] and report["summary"] == "[dry-run] 2 of 2 done"
    assert [s["summary"] for s in report["steps"]] == [
        "[dry-run] move not sent",
        "[dry-run] kick not sent",
    ]


async def test_a_chain_meets_the_verdict_and_an_aborted_session_as_one_call_does() -> None:
    """The look at its end does too: it is taken before the verdict and not after an abort, as
    `robot_observe` is."""
    done: list[int] = []
    move_and_look = [*_nudges(1), {"verb": "observe"}]
    async with connected(TwoCameraMock(), registry=_registry(done)) as (client, s, _transport):
        report, _ = await _chain(client, [{"verb": "report_state"}, *_nudges(2, 3)])
        assert [step["ok"] for step in report["steps"]] == [True, False], "looking needs no verdict"
        assert "robot_assess_task" in report["steps"][1]["summary"]
        report, seen = await _chain(client, move_and_look)
        assert report["summary"].endswith("; 2, observe, shows where it ended")
        assert [c.type for c in seen].count("image") == 2
        await _cleared(client)
        s.executor.abort.set()
        report, _ = await _chain(client, _nudges(1, 2))
        assert report["summary"].startswith("0 of 2 done; 1, nudge, did not do what was asked; ")
        assert "session aborted" in report["steps"][0]["summary"]
        report, seen = await _chain(client, move_and_look)
        assert report["summary"].endswith("; 2, observe, failed too") and not seen
        alone = (await client.call_tool("robot_observe", {})).content
        assert [c.type for c in alone].count("image") == 0
        assert report["steps"][-1]["summary"] in alone[0].text
    assert done == []


async def test_a_budget_spent_in_the_middle_of_a_chain_ends_it() -> None:
    async with connected() as (client, session, _transport):
        assert _data(await client.call_tool("robot_load_glotfile", {"path": "hello-world"}))["ok"]
        report, _ = await _chain(client, [{"verb": "quack"}] * 7)
        assert _steps_charged(session) == 5
    asked = "5 of 7 done; 6, quack, did not do what was asked; 7 was not tried"
    assert report["summary"] == asked
    assert report["steps"][-1]["summary"].startswith("budget")


async def test_a_stop_sent_beside_a_chain_ends_the_whole_of_it() -> None:
    """The stop comes while the first step runs, and that step ends well all the same. The next one
    starts after the stop, so nothing of its own would tell it of the brake."""
    done: list[int] = []
    running, go_on = asyncio.Event(), asyncio.Event()

    async def wait(_ctx: VerbContext, _params: Any) -> VerbResult:
        running.set()
        await go_on.wait()
        return VerbResult.success("waited")

    registry = _registry(done)
    registry.register(Verb(name="wait_here", description="d", execute=wait))
    async with connected(registry=registry) as (client, _session, _transport):
        await _cleared(client)
        chain = asyncio.create_task(_chain(client, [{"verb": "wait_here"}, *_nudges(2, 3)]))
        async with asyncio.timeout(HANG_S):
            await running.wait()
            assert _data(await client.call_tool("robot_run_verb", {"verb": "stop"}))["ok"]
            go_on.set()
            report, _ = await chain
        assert done == [], "a step began after the brake was pulled"
        assert report["summary"].startswith("1 of 3 done; 2, nudge, did not do what was asked; ")
        assert "a stop was sent" in report["steps"][1]["summary"]
        # the brake was for that chain: the next one, asked for after it, runs
        assert (await _chain(client, _nudges(4)))[0]["ok"] and done == [4]


async def test_a_client_that_gives_up_on_a_chain_gives_up_on_all_of_it() -> None:
    """A chain is one call, so its cancel reaches the step that is running, whose stop goes out as
    any cancelled verb's does, and no other step starts."""
    done: list[int] = []
    running = asyncio.Event()

    async def hang(ctx: VerbContext, _params: Any) -> VerbResult:
        running.set()
        await asyncio.Event().wait()
        return VerbResult.success("never")

    registry = _registry(done)
    registry.register(Verb(name="hang", description="d", execute=hang))
    async with connected(registry=registry) as (client, session, transport):
        await _cleared(client)
        steps = [ChainStep(verb="hang"), ChainStep(verb="nudge", params={"n": 2})]
        chain = asyncio.create_task(session.run_chain(steps))
        async with asyncio.timeout(HANG_S):
            await running.wait()
            chain.cancel()
            with pytest.raises(asyncio.CancelledError):
                await chain
        assert done == []
        assert [i.kind for i in transport.intents] == ["stop"]


class _LosesItsBus(MockTransport):
    """A body whose adapter raises an error of its own once `lost` is set, which is none of the
    errors a transport is asked to raise."""

    lost = False

    async def get_state(self) -> RobotState:
        if self.lost:
            raise RuntimeError("the bus is gone")
        return await super().get_state()


async def test_a_read_that_raises_still_tells_which_steps_were_done() -> None:
    body = _LosesItsBus()

    async def last(_ctx: VerbContext, _params: Any) -> VerbResult:
        body.lost = True
        return VerbResult.success("moved")

    registry = _registry([])
    registry.register(Verb(name="last_move", description="d", execute=last))
    async with connected(body, registry=registry) as (client, _session, _transport):
        await _cleared(client)
        report, _ = await _chain(client, [{"verb": "last_move"}, *_nudges(2)])
    assert [(s["verb"], s["ok"]) for s in report["steps"]] == [
        ("last_move", True),
        ("nudge", False),
    ]
    assert "the bus is gone" in report["steps"][1]["summary"]


async def test_a_chain_without_the_log_and_one_for_nobody() -> None:
    done: list[int] = []
    async with connected(registry=_registry(done), log=False) as (client, _session, _transport):
        await _cleared(client)
        report, _ = await _chain(client, _nudges(1))
        assert set(report) == {"ok", "summary", "steps"}
        report, _ = await _chain(client, _nudges(2), robot="nobody")
        assert report["ok"] is False and "unknown robot 'nobody'" in report["error"]
    assert done == [1]
