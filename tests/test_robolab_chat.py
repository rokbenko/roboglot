"""The program that flies where the LLM answers by a Chat Completions API (`evalrun/chat.py`).

The service and the robot's server on either side of it are stand-ins (`robolab_fake_chat.py`), and
the service turns down whatever a strict one would. The program always has the command line that
`pilot.Recipe` makes. Where its process is what is tried, `pilot.Session` starts it as the runner
does, and elsewhere it runs in the test's own (`Seat.here`), since its imports take longer than all
it does. Three tests have the real server of Roboglot's, and three have the whole runner around it.

What only the real service can show is not here: whether its LLM thinks and calls as it is asked
to, and what its own words for a limit are.
"""

from __future__ import annotations

import _thread
import base64
import dataclasses
import hashlib
import io
import json
import os
import re
import signal
import socket
import ssl
import sys
import threading
import time
import urllib.error
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from email.utils import formatdate
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageColor

from roboglot.mcp_server import build_team_server
from roboglot_robolab import describe, make
from roboglot_robolab.evalrun import chat, cli, llms, pilot, probe, runner, stream
from roboglot_robolab.evalrun import ledger as ledgers
from roboglot_robolab.evalrun.pointing import UNITS, USUAL, WORDS
from tests.robolab_fake_chat import (
    DOCUMENTED,
    KEY,
    LLM,
    PATIENCE_S,
    TOO_BIG,
    TOO_LONG,
    TOO_MANY,
    USAGE,
    Asked,
    Chat,
    Reply,
    answer,
    call,
    calls,
    log_of,
    picture,
    refuses,
    says,
)
from tests.robolab_fake_claude import ENDED, OVER

FAKE = Path(__file__).with_name("robolab_fake_chat.py")
WORLD = Path(__file__).with_name("robolab_fake_claude.py")
"""Its `engine` is a quick simulator, and its `robot` a server that is seated at one."""
NAME = pilot.BILLINGS["nebius"]
KIMI = "moonshotai/Kimi-K3.1-Pro"
SESSION = "0e0c3a52-5ad1-4b5c-9f0e-2f1d8c6b7a90"
INSTRUCTION = "Do what the test asks."
PROMPT = "You drive an arm, and \u017eivjo is a word of its prompt."


def look() -> dict[str, Any]:
    return call("robot_observe")


def soon(true: Callable[[], Any], what: str) -> Any:
    """Waits until something is so, and fails in words where it never is."""
    by = time.monotonic() + PATIENCE_S
    while not (found := true()):
        assert time.monotonic() < by, f"it never came to this: {what}"
        time.sleep(0.01)
    return found


class Seat:
    """One session: the folder it flies from, what it runs in and its record, which here would hold
    the key where anything said it."""

    def __init__(
        self,
        folder: Path,
        service: Chat,
        plan: Mapping[str, Any],
        base: Mapping[str, str],
        **recipe: Any,
    ) -> None:
        folder.mkdir()
        self.folder = folder
        self.plan = folder / "plan.json"
        self.plan.write_text(json.dumps(plan), "utf-8")
        self.base = {NAME: KEY, **base}
        self.recipe = pilot.Recipe(
            **{
                "claude": (),
                "claude_code": "",
                "llm": LLM,
                "effort": "high",
                "prompt": PROMPT,
                "glotfile": None,
                "robot": "robolab:mock",
                "server": (sys.executable, "-S", str(FAKE), "robot", str(self.plan)),
                "billing": "nebius",
                "api": service.url,
                "wait_s": 0.0,  # or it would wait for hours where a service stays in trouble
                **recipe,
            }
        )
        self.air = pilot.Air.make(folder / "air", SESSION)
        self.record = stream.Record(folder / "stream.jsonl")
        self.session = pilot.Session(
            self.recipe,
            self.air,
            self.record,
            session=SESSION,
            instruction=INSTRUCTION,
            address=None,
            base={**os.environ, **self.base},
            folder=folder,
        )

    def here(self, *more: str, resume: bool = False, served: bool = False) -> list[stream.Ending]:
        """The program in this very process, by the same words and between streams of the test's.
        Answers what each of its turns ended with: the first, and one for each of `more`, which it
        is told as soon as it asks what else there is."""
        words = [pilot.RESUME_PROMPT if resume else INSTRUCTION, *more]
        command = self.recipe.command(self.air, words[0], SESSION, resume=resume, served=served)
        self.record.begin_process(session=SESSION, resume=resume, said=words[0], argv=command)
        endings: list[stream.Ending] = []
        left = deque(words)

        def next_line() -> bytes:
            begun = len(left) < len(words)
            if begun:
                endings.append(stream.ending_of(self.record))
            if not left:
                return b""
            if begun:
                self.record.send_on(SESSION, left[0])
            return pilot.message(left.popleft())

        if not self.recipe.send_on:
            left.popleft()  # that one is on the command line
        said = SimpleNamespace(write=self.record.feed, flush=lambda: None)
        with pytest.MonkeyPatch.context() as here:
            for name, value in self.base.items():
                here.setenv(name, value)
            here.setattr(sys, "stdin", SimpleNamespace(buffer=SimpleNamespace(readline=next_line)))
            here.setattr(sys, "stdout", SimpleNamespace(buffer=said))
            code = chat.main(command[len(pilot.CHAT_PROGRAM) :])
        if len(endings) < len(words) - len(left):  # it left without asking what else there is
            endings.append(stream.ending_of(self.record, code))
        return endings

    def ends(self) -> stream.Ending:
        soon(lambda: not self.session.runs, "its process has ended")
        return self.session.ending()

    def turn(self, words: str) -> stream.Ending:
        """What a turn that begins with `words` ends with, in the process that runs already."""
        self.record.send_on(SESSION, words)
        self.session.say(words)
        return self.turned()

    def turned(self) -> stream.Ending:
        soon(lambda: self.record.result or not self.session.runs, "its turn has ended")
        assert self.record.result, (self.folder / "stderr.log").read_text("utf-8")
        return stream.ending_of(self.record)

    def events(self, kind: str, subtype: str = "") -> list[dict[str, Any]]:
        lines = (self.folder / "stream.jsonl").read_text("utf-8").splitlines()
        said = [json.loads(line) for line in lines]
        return [e for e in said if e["type"] == kind and subtype in ("", e.get("subtype"))]

    def kept(self, kind: str) -> list[dict[str, Any]]:
        """What is kept of the conversation."""
        lines = (self.air.config / "conversation.jsonl").read_text("ascii").splitlines()
        return [line for line in map(json.loads, lines) if line["kind"] == kind]

    def played(self, what: str = "began") -> list[str]:
        """The tools that the robot was asked for."""
        return [line[what] for line in log_of(self.plan) if what in line]

    def close(self) -> None:
        self.session.stop()
        self.record.close()


@pytest.fixture
def seats(tmp_path: Path) -> Iterator[Callable[..., Seat]]:
    made: list[Seat] = []

    def make(
        service: Chat,
        *,
        plan: Mapping[str, Any] | None = None,
        base: Mapping[str, str] | None = None,
        **recipe: Any,
    ) -> Seat:
        made.append(Seat(tmp_path / f"seat-{len(made)}", service, plan or {}, base or {}, **recipe))
        return made[-1]

    yield make
    for seat in made:
        seat.close()


@pytest.fixture
def hurried(monkeypatch: pytest.MonkeyPatch) -> None:
    """As a process it is the same program, which starts sooner, waits next to nothing before it
    asks again, and dies where the script of the service says so."""
    program = (sys.executable, "-P", str(FAKE), "chat", "0.01,0.02", "60")
    monkeypatch.setattr(pilot, "CHAT_PROGRAM", program)


def holds_no_key(folder: Path) -> None:
    """Nor the greater part of it."""
    for path in folder.rglob("*"):
        if path.is_file():
            assert KEY[:16].encode() not in path.read_bytes(), path


def is_begun_by(later: Asked, earlier: Asked) -> bool:
    """Whether a request begins with all that an earlier one was, to the byte."""
    before = json.dumps(earlier.messages)
    rest = {name: value for name, value in later.body.items() if name != "messages"}
    same = rest == {name: value for name, value in earlier.body.items() if name != "messages"}
    return same and json.dumps(later.messages[: len(earlier.messages)]) == before


# ── whole sessions ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("place", llms.PLACES)
def test_a_session_from_its_opening_to_its_last_word(
    place: str, seats: Callable[..., Seat]
) -> None:
    """The process itself, as the runner starts it, and a second turn in the same one. The proxy of
    the environment is not asked the way to this computer, and so hears no key."""
    ways = dataclasses.replace(llms.ways_of(LLM), pictures_in=place)
    steps = [{"step": n, "verb": "move", "ok": True, "summary": "took 1.0 s"} for n in (1, 2)]
    report = json.dumps({"ok": True, "summary": "2 of 2 done", "steps": steps})
    plan = {
        "instructions": "What the server tells every pilot.",
        "calls": [{}, {"pictures": 2}, {"text": report}],
    }
    asked = {"verdict": "feasible", "reason": "it is within reach"}
    chain = {"steps": [{"verb": "move"}, {"verb": "move"}]}
    script = (
        calls(call("robot_assess_task", asked), look(), text=" I look.\n", thinks="Where is it?"),
        calls(call("robot_run_verbs", chain), finish="stop"),
        says("Done."),
        says("Still done."),
    )
    with Chat(*script) as service, Chat() as proxy:
        proxies = {"HTTP_PROXY": proxy.url, "NO_PROXY": ""}
        seat = seats(service, plan=plan, base=proxies, send_on=True, ways=ways)
        seat.session.start()
        ending = seat.turned()
        assert (ending.kind, ending.why) == ("done", "completed"), seat.events("result")
        told = seat.record.totals()
        assert seat.turn("Go on.").kind == "done"
        seat.session.finish()
        assert seat.ends().kind == "done"
        assert proxy.asked == []
    [opening] = seat.events("system", "init")
    assert stream.objections(opening, seat.recipe.expected(SESSION)) == []

    assert (told["whole"], told["turns"], told["llms"]) == (True, 3, [LLM])
    each = {"robot_assess_task": 1, "robot_observe": 1, "robot_run_verbs": 1}
    assert (told["tool_calls"], told["verbs"], told["pictures"]) == (each, {"move": 2}, 2)
    assert told["chains"] == [{"steps": 2, "done": True, "over": False}]
    # three answers that each read 1,000 tokens, 600 of them from the cache, and wrote 50
    tokens = {"input": 1200, "output": 150, "cache_read": 1800, "cache_write": 0}
    assert told["tokens"] == tokens
    assert told["cost_usd"] == pytest.approx((1200 * 0.30 + 1800 * 0.06 + 150 * 0.90) / 1e6)
    assert told["by_llm"] == {LLM: {**tokens, "cost_usd": told["cost_usd"]}}

    first, second, third, last = service.asked
    assert all(one.signed_in for one in service.asked)
    assert first.messages == [
        {"role": "system", "content": f"What the server tells every pilot.\n\n{PROMPT}\n\n{WORDS}"},
        {"role": "user", "content": INSTRUCTION},
    ]
    always = {n: said for n, said in first.body.items() if n not in ("messages", "tools")}
    assert always == {
        "model": LLM,
        "reasoning_effort": "high",
        "max_tokens": ways.longest_answer,
        "temperature": 0.6,
        "top_p": 0.95,
        "tool_choice": "auto",
    }
    assert [tool["function"] for tool in first.body["tools"]] == [
        {"name": name, "description": f"What {name} does.", "parameters": {"type": "object"}}
        for name in pilot.OFFERED
    ]
    said, *after = second.messages[2:]
    ids = [made["id"] for made in said["tool_calls"]]
    assert said == {
        "role": "assistant",
        "content": "I look.",
        "reasoning_content": "Where is it?",
        "tool_calls": [
            {"id": id, "type": "function", "function": {"name": n, "arguments": json.dumps(given)}}
            for id, n, given in zip(ids, list(each)[:2], (asked, {}), strict=True)
        ],
    }
    answers = [
        {"role": "tool", "tool_call_id": id, "content": f"call {n} is done"}
        for n, id in enumerate(ids, 1)
    ]
    if place == "answers":
        done, shown = after
        assert (done, shown["role"], shown["tool_call_id"]) == (answers[0], "tool", ids[1])
        first_words = "call 2 is done"
    else:  # they come after what every call of that answer said
        *told_back, shown = after
        assert (told_back, shown["role"]) == (answers, "user")
        first_words = "The pictures of robot_observe:"
    # each caption on a line of its own, for a template that puts nothing between the parts
    assert [part.get("text", "a picture") for part in shown["content"]] == [
        *(first_words, "\ncamera 1:", "a picture", "\ncamera 2:", "a picture"),
    ]
    assert second.pictures == ["2.1", "2.2"]
    assert is_begun_by(second, first) and is_begun_by(third, second)
    assert is_begun_by(last, third) and last.told("user")[-1] == "Go on."
    totals = seat.record.totals()
    assert (totals["whole"], totals["turns"], totals["sent_on"]) == (True, 4, 1)

    # one call after another, and the key nowhere but in the requests
    log = log_of(seat.plan)
    assert [next(iter(line)) for line in log] == ["started", *["began", "ended"] * 3]
    assert log[0]["key_in"] == []
    holds_no_key(seat.folder)


def test_what_an_llm_does_wrong_is_told_to_it(seats: Callable[..., Seat]) -> None:
    """None of it ends the session, or is in a request that a strict service turns down."""
    plan = {"calls": [{}, {"failed": True}, {"refused": "nothing to see"}, {}]}
    script = (
        calls(
            call("robot_run_verb", '{"verb": "move", '),
            call("robot_run_verb", '["move"]'),
            call("robot_run_verb", '{"verb": "move", "params": {"z": NaN}}'),
            call("robot_run_verb", '{"verb": "move", "params": {"z": 1e999}}'),
            call("robot_list"),
            call("robot_observe", "", id=None),
            call("robot_observe", id="twice"),
            call("robot_observe", id="twice"),
        ),
        calls(call("robot_run_verb", {"verb": "move"}, id="twice")),
        says("Done."),
    )
    with Chat(*script) as service:
        seat = seats(service, plan=plan)
        assert [ending.kind for ending in seat.here()] == ["done"], seat.events("result")
        assert len(service.asked) == 3, "none was turned down"
    assert seat.played() == ["robot_observe"] * 3 + ["robot_run_verb"]
    told = service.asked[-1].told("tool")
    assert told[0].startswith("Nothing was called: the arguments are no JSON (Expecting property")
    assert told[1] == "Nothing was called: the arguments have to be one JSON object."
    assert told[2] == "Nothing was called: the arguments are no JSON (NaN is no number of JSON's)."
    assert told[3].startswith("Nothing was called: the arguments are no JSON (Out of range float")
    offered = ", ".join(pilot.OFFERED)
    assert told[4] == f"There is no tool 'robot_list'. Your tools are {offered}."
    assert told[5:7] == ["call 1 is done", "call 2 is done"]
    assert told[7] == "robot_observe failed: nothing to see"
    assert told[8] == "call 4 is done"
    results = [event["message"]["content"][0] for event in seat.events("user")]
    assert [result["is_error"] for result in results] == [*[True] * 5, *[False, True, True, False]]
    assert len({result["tool_use_id"] for result in results}) == 9
    totals = seat.record.totals()
    assert totals["tool_calls"] == {"robot_list": 1, "robot_observe": 3, "robot_run_verb": 5}


def _words(said: str) -> dict[str, str]:
    return {"type": "text", "text": said}


def test_an_answer_that_is_none_is_asked_for_again(seats: Callable[..., Seat]) -> None:
    """It was paid for, and the LLM is told of it only where it was cut off. The second turn of the
    same process ends with three in a row, as the LLM's own doing. Where the service broke off all
    three, it is not."""
    half = call("robot_run_verb", '{"verb": "mo')
    script = (
        answer(None, thinks="I think, and say nothing."),
        calls(half, text="I mo", finish="length"),
        calls(look()),
        says("Done."),
        says("I mov", finish="abort"),
        answer("", [], finish="length", usage={"prompt_tokens": 9, "completion_tokens": 7}),
        answer("\n", usage=None),
    )
    with Chat(*script) as service:
        seat = seats(service, send_on=True)
        first, second = seat.here("Go on.")
    assert (first.kind, first.why) == ("done", "completed")
    assert (second.kind, second.why) == ("done", "no_answer")
    assert len(service.asked) == 7
    same = [json.dumps(one.body) for one in service.asked]
    assert same[0] == same[1] and same[4] == same[5]
    # one that was cut off is asked for with a word more, and the word stays where it was said
    less = _words("\n" + chat.THINK_LESS)
    first, after = service.asked[1].body["messages"], service.asked[2].body["messages"]
    assert after == [*first[:-1], {"role": "user", "content": [_words(INSTRUCTION), less]}]
    assert service.asked[3].body["messages"][: len(after)] == after
    assert service.asked[4].told("user")[-1] == "Go on."
    assert service.asked[6].told("user")[-1] == [_words("Go on."), less]
    told = [event["words"] for event in seat.events("system") if event["subtype"] == "told"]
    assert told == [chat.THINK_LESS] * 2
    assert "I mo" not in same[-1] and "say nothing" not in same[-1]
    again = [event.get("asked_again") for event in seat.events("assistant")]
    assert again == ["empty", "cut off", None, None, "cut off", "cut off", "empty"]
    assert seat.played() == ["robot_observe"]
    assert len([line for line in log_of(seat.plan) if "started" in line]) == 1
    totals = seat.record.totals()
    assert (totals["whole"], totals["turns"], totals["sent_on"]) == (True, 7, 1)
    assert (totals["tokens"]["output"], totals["tokens"]["cache_read"]) == (257, 3000)
    with Chat(*[says("I mov", finish=how) for how in ("abort", "error", "abort")]) as service:
        [ending] = seats(service).here()
    assert (ending.kind, ending.sure) == ("outside", False)
    assert ending.why.endswith("3 answers in a row were cut off")


@pytest.mark.parametrize(
    "words",
    [
        '<tool_call>\n{"name": "robot_observe", "arguments": {}}\n</tool_call>',
        "I look once more.\n\n<function=robot_observe>\n</function>",
    ],
)
def test_a_call_that_the_service_left_in_the_text_is_no_last_word(
    seats: Callable[..., Seat], words: str
) -> None:
    """Nemotron writes its calls as text, and the service makes calls of them. What it cannot read
    as one comes back as the answer's words, and the pilot has not stopped."""
    with Chat(says(words), calls(look()), says("Done.")) as service:
        seat = seats(service)
        [ending] = seat.here()
    assert (ending.kind, ending.why) == ("done", "completed")
    assert service.asked[0].body == service.asked[1].body, "and it is told nothing of that"
    assert seat.played() == ["robot_observe"]
    again = [event.get("asked_again") for event in seat.events("assistant")]
    assert again == ["garbled", None, None]


def test_a_service_may_write_the_llms_name_otherwise(seats: Callable[..., Seat]) -> None:
    """Its answers keep the name that was on them, and cost what the LLM costs."""
    otherwise = LLM.partition("/")[2].lower()
    with Chat(says("Done.", llm=otherwise)) as service:
        seat = seats(service)
        seat.here()
    totals = seat.record.totals()
    assert (totals["llms"], list(totals["by_llm"])) == ([otherwise], [otherwise])
    assert totals["cost_usd"] == pytest.approx((400 * 0.30 + 600 * 0.06 + 50 * 0.90) / 1e6)


STEPS = [
    {"step": 1, "verb": "move", "ok": True, "summary": "took 1.0 s"},
    {"step": 2, "verb": "grip", "ok": False, "summary": ENDED},
    {"step": 4, "verb": "observe", "ok": False, "summary": f"cannot observe: {OVER}"},
]


@pytest.mark.parametrize(
    ("tool", "said"),
    [
        ("robot_run_verb", {"ok": False, "summary": ENDED, "data": {}}),
        ("robot_run_verb", {"ok": False, "summary": f"cannot move: {OVER}", "data": {}}),
        ("robot_run_verbs", {"ok": False, "summary": "1 of 4 done", "steps": STEPS}),
        ("robot_observe", f"arm: cannot observe: {OVER}"),
    ],
    ids=["as a verb ran", "before a verb", "in a chain", "before a look"],
)
def test_nothing_more_is_asked_once_the_episode_is_over(
    tool: str, said: Any, seats: Callable[..., Seat]
) -> None:
    """One more answer for a closing sentence cost 2.6% of all that Kimi's flights had cost, and
    nothing in it could count. What else the last answer asks for is still answered."""
    words = said if isinstance(said, str) else json.dumps(said)
    with Chat(calls(look()), calls(call(tool, {"verb": "move"}), look())) as service:
        seat = seats(service, plan={"calls": [{"pictures": 1}, {"text": words}]})
        [ending] = seat.here()
        assert service.at == len(service.asked) == 2
    assert (ending.kind, ending.why) == ("done", stream.HEARD_OVER)
    assert seat.played("ended") == ["robot_observe", tool, "robot_observe"]
    assert [line["text"] for line in seat.kept("result")][1:] == [words, "call 3 is done"]
    totals = seat.record.totals()
    assert (totals["whole"], totals["turns"], totals["tokens"]["output"]) == (True, 2, 100)


async def test_the_real_server_says_that_the_episode_is_over_and_no_llm_can(tmp_path: Path) -> None:
    """An LLM that writes these very words wherever a tool takes a text, and the server that flies,
    before and after the end of an episode of the small world."""
    from tests.test_robolab_chain import flown

    words, wait = stream.OVER, {"verb": "wait", "params": {"seconds": 1}}
    verdict = ("robot_assess_task", {"verdict": "feasible", "reason": words})
    asks = [
        verdict,
        ("robot_assess_task", {"verdict": words, "reason": words}),
        ("robot_run_verb", {"verb": words}),
        ("robot_run_verb", {"verb": f"cannot wait: {words}"}),
        ("robot_run_verb", {"verb": "wait", "params": {"seconds": words}}),
        ("robot_run_verb", {"verb": "wait", "params": {words: 1}}),
        ("robot_run_verb", {"verb": "zoom", "params": {"camera": words, "u": 9, "v": 9}}),
        ("robot_run_verb", {**wait, "robot": words}),
        ("robot_run_verbs", {"steps": [wait, {"verb": words}]}),
        ("robot_run_verbs", {"steps": [{"verb": "measure", "params": {"camera": words}}]}),
        ("robot_observe", {"robot": words}),
        ("robot_observe", {"robot": f"arm: cannot observe: {words}"}),
        verdict,
        ("robot_observe", {}),
        ("robot_run_verb", wait),
    ]
    episode = ("--task", "one-on-the-slab", "--num-runs", "1", "--time-limit", "4")
    async with flown(tmp_path / "results", *episode) as pilot:
        listed = (await pilot.client.list_tools()).tools
        robot = chat.Robot(pilot.client, "", tuple(listed))

        async def over(tool: str, asked: dict[str, Any]) -> bool:
            blocks, _ = await robot.call(chat.Call("one", tool, asked))
            assert blocks[0]["text"], (tool, asked)
            return stream.says_over(tool, blocks)

        assert [ask for ask in asks if await over(*ask)] == []
        longer = {"verb": "wait", "params": {"seconds": 5}}
        assert await over("robot_run_verbs", {"steps": [wait, longer, {"verb": "observe"}]})
        assert await over("robot_run_verb", wait)
        assert await over("robot_observe", {})
        assert not await over(*verdict), "it says nothing but the LLM's own words"


TWICE = 1 + 2
"""How often one request goes out where there are two waits for it and no time after them."""


ENDS = dict.fromkeys(chat.WAITED_OUT, "outside") | {"invalid_request": "error"}
"""What a turn ends as by the kind of the error. It is `operator` for every other."""


def test_what_the_service_says_is_judged(
    seats: Callable[..., Seat], monkeypatch: pytest.MonkeyPatch
) -> None:
    """All that its own description shows, what else a service may do, and no answer at all, each in
    a turn of its own. One repeats the key as it turns it down, which came with a line's end."""
    monkeypatch.setattr(chat, "RETRIES_S", (0.01, 0.02))
    monkeypatch.setattr(chat, "LONGEST_WAIT_S", 0.03)
    with Chat() as elsewhere, Chat(says("Done.")) as service:
        cases: list[tuple[Reply, str]] = [
            *DOCUMENTED,
            (refuses(401, f"Incorrect API key provided: {KEY}"), "authentication_failed"),
            (refuses(408), "server_error"),
            (Reply(302, headers={"Location": elsewhere.url}), "model_not_found"),
            (Reply(307, headers={"Location": elsewhere.url}), "model_not_found"),
            # an error that comes as an answer
            (Reply(body=refuses(402, "no credits are left").body), "billing_error"),
            (Reply(body=refuses(503, "the engine is overloaded").body), "overloaded"),
            (Reply(body={"choices": []}), "server_error"),
            (Reply(body=b"<html>busy</html>"), "server_error"),
            (Reply(hangs_up="at once"), "unknown"),
            (Reply(hangs_up="halfway", body={"choices": ["x" * 1000]}), "unknown"),
        ]
        for reply, _ in cases:
            service.more(*[reply] * TWICE)
        # and what is over before the program gives up is no more than a wait
        service.more(refuses(503), Reply(hangs_up="at once"), says("Done."))
        service.more(answer(None, finish="content_filter"))
        seat = seats(service, send_on=True, base={NAME: f"{KEY}\r\n"})
        first, *endings, after, declined = seat.here(*["Go on."] * (len(cases) + 2))
        assert service.at == len(service.script) == len(service.asked)
        assert all(asked.signed_in for asked in service.asked)
        assert elsewhere.asked == [], "a redirect is not followed"
    assert [first.kind, after.kind, declined.kind] == ["done", "done", "declined"]
    waited: list[str] = []
    for (reply, error), ending in zip(cases, endings, strict=True):
        assert (ending.kind, ending.sure) == (ENDS.get(error, "operator"), True), (reply, ending)
        assert ending.why.startswith((f"{error}: ", "error: ", "connection: ")), ending
        if isinstance(reply.body, dict) and "error" in reply.body and error != "unknown":
            words = reply.body["error"]["message"].strip().replace(KEY, "<removed>")
            assert words in ending.why, ending
        waited += [error] * 2
    waits = seat.events("system", "api_retry")
    assert [wait["error"] for wait in waits] == [*waited, "overloaded", "unknown"]
    # and how long each request took that came to nothing, the last ones too
    failed = [event for event in seat.events("assistant") if "error" in event]
    assert len(failed) == len(cases)
    assert all(0 <= event["failed_after_ms"] < 60_000 for event in (*waits, *failed))
    # as long as the service asks for, where it does: 30 s, which this test has no time for
    assert {wait["retry_delay_ms"] for wait in waits if "rate limits" in wait["words"]} == {30}
    assert {wait["retry_delay_ms"] for wait in waits if wait["error"] == "overloaded"} == {10, 20}
    totals = seat.record.totals()
    assert totals["whole"] and totals["turns"] == 3
    holds_no_key(seat.folder)


def test_a_service_in_trouble_is_waited_for_in_the_same_process(
    seats: Callable[..., Seat], monkeypatch: pytest.MonkeyPatch
) -> None:
    """For as long as the runner lets it, and whatever the service says meanwhile, also that it does
    not know the key, the LLM or the account any more. Nothing is lost: the robot's server is the
    one that has the verdict, and the LLM is asked the very same."""
    monkeypatch.setattr(chat, "RETRIES_S", (0.01, 0.02))
    trouble = [
        *(refuses(status) for status in (500, 401, 502, 402, 503, 403, 504, 404, 529, 408)),
        *(refuses(status) for status in (429, 400, 422)),
        Reply(302, headers={"Location": "http://127.0.0.1:1"}),
        Reply(body=b"<html>busy</html>"),
        Reply(body={"choices": []}),
        Reply(hangs_up="at once"),
        Reply(hangs_up="halfway", body={"choices": ["x" * 1000]}),
    ]
    verdict = call("robot_assess_task", {"verdict": "feasible", "reason": "it is"})
    script = calls(verdict, look()), *trouble, calls(look()), says("Done.")
    with Chat(*script) as service:
        seat = seats(service, plan={"calls": [{}, {"pictures": 2}]}, wait_s=600.0)
        [ending] = seat.here()
        assert service.at == len(service.script) == len(service.asked)
    assert (ending.kind, ending.why) == ("done", "completed"), ending
    _, *same, last = service.asked
    assert len(same) == len(trouble) + 1 and all(one.body == same[0].body for one in same)
    assert is_begun_by(last, same[0]) and last.pictures == ["2.1", "2.2"]
    assert len([line for line in log_of(seat.plan) if "started" in line]) == 1
    assert seat.played() == ["robot_assess_task", "robot_observe", "robot_observe"]
    waits = [wait["retry_delay_ms"] for wait in seat.events("system", "api_retry")]
    assert waits == [10, *[20] * (len(trouble) - 1)]
    assert seat.record.unanswered == 0.0


@pytest.mark.parametrize("served", [False, True])
def test_a_key_is_wrong_from_the_start_or_the_service_has_trouble_with_it(
    served: bool, seats: Callable[..., Seat], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first request of all is turned down for its key. That ends the session at once, unless
    the service has answered another one of the same run with it."""
    monkeypatch.setattr(chat, "RETRIES_S", (0.01,))
    with Chat(refuses(401), says("Done.")) as service:
        [ending] = seats(service, wait_s=600.0).here(served=served)
        assert (ending.kind, len(service.asked)) == (("done", 2) if served else ("operator", 1))


@pytest.mark.parametrize(
    ("served", "within_s", "asks"), [(True, 600.0, 9), (True, 0.0, 3), (False, 600.0, 3)]
)
def test_a_request_that_the_service_will_not_have_is_sent_for_a_while_where_it_has_answered(
    served: bool,
    within_s: float,
    asks: int,
    seats: Callable[..., Seat],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A service that has answered says eight times that it cannot load what it is sent. One that
    never has is asked three times in all, and so is one that says so for longer than that."""
    monkeypatch.setattr(chat, "RETRIES_S", (0.01,))
    monkeypatch.setattr(chat, "WRONG_S", within_s)
    wrong = refuses(400, "Failed to load the input")
    with Chat(*[wrong] * 8, says("Done.")) as service:
        [ending] = seats(service, wait_s=600.0).here(served=served)
        assert (ending.kind, len(service.asked)) == ("done" if asks == 9 else "error", asks)


def test_a_request_that_hangs_goes_out_again_at_once_and_then_with_more_time(
    seats: Callable[..., Seat], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first is never answered. The second begins to be, a blank at a time, each of them well
    within what a socket waits for. The third takes longer than either had, and is heard."""
    whole = max(chat.ANSWER_S) + 3 * chat.CONNECT_S
    assert whole < runner.Options(max_sessions=1).silent_s, "or the runner would end it first"
    monkeypatch.setattr(chat, "CONNECT_S", 0.5)
    monkeypatch.setattr(chat, "ANSWER_S", (0.5, 1.0, 60.0))
    monkeypatch.setattr(chat, "RETRIES_S", (0.01,))
    never = says("Too late.", held=threading.Event())
    with Chat(never, says("Never.", drips=True), says("Done.", after_s=3.0)) as service:
        seat = seats(service)
        [ending] = seat.here()
        first, second, third = (asked.body for asked in service.asked)
    assert (ending.kind, ending.why) == ("done", "completed"), ending
    assert first == second == third
    waits = seat.events("system", "api_retry")
    assert [(wait["retry_delay_ms"], wait["error"]) for wait in waits] == [
        (0, "unknown"),
        (10, "unknown"),
    ]
    assert "timed out" in waits[0]["words"] and "no whole answer in 2.5 s" in waits[1]["words"]
    # and all that time is the service's
    assert waits[0]["failed_after_ms"] >= 450 and waits[1]["failed_after_ms"] >= 2400


def test_the_key_is_taken_out_before_an_error_is_cut(seats: Callable[..., Seat]) -> None:
    """Of what a service says as it turns a request down, 500 characters are kept."""
    said = f"HTTP 401: {'x' * 470}{KEY}"
    assert said[:500].endswith(KEY[:20])
    with Chat(Reply(401, {"error": {"message": said.removeprefix("HTTP 401: ")}})) as service:
        seat = seats(service)
        [ending] = seat.here()
    assert ending.kind == "operator" and KEY[:16] not in ending.why
    [end] = seat.events("result")
    assert end["result"] == said.replace(KEY, "<removed>")
    holds_no_key(seat.folder)


def test_a_robots_server_that_does_not_come_up(seats: Callable[..., Seat]) -> None:
    with Chat() as service:
        seat = seats(service, plan={"starts": False})
        assert len(seat.here()) == 1
        assert service.asked == []
    [opening] = seat.events("system", "init")
    assert stream.server_failed(opening, seat.recipe.expected(SESSION))
    assert stream.objections(opening, seat.recipe.expected(SESSION))
    assert "did not come up" in seat.events("result")[0]["result"]


def test_a_session_goes_on_after_whatever_ended_its_process(
    seats: Callable[..., Seat], hurried: None
) -> None:
    """Killed in the middle of a call, with half a line in its file, and then by its robot's server,
    which dies. The LLM is told of every call whose answer nobody heard, and all that was said
    before is there."""
    plan = {"calls": [{"pictures": 1}, {"then": "hangs"}, {}, {"then": "dies"}]}
    move = {"verb": "move"}
    script = (
        calls(look(), text="I look."),
        calls(call("robot_run_verb", move), look()),
        calls(look()),
        calls(call("robot_run_verb", move)),
        says("Done."),
    )
    with Chat(*script) as service:
        seat = seats(service, plan=plan)
        seat.session.start()
        soon(lambda: len(seat.played()) == 2, "the second call has begun")
        seat.session.stop()
        assert seat.session.ending().kind == "outside"
        with open(seat.air.config / "conversation.jsonl", "a", encoding="ascii") as kept:
            kept.write('{"kind": "result", "call": "')
        [ending] = seat.here(resume=True)
        assert (ending.kind, ending.sure) == ("outside", False), ending
        assert "the robot's server is gone" in ending.why
        assert [ending.kind for ending in seat.here(resume=True)] == ["done"]
        assert len(service.asked) == 5, "none was turned down"
    assert seat.played("ended") == ["robot_observe", "robot_observe"]
    _, second, third, fourth, last = service.asked
    assert is_begun_by(third, second) and is_begun_by(fourth, third) and is_begun_by(last, fourth)
    assert last.messages[1]["content"] == INSTRUCTION
    heard = ["call 1 is done", chat.CUT_OFF, chat.CUT_OFF, "call 3 is done", chat.CUT_OFF]
    assert [one if isinstance(one, str) else one[0]["text"] for one in last.told("tool")] == heard
    said = [content for content in last.told("user") if isinstance(content, str)]
    assert said == [INSTRUCTION, *[pilot.RESUME_PROMPT] * 2]
    assert last.pictures == ["1.1"]
    totals = seat.record.totals()
    assert (totals["whole"], totals["turns"], totals["tokens"]["output"]) == (True, 5, 250)
    assert totals["tool_calls"] == {"robot_observe": 3, "robot_run_verb": 2}


def test_a_service_that_takes_fewer_pictures_is_asked_with_as_many(
    seats: Callable[..., Seat],
) -> None:
    """Its number is kept to from then on, by a later process too, which goes on from the very
    request that the one before made."""
    plan = {"calls": [{"pictures": 2}] * 6}
    looks = [calls(look()) for _ in range(4)]
    with Chat(*looks, says("Done."), most_pictures=5) as service:
        seat = seats(service, plan=plan)
        assert [ending.kind for ending in seat.here()] == ["done"], seat.events("result")
        assert service.at == 5
        sent = [len(asked.pictures) for asked in service.asked]
        assert sent == [0, 2, 4, 6, 2, 4], "the fourth was turned down, and went again"
        service.more(calls(look()), says("Done."))
        assert [ending.kind for ending in seat.here(resume=True)] == ["done"]
        sent = [len(asked.pictures) for asked in service.asked[6:]]
        assert sent == [4, 2], "none was turned down"
    assert is_begun_by(service.asked[6], service.asked[5])
    [fewer] = seat.events("system", "fewer_pictures")
    assert fewer["most"] == 5
    assert service.asked[-1].pictures == ["5.1", "5.2"]
    left_out = "[2 pictures of an earlier look, taken out to make room for later ones.]"
    assert json.dumps(service.asked[-1].messages).count(left_out) == 4


@pytest.mark.parametrize(
    ("status", "code", "times", "left"),
    [
        (529, None, chat.FULL_TRIES, 2),
        (529, None, chat.FULL_TRIES - 1, 6),
        (529, None, chat.FULL_TRIES + 1, 6),
        (529, None, chat.FULL_TRIES + 2, 2),
        (429, "slow_down", chat.FULL_TRIES, 2),
        (429, None, chat.FULL_TRIES, 6),
        (503, None, chat.FULL_TRIES, 6),
    ],
)
def test_a_service_that_stays_full_gets_the_last_look_alone(
    status: int,
    code: str | None,
    times: int,
    left: int,
    seats: Callable[..., Seat],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It may turn a request down for nothing but its many pictures. So every other try is without
    the older ones, and they stay out once it has taken one of those, in a later process too. New
    ones come in as ever. The record counts it. A limit by the minute is no such thing, and neither
    is a service that is gone."""
    monkeypatch.setattr(chat, "RETRIES_S", (0.01,) * 7)
    busy = refuses(status, "System is overloaded", code=code)
    looks = [calls(look()) for _ in range(3)]
    with Chat(*looks, *[busy] * times, calls(look()), says("Done.")) as service:
        seat = seats(service, plan={"calls": [{"pictures": 2}] * 4})
        assert [ending.kind for ending in seat.here()] == ["done"], seat.events("result")
        service.more(says("Done."))
        assert [ending.kind for ending in seat.here(resume=True)] == ["done"]
        sent = [len(asked.pictures) for asked in service.asked]
    is_full = status == 529 or code == "slow_down"
    tried = [6] * chat.FULL_TRIES + [2 if is_full else 6, 6] * 2
    assert sent == [0, 2, 4, *tried[: times + 1], left + 2, left + 2] and tried[times] == left
    assert service.asked[-1].pictures[-4:] == ["3.1", "3.2", "4.1", "4.2"]
    told = json.dumps(service.asked[-1].messages)
    assert told.count("[2 pictures of an earlier look, taken out") == (6 - left) // 2
    went = [event["pictures"] for event in seat.events("system", "last_look_alone")]
    assert went == ([4] if left == 2 else [])
    assert seat.record.totals().get("busy_cuts", 0) == len(went)


def test_a_session_has_only_so_many_answers(
    seats: Callable[..., Seat], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each is paid for, so a pilot that goes round in a loop is ended, and for good: whatever it is
    told after that, in this process or a later one, nobody is asked. To the runner it has stopped
    by itself, and is no fault of the service's."""
    monkeypatch.setattr(pilot, "MOST_ANSWERS", 3)
    with Chat(calls(look()), answer(None), calls(look())) as service:
        seat = seats(service, send_on=True)
        endings = [*seat.here("Go on.", "Go on."), *seat.here(resume=True)]
        assert len(service.asked) == 3
    assert [(ending.kind, ending.why) for ending in endings] == [("done", "max_answers")] * 4
    assert seat.played() == ["robot_observe"] * 2, "what the last of them asks for is done yet"
    results = seat.events("result")
    assert [(said["subtype"], said["num_turns"]) for said in results] == [("success", 3)] * 4
    assert "3 answers" in results[0]["result"]
    totals = seat.record.totals()
    assert (totals["whole"], totals["turns"], totals["tokens"]["output"]) == (True, 3, 150)


def interrupted(seat: Seat, ending: stream.Ending) -> None:
    assert (ending.kind, ending.sure) == ("outside", False)
    assert "it was interrupted" in ending.why
    totals = seat.record.totals()
    assert (totals["whole"], totals["turns"], totals["tokens"]["output"]) == (True, 1, 50)


def test_an_interrupted_session_says_its_last_account(seats: Callable[..., Seat]) -> None:
    """The signal comes while the service thinks, and finds the program's loop asleep."""
    here = threading.get_ident()
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with Chat(calls(look()), says("Too late.", held=threading.Event())) as service:

            def ctrl_c() -> None:
                service.soon(2)
                time.sleep(0.2)
                if sys.platform == "win32":
                    _thread.interrupt_main()
                else:  # a real one, since that imitation wakes no loop which sleeps here
                    signal.pthread_kill(here, signal.SIGINT)

            presses = threading.Thread(target=ctrl_c, daemon=True)
            presses.start()
            seat = seats(service)
            [ending] = seat.here()
            presses.join()
    finally:
        signal.signal(signal.SIGINT, before)
    interrupted(seat, ending)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no Ctrl-C to send it")
def test_a_process_that_is_interrupted_does_so_too(
    seats: Callable[..., Seat], hurried: None
) -> None:
    with Chat(calls(look()), says("Too late.", held=threading.Event())) as service:
        seat = seats(service)
        seat.session.start()
        service.soon(2)
        seat.session.interrupt()
        interrupted(seat, seat.ends())


def test_the_real_server_is_flown_with(seats: Callable[..., Seat]) -> None:
    """Roboglot's own, with the small world it can bring: what it answers is what the stand-in has
    been made after, and its tools' schemas reach the LLM. A close-up comes alone where nothing has
    moved, under the caption that our loop knows it by."""
    closer = {"camera": "over_shoulder_left_camera", "u": 640, "v": 360, "factor": 2}
    script = (
        calls(
            call("robot_assess_task", {"verdict": "feasible", "reason": "it is within reach"}),
            call("robot_run_verb", {"verb": "move_tool", "params": {"z": 0.3}}),
            look(),
        ),
        calls(call("robot_run_verb", {"verb": "zoom", "params": closer}), look()),
        says("Done."),
    )
    with Chat(*script) as service:
        seat = seats(service, server=pilot.ROBOGLOT)
        assert [ending.kind for ending in seat.here()] == ["done"], seat.events("result")
    [opening] = seat.events("system", "init")
    assert stream.objections(opening, seat.recipe.expected(SESSION)) == []
    first, second, _ = service.asked
    [system] = first.told("system")
    assert system.endswith(f"\n\n{PROMPT}\n\n{WORDS}") and len(system) > 700
    tools = {tool["function"]["name"]: tool["function"] for tool in first.body["tools"]}
    for about in tools.values():
        assert about["description"] and about["parameters"]["type"] == "object", about
    # nothing it reads speaks of what it has not got, and the rest is all there
    read = json.dumps([system, first.body["tools"]])
    absent = (*pilot.KEPT_BACK, ".glot", "composite", "`could`", "`needs`", "chatting with")
    assert not [word for word in absent if word in read], read
    assert "This body: " in system and "Before the first verb that moves the body" in system
    assert set(tools[chat.ASSESS]["parameters"]["properties"]) == {"verdict", "reason", "robot"}
    results = [event["message"]["content"][0] for event in seat.events("user")]
    assert [result["is_error"] for result in results] == [False] * 5, results
    _, *shown = [part for part in second.told("tool")[-1] if part["type"] == "text"]
    captions = [part["text"] for part in shown]
    assert len(captions) == seat.record.totals()["pictures"] - 1 >= 1, shown
    assert all("camera" in caption for caption in captions), captions
    *_, last = seat.kept("result")
    assert [picture["caption"] for picture in last["pictures"]] == [chat.CLOSE_UP] != captions


async def test_what_is_left_out_of_the_servers_words_is_in_them() -> None:
    """Each of it once. So whoever changes those words hears of it here: there may be less to leave
    out then, or something else."""
    serving, _team = build_team_server(
        {"robot": make("mock")}, manifests={"robot": describe("mock")}, memory=False, log=False
    )
    tools = {tool.name: tool for tool in await serving.list_tools()}
    said = [serving.instructions or "", *(tools[name].description or "" for name in pilot.OFFERED)]
    found = [sum(len(words.findall(one)) for one in said) for words in chat.NOT_HERE]
    assert found == [1] * len(chat.NOT_HERE), found
    assert set(chat.NOT_ASKED) < set(tools[chat.ASSESS].input_schema["properties"])


def test_the_real_server_finds_the_same_thing_under_a_spot_in_thousandths(
    seats: Callable[..., Seat],
) -> None:
    """Two sessions in the same small world point at the same two spots, each in its own way. What
    the robot says is the same but for the spots, and each hears its own numbers again, also in a
    second process."""
    camera = "over_shoulder_left_camera"
    heard = {}
    for unit, spots in (
        ("thousandths", [[500, 700], [600, 550]]),
        ("pixels", [[640, 504], [768, 396]]),
    ):
        ways = dataclasses.replace(llms.ways_of(LLM), points_in=unit)
        locate = {"verb": "locate", "params": {"camera": camera, "points": spots}}
        u, v = spots[1]
        measure = {"verb": "measure", "params": {"camera": camera, "u": u, "v": v}}
        reason = f"what is at {spots[0]} is small and light"
        verdict = {"verdict": "feasible", "reason": reason}
        script = (
            calls(look(), call("robot_run_verb", locate), call("robot_assess_task", verdict)),
            says("Done."),
            calls(look(), call("robot_run_verbs", {"steps": [measure]})),
            says("Done."),
        )
        with Chat(*script) as service:
            seat = seats(service, server=pilot.ROBOGLOT, ways=ways)
            assert [ending.kind for ending in seat.here()] == ["done"], seat.events("result")
            assert [ending.kind for ending in seat.here(resume=True)] == ["done"]
        looked, located, assessed, _, measured = service.asked[-1].told("tool")
        assert reason in assessed, "it repeats the LLM's words, with its spots as they were"
        words = [looked[0]["text"], located, measured]
        for spot in spots:
            assert f"[{spot[0]}, {spot[1]}]: " in located, located
        assert f"[{u}, {v}]: " in measured, measured
        assert re.search(rf"{camera}: tool point at \[\d+, \d+\]", words[0])
        heard[unit] = [re.sub(r"\[[\d.]+, [\d.]+\]", "[]", one) for one in words]
    assert heard["thousandths"] == heard["pixels"]
    assert "outside the picture" not in str(heard)


# ── the probe ─────────────────────────────────────────────────────────────────────────────────


def points(unit: str, off: float = 0.0) -> Reply:
    """Where the marks of the probe's picture are, counted in this unit, and all as far off."""
    wide, high = (1000 / side if unit == "thousandths" else 1 for side in (1280, 720))
    spots = [
        {"colour": colour, "u": (u + off) * wide, "v": v * high}
        for colour, (u, v) in probe.MARKS.items()
    ]
    return calls(call("point", {"spots": spots}))


def probed(service: Chat, folder: Path, llm: str, *more: str) -> int:
    prompt = folder / "prompt.md"
    prompt.write_text(PROMPT, "utf-8")
    return cli.main(
        [
            *("probe", "--billing", "nebius", "--llm", llm, "--effort", "high"),
            *("--api", service.url, "--folder", str(folder / "record")),
            *("--pilot-prompt", str(prompt), *more),
            *("--roboglot", json.dumps([sys.executable, str(WORLD), "robot"])),
        ]
    )


@pytest.mark.parametrize(
    ("answers", "code", "words"),
    [
        ((says("ready"),), 0, "this session may fly"),
        # all that this one says comes as its thinking
        (
            (answer(None, thinks="ready"),) * 3,
            4,
            "came to no answer: 3 answers in a row were empty",
        ),
    ],
    ids=["a service that answers", "one that hands over no answer"],
)
def test_the_probe_finds_a_service_that_hands_over_no_answer(
    answers: tuple[Reply, ...],
    code: int,
    words: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hurried: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An episode counts that as the LLM's own failure, so nothing after the probe would say it."""
    monkeypatch.setenv(NAME, KEY)
    with Chat(*[points("thousandths")] * probe.TIMES, *answers) as service:
        ended = probed(service, tmp_path, LLM)
        assert service.at == len(service.asked) == probe.TIMES + len(answers)
    said = capsys.readouterr().out
    assert (ended, words in said, "MAY NOT FLY" in said) == (code, True, code != 0), said
    holds_no_key(tmp_path)


def test_the_probe_finds_out_how_an_llm_counts_a_pixel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hurried: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One that nobody wrote down is asked in both ways, and its session is flown in the one that
    fits. The picture it is shown has the marks where they are said to be, and it stands where a
    flight has it, at the quality that a flight has it in."""
    monkeypatch.setenv(NAME, KEY)
    llm = "acme/Wonder-2"
    right = [points("thousandths", off) for off in (2.0, 9.0, 5.0)]
    for place, more, apart in (
        ("answers", (), 0),
        ("message", ("--picture-quality", "60"), 24),
    ):
        folder = tmp_path / place
        folder.mkdir()
        with Chat(points("thousandths"), *right, says("ready", llm=llm)) as service:
            assert probed(service, folder, llm, "--pictures-in", place, *more) == 0
            by_pixels, by_thousandths, _, _, session = service.asked
        said = capsys.readouterr().out
        assert (
            "points in    thousandths (--points-in): asked for pixels it is 343 px off and asked "
            "for thousandths it is 9 px off at most\n"
        ) in said
        assert by_pixels.told("system") == [probe.TOLD]
        assert by_thousandths.told("system") == [f"{probe.TOLD}\n\n{WORDS}"]
        assert session.told("system")[0].endswith(WORDS)
        shows = by_pixels.told("tool" if place == "answers" else "user")[-1]
        [url] = [part["image_url"]["url"] for part in shows if part["type"] == "image_url"]
        with Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2]))) as drawn:
            assert (drawn.format, drawn.size) == ("JPEG" if more else "PNG", USUAL)
            for colour, spot in probe.MARKS.items():
                pairs = zip(drawn.getpixel(spot), ImageColor.getrgb(colour), strict=True)
                assert max(abs(there - meant) for there, meant in pairs) <= apart, colour


def marks_asked(unit: str, folder: Path, *script: Reply, key: str = KEY) -> dict[str, Any]:
    """What the question for the marks came to, with Kimi told of a pixel in this unit, or in none.
    Every reply of the script is needed for it, and no more."""
    ways = dataclasses.replace(llms.ways_of(KIMI), points_in=unit)
    with Chat(*script) as service:
        recipe = pilot.Recipe(
            (), "", KIMI, "high", PROMPT, None, billing="nebius", api=service.url, ways=ways
        )
        said = probe.points_of(recipe, {NAME: key}, folder)
        assert service.at == len(service.asked) == len(script)
    assert KEY[:16] not in json.dumps(said)
    holds_no_key(folder)
    return said


def test_the_probe_holds_an_llm_to_the_unit_it_is_flown_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(probe, "RETRIES_S", (0.01,))
    busy, cut = refuses(503, "the service is full"), answer(None, thinks="Hm.", finish="length")
    good = [points("pixels", off) for off in (5.0, 0.0, 1.0)]
    # an answer that was cut off is no answer, in a session either, and so it is asked again
    right = marks_asked("pixels", tmp_path, busy, good[0], cut, cut, *good[1:])
    assert (right["unit"], right["asked"]["pixels"]["off_px"]) == ("pixels", 5)
    assert "objections" not in right
    [wrong] = marks_asked("thousandths", tmp_path, points("pixels"), *good)["objections"]
    assert wrong.startswith("--points-in thousandths is wrong for it: asked for thousandths it is ")
    assert wrong.endswith(" px off and asked for pixels it is 5 px off at most")
    # one that counts it now so and now so is found out too, by its worst answer
    now_so, now_so_again = (*good[:2], points("thousandths")), (points("thousandths"), good[0])
    [torn] = marks_asked("pixels", tmp_path, *now_so, *now_so_again)["objections"]
    assert torn.startswith("it did not find the marks in a picture: asked for pixels it is 343 px")
    # where it says nothing that can be read, nobody knows whether that unit is wrong
    [mute] = marks_asked("pixels", tmp_path, *[cut] * 3, *[points("thousandths")] * 3)["objections"]
    assert mute == (
        "whether --points-in pixels is right did not come out: asked for pixels its answer was cut "
        "off and asked for thousandths it is 0 px off at most"
    )


@pytest.mark.parametrize(
    ("spots", "what"),
    [
        ([], "it named none of the 4 marks"),
        ([{"colour": "red", "u": 1130, "v": 610}], "it named 1 of the 4 marks"),
        ("[[1130, 610]]", "it named none of the 4 marks"),
        ([{"colour": ["red"], "u": 1130, "v": 610}], "it named none of the 4 marks"),
        ([{"colour": "red", "u": 10**400, "v": 610}], "it named none of the 4 marks"),
        ([{"colour": "red", "u": None, "v": 610}, "red", None], "it named none of the 4 marks"),
    ],
    ids=["none", "one of them", "a text", "a list as its colour", "a huge number", "nothing"],
)
def test_the_probe_wants_every_mark_named(
    spots: Any, what: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    odd = calls(call("point", {"spots": spots}))
    said = marks_asked("", tmp_path, *[odd] * 6)
    assert said["unit"] == ""
    assert said["objections"] == [
        f"it did not find the marks in a picture: asked for pixels {what} and asked for "
        f"thousandths {what}"
    ]


def test_a_question_that_got_no_answer_is_no_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A session that calls nothing may go well all the same, and nothing after it would say that
    the arm goes beside everything."""
    monkeypatch.setattr(probe, "RETRIES_S", (0.01,))
    busy, blind = refuses(529, "System is overloaded"), refuses(400, "no image input, please")
    # found in one unit it is known, whatever became of the other question
    known = marks_asked("", tmp_path, *[points("pixels")] * 3, busy, busy)
    assert (known["unit"], "objections" in known) == ("pixels", False)
    assert "no answer yet (overloaded): asked again in 0.01 s\n" in capsys.readouterr().err
    # and asked otherwise a service that says nothing would say nothing either
    for unit, *script in (
        ("", busy, busy),
        ("pixels", busy, busy),
        ("", blind),
        ("pixels", blind),
        ("", refuses(401, f"no such key: {KEY}")),
        ("", points("thousandths"), busy, busy),
        ("pixels", points("pixels"), busy, busy),
    ):
        said = marks_asked(unit, tmp_path, *script)
        [objection] = said["objections"]
        assert said["unit"] == unit
        assert objection.startswith("whether it finds the marks in a picture did not come out: ")
        assert " no answer came: HTTP " in objection


def test_the_probe_flies_no_session_blind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hurried: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The LLM says its word, and its pictures are turned down."""
    monkeypatch.setenv(NAME, KEY)
    with Chat(refuses(400, "no image input, please"), says("ready", llm=KIMI)) as service:
        assert probed(service, tmp_path, KIMI) == 4
    said = capsys.readouterr().out
    assert "THIS SESSION MAY NOT FLY\n  whether it finds the marks in a picture did not " in said
    assert "it said      'ready'" in said


@pytest.mark.parametrize("given", ["neb-key\nof-two-lines", "\u201cneb-key\u201d", "neb key"])
def test_a_key_that_is_none_is_refused_and_never_shown(
    given: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No header takes it, and Python's own error on that has the whole key in it."""
    monkeypatch.setenv(NAME, given)
    with Chat() as service:
        assert probed(service, tmp_path, KIMI) == 2
        assert not service.asked
    said = "".join(capsys.readouterr())
    assert f"{NAME} holds something that is no key: a space, or a letter of no ASCII" in said
    assert "neb" not in said


# ── the whole runner around it ────────────────────────────────────────────────────────────────


def experiment(under: Path, service: Chat, episodes: int) -> list[ledgers.Flight]:
    """What the ledger has of so many episodes of one task, once the runner has flown them."""
    prompt, contract = under / "prompt.md", under / "contract.glot"
    prompt.write_text(PROMPT, "utf-8")
    contract.write_text(cli.CONTRACT.read_text("utf-8"), "utf-8")
    root = under / "experiment"
    code = cli.main(
        [
            *("run", str(root), "--max-sessions", "5", "--poll-s", "0.02", "--keep-free-gb", "0"),
            *("--billing", "nebius", "--llm", LLM, "--effort", "high", "--api", service.url),
            *("--pilot-prompt", str(prompt), "--glotfile", str(contract)),
            *("--roboglot", json.dumps([sys.executable, str(WORLD), "robot"])),
            *("--engine", json.dumps([sys.executable, str(WORLD), "engine"])),
            *("--tasks", "A", "--episodes", str(episodes), "--init-pose-noise", "0.05"),
            *("--practice", "--roboglot-commit", "a" * 40, "--robolab-commit", "b" * 40),
            *("--backoff-s", "0.1"),
        ]
    )
    assert code == 0
    assert service.at == len(service.script) == len(service.asked)
    assert cli.main(["status", str(root)]) == 0
    holds_no_key(root)
    found = ledgers.fold(ledgers.read(root / "ledger.jsonl"))
    assert len(found) == episodes
    for flight in found.values():
        assert (flight.told["whole"], flight.told["llms"], flight.tries) == (True, [LLM], 1)
        assert flight.told["cost_usd"] > 0
    return sorted(found.values(), key=lambda flight: flight.run)


MOVE = {"verb": "move", "params": {"steps": 5}}
WIN = {"verb": "grip", "params": {"steps": 2, "closed": True}}


def test_an_experiment_is_flown_through_the_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hurried: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two episodes. The second pilot looks and looks, until it has had all of its answers, which
    the service names alike, and their calls too. They are counted as four all the same."""
    monkeypatch.setenv(NAME, KEY)
    monkeypatch.setattr(pilot, "MOST_ANSWERS", 4)
    script = (
        calls(look(), call("robot_run_verb", MOVE)),
        calls(call("robot_run_verb", WIN)),
        *[calls(look())] * 4,
    )
    with Chat(*script) as service:
        first, second = experiment(tmp_path, service, 2)
    assert (first.how, first.success, first.waits) == ("episode_over", True, []), first
    assert (first.why, first.told["turns"], first.told["pictures"]) == (stream.HEARD_OVER, 2, 1)
    assert first.told["verbs"] == {"grip": 1, "move": 1}
    assert (second.how, second.why, second.success) == ("pilot_done", "max_answers", False), second
    assert (second.told["turns"], second.told["pictures"], second.waits) == (4, 4, [])
    assert service.asked[2].messages[1]["content"] == "Do what the test asks, run 1."
    assert "2 of 2 done, 0 in the air, 0 left" in capsys.readouterr().out


def begun(under: Path) -> list[bool]:
    """Of each process of the only flight there, in their order, whether it went on with an earlier
    one's session."""
    [flown] = (under / "experiment").rglob("stream.jsonl")
    said = map(json.loads, flown.read_text("utf-8").splitlines())
    return [line["resume"] for line in said if line.get("event") == "start"]


def test_a_flight_waits_for_a_service_that_is_gone_and_goes_on_in_the_same_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hurried: None
) -> None:
    """It is gone for many more tries than there are waits for."""
    monkeypatch.setenv(NAME, KEY)
    script = (
        calls(call("robot_run_verb", MOVE)),
        *[Reply(hangs_up="at once"), refuses(529), refuses(401)] * 4,
        calls(call("robot_run_verb", WIN)),
    )
    with Chat(*script) as service:
        [flight] = experiment(tmp_path, service, 1)
    assert (flight.how, flight.success, flight.waits) == ("episode_over", True, []), flight
    retries = {"authentication_failed": 4, "overloaded": 4, "unknown": 4}
    assert (flight.told["turns"], flight.told["retries"]) == (2, retries)
    assert begun(tmp_path) == [False]
    assert all(one.body == service.asked[1].body for one in service.asked[2:])


def test_a_flight_whose_program_dies_goes_on_where_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hurried: None
) -> None:
    """Twice in one flight: with a move played that it had not heard of yet, and with an answer that
    it had made nothing of. It is one flight all the way, no move of it is played again, and the
    LLM is told what nobody knows."""
    monkeypatch.setenv(NAME, KEY)
    script = (
        calls(look(), call("robot_run_verb", MOVE)),
        calls(call("robot_run_verb", MOVE, id="dies-1")),
        calls(call("robot_run_verb", MOVE), id="dies-2"),
        calls(call("robot_run_verb", WIN)),
    )
    with Chat(*script) as service:
        [flight] = experiment(tmp_path, service, 1)
    assert (flight.how, flight.why, flight.success) == ("episode_over", stream.HEARD_OVER, True)
    assert begun(tmp_path) == [False, True, True]
    died = "it ended with exit code 9 and no result"
    assert [wait["why"] for wait in flight.waits] == [died] * 2
    assert flight.steps == 5 + 5 + 1, "two moves, each of them once, and the step that won"
    _, second, third, last = service.asked
    assert is_begun_by(third, second) and is_begun_by(last, second)
    assert last.told("tool")[-1] == third.told("tool")[-1] == chat.CUT_OFF
    assert last.told("user")[-1] == [
        {"type": "text", "text": pilot.RESUME_PROMPT},
        {"type": "text", "text": f"\n{pilot.RESUME_PROMPT}"},
    ]
    # what was paid for and never kept is in no account, and is not told as if it were
    assert (flight.told["turns"], flight.told["verbs"]) == (3, {"grip": 1, "move": 2})


# ── what one function says of one thing ───────────────────────────────────────────────────────


def body_of(reply: Reply) -> dict[str, Any]:
    """What the program reads of it."""
    found = json.loads(json.dumps(reply.body))
    assert isinstance(found, dict)
    return found


def test_an_answer_is_read_however_a_service_writes_it() -> None:
    said = chat.answer_of(body_of(calls(look(), usage=USAGE)), 1, set())
    assert (said.text, said.thought, said.ended, said.poor) == ("", "", "tool_calls", "")
    assert said.usage["cache_read_input_tokens"] == 600 and said.usage["input_tokens"] == 400

    bare = {"choices": [{"message": {"content": "Done.", "reasoning": "So it is."}}]}
    said = chat.answer_of(bare, 7, set())
    assert (said.id, said.llm, said.text, said.thought) == ("answer-7", "", "Done.", "So it is.")
    assert (said.calls, said.poor, set(said.usage.values())) == ((), "", {0})
    assert chat.answer_of({**bare, "id": "one"}, 8, set()).id == "answer-8-one"

    parts = {"content": [{"type": "text", "text": "In "}, {"type": "text", "text": "parts."}]}
    for usage in ({"prompt_tokens": 5}, {"prompt_tokens": 5, "prompt_tokens_details": None}, None):
        said = chat.answer_of({"choices": [{"message": parts}], "usage": usage}, 1, set())
        assert said.text == "In parts."
        assert said.usage["input_tokens"] == (5 if usage else 0)

    # whatever else is there, it is an answer without words, which is asked for again
    for choice in (None, {}, {"message": None}, {"message": {"content": None, "tool_calls": None}}):
        assert chat.answer_of({"choices": [choice]}, 1, set()).poor == "empty"
    assert chat.answer_of({"choices": [{"message": {"tool_calls": [None]}}]}, 1, set()).calls


def test_every_call_has_a_name_that_no_other_has() -> None:
    """Also where the service uses the very names that are made up here."""
    made = [call("robot_observe", id=id) for id in ("call-3-1", None, "call-3-2", None, "call-3-1")]
    taken = {"call-3-3"}
    said = chat.answer_of(body_of(calls(*made)), 3, taken)
    names = [one.id for one in said.calls]
    assert len(set(names)) == 5 and "call-3-3" not in names
    assert (names[0], taken) == ("call-3-1", {*names, "call-3-3"})


def test_each_llm_is_asked_in_its_own_way(seats: Callable[..., Seat]) -> None:
    """Kimi points in pixels, as the robot's server does, and is told nothing of them. One that
    nobody knows is asked as the service has it."""
    asked = {}
    for llm in (KIMI, "acme/Wonder-2"):
        ways = dataclasses.replace(llms.ways_of(llm), points_in="pixels")
        measure = {"verb": "measure", "params": {"camera": "a", "u": 700, "v": 500}}
        told = {"text": "a: tool point at [640, 360]"}
        script = (calls(call("robot_run_verb", measure), llm=llm), says("Done.", llm=llm))
        with Chat(*script) as service:
            seat = seats(service, llm=llm, ways=ways, plan={"calls": [told]})
            assert [ending.kind for ending in seat.here()] == ["done"], seat.events("result")
        first, second = service.asked
        assert first.told("system") == [PROMPT]
        assert second.told("tool") == ["a: tool point at [640, 360]"]
        assert log_of(seat.plan)[1]["asked"] == measure
        asked[llm] = {n: first.body.get(n) for n in ("model", "temperature", "top_p", "max_tokens")}
    assert asked == {
        KIMI: {"model": KIMI, "temperature": 1.0, "top_p": 0.95, "max_tokens": 16_384},
        "acme/Wonder-2": dict(
            model="acme/Wonder-2", temperature=None, top_p=None, max_tokens=16_384
        ),
    }


def photo(mode: str = "RGB", kind: str = "PNG") -> str:
    """A picture with much in it, in base64."""
    kept = io.BytesIO()
    made = Image.effect_noise((320, 180), 60).convert(mode)
    if mode == "RGBA":
        made.putalpha(Image.linear_gradient("L").resize(made.size))
    made.save(kept, kind)
    return base64.b64encode(kept.getvalue()).decode()


@pytest.mark.parametrize(("llm", "quality"), [(KIMI, 60), (LLM, None)])
def test_the_pictures_go_at_the_quality_that_the_llm_is_flown_with(
    llm: str, quality: int | None, seats: Callable[..., Seat]
) -> None:
    """In the size that they have. What the LLM was sent is also what the record keeps and what a
    later process goes on from. Nemotron gets them as the robot's server made them."""
    ways, came = llms.ways_of(llm), photo()
    assert ways.picture_quality == quality
    script = (calls(look(), llm=llm), says("Done.", llm=llm))
    with Chat(*script) as service:
        seat = seats(service, llm=llm, ways=ways, plan={"calls": [{"photo": came}]})
        assert [ending.kind for ending in seat.here()] == ["done"], seat.events("result")
    [sent] = shown_in(service.asked[1].messages)
    [[kept]] = [line["pictures"] for line in seat.kept("result")]
    [recorded] = stream._pictures_in(seat.events("user"))
    raw = base64.b64decode(sent)
    assert kept["data"] == sent and recorded["sha256"] == hashlib.sha256(raw).hexdigest()
    assert (recorded["width"], recorded["height"]) == (320, 180)
    with Image.open(io.BytesIO(raw)) as seen:
        assert (seen.format, seen.size) == ("JPEG" if quality else "PNG", (320, 180))
        assert kept["mime"] == Image.MIME[str(seen.format)]
    assert (sent == came) == (quality is None)


def test_a_lower_quality_makes_a_picture_smaller_and_one_that_cannot_be_read_goes_as_it_came() -> (
    None
):
    """One with a palette or with some of it clear is a picture too. Of the kinds of file only
    those are read that a camera's picture comes in."""
    sizes = [len(chat.saved_at(at, "image/png", photo())[1]) for at in (None, 95, 60, 20)]
    assert sizes == sorted(sizes, reverse=True) and sizes[2] < sizes[0] / 2
    for mode in ("P", "RGBA", "L"):
        mime, data = chat.saved_at(60, "image/png", photo(mode))
        with Image.open(io.BytesIO(base64.b64decode(data))) as seen:
            assert (mime, seen.format, seen.mode) == ("image/jpeg", "JPEG", "RGB")
    cut = base64.b64encode(base64.b64decode(photo())[:900]).decode()
    unread = (cut, base64.b64encode(picture("a cup")).decode(), "no base64", "", photo(kind="BMP"))
    for data in unread:
        assert chat.saved_at(60, "image/png", data) == ("image/png", data)


def test_what_is_known_of_an_llm_can_be_flown() -> None:
    """Every entry has a way to point, efforts that the command line takes and a full name, and its
    flags say what they were made of."""
    assert {LLM, KIMI} <= set(llms.KNOWN)
    for llm, known in llms.KNOWN.items():
        assert pilot.full_name(llm, known.service) and known.service in pilot.CHAT
        assert known.ways.points_in in UNITS and known.ways.pictures_in in llms.PLACES
        assert set(known.efforts) <= set(pilot.EFFORTS) and "high" in known.efforts
        assert llms.Ways.of(["--llm", llm, *known.ways.flags, "--most-answers", "3"]) == known.ways
        read, cached, wrote = known.price
        assert 0 < cached < read < wrote
    nobody = llms.ways_of("acme/Wonder-2")
    assert nobody == llms.Ways() == llms.Ways.of(nobody.flags)
    unsaid = {"--points-in", "--temperature", "--top-p", "--picture-quality"}
    assert not unsaid & set(nobody.flags)


def test_the_cost_is_by_the_list_and_no_other_llms_is_known() -> None:
    million = {"input_tokens": 10**6, "cache_read_input_tokens": 0, "output_tokens": 0}
    assert chat.cost_of(LLM, million) == pytest.approx(0.30)
    each = {"input_tokens": 0, "cache_read_input_tokens": 2 * 10**6, "output_tokens": 10**6}
    assert chat.cost_of(LLM, each) == pytest.approx(0.12 + 0.90)
    assert chat.cost_of(KIMI, each) == pytest.approx(0.40 + 10.00)
    assert chat.cost_of("somebody/Another-1", million) is None


def test_how_long_a_service_asks_to_wait() -> None:
    wait = chat._asked_to_wait
    assert [wait(said) for said in (None, "", "soon", "-3", "nan")] == [0.0] * 5
    assert (wait("2"), wait("0.5"), wait("86400")) == (2.0, 0.5, chat.LONGEST_WAIT_S)
    assert 50 < wait(formatdate(time.time() + 60, usegmt=True)) <= 60
    assert wait(formatdate(time.time() - 60, usegmt=True)) == 0.0
    [limited] = [reply for reply, _ in DOCUMENTED if reply.headers]
    with Chat(limited) as service, pytest.raises(chat.Trouble) as busy:
        chat.Service(service.url, KEY, {}).ask([{"role": "user", "content": "Go."}])
    assert (busy.value.error, busy.value.after_s) == ("rate_limit", 30.0)


@pytest.mark.parametrize(
    ("status", "words", "most"),
    [
        (400, TOO_MANY.format(8), 8),
        (400, TOO_LONG, 12),
        (413, TOO_BIG, 12),
        (400, TOO_MANY.format(0), None),
        (400, TOO_MANY.format(24), None),
        (400, "temperature must be at most 2", None),
        (500, TOO_LONG, None),
    ],
)
def test_a_refusal_for_its_pictures_or_its_length_is_met_with_fewer(
    tmp_path: Path,
    capsysbinary: pytest.CaptureFixture[bytes],
    status: int,
    words: str,
    most: int | None,
) -> None:
    """Of two dozen. As many as the service names, or else half of them."""
    recipe = pilot.Recipe((), "", LLM, "high", PROMPT, None, billing="nebius")
    command = recipe.command(pilot.Air(tmp_path), INSTRUCTION, SESSION, resume=False)
    asked = chat.parser().parse_args(command[len(pilot.CHAT_PROGRAM) :])
    asked.folder.mkdir()
    asked.pictures = 24
    flown = chat.Pilot(asked, KEY)
    with Chat(refuses(status, words)) as service, pytest.raises(chat.Trouble) as refused:
        chat.Service(service.url, KEY, {}).ask([{"role": "user", "content": "Go."}])
    assert flown._takes_fewer(refused.value, 24) is (most is not None)
    assert flown.most == (most or 24)
    flown.kept.close()
    said = capsysbinary.readouterr().out
    assert [json.loads(line)["most"] for line in said.splitlines()] == ([most] if most else [])


def conversation(path: Path, looks: Sequence[int]) -> chat.Conversation:
    """One with so many pictures after each answer."""
    kept = chat.Conversation(path, resume=False)
    kept.add("said", words=INSTRUCTION)
    for number, pictures in enumerate(looks):
        add_look(kept, number, pictures)
    return kept


def add_look(kept: chat.Conversation, number: int, pictures: int, closer: int = 0) -> None:
    """With so many pictures, of which the last `closer` are close-ups."""
    said = chat.answer_of(body_of(calls(call("robot_observe", id=f"look-{number}"))), number, set())
    asked = [{"id": one.id, "tool": one.name} for one in said.calls]
    kept.add("answer", llm=LLM, usage=said.usage, calls=asked, message=chat.as_said(said))
    data = [f"{number}.{view}" for view in range(pictures)]
    names = [*data[: pictures - closer], *["close_up"] * closer]
    shown = [
        {"mime": "image/png", "data": one, "caption": f"camera {name}:"}
        for one, name in zip(data, names, strict=True)
    ]
    text = f"look {number}"
    kept.add("result", call=asked[0]["id"], tool="robot_observe", text=text, pictures=shown)


def shown_in(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    parts = [
        part for one in messages if isinstance(one["content"], list) for part in one["content"]
    ]
    return [p["image_url"]["url"].split(",")[1] for p in parts if p["type"] == "image_url"]


@pytest.mark.parametrize("in_answers", [True, False])
def test_the_oldest_pictures_go_in_batches(in_answers: bool, tmp_path: Path) -> None:
    """So a request begins as the one before it did, but for the few where a batch goes, and what
    stands before that batch is the same even there."""
    kept = conversation(tmp_path / "conversation.jsonl", [])
    before: list[dict[str, Any]] = []
    cuts = []
    for number in range(60):
        add_look(kept, number, 2)
        sent = kept.make_room(24)
        messages = kept.messages("the system's", in_answers=in_answers)
        pictures = shown_in(messages)
        assert len(pictures) == sent <= 24
        assert pictures == [f"{n}.{view}" for n in range(number + 1) for view in (0, 1)][-sent:]
        same = json.dumps(messages[: len(before)]) == json.dumps(before)
        if not same:
            cuts.append(number)
            assert sent == 12
            untouched = next(n for n, one in enumerate(before) if shown_in([one]))
            assert json.dumps(messages[:untouched]) == json.dumps(before[:untouched])
        before = messages
    assert cuts == [12, 19, 26, 33, 40, 47, 54]
    kept.close()
    # and a later process sends the very same
    again = chat.Conversation(tmp_path / "conversation.jsonl", resume=True)
    again.make_room(24)
    assert json.dumps(again.messages("the system's", in_answers=in_answers)) == json.dumps(before)
    again.close()


@pytest.mark.parametrize(
    ("looks", "most", "left"),
    [
        ([2, 2], 4, 4),
        ([2, 2, 2], 4, 2),
        ([1, 1, 1, 0, 0], 2, 1),
        ([2, 6], 4, 4),
        ([2, 2, 3], 3, 3),
        ([2, 2], 1, 1),
        ([0, 0], 1, 0),
    ],
)
def test_what_the_llm_has_not_seen_yet_goes_last(
    tmp_path: Path, looks: list[int], most: int, left: int
) -> None:
    kept = conversation(tmp_path / "conversation.jsonl", looks)
    assert kept.make_room(most) == left == len(shown_in(kept.messages("")))
    every = [f"{number}.{view}" for number, look in enumerate(looks) for view in range(look)]
    assert shown_in(kept.messages("")) == every[len(every) - left :]
    assert kept.make_room(most) == left, "and nothing more goes until more has come"
    kept.close()


@pytest.mark.parametrize(
    ("looks", "most", "left"),
    [
        (["ww", "ww"], 24, 2),
        (["ww", "ww", "www", "", ""], 24, 3),
        (["ww", "c", "ww"], 24, 2),
        (["ww", "ww", "c"], 24, 3),
        (["ww", "ww", "", "c", "", "c", ""], 24, 4),
        (["ww", "wwc"], 24, 3),
        (["ww", "wwwwww"], 4, 4),
        (["wwww"], 24, 4),
        (["", ""], 24, 0),
        ([], 24, 0),
    ],
)
def test_the_last_look_is_the_last_one_at_the_whole(
    tmp_path: Path, looks: list[str], most: int, left: int
) -> None:
    """`w` is a picture of the whole and `c` a close-up. After one the robot does not bring the
    whole again before something has moved, so that stays too. What went before, since a request may
    hold no more than `most`, does not come back."""
    kept = conversation(tmp_path / "conversation.jsonl", [])
    for number, look_ in enumerate(looks):
        add_look(kept, number, len(look_), look_.count("c"))
    there = kept.make_room(most)
    every = [f"{number}.{view}" for number, look_ in enumerate(looks) for view in range(len(look_))]
    lighter = kept.messages("", gone=max(kept.older(), kept.gone))
    assert shown_in(lighter) == every[len(every) - left :]
    assert len(shown_in(kept.messages(""))) == there, "nothing has gone yet"
    assert kept.let_go(kept.older()) == there - left
    assert kept.messages("") == lighter
    assert (kept.let_go(kept.older()), kept.make_room(24)) == (0, left)
    kept.close()


def test_a_service_is_read_whatever_it_sends_its_answer_by() -> None:
    """In chunks, or after a request of ten megabytes: some two dozen pictures."""
    data = "A" * 10_000_000
    url = f"data:image/png;base64,{data}"
    shown = [{"type": "image_url", "image_url": {"url": url}}]
    with Chat(says("Done.", chunked=True), says("Done.")) as service:
        asked = chat.Service(f"{service.url}/", KEY, {"model": LLM})
        for _ in range(2):
            body = asked.ask([{"role": "user", "content": shown}])
            assert chat.answer_of(body, 1, set()).text == "Done."
        assert [one.length > 10_000_000 for one in service.asked] == [True, True]


def test_connecting_has_a_time_of_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """Somebody takes the connection and then agrees on no keys, which is where a request hung for
    ten minutes, twice on 30 December 2026. An answer may take longer than that all the same."""
    monkeypatch.setattr(chat, "CONNECT_S", 0.5)
    monkeypatch.setattr(chat, "ANSWER_S", (60.0,))
    with socket.create_server(("127.0.0.1", 0)) as silent:
        asked = chat.Service(f"https://127.0.0.1:{silent.getsockname()[1]}/v1", KEY, {})
        begun = time.monotonic()
        with pytest.raises(chat.Trouble) as hung:
            asked.ask([])
        assert time.monotonic() - begun < 30.0
    assert (hung.value.error, hung.value.hung) == ("unknown", True)
    assert "handshake operation timed out" in hung.value.words
    with Chat(says("Done.", after_s=1.5)) as service:
        asked = chat.Service(service.url, KEY, {})
        body = asked.ask([{"role": "user", "content": "Go."}])
    assert chat.answer_of(body, 1, set()).text == "Done."


def test_a_service_that_never_answers_or_is_not_known(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chat, "ANSWER_S", (0.2,))
    with Chat(says("Too late.", held=threading.Event())) as service:
        with pytest.raises(chat.Trouble) as slow:
            chat.Service(service.url, KEY, {}).ask([{"role": "user", "content": "Go."}])
        gone = service.url
    assert (slow.value.error, slow.value.words) == ("unknown", "connection error: timed out")
    with pytest.raises(chat.Trouble) as nobody:
        chat.Service(gone, KEY, {}).ask([])
    assert (nobody.value.error, nobody.value.status) == ("unknown", None)
    assert (slow.value.hung, nobody.value.hung) == (True, False)

    # a certificate that is not trusted here will not be later either
    asked = chat.Service("https://127.0.0.1:1/v1", KEY, {})
    wrong = ssl.SSLCertVerificationError(1, "certificate verify failed")

    def refused(*_: Any, **__: Any) -> None:
        raise urllib.error.URLError(wrong)

    monkeypatch.setattr(asked._opener, "open", refused)
    with pytest.raises(chat.Trouble) as unknown:
        asked.ask([])
    assert unknown.value.error in stream.OPERATORS


@pytest.mark.parametrize("key", ["", "  \n", "two words", "\u201cquoted\u201d"])
def test_what_is_no_key_is_refused_in_words_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    monkeypatch.setenv(NAME, key)
    recipe = pilot.Recipe((), "", LLM, "high", PROMPT, None, billing="nebius")
    command = recipe.command(pilot.Air(tmp_path), INSTRUCTION, SESSION, resume=False)
    assert chat.main(command[len(pilot.CHAT_PROGRAM) :]) == 1
    said = capsys.readouterr().err
    assert said.startswith(NAME)
    assert not key.strip() or key.strip() not in said
    assert NAME not in os.environ


def test_the_stand_in_is_as_strict_as_it_says() -> None:
    """What the program may not send, held against the stand-in alone, or every test above would
    pass as readily with one that takes anything."""
    made = {"role": "assistant", "content": "", "tool_calls": [call("robot_observe", id="one")]}
    heard = {"role": "tool", "tool_call_id": "one", "content": "done"}
    ask = {"role": "user", "content": "Go."}
    wrong = json.loads(json.dumps(made))
    wrong["tool_calls"][0]["function"]["arguments"] = "{"
    png = picture("1").hex()
    not_base64 = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}!"}}
    good = [ask, made, heard, ask]
    with Chat(says("Yes.")) as service:
        asked = chat.Service(service.url, KEY, {"model": LLM})
        for messages in (
            [ask, wrong, heard],
            [ask, made, ask, heard],
            [ask, made],
            [ask, made, heard, made, heard],
            [ask, heard],
            [ask, {"role": "user", "content": [not_base64]}],
            [{"role": "user", "content": ""}],
            [],
        ):
            with pytest.raises(chat.Trouble) as refused:
                asked.ask(messages)
            assert refused.value.status == 400, messages
        assert asked.ask(good)["choices"]
        with pytest.raises(chat.Trouble) as over:
            asked.ask(good)
        assert over.value.status == 418
        with pytest.raises(chat.Trouble) as unknown:
            chat.Service(service.url, "another", {}).ask(good)
        assert unknown.value.error == "authentication_failed"
