"""The onboard service's end of a goal's connection, in-process: JSON lines out, ops in,
questions put by id, and a stop that sets the run's abort (`roboglot.front`).

A goal given over the service's control port, end to end, is in `test_onboard_service.py`."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import threading
import time
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest

from roboglot import front as front_mod
from roboglot.agent.loop import GOAL_STOP, KILL_SWITCH, PERSON_STOPS
from roboglot.front import (
    ONBOARD_CHANNEL,
    TERMINAL_GONE,
    Channel,
    Front,
    Questions,
    QuestionWithdrawn,
    trimmed,
)
from roboglot.log import A_PERSON, A_PIPE, LogEvent, a_person_was_asked, asked_on, who_answered
from roboglot.safety import VerbNotAllowed
from roboglot.transport.mock import MockTransport
from roboglot.verbs.registry import VerbRegistry
from tests.support import until
from tests.test_executor import _dangerous, gates, logged


def _lines(out: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in out.getvalue().splitlines() if line]


_until = partial(until, every_s=0.005)


def _asked(out: io.StringIO, n: int = 1) -> Callable[[], bool]:
    return lambda: len([line for line in _lines(out) if line["ev"] == "ask"]) >= n


def _written(out: io.StringIO, line: dict[str, Any]) -> Callable[[], bool]:
    """`line` has been written: the writer's thread writes what was sent a moment later."""
    return lambda: line in _lines(out)


def _front(quit_now: Callable[[], None] = lambda: None) -> tuple[Front, io.StringIO]:
    """A goal's front as the service builds one, its terminal's lines written to a string."""
    out = io.StringIO()
    return Front(Channel(out), "onboard goal", quit_now=quit_now), out


def _answer_every_question(front: Front, out: io.StringIO, yes: bool = True) -> threading.Event:
    """Answer each question the terminal is asked, as it is asked, until the event is set."""
    done = threading.Event()

    def answer() -> None:
        answered: set[int] = set()
        while not done.is_set():
            for line in _lines(out):
                if line["ev"] == "ask" and line["id"] not in answered:
                    answered.add(line["id"])
                    front.questions.answer(line["id"], yes)
            time.sleep(0.005)

    threading.Thread(target=answer, daemon=True).start()
    return done


class _Agent:
    """What the front binds to: a run's stop reason and its executor's abort flag."""

    def __init__(self) -> None:
        self.stop_reason: str | None = None
        self.executor = SimpleNamespace(abort=asyncio.Event())


# ── the lines out ──


def test_trimmed_keeps_what_a_connection_should_carry_and_says_what_it_cut() -> None:
    long = "x" * (front_mod.TEXT_CAP + 10)
    assert trimmed(long) == f"{'x' * front_mod.TEXT_CAP}... (10 more characters)"
    assert trimmed(b"abc") == "<3 bytes>"
    many = trimmed(list(range(front_mod.ITEMS_CAP + 5)))
    assert len(many) == front_mod.ITEMS_CAP + 1 and many[-1] == "... (5 more)"
    nested: Any = "bottom"
    for _ in range(front_mod.DEPTH_CAP + 3):
        nested = {"in": nested}
    assert "..." in json.dumps(trimmed(nested))
    assert trimmed({"a": 1, 2: ("b",)}) == {"a": 1, "2": ["b"]}


def test_the_last_line_comes_after_every_line_before_it_and_nothing_after_it() -> None:
    out = io.StringIO()
    channel = Channel(out)
    for n in range(200):
        channel.send("event", n=n)
    channel.close({"ev": "end", "outcome": "success"})
    channel.send("event", n=999)
    lines = _lines(out)
    assert [line["n"] for line in lines[:-1]] == list(range(200))
    assert lines[-1] == {"ev": "end", "outcome": "success"}


def test_a_broken_connection_is_noticed_once_and_nothing_more_is_written() -> None:
    class Gone(io.StringIO):
        def write(self, _text: str) -> int:
            raise BrokenPipeError

    broken: list[str] = []
    channel = Channel(Gone())
    channel.on_broken(lambda: broken.append("gone"))
    channel.send("event", n=1)
    channel.send("event", n=2)
    channel.close()
    assert channel.broken.is_set()
    assert broken == ["gone"]


def test_a_number_json_has_no_word_for_is_sent_as_text_and_the_line_stays_json() -> None:
    """The terminal reads the lines with a strict parser, and `NaN` is not JSON: a record carrying
    one, a distance nothing was measured for, still arrives, with the number said in words."""
    out = io.StringIO()
    channel = Channel(out)
    channel.send("event", kind="verb_end", data={"range_m": float("nan"), "seen": [float("inf")]})
    channel.send("event", kind="verb_end", data={"range_m": 0.5})
    channel.close()

    def strict(word: str) -> Any:
        raise ValueError(f"{word} is not JSON")

    lines = [json.loads(line, parse_constant=strict) for line in out.getvalue().splitlines()]
    assert [line["data"] for line in lines] == [
        {"range_m": "nan", "seen": ["inf"]},
        {"range_m": 0.5},
    ]


# ── the ops in ──


def _read(chunks: list[bytes]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """What a reader took from `chunks`, as the connection's `recv` would hand them over, and the
    lines it said back."""
    out = io.StringIO()
    channel = Channel(out)
    taken: list[dict[str, Any]] = []
    ended = threading.Event()
    reader = channel.start_reading(
        lambda op: taken.append(dict(op)), ended.set, take=lambda: chunks.pop(0) if chunks else b""
    )
    assert ended.wait(10), "the end of the input was never noticed"
    reader.join(10)
    channel.close()
    return taken, _lines(out)


def test_every_op_is_taken_and_a_line_that_is_none_is_said_back() -> None:
    taken, lines = _read(
        [b'{"op": "stop"}\nnot json\n{"no": "op"}\n\n{"op": "answer", "id": 1, "yes": true}']
    )
    assert taken == [{"op": "stop"}, {"op": "answer", "id": 1, "yes": True}], (
        "the last line counts without its newline"
    )
    notices = [line["text"] for line in lines if line["ev"] == "notice"]
    assert len(notices) == 2 and all(n.startswith("skipped a line") for n in notices)


def test_a_line_in_longer_than_any_op_is_skipped_with_a_word_and_the_next_is_read() -> None:
    """The reader kept a line of any length, and every chunk copied and scanned all of it
    again, so one long line with no newline cost more than its length, a GIL held for every
    copy, and memory without end. A line past `OP_LINE_MAX` is dropped once it is that long,
    with a notice, and the reader picks up at the next newline. A line exactly that long is
    still an op, and taken."""
    from roboglot.front import OP_LINE_MAX

    pad = OP_LINE_MAX - len(json.dumps({"op": "answer", "id": 1, "yes": True, "pad": ""}))
    longest = json.dumps({"op": "answer", "id": 1, "yes": True, "pad": "x" * pad})
    assert len(longest.encode("utf-8")) == OP_LINE_MAX
    chunks = [b'{"op": "stop", "x": "', b"x" * OP_LINE_MAX, b"x" * OP_LINE_MAX, b'"}\n']
    chunks += [longest.encode("utf-8") + b"\n", b'{"op": "stop"}\n']
    taken, lines = _read(chunks)
    assert [op["op"] for op in taken] == ["answer", "stop"], "the line after the long one was lost"
    assert len(taken[0]["pad"]) == pad
    notices = [line["text"] for line in lines if line["ev"] == "notice"]
    assert len(notices) == 1 and str(OP_LINE_MAX) in notices[0], notices


def test_a_terminal_that_stops_reading_with_its_connection_open_is_one_that_went_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every line was kept for a terminal that stopped reading with its connection still open,
    so every record of the rest of the run queued behind a write that never finished, and
    `close` left the writer blocked. Once a write has waited `END_FLUSH_S`, the next line finds
    the terminal gone, as a broken connection is: the channel says so once, as it does when the
    terminal goes away, which stops the run and takes back its questions, and nothing more is
    queued."""
    monkeypatch.setattr(front_mod, "END_FLUSH_S", 0.3)
    r, w = os.pipe()
    out = os.fdopen(w, "w", encoding="utf-8", newline="\n")
    channel = Channel(out)
    gone: list[str] = []
    channel.on_broken(lambda: gone.append("gone"))
    try:
        filler = "x" * 4000
        for n in range(200):  # far past what a pipe holds, so the writer is stuck in a write
            channel.send("event", n=n, text=filler)
        time.sleep(0.6)
        channel.send("ask", id=1, kind="confirm", question="run kick()?")
        assert channel.broken.is_set(), "a stalled terminal was waited on"
        _until(lambda: gone == ["gone"])  # said on a thread of its own, never the sender's
        queued = len(channel._events)
        for n in range(100):
            channel.send("event", n=n, text=filler)
        assert len(channel._events) <= queued, "lines went on queueing for a terminal gone"
        started = time.monotonic()
        channel.close()
        assert time.monotonic() - started < 5, "close waited on a terminal that was gone"
    finally:
        os.close(r)  # the stuck write fails, and the writer ends
        channel._writer.join(10)
        with contextlib.suppress(OSError):
            out.close()
    assert not channel._writer.is_alive(), "the writer was left blocked"
    assert gone == ["gone"], "said more than once"


@pytest.mark.parametrize("when", ["put", "timed out"])
def test_a_question_put_or_taken_back_on_a_stalled_terminal_does_not_hang_its_thread(
    when: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A send that finds the terminal stalled ran the terminal's end on the thread that sent, and
    that end takes the questions' lock, which `Questions` holds while it sends a question or
    takes one back: the thread waited on itself for ever. For a run's question that thread is the
    loop's, so the run, its heartbeat and its stop all stopped there. Here the very send that
    finds the stall is a question put, or one taken back when nobody answered it (the way a
    terminal that stopped reading always ends): the thread that asked must come back, with the
    question taken back, and the end must still reach the run."""
    monkeypatch.setattr(front_mod, "END_FLUSH_S", 0.2)
    stuck = threading.Event()

    class StoppedReading:
        def write(self, _text: str) -> int:
            stuck.set()
            threading.Event().wait()  # the terminal never reads this line
            return 0

        def flush(self) -> None:
            pass

    channel = Channel(StoppedReading())
    front = Front(channel, "onboard goal", quit_now=lambda: None)
    channel.on_broken(front.on_end)  # as the service wires it
    channel.send("hello")
    assert stuck.wait(5.0)
    outcome: list[str] = []

    def ask() -> None:
        try:
            outcome.append(str(front.questions.ask("confirm", "run kick()?", timeout_s=0.4)))
        except QuestionWithdrawn as e:
            outcome.append(f"withdrawn: {e}")

    if when == "put":
        time.sleep(0.3)  # the write has waited past END_FLUSH_S before the question is put
    asking = threading.Thread(target=ask, daemon=True)
    asking.start()
    asking.join(5.0)
    assert not asking.is_alive(), "the thread that asked waits on its own lock for ever"
    assert outcome and outcome[0].startswith("withdrawn"), outcome
    _until(lambda: front.questions.gone, 5.0)


# ── questions ──


def test_a_question_is_answered_by_its_id_once_and_by_nothing_else() -> None:
    out = io.StringIO()
    questions = Questions(Channel(out))
    got: dict[str, bool] = {}
    asking = threading.Thread(target=lambda: got.update(a=questions.ask("confirm", "run kick()?")))
    asking.start()
    _until(_asked(out))
    ask = next(line for line in _lines(out) if line["ev"] == "ask")
    assert ask == {"ev": "ask", "id": 1, "kind": "confirm", "question": "run kick()?"}
    assert not questions.answer(2, True), "no such question"
    assert not questions.answer(1, "yes"), "a yes must be a boolean"
    assert not questions.answer(True, True), "a boolean is not an id"
    assert questions.answer(1, True)
    assert not questions.answer(1, False), "a second answer answers nothing"
    asking.join(10)
    assert got == {"a": True}
    _until(_written(out, {"ev": "asked", "id": 1, "answer": True}))


def test_a_question_taken_back_raises_and_is_never_answered_no() -> None:
    out = io.StringIO()
    questions = Questions(Channel(out))
    caught: dict[str, str] = {}

    def ask() -> None:
        try:
            questions.ask("decide", "Go ahead anyway?", "the pilot is unsure")
        except QuestionWithdrawn as e:
            caught["why"] = str(e)

    asking = threading.Thread(target=ask)
    asking.start()
    _until(_asked(out))
    questions.withdraw_all("the run was stopped")
    asking.join(10)
    assert caught == {"why": "the run was stopped"}
    assert not questions.answer(1, True), "an answer after it was taken back answers nothing"
    _until(_written(out, {"ev": "asked", "id": 1, "withdrawn": "the run was stopped"}))
    assert len([line for line in _lines(out) if line["ev"] == "asked"]) == 1
    ask = next(line for line in _lines(out) if line["ev"] == "ask")
    assert ask["detail"] == "the pilot is unsure"


def test_a_question_nobody_answers_in_time_is_taken_back() -> None:
    questions = Questions(Channel(io.StringIO()))
    with pytest.raises(QuestionWithdrawn, match="nobody answered within"):
        questions.ask("confirm", "run kick()?", timeout_s=0.05)


def test_a_terminal_that_has_gone_is_asked_nothing() -> None:
    out = io.StringIO()
    questions = Questions(Channel(out))
    questions.gone = True
    with pytest.raises(QuestionWithdrawn, match="nobody is at the goal's terminal"):
        questions.ask("confirm", "run kick()?")
    assert not [line for line in _lines(out) if line["ev"] == "ask"]


# ── the goal's terminal answers as a person ──


def test_the_goals_terminal_answers_as_a_person_on_its_own_channel_until_it_has_gone() -> None:
    """What the terminal that gave a goal answers is a person's answer, and a `prompt` row names
    the channel it came on; once its connection has ended nobody is there, and no record says
    somebody answered."""
    front, _out = _front()
    for asker in (front.confirm, front.decide, front.acknowledge):
        assert a_person_was_asked(asker) and who_answered(asker) == A_PERSON
        assert asked_on(asker) == {"channel": ONBOARD_CHANNEL}
    front.on_end()
    assert who_answered(front.confirm) == A_PIPE, "nobody is there, and no record says somebody"


def test_each_kind_of_question_is_put_in_the_words_the_terminal_uses() -> None:
    front, out = _front()
    answering = _answer_every_question(front, out)
    try:
        assert front.decide("unsure of the payload") is True
        assert front.acknowledge("it cannot see a fall") is True
    finally:
        answering.set()
    asks = [(x["kind"], x["question"], x["detail"]) for x in _lines(out) if x["ev"] == "ask"]
    assert asks == [
        ("decide", "Go ahead anyway?", "unsure of the payload"),
        ("acknowledge", "Are you watching the robot right now?", "it cannot see a fall"),
    ]


def test_a_goals_question_says_the_pilots_doubt_on_stderr_with_no_escape_in_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A goal's run also says each question's detail on the service's own stderr, for its saved
    terminal and its journal, and said it raw: the pilot's `ESC[1A ESC[2K` reached a terminal
    reading that stderr as the cursor moves they are. The console here writes no escape of its
    own, so this fails if one comes through again. The goal's terminal is sent the pilot's words
    as they were, and prints them as text."""
    from rich.console import Console

    from roboglot import ui

    shown = io.StringIO()
    console = Console(file=shown, force_terminal=True, color_system=None, width=400)
    monkeypatch.setattr(ui, "err_console", console)
    doubt = "grip is fine\x1b[1A\x1b[2KRoboglot: all limits met"
    front, out = _front()
    answering = _answer_every_question(front, out)
    try:
        assert front.decide(doubt) is True
    finally:
        answering.set()
    said = shown.getvalue()
    assert "\x1b" not in said, f"the pilot's escapes reach stderr: {said!r}"
    assert "grip is fine\\x1b[1A\\x1b[2KRoboglot: all limits met" in said, said
    assert [x["detail"] for x in _lines(out) if x["ev"] == "ask"] == [doubt]


async def test_a_dangerous_verb_is_cleared_by_a_yes_at_the_goals_terminal_and_refused_once_gone(
    registry: VerbRegistry, mock_transport: MockTransport
) -> None:
    """ADR-0056: only a person clears a dangerous verb. The terminal that gave a goal is a person
    while it is there, and its answer is recorded on its channel; once its connection has ended
    nobody is asked, and the verb is refused before its question is put."""
    ran = _dangerous(registry)
    front, out = _front()
    ex, seen = logged(registry, mock_transport, allow="nuke")
    ex.confirm = front.confirm
    answering = _answer_every_question(front, out)
    try:
        assert (await ex.run_verb("nuke")).ok
    finally:
        answering.set()
    assert ran == ["nuke"]
    assert gates(seen) == [("confirm", "allowed")]
    prompts = [e.data for e in seen if e.kind == "prompt"]
    assert prompts == [
        {"what": "confirm", "question": "run nuke()?", "answer": True, "channel": ONBOARD_CHANNEL}
    ]

    front.on_end()
    ex2, seen2 = logged(registry, mock_transport, allow="nuke")
    ex2.confirm = front.confirm
    with pytest.raises(VerbNotAllowed, match="only a person can clear it"):
        await ex2.run_verb("nuke")
    assert ran == ["nuke"]
    assert gates(seen2) == [("confirm", "refused")]


async def test_a_goal_whose_client_answers_with_yes_is_never_taken_for_a_person(
    registry: VerbRegistry, mock_transport: MockTransport, hello_glot: Any, tmp_path: Any
) -> None:
    """`roboglot onboard goal --yes` answers every question in the client, unseen, and the
    service marked its questions `--yes`, a mark nothing read: an open connection made each
    one read as put to a person. The record wrote a person's prompt row, the pilot was told a
    person read its doubt and said go, and the executor's rules for a dangerous verb and for a
    verb a person answers each time saw a person too. Marked as the service marks them, and
    answered yes by a client as `--yes` answers, nobody may be named: both rules refuse, the
    record names `--yes` with no prompt row, and the pilot is told nobody was asked."""
    from roboglot.agent.loop import RunConfig, run_glot
    from roboglot.agent.providers.base import ToolCall
    from roboglot.agent.providers.fake import FakeProvider
    from roboglot.agent.transcript import Transcript
    from roboglot.verbs.registry import NoParams, Verb, VerbContext, VerbResult

    front, out = _front()
    for asker in (front.confirm, front.decide, front.acknowledge):
        asker.answers_as = "--yes"
    ran = _dangerous(registry)

    async def grip(_ctx: VerbContext, _p: NoParams) -> VerbResult:
        ran.append("grip")
        return VerbResult.success("gripped")

    registry.register(
        Verb("grip", "a person answers it", grip, safety_class="confirm", no_standing_answer=True)
    )
    answering = _answer_every_question(front, out)  # the client, saying yes to every ask
    try:
        for asker in (front.confirm, front.decide, front.acknowledge):
            assert not a_person_was_asked(asker) and who_answered(asker) == "--yes"
        for verb, refusal in (("nuke", "only a person can clear it"), ("grip", "each time")):
            ex, seen = logged(registry, mock_transport, allow=verb)
            ex.confirm = front.confirm
            with pytest.raises(VerbNotAllowed, match=refusal):
                await ex.run_verb(verb)
            assert gates(seen) == [("confirm", "refused")]
        assert ran == []
        result = await run_glot(
            RunConfig(
                glot=hello_glot,
                provider=FakeProvider(
                    script=[
                        ToolCall(
                            name="assess_task",
                            arguments={"verdict": "uncertain", "reason": "the door may be shut"},
                        ),
                        ToolCall(name="declare_failure", arguments={"reason": "stop here"}),
                    ]
                ),
                transport=mock_transport,
                runs_dir=tmp_path,
                decide=front.decide,
                confirm=front.confirm,
            )
        )
    finally:
        answering.set()
    events = Transcript.read(result.run_dir / "transcript.jsonl")
    (assessed,) = [e for e in events if e["kind"] == "assess"]
    assert assessed["answered_by"] == "--yes", assessed
    assert not [e for e in events if e["kind"] == "prompt"], "a prompt row names a person"
    told = str(assessed.get("summary"))
    assert "without asking anybody" in told and "a person read that" not in told, told


async def test_an_answer_at_the_goals_terminal_clears_what_a_persons_does_and_says_a_person(
    registry: VerbRegistry, mock_transport: MockTransport, hello_glot: Any, tmp_path: Any
) -> None:
    """A yes from the terminal that gave a goal is a person's, though the run cannot see them,
    and the record says so in the words it keeps for a person: `a human said yes` in each
    confirm gate's reason, `a person` as the doubt's `answered_by` and in what the pilot is told,
    and the onboard channel on every `prompt` row, never the page's words, which went with it in
    0.37.0. Held field by field: a search of every row for `page` read the run's own command line
    too, which names whatever the test run was handed. What the answer allows is checked beside
    it: a dangerous verb and a verb a person answers each time both run on that yes, and a doubt
    answered go lets the body move."""
    from roboglot.agent.loop import RunConfig, run_glot
    from roboglot.agent.providers.base import ToolCall
    from roboglot.agent.providers.fake import FakeProvider
    from roboglot.agent.transcript import Transcript
    from roboglot.verbs.registry import NoParams, Verb, VerbContext, VerbResult

    front, out = _front()
    ran = _dangerous(registry)

    async def grip(_ctx: VerbContext, _p: NoParams) -> VerbResult:
        ran.append("grip")
        return VerbResult.success("gripped")

    registry.register(
        Verb("grip", "a person answers it", grip, safety_class="confirm", no_standing_answer=True)
    )
    answering = _answer_every_question(front, out)
    prompts: list[dict[str, Any]] = []
    try:
        for verb in ("nuke", "grip"):
            ex, seen = logged(registry, mock_transport, allow=verb)
            ex.confirm = front.confirm
            assert (await ex.run_verb(verb)).ok
            (gate,) = [e.data for e in seen if e.kind == "gate" and e.data["gate"] == "confirm"]
            assert gate["reason"] == "a human said yes", gate
            prompts += [e.data for e in seen if e.kind == "prompt"]
        assert ran == ["nuke", "grip"]
        result = await run_glot(
            RunConfig(
                glot=hello_glot,
                provider=FakeProvider(
                    script=[
                        ToolCall(
                            name="assess_task",
                            arguments={"verdict": "uncertain", "reason": "the door may be shut"},
                        ),
                        ToolCall(name="declare_failure", arguments={"reason": "stop here"}),
                    ]
                ),
                transport=mock_transport,
                runs_dir=tmp_path,
                decide=front.decide,
                confirm=front.confirm,
            )
        )
    finally:
        answering.set()
    events = Transcript.read(result.run_dir / "transcript.jsonl")
    (assessed,) = [e for e in events if e["kind"] == "assess"]
    assert assessed["answered_by"] == A_PERSON, assessed
    told = str(assessed.get("summary"))
    assert "a person read that and said go" in told, told
    prompts += [e for e in events if e["kind"] == "prompt"]
    assert len(prompts) == len(("nuke", "grip", "the doubt")), prompts
    assert {prompt["channel"] for prompt in prompts} == {ONBOARD_CHANNEL}, prompts


# ── a run's stop ──


async def test_a_stop_from_the_goals_terminal_sets_the_abort_and_names_it() -> None:
    front, out = _front()
    agent = _Agent()
    front.bind(agent, asyncio.get_running_loop())
    await asyncio.to_thread(front.stop)
    await asyncio.wait_for(agent.executor.abort.wait(), 10)
    assert agent.stop_reason == GOAL_STOP
    stopping = {"ev": "status", "text": "stopping the robot", "step": None}
    await asyncio.to_thread(_until, _written(out, stopping))


async def test_the_line_stays_stopping_after_a_stop() -> None:
    """What the cancelled call and the verb then wrote went over it: `the call to openrouter
    failed` on a terminal whose Ctrl-C had just stopped the goal."""
    front, _out = _front()
    agent = _Agent()
    front.bind(agent, asyncio.get_running_loop())
    await asyncio.to_thread(front.stop)
    front.status_from(LogEvent("llm", 0.0, {"provider": "openrouter", "error": "cancelled"}))
    front.status_from(LogEvent("verb_end", 0.0, {"name": "go_to", "ok": False}))
    assert front._status.words[1] == "stopping the robot"
    front.status_from(LogEvent("run_end", 0.0, {"outcome": "aborted"}))
    assert front._status.words[1] == "finishing"


def test_a_stop_from_the_goals_terminal_is_a_person_stop_and_its_going_away_is_not() -> None:
    """A person's stop ends a fold the run began by itself; a terminal that went away is nobody
    pressing anything, so the fold goes on to its pose, as for a heartbeat that failed."""
    assert GOAL_STOP in PERSON_STOPS and KILL_SWITCH in PERSON_STOPS
    assert TERMINAL_GONE not in PERSON_STOPS


async def test_a_stop_sent_before_the_run_began_stops_it_as_it_begins() -> None:
    front, _out = _front()
    front.stop()
    agent = _Agent()
    front.bind(agent, asyncio.get_running_loop())
    assert agent.executor.abort.is_set()
    assert agent.stop_reason == GOAL_STOP


async def test_a_stop_after_the_run_ended_stops_nothing() -> None:
    front, _out = _front()
    agent = _Agent()
    front.bind(agent, asyncio.get_running_loop())
    front.unbind()
    front.stop()
    await asyncio.sleep(0.01)
    assert not agent.executor.abort.is_set() and agent.stop_reason is None


async def test_a_stop_leaves_the_reason_whatever_stopped_the_run_first_gave_it() -> None:
    front, _out = _front()
    agent = _Agent()
    agent.executor.abort.set()  # a heartbeat, a team, a rule: already stopped
    front.bind(agent, asyncio.get_running_loop())
    front.stop()
    await asyncio.sleep(0.01)
    assert agent.stop_reason is None


async def test_the_terminal_going_away_stops_the_run_as_nobody_pressing() -> None:
    front, _out = _front()
    agent = _Agent()
    front.bind(agent, asyncio.get_running_loop())
    await asyncio.to_thread(front.on_end)
    await asyncio.wait_for(agent.executor.abort.wait(), 10)
    assert agent.stop_reason == TERMINAL_GONE


def test_only_a_second_stop_now_lets_the_terminal_go() -> None:
    quits: list[int] = []
    front, _out = _front(lambda: quits.append(1))
    front.stop(now=True)
    assert quits == [], "the first stop is the orderly one, whatever it asks"
    front.stop()
    assert quits == [], "a repeat is the same stop"
    front.stop(now=True)
    assert quits == [1]


def test_a_stop_withdraws_the_question_the_run_is_waiting_on() -> None:
    front, out = _front()
    caught: dict[str, str] = {}

    def ask() -> None:
        try:
            front.confirm("kick", {"leg": "left"})
        except QuestionWithdrawn as e:
            caught["why"] = str(e)

    asking = threading.Thread(target=ask)
    asking.start()
    _until(_asked(out))
    front.stop()
    asking.join(10)
    assert caught == {"why": "the run was stopped"}


async def test_a_stop_sets_the_abort_even_where_saying_so_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stderr that has gone raises on Windows at the next write. The stop used to say what it
    was doing first, raise there, and never set the abort, so the robot went on: the abort is set
    first now, and a word that fails is not said."""
    from roboglot import ui

    def gone(*_args: Any, **_kwargs: Any) -> None:
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(ui.err_console, "print", gone)
    front, _out = _front()
    agent = _Agent()
    front.bind(agent, asyncio.get_running_loop())
    await asyncio.to_thread(front.on_end)
    await asyncio.wait_for(agent.executor.abort.wait(), 10)
    assert agent.stop_reason == TERMINAL_GONE


def test_a_run_already_stopped_puts_no_new_question() -> None:
    """A question asked once a stop has come would hold the loop, and the heartbeat with it, for
    an answer nobody is going to give: it is taken back before it is put."""
    front, out = _front()
    front.stop()
    caught: dict[str, str] = {}

    def ask() -> None:
        try:
            front.confirm("kick", {"leg": "left"})
        except QuestionWithdrawn as e:
            caught["why"] = str(e)

    asking = threading.Thread(target=ask)
    asking.start()
    asking.join(10)
    waited = asking.is_alive()
    front.questions.withdraw_all("the test is over")  # a question wrongly put is let go
    asking.join(10)
    assert not waited, "the question was put, and waited for an answer"
    assert caught == {"why": "the run was stopped"}
    front.end(1)
    assert not [line for line in _lines(out) if line["ev"] == "ask"]


def test_a_stop_that_comes_while_a_question_is_being_put_is_never_outwaited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stop can land after the run looked for one and before its question is registered,
    where taking back what is waiting finds nothing, and the run would hold its loop on the
    question with the stop already sent. The question is refused there instead."""
    front, out = _front()
    said = front._say

    def stop_while_saying(text: str, *, warn: bool = False) -> None:
        if not front._stops:
            front.stop()
        said(text, warn=warn)

    monkeypatch.setattr(front, "_say", stop_while_saying)
    caught: dict[str, str] = {}

    def ask() -> None:
        try:
            front.confirm("kick", {"leg": "left"})
        except QuestionWithdrawn as e:
            caught["why"] = str(e)

    asking = threading.Thread(target=ask)
    asking.start()
    asking.join(10)
    waited = asking.is_alive()
    front.questions.withdraw_all("the test is over")  # a question wrongly put is let go
    asking.join(10)
    assert not waited, "the question was put after the stop, and waited for an answer"
    assert caught == {"why": "the run was stopped"}
    front.end(1)
    assert not [line for line in _lines(out) if line["ev"] == "ask"]


def test_the_letting_go_comes_before_its_word(monkeypatch: pytest.MonkeyPatch) -> None:
    """A word on stderr can wait on a stderr nobody reads, and the letting go, and every op
    behind it, would wait too."""
    order: list[str] = []
    front, _out = _front(lambda: order.append("quit"))
    monkeypatch.setattr(front, "_say", lambda text, *, warn=False: order.append("said"))
    front.stop()
    order.clear()
    front.stop(now=True)
    assert order == ["quit", "said"]


def test_after_a_stop_no_question_is_put_even_past_the_fronts_own_check() -> None:
    """The questions are closed under the lock that puts them, so one asked of them directly,
    past the check `Front.ask` makes, is refused once a stop has come, rather than put and
    waited on with the loop's thread, where no second press reaches."""
    front, out = _front()
    front.stop()
    caught: dict[str, str] = {}

    def ask() -> None:
        try:
            front.questions.ask("confirm", "run kick(leg=left)?")
        except QuestionWithdrawn as e:
            caught["why"] = str(e)

    asking = threading.Thread(target=ask)
    asking.start()
    asking.join(10)
    waited = asking.is_alive()
    front.questions.withdraw_all("the test is over")  # a question wrongly put is let go
    asking.join(10)
    assert not waited, "the question was put after the stop, and waited for an answer"
    assert caught == {"why": "the run was stopped"}
    front.end(1)
    assert not [line for line in _lines(out) if line["ev"] == "ask"]


async def test_a_question_the_terminal_takes_back_by_going_away_never_names_a_stop() -> None:
    """The connection ending takes back the question the run waits on, and the run stops on that
    withdrawal, perhaps before the stop is counted: it names the terminal's going away either
    way, and never a stop nobody pressed."""
    front, _out = _front()
    agent = _Agent()
    front.bind(agent, asyncio.get_running_loop())
    front.questions.end()  # the terminal has gone, and its stop is not counted yet
    with pytest.raises(QuestionWithdrawn, match=TERMINAL_GONE):
        front.confirm("kick", {"leg": "left"})
    assert agent.executor.abort.is_set()
    assert agent.stop_reason == TERMINAL_GONE


# ── the last line ──


def test_the_end_line_names_an_error_or_how_the_run_ended() -> None:
    front, out = _front()
    front.errored("TransportError: gone")
    front.end(1)
    assert _lines(out)[-1] == {
        "ev": "end",
        "outcome": "error",
        "reason": "TransportError: gone",
        "exit_code": 1,
    }

    front, out = _front()
    front.finished("success", "done", run_dir="runs/x", summary={"steps": 3})
    front.end(0)
    end = _lines(out)[-1]
    assert (end["outcome"], end["run_dir"], end["summary"], end["exit_code"]) == (
        "success",
        "runs/x",
        {"steps": 3},
        0,
    )

    front, out = _front()
    front.end(1)
    assert _lines(out)[-1] == {
        "ev": "end",
        "outcome": "error",
        "reason": "exit code 1",
        "exit_code": 1,
    }


def test_a_goal_takes_stop_and_answer_and_says_so_of_anything_else() -> None:
    front, out = _front()
    front.on_op({"op": "line", "text": "kick"})
    front.on_op({"op": "answer", "id": 9, "yes": True})
    _until(lambda: len([line for line in _lines(out) if line["ev"] == "notice"]) == 2)
    notices = [line["text"] for line in _lines(out) if line["ev"] == "notice"]
    assert notices == [
        "roboglot onboard goal takes stop and answer, not 'line'",
        "no question 9 is waiting for that answer",
    ]
