"""The runner of `roboglot-robolab`: no episode flown twice, none dropped, none misjudged.

Three kinds of test, from the quickest to the truest:

- what one function says of one thing;
- whole runs of the real runner and the real ledger with everything outside them in memory and in
  step (`Sim`), which is how the runner can be killed at every single instant of a run;
- whole flights with real processes: a stand-in for `claude` that starts a real server over stdio
  and speaks MCP to it, an engine behind the real far end, and the runner killed for real
  (`Field`, `robolab_fake_claude.py`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import heapq
import itertools
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from roboglot_robolab.evalrun import (
    chat,
    cli,
    engine,
    far,
    figures,
    keeper,
    llms,
    pack,
    pilot,
    probe,
    runner,
    stream,
    timing,
)
from roboglot_robolab.evalrun import experiment as experiments
from roboglot_robolab.evalrun import ledger as ledgers
from roboglot_robolab.evalrun import rows as results
from roboglot_robolab.evalrun import status as statuses
from roboglot_robolab.evalrun.experiment import Experiment, Refusal
from roboglot_robolab.evalrun.kept import Kept
from roboglot_robolab.evalrun.ledger import CLOSED, ENDED, FLYING, OPEN, Flight, Ledger, LedgerError
from roboglot_robolab.evalrun.runner import (
    DONE,
    GO,
    LOST,
    NO_MORE,
    REFUSED,
    STOPPED,
    WRONG,
    Options,
    Runner,
    Slot,
)
from roboglot_robolab.evalrun.stream import Expected, Record, ending_of
from roboglot_robolab.farend.wirecodec import Status, encode, receive
from tests.robolab_fake_claude import ENDED as OUR_ENDED
from tests.robolab_fake_claude import OVER as OUR_OVER
from tests.robolab_fake_claude import VERSION, Events, calls, png

FAKE = Path(__file__).with_name("robolab_fake_claude.py")
LLM = "claude-opus-5-6"
OPEN_LLM = "nvidia/Nemotron-3.5-Super-VL"
"""One that flies without Claude Code (`pilot.CHAT`). `test_robolab_chat.py` flies it."""
TOKEN = "stand-in-token-0123456789"
PATIENCE_S = 90.0
"""How long a test waits for a real process, on a machine that is busy with everything else."""


def frozen(**changes: Any) -> dict[str, Any]:
    """An experiment's settings, as `cli.py` freezes them."""
    return {
        "llm": LLM,
        "effort": "high",
        "claude_code": VERSION,
        "prompt_sha256": "0" * 64,
        "glotfile_sha256": "1" * 64,
        "verbs": ["observe", "move_tool", "stop"],
        "action_space": "joint",
        "init_pose_noise": [],
        "seed": 0,
        "tasks": ["A"],
        "draw": None,
        "episodes": 2,
        "practice": False,
        "roboglot": {"version": "0.37.0", "commit": "a" * 40, "code_sha256": "2" * 64},
        "robolab": {"commit": "b" * 40},
        "engine": {"command": ["sim"], "env": {}, "cwd": ""},
        "session": {
            "robot": "robolab:sim",
            "server": "roboglot",
            "billing": "subscription",
            "own_sign_in": False,
            "flags": ["--effort", "high"],
            "environment": {},
            "send_on": "",
        },
        "session_minutes": 90.0,
        **changes,
    }


SENT_ON = {**frozen()["session"], "send_on": pilot.SEND_ON}
"""A session of practice that is told so where its pilot stops too early (`--send-on`)."""


# ── what one function says of one thing ───────────────────────────────────────────────────────


def test_the_wilson_interval_is_the_published_one() -> None:
    # Newcombe 1998, table I, method 3: 81 of 263, 15 of 148, 0 of 20, 1 of 29
    for (k, n), (low, high) in {
        (81, 263): (0.2553, 0.3662),
        (15, 148): (0.0624, 0.1605),
        (0, 20): (0.0, 0.1611),
        (1, 29): (0.0061, 0.1718),
    }.items():
        assert figures.wilson(k, n) == pytest.approx((low, high), abs=5e-5)
    assert figures.wilson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        figures.wilson(3, 2)


def test_percentiles_are_numpys() -> None:
    draw = random.Random(1)
    for count in (1, 2, 3, 10, 57):
        values = [draw.expovariate(0.1) for _ in range(count)]
        for share in (0.5, 0.9):
            assert figures.percentile(values, share) == pytest.approx(
                float(np.percentile(values, 100 * share))
            )


def test_a_draw_is_the_seeds_alone_and_two_draws_share_no_task() -> None:
    tasks = [f"Task{n}" for n in range(120)]
    practice = experiments.draw(tasks, 7, 40)
    gate = experiments.draw(tasks, 7, 24, skip=40)
    assert (len(practice), len(gate)) == (40, 24)
    assert not set(practice) & set(gate)
    assert experiments.draw(reversed(tasks), 7, 40) == practice
    assert experiments.draw(tasks, 8, 40) != practice
    # the order itself, so that no later Python or version of this draws another forty
    assert experiments.draw(tasks, 7, 3) == ["Task89", "Task44", "Task23"]
    with pytest.raises(Refusal, match="too few"):
        experiments.draw(tasks, 7, 90, skip=40)


def test_groups_are_cut_from_the_order_that_draws(capsys: pytest.CaptureFixture[str]) -> None:
    """So the group that was practised on is the very draw that practice flew."""
    tasks = [f"Task{n}" for n in range(120)]
    groups = experiments.groups_of(tasks[::-1], "7:40,24,56")
    assert list(groups) == ["1 to 40", "41 to 64", "65 to 120"]
    assert groups["1 to 40"] == experiments.draw(tasks, 7, 40)
    assert groups["41 to 64"] == experiments.draw(tasks, 7, 24, skip=40)
    assert groups["65 to 120"] == experiments.draw(tasks, 7, 56, skip=64)
    for wrong, why in (
        ("40,24,56", "SEED:N,N"),
        ("7:40,", "SEED:N,N"),
        ("7:40,24", "have 64 tasks, and this experiment has 120"),
        ("7:120,0", "each of its tasks"),
    ):
        with pytest.raises(Refusal, match=why):
            experiments.groups_of(tasks, wrong)


def test_the_hash_of_what_flies_leaves_out_what_does_not(tmp_path: Path) -> None:
    """Between two starts of one experiment the runner may be mended, and nothing that a pilot, its
    session or the simulator runs."""
    package, bridge = tmp_path / "package", tmp_path / "bridge"
    files = {
        package / "verbs.py": True,
        package / "pilot.md": True,
        package / "tasks" / "tabletop.glot": True,
        package / "evalrun" / "pilot.py": True,
        package / "evalrun" / "chat.py": True,
        package / "evalrun" / "llms.py": True,
        package / "evalrun" / "pointing.py": True,
        package / "evalrun" / "runner.py": False,
        package / "__pycache__" / "verbs.py": False,
        package / "notes.txt": False,
        bridge / "run.py": True,
        bridge / "setup_box.sh": True,
        bridge / "README.md": False,
    }
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"one\ntwo\n")
    code = experiments.Code()
    assert set(code._roots) == {"roboglot", "roboglot_robolab", "bridge/robolab"}
    code._roots = {"roboglot_robolab": str(package), "bridge/robolab": str(bridge)}
    was = code.hash()
    for path, counts in files.items():
        path.write_bytes(b"one\r\ntwo\r\n")
        assert code.hash() == was, "the same text as Windows has it"
        path.write_bytes(b"one\nthree\n")
        assert (code.hash() != was) == counts, path
        path.write_bytes(b"one\ntwo\n")
        assert code.hash() == was


def test_every_package_that_flies_with_us_is_named_by_its_version() -> None:
    from importlib.metadata import version

    found = experiments.installed()
    # ours, theirs, and none that only works on this code
    assert found["mcp"] == version("mcp")
    assert found["pydantic-core"] == version("pydantic-core")
    assert not {"roboglot", "roboglot-robolab", "pytest", "ruff"} & set(found)
    assert list(found) == sorted(found)


def test_tasks_come_from_a_file_with_its_comments(tmp_path: Path) -> None:
    file = tmp_path / "tasks.txt"
    file.write_text("# the first\nOne\n\n  Two  # a remark\n", "utf-8")
    assert experiments.tasks_from([], file) == ["One", "Two"]
    for given, why in (
        (["A", "A"], "twice"),
        (["../A"], "not a task's name"),
        ([], "no task was named"),
    ):
        with pytest.raises(Refusal, match=why):
            experiments.tasks_from(given, None)
    with pytest.raises(Refusal, match="not by both"):
        experiments.tasks_from(["A"], file)


@pytest.mark.parametrize(
    ("name", "full"),
    [
        ("claude-opus-5-6", True),
        ("claude-haiku-4-5-20251001", True),
        ("claude-opus-5-6[1m]", True),
        ("opus", False),
        ("claude-opus", False),
        ("default", False),
        ("claude-opus-5-6; rm", False),
    ],
)
def test_an_alias_is_no_llms_name(name: str, full: bool) -> None:
    assert pilot.full_name(name) is full


@pytest.mark.parametrize(
    ("name", "full"),
    [
        (OPEN_LLM, True),
        ("Qwen/Qwen3.5-VL-72B-Instruct", True),
        ("Nemotron-3.5-Super-VL", False),
        ("nvidia/nemotron", False),
        ("nvidia/", False),
        ("nvidia/Nemotron 3.5", False),
        ("nvidia/one/2", False),
        (LLM, False),
    ],
)
def test_a_name_among_many_makers_has_its_makers(name: str, full: bool) -> None:
    for billing in pilot.CHAT:
        assert pilot.full_name(name, billing) is full
        assert not (full and pilot.full_name(name)), "and Claude Code knows none of these"


@pytest.mark.parametrize(
    ("asked", "name", "ours"),
    [
        (OPEN_LLM, OPEN_LLM, True),
        (OPEN_LLM, "nemotron-3.5-super-vl", True),  # as NVIDIA's own examples serve it
        (OPEN_LLM, "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", True),
        (OPEN_LLM, "nvidia/Nemotron-3.5-Super-VL-fast", False),
        (OPEN_LLM, "nvidia/Nemotron-3.5-Super", False),
        (OPEN_LLM, "nvidia/Nemotron-3.5-Nano-VL", False),
        (OPEN_LLM, "nvidia/Nemotron-3x5-Super-VL", False),
        (OPEN_LLM, "somebody/Nemotron-3.5-Super-VL", False),
        (OPEN_LLM, LLM, False),
        (LLM, LLM, True),
        (f"{LLM}[1m]", LLM, True),
        (LLM, f"{LLM}-20261101", True),
        (LLM, LLM.title(), False),
        (LLM, "claude-haiku-4-5", False),
    ],
)
def test_an_llm_is_known_by_the_name_on_its_answers(asked: str, name: str, ours: bool) -> None:
    """The servers of one that is hosted may write its name otherwise, and nobody flies another."""
    assert stream.is_ours(name, asked) is ours


def test_a_command_is_words_or_a_list(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.command_of('["a b", "c"]', "--engine") == ["a b", "c"]
    assert cli.command_of('python "my run.py" --fast', "--engine") == [
        "python",
        "my run.py",
        "--fast",
    ]
    for wrong in ("", "[]", "[1]", '"open'):
        with pytest.raises(Refusal, match="--engine is not a command"):
            cli.command_of(wrong, "--engine")


# ── the ledger ────────────────────────────────────────────────────────────────────────────────


def test_the_ledger_writes_only_what_can_have_happened(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    says: dict[str, dict[str, Any]] = {
        "begin": {"session": "s"},
        "wait": {"why": "w"},
        "resume": {},
        "grounded": {"why": "w"},
        "ended": {"how": "pilot_done"},
        "closed": {"success": True, "steps": 1, "row": "r"},
    }
    roads = {
        OPEN: [],
        FLYING: ["begin"],
        ENDED: ["begin", "ended"],
        CLOSED: ["begin", "ended", "closed"],
    }
    for n, (state, road) in enumerate(roads.items()):
        for m, event in enumerate(says):
            key = {"task": "A", "run": 10 * n + m}
            for step in road:
                ledger.say(step, **key, **says[step])
            assert ledger.flight(("A", 10 * n + m)).state == state
            before = ledger.path.read_bytes()
            if (state, event) in ledgers.STEPS:
                ledger.say(event, **key, **says[event])
                assert ledger.path.read_bytes() != before
            else:
                with pytest.raises(LedgerError, match=f"is {state}, and `{event}`"):
                    ledger.say(event, **key, **says[event])
                assert ledger.path.read_bytes() == before
    ledger.close()
    again = Ledger(ledger.path)
    written = {key: flight for key, flight in ledger.flights.items() if flight != Flight(*key)}
    assert again.flights == written
    again.close()


def test_a_line_is_on_the_disk_before_say_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[bytes] = []
    ledger = Ledger(tmp_path / "ledger.jsonl")
    monkeypatch.setattr(os, "fsync", lambda _fd: synced.append(ledger.path.read_bytes()))
    ledger.say("runner", pid=1)
    ledger.say("runner", pid=2)
    ledger.close()
    assert [line.count(b"\n") for line in synced] == [1, 2]


def test_a_line_a_full_disk_cuts_short_is_taken_out_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.say("begin", task="A", run=0, session="s")
    whole = ledger.path.read_bytes()
    write, room = os.write, [20, 0]

    def full(fd: int, data: Any) -> int:
        if not (left := room.pop(0)):
            raise OSError(28, "No space left on device")
        return write(fd, bytes(data)[:left])

    monkeypatch.setattr(os, "write", full)
    with pytest.raises(OSError, match="No space"):
        ledger.say("ended", task="A", run=0, how="pilot_done")
    monkeypatch.setattr(os, "write", write)
    assert (ledger.path.read_bytes(), ledger.flight(("A", 0)).state) == (whole, FLYING)
    ledger.say("runner_end", code=4)
    ledger.close()
    assert [e["event"] for e in ledgers.read(ledger.path)] == ["begin", "runner_end"]


def test_a_cut_line_is_read_only_where_a_crash_explains_it(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    first = b'{"event":"runner","at":"","time":1.0}\n'
    path.write_bytes(first + b'{"event":"beg')
    assert len(ledgers.read(path)) == 1
    ledger = Ledger(path)  # the next runner ends the line it finds cut
    ledger.say("runner", pid=2)
    ledger.close()
    assert [e["event"] for e in ledgers.read(path)] == ["runner", "runner"]
    path.write_bytes(first + b'{"event":"beg\n{"event":"task","time":1.0}\n')
    with pytest.raises(LedgerError, match="damaged at line 2"):
        ledgers.read(path)


# ── what a session says ───────────────────────────────────────────────────────────────────────


def event_line(event: dict[str, Any]) -> bytes:
    return json.dumps(event).encode() + b"\n"


def test_a_picture_is_kept_as_what_it_was(tmp_path: Path) -> None:
    import base64
    import hashlib

    data = png(64, 48, 7)
    record = Record(tmp_path / "stream.jsonl", pictures=tmp_path / "pictures")
    events = Events("s", LLM)
    call = events.calls("robot_observe", {})
    content = [
        {"type": "image", "data": base64.b64encode(data).decode(), "mimeType": "image/png"},
        {"type": "text", "text": "seen"},
    ]
    record.feed(event_line(call))
    record.feed(event_line(events.answered(call, content)))
    record.close()
    kept = record.path.read_text("utf-8")
    assert "iVBOR" not in kept
    answer = json.loads(kept.splitlines()[1])
    picture = answer["message"]["content"][0]["content"][0]["source"]["data"]
    sha = hashlib.sha256(data).hexdigest()
    assert picture == {
        "sha256": sha,
        "bytes": len(data),
        "width": 64,
        "height": 48,
        "kind": "png",
    }
    assert "seen" in kept
    # the answer is in the event twice, and the pilot was given one picture
    said = record.totals()
    assert (said["pictures"], said["picture_bytes"]) == (1, len(data))
    assert Record.reread(record.path, "s").totals() == said
    assert (tmp_path / "pictures" / f"{sha}.png").read_bytes() == data


def test_a_long_text_of_no_known_kind_is_not_kept_whole(tmp_path: Path) -> None:
    record = Record(tmp_path / "stream.jsonl")
    record.feed(event_line({"type": "user", "tool_use_result": "x" * 200_000}))
    record.close()
    assert record.path.stat().st_size < 1000


def test_a_secret_is_written_nowhere(tmp_path: Path) -> None:
    record = Record(tmp_path / "stream.jsonl", secrets=[TOKEN])
    record.feed(event_line({"type": "system", "words": f"signed in with {TOKEN}."}))
    record.feed(f"not JSON, {TOKEN}\n".encode())
    record.mark("start", argv=[TOKEN])
    record.close()
    kept = record.path.read_text("utf-8")
    assert TOKEN not in kept
    assert kept.count("<removed>") == 3
    ledger = Ledger(tmp_path / "ledger.jsonl", secrets=[TOKEN])
    ledger.say("runner", why=f"{TOKEN} and half a character \ud83d")
    ledger.close()
    assert TOKEN not in ledger.path.read_text("utf-8")
    assert ledgers.read(ledger.path)[0]["why"] == "<removed> and half a character \ud83d"


ODD = {
    "content that is no list": {"type": "assistant", "message": {"content": 5}},
    "a delay in words": {"type": "system", "subtype": "api_retry", "retry_delay_ms": "soon"},
    "a date for a time": {
        "type": "rate_limit_event",
        "rate_limit_info": {"status": "allowed", "resetsAt": "2026-12-28", "unifiedWindows": 3},
    },
    "tokens in words": {
        "type": "assistant",
        "message": {"id": "m", "model": LLM, "content": [], "usage": {"input_tokens": "many"}},
    },
    "half a character": {"type": "user", "message": {"content": "cut short at \ud83d"}},
    "lists in lists without end": b'{"type":"user","message":' + b"[" * 3000 + b"]" * 3000 + b"}",
    "no JSON": b"Killed",
}


@pytest.mark.parametrize("odd", ODD.values(), ids=ODD.keys())
def test_an_event_of_another_shape_costs_no_more_than_itself(
    tmp_path: Path, odd: dict[str, Any] | bytes
) -> None:
    record = Record(tmp_path / "stream.jsonl")
    events = Events("s", LLM)
    for event in (events.init(), odd, events.calls("robot_observe", {}), events.result("Done.")):
        record.feed(event if isinstance(event, bytes) else event_line(event))
    record.close()
    assert record.totals()["tool_calls"] == {"robot_observe": 1}
    assert ending_of(record, 0).kind == "done"
    kept = record.path.read_text("utf-8").splitlines()
    assert len([json.loads(line) for line in kept]) >= 4


def test_a_full_disk_costs_the_record_its_lines_and_not_what_they_say(tmp_path: Path) -> None:
    class Full:
        closed = False

        def write(self, data: bytes) -> int:
            raise OSError(28, "No space left on device")

        def close(self) -> None:
            self.closed = True

    record = Record(tmp_path / "stream.jsonl")
    events = Events("s", LLM)
    record.feed(event_line(events.init()))
    record._file.close()
    record._file = Full()  # type: ignore[assignment]
    record.feed(event_line(events.calls("robot_observe", {})))
    record.feed(event_line(events.result("Done.")))
    record.close()
    assert ending_of(record, 0).kind == "done"
    assert (record.totals()["tool_calls"], record.totals()["lines_not_kept"]) == (
        {"robot_observe": 1},
        2,
    )


def test_what_a_session_came_to(tmp_path: Path) -> None:
    """A resumed session's last event counts all of it, and one that was stopped has none."""
    record = Record(tmp_path / "stream.jsonl")
    events = Events("s", LLM)
    record.begin_process(session="s")
    record.feed(event_line(events.init()))
    record.feed(event_line(events.limits({"seven_day": 0.17, "five_hour": 0.4})))
    record.feed(event_line(events.calls("robot_run_verb", {"verb": "move"})))
    record.feed(event_line(events.calls("robot_observe", {})))
    halfway = record.totals()
    assert (halfway["whole"], halfway["turns"]) == (False, 2)
    assert halfway["counted_by"] == stream.OUR_SUM
    assert halfway["tokens"] == {"input": 20, "output": 2, "cache_read": 2000, "cache_write": 400}
    assert halfway["cost_usd"] is None

    record.feed(event_line(events.failed("overloaded", "529")))
    record.feed(event_line(events.broke(529, "529")))
    record.begin_process(session="s", resume=True)
    record.feed(event_line(events.init()))
    record.feed(event_line(events.compacted()))
    record.feed(event_line(events.calls("robot_run_verb", {"verb": "grip"})))
    record.feed(event_line(events.limits({"seven_day": 0.18, "five_hour": 0.5})))
    record.feed(event_line(events.result("Done.")))
    record.close()
    whole = record.totals()
    assert (whole["whole"], whole["turns"]) == (True, 3)
    assert whole["counted_by"] == stream.SESSIONS_OWN
    assert whole["tool_calls"] == {"robot_observe": 1, "robot_run_verb": 2}
    assert whole["verbs"] == {"grip": 1, "move": 1}
    assert whole["tokens"]["output"] == 120
    assert (whole["largest_context"], whole["compactions"]) == (10 + 200 + 1000, 1)
    assert halfway["compactions"] == 0
    assert whole["llms"] == [LLM]
    assert whole["cost_usd"] == pytest.approx(0.03)
    assert whole["limits"]["first"]["windows"]["five_hour"]["used"] == 0.4
    assert whole["limits"]["last"]["windows"]["seven_day"]["used"] == 0.18
    # and a runner that was not there reads the same from the file
    assert Record.reread(record.path, "s").totals() == whole
    record.forget()
    assert (record.totals()["largest_context"], record.totals()["compactions"]) == (0, 0)


def test_what_only_our_own_loop_says_of_a_session(tmp_path: Path) -> None:
    """It names no cost of an LLM whose price it does not know, which is not a cost of nothing. And
    it says to how many pictures it went down where the service would not have more, and when it
    went on with the last look's alone."""
    record = Record(tmp_path / "stream.jsonl")
    events = Events("s", LLM)
    record.feed(event_line(events.calls("robot_observe", {})))
    fewer = {"type": "system", "subtype": "fewer_pictures", "session_id": "s"}
    for most in (8, 4):
        record.feed(event_line({**fewer, "most": most}))
        record.feed(event_line({**fewer, "subtype": "last_look_alone", "pictures": most}))
    last = events.result("Done.")
    del last["total_cost_usd"], last["modelUsage"][LLM]["costUSD"]
    record.feed(event_line(last))
    record.close()
    said = record.totals()
    assert (said["whole"], said["fewer_pictures"], said["busy_cuts"]) == (True, 4, 2)
    assert (said["cost_usd"], said["by_llm"][LLM]["cost_usd"]) == (None, None)
    assert Record.reread(record.path, "s").totals() == said
    record.forget()
    assert not {"fewer_pictures", "busy_cuts"} & record.totals().keys()


def test_a_step_of_a_chain_that_ran_is_a_call_of_its_verb(tmp_path: Path) -> None:
    """And one that was asked for and not tried is none. The chain is one call of its tool, in one
    answer, and all that the robot does from the last answer's end to its own is its."""
    from roboglot_robolab.transport import EPISODE_OVER
    from roboglot_robolab.verbs import ENDED as DURING

    record = Record(tmp_path / "stream.jsonl")
    events = Events("s", LLM)
    at = iter(range(100, 220, 10))

    def feed(event: dict[str, Any]) -> None:
        record._understand({**event, "received": float(next(at))})

    steps = [{"verb": verb, "params": {}} for verb in ("move", "grip", "move", "observe")]

    def report(ran: dict[int, bool], words: str = "took 1.0 s") -> list[dict[str, Any]]:
        each = [
            {"step": n, "verb": steps[n - 1]["verb"], "ok": ok, "summary": words}
            for n, ok in ran.items()
        ]
        said = {"ok": all(ran.values()), "summary": "as far as it came", "steps": each}
        return [{"type": "text", "text": json.dumps(said, indent=2)}]

    feed(events.init())  # at 100
    alone = events.calls("robot_run_verb", {"verb": "move"})
    feed(alone)
    feed(events.answered(alone, [{"type": "text", "text": "{}"}]))
    # a second call of the same answer, which Claude Code often tells of after the first's result
    chain = events.calls("robot_run_verbs", {"steps": steps})
    chain["message"]["id"] = alone["message"]["id"]
    feed(chain)
    # at 140: the second step ended it, the third was not tried, and the look at its end was taken
    feed(events.answered(chain, report({1: True, 2: False, 4: True})))
    whole = events.calls("robot_run_verbs", {"steps": steps[:3]})
    feed(whole)
    feed(events.answered(whole, report({1: True, 2: True, 3: True})))  # at 160
    refused = events.calls("robot_run_verbs", {"steps": steps})
    feed(refused)
    feed(events.answered(refused, [{"type": "text", "text": "nothing that is a report"}]))
    last = events.calls("robot_run_verbs", {"steps": steps})
    feed(last)
    feed(events.answered(last, report({1: True, 2: False, 4: False}, DURING)))  # at 200
    feed(events.calls("robot_run_verbs", {"steps": steps}))  # and one that was never answered
    said = record.totals()
    assert (said["turns"], said["tool_calls"]) == (5, {"robot_run_verb": 1, "robot_run_verbs": 5})
    assert said["verbs"] == {"grip": 3, "move": 5, "observe": 2}
    assert said["chains"] == [
        {"steps": 3, "done": False, "over": False},
        {"steps": 3, "done": True, "over": False},
        {"steps": 0, "done": False, "over": False},
        {"steps": 3, "done": False, "over": True},
    ]
    # what the episode's end ended did not end early, and the arm's verbs say both in these words
    assert figures.cut_short(said["chains"]) == 2
    assert DURING.startswith(stream.OVER) and EPISODE_OVER.startswith(stream.OVER)
    assert (DURING, EPISODE_OVER) == (OUR_ENDED, OUR_OVER), "the stand-in says the same"
    assert said["acted"] == [[100.0, 140.0], [140.0, 160.0], [160.0, 180.0], [180.0, 200.0]]
    record.forget()
    assert [record.totals()[name] for name in ("verbs", "chains", "acted")] == [{}, [], []]


def test_a_context_that_was_cut_is_told_from_one_that_was_summed_up(tmp_path: Path) -> None:
    """No event says that Claude Code took the oldest pictures out of a request. The next answer has
    less to read, and that shows."""
    record = Record(tmp_path / "stream.jsonl")
    events = Events("s", LLM)

    def reads(tokens: int, **changes: Any) -> None:
        event = events.calls("robot_observe", {})
        event["message"]["usage"] = {"input_tokens": 0, "cache_read_input_tokens": tokens}
        event["message"].update(changes)
        for _ in range(2):  # an answer of two blocks is two events, and they repeat its usage
            record.feed(event_line(event))

    for tokens in (5_000, 9_000, 7_000, 11_000):
        reads(tokens)
    assert (record.totals()["context_cuts"], record.totals()["compactions"]) == (1, 0)
    record.feed(event_line(events.compacted()))
    reads(2_000)
    reads(0, model="<synthetic>")  # a notice of Claude Code's own
    record.feed(event_line(events.failed("overloaded", "529")))
    reads(6_000)
    said = record.totals()
    assert (said["context_cuts"], said["compactions"], said["turns"]) == (1, 1, 6)
    reads(5_999)
    said = record.totals()
    assert (said["context_cuts"], said["largest_context"]) == (2, 11_000)
    record.close()
    assert Record.reread(record.path, "s").totals() == said


def test_why_a_session_ended(tmp_path: Path) -> None:
    events = Events("s", LLM)
    soon = 2_000_000_000
    rejected = events.limits({"five_hour": 1.0}, status="rejected", resets=soon)
    no_result: dict[str, Any] = {}
    cases: list[tuple[list[dict[str, Any]], int, str, str]] = [
        ([events.init(), events.result("Done.")], 0, "done", ""),
        (
            [
                events.init(),
                rejected,
                events.failed("rate_limit", "limit"),
                events.broke(429, "limit"),
            ],
            1,
            "outside",
            "rate_limit",
        ),
        (
            [events.init(), events.failed("server_error", "500"), events.broke(500, "500")],
            1,
            "outside",
            "server_error",
        ),
        ([events.init(), events.broke(529, "Overloaded")], 1, "outside", "529"),
        (
            [events.init(), events.broke(None, "Unable to connect to API (ECONNRESET)")],
            1,
            "outside",
            "connection",
        ),
        (
            [
                events.init(),
                events.failed("authentication_failed", "/login"),
                events.broke(401, ""),
            ],
            1,
            "operator",
            "authentication_failed",
        ),
        (
            [events.init(), events.failed("model_not_found", "no such"), events.broke(404, "")],
            1,
            "operator",
            "model_not_found",
        ),
        ([events.init(), events.broke(400, "prompt is too long")], 1, "error", "too long"),
        ([events.init()], 3, "unsure", "exit code 3"),
        ([events.init(), events.retry(30.0)], 1, "unsure", "waited to try again"),
        # what a crash may leave behind, by the agent-sdk/cost-tracking page
        (
            [
                events.init(),
                events.result(
                    subtype="error_during_execution",
                    is_error=True,
                    stop_reason=None,
                    terminal_reason=None,
                    modelUsage={},
                    errors=["the worker died"],
                ),
            ],
            1,
            "unsure",
            "error_during_execution: the worker died",
        ),
        ([no_result], 1, "never_began", "exit code 1"),
    ]
    for n, (said, code, kind, words) in enumerate(cases):
        record = Record(tmp_path / f"{n}.jsonl")
        for event in said:
            if event:
                record.feed(event_line(event))
        ending = ending_of(record, code, "")
        record.close()
        said_so = ending.kind if ending.sure else {"outside": "unsure"}[ending.kind]
        assert (said_so, words in ending.why) == (kind, True), (n, ending)
        assert ending.resets == (soon if words == "rate_limit" else 0.0)


@pytest.mark.parametrize(
    ("words", "kind"),
    [
        # Claude Code's own (code.claude.com/docs/en/errors), and those of what is under it
        ("Unable to connect to API (ECONNRESET)", "outside"),
        ("Connection error.", "outside"),
        ("Request timed out", "outside"),
        ("The operation timed out.", "outside"),
        ("Request was aborted.", "outside"),
        ("terminated", "outside"),
        ("fetch failed", "outside"),
        ("getaddrinfo EAI_AGAIN api.example.com", "outside"),
        ("getaddrinfo ENOTFOUND api.example.com", "outside"),
        ("The socket connection was closed unexpectedly.", "outside"),
        ("Stream idle timeout - partial response received", "outside"),
        ("Connection closed mid-response. The response above may be incomplete.", "outside"),
        ("Server is temporarily limiting requests (not your usage limit)", "outside"),
        ("Something nobody has written down", "unsure"),
        ("400 the request timed out of its range", "error"),
    ],
)
def test_a_lost_connection_is_told_from_an_error_of_the_sessions_own(
    tmp_path: Path, words: str, kind: str
) -> None:
    """Such a session was taken for one that failed by itself, which costs the episode, and two of
    them stop the run (22 December 2026)."""
    events = Events("s", LLM)
    record = Record(tmp_path / "stream.jsonl")
    status = 400 if words.startswith("400") else None
    for event in (
        events.init(),
        events.failed("invalid_request" if status else "unknown", f"API Error: {words}"),
        events.broke(status, f"API Error: {words}"),
    ):
        record.feed(event_line(event))
    record.close()
    ending = ending_of(record, 1)
    assert ("unsure" if not ending.sure else ending.kind) == kind
    if not ending.sure:
        assert ending.kind == "outside"


# ── how a session is started ──────────────────────────────────────────────────────────────────


@pytest.fixture
def recipe(tmp_path: Path) -> pilot.Recipe:
    return pilot.Recipe(
        claude=("claude",),
        claude_code=VERSION,
        llm=LLM,
        effort="high",
        prompt="You drive an arm.",
        glotfile=tmp_path / "contract.glot",
    )


def test_the_default_prompt_has_every_tool_it_speaks_of(recipe: pilot.Recipe) -> None:
    """`pilot.md` calls the tools "described below", so below it they have to be, and all of it is
    on a command line, which Windows keeps short."""
    from roboglot_robolab.verbs import robolab_verbs

    said, message = cli.default_prompt(), cli.PROMPT.read_text("utf-8").rstrip()
    before, end = message.split("\n# The end\n")
    assert said.startswith(before.rstrip() + "\n\n# Tools\n\n")
    below = said.removesuffix("\n\n# The end\n" + end).rpartition("\n# Tools\n\n")[2]
    assert "# The end" not in below
    names = [name for name in robolab_verbs() if f"`{name}`" in message]
    assert len(names) > 5
    assert [name for name in names if f"\n{name} {{" not in f"\n{below}"] == []
    whole = dataclasses.replace(recipe, prompt=said)
    assert len(said) < pilot.command_length(whole) < pilot.LONGEST_COMMAND


def test_the_prompt_does_not_say_what_ends_an_episode() -> None:
    """RoboLab ends one the moment its success check passes. A pilot that knows of that can read the
    check off the clock: it still runs, so something is missing. The form wants nothing of the
    simulator in a policy."""
    said = cli.default_prompt()
    assert "Nobody tells you whether the job counts as done: judge that yourself" in said
    assert "Your work is over when a tool says that the episode is over, and not before." in said
    for word in ("ends by itself", "still run", "while it run", "goes on running", "job is done"):
        assert word not in said, word


def test_the_prompt_says_what_leans_by_itself_and_hops_up_what_cannot() -> None:
    """On the hand that our practice flights have, one long hop jerked it down between the pads as
    it started, and it met the edge. What is only 2 or 3 cm thick slid out of the hand that leans
    though, in the flights and in 16 of 24 tries, and got up by hops in 17."""
    up = cli.default_prompt().partition("- What weighs over 0.65 kg ")[2].partition("\n")[0]
    leans, _, other = up.partition(" Onto something higher, what is thin or stands tall ")
    assert leans.startswith("`take` lifts with the hand leaning by itself, "), up
    assert "`carry` and `set_down` go on from there as ever. By any other grip it stays " in leans
    assert "each_cm" not in leans and "then up in one, with each_cm 20" in other, other


def test_the_prompt_has_a_pilot_go_round_until_the_episode_is_over() -> None:
    """Most of our practice flights that the big LLM lost were lost by a pilot that took its job for
    done: it named in a report what leaned or stood at the very edge, with a third of its time left
    or more. Told not to end its work it did so all the same, wherever that was said. So the part
    says what to do instead, step by step, and it is the last that the prompt says. Told to wait
    once a round, pilots looked and waited until the time was out, so it waits once in all."""
    end = cli.PROMPT.read_text("utf-8").partition("\n# The end\n\n")[2]
    judge, over, steps, last = end.strip().split("\n\n")
    assert judge.startswith("Nobody tells you whether the job counts as done: judge that yourself")
    assert over.startswith("Your work is over when a tool says that the episode is over, and not ")
    assert over.endswith("go round like this until then, with a call in every reply:")
    look, name, mend, else_wait = steps.split("\n")
    assert look.startswith("1. Look from a side that you have not looked from yet, and `measure` ")
    for seen in ("leans", "sticks out", "on a rim", "near an edge", "with one end"):
        assert seen in name, seen
    assert "take the thing up again" in mend
    assert else_wait.startswith("4. With nothing left to mend, bring one more thing ")
    assert "`wait` 2 seconds, once: a second wait mends nothing." in else_wait
    assert "no round ends without a new grip, as long as 12 seconds are left:" in else_wait
    assert "however good it looks and whatever the risk" in else_wait
    assert "or, unless it has to stand, lying where it stood." in else_wait
    assert "one such call a round" not in else_wait and "the rest out" not in else_wait
    assert last.startswith("A report ends your work for good")
    assert cli.default_prompt().endswith(last), "the cards stand before it, and nothing after it"


def test_the_prompt_puts_what_is_too_wide_first_only_where_the_order_is_open() -> None:
    """Where a pilot may choose which things to take at all, "the choice" named the hardest. Such a
    thing goes in once that lies on its side, and what is in there by then falls out."""
    said = cli.default_prompt()
    first = "Where the order is yours, begin with what is too wide for the hand on every side, "
    assert f"{first}while what it goes into is still empty." in said


def test_the_chain_that_the_prompt_shows_is_the_one_that_room_writes_out() -> None:
    said = cli.PROMPT.read_text("utf-8")
    shown = said.partition("The chain with which `room` ends, for example `robot_run_verbs(steps=")
    steps = json.JSONDecoder().raw_decode(shown[2])[0]
    assert [one["verb"] for one in steps] == ["take", "carry", "set_down", "observe"]
    assert [set(one.get("params", {})) for one in steps] == [{"grip"}, {"place"}, {"place"}, set()]
    assert steps[1]["params"] == steps[2]["params"]


def test_the_prompt_has_the_cards_of_what_the_contract_allows(tmp_path: Path) -> None:
    """So the same code flies the same tasks with fewer verbs, by a shorter contract alone."""
    from roboglot_robolab.movements import MOVEMENTS

    whole = cli.CONTRACT.read_text("utf-8")
    verbs = cli.allowed_by(cli.CONTRACT)
    fewer = [name for name in verbs if name not in {one.name for one in MOVEMENTS}]
    assert len(fewer) < len(verbs)
    path = tmp_path / "fewer.glot"
    path.write_text(whole.replace(", ".join(verbs), ", ".join(fewer)), "utf-8")
    assert cli.allowed_by(path) == fewer
    said, less = cli.default_prompt(), cli.default_prompt(path)
    has = [[name for name in verbs if f"\n{name} {{" in prompt] for prompt in (said, less)]
    assert has == [verbs[:-1], fewer[:-1]], "each but `stop`, which every robot has"
    path.write_text("a contract\n", "utf-8")
    with pytest.raises(Refusal, match=r"the task contract .*fewer\.glot is none"):
        cli.default_prompt(path)


def test_the_robots_tools_are_the_servers() -> None:
    from roboglot import mcp_server
    from roboglot_robolab.verbs import MOVE_TIMEOUT_S

    assert tuple(mcp_server.TOOL_NAMES) == pilot.ROBOT_TOOLS
    assert set(pilot.KEPT_BACK) < set(pilot.ROBOT_TOOLS)
    assert sorted((*pilot.OFFERED, *pilot.KEPT_BACK)) == sorted(pilot.ROBOT_TOOLS)
    told = cli.default_prompt(cli.CONTRACT)
    assert not [name for name in pilot.OFFERED if f"`{name}(" not in told]
    assert mcp_server.CHAIN_MAX == pilot.CHAIN_MAX
    longest = 1000 * MOVE_TIMEOUT_S * mcp_server.CHAIN_MAX
    assert longest <= pilot.TOOL_CALL_MS, "Claude Code would leave a chain while its robot moves"


def test_the_sessions_command_line(recipe: pilot.Recipe, tmp_path: Path) -> None:
    """Its one prompt is on the line, and where it is sent on it reads what it is told. That is for
    practice, so nothing that is forgotten brings it about."""
    air = pilot.Air(tmp_path / "air")
    told = dataclasses.replace(recipe, send_on=True)
    first = told.command(air, "Do it.", "an-id", resume=False)
    assert first == [
        "claude",
        "-p",
        "--session-id",
        "an-id",
        "--" + "model",
        LLM,
        "--effort",
        "high",
        "--system-prompt",
        "You drive an arm.",
        "--restricted",
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        str(air.robot_json),
        "--allowedTools",
        "mcp__robot__*",
        "--disallowedTools",
        "mcp__robot__robot_list",
        "mcp__robot__robot_list_verbs",
        "mcp__robot__robot_say",
        "mcp__robot__robot_load_glotfile",
        "mcp__robot__robot_recall",
        "mcp__robot__robot_remember",
        "--permission-mode",
        "dontAsk",
        "--disable-slash-commands",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    resumed = told.command(air, "Go on.", "an-id", resume=True)
    assert resumed[1:4] == ["-p", "--resume", "an-id"]
    assert resumed[4:] == first[4:]
    assert json.loads(pilot.message("Do it, \u00e9.\n")) == {
        "type": "user",
        "message": {"role": "user", "content": "Do it, \u00e9.\n"},
        "parent_tool_use_id": None,
    }
    assert pilot.message("a\nb").count(b"\n") == 1

    for words, which in (("Do it.", "--session-id"), (pilot.RESUME_PROMPT, "--resume")):
        command = recipe.command(air, words, "an-id", resume=which == "--resume")
        assert command[1:5] == ["-p", words, which, "an-id"]
        assert command[5:] == [*first[4:-5], *first[-3:]]
    assert (recipe.said()["send_on"], told.said()["send_on"]) == ("", pilot.SEND_ON)
    assert pilot.SEND_ON.count("N s") == 1


def test_the_command_line_of_a_session_without_claude_code(
    recipe: pilot.Recipe, tmp_path: Path
) -> None:
    """The same prompt, server and words go to our own program. How it asks the LLM is on the line
    too, so an experiment freezes it with the rest and the form can tell of it."""
    air = pilot.Air(tmp_path / "air")
    told = dataclasses.replace(recipe, billing="nebius", llm=OPEN_LLM, claude=(), claude_code="")
    first = told.command(air, "Do it.", "an-id", resume=False)
    flags = [
        *("--llm", OPEN_LLM, "--effort", "high", "--system-prompt", "You drive an arm."),
        *("--mcp-config", str(air.robot_json), "--api", "https://api.tokenfactory.nebius.com/v1"),
        *("--longest-answer", "16384", "--temperature", "0.6", "--top-p", "0.95"),
        *("--pictures", "8", "--pictures-in", "answers", "--points-in", "thousandths"),
        *("--most-answers", "300"),
    ]
    program = [sys.executable, "-m", "roboglot_robolab.evalrun.chat"]
    where = ["--folder", str(air.config), "--wait", "21600"]
    assert first == [*program, "--session-id", "an-id", *where, *flags, "--", "Do it."]
    known = told.command(air, "Do it.", "an-id", resume=False, served=True)
    assert known == [*first[:9], "--served", *first[9:]]
    assert chat.parser().parse_args(known[len(program) :]).served
    resumed = told.command(air, pilot.RESUME_PROMPT, "an-id", resume=True)
    assert resumed == [*program, "--resume", "an-id", *where, *flags, "--", pilot.RESUME_PROMPT]
    on = dataclasses.replace(told, send_on=True).command(air, "Do it.", "an-id", resume=False)
    listens = ["--input-format", "stream-json"]
    assert on == [*program, "--session-id", "an-id", *where, *flags, *listens]
    for line in (first, resumed, on):
        asked = chat.parser().parse_args(line[len(program) :])  # and it takes every one of them
        assert (asked.llm, asked.folder, asked.pictures) == (OPEN_LLM, air.config, 8)
        assert (asked.wait, asked.served) == (recipe.wait_s, False)
        assert asked.words == (None if line is on else line[-1])
    elsewhere = dataclasses.replace(told, api="http://127.0.0.1:8000/v1")
    assert "http://127.0.0.1:8000/v1" in elsewhere.flags("robot.json")

    said, theirs = told.said(), recipe.said()
    assert (said["api"], said["environment"]) == ("https://api.tokenfactory.nebius.com/v1", {})
    assert said["flags"][:7] == [*flags[:5], "pilot.md", "--mcp-config"]
    assert elsewhere.said()["api"] == "http://127.0.0.1:8000/v1"
    assert "api" not in theirs, "what is frozen of a Claude pilot is as it was"
    assert told.expected("an-id") == dataclasses.replace(
        recipe.expected("an-id"), llm=OPEN_LLM, claude_code="", sign_in=("NEBIUS_API_KEY",)
    )


def test_the_robots_server_is_roboglot_held_to_its_contract(
    recipe: pilot.Recipe, tmp_path: Path
) -> None:
    air = pilot.Air(tmp_path / "air")
    servers = recipe.servers(air, "127.0.0.1:4242/3")["mcpServers"]
    assert list(servers) == ["robot"]
    robot = servers["robot"]
    assert [robot["command"], *robot["args"]] == [
        sys.executable,
        "-m",
        "roboglot",
        "serve-mcp",
        "--robot",
        "robolab:sim",
        "--address",
        "127.0.0.1:4242/3",
        "--glotfile",
        str(tmp_path / "contract.glot"),
        "--lock-glotfile",
        "--yes",
        "--no-memory",
        "--no-log",
    ]
    assert robot["alwaysLoad"] is True
    # Claude Code hands a server its own environment, so the sign-in is put out of its sight
    assert {name: robot["env"][name] for name in pilot.SIGN_IN_NAMES} == dict.fromkeys(
        pilot.BILLINGS.values(), ""
    )
    for name in ("ROBOGLOT_MEMORY_DIR", "ROBOGLOT_REGISTRY_DIR"):
        assert Path(robot["env"][name]).parent == air.root
    assert {robot["env"][name] for name in pilot.ONE_THREAD} == {"1"}


def test_a_session_has_one_credential_and_none_of_anybodys_settings(
    recipe: pilot.Recipe, tmp_path: Path
) -> None:
    base = {
        "PATH": "/bin",
        "HOME": "/home/x",
        "CLAUDE_CODE_OAUTH_TOKEN": TOKEN,
        "ANTHROPIC_API_KEY": "sk-key",
        "NEBIUS_API_KEY": "neb-key",
        "ANTHROPIC_AUTH_TOKEN": "bearer",
        "ANTHROPIC_BASE_URL": "http://elsewhere",
        "ANTHROPIC_MODEL": "opus",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "CLAUDE_CONFIG_DIR": "/home/x/.claude",
        "CLAUDE_CODE_EFFORT_LEVEL": "low",
        "MCP_TIMEOUT": "5",
        "AWS_SECRET_ACCESS_KEY": "aws",
        "GITHUB_TOKEN": "gh",
        "ROBOGLOT_ROBOT": "another",
    }
    air = pilot.Air(tmp_path / "air")
    env = recipe.environment(air, base)
    settings = {name: value for name, value, _why in pilot.SETTINGS}
    assert env == {
        "PATH": "/bin",
        "HOME": "/home/x",
        **settings,
        pilot.WAIT_CAP: "21600000",
        "CLAUDE_CONFIG_DIR": str(air.config),
        "CLAUDE_CODE_OAUTH_TOKEN": TOKEN,
    }
    assert env["MCP_TIMEOUT"] == "600000"
    assert env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "1000000"

    by_key = dataclasses.replace(recipe, billing="api")
    env = by_key.environment(air, base)
    assert env["ANTHROPIC_API_KEY"] == "sk-key"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env
    assert by_key.expected("s").sign_in == ("ANTHROPIC_API_KEY",)
    assert recipe.expected("s").sign_in == ("none",)
    by_token = dataclasses.replace(recipe, billing="nebius")
    env = by_token.environment(air, base)
    one_thread = dict.fromkeys(pilot.ONE_THREAD, "1")
    assert env == {"PATH": "/bin", "HOME": "/home/x", "NEBIUS_API_KEY": "neb-key", **one_thread}
    as_a_shell_may_have_them = {name: f"{value}\r\n" for name, value in base.items()}
    for one in (recipe, by_key, by_token):
        assert one.secrets(base) == [TOKEN, "sk-key", "neb-key"]
        assert one.secrets(as_a_shell_may_have_them) == [TOKEN, "sk-key", "neb-key"]
        assert one.sign_in_missing(base) is None
        assert f"{pilot.BILLINGS[one.billing]}" in (one.sign_in_missing({}) or "")
    own = dataclasses.replace(recipe, own_sign_in=True).environment(air, base)
    assert not {"CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN"} & set(own)


def test_an_engine_is_given_no_credential_of_the_llms() -> None:
    base = {
        "PATH": "/bin",
        "CLAUDE_CODE_OAUTH_TOKEN": TOKEN,
        "ANTHROPIC_API_KEY": "k",
        "NEBIUS_API_KEY": "k",
        "DISPLAY": ":0",
    }
    assert set(pilot.BILLINGS.values()) < set(base), "a new one belongs in here"
    assert engine.engine_environment(base, {"OMNI_KIT": "1"}) == {
        "PATH": "/bin",
        "DISPLAY": ":0",
        "OMNI_KIT": "1",
    }


# ── RoboLab's rows ────────────────────────────────────────────────────────────────────────────


def test_a_row_cut_short_is_no_row_and_is_taken_out_of_the_way(tmp_path: Path) -> None:
    output = tmp_path / "output"
    output.mkdir()
    whole = {"env_name": "AEnv", "run": 0, "episode": 0, "success": True, "episode_step": 9}
    path = output / results.NAME
    path.write_bytes(json.dumps(whole).encode() + b'\n{"env_name": "AEnv", "ru')
    if sys.platform != "win32":
        path.chmod(0o444)  # as one of root's is to everybody else
    assert [row.run for row in results.rows(output)] == [0]
    assert results.row_of(output, 1) is None
    assert results.mend(output) == '{"env_name": "AEnv", "ru'
    assert path.read_bytes() == json.dumps(whole).encode() + b"\n"
    assert results.mend(output) == ""
    assert (tmp_path / f"{results.NAME}.cut").read_bytes().startswith(b'{"env_name"')


@pytest.mark.parametrize("verdict", ["true", 1, 0, [], "nothing"])
def test_what_is_no_verdict_is_an_error_and_no_failure(tmp_path: Path, verdict: Any) -> None:
    line = {"env_name": "AEnv", "run": 0, "episode": 0, "success": verdict}
    if verdict == "nothing":
        del line["success"]
    (tmp_path / results.NAME).write_text(json.dumps(line) + "\n", "utf-8")
    with pytest.raises(results.RowError, match="line 1 is not a row"):
        results.rows(tmp_path)


def test_a_row_whose_verdict_robolab_left_out_is_a_failure(tmp_path: Path) -> None:
    """RoboLab writes `null` for an episode it took for a fault of its physics, and its reports
    count it as failed. The good rows beside it are read as ever."""
    good = {"env_name": "AEnv", "run": 0, "episode": 0, "success": True, "episode_step": 120}
    none = {"env_name": "AEnv", "run": 1, "episode": 1, "success": None, "episode_step": None}
    lines = [json.dumps(row) for row in (good, none)]
    (tmp_path / results.NAME).write_text("\n".join(lines) + "\n", "utf-8")
    assert [(r.run, r.success, r.decided, r.steps, r.text) for r in results.rows(tmp_path)] == [
        (0, True, True, 120, lines[0]),
        (1, False, False, 0, lines[1]),
    ]


# ── the two times ─────────────────────────────────────────────────────────────────────────────


def log_row(kind: str, wall: float, stood: float, took: float = 0.0, **more: Any) -> dict[str, Any]:
    return {
        "wall": wall,
        "episode": 1,
        "run": 0,
        "kind": kind,
        "stood_s": stood,
        "seated_s": stood,
        "took_s": took,
        "who": "roboglot",
        **more,
    }


def test_a_decision_is_the_time_the_robot_waited_less_the_simulators_own() -> None:
    log = [
        {"kind": "begin", "episode": 1, "wall": 0.0},
        # the first counts from the hello, 9 s after the episode began
        log_row("observe", 20.0, 20.0, 1.5),
        log_row("act", 25.0, 25.0, 2.0, seated_s=16.0),
        log_row("act", 27.1, 0.1, 2.0),  # the same move's second part
        log_row("observe", 31.0, 2.0, 0.5),
        log_row("observe", 32.0, 3.0, 0.5),
        log_row("act", 35.0, 6.0, 1.0),
        log_row("act", 44.0, 8.0, 1.0),  # a limit was waited out in this one
        log_row("act", 48.0, 3.0, 1.0),
        log_row("act", 49.3, 0.3, 1.0),  # and in this one, however short it was
        log_row("end", 60.0, 11.0, who=far.WHO),
        log_row("act", 70.0, 9.0, episode=2),
    ]
    found = timing.decisions(log, 1, [(38.0, 41.0), (49.1, 49.2)])
    assert found.first == pytest.approx(14.5)
    assert found.later == pytest.approx([5.0, 3.0])
    assert found.left_out == 2


def test_the_half_second_that_the_arm_is_held_still_is_no_decision() -> None:
    """Our own code asks for it as it connects, before the LLM has seen anything. It would else be a
    first decision of no time at all in every episode, and the LLM's own first one a later one."""
    log = [
        {"kind": "begin", "episode": 1, "wall": 0.0},
        log_row("observe", 9.2, 9.2, 2.0),  # nobody looks before it, and it would not count
        log_row("act", 9.5, 9.5, 1.0, seated_s=0.1, why="settling"),
        log_row("observe", 14.0, 3.5, 0.5),
        log_row("act", 26.5, 16.0, 2.0, seated_s=17.1),
        log_row("act", 40.0, 11.5, 1.0),
    ]
    found = timing.decisions(log, 1)
    assert found.first == pytest.approx(15.5)
    assert (found.later, found.left_out) == ([pytest.approx(11.5)], 0)


def test_a_first_decision_that_was_broken_off_is_not_timed_by_its_second_half() -> None:
    """The session sat down at 10 s and was lost at 40 with nothing moved. The process that went on
    sat down at 105 and moved at 115, and those 10 s are not what the decision took."""
    log = [
        {"kind": "begin", "episode": 1, "wall": 0.0},
        log_row("act", 115.0, 115.0, seated_s=10.0),
        log_row("act", 150.0, 30.0),
    ]
    found = timing.decisions(log, 1, [(40.0, 100.0)])
    assert (found.first, found.left_out) == (None, 1)
    assert found.later == pytest.approx([30.0])


def test_what_one_answer_asked_for_was_decided_once() -> None:
    """A loaded computer took over half a second to hand the next call or the next step on. With the
    times of its answers that is told from an LLM that thought again."""
    log = [
        {"kind": "begin", "episode": 1, "wall": 0.0},
        log_row("act", 20.0, 9.0, 2.0),
        log_row("act", 22.9, 0.9, 1.0),  # the second step of a chain
        log_row("observe", 24.5, 0.6, 0.5),
        log_row("act", 25.9, 1.9, 1.0),  # and a call after it, in the same answer
        log_row("act", 40.0, 13.1, 1.0),
        log_row("act", 43.0, 2.0, 1.0),  # a limit was waited out in this one, whatever asked for it
    ]
    assert timing.decisions(log, 1).later == pytest.approx([0.9, 1.4, 13.1, 2.0])
    acted = [(0.0, 27.0), (27.0, 44.0)]
    assert timing.decisions(log, 1, acted=acted).later == pytest.approx([13.1])
    found = timing.decisions(log, 1, [(41.5, 42.5)], acted)
    assert (found.first, found.later, found.left_out) == (9.0, [pytest.approx(13.1)], 1)


def test_a_line_of_the_log_that_is_not_whole_is_passed_over(tmp_path: Path) -> None:
    """`timing` and `pack` read it after the last episode. One line that a disk had spoiled ended
    both in a traceback that named neither the file nor the line."""
    rows = [log_row("act", 20.0, 9.0), log_row("act", 40.0, 13.0)]
    one, two = (json.dumps(row).encode() for row in rows)
    path = tmp_path / "farend-1.jsonl"
    path.write_bytes(b"\n".join([one, one[:40], b"\0" * 64, b"", two, two[:40]]))
    assert far.read_log(path) == rows


def test_a_wait_of_the_same_tick_as_a_move_is_in_the_next_decision() -> None:
    """Windows' clock stood still for 16 ms under Python 3.12, so a quick move and the wait after it
    were written with one time, and the wait's was rounded."""
    log = [
        {"kind": "begin", "episode": 1, "wall": 0.0},
        log_row("act", 35.0004, 9.0, seated_s=9.0),
        log_row("act", 36.0, 0.9),
        log_row("act", 40.0, 3.0),
    ]
    found = timing.decisions(log, 1, [(round(35.0004, 3), 35.4)])
    assert (found.first, found.later, found.left_out) == (9.0, [3.0], 1)


def test_the_form_is_told_the_percentiles_of_the_episodes_means(
    sims: Callable[..., Sim],
) -> None:
    sim = sims(episodes=3, plans=[[None, "act", "win"]])
    assert sim.fly() == DONE
    rows = []
    for run, (first, later) in enumerate([(10.0, 2.0), (20.0, 4.0), (60.0, 12.0)]):
        about = {"episode": run + 1, "run": run}
        rows += [log_row("act", 100.0, first, **about), log_row("act", 120.0, later, **about)]
    path = sim.experiment.root / "slots" / "0" / "A" / "farend-1.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
    said = timing.measure(sim.experiment)
    assert said["latency"] == {"p50_s": 12.0, "p90_s": pytest.approx(31.2), "episodes": 3}
    assert said["replanning"] == {"p50_s": 4.0, "p90_s": pytest.approx(10.4), "episodes": 3}
    assert said["decisions"] == 6
    assert timing.answer(said["latency"]) == "P50 12.00 s, P90 31.20 s"
    assert any("6 decisions in 3 episodes" in line for line in timing.table(said))


# ── what a run's status tells ─────────────────────────────────────────────────────────────────


def test_status_says_what_is_done_and_what_it_took(sims: Callable[..., Sim]) -> None:
    sim = sims(
        tasks=["A", "B"],
        plans=[
            [
                None,
                ({"seven_day": 0.20}, False),
                "act",
                "less",
                ({"seven_day": 0.22}, False),
                "win",
            ],
            [None, ({"seven_day": 0.22}, False), "act", "full", ({"seven_day": 0.26}, False)],
        ],
    )
    before = "\n".join(statuses.table(statuses.survey(sim.experiment)))
    assert "none has been started" in before
    assert "0 of 4 done, 0 in the air, 4 left" in before
    assert sim.fly(max_sessions=2) == STOPPED
    said = statuses.survey(sim.experiment)
    assert said["episodes"] == {
        "asked": 4,
        "done": 2,
        "in_the_air": 0,
        "left": 2,
        "successes": 1,
        "rate": 0.5,
        "wilson_95": pytest.approx(figures.wilson(1, 2)),
    }
    assert said["ended"] == {"episode_over": 1, "pilot_done": 1}
    limit = said["limits"]["seven_day"]
    assert (limit["first"], limit["used"]) == (0.20, 0.26)
    assert limit["each"] == pytest.approx(0.03)
    assert said["hours_left"] is not None
    text = "\n".join(statuses.table(said))
    assert "1 of 2, 50.0% (Wilson 95%: 9.5% to 90.5%)" in text
    assert "3.00 points an episode" in text
    assert said["context"] == {
        "sessions": 2,
        "largest": 1210,
        "compacted": {"A run 1": 1},
        "pictures": 0.5,
        "most_picture_bytes": 31_250_000,
        "cut": {"A run 0": 1},
    }
    assert "1 of 2 sessions summed up by Claude Code on its way: A run 1 (1x)" in text
    assert "pictures     0.5 an episode, 31.2 MB at the most, and 1 of 2 sessions went on" in text
    assert "with less to read, as where Claude Code takes the oldest pictures out: A run 0" in text
    assert "--max-sessions 2 have been started" in text
    assert "1 task has not begun" in text
    # what happened to a thousand episodes is counted, and only a few of them are named
    many = {f"A run {n}": 1 + (n == 900) for n in range(1000)}
    said["sent_on"] = said["context"]["compacted"] = said["context"]["cut"] = many
    said["no_verdict"] = list(many)
    lines = statuses.table(said)
    assert max(map(len, lines)) < 300
    first = "A run 900 (2x), A run 0 (1x), A run 1 (1x), A run 2 (1x), A run 3 (1x), 995 more"
    assert sum(line.endswith(first) for line in lines) == 3
    assert f"counts them: {', '.join(list(many)[:5])}, 995 more" in "\n".join(lines)


def test_status_tells_the_success_of_a_draw_and_of_each_group(
    sims: Callable[..., Sim], capsys: pytest.CaptureFixture[str]
) -> None:
    named = [f"Task{n}" for n in range(9)]
    drawn = experiments.draw(named, 7, 4, skip=2)
    sim = sims(
        tasks=drawn,
        episodes=1,
        draw={"seed": 7, "skip": 2, "of": 9},
        plans=[[None, "win"], [None, "act"], [None, "win"]],
    )
    assert sim.fly(max_sessions=3) == STOPPED
    groups = statuses.survey(sim.experiment, "7:2,1,1")["groups"]
    assert [(g["done"], g["successes"], g["rate"]) for g in groups.values()] == [
        (2, 1, 0.5),
        (1, 1, 1.0),
        (0, 0, None),
    ]
    assert cli.main(["status", str(sim.experiment.root), "--groups", "7:2,1,1"]) == DONE
    said = capsys.readouterr().out
    assert "tasks        4 of the 9 named, drawn by the seed 7 after its first 2\n" in said
    assert "successes    2 of 3, 66.7% (Wilson" in said
    assert "group        tasks 1 to 2: 1 of 2, 50.0% (Wilson 95%: 9.5% to 90.5%)\n" in said
    assert "group        tasks 4 to 4: none is done\n" in said
    assert cli.main(["status", str(sim.experiment.root), "--groups", "7:3"]) == REFUSED
    assert "have 3 tasks, and this experiment has 4" in capsys.readouterr().err


def in_short(sim: Sim, flying: bool = True) -> str:
    """The first line of `status`, as it is while a runner has the folder, or while none does."""
    with contextlib.ExitStack() as held:
        if flying:
            held.enter_context(sim.experiment.held())
        line = statuses.table(statuses.survey(sim.experiment))[0]
    assert line.startswith("in short     ")
    return line.removeprefix("in short     ")


@pytest.fixture
def looks(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """That line at every moment a runner sleeps, as from a second terminal."""
    seen: list[str] = []
    fly = Sim.fly

    def flies(sim: Sim, **options: Any) -> int:
        def sleep(seconds: float) -> None:
            seen.append(in_short(sim))
            clock.sleep(seconds)

        with monkeypatch.context() as patch:
            patch.setattr(time, "sleep", sleep)
            return fly(sim, **options)

    monkeypatch.setattr(Sim, "fly", flies)
    return seen


def test_the_first_line_of_status_says_whether_all_is_well(
    sims: Callable[..., Sim], clock: Clock, looks: list[str]
) -> None:
    again = "start the same command again"
    sim = sims(episodes=4, plans=[[None, "act", "win"], [None, "outage", "win"], [None, "win"]])
    assert in_short(sim, flying=False) == "nothing has been flown yet"
    assert sim.fly(max_sessions=3) == STOPPED
    assert looks[0] == "all is well: 0 of 4 episodes are done (0%)"
    waits = [look for look in looks if look.startswith("it waits, and goes on by itself: ")]
    assert len(waits) >= 25, "the outage is waited for half a minute"
    assert "Overloaded. 1 of 4 episodes are done (25%), and the rest takes about " in waits[0]
    assert re.fullmatch(
        r"all is well: 2 of 4 episodes are done \(50%\), and the rest takes about \d min, until "
        r"2027-01-15 08:0\d UTC if no usage limit stops it before",
        looks[-1],
    )
    ends = "it has stopped: --max-sessions 3 have been started. To go on, "
    assert in_short(sim, flying=False).startswith(f"{ends}{again}. 3 of 4 episodes are done (75%)")

    sim.crash_at = sim.instants + 25
    with pytest.raises(Crash):
        sim.fly()
    assert sim.flight(3).state == FLYING
    died = "it has stopped, since the runner or its computer died: "
    assert in_short(sim, flying=False).startswith(f"{died}{again}. 3 of 4 episodes are done (75%)")
    clock.sleep(2.9 * 3600)
    assert in_short(sim).startswith("all is well: 3 of 4 ")
    clock.sleep(0.2 * 3600)
    hangs = "something is wrong: the runner has written nothing for 3.1 h. Stop it, and then "
    assert in_short(sim).startswith(f"{hangs}{again}. 3 of 4 episodes are done (75%)")
    assert sim.fly() == LOST
    assert in_short(sim, flying=False) == "all 4 episodes are flown. Next are `timing` and `pack`"


def test_the_first_line_of_status_says_what_is_wrong(
    sims: Callable[..., Sim], looks: list[str]
) -> None:
    lost = [None, "act", "error"]
    sim = sims(tasks=["A", "B"], episodes=3, plans=[lost, lost, [None, "act", "win"]])
    assert sim.fly() == WRONG
    before = list(itertools.takewhile(lambda look: look.startswith("all is well: "), looks))
    apart = (
        "something is wrong with 1 task, set aside for the reason below, and the others are flown. "
        "Put that right, and once this has ended start the same command again. "
    )
    assert before and all(look.startswith(apart) for look in looks[len(before) :])
    assert "4 of 6 episodes are done (66%)" in looks[-1]
    ends = in_short(sim, flying=False)
    assert ends.startswith("something is wrong, and it has stopped: A was set aside: 2 in a row")
    assert "Put that right, and then start the same command again. 5 of 6 episodes are" in ends


def test_the_time_that_is_left_is_told_from_the_first_episodes_on(
    sims: Callable[..., Sim], clock: Clock
) -> None:
    """Eight slots, whose episodes take 5 to 15 minutes. Their runner dies after an hour, and the
    next one closes in its first second what was in the air. What is told is held against the time
    it takes then. By the episodes closed alone it was four times too long at first, and nothing at
    all after such a start."""
    draw = random.Random(20261222)
    sim = sims(tasks=[f"T{n}" for n in range(12)], episodes=10)
    ledger = Ledger(sim.experiment.ledger)
    left, began, runners = list(sim.experiment.keys), time.time(), 0
    air: list[tuple[float, tuple[str, int]]] = []
    told: list[tuple[float, float]] = []

    def lands(key: tuple[str, int], how: str) -> None:
        task, run = key
        ledger.say("ended", task=task, run=run, how=how, why="", played=1, told={})
        ledger.say("closed", task=task, run=run, success=True, steps=1, row="")

    try:
        while left or air:
            closed = len(sim.experiment.keys) - len(left) - len(air) + bool(air)
            asks = closed < 12 or closed % 8 == 0
            if runners < 1 + (time.time() > began + 3600):
                runners, asks = runners + 1, runners > 0
                ledger.say("runner", pid=runners, slots=8, max_sessions=999)
                for _, key in air:
                    lands(key, "runner_died")
                air = []
            else:
                ends, key = heapq.heappop(air)
                clock.sleep(ends - time.time())
                lands(key, "episode_over")
            if asks:
                told.append((time.time(), statuses.survey(sim.experiment)["hours_left"] * 3600))
            while left and len(air) < 8:
                key = left.pop(0)
                ledger.say("begin", task=key[0], run=key[1], session="s")
                heapq.heappush(air, (time.time() + draw.uniform(300, 900), key))
    finally:
        ledger.close()
    minutes = [((time.time() - at) / 60, said / 60) for at, said in told]
    assert len(minutes) > 20 and minutes[0][0] > 140
    assert all(abs(said - took) < max(took / 4, 15) for took, said in minutes), minutes


def test_a_window_that_began_anew_does_not_take_away_what_was_used() -> None:
    def flight(began: float, first: tuple[float, float], last: tuple[float, float]) -> Flight:
        def said(share: float, resets: float) -> dict[str, Any]:
            return {"windows": {"five_hour": {"used": share, "resets": resets, "status": ""}}}

        told = {"limits": {"first": said(*first), "last": said(*last)}}
        return Flight("A", 0, began=began, ended=began + 1, told=told)

    five = 5 * 3600.0
    found = statuses.limits(
        [
            flight(10, (0.5, five), (0.7, five)),
            flight(20, (0.7, five), (0.1, 2 * five)),
            flight(30, (0.1, 2 * five), (0.4, 2 * five)),
        ]
    )["five_hour"]
    assert found["rose"] == pytest.approx(0.2 + 0.3)
    assert found["used"] == 0.4


def test_the_share_used_is_the_one_that_was_said_last() -> None:
    """Two slots: the flight that ended last had heard its number before the other one began."""

    def flight(began: float, ended: float, share: float) -> Flight:
        said = {"at": began, "windows": {"seven_day": {"used": share, "resets": 1e6}}}
        return Flight("A", 0, began=began, ended=ended, told={"limits": {"last": said}})

    assert statuses.limits([flight(10, 90, 0.2), flight(50, 60, 0.4)])["seven_day"]["used"] == 0.4


# ── everything outside the runner, in memory and in step ──────────────────────────────────────


class Crash(BaseException):
    """The runner dies at this instant."""


class Clock:
    """Time in a `Sim`: it passes where the runner sleeps and nowhere else, so what a test finds
    does not depend on how busy its computer is."""

    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now - 1_799_000_000.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class SimEngine:
    """An engine and its far end. It moves by one step each time the runner asks its status."""

    port = 1
    command = ("sim",)

    def __init__(self, sim: Sim, *, task: str, folder: Path, start: int) -> None:
        self.sim = sim
        self.task = task
        self.start_number = start
        self.output = folder / "output"
        self.running = False
        self.flying: int | None = None
        self.phase, self.episode, self.run = "idle", 0, -1
        self.steps, self.success, self.ended, self.written = 0, False, False, True
        self.unasked = 0
        self.pilot = False
        self.moves = self.in_the_air = 0
        self.holds_until = 0.0

    # what the runner asks of an engine

    def free(self) -> bool:
        self.sim.instant()
        if self.sim.old is None:
            return True
        self.sim.old.finish()
        self.sim.old = None
        return False

    def start(self) -> None:
        self.sim.instant()
        self.output.mkdir(parents=True, exist_ok=True)
        self.running = True
        self.sim.engine = self
        self.sim.instant()

    def wait_ready(self, given_up: Callable[[], bool], poll_s: float) -> SimEngine:
        self.sim.instant()
        if self.sim.fault("never ready"):
            raise engine.EngineFailed("it was not ready")
        return self

    def __enter__(self) -> SimEngine:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    @property
    def welcome(self) -> dict[str, Any]:
        return {
            "engine": "robolab",
            "versions": self.sim.versions,
            "action_space": "joint",
            "cameras": [],
            "step_s": 1 / 15,
        }

    def check(self) -> None:
        if self.sim.fault(
            "dies with nobody there", self.flying is None and bool(self.sim.sessions)
        ):
            self.running = False
        if not self.running:
            raise engine.EngineFailed("it ended with exit code 9")

    def blind(self) -> bool:
        return False

    def fly(self, episode: int) -> None:
        self.sim.instant()
        self.flying = episode

    def land(self) -> None:
        self.sim.instant()
        self.flying = None

    def leave(self) -> None:
        self.stop()

    def stop(self) -> int | None:
        if not self.sim.dead:
            self.running = False
        return 0

    # and what the far end answers

    def status(self) -> Status:
        self.sim.instant()
        if self.running and self.sim.quiet():
            session = self.sim.session
            if session is not None and session.running:
                if session.plan[:1] in (["act"], ["win"]):
                    session.feed(session.events.thinking())  # its move is not answered either
                else:
                    session.step()
            raise far.Gone("timed out")
        if self.running:
            self.advance()
        if not self.running:
            raise far.Gone("it has gone")
        return Status(
            phase=self.phase,
            episode=self.episode,
            run=self.run,
            instruction="Do it.",
            time_limit_s=self.sim.steps / 15,
            t=self.steps / 15,
            steps=self.steps,
            pilot=self.pilot,
            waiting=self.phase == "running" and not (self.ended or self.in_the_air or self.moves),
            ended_by_pilot=self.ended,
            unasked=self.unasked,
        )

    def sits(self, there: bool) -> None:
        """Whether a session's server is at the robot. The first one of an episode has the arm held
        still before anything else."""
        self.pilot = there
        if there and not self.steps:
            self.steps = self.unasked = self.sim.held

    def advance(self) -> None:
        session = self.sim.session
        if session is not None and session.running:
            session.step()
        if self.moves:
            self.moves -= 1
            self.steps += not self.moves
        elif self.in_the_air or time.time() < self.holds_until:
            if self.in_the_air == 1:
                self.steps = self.sim.steps  # the move played on to the time limit
            elif self.sim.tells:
                self.sim.tells -= 1
                self.steps += 1
            self.in_the_air = max(0, self.in_the_air - 1)
        elif self.phase == "running":
            if self.sim.fault("dies in the air", self.steps > 0):
                self.running = False
                self.pilot = False
            elif self.ended or self.success or self.steps >= self.sim.steps:
                self.phase = "over"
                if self.sim.leaves and self.run == self.sim.experiment.episodes - 1:
                    self.settle()
                    self.running = False
        elif not self.written:
            self.settle()
        else:
            self.begin()

    def settle(self) -> None:
        # `steps` is 0 in a run that is begun again, since the runner ends that one at once
        if not self.sim.fault("writes no row", self.steps > 0):
            self.write()
        self.written = True

    def begin(self) -> None:
        have = {row.run for row in results.rows(self.output)}
        left = [n for n in range(self.sim.experiment.episodes) if n not in have and n > self.run]
        if not left:
            self.phase = "closing"
            return
        self.phase, self.run = "running", left[0]
        self.episode += 1
        self.steps, self.success, self.ended, self.written = 0, False, False, False
        self.unasked = 0

    def write(self) -> None:
        name = f"{self.task}Env"
        (self.output / name).mkdir(exist_ok=True)
        row = {
            "env_name": name,
            "run": self.run,
            "episode": self.run,
            "success": self.success,
            "episode_step": self.sim.steps if self.ended else self.steps,
        }
        if self.sim.fault("gives no verdict"):
            row["success"] = row["episode_step"] = None
        with open(self.output / results.NAME, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")

    def finish(self) -> None:
        """What the keeper of an engine does whose runner died with a pilot in the air: it waits
        for that episode's row, and for no other's."""
        if self.episode == self.flying and not self.written:
            self.ended = self.ended or self.phase == "running"
            self.write()
        self.running = False


class SimSession:
    """A session whose steps are words: `act`, `win`, `think`, `full`, which has its context
    summed up, `less`, which has something taken out of it, `talk` and `silent` for ever, `stop`,
    which ends its turn with the episode running, `refuse`, which ends it so that it may not go on,
    `limit`, `outage`, `error`, `odd error`, which names no cause, `crash`, `slow N`, which is an
    `act` that takes N looks, `mute N`, which is one that nothing is said in, `cut N`, which is an
    outage with a move in the air for N more looks that ends the episode, `hang N`, which is a
    request of our own loop's that brings nothing for N looks and is then sent again, `busy N` and
    `unpaid N`, which are one that the service turns down for N looks and that goes out again every
    minute, and a stop by itself after the last. `heard` ends its turn as our own loop does where a
    tool has said that the episode is over, and `give up` says an outage's last words with its
    process still there.

    Where it is sent on, its process waits once a turn has ended. After `leave` it does not, and
    before `deaf` it goes as it is told more. `down` has the turn that begins there open without the
    robot's server."""

    def __init__(
        self,
        sim: Sim,
        *,
        air: pilot.Air,
        record: Record,
        session: str,
        instruction: str,
        address: str,
        folder: Path,
    ) -> None:
        self.sim = sim
        self.id = session
        self.instruction = instruction
        self.told: list[str] = []
        self.sent_on = bool(sim.experiment.frozen["session"]["send_on"])
        self.idle = False
        self.air = air
        self.address = address
        self.record = record
        self.events = Events(session, LLM)
        self.expected = Expected(
            tools=tuple(f"mcp__robot__{name}" for name in pilot.OFFERED),
            server="robot",
            llm=LLM,
            claude_code=VERSION,
            session=session,
        )
        self.opens, *plan = sim.plans.pop(0) if len(sim.plans) > 1 else sim.plans[0]
        self.plan = list(plan)
        self.opening: dict[str, Any] | None = None
        """An opening event that is still to come, while its server sits at the robot already."""
        self.mute = False
        self.hung = 0
        self.asks_at = 0.0
        """When the service is asked again that turns it down."""
        self.running = False
        self.code: int | None = None
        self.starts: list[bool] = []
        self.served: list[bool] = []
        """What each of its processes was told: whether the service has answered in this run."""
        air.robot_json.write_text("{}", "utf-8")
        sim.sessions.append(self)

    def feed(self, event: dict[str, Any]) -> None:
        self.record.feed(json.dumps(event).encode() + b"\n")

    @property
    def runs(self) -> bool:
        engine = self.sim.engine
        if self.running and engine is not None and not engine.running:
            self.step()  # an engine that is asked moves its session, and this one is gone
        return self.running

    @property
    def waits(self) -> bool:
        return self.idle and self.runs

    def start(self, *, resume: bool = False, words: str = "", served: bool = False) -> None:
        self.sim.instant()
        self.starts.append(resume)
        self.served.append(served)
        self.running, self.code, self.idle = True, None, False
        self.sim.session = self
        words = words or (pilot.RESUME_PROMPT if resume else self.instruction)
        self.record.begin_process(session=self.id, resume=resume, said=words)
        self.begin(words)
        self.sim.instant()

    def say(self, words: str) -> None:
        assert self.waits
        self.sim.instant()
        self.idle = False
        if self.plan[:1] == ["deaf"]:
            self.plan.pop(0)
            self.go(0)
            return
        self.begin(words)
        self.sim.instant()

    def begin(self, words: str) -> None:
        """A turn, as the stand-in's begins."""
        self.told.append(words)
        down = self.plan[:1] == ["down"]
        if down:
            self.plan.pop(0)
        if self.opens is LATE or self.opens is QUICK:
            assert self.sim.engine is not None
            self.sim.engine.sits(self.opens is LATE)
            self.opening = self.opens
            return
        self.feed(self.events.init(**(DOWN if down else self.opens or {})))

    def finish(self) -> None:
        assert self.waits
        self.go(self.code)

    def go(self, code: int | None) -> None:
        self.running, self.idle, self.code = False, False, code
        if self.sim.engine is not None:
            self.sim.engine.pilot = False

    def step(self) -> None:
        engine = self.sim.engine
        assert engine is not None
        if self.idle:
            return
        if engine.moves:  # its tool has not answered yet, and Claude Code may say that it waits
            if not self.mute:
                self.feed(self.events.thinking())
            return
        if self.opening is not None:
            opening, self.opening = self.opening, None
            self.feed(self.events.init(**opening))
            if opening is QUICK:
                self.end("stop")
            return
        engine.sits(not self.opens)
        what = self.plan.pop(0) if self.plan else "stop"
        if what in ("act", "win"):
            self.feed(self.events.calls("robot_run_verb", {"verb": what}))
            if engine.phase == "running" and not engine.ended:
                engine.steps += 1
                engine.success = what == "win"
                self.sim.moved.setdefault((engine.task, engine.run), []).append(self.id)
        elif what in ("think", "talk"):
            self.plan[:0] = ["talk"] if what == "talk" else []
            self.feed(self.events.thinking())
        elif what == "full":
            self.feed(self.events.compacted())
        elif what == "less":  # one large picture more, and the oldest are taken out for it
            look = self.events.calls("robot_observe", {})
            look["message"]["usage"]["cache_read_input_tokens"] = 500
            self.feed(look)
            large = {"sha256": "", "bytes": 31_250_000, "width": 1280, "height": 720}
            self.feed(self.events.answered(look, [{"type": "text", "text": "", "source": large}]))
        elif what == "silent":
            self.plan.insert(0, "silent")
        elif isinstance(what, tuple):
            shares, overage = what
            self.feed(self.events.limits(shares, overage=overage))
        elif what.startswith(("slow ", "mute ")):
            self.feed(self.events.calls("robot_run_verb", {"verb": "act"}))
            how, _, looks = what.partition(" ")
            engine.moves, self.mute = int(looks), how == "mute"
        elif what.startswith("llm "):
            self.events.llm = what.removeprefix("llm ")
        elif what.startswith("hang "):
            self.hung += 1
            if self.hung < int(what.removeprefix("hang ")):
                self.plan.insert(0, what)
            else:
                self.feed({**self.events.retry(0.0), "failed_after_ms": 1000 * self.hung})
                self.hung = 0
        elif what.startswith(("busy ", "unpaid ")):
            how, _, looks = what.partition(" ")
            if time.time() >= self.asks_at:
                self.asks_at = time.time() + 60.0
                self.feed({**self.events.retry(60.0), **TURNED_DOWN[how]})
            if int(looks) > 1:
                self.plan.insert(0, f"{how} {int(looks) - 1}")
        elif what.startswith("cut "):
            engine.in_the_air = int(what.removeprefix("cut "))
            self.end("outage")
        elif what == "give up":
            self.feed(self.events.failed("overloaded", "HTTP 529: it is full"))
            self.feed(self.events.broke(529, "HTTP 529: it is full"))
        else:
            self.end(what)

    def end(self, what: str) -> None:
        self.code = 0 if what in ("stop", "leave", "refuse", "heard") else 1
        self.idle = self.sent_on and what not in ("leave", "crash")
        if not self.idle:
            self.go(self.code)
        if what in ("stop", "leave"):
            self.feed(self.events.result("Done."))
        elif what == "heard":
            self.feed(self.events.result("It is over.", terminal_reason=stream.HEARD_OVER))
        elif what == "refuse":
            self.feed(self.events.result("I can't.", is_error=True, stop_reason="refusal"))
        elif what == "limit":
            self.feed(self.events.limits({"five_hour": 1.0}, status="rejected", resets=1.0))
            self.feed(self.events.failed("rate_limit", "You've hit your session limit"))
            self.feed(self.events.broke(429, "You've hit your session limit"))
        elif what == "outage":
            self.feed(self.events.failed("overloaded", "API Error: 529 Overloaded"))
            self.feed(self.events.broke(529, "API Error: 529 Overloaded"))
        elif what == "error":
            self.feed(self.events.failed("invalid_request", "API Error: 400 too long"))
            self.feed(self.events.broke(400, "API Error: 400 too long"))
        elif what == "odd error":
            self.feed(self.events.failed("unknown", f"API Error: {TOKEN} is not what it seems"))
            self.feed(self.events.broke(None, f"API Error: {TOKEN} is not what it seems"))
        elif what == "signed out":
            self.feed(self.events.failed("authentication_failed", "Please run /login"))
            self.feed(self.events.broke(401, "Please run /login"))
        else:
            assert what == "crash", what

    def stop(self, *, ask_s: float = 0.0) -> None:
        self.running = self.idle = False
        if self.sim.engine is not None and not self.sim.dead:
            self.sim.engine.pilot = False

    def ending(self) -> stream.Ending:
        return ending_of(self.record, self.code, "")


TURNED_DOWN = {
    "busy": {"error": "overloaded", "error_status": 529, "words": "HTTP 529: it is full"},
    "unpaid": {"error": "billing_error", "error_status": 402, "words": "HTTP 402: no money"},
}
"""What our own loop says of a request that it sends again."""


class Sim:
    """An experiment's folder and the world around its runner.

    Each session flies by the next of `plans`, and the last one again after that: what its opening
    event says that it should not, or None, and then its steps. `faults` are what the engine does
    wrong, each once, and one that `leaves` is gone with its task's last row before anyone looks
    again. It holds still for `hold_s` after an `end`, and tells of the first `tells` steps of that.
    It has played `held` steps that no LLM asked for once a session's server has sat down.
    From the look `quiet_from` on it answers nothing for `quiet_for` looks, each a minute long.
    `crash_at` is the instant the runner dies at:
    before a line of the ledger, in the middle of it, after it, and at everything it asks of an
    engine or a session."""

    def __init__(
        self,
        root: Path,
        *,
        plans: list[list[Any]] | None = None,
        faults: tuple[str, ...] = (),
        steps: int = 4,
        crash_at: int = 0,
        lingers: bool = True,
        leaves: bool = False,
        hold_s: float = 0.0,
        tells: int = 0,
        held: int = 0,
        quiet_from: int = 0,
        quiet_for: int = 0,
        **settings: Any,
    ) -> None:
        self.experiment = Experiment.freeze(root, frozen(**settings))
        self.plans = plans or [[None, "act", "win"], [None, "act"]]
        self.faults = list(faults)
        self.steps = steps
        self.crash_at = crash_at
        self.lingers = lingers
        self.leaves = leaves
        self.hold_s = hold_s
        self.tells = tells
        self.held = held
        self.quiet_from, self.quiet_for = quiet_from, quiet_for
        self.looks = 0
        self.versions = {"isaac": "1"}
        self.secrets: list[str] = []
        self.instants = 0
        self.dead = False
        self.engine: SimEngine | None = None
        self.old: SimEngine | None = None
        self.session: SimSession | None = None
        self.sessions: list[SimSession] = []
        self.engines: list[SimEngine] = []
        self.moved: dict[tuple[str, int], list[str]] = {}
        self.said: list[str] = []
        self.ends: list[int] = []
        self.runner: Runner | None = None
        self.code: int | None = None

    def fault(self, name: str, when: bool = True) -> bool:
        if when and name in self.faults:
            self.faults.remove(name)
            return True
        return False

    def instant(self) -> None:
        if not self.dead:
            self.instants += 1
            if self.instants != self.crash_at:
                return
            self.dead = True
            if self.session is not None:
                self.session.running = False
            if self.engine is not None and self.engine.running:
                if self.lingers and self.engine.flying is not None:
                    self.old = self.engine
                else:
                    self.engine.running = False
        raise Crash

    def quiet(self) -> bool:
        """Whether the far end answers nothing at this look, though its engine lives."""
        self.looks += 1
        if not self.quiet_from <= self.looks < self.quiet_from + self.quiet_for:
            return False
        time.sleep(60.0)
        return True

    def say_end(self, port: int, episode: int, why: str) -> bool:
        self.instant()
        if self.quiet():
            raise far.Gone("timed out")
        engine = self.engine
        assert engine is not None
        self.ends.append(engine.run)
        if engine.episode != episode or engine.phase != "running":
            return False
        engine.ended = True
        engine.holds_until = time.time() + self.hold_s
        return True

    def new_engine(self, **given: Any) -> SimEngine:
        self.engines.append(SimEngine(self, **given))
        return self.engines[-1]

    def fly(self, *, max_sessions: int = 99, **options: Any) -> int:
        """One start of the runner, from the disk alone."""
        self.dead, self.engine, self.session = False, None, None
        ledger = Ledger(self.experiment.ledger)
        whole = ledger._write

        def write(data: bytes) -> None:
            self.instant()
            try:
                self.instant()
            except Crash:
                whole(data[: len(data) // 2])
                raise
            whole(data)
            self.instant()

        ledger._write = write  # type: ignore[method-assign]
        settings = {"poll_s": 1.0, "backoff_s": (30.0,), **options}
        self.runner = made = Runner(
            self.experiment,
            ledger,
            Options(max_sessions=max_sessions, **settings),
            new_engine=self.new_engine,  # type: ignore[arg-type]
            new_session=lambda **given: SimSession(self, **given),
            secrets=self.secrets,
            out=self.said.append,
        )
        try:
            made._begin()
            Slot(made, 0).run()
            self.code = made._end()
            return self.code
        finally:
            ledger.close()

    def flight(self, run: int, task: str = "A") -> Flight:
        return ledgers.fold(self.events()).get((task, run), Flight(task, run))

    def events(self, kind: str = "") -> list[dict[str, Any]]:
        return [e for e in ledgers.read(self.experiment.ledger) if kind in ("", e["event"])]

    def check(self) -> None:
        """The experiment is whole, no episode was moved in by two sessions, and the runner's exit
        said whether one was lost."""
        assert pack.check(self.experiment).faults == []
        flights = ledgers.fold(self.events())
        lost = [key for key in self.experiment.keys if flights[key].fault]
        assert self.code == (LOST if lost else DONE), lost
        for key in self.experiment.keys:
            flight = flights[key]
            assert flight.state == CLOSED
            flew = set(self.moved.get(key, ()))
            assert flew <= {flight.session}, f"{key} was flown by {flew}"
            # one that nobody moved in is one whose pilot chose not to, or never got to
            still = ("pilot_done", "session_failed", "runner_died", "engine_died")
            assert flew or flight.how in still, flight


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    made = Clock()
    for name in ("time", "monotonic", "sleep"):
        monkeypatch.setattr(time, name, getattr(made, name))
    return made


@pytest.fixture
def sims(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> Callable[..., Sim]:
    """Makes a `Sim` in a folder of its own, and has the runner say its `end` to the last one."""
    made: list[Sim] = []

    def make(**given: Any) -> Sim:
        made.append(Sim(tmp_path / f"sim-{len(made)}", **given))
        return made[-1]

    monkeypatch.setattr(runner, "say_end", lambda *said, **more: made[-1].say_end(*said, **more))
    monkeypatch.setattr(os, "fsync", lambda _fd: None)  # nothing here loses its power
    return make


def test_a_run_from_its_first_episode_to_its_last(sims: Callable[..., Sim]) -> None:
    sim = sims(tasks=["A", "B"])
    assert sim.fly() == DONE
    sim.check()
    assert [sim.flight(run, task).success for task in "AB" for run in (0, 1)] == [
        True,
        False,
        False,
        False,
    ]
    assert sim.flight(0).how == "episode_over"
    assert sim.flight(1).how == "pilot_done"
    # each session is for one episode, by its engine's own count
    assert [one.address for one in sim.sessions] == [f"127.0.0.1:1/{n}" for n in (1, 2, 1, 2)]
    # the pilot left an episode running, and only then is it ended for it
    assert sim.ends == [1, 0, 1]
    assert sim.flight(1).steps == sim.steps
    assert [e["event"] for e in sim.events()][:9] == [
        "experiment",
        "runner",
        "task",
        "engine",
        "engine_ready",
        "begin",
        "ended",
        "closed",
        "begin",
    ]
    assert sim.fly() == DONE  # and once more flies nothing
    assert len(sim.sessions) == 4


@pytest.mark.parametrize(
    ("lingers", "session"),
    [(True, frozen()["session"]), (False, frozen()["session"]), (True, SENT_ON)],
    ids=["as scored", "as scored, the computer dies", "sent on"],
)
def test_a_runner_that_dies_at_any_instant_flies_nothing_twice_and_drops_nothing(
    sims: Callable[..., Sim], lingers: bool, session: dict[str, Any]
) -> None:
    """Killed at every instant there is, once in each run: with an engine that writes its row
    after the runner's death, and with one that dies with the computer. The first of them also
    leaves at once after its last row. A session that could not act is among the sessions, one that
    goes on after an outage, and one whose pilot stops, which is sent on until its word stands
    where practice asks for that."""
    plans = [[DOWN], [None, "act", "outage", "win"], [None, "act"]]
    quick = {"backoff_s": (3.0,)}
    undisturbed = sims(plans=[*plans], leaves=lingers, session=session)
    assert undisturbed.fly(**quick) == DONE
    assert undisturbed.instants > 60
    for at in range(1, undisturbed.instants + 1):
        sim = sims(plans=[*plans], crash_at=at, lingers=lingers, leaves=lingers, session=session)
        with pytest.raises(Crash):
            sim.fly(**quick)
        assert sim.fly(**quick) in (DONE, LOST), (at, sim.said)
        sim.check()


def test_a_runner_that_dies_again_and_again(sims: Callable[..., Sim]) -> None:
    """Killed up to five times in one run, at instants a seed draws."""
    draw = random.Random(20261222)
    for _ in range(40):
        sim = sims(lingers=draw.random() < 0.5)
        for _ in range(draw.randint(2, 5)):
            sim.crash_at = sim.instants + draw.randint(1, 45)
            sim.lingers = draw.random() < 0.5
            try:
                done = sim.fly()
            except Crash:
                continue
            assert done in (DONE, LOST), sim.said
            break
        sim.crash_at = 0
        assert sim.fly() in (DONE, LOST), sim.said
        sim.check()


# ── how a flight ends, and what it counts as ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("plan", "how", "success", "ended_for_it"),
    [
        ([None, "act", "win"], "episode_over", True, False),
        ([None, "act"], "pilot_done", False, True),
        ([None], "pilot_done", False, True),
        ([None, "act", "win", "talk"], "episode_over", True, False),
        ([None, "act", "error"], "session_failed", False, True),
        ([None, "act", "crash", "act", "win"], "episode_over", True, False),
        ([None, "act", *["crash"] * 3, "win"], "session_failed", False, True),
        ([None, "act", "limit", "act", "win"], "episode_over", True, False),
        ([None, "act", "outage", "outage", "win"], "episode_over", True, False),
        ([None, "act", "talk"], "out_of_time", False, True),
        ([None, *["slow 60"] * 5, "win"], "episode_over", True, False),
        # what a request took that nobody answered is the service's time, and is waited out as such
        ([None, "act", *["hang 8"] * 5, "win"], "episode_over", True, False),
        ([None, "act", *["hang 8"] * 15, "win"], "outage", False, True),
        ([None, "act", "silent"], "outage", False, True),
    ],
)
def test_what_a_session_that_ends_so_means_for_its_episode(
    sims: Callable[..., Sim], plan: list[Any], how: str, success: bool, ended_for_it: bool
) -> None:
    sim = sims(episodes=1, plans=[plan], steps=30)
    quick = {"grace_s": 5.0, "session_s": 20.0, "silent_s": 10.0, "wait_s": 100.0}
    assert sim.fly(**quick) == {"session_failed": LOST, "outage": WRONG}.get(how, DONE)
    assert pack.check(sim.experiment).faults == []
    flight = sim.flight(0)
    assert (flight.how, flight.success) == (how, success)
    assert sim.ends == ([0] if ended_for_it else [])
    assert len(sim.sessions) == 1


def test_what_the_robot_plays_is_no_silence_of_its_pilots(sims: Callable[..., Sim]) -> None:
    """Claude Code may say nothing while the robot plays, and one call may be a chain of many
    moves. That was taken for a lost connection, and the session was ended with the arm in the
    middle of one."""
    sim = sims(episodes=1, plans=[[None, "mute 80", "win"]], steps=30)
    assert sim.fly(silent_s=10.0) == DONE
    flight = sim.flight(0)
    assert (flight.how, flight.success, flight.waits) == ("episode_over", True, [])


# ── a pilot that stops too early ──────────────────────────────────────────────────────────────


def told_on(left: float) -> str:
    """The one message there is, with so many seconds left."""
    return (
        f"The episode is still running, {left:.1f} s are left. Look and go on until a tool says "
        "that it is over."
    )


def test_a_pilot_that_stops_while_its_episode_runs_is_sent_on(sims: Callable[..., Sim]) -> None:
    """In the same session and the same process, by the same message each time, and what it came to
    is one account. The simulator plays 15 steps a second."""
    plan = [None, *["act"] * 15, "stop", "think", *["act"] * 15, "stop", "act", "win"]
    sim = sims(episodes=1, steps=60, plans=[plan], session=SENT_ON)
    assert sim.fly() == DONE
    sim.check()
    [session] = sim.sessions
    assert session.starts == [False]
    assert session.told == ["Do it.", told_on(3.0), told_on(2.0)]
    flight = sim.flight(0)
    assert (flight.how, flight.why, flight.success) == ("episode_over", "completed", True)
    assert (flight.steps, flight.told["sent_on"], flight.told["whole"]) == (32, 2, True)
    assert flight.told["turns"] == 32
    assert flight.told["tokens"]["input"] == 32 * 10, "each answer is in the account once"
    stream_file = sim.experiment.episode(("A", 0)) / "stream.jsonl"
    marks = [json.loads(line) for line in stream_file.read_text("utf-8").splitlines()]
    assert [m["said"] for m in marks if m["type"] == "runner" and "said" in m] == session.told
    text = "\n".join(statuses.table(statuses.survey(sim.experiment)))
    assert "sent on      2 times, where a pilot stopped while its episode ran: A run 0 (2x)" in text
    assert sum("stopped with" in line and "is sent on" in line for line in sim.said) == 2


@pytest.mark.parametrize(
    ("plan", "often", "how"),
    [
        (["act"], 3, "pilot_done"),
        ([], 3, "pilot_done"),
        (["stop", "stop", "act", "stop", "stop", "stop", "win"], 5, "episode_over"),
        (["act", "stop", "stop", "stop", "stop", "win"], 3, "pilot_done"),
        (["act", "stop", "win", "stop"], 1, "episode_over"),
    ],
)
def test_a_pilots_word_stands_once_it_was_sent_on_three_times_for_nothing(
    sims: Callable[..., Sim], plan: list[str], often: int, how: str
) -> None:
    """The count begins anew once the robot has moved, and an episode that is over needs no more."""
    sim = sims(episodes=1, steps=30, plans=[[None, *plan]], session=SENT_ON)
    assert sim.fly() == DONE
    flight = sim.flight(0)
    [session] = sim.sessions
    assert (flight.how, flight.told["sent_on"], len(session.told)) == (how, often, often + 1)
    if how == "pilot_done":
        assert flight.why == "completed, and told 3 times in a row to go on it moved nothing"


@pytest.mark.parametrize("session", [frozen()["session"], SENT_ON], ids=["as scored", "sent on"])
@pytest.mark.parametrize(
    ("what", "how", "told"),
    [
        ("refuse", "pilot_done", []),
        ("error", "session_failed", []),
        ("limit", "episode_over", [pilot.RESUME_PROMPT]),
        ("outage", "episode_over", [pilot.RESUME_PROMPT]),
        ("odd error", "episode_over", [pilot.RESUME_PROMPT]),
        ("crash", "episode_over", [pilot.RESUME_PROMPT]),
    ],
)
def test_nothing_but_a_pilot_that_stops_is_sent_on(
    sims: Callable[..., Sim], session: dict[str, Any], what: str, how: str, told: list[str]
) -> None:
    """What a limit, an outage or a crash broke off goes on in either, by Claude Code's words."""
    sim = sims(episodes=1, steps=30, plans=[[None, "act", what, "win"]], session=session)
    sim.fly()
    flight = sim.flight(0)
    [flown] = sim.sessions
    assert (flight.how, flown.told[1:], flight.told["sent_on"]) == (how, told, 0)
    if what == "refuse":
        assert flight.why == "the LLM declined to answer: I can't."


@pytest.mark.parametrize("session", [frozen()["session"], SENT_ON], ids=["as scored", "sent on"])
def test_that_an_episode_is_over_is_for_the_far_end_to_say(
    sims: Callable[..., Sim], session: dict[str, Any]
) -> None:
    """Our own loop ends once a tool says so. Where the far end says that the episode runs, the
    pilot has not stopped, and its session goes on: that would be an error of ours, and it is to
    cost no episode."""
    sim = sims(episodes=1, steps=30, plans=[[None, "act", "win", "heard"]], session=session)
    assert sim.fly() == DONE
    flight = sim.flight(0)
    assert (flight.how, flight.why, flight.success) == ("episode_over", stream.HEARD_OVER, True)
    assert (sim.sessions[0].told, flight.waits) == (["Do it."], [])
    plan = [None, "act", "heard", "act", "win", "heard"]
    sim = sims(episodes=1, steps=30, plans=[plan], session=session)
    assert sim.fly() == DONE
    sim.check()
    flight = sim.flight(0)
    assert (flight.how, flight.success, flight.steps, flight.tries) == ("episode_over", True, 3, 1)
    again = told_on(29 / 15) if session["send_on"] else pilot.RESUME_PROMPT
    assert sim.sessions[0].told == ["Do it.", again]
    whys = [wait["why"] for wait in flight.waits]
    assert len(whys) == (0 if session["send_on"] else 1)
    assert all(why.endswith("and the far end says that it runs") for why in whys)


def test_a_turn_is_held_to_what_the_far_end_says_after_its_end(
    sims: Callable[..., Sim], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last move came, was played and won right after the far end had said that the robot stands
    and waits. Our own loop ends its turn at once then, and by that older word its pilot would be
    told that the episode is still running."""
    plain = SimEngine.status

    def status(engine: SimEngine) -> Status:
        said = plain(engine)
        while engine.sim.sessions and engine.sim.sessions[-1].plan[:1] in (["win"], ["heard"]):
            engine.advance()
        return said

    monkeypatch.setattr(SimEngine, "status", status)
    sim = sims(episodes=1, steps=30, plans=[[None, "act", "win", "heard"]], session=SENT_ON)
    assert sim.fly() == DONE
    flight = sim.flight(0)
    assert (flight.how, flight.why, flight.success) == ("episode_over", stream.HEARD_OVER, True)
    assert (sim.sessions[0].told, flight.told["sent_on"]) == (["Do it."], 0)


def test_a_turn_is_not_judged_by_the_one_before(sims: Callable[..., Sim]) -> None:
    """The first turn ended well, and in the second the process died, and died again each time it
    was resumed. What it came to is counted from its answers then, since the last account knows
    nothing of the second turn."""
    crashes = ["crash"] * 3
    plan = [None, "act", "stop", "act", "act", *crashes]
    sim = sims(episodes=1, steps=30, plans=[plan], session=SENT_ON)
    assert sim.fly() == LOST
    flight = sim.flight(0)
    assert (flight.how, flight.told["sent_on"]) == ("session_failed", 1)
    ended = "it ended with exit code 1 and no result"
    assert flight.why == f"3 times in a row it got nowhere: {ended}"
    assert [wait["why"] for wait in sim.events("wait")] == [ended] * 2
    assert (flight.told["whole"], flight.told["tokens"]["input"]) == (False, 30)


@pytest.mark.parametrize("plan", [["leave"], ["stop", "deaf"], ["leave", "act", "leave"]])
def test_a_process_that_leaves_with_its_turn_is_resumed_to_be_told(
    sims: Callable[..., Sim], plan: list[str]
) -> None:
    """Claude Code's pages say it stays for as long as it is listened to. Where it does not, its
    session goes on in another process and is told the same, also where it left as it was told."""
    sim = sims(episodes=1, steps=30, plans=[[None, "act", *plan, "win"]], session=SENT_ON)
    assert sim.fly() == DONE
    sim.check()
    [session] = sim.sessions
    leaves = plan.count("leave") or 1
    assert session.starts == [False, *[True] * leaves]
    assert len(session.told) == 1 + leaves
    assert all(words.startswith("The episode is still running, 1.") for words in session.told[1:])
    assert (sim.flight(0).how, sim.events("wait")) == ("episode_over", [])


def test_a_turn_that_opens_without_the_robots_server_goes_on_in_a_new_process(
    sims: Callable[..., Sim],
) -> None:
    """The server died with the pilot sitting there. That is this session's own trouble, and no sign
    that every session would open wrong."""
    plan = [None, "act", "stop", "down", "act", "win"]
    sim = sims(episodes=1, steps=30, plans=[plan], session=SENT_ON)
    assert sim.fly() == DONE
    sim.check()
    [session] = sim.sessions
    assert session.starts == [False, True]
    assert [wait["why"] for wait in sim.events("wait")] == ["the robot's server did not come up"]


def test_a_pilot_that_stops_has_stopped_where_nobody_asked_for_more(
    sims: Callable[..., Sim],
) -> None:
    """As in the scored run. The far end is told that nobody flies any more, RoboLab goes on to its
    own limit and writes the row, and the pilot hears nothing."""
    sim = sims(episodes=1, plans=[[None, "act", "stop", "win"]])
    assert sim.fly() == DONE
    sim.check()
    flight = sim.flight(0)
    assert (flight.how, flight.why, flight.success) == ("pilot_done", "completed", False)
    assert (sim.sessions[0].told, flight.told["sent_on"]) == (["Do it."], 0)
    assert (sim.ends, flight.steps, sim.sessions[0].starts) == ([0], sim.steps, [False])


def test_a_session_that_does_not_leave_is_ended_and_judged_by_its_last_turn(
    sims: Callable[..., Sim], monkeypatch: pytest.MonkeyPatch
) -> None:
    """And not taken for one whose connection was lost, which would be resumed. It says nothing
    either while the far end is silent and nobody tells it whether to go on: for 25 minutes here,
    from every look there is."""
    finished: list[SimSession] = []
    monkeypatch.setattr(SimSession, "finish", lambda one: finished.append(one))
    monkeypatch.setattr(SimSession, "waits", property(lambda one: one.idle and one not in finished))

    def flown(**quiet: int) -> Sim:
        sim = sims(episodes=1, steps=30, plans=[[None, "act"]], session=SENT_ON, **quiet)
        assert sim.fly(grace_s=20.0) == DONE
        [session] = sim.sessions
        assert (session.starts, sim.flight(0).how) == ([False], "pilot_done"), quiet
        assert (finished.pop(), finished) == (session, [])
        return sim

    undisturbed = flown()
    assert 20.0 < undisturbed.flight(0).ended - undisturbed.flight(0).began < 40.0
    for at in range(1, undisturbed.looks + 1):
        flown(quiet_from=at, quiet_for=25)


@pytest.mark.parametrize("row", [True, False])
def test_the_last_session_of_a_task_is_let_finish_when_its_engine_has_left(
    sims: Callable[..., Sim], row: bool
) -> None:
    """An engine leaves after its last run, and its session has a sentence and its account still to
    say: the first real one was taken for the engine's death and cut short there (22 December
    2026). One that leaves without the row did die."""
    faults = () if row else ("writes no row",)
    sim = sims(episodes=1, leaves=True, faults=faults, plans=[[None, "win", "think", "think"]])
    assert sim.fly() == (DONE if row else LOST)
    sim.check()
    flight = sim.flight(0)
    assert len(sim.sessions) == 1
    if row:
        assert (flight.how, flight.why, flight.success) == ("episode_over", "completed", True)
        assert (flight.told["whole"], len(sim.engines)) == (True, 1)
        assert [end["why"] for end in sim.events("engine_end")] == [""]
    else:
        assert (flight.how, flight.success, len(sim.engines)) == ("engine_died", False, 2)


def test_sessions_fly_from_a_place_of_their_own_where_one_is_named(
    sims: Callable[..., Sim], tmp_path: Path
) -> None:
    """What a runner that died left there is cleared away, and nothing that is not ours."""
    plain = tmp_path / "plain"
    other, sim = sims(plans=[[None, "win"]]), sims()
    ours = sim.experiment.air(plain)
    for left in (ours / "old" / "work", plain / "somebody" / "else"):
        left.mkdir(parents=True)
    assert sim.fly(air=plain) == DONE
    where = [session.air.work for session in sim.sessions]
    assert len(set(where)) == 2
    for path in where:
        assert path.relative_to(plain).parts[0] == ours.name
        assert sim.experiment.root.name not in str(path)
    assert not list(ours.iterdir())
    assert not sim.experiment.air().exists()
    assert (plain / "somebody" / "else").exists()
    assert other.experiment.air(plain) != ours, "two experiments may share the place"
    # the LLM reads that path, so a later start flies from there without being told, or not at all
    assert other.fly() == DONE
    for flown, place, flew in ((sim, plain, str(plain)), (other, None, "the folder itself")):
        assert cli._air(None, flown.events()) == place
        with pytest.raises(Refusal, match=re.escape(f"sessions before flew from {flew}. The LLM")):
            cli._air(tmp_path / "elsewhere", flown.events())
    assert cli._air(plain / ".." / "plain", sim.events()) == plain
    assert cli._air(plain, []) == plain


def test_a_limit_and_an_outage_are_waited_out_in_the_same_session(
    sims: Callable[..., Sim],
) -> None:
    sim = sims(episodes=1, plans=[[None, "act", "limit", "act", "outage", "win"]], steps=9)
    assert sim.fly() == DONE
    [session] = sim.sessions
    assert session.starts == [False, True, True]
    assert [e["event"] for e in sim.events() if e.get("run") == 0] == [
        "begin",
        "wait",
        "resume",
        "wait",
        "resume",
        "ended",
        "closed",
    ]
    flight = sim.flight(0)
    assert flight.tries == 1
    assert [wait["why"].split(":")[0] for wait in flight.waits] == ["rate_limit", "overloaded"]
    assert flight.success


def test_a_long_wait_of_the_sessions_own_is_told_of_and_is_nobodys_time(
    sims: Callable[..., Sim], looks: list[str]
) -> None:
    """Our own loop asks its service again in the same process, and nothing has to be done for it.
    Two minutes of that are ups and downs. What is longer is a wait in the ledger, so that `status`
    says it while it lasts and the times leave it out. The last one ends with the process, and the
    wait after that begins there."""
    plan = [None, "act", "busy 10", "act", "busy 40", "act", "unpaid 40", "crash", "win"]
    sim = sims(episodes=1, plans=[plan], steps=9)
    assert sim.fly(poll_s=10.0, session_s=300.0) == DONE
    sim.check()
    [session] = sim.sessions
    assert (session.starts, session.served) == ([False, True], [False, True])
    flight = sim.flight(0)
    assert (flight.how, flight.success, flight.tries) == ("episode_over", True, 1)
    full, unpaid, broken = flight.waits
    assert full["why"] == "overloaded: HTTP 529: it is full"
    assert unpaid["why"] == "billing_error: HTTP 402: no money"
    assert "it ended as it waited to try again" in broken["why"]
    assert [bool(wait.get("inside")) for wait in flight.waits] == [True, True, False]
    assert all(390 <= wait["s"] <= 420 for wait in (full, unpaid)) and 30 <= broken["s"] <= 60
    each = [(wait["since"], wait["since"] + wait["s"]) for wait in flight.waits]
    assert timing.waits_of(flight) == each and each[1][1] == pytest.approx(broken["since"])
    began, resumed = "wait", "resume"
    said = [e["event"] for e in sim.events() if e.get("run") == 0]
    assert said == ["begin", began, resumed, began, began, resumed, "ended", "closed"]
    share = "0 of 1 episodes are done (0%)"
    for line in (
        f"it waits, and goes on by itself: {full['why']}. {share}",
        f"something is wrong, and it goes on by itself once that is right: {unpaid['why']}. "
        f"{share}",
    ):
        assert line in looks
    assert "A run 0: the service answers again" in "\n".join(sim.said)


def test_a_session_that_gives_up_is_no_service_that_answers(sims: Callable[..., Sim]) -> None:
    """Its last words are heard before its process has ended. The runner's own wait goes on from
    there, and nobody is told that the service answers again."""
    sim = sims(episodes=1, plans=[[None, "act", "busy 20", "give up", "crash", "win"]])
    assert sim.fly(poll_s=10.0) == DONE
    sim.check()
    [session] = sim.sessions
    inside, broken = sim.flight(0).waits
    assert session.starts == [False, True]
    assert [bool(wait.get("inside")) for wait in (inside, broken)] == [True, False]
    assert inside["since"] + inside["s"] == pytest.approx(broken["since"]) and broken["s"] > 0
    assert "answers again" not in "\n".join(sim.said)


def test_an_outage_from_the_first_request_on_costs_no_episode(sims: Callable[..., Sim]) -> None:
    """The LLM had no answer to its first request for as long as may be waited, so its pilot had
    begun nothing. The run stops, and the next start flies the episode as if that had not been. A
    start takes nothing for granted that an earlier one had heard of the service."""
    sim = sims(episodes=1, plans=[[None, "busy 999"]])
    assert sim.fly(wait_s=600.0, poll_s=10.0) == WRONG
    flight = sim.flight(0)
    assert (flight.state, flight.tries) == (OPEN, 1)
    assert flight.grounded == ["it had waited 10 minutes"]
    assert "A run 0 was given up" in sim.events("runner_end")[0]["why"]
    sim.plans = [[None, "act", "win"]]
    assert sim.fly() == DONE
    sim.check()
    assert (sim.flight(0).tries, sim.flight(0).waits) == (2, [])
    assert [session.served for session in sim.sessions] == [[False], [False]]


def test_an_error_that_names_no_cause_is_tried_again_and_not_for_ever(
    sims: Callable[..., Sim],
) -> None:
    """Each time it gets somewhere in between it has all its tries again. And nothing that it says
    in its error leaves a secret behind."""
    odd = "odd error"
    sim = sims(plans=[[None, "act", odd, odd, "act", odd, odd, "win"], [None, "act", *[odd] * 9]])
    sim.secrets = [TOKEN]
    assert sim.fly() == LOST
    sim.check()
    first, second = sim.flight(0), sim.flight(1)
    assert (first.how, first.success, len(first.waits)) == ("episode_over", True, 4)
    assert (second.how, len(second.waits)) == ("session_failed", 2)
    assert "3 times in a row it got nowhere: unknown: API Error: <removed> is" in second.why
    assert [session.starts for session in sim.sessions] == [
        [False, *[True] * 4],
        [False, True, True],
    ]
    written = [path.read_text("utf-8") for path in sim.experiment.root.rglob("*.jsonl")]
    assert not [text for text in [*written, *sim.said] if TOKEN in text]


@pytest.mark.parametrize(
    ("plan", "fails", "code", "tries", "waits"),
    [
        (["win"], (1, 2), DONE, 3, 0),
        (["win"], (1, 2, 3), WRONG, 3, 0),
        (["act", "outage", "win"], (2, 3), DONE, 1, 3),
        (["act", "outage", "win"], (2, 3, 4), LOST, 1, 3),
    ],
)
def test_a_process_that_will_not_start_is_no_death_of_the_runner(
    sims: Callable[..., Sim],
    monkeypatch: pytest.MonkeyPatch,
    plan: list[str],
    fails: tuple[int, ...],
    code: int,
    tries: int,
    waits: int,
) -> None:
    """The computer may have no memory left for one. The flight stayed in the air in the ledger
    then, and the next start of the runner counted it as lost to its own death."""
    plain, starts = SimSession.start, itertools.count(1)

    def start(session: SimSession, **given: Any) -> None:
        if next(starts) in fails:
            raise OSError("there is no memory for it")
        plain(session, **given)

    monkeypatch.setattr(SimSession, "start", start)
    sim = sims(episodes=1, plans=[[None, *plan]])
    assert sim.fly() == code
    flight = sim.flight(0)
    assert (flight.tries, len(flight.waits)) == (tries, waits)
    words = "its process could not be started: there is no memory for it"
    assert flight.grounded == ([] if waits else [words] * len(fails))
    # what kept it from starting may pass, so the next one is not started at once
    begun = [event["time"] for event in sim.events("begin")]
    assert all(after - before >= 30.0 for before, after in itertools.pairwise(begun))
    if code == WRONG:  # and nothing was lost: the episode is still to be flown
        assert flight.state == OPEN
    else:
        sim.check()
        assert flight.how == ("episode_over" if code == DONE else "session_failed")


def test_an_engine_that_dies_between_two_sessions_costs_no_episode(
    sims: Callable[..., Sim],
) -> None:
    """The first session could not act, and nothing was in the air as the engine went."""
    sim = sims(episodes=1, faults=("dies with nobody there",), plans=[[DOWN], [None, "win"]])
    assert sim.fly() == DONE
    sim.check()
    assert (len(sim.engines), sim.flight(0).tries, sim.flight(0).how) == (2, 2, "episode_over")


def test_a_limit_is_waited_for_until_it_resets(
    sims: Callable[..., Sim], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The simulated session names 1 January 1970 as its reset, so what is waited elsewhere is the
    outages' own pause. One that names a time to come is waited for until then and a little."""
    sim = sims(episodes=1, plans=[[None, "act", "limit", "win"]])
    plain, soon = Events.limits, []

    def limits(self: Events, shares: Any, **given: Any) -> dict[str, Any]:
        soon.append(time.time() + 600)
        return plain(self, shares, **{**given, "resets": soon[-1]})

    monkeypatch.setattr(Events, "limits", limits)
    assert sim.fly() == DONE
    [wait] = sim.events("wait")
    [resume] = sim.events("resume")
    late = resume["time"] - soon[0]
    assert runner.RESET_MARGIN_S <= late < runner.RESET_MARGIN_S + 5
    assert wait["for_s"] == pytest.approx(600 + runner.RESET_MARGIN_S, abs=5)


@pytest.mark.parametrize("looks", [1, 50])
def test_a_session_never_goes_on_into_the_next_episode(
    sims: Callable[..., Sim], looks: int
) -> None:
    """Its connection was lost with a move in the air, and the move ended the episode. Such a
    session was resumed all the same, and played five steps of the next run (22 December 2026).
    The second move here is in the air for longer than the wait itself. What a session's server is
    told would keep it out of the next run too (`Recipe.servers`)."""
    plan = [None, "act", f"cut {looks}", "act", "act"]
    sim = sims(plans=[plan, [None, "win"]], steps=9)
    assert sim.fly() == DONE
    sim.check()
    assert [session.starts for session in sim.sessions] == [[False], [False]]
    first, second = sim.flight(0), sim.flight(1)
    assert (first.how, first.success, first.steps) == ("episode_over", False, 9)
    assert (second.success, second.steps) == (True, 1)


@pytest.mark.parametrize("what", ["outage", "silent"])
def test_an_outage_that_outlasts_the_wait_allowed_ends_the_episode_and_the_run(
    sims: Callable[..., Sim], what: str
) -> None:
    """The next episode would be begun into the same outage."""
    sim = sims(plans=[[None, "act", what, "win"]])
    assert sim.fly(wait_s=5.0, silent_s=3.0, backoff_s=(60.0,)) == WRONG
    flight = sim.flight(0)
    assert (flight.how, flight.success, flight.state) == ("outage", False, CLOSED)
    assert (len(sim.sessions), sim.flight(1).state) == (1, OPEN)
    assert "A run 0 was given up" in sim.events("runner_end")[0]["why"]
    sim.plans = [[None, "win"]]
    assert sim.fly() == LOST
    sim.check()


BAD_OPENINGS = {
    "a built-in tool": {"tools": [f"mcp__robot__{n}" for n in pilot.OFFERED] + ["Bash"]},
    "a tool that is kept back": {"tools": [f"mcp__robot__{n}" for n in pilot.ROBOT_TOOLS]},
    "a tool of the robot's missing": {"tools": ["mcp__robot__robot_observe"]},
    "another server": {
        "mcp_servers": [
            {"name": "robot", "status": "connected"},
            {"name": "somebody's", "status": "connected"},
        ]
    },
    "another LLM": {"model": "claude-haiku-4-5"},
    "another version": {"claude_code_version": "2.1.400"},
    "a key nobody asked for": {"apiKeySource": "ANTHROPIC_API_KEY"},
    "another way with permissions": {"permissionMode": "bypassPermissions"},
}


@pytest.mark.parametrize("opens", BAD_OPENINGS.values(), ids=BAD_OPENINGS.keys())
def test_a_session_that_opens_wrong_stops_the_run_and_costs_no_episode(
    sims: Callable[..., Sim], opens: dict[str, Any]
) -> None:
    sim = sims(plans=[[opens, "act", "win"]])
    assert sim.fly() == WRONG
    assert len(sim.sessions) == 1
    assert not sim.moved
    assert sim.flight(0).state == OPEN
    assert "invalid_session" in sim.events("runner_end")[0]["why"]
    # put right, the same episode is flown as if nothing had been
    sim.plans = [[None, "win"]]
    assert sim.fly() == DONE
    sim.check()
    assert sim.flight(0).tries == 2


DOWN = {"tools": [], "mcp_servers": [{"name": "robot", "status": "failed"}]}
"""The opening event of a session whose robot server did not come up, as a real one said it."""


LATE = dict(DOWN)
"""The same of one that came up later than Claude Code waited for it, and by then sat at the robot:
on a computer with too much to do that took it more than three minutes (22 December 2026)."""


QUICK = dict(DOWN)
"""The same of one whose pilot has no more to say than that it has no tools: its turn opens and ends
while the runner still waits for the far end's word. On a slow machine that took it for a pilot that
had stopped too early, and it was sent on (23 December 2026)."""


HELD = pytest.mark.parametrize("held", [0, 8], ids=["", "held still"])
"""Without and with the half second for which the robot's server has the arm held still as it sits
down, before the LLM has said a word. Taken for a move of the pilot's, it had an episode count as
flown that no LLM had seen, and the run stop."""


@HELD
@pytest.mark.parametrize("opens", [DOWN, LATE, QUICK], ids=["never", "too late", "in one look"])
def test_a_server_that_did_not_come_up_is_started_again_with_a_new_session(
    sims: Callable[..., Sim], opens: dict[str, Any], held: int
) -> None:
    sim = sims(episodes=1, plans=[[opens], [opens], [None, "win"]], held=held, steps=30)
    assert sim.fly() == DONE
    sim.check()
    flight = sim.flight(0)
    assert (flight.tries, len(flight.grounded), flight.success) == (3, 2, True)
    assert len({session.id for session in sim.sessions}) == 3


def test_a_server_that_never_comes_up_stops_the_run(sims: Callable[..., Sim]) -> None:
    sim = sims(plans=[[DOWN]])
    assert sim.fly() == WRONG
    assert len(sim.sessions) == runner.SESSION_TRIES
    assert sim.flight(0).state == OPEN
    assert not sim.ends


def test_another_llm_that_answers_in_the_middle_ends_the_episode_and_the_run(
    sims: Callable[..., Sim],
) -> None:
    sim = sims(plans=[[None, "act", "llm claude-haiku-4-5", "act", "talk"]], steps=30)
    assert sim.fly() == WRONG
    assert (sim.flight(0).how, sim.flight(0).state) == ("refused", CLOSED)
    assert sim.flight(1).state == OPEN
    assert any("claude-haiku-4-5" in fault for fault in pack.check(sim.experiment).faults)


@HELD
def test_an_account_that_is_signed_out_stops_the_run(sims: Callable[..., Sim], held: int) -> None:
    sim = sims(plans=[[None, "signed out"]], held=held, steps=30)
    assert sim.fly() == WRONG
    assert sim.flight(0).state == OPEN
    assert "authentication_failed" in sim.events("runner_end")[0]["why"]


# ── when a run stops ──────────────────────────────────────────────────────────────────────────


def test_no_more_sessions_are_begun_than_were_asked_for(sims: Callable[..., Sim]) -> None:
    sim = sims(episodes=5, plans=[[None, "win"]])
    assert sim.fly(max_sessions=2) == STOPPED
    assert len(sim.sessions) == 2
    assert sim.fly(max_sessions=2) == STOPPED
    assert sim.fly(max_sessions=2) == DONE
    assert len(sim.sessions) == 5
    sim.check()


@pytest.mark.parametrize("full", ["experiment", "air"])
def test_no_session_is_begun_on_a_disk_that_is_nearly_full(
    sims: Callable[..., Sim], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full: str
) -> None:
    """The experiment's, or the one the sessions fly from, where no folder of theirs is yet."""
    sim = sims()
    free = {"experiment": 5e9, "air": 5e9}
    kind = type(shutil.disk_usage(tmp_path))

    def usage(path: Path) -> Any:
        assert path.exists()
        return kind(0, 0, int(free["experiment" if path == sim.experiment.root else "air"]))

    monkeypatch.setattr(shutil, "disk_usage", usage)
    settings: dict[str, Any] = {"air": tmp_path / "plain", "keep_free_gb": 5.0}
    assert sim.fly(max_sessions=1, **settings) == STOPPED
    free[full] = 4.94e9
    assert sim.fly(**settings) == WRONG
    assert len(sim.sessions) == 1
    [why] = [end["why"] for end in sim.events("runner_end")][1:]
    assert why.startswith("4.9 GB are left on the disk that has ")
    assert why.endswith(", and --keep-free-gb is 5. Make room on it")
    free[full] = 5e9
    assert sim.fly(**settings) == DONE
    sim.check()


@pytest.mark.parametrize(
    "error", [OSError(28, "No space left on device"), LedgerError("the ledger is closed")]
)
def test_a_disk_that_is_full_at_the_end_is_said_and_is_no_success(
    sims: Callable[..., Sim], monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """All that was flown is in the ledger by then, and the next start says so."""
    sim = sims()
    say = Ledger.say

    def full(self: Ledger, event: str, **said: Any) -> dict[str, Any]:
        if event == "runner_end":
            raise error
        return say(self, event, **said)

    monkeypatch.setattr(Ledger, "say", full)
    assert sim.fly(max_sessions=1) == WRONG
    why = f"--max-sessions 1 have been started; the ledger took no last line: {error}"
    assert f"stopped with 1 episodes left: {why}" in sim.said[-2]
    assert sim.fly() == WRONG
    assert "every episode is flown, and something is wrong: the ledger took no" in sim.said[-1]
    monkeypatch.setattr(Ledger, "say", say)
    assert sim.fly() == DONE
    assert len(sim.sessions) == 2
    sim.check()


def test_a_stop_file_lets_the_episode_in_the_air_finish(
    sims: Callable[..., Sim], monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = sims(plans=[[None, "act", "win"]])
    step = SimSession.step

    def stepping(session: SimSession) -> None:
        sim.experiment.stop_file.write_text("", "utf-8")
        step(session)

    monkeypatch.setattr(SimSession, "step", stepping)
    assert sim.fly() == STOPPED
    assert (sim.flight(0).how, sim.flight(0).success) == ("episode_over", True)
    assert len(sim.sessions) == 1


@pytest.mark.parametrize(
    ("windows", "flown"),
    [
        (({"seven_day": 0.95}, False), 1),
        (({"five_hour": 0.95, "seven_day": 0.2}, False), 1),
        (({"some_window_of_the_future": 0.9}, False), 1),
        (({"seven_day": 0.2}, True), 1),
        (({"seven_day": 0.89}, False), 2),
    ],
)
def test_no_session_is_begun_once_a_limit_is_used_up_to_the_mark(
    sims: Callable[..., Sim], windows: Any, flown: int
) -> None:
    sim = sims(plans=[[None, windows, "act", "win"]])
    code = sim.fly()
    assert len(sim.sessions) == flown
    assert code == (DONE if flown == 2 else STOPPED)
    if flown == 1:
        # the next runner knows it from the ledger, and begins none either
        assert sim.fly() == STOPPED
        assert len(sim.sessions) == 1
        assert sim.fly(stop_at=1.0) == (STOPPED if windows[1] else DONE)
        time.sleep(86400.0)  # and once its window has begun anew, nothing is held against it
        assert sim.fly() == DONE


@pytest.mark.parametrize("windows", [({"five_hour": 1.0}, False), ({"seven_day": 0.2}, True)])
def test_a_limit_that_names_no_reset_stops_one_run_and_not_the_folder(
    sims: Callable[..., Sim], monkeypatch: pytest.MonkeyPatch, windows: Any
) -> None:
    """Every start after it was refused for ever, and each of them began an engine for nothing."""
    plain = Events.limits

    def limits(self: Events, shares: Any, **given: Any) -> dict[str, Any]:
        return plain(self, shares, **{**given, "resets": 0})

    monkeypatch.setattr(Events, "limits", limits)
    sim = sims(plans=[[None, windows, "act", "win"], [None, "act", "win"]])
    assert sim.fly(when_limited="wait") == STOPPED
    assert sim.events("runner_end")[0]["why"].endswith("It names no reset")
    assert any(
        "; it names no reset" in line for line in statuses.table(statuses.survey(sim.experiment))
    )
    assert sim.fly() == DONE
    assert len(sim.sessions) == 2


def test_the_newest_word_on_a_limit_counts_whoever_is_asked_last() -> None:
    """The session of one slot had heard 20% as it began, and said so at every look for as long as
    it flew. The other slot heard 95%, and began four sessions more."""
    events = Events("s", LLM)

    def said(at: float, share: float, overage: bool = False) -> dict[str, Any]:
        event = events.limits({"seven_day": share}, overage=overage, resets=1000)
        return stream.limits_of({**event, "received": at})

    old, new, paid, after = said(10, 0.2), said(20, 0.95), said(30, 0.3, True), said(40, 0.3)
    limits = runner.Limits()
    for word in (old, new, old):
        limits.note(word)
    why, until = limits.objection(0.9, 50.0)
    assert why.startswith("95% of the seven_day limit is used") and until == 1000
    for word in (paid, new, old):
        limits.note(word)
    assert "usage credits" in limits.objection(1.0, 50.0)[0]
    limits.forget_endless()
    assert "usage credits" in limits.objection(1.0, 50.0)[0], "its end is known"
    assert limits.objection(0.9, 1000.0) == ("", 0.0)
    for word in (after, paid):
        limits.note(word)
    assert limits.objection(0.9, 50.0) == ("", 0.0)


def test_a_clock_that_was_set_back_hides_no_newer_word_on_a_limit() -> None:
    """The computer's clock was an hour ahead as the first session spoke, and was then set right.
    For the next hour no newer word counted, so sessions were begun beyond the mark."""
    events, now = Events("s", LLM), time.time()

    def said(at: float, share: float) -> dict[str, Any]:
        event = events.limits({"seven_day": share}, resets=int(now) + 90_000)
        return stream.limits_of({**event, "received": at})

    ahead, new = said(now + 3600, 0.2), said(now, 0.95)
    limits = runner.Limits()
    limits.note(ahead)
    assert limits.objection(0.1, now)[0].startswith("20% of the seven_day limit is used")
    for word in (new, ahead):  # the first session is still in the air, and is asked again
        limits.note(word)
        assert limits.objection(0.9, now)[0].startswith("95% of the seven_day limit is used")


def test_a_run_may_wait_for_the_limit_to_reset(
    sims: Callable[..., Sim], monkeypatch: pytest.MonkeyPatch, looks: list[str]
) -> None:
    """And for the next one, where two are used up. `status` says for which of them."""
    sim = sims(plans=[[None, ({"five_hour": 0.95, "seven_day": 0.9}, False), "act", "win"]])
    resets = []
    plain = Events.limits

    def limits(self: Events, shares: Any, **given: Any) -> dict[str, Any]:
        resets.append(time.time() + 1200)
        event = plain(self, shares, **{**given, "resets": resets[-1]})
        event["rate_limit_info"]["unifiedWindows"]["five_hour"]["resetsAt"] -= 600
        return event

    monkeypatch.setattr(Events, "limits", limits)
    assert sim.fly(when_limited="wait", poll_s=60.0) == DONE
    assert 0 <= sim.events("begin")[1]["time"] - resets[0] < 5
    waits = "it waits, and goes on by itself: "
    told = [look.removeprefix(waits)[:20] for look in looks if look.startswith(waits)]
    assert list(dict.fromkeys(told)) == ["95% of the five_hour", "90% of the seven_day"]
    assert len(sim.events("waiting")) == 2


@pytest.mark.parametrize(
    ("times", "how", "left"),
    [(1, "episode_over", 1), (2, "stopped", 1), (3, "stopped", 2)],
)
def test_each_ctrl_c_goes_one_step_further(
    sims: Callable[..., Sim], monkeypatch: pytest.MonkeyPatch, times: int, how: str, left: int
) -> None:
    sim = sims(plans=[[None, "act", "act", "win"]], steps=9)
    step = SimSession.step
    pressed: list[int] = []

    def stepping(session: SimSession) -> None:
        step(session)
        made = sim.runner
        assert made is not None
        while sim.moved and len(pressed) < times:
            pressed.append(1)
            made.interrupted()
            made.heed()

    monkeypatch.setattr(SimSession, "step", stepping)
    assert sim.fly() == STOPPED
    assert sim.flight(0).how == how
    assert sim.events("runner_end")[0]["left"] == left
    # the third leaves the episode without its verdict: the next start reads it
    assert sim.fly() == (DONE if times == 1 else LOST)
    sim.check()


# ── an engine that fails ──────────────────────────────────────────────────────────────────────


def test_an_episode_whose_engine_died_is_ended_and_not_flown_again(
    sims: Callable[..., Sim],
) -> None:
    """RoboLab begins a run without a row again. No pilot is given it a second time."""
    sim = sims(faults=("dies in the air",), plans=[[None, "act", "act", "win"]])
    assert sim.fly() == LOST
    sim.check()
    assert sim.flight(0).how == "engine_died"
    assert sim.flight(0).success is False
    assert sim.flight(1).success is True
    assert len(sim.sessions) == 2
    assert sim.ends == [0]
    assert [e["start"] for e in sim.events("engine")] == [1, 2]


def test_a_row_is_on_the_disk_before_its_verdict_is_in_the_ledger(
    sims: Callable[..., Sim], monkeypatch: pytest.MonkeyPatch
) -> None:
    """RoboLab leaves its rows to the system. A power cut that took one whose verdict the ledger had
    would have RoboLab fly that run again, and stopped the runner at every start."""
    sim = sims()
    synced: list[tuple[str, int]] = []

    def sync(output: Path) -> None:
        results.sync(output)
        synced.append((sim.events()[-1]["event"], len(results.rows(output))))

    monkeypatch.setattr(runner, "sync", sync)
    assert sim.fly() == DONE
    assert synced == [("ended", 1), ("ended", 2)]


def test_an_engine_that_wrote_no_row_is_not_believed_to_have_flown(
    sims: Callable[..., Sim],
) -> None:
    """And a pilot that had won is not said to have lost: whoever reads the result is told."""
    sim = sims(faults=("writes no row",), plans=[[None, "win"]])
    assert sim.fly() == LOST
    sim.check()
    flight = sim.flight(0)
    assert (flight.how, flight.success, flight.fault) == ("episode_over", False, "row_lost")
    assert sim.flight(1).fault == ""
    assert len(sim.engines) == 2
    text = "\n".join(statuses.table(statuses.survey(sim.experiment)))
    assert "1 of 2 to a fault that was not the pilot's: 1 row lost" in text
    checked = pack.check(sim.experiment)
    said = pack.disclosures(sim.experiment, checked.whole, sim.events("engine_ready")[0])
    assert any("1 episode of these had ended when the simulator failed" in one for one in said)


# ── what repeats is stopped ───────────────────────────────────────────────────────────────────


REPEATS = {
    "an engine that dies in the air": (["act", "act", "win"], "dies in the air", "engine died"),
    "one that writes no row": (
        ["act", "win"],
        "writes no row",
        "episode over), whose row was never written",
    ),
    "a session that fails before it moves": (["error"], "", "session failed with no step"),
    "one that fails later": (["act", "error"], "", "session failed"),
    "a pilot that never moves": ([], "", "pilot done with no step played"),
}


@pytest.mark.parametrize(("plan", "fault", "words"), REPEATS.values(), ids=REPEATS.keys())
def test_what_costs_two_episodes_in_a_row_does_not_get_a_third(
    sims: Callable[..., Sim], plan: list[str], fault: str, words: str
) -> None:
    """Each of these once burned every episode there was, and the runner exited with 0."""
    sim = sims(episodes=9, faults=(fault,) * 9, plans=[[None, *plan]])
    assert sim.fly() == WRONG
    assert len(sim.sessions) == runner.LOST_IN_A_SLOT == 2
    end = sim.events("runner_end")[0]
    assert f"2 in a row were lost in slot 0: A run 0 ({words}" in end["why"]
    if fault:
        # an engine that fails is told of every time, and not the first time alone
        assert sum("failed: " in line for line in sim.said) == 2, sim.said
    if "error" in plan:
        assert "invalid_request" in end["why"]  # the last one's own words
    # put right, the run goes on where it stopped, and what was lost stays lost
    lost = [sim.flight(run).fault for run in (0, 1)]
    sim.faults, sim.plans = [], [[None, "win"]]
    assert sim.fly() == (LOST if any(lost) else DONE)
    sim.check()
    assert len(sim.sessions) == 9
    assert [sim.flight(run).fault for run in (0, 1)] == lost
    assert sum(bool(sim.flight(run).success) for run in range(9)) == 7
    told = [line for line in sim.said if "lost to a fault that was not the pilot's" in line]
    assert len(told) == (2 if any(lost) else 0)


def test_a_pilot_that_never_moves_is_a_loss_though_the_arm_was_held_still(
    sims: Callable[..., Sim],
) -> None:
    sim = sims(episodes=9, plans=[[None]], held=15, steps=30)
    assert sim.fly() == WRONG
    assert len(sim.sessions) == runner.LOST_IN_A_SLOT
    assert "pilot done with no step played" in sim.events("runner_end")[0]["why"]


@pytest.mark.parametrize("fault", ["", "dies in the air"])
def test_a_task_that_loses_two_in_a_row_is_set_aside_and_the_others_flown(
    sims: Callable[..., Sim], fault: str
) -> None:
    """One such task ended the whole run, and was the first to be flown again at the next start."""
    lost = [None, "act"] if fault else [None, "act", "error"]
    sim = sims(
        tasks=["A", "B", "C"], episodes=3, faults=(fault,) * 2, plans=[lost, lost, [None, "win"]]
    )
    assert sim.fly() == WRONG
    assert [sim.flight(run, task).success for task in "BC" for run in range(3)] == [True] * 6
    [aside] = sim.events("aside")
    assert aside["task"] == "A"
    assert aside["why"].startswith("2 in a row were lost in slot 0: A run 0 (")
    end = sim.events("runner_end")[0]
    assert (end["left"], end["why"]) == (2 if fault else 1, f"A was set aside: {aside['why']}")
    assert sim.flight(2, "A").state == OPEN
    assert not [one for one in sim.engines if one.running]
    said = statuses.survey(sim.experiment)
    assert said["aside"] == {"A": aside["why"]}
    said["runner"]["stopped_because"] = None  # as it is while the others are flown
    assert f"set aside    A: {aside['why']}" in statuses.table(said)
    # the next start flies what is left of it, and what was lost stays lost
    assert sim.fly() == LOST
    sim.check()
    assert statuses.survey(sim.experiment)["aside"] == {}
    assert [bool(sim.flight(run, "A").success) for run in range(3)] == [False, False, True]
    assert len(sim.sessions) == 9


def test_a_loss_now_and_then_is_counted_and_stops_nothing(sims: Callable[..., Sim]) -> None:
    plans = [[None, "act", "error"], [None, "win"], [None], [None, "act"]]
    sim = sims(episodes=8, plans=[*plans, *plans, [None, "win"]])
    assert sim.fly() == LOST
    sim.check()
    assert sim.events("runner_end")[0]["lost"] == 2
    assert any("not the pilot's: 2 episodes (2 session failed)" in line for line in sim.said)
    assert statuses.survey(sim.experiment)["lost"] == {"session_failed": 2}


@pytest.mark.parametrize(
    ("flights", "stops"),
    [
        # three in a row over the slots, and one good one in between
        ([(0, "engine_died", 5), (1, "session_failed", 0), (2, "refused", 1)], "3 in a row"),
        ([(0, "engine_died", 5), (1, "session_failed", 0)], ""),
        ([(0, "outage", 5), (1, "refused", 1), (2, "episode_over", 9), (3, "outage", 1)], ""),
        # two in one slot, whatever the others do meanwhile
        ([(0, "engine_died", 5), (1, "episode_over", 9), (0, "engine_died", 5)], "in slot 0"),
        ([(0, "engine_died", 5), (0, "pilot_done", 3), (0, "engine_died", 5)], ""),
        # a pilot that never moved is a loss however its session ended
        ([(2, "pilot_done", 0), (1, "episode_over", 9), (2, "out_of_time", 0)], "in slot 2"),
        # what says nothing either way, and what a person did
        ([(0, "session_failed", 3), (0, "out_of_time", 9), (0, "refused", 3)], "in slot 0"),
        ([(0, "stopped", 0), (1, "stopped", 0), (2, "stopped", 0)], ""),
        # of one task, in upper case here, they set it aside, and one more of another stops the run
        ([(0, "ENGINE_DIED", 5), (0, "ENGINE_DIED", 5), (0, "episode_over", 5)], ""),
        ([(0, "ENGINE_DIED", 5), (0, "REFUSED", 5), (0, "refused", 5)], "3 in a row were lost in"),
        ([(0, "ENGINE_DIED", 5), (0, "REFUSED", 5), (1, "refused", 5)], "3 in a row were lost: "),
    ],
)
def test_the_brake(tmp_path: Path, flights: list[tuple[int, str, int]], stops: str) -> None:
    tasks = ["same", *(f"T{n}" for n in range(9))]
    experiment = Experiment.freeze(tmp_path / "experiment", frozen(tasks=tasks, episodes=9))
    ledger = Ledger(experiment.ledger)
    made = Runner(
        experiment,
        ledger,
        Options(max_sessions=9),
        new_engine=lambda **_: None,  # type: ignore[arg-type, return-value]
        new_session=lambda **_: None,  # type: ignore[arg-type, return-value]
    )
    try:
        for run, (slot, how, played) in enumerate(flights):
            assert made.level == GO, f"it stopped before flight {run}"
            task = "same" if how.isupper() else f"T{run}"
            ledger.say("begin", task=task, run=run, session=str(run))
            made.ended((task, run), how.lower(), f"word {run}", {}, slot=slot, played=played)
    finally:
        ledger.close()
    twice = sum(how.isupper() for _slot, how, _played in flights) >= runner.LOST_IN_A_SLOT
    assert made.aside == ({"same"} if twice else set())
    assert (made.level, made.code) == (NO_MORE if stops else GO, WRONG if stops or twice else DONE)
    [*_, why] = made.reasons or [""]
    assert stops in why
    assert why.endswith(f"The last one's word was: word {len(flights) - 1}" if stops else "")


@pytest.mark.parametrize(
    ("hold_s", "tells", "hangs"),
    [(3600, 0, 0), (7100, 0, 0), (7300, 0, 120), (3600, 5, 30), (7300, 999, 0)],
)
def test_an_engine_that_holds_still_for_the_rest_of_a_long_task_does_not_hang(
    sims: Callable[..., Sim], hold_s: float, tells: int, hangs: int
) -> None:
    """240 simulated seconds are 3,600 steps, an hour or more where RoboLab is slow, and the status
    need not move meanwhile. Such an engine was stopped after half an hour, and the next one too,
    so the episode could never get its row (22 December 2026). One that told of some of its steps
    and tells of no more does hang, and that is seen after the half hour."""
    sim = sims(plans=[[None, "act"]], steps=3600, hold_s=float(hold_s), tells=tells)
    code = sim.fly(poll_s=20.0)
    if not hangs:
        assert code == DONE
        sim.check()
        assert (len(sim.engines), sim.flight(0).steps) == (1, 3600)
    else:
        assert code == (WRONG if hangs == 120 else LOST)
        why = sim.events("row_lost")[0]["why"]
        assert f"nothing has changed in it for {hangs} minutes" in why


def test_an_engine_that_answers_nothing_for_a_while_is_waited_for(
    sims: Callable[..., Sim],
) -> None:
    """A library of the simulator's that keeps Python's lock to itself leaves nobody there to
    answer. Such an engine was taken for dead after 15 seconds (22 December 2026). Here it is
    silent for 25 minutes, once in each run, from every look there is."""
    plans = [[None, "act", "outage", "win"], [None, "act"]]

    def flown(sim: Sim) -> list[tuple[Any, ...]]:
        assert sim.fly() == DONE, sim.said
        sim.check()
        assert (len(sim.engines), len(sim.sessions)) == (1, 2)
        flights = [sim.flight(run) for run in (0, 1)]
        return [(f.how, f.success, f.steps, f.told["tool_calls"], len(f.waits)) for f in flights]

    undisturbed = sims(plans=[*plans])
    told = flown(undisturbed)
    assert undisturbed.looks > 10
    for at in range(1, undisturbed.looks + 1):
        assert flown(sims(plans=[*plans], quiet_from=at, quiet_for=25)) == told, at


def test_an_engine_that_answers_nothing_for_too_long_is_stopped(sims: Callable[..., Sim]) -> None:
    sim = sims(plans=[[None, "act", "win"]], quiet_from=3, quiet_for=40)
    assert sim.fly() == LOST
    sim.check()
    first, second = sim.flight(0), sim.flight(1)
    assert (first.how, second.how, second.success) == ("engine_died", "episode_over", True)
    assert "answered nothing for 30 minutes" in first.why


def test_a_late_answer_is_not_taken_for_the_next_one() -> None:
    """What had no answer in time is asked again over another connection."""
    late = threading.Event()
    listener = socket.create_server(("127.0.0.1", 0))
    listener.settimeout(20)

    def answer(sock: socket.socket, kind: str, steps: int) -> None:
        asked = receive(sock)
        assert asked is not None
        status = Status("running", 1, 0, "Do it.", 20.0, 0.0, steps, False, True, False).header()
        said = {"status": status} if kind == "welcome" else status
        if steps == 2:
            late.wait(20)
        with contextlib.suppress(OSError):  # nobody waits for the late one any more
            sock.sendall(encode(kind, asked.id, said))

    def serve() -> None:
        for steps in (1, 3):
            sock, _ = listener.accept()
            sock.settimeout(20)
            with sock:
                answer(sock, "welcome", steps)
                answer(sock, "status", steps + 1)

    serving = threading.Thread(target=serve)
    serving.start()
    try:
        with far.Line(listener.getsockname()[1], timeout=0.2) as line:
            assert line.first.steps == 1
            with pytest.raises(far.Gone):
                line.status()
            late.set()
            assert [line.status().steps for _ in range(2)] == [3, 4]
    finally:
        late.set()
        serving.join(20)
        listener.close()


def test_a_keeper_lingers_for_as_long_as_the_task_may_take(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    ready = tmp_path / "ready.json"
    ready.write_text('{"port": 1}', "utf-8")
    options = keeper.parser().parse_args(
        ["--linger-s", "1800", "--ready-file", str(ready), "--results", str(tmp_path / "none")]
    )
    made = keeper.Keeper(options, ["an engine"])
    monkeypatch.setattr(keeper, "LOOK_S", 30.0)
    monkeypatch.setattr(made, "_engine_runs", lambda: True)
    for limit_s, lingers_s in ((20.0, 1800.0), (240.0, 7200.0)):
        said = {"episode": 3, "phase": "running", "time_limit_s": limit_s}
        monkeypatch.setattr(made, "_say_end", lambda port, episode, said=said: said)
        began = clock.now
        made._linger(3, 0)
        assert clock.now - began == pytest.approx(lingers_s, abs=30)


def test_a_task_whose_engine_will_not_start_is_set_aside_and_the_others_flown(
    sims: Callable[..., Sim],
) -> None:
    tries = runner.ENGINE_TRIES
    sim = sims(tasks=["A", "B"], faults=("never ready",) * tries, plans=[[None, "win"]])
    assert sim.fly() == WRONG
    assert [sim.flight(run, "B").state for run in (0, 1)] == [CLOSED, CLOSED]
    assert [e["task"] for e in sim.events("aside")] == ["A"]
    assert sim.fly() == DONE  # and the next start tries it again
    sim.check()


def test_a_box_on_which_nothing_starts_is_not_tried_for_ever(sims: Callable[..., Sim]) -> None:
    tasks = [f"T{n}" for n in range(9)]
    sim = sims(tasks=tasks, faults=("never ready",) * 99)
    assert sim.fly() == WRONG
    assert [e["task"] for e in sim.events("aside")] == ["T0", "T1"]
    # the next start flies the others first, or two such tasks would stand in their way for ever
    sim.faults = []
    assert sim.fly() == DONE
    sim.check()
    begun = [e["task"] for e in sim.events("begin")]
    assert (begun[0], begun[-4::2]) == ("T2", ["T0", "T1"])


def test_an_engine_of_another_version_stops_the_run(sims: Callable[..., Sim]) -> None:
    sim = sims(tasks=["A", "B"], plans=[[None, "win"]])
    assert sim.fly(max_sessions=2) == STOPPED
    sim.versions = {"isaac": "2"}
    assert sim.fly() == WRONG
    assert "'isaac': '2'" in sim.events("runner_end")[-1]["why"]
    assert sim.said[-1].endswith(
        "put that right, and then start the same command again to go on from here"
    )
    assert len(sim.sessions) == 2
    # one that could not find out says nothing against the others
    sim.versions = {"isaac": "unknown"}
    assert sim.fly() == DONE
    sim.check()


@pytest.mark.parametrize("practice", [False, True], ids=["an entry", "practice"])
def test_an_engine_is_the_robolab_that_was_frozen(sims: Callable[..., Sim], practice: bool) -> None:
    """Another commit stops either. Changes on the same one stop an entry, and practice is told."""
    ours = "b" * 40
    for commit, says, code in (
        (ours, ours, DONE),
        (ours[:10], ours, DONE),
        (ours[:10], f"{ours} with changes", DONE if practice else WRONG),
        (ours, "unknown", DONE),
        ("", "c" * 40, DONE),
        (ours, "c" * 40, WRONG),
    ):
        sim = sims(robolab={"commit": commit}, episodes=1, plans=[[None, "win"]], practice=practice)
        sim.versions = {"robolab": says}
        assert sim.fly() == code, (commit, says)
        assert len(sim.sessions) == (code == DONE)
    assert "the engine flies RoboLab at cccc" in sim.events("runner_end")[0]["why"]


def test_a_folder_something_else_wrote_into_is_refused(sims: Callable[..., Sim]) -> None:
    sim = sims(plans=[[None, "win"]])
    assert sim.fly(max_sessions=1) == STOPPED
    path = sim.engines[0].output / results.NAME
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"env_name": "AEnv", "run": 1, "episode": 1, "success": True}) + "\n")
    assert sim.fly() == WRONG
    assert "flown by something else" in sim.events("runner_end")[-1]["why"]


# ── nothing outlives the runner ───────────────────────────────────────────────────────────────


def alive(pid: int, told: float) -> bool:
    """Whether the process that told its number at that time still runs. A later one may have the
    number by now, and on a busy Windows it soon does. Never asked by signal 0, which on Windows is
    a Ctrl-C."""
    if sys.platform == "win32":
        import ctypes

        synchronize, ask_little, still_running = 0x00100000, 0x1000, 0x102
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel32.GetProcessTimes.argtypes = (ctypes.c_void_p, *[ctypes.c_void_p] * 4)
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel32.OpenProcess(synchronize | ask_little, False, pid)
        if not handle:
            return False
        try:
            times = [ctypes.c_uint64() for _ in range(4)]
            if not kernel32.GetProcessTimes(handle, *(ctypes.byref(one) for one in times)):
                return False
            began = times[0].value / 1e7 - 11_644_473_600  # from 1601 in tenths of a microsecond
            running = kernel32.WaitForSingleObject(handle, 0) == still_running
            return bool(running and began <= told)
        finally:
            kernel32.CloseHandle(handle)
    with contextlib.suppress(OSError):
        # one that has ended and that nobody has waited for yet still answers a signal
        said = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        [booted] = re.findall(r"^btime (\d+)", Path("/proc/stat").read_text(), re.M)
        began = int(booted) + int(said[19]) / os.sysconf("SC_CLK_TCK")
        return said[0] != "Z" and began <= told + 2  # `btime` is told in whole seconds
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def soon(true: Callable[[], Any], what: str) -> Any:
    """Waits until something is so, and fails in words where it never is."""
    by = time.monotonic() + PATIENCE_S
    while not (found := true()):
        assert time.monotonic() < by, f"it never came to this: {what}"
        time.sleep(0.02)
    return found


CHILD = "import os, time; print(os.getpid(), flush=True); time.sleep(600)"
PARENT = f"""
import os, subprocess, sys, time
apart = {{"start_new_session": True}} if sys.platform == "linux" else {{}}
child = subprocess.Popen([sys.executable, "-c", {CHILD!r}], stdout=subprocess.PIPE, **apart)
print(os.getpid(), int(child.stdout.readline()), flush=True)
if sys.argv[1] == "ends":
    os._exit(7)
time.sleep(600)
"""


@pytest.mark.parametrize("how", ["stopped", "the runner dies", "it ends"])
def test_a_command_ends_with_everything_it_started(how: str) -> None:
    """Its child is in a session of its own on Linux, where the keeper finds that one too."""
    kept = Kept(
        [sys.executable, "-c", PARENT, "ends" if how == "it ends" else "stays"],
        env=os.environ,
        stdout=subprocess.PIPE,
    )
    try:
        pids = [int(pid) for pid in kept.stdout.readline().split()]
        told = time.time()
        assert len(pids) == 2
        if how == "stopped":
            kept.stop()
        elif how == "the runner dies":
            kept.close()
        code = kept.wait(PATIENCE_S)
        assert code is not None
        if how == "it ends":
            assert code == 7
        soon(lambda: not any(alive(pid, told) for pid in pids), "both have gone")
    finally:
        kept.stop()
        kept.stdout.close()


ECHO = """
import sys
for line in sys.stdin.buffer:
    sys.stdout.buffer.write(line.upper())
    sys.stdout.buffer.flush()
print("end", flush=True)
"""


def test_a_command_hears_what_is_said_to_it_until_nothing_more_is() -> None:
    kept = Kept([sys.executable, "-c", ECHO], env=os.environ, stdout=subprocess.PIPE, feed=True)
    try:
        for said in (b"one\n", "\u017eivjo, two words\n".encode()):
            kept.say(said)
            assert kept.stdout.readline() == said.upper()
        assert kept.poll() is None
        kept.hush()
        assert kept.stdout.readline().split() == [b"end"]
        assert kept.wait(PATIENCE_S) == 0
        kept.say(b"too late\n")
    finally:
        kept.stop()
        kept.stdout.close()


def test_a_command_that_hears_nothing_is_stopped_all_the_same() -> None:
    """More is said than any pipe holds, and nobody reads it."""
    kept = Kept([sys.executable, "-c", CHILD], env=os.environ, stdout=subprocess.PIPE, feed=True)
    try:
        pid, told = int(kept.stdout.readline()), time.time()
        kept.say(b"x" * 1_000_000)
        kept.tell("stop")
        assert kept.wait(PATIENCE_S) is not None
        soon(lambda: not alive(pid, told), "it has gone")
    finally:
        kept.stop()
        kept.stdout.close()


def test_a_keeper_says_why_it_started_nothing(tmp_path: Path) -> None:
    lock = tmp_path / "engine.lock"
    held = keeper.take_lock(lock)
    assert held is not None
    try:
        kept = Kept(["never-started"], env=os.environ, options=["--lock", str(lock)])
        assert kept.wait(PATIENCE_S) == keeper.LOCKED
        kept.close()
    finally:
        os.close(held)
    kept = Kept(
        [str(tmp_path / "no such program")],
        env=os.environ,
        stderr=subprocess.PIPE,
        options=["--lock", str(lock)],  # free again
    )
    said = kept.stderr.read().decode("utf-8", "replace")
    assert kept.wait(PATIENCE_S) == keeper.NO_START
    assert "could not start" in said
    kept.close()
    kept.stderr.close()


# ── whole flights, with a process behind everything ───────────────────────────────────────────

MOVE = ["call", "robot_run_verb", {"verb": "move", "params": {"steps": 5}}]
WIN = ["call", "robot_run_verb", {"verb": "grip", "params": {"steps": 2, "closed": True}}]
CHAIN = ["call", "robot_run_verbs", {"steps": [MOVE[2], MOVE[2]]}]
LOOK = ["call", "robot_observe", {}]


class Field:
    """A folder to fly in, and the stand-ins of `robolab_fake_claude.py` on every side."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.experiment = folder / "experiment"
        self.script = folder / "script.json"
        self.prompt = folder / "prompt.md"
        self.contract = folder / "contract.glot"
        self.prompt.write_text("You drive an arm.\n", "utf-8")
        self.contract.write_text(cli.CONTRACT.read_text("utf-8"), "utf-8")
        self.claude = [sys.executable, "-S", str(FAKE), "claude", "--script", str(self.script)]
        self.robot = [sys.executable, str(FAKE), "robot"]
        self.engine = [sys.executable, str(FAKE), "engine"]

    def plan(self, *runs: list[Any]) -> None:
        """What the session of each run does, which it knows by the instruction it is given."""
        plans = {
            f"Do what the test asks, run {n}.": steps
            if isinstance(steps, dict)
            else {"steps": steps}
            for n, steps in enumerate(runs)
        }
        self.script.write_text(json.dumps({"sessions": plans}), "utf-8")

    def session_flags(self) -> list[str]:
        return [
            *("--llm", LLM, "--effort", "high", "--pilot-prompt", str(self.prompt)),
            *("--claude", json.dumps(self.claude), "--roboglot", json.dumps(self.robot)),
        ]

    def first(self, *more: str, episodes: int = 2) -> list[str]:
        """The flags of a first start."""
        return [
            *("run", str(self.experiment), "--max-sessions", "50", "--poll-s", "0.02"),
            *("--keep-free-gb", "0"),
            *self.session_flags(),
            *("--engine", json.dumps(self.engine), "--glotfile", str(self.contract)),
            *("--episodes", str(episodes), "--init-pose-noise", "0.05", "10", "--practice"),
            *("--roboglot-commit", "a" * 40, "--robolab-commit", "b" * 40),
            *more,
        ]

    def again(self, *more: str) -> list[str]:
        """And of every later one."""
        return [
            *("run", str(self.experiment), "--max-sessions", "50", "--poll-s", "0.02"),
            *("--keep-free-gb", "0"),
            *("--claude", json.dumps(self.claude), "--roboglot", json.dumps(self.robot)),
            *("--roboglot-commit", "a" * 40, *more),
        ]

    def calls(self) -> list[dict[str, Any]]:
        """Every start of the stand-in for `claude`."""
        return calls(self.script)

    def flights(self) -> list[Flight]:
        """The episodes in the order they were flown in."""
        found = ledgers.fold(ledgers.read(self.experiment / "ledger.jsonl"))
        return sorted(found.values(), key=lambda flight: flight.began)

    def farend(self, task: str = "*") -> list[dict[str, Any]]:
        """Every far end's log, one after the other, or a task's."""
        paths = sorted(self.experiment.glob(f"slots/*/{task}/farend-*.jsonl"))
        return [row for path in paths for row in timing.read_log(path)]

    def told(self) -> list[tuple[int, float]]:
        """The number of every stand-in's process, and when it told it."""
        paths = [
            *Path(f"{self.script}.calls").glob("*.json"),
            *self.experiment.glob("slots/*/*/ready-*.json"),
        ]
        return [(json.loads(p.read_text("utf-8"))["pid"], p.stat().st_mtime) for p in paths]


@pytest.fixture
def field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Field]:
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", TOKEN)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    made = Field(tmp_path)
    yield made
    for one in made.told():
        soon(lambda one=one: not alive(*one), f"process {one[0]} has gone")


def test_a_small_experiment_from_its_first_start_to_its_submission(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-of-somebody")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    field.plan([LOOK, MOVE, WIN], [CHAIN, LOOK])
    assert cli.main([*field.first("--tasks", "A", "B", "--slots", "2")]) == DONE
    capsys.readouterr()

    # one session for each episode, in an empty folder of its own, by the one credential, and one
    # process for each session
    calls = field.calls()
    assert len(calls) == len({call["session"] for call in calls}) == 4
    assert len({call["cwd"] for call in calls}) == 4
    for call in calls:
        assert call["cwd_holds"] == []
        assert "CLAUDE_CODE_OAUTH_TOKEN" in call["env"]
        assert not {"ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK"} & set(call["env"])
        assert TOKEN not in json.dumps(call)
    assert not list((field.experiment / "air").iterdir())
    flights = field.flights()
    assert sorted((f.task, f.run, f.how, f.success) for f in flights) == [
        ("A", 0, "episode_over", True),
        ("A", 1, "pilot_done", False),
        ("B", 0, "episode_over", True),
        ("B", 1, "pilot_done", False),
    ]
    # one of them won, and one stopped after 10 steps of 30, and nobody told it to go on
    for flight in flights:
        [call] = [one for one in calls if one["session"] == flight.session]
        assert call["told"] == [f"Do what the test asks, run {flight.run}."]
        assert (flight.told["sent_on"], flight.told["whole"]) == (0, True)
        rows = [r for r in field.farend(flight.task) if r["episode"] == flight.episode]
        seats = [r["wall"] - r["seated_s"] for r in rows if r["kind"] in ("act", "observe")]
        assert max(seats) - min(seats) < 0.5, "one server had the seat all along"
    # two engines side by side, each in the folder of its own task
    assert {e["slot"] for e in ledgers.read(field.experiment / "ledger.jsonl") if "slot" in e} == {
        0,
        1,
    }

    settings = json.loads((field.experiment / "experiment.json").read_text("utf-8"))["frozen"]
    assert settings["verbs"] == cli.allowed_by(cli.CONTRACT)

    # the record of one of them
    won = next(f for f in flights if f.success)
    folder = field.experiment / "episodes" / won.task / "0"
    kept = [json.loads(line) for line in (folder / "stream.jsonl").read_text("utf-8").splitlines()]
    assert [line["type"] for line in kept[:3]] == ["runner", "system", "rate_limit_event"]
    assert kept[-1]["type"] == "result"
    assert won.told["tool_calls"] == {"robot_observe": 1, "robot_run_verb": 2}
    assert won.told["pictures"] == 1
    lost = next(f for f in flights if not f.success)
    assert lost.told["tool_calls"] == {"robot_observe": 1, "robot_run_verbs": 1}
    chains = [{"steps": 2, "done": True, "over": False}]
    assert (lost.told["verbs"], lost.told["chains"]) == ({"move": 2}, chains)
    robot = json.loads((folder / "robot.json").read_text("utf-8"))["mcpServers"]["robot"]
    assert "--lock-glotfile" in robot["args"]
    assert robot["args"][robot["args"].index("--address") + 1].endswith(f"/{won.episode}")
    for path in field.folder.rglob("*"):
        if path.is_file():
            assert TOKEN.encode() not in path.read_bytes(), path

    # what is told of it
    assert cli.main(["status", str(field.experiment)]) == DONE
    said = capsys.readouterr().out
    assert "4 of 4 done, 0 in the air, 0 left" in said
    assert "2 of 4, 50.0%" in said
    assert "seven_day: 17.0% used" in said
    assert "chains       2 calls of several verbs, 4 verbs run in them, and 0 ended early" in said
    assert cli.main(["timing", str(field.experiment), "--json"]) == DONE
    times = json.loads(capsys.readouterr().out)
    assert times["latency"]["episodes"] == 4
    # a pilot that moves twice decides twice, and here it does so at once, as one move's parts
    # follow each other: no replan is measured where nobody thought
    assert times["decisions"] >= 4

    # and the submission, which this is not
    out = field.folder / "out"
    assert cli.main(["pack", str(field.experiment), str(out)]) == REFUSED
    assert "not Roboglot" in capsys.readouterr().err
    assert not out.exists()
    assert cli.main(["pack", str(field.experiment), str(out), "--rehearsal"]) == DONE
    rows = [json.loads(line) for line in (out / "output" / results.NAME).open("rb")]
    assert [(row["env_name"], row["episode"], row["success"]) for row in rows] == [
        ("AEnv", 0, True),
        ("AEnv", 1, False),
        ("BEnv", 0, True),
        ("BEnv", 1, False),
    ]
    assert json.loads((out / "output" / "results.json").read_text("utf-8")) == {
        "success": ["AEnv_0", "BEnv_0"],
        "failure": ["AEnv_1", "BEnv_1"],
        "AEnv": {"success": [0], "failure": [1]},
        "BEnv": {"success": [0], "failure": [1]},
    }
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    there = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert {file["path"] for file in manifest["files"]} == there - {"manifest.json"}
    assert "output/AEnv/run_0.hdf5" in there
    for file in manifest["files"]:
        assert pack.digest(out / file["path"]) == file["sha256"]
    form = (out / "form.md").read_text("utf-8")
    assert "A rehearsal, not to be sent" in form
    assert "2 of 4 episodes succeeded: 50.0%" in form
    assert "--init-pose-noise 0.05 10" in form
    assert "seven_day" not in (out / "episodes.jsonl").read_text("utf-8")


def test_two_parts_that_were_flown_apart_are_one_run(
    field: Field, capsys: pytest.CaptureFixture[str]
) -> None:
    field.plan([WIN])
    parts = []
    for number in (1, 2):
        field.experiment = field.folder / f"part-{number}"
        flags = field.first("--tasks", "A", "B", "C", "--part", f"{number}/2", episodes=1)
        assert cli.main(flags) == DONE
        parts.append(str(field.experiment))
        lines = ledgers.read(field.experiment / "ledger.jsonl")
        [began] = [line for line in lines if line["event"] == "runner"]
        assert began["machine"].startswith(socket.gethostname())
        assert isinstance(began["cards"], list)
    capsys.readouterr()
    assert cli.main(["status", parts[0]]) == DONE
    said = capsys.readouterr().out
    assert "all 2 episodes of this part are flown. Next is `join`, once all are\n" in said

    field.experiment = field.folder / "whole"
    assert cli.main(["join", str(field.experiment), *reversed(parts)]) == DONE
    assert "3 episodes of 3 tasks. Next are `timing` and `pack`" in capsys.readouterr().out
    flown = sorted((f.task, f.run, f.how, f.success) for f in field.flights())
    assert flown == [(task, 0, "episode_over", True) for task in "ABC"]
    assert cli.main(["status", str(field.experiment)]) == DONE
    said = capsys.readouterr().out
    assert said.startswith("in short     all 3 episodes are flown. Next are `timing` and `pack`\n")
    assert "3 of 3, 100.0%" in said
    assert cli.main(["timing", str(field.experiment), "--json"]) == DONE
    assert json.loads(capsys.readouterr().out)["latency"]["episodes"] == 3
    out = field.folder / "out"
    assert cli.main(["pack", str(field.experiment), str(out), "--rehearsal"]) == DONE
    rows = [json.loads(line) for line in (out / "output" / results.NAME).open("rb")]
    assert [(row["env_name"], row["success"]) for row in rows] == [
        (f"{task}Env", True) for task in "ABC"
    ]


def test_the_small_world_is_flown_through_the_real_server(
    field: Field, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nothing stands in here but the LLM: the world, its far end, the arm, Roboglot's server, the
    prompt and the contract are the ones that fly. It is one run of one task, so the world has
    left while the session still has its last sentence to say. The pilot stops on its way and is
    sent on, and the server is the one it assessed the task with."""
    steps = [
        LOOK,
        ["call", "robot_assess_task", {"verdict": "feasible", "reason": "it is within reach"}],
        ["call", "robot_run_verb", {"verb": "move_tool", "params": {"z": 0.3}}],
        ["stop"],
        ["call", "robot_run_verb", {"verb": "wait", "params": {"seconds": 5}}],
        ["think", 1.0],
    ]
    field.script.write_text(json.dumps({"sessions": [{"steps": steps}]}), "utf-8")
    flags = [
        *("run", str(field.experiment), "--max-sessions", "1", "--poll-s", "0.05"),
        *("--llm", LLM, "--effort", "high", "--claude", json.dumps(field.claude)),
        *("--engine", "world --time-limit 3", "--tasks", "one-in-the-tray"),
        *("--episodes", "1", "--default-layouts", "--practice", "--send-on"),
    ]
    code = cli.main(flags)
    said = capsys.readouterr()
    assert code == DONE, said
    [flight] = field.flights()
    assert (flight.how, flight.why, flight.tries) == ("episode_over", "completed", 1), said
    assert (flight.success, flight.steps) == (False, 45)
    told = flight.told
    assert (told["whole"], told["pictures"]) == (True, 2)
    assert told["verbs"] == {"move_tool": 1, "wait": 1}
    folder = field.experiment / "episodes" / "one-in-the-tray" / "0"
    kept = [json.loads(line) for line in (folder / "stream.jsonl").read_text("utf-8").splitlines()]
    answers = [json.dumps(line) for line in kept if line["type"] == "user"]
    assert len(answers) == 4
    # mcp puts a space after the colon up to 2.3 and none from 2.4 on
    assert all(re.search(r'\\"ok\\": ?true', answer) for answer in answers[1:3]), answers
    assert '"log' not in "".join(answers)
    # what it was told is what the tool before had said of the time that is left
    [call] = field.calls()
    [left] = set(re.findall(r"([\d.]+) of 3 s left", answers[2]))  # an event holds it twice
    assert call["told"][1:] == [told_on(float(left))]
    assert told["sent_on"] == 1
    # the arm rose while the clock ran, and the wait was cut by the task's own limit. The step
    # that ends an episode has no reading after it, so the far end counts one less than the row
    acts = [row for row in field.farend() if row["kind"] == "act"]
    [over] = [row for row in field.farend() if row["kind"] == "over"]
    assert sum(row["played"] for row in acts) == over["steps"] == flight.steps - 1
    assert not over["ended_by_pilot"]
    assert timing.measure(Experiment.load(field.experiment))["decisions"] >= 1


def test_sessions_that_go_wrong_each_in_its_own_way(
    field: Field, monkeypatch: pytest.MonkeyPatch
) -> None:
    """And an engine that keeps its far end from answering for a second, in the first of them. That
    one's Claude Code crashes too, and goes on where it was."""
    monkeypatch.setattr(runner, "RESET_MARGIN_S", 0.1)
    monkeypatch.setattr(runner, "ASK_S", 1.0)
    monkeypatch.setattr(far, "ANSWER_S", 0.2)
    field.engine += ["--fault", "mute@0"]
    fails = field.folder / "fails"
    fails.write_text("1", "utf-8")
    field.robot += ["--fails", str(fails)]
    field.plan(
        [MOVE, ["crash", 3], WIN],
        [MOVE, ["lost"], MOVE, WIN],
        [MOVE, ["limit", 0.2], WIN],
        [MOVE, WIN, ["chatter"]],
        [MOVE, ["error"]],
        [MOVE, ["wait", 0.3], WIN],
    )
    more = ("--tasks", "A", "--backoff-s", "0.1", "--grace-s", "0.5")
    assert cli.main(field.first(*more, episodes=6)) == LOST
    flights = field.flights()
    assert [(f.how, f.success, f.tries) for f in flights] == [
        ("episode_over", True, 2),
        ("episode_over", True, 1),
        ("episode_over", True, 1),
        ("episode_over", True, 1),
        ("session_failed", False, 1),
        ("episode_over", True, 1),
    ]
    assert flights[0].grounded == ["the robot's server did not come up"]
    [crash] = flights[0].waits
    assert crash["why"] == "it ended with exit code 3 and no result: it crashed"
    assert "it crashed" in (field.experiment / "episodes" / "A" / "0" / "stderr.log").read_text()
    assert [len(f.waits) for f in flights] == [1, 1, 1, 0, 0, 0]
    # what goes on is the same session, where it was: nothing of it is done twice
    calls = [(call["session"], call["resumed"]) for call in field.calls()]
    assert calls[1:7] == [(f.session, again) for f in flights[:3] for again in (False, True)]
    assert flights[1].told["tool_calls"] == {"robot_run_verb": 3}
    # four decisions had such a wait in them, one of them inside Claude Code, and none is timed
    times = timing.measure(Experiment.load(field.experiment))
    assert times["left_out"] == 4
    assert times["latency"]["p90_s"] < 60


def test_what_the_system_says_to_a_runner(sims: Callable[..., Sim]) -> None:
    """A lost connection took the terminal with it, and whatever was in the air was ended."""
    sim = sims()
    ledger = Ledger(sim.experiment.ledger)
    made = Runner(
        sim.experiment,
        ledger,
        Options(max_sessions=1),
        new_engine=sim.new_engine,  # type: ignore[arg-type]
        new_session=lambda **given: SimSession(sim, **given),
    )
    before = signal.getsignal(signal.SIGINT)
    try:
        with cli._signals(made):
            if hasattr(signal, "SIGHUP"):
                signal.raise_signal(signal.SIGHUP)
                made.heed()
                assert made.level == GO
            for said, level in ((signal.SIGINT, NO_MORE), (signal.SIGTERM, runner.LAND)):
                signal.raise_signal(said)
                made.heed()
                assert made.level == level
            signal.raise_signal(signal.SIGINT)
            made.heed()
            assert made.level == runner.DROP
    finally:
        ledger.close()
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.parametrize("how", ["killed", "terminated"])
def test_a_runner_that_goes_in_the_middle_of_an_episode(field: Field, how: str) -> None:
    """Killed for real, or asked to end by the system, with a session, a server and an engine at
    work. Nothing is left running, the episode has its row, and the next start goes on, with its
    sessions in the place that the first one named."""
    field.plan([MOVE, ["chatter"]], [WIN])
    plain = (field.folder / "plain").resolve()
    apart: dict[str, Any] = {}
    if sys.platform == "win32":
        apart["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    started = field.first("--tasks", "A", "--air", str(plain))
    process = subprocess.Popen(
        [sys.executable, "-m", "roboglot_robolab.evalrun.cli", *started],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        **apart,
    )
    try:
        soon(lambda: any(row["kind"] == "act" for row in field.farend()), "the pilot has moved")
        told = field.told()
        assert len(told) == 2
        assert all(alive(*one) for one in told)
        if how == "killed":
            process.kill()
        elif sys.platform == "win32":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            process.terminate()
        said, _ = process.communicate(timeout=PATIENCE_S)
    finally:
        process.kill()
        process.wait()
    soon(lambda: not any(alive(*one) for one in told), "nothing of it still runs")
    [output] = field.experiment.glob("slots/*/A/output")
    [row] = results.rows(output)
    assert (row.run, row.success) == (0, False)
    if how == "killed":
        assert field.flights()[0].state == FLYING
    else:
        assert process.returncode == STOPPED, said.decode("utf-8", "replace")
        assert field.flights()[0].how == "stopped"

    assert cli.main(field.again()) == LOST
    first, second = field.flights()
    assert (first.how, first.success) == ("runner_died" if how == "killed" else "stopped", False)
    assert (second.how, second.success) == ("episode_over", True)
    assert first.told["tool_calls"] == {"robot_run_verb": 1}
    assert [Path(call["cwd"]).parents[2] for call in field.calls()] == [plain, plain]
    assert pack.check(Experiment.load(field.experiment)).faults == []


@pytest.mark.parametrize("fault", ["die", "tear"])
def test_an_engine_that_dies_with_a_pilot_in_the_air(field: Field, fault: str) -> None:
    field.engine += ["--fault", f"{fault}@0"]
    field.plan([MOVE, WIN], [WIN])
    assert cli.main(field.first("--tasks", "A")) == LOST
    first, second = field.flights()
    # one that dies over its row may have been seen to end the episode before that, or not
    assert first.fault in ("engine_died", *(["row_lost"] if fault == "tear" else []))
    died = next(e for e in ledgers.read(field.experiment / "ledger.jsonl") if e["event"] == "ended")
    if first.fault == "engine_died":
        assert "it ended with exit code" in died["why"]
    assert (first.success, second.success) == (False, True)
    assert len(field.calls()) == 2
    assert pack.check(Experiment.load(field.experiment)).faults == []


@pytest.mark.parametrize("gives_up", [False, True], ids=["and looks on", "and gives up"])
def test_an_engine_with_no_picture_to_give_is_told_from_a_crash(
    field: Field, capsys: pytest.CaptureFixture[str], gives_up: bool
) -> None:
    """The far end ends its engine then, with no row. That run is not flown a second time either:
    the next engine begins it, and the runner ends it at once."""
    field.engine += ["--fault", "blind@0"]
    field.plan([LOOK] if gives_up else [LOOK, LOOK, LOOK, ["chatter"]], [WIN])
    assert cli.main(field.first("--tasks", "A")) == LOST
    first, second = field.flights()
    said = ledgers.read(field.experiment / "ledger.jsonl")
    if gives_up:
        assert (first.how, first.fault) == ("pilot_done", "row_lost")
        [why] = [e["why"] for e in said if e["event"] == "row_lost"]
        assert "RuntimeError: the pilot ended the episode after a look the simulator had no" in why
    else:
        assert (first.how, first.fault) == ("no_picture", "no_picture")
        assert "exit code 1: RuntimeError: the simulator gave no picture at 3 looks" in first.why
        assert first.why.endswith("RuntimeError: the renderer has nothing")
    assert (first.success, second.success) == (False, True)
    assert [call["session"] for call in field.calls()] == [first.session, second.session]
    if not gives_up:
        capsys.readouterr()
        assert cli.main(["status", str(field.experiment)]) == DONE
        assert "the simulator had no picture to give any more" in capsys.readouterr().out


def test_the_error_an_engine_ended_by_is_found_in_its_words() -> None:
    first = "Traceback (most recent call last):\n  File x\n    y()\nOSError: went on after\n"
    last = (
        "Traceback (most recent call last):\n  File x\n    ~~^^\nValueError: a: b\n  of two lines"
    )
    assert engine.error_of(f"{first}more\n{last}\nbye\n") == "ValueError: a: b"
    assert engine.error_of("Killed\n") == ""


# ── a start that is refused ───────────────────────────────────────────────────────────────────


def test_a_first_start_says_what_it_is_missing(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    field.plan([WIN])
    whole = field.first("--tasks", "A")

    def without(flag: str, values: int = 1) -> list[str]:
        at = whole.index(flag)
        return whole[:at] + whole[at + 1 + values :]

    def refused(flags: list[str]) -> str:
        assert cli.main(flags) == REFUSED
        assert not field.experiment.exists()
        return capsys.readouterr().err

    monkeypatch.setattr(cli, "claude_version", lambda _claude: VERSION)
    assert "--llm says which" in refused(without("--llm"))
    assert "alias" in refused([*without("--llm"), "--llm", "opus"])
    assert "--effort says" in refused(without("--effort"))
    assert "--engine is the command" in refused(without("--engine"))
    assert "no task was named" in refused(without("--tasks"))
    assert "--default-layouts" in refused(without("--init-pose-noise", 2))
    assert "cannot read the task contract" in refused([*without("--glotfile"), "--glotfile", "no"])
    assert "needs --task-shuffle-seed" in refused([*whole, "--task-draw", "1"])
    said = refused(without("--practice", 0))
    assert "no entry for the leaderboard's form:\n  its robot's server is a stand-in" in said
    assert "it flies 1 task, and the benchmark has 120\n" in said
    assert "or say --practice" in said
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN")
    assert "claude setup-token" in refused(whole)
    assert not field.calls()
    with pytest.raises(SystemExit):  # and nobody starts a thousand by mistake
        cli.main(without("--max-sessions"))


def test_a_start_that_fails_on_the_computers_side_says_so_in_words(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """And one that goes through hands the runner what it was given."""
    monkeypatch.setattr(cli, "claude_version", lambda _claude: VERSION)
    options: list[Options] = []
    monkeypatch.setattr(Runner, "run", lambda self: options.append(self.options) or DONE)
    flags = field.first("--tasks", "A")

    def full(_path: Path, _text: str) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(experiments, "_write_whole", full)
        assert cli.main(flags) == REFUSED
    assert capsys.readouterr().err == "roboglot-robolab: [Errno 28] No space left on device\n"
    assert cli.main(flags) == DONE
    assert cli.main(field.again("--keep-free-gb", "7")) == DONE
    assert [one.keep_free_gb for one in options] == [0.0, 7.0]
    assert cli.parser().parse_args(["run", "x", "--max-sessions", "1"]).keep_free_gb == 5.0


def test_a_dry_run_shows_what_a_session_would_get_and_starts_nothing(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "claude_version", lambda _claude: VERSION)
    monkeypatch.setenv("SOMETHING_OF_THIS_SHELL", "x")
    flags = [*field.first("--tasks", "A"), "--dry-run"]
    recipe = cli._recipe(cli.parser().parse_args(flags), field.experiment, {})
    for billing, own in (("subscription", False), ("api", False), ("subscription", True)):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-of-somebody")
        more = ["--billing", billing, *(["--own-sign-in"] if own else [])]
        assert cli.main([*flags, *more]) == DONE
        said = capsys.readouterr().out
        shown = said.partition("\nenvironment\n")[2].splitlines()
        names = {line.strip().partition("=")[0] for line in shown[:-1]}
        names |= set(shown[-1].partition(": ")[2].split(", "))
        flown = dataclasses.replace(recipe, billing=billing, own_sign_in=own)
        assert names == set(flown.environment(pilot.Air(field.folder), os.environ))
        assert "SOMETHING_OF_THIS_SHELL" not in said
        assert TOKEN not in said
        assert "sk-of-somebody" not in said
        assert "'<the task'\"'\"'s instruction>'" in said
        assert "still running" not in said
        assert f"started in   {field.experiment / 'air' / 'ID' / 'work'}\n" in said
    assert cli.main([*flags, "--send-on"]) == DONE
    said = capsys.readouterr().out
    assert pilot.message("<the task's instruction>").decode() in said
    assert pilot.message(pilot.SEND_ON).decode() in said
    assert cli.main([*flags, "--air", str(field.folder / "plain")]) == DONE
    assert f"started in   {field.folder / 'plain'}" in capsys.readouterr().out
    assert not field.experiment.exists()
    assert not field.calls()


def test_a_dry_run_without_claude_code(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nobody asks for its version, and whoever flies so needs no Claude Code at all."""
    monkeypatch.setattr(cli, "_claude", lambda _given: pytest.fail("Claude Code was looked for"))
    flags = [*field.first("--tasks", "A"), "--dry-run"]
    del flags[flags.index("--claude") : flags.index("--claude") + 2]
    open_one = ["--billing", "nebius", "--llm", OPEN_LLM]
    assert cli.main([*flags, *open_one]) == DONE
    said = capsys.readouterr().out
    assert "it would not start: --billing nebius signs in with NEBIUS_API_KEY, and" in said
    monkeypatch.setenv("NEBIUS_API_KEY", "neb-key-of-somebody")
    assert cli.main([*flags, *open_one]) == DONE
    said = capsys.readouterr().out
    assert "it would not start" not in said
    assert "neb-key-of-somebody" not in said
    shown = said.partition("\nenvironment\n")[2].splitlines()
    assert [line for line in shown if "=" in line] == ["  NEBIUS_API_KEY=<this shell's>"]
    assert "-m roboglot_robolab.evalrun.chat --session-id" in said
    assert "characters of it>'" in said
    asked = json.loads(said.partition("settings\n")[2].partition("\n\n")[0])
    assert (asked["llm"], asked["claude_code"]) == (OPEN_LLM, "")
    assert asked["session"]["billing"] == "nebius"

    for more, why in (
        (["--claude", "claude"], "--claude is Claude Code's, which has no part in --billing"),
        (["--own-sign-in"], "--own-sign-in is Claude Code's, which has no part in --billing"),
        (["--llm", LLM], f"'{LLM}' is no LLM of --billing nebius, and --billing subscription"),
        (["--llm", "nemotron"], f"no LLM's full name. .*Give it as {OPEN_LLM} is given"),
        (["--billing", "api"], f"'{OPEN_LLM}' is no LLM of --billing api, and --billing nebius"),
        (["--api", "http://api.tokenfactory.nebius.com/v1"], "takes an https address"),
        (["--api", "https://me:word@one.example/v1"], "takes an https address"),
        (["--api", "https://one.example/v1?key=1"], "takes an https address"),
        (["--api", "http://localhost.one.example/v1"], "takes an https address"),
    ):
        assert cli.main([*flags, *open_one, *more]) == REFUSED, more
        assert re.search(why, capsys.readouterr().err), more
    for url in ("https://one.example:8443/v1", "http://127.0.0.1:8000/v1", "http://localhost"):
        assert cli.main([*flags, *open_one, "--api", url]) == DONE, url
        assert f"--api {url} " in capsys.readouterr().out


def test_how_an_llm_is_asked_is_known_or_has_to_be_said(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--llm` alone switches from one that is known to another, with all that is its own. Each of
    these can be said otherwise, and of one that nobody knows the unit it points in has to be."""
    monkeypatch.setenv("NEBIUS_API_KEY", "neb-key-of-somebody")
    flags = [*field.first("--tasks", "A"), "--dry-run", "--billing", "nebius"]
    del flags[flags.index("--claude") : flags.index("--claude") + 2]
    kimi, other = "moonshotai/Kimi-K3.1-Pro", "acme/Wonder-2"

    def flown(*more: str) -> llms.Ways:
        assert cli.main([*flags, *more]) == DONE, capsys.readouterr().err
        said = capsys.readouterr().out.partition("settings\n")[2].partition("\n\n")[0]
        return llms.Ways.of(json.loads(said)["session"]["flags"])

    for llm in (OPEN_LLM, kimi):
        assert flown("--llm", llm) == llms.KNOWN[llm].ways
    assert flown("--llm", OPEN_LLM) != flown("--llm", kimi)
    more = ["--pictures", "4", "--temperature", "0.30", "--longest-answer", "900"]
    assert flown("--llm", kimi, *more, "--picture-quality", "85") == dataclasses.replace(
        llms.KNOWN[kimi].ways, pictures=4, temperature="0.3", longest_answer=900, picture_quality=85
    )
    for quality in ("0", "96", "high"):
        with pytest.raises(SystemExit):
            cli.main([*flags, "--llm", kimi, "--picture-quality", quality])
        assert "argument --picture-quality: " in capsys.readouterr().err
    assert flown("--llm", kimi, "--temperature", "1") == llms.KNOWN[kimi].ways
    assert flown("--llm", other, "--points-in", "pixels") == llms.Ways(points_in="pixels")
    for asked, why in (
        (["--llm", other], "--points-in says thousandths or pixels, and `roboglot-robolab probe`"),
        (["--llm", kimi, "--effort", "xhigh"], f"{kimi} takes --effort low, medium, high, max"),
        (["--billing", "subscription", "--llm", LLM, "--top-p", "1"], "--top-p is for --billing"),
    ):
        assert cli.main([*flags, *asked]) == REFUSED, asked
        assert why in capsys.readouterr().err, asked


def test_a_later_start_asks_the_llm_as_the_first_did(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What was said at the first start need not be said again, and another word is refused. What is
    known of an LLM may have changed since, and the experiment goes on as it began."""
    monkeypatch.setenv("NEBIUS_API_KEY", "neb-key-of-somebody")
    asked: list[llms.Ways | None] = []
    monkeypatch.setattr(cli, "_fly", lambda *given: asked.append(given[3].ways) or DONE)
    first, again = field.first("--tasks", "A"), field.again()
    for flags in (first, again):
        del flags[flags.index("--claude") : flags.index("--claude") + 2]
    assert cli.main([*first, "--billing", "nebius", "--llm", OPEN_LLM, "--pictures", "6"]) == DONE
    known = llms.KNOWN[OPEN_LLM]
    changed = dataclasses.replace(known, ways=dataclasses.replace(known.ways, temperature="0.1"))
    monkeypatch.setitem(llms.KNOWN, OPEN_LLM, changed)
    assert cli.main(again) == DONE
    assert cli.main([*again, "--top-p", ".950"]) == DONE, "it is the same number"
    assert asked == [dataclasses.replace(known.ways, pictures=6)] * 3
    capsys.readouterr()
    # nobody finds one number in a line of them all
    other = 'session.flags --pictures: it has "6", and this start has "8"'
    assert cli.main([*again, "--pictures", "8"]) == REFUSED
    said = capsys.readouterr().err
    assert other in said
    assert "--temperature" not in said
    # and a dry run says beforehand that such a start would be refused
    assert cli.main([*again, "--dry-run"]) == DONE
    assert "it would not start" not in capsys.readouterr().out
    assert cli.main([*again, "--pictures", "8", "--dry-run"]) == DONE
    said = capsys.readouterr().out
    assert "\nit would not start: this experiment was frozen with other settings:\n" in said
    assert said.endswith(f"  {other}\n")
    # another LLM is refused by its name, whatever else is its own
    assert cli.main([*again, "--llm", "moonshotai/Kimi-K3.1-Pro", "--effort", "max"]) == REFUSED
    said = capsys.readouterr().err
    assert f'llm: it has "{OPEN_LLM}", and this start has "moonshotai/Kimi-K3.1-Pro"' in said
    assert 'session.flags --points-in: it has "thousandths", and this start has "pixels"' in said


def test_a_folder_from_before_the_unit_was_written_down_goes_on(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every flight of its day was Nemotron's. The start is refused for what has changed since, and
    not for a unit that nobody could have said."""
    monkeypatch.setenv("NEBIUS_API_KEY", "neb-key-of-somebody")
    monkeypatch.setattr(cli, "_fly", lambda *_: DONE)
    first, again = field.first("--tasks", "A"), field.again()
    for flags in (first, again):
        del flags[flags.index("--claude") : flags.index("--claude") + 2]
    assert cli.main([*first, "--billing", "nebius", "--llm", OPEN_LLM]) == DONE
    older = Experiment.load(field.experiment)
    said = older.frozen["session"]["flags"]
    at = said.index("--points-in")
    del said[at : at + 2]
    older.path.unlink()
    older.ledger.unlink()
    Experiment.freeze(field.experiment, older.frozen)
    capsys.readouterr()
    assert cli.main([*again, "--dry-run"]) == DONE
    assert capsys.readouterr().out.endswith(
        '  session.flags --points-in: it has null, and this start has "thousandths"\n'
    )


def test_an_address_is_for_an_llm_that_has_one(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "claude_version", lambda _claude: VERSION)
    flags = [*field.first("--tasks", "A"), "--dry-run", "--api", "https://one.example/v1"]
    assert cli.main(flags) == REFUSED
    assert "--api is for --billing nebius: Claude Code has its own" in capsys.readouterr().err


def test_a_later_start_without_claude_code_flies_as_the_first_did(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whom it asks, and where, is the folder's own as every other setting is."""
    monkeypatch.setenv("NEBIUS_API_KEY", "neb-key-of-somebody")
    flown: list[pilot.Recipe] = []
    monkeypatch.setattr(cli, "_fly", lambda *given: flown.append(given[3]) or DONE)
    first, again = field.first("--tasks", "A"), field.again()
    for flags in (first, again):
        del flags[flags.index("--claude") : flags.index("--claude") + 2]
    api = "http://127.0.0.1:8000/v1"
    first += ["--billing", "nebius", "--llm", OPEN_LLM, "--api", api]
    assert cli.main(first) == DONE
    assert cli.main(again) == DONE
    assert [(one.billing, one.llm, one.api, one.claude) for one in flown] == [
        ("nebius", OPEN_LLM, api, ())
    ] * 2
    capsys.readouterr()
    assert cli.main([*again, "--api", "https://one.example/v1"]) == REFUSED
    assert "session.api: it has" in capsys.readouterr().err
    assert "neb-key" not in (field.experiment / "experiment.json").read_text("utf-8")


def test_a_later_start_with_other_settings_is_refused(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    field.plan([WIN], [WIN])
    monkeypatch.setattr(cli, "claude_version", lambda _claude: VERSION)
    monkeypatch.setattr(experiments, "LOCK_S", 0.1)
    monkeypatch.setattr(cli, "_fly", lambda *_: DONE)  # what flies is not what this is about
    assert cli.main(field.first("--tasks", "A")) == DONE
    assert "this is practice, and no entry for the leaderboard's form:" in capsys.readouterr().out
    assert cli.main(field.again()) == DONE
    assert cli.main(field.first("--tasks", "A")) == DONE
    assert "practice" not in capsys.readouterr().out, "it is said once"
    assert cli.main(["status", str(field.experiment)]) == DONE
    assert "practice     its robot's server is a stand-in and not" in capsys.readouterr().out

    def refused(*more: str) -> str:
        assert cli.main(field.again(*more)) == REFUSED
        return capsys.readouterr().err

    for flags, what in (
        (("--effort", "low"), 'effort: it has "high", and this start has "low"'),
        (("--llm", "claude-opus-5-5"), "llm: it has"),
        (("--episodes", "3"), "episodes: it has 2, and this start has 3"),
        (("--tasks", "A", "B"), 'tasks: it has ["A"]'),
        (("--default-layouts",), "init_pose_noise: it has [0.05, 10.0]"),
        (("--action-space", "abs_ik"), 'action_space: it has "joint"'),
        (("--seed", "1"), "seed: it has 0"),
        (("--billing", "api"), "session.billing: it has"),
        (("--send-on",), 'session.send_on: it has "", and this start has "The episode is still'),
        (("--session-minutes", "5"), "session_minutes: it has 90.0"),
        (("--engine", "world"), "engine.command: it has"),
        (("--robolab-commit", "c" * 40), "robolab.commit: it has"),
        (("--roboglot-commit", "c" * 40), "roboglot.commit: it has"),
    ):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-of-somebody")
        assert what in refused(*flags), flags
    # and so is one where nothing on the command line says that something changed
    other = field.folder / "other.md"
    other.write_text("Another prompt.\n", "utf-8")
    assert "prompt_sha256: it has" in refused("--pilot-prompt", str(other))
    with monkeypatch.context() as patch:
        patch.setattr(cli, "claude_version", lambda _claude: "2.1.400")
        assert f'claude_code: it has "{VERSION}"' in refused()
    with monkeypatch.context() as patch:
        patch.setattr(experiments.Code, "hash", lambda _self: "f" * 64)
        assert "roboglot.code_sha256: it has" in refused()
    with monkeypatch.context() as patch:
        patch.setattr(cli, "installed", lambda: {**experiments.installed(), "mcp": "9.9.9"})
        assert 'and this start has "9.9.9"' in (said := refused())
        assert "python.packages.mcp: it has" in said
    # one runner at a time, and none past a stop file somebody left
    with Experiment(field.experiment).held():
        assert "another runner is flying" in refused()
    (field.experiment / "stop").write_text("", "utf-8")
    assert "delete it to go on" in refused()
    (field.experiment / "stop").unlink()
    # a runner killed before it had kept its prompt is started again by the same words
    kept = Experiment(field.experiment).prompt
    kept.unlink()
    assert "prompt_sha256: it has" in refused()
    assert cli.main(field.first("--tasks", "A")) == DONE
    assert kept.read_text("utf-8") == field.prompt.read_text("utf-8")
    # a file that was changed by hand is not what was frozen
    path = field.experiment / "experiment.json"
    path.write_text(path.read_text("utf-8").replace('"high"', '"low"'), "utf-8")
    assert "was changed after it was frozen" in refused()


def test_a_run_that_can_be_an_entry_is_not_called_practice(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """And practice that is an entry in all but its name stays what it was called."""
    monkeypatch.setattr(cli, "claude_version", lambda _claude: VERSION)
    monkeypatch.setattr(cli, "_fly", lambda *_: DONE)
    monkeypatch.setattr(pack, "not_for_the_form", lambda _frozen: [])
    flags = field.first("--tasks", "A")
    flags.remove("--practice")
    assert cli.main(flags) == DONE
    assert "practice" not in capsys.readouterr().out
    assert Experiment.load(field.experiment).frozen["practice"] is False
    assert cli.main(field.again("--practice")) == REFUSED
    assert "practice: it has false, and this start has true" in capsys.readouterr().err
    field.experiment = field.folder / "another"
    assert cli.main(field.first("--tasks", "A")) == DONE
    assert "because it was called so" in capsys.readouterr().out
    assert Experiment.load(field.experiment).frozen["practice"] is True


def test_a_part_is_frozen_with_the_run_that_it_is_a_part_of(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whether it can be an entry is asked of the whole run, since a part alone never could."""
    monkeypatch.setattr(cli, "claude_version", lambda _claude: VERSION)
    monkeypatch.setattr(cli, "_fly", lambda *_: DONE)
    asked: list[list[str]] = []

    def an_entry(frozen: dict[str, Any]) -> list[str]:
        asked.append(frozen["tasks"])
        return []

    monkeypatch.setattr(pack, "not_for_the_form", an_entry)
    flags = field.first("--tasks", "A", "B", "C", "--part", "1/2")
    flags.remove("--practice")
    assert cli.main([*flags, "--dry-run"]) == cli.main(flags) == DONE
    assert asked == [["A", "B", "C"]] * 2
    assert "this is part 1 of 2 of a run of 3 tasks: `join` puts" in capsys.readouterr().out
    kept = Experiment.load(field.experiment).frozen
    assert kept["tasks"] == ["A", "C"]
    assert kept["part"] == {"number": 1, "of": 2, "whole": ["A", "B", "C"]}

    # a later start need not say it again, and may say nothing else
    for more in ((), ("--part", "1/2"), ("--tasks", "A", "B", "C")):
        assert cli.main(field.again(*more)) == DONE
    assert "`join`" not in capsys.readouterr().out, "it is said once"
    for more, what in (
        (("--part", "2/2"), "part.number: it has 1, and this start has 2"),
        (("--part", "1/3"), "part.of: it has 2, and this start has 3"),
        (("--tasks", "A", "C"), 'part.whole: it has ["A", "B", "C"]'),
    ):
        assert cli.main(field.again(*more)) == REFUSED
        assert what in capsys.readouterr().err
    assert cli.main(["status", str(field.experiment)]) == DONE
    assert "part         1 of 2 of a run of 3 tasks, which `join`" in capsys.readouterr().out

    # and what was begun whole is never made a part of something
    field.experiment = field.folder / "whole"
    assert cli.main(field.first("--tasks", "A", "B", "C")) == DONE
    assert "part" not in Experiment.load(field.experiment).frozen
    assert cli.main(field.again("--part", "1/2")) == REFUSED
    assert "part: it has " in capsys.readouterr().err


def test_a_part_of_a_draw_is_cut_from_what_was_drawn(
    field: Field, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "claude_version", lambda _claude: VERSION)
    monkeypatch.setattr(cli, "_fly", lambda *_: DONE)
    named = [f"Task{n}" for n in range(9)]
    drawn = experiments.draw(named, 7, 5)
    flags = ["--tasks", *named, "--task-shuffle-seed", "7", "--task-draw", "5"]
    found = []
    for number in (1, 2):
        field.experiment = field.folder / str(number)
        assert cli.main(field.first(*flags, "--part", f"{number}/2")) == DONE
        found.append(Experiment.load(field.experiment).tasks)
    assert found == [drawn[0::2], drawn[1::2]]
    capsys.readouterr()
    assert cli.main(["status", str(field.experiment)]) == DONE
    assert "tasks        5 of the 9 named, drawn by the seed 7\n" in capsys.readouterr().out


@pytest.mark.parametrize("said", ["3/2", "0/2", "1/1", "1", "1/", "x/2", "-1/2"])
def test_what_is_no_part_is_refused(
    field: Field, capsys: pytest.CaptureFixture[str], said: str
) -> None:
    with pytest.raises(SystemExit):
        cli.main(field.first("--tasks", "A", "B", f"--part={said}"))
    assert f"{said} is no part: 1/2 is the first of two" in capsys.readouterr().err
    assert cli.main(field.first("--tasks", "A", "B", "--part", "3/3")) == REFUSED
    assert "part 3 of 3 has no task: there are 2 in all" in capsys.readouterr().err
    assert not field.experiment.exists()


@pytest.mark.parametrize(
    ("code", "printed", "cards"),
    [
        (0, b"Card A, 49140 MiB, 570.1\r\nCard B, 24564 MiB, 570.1\r\n", 2),
        (9, b"NVIDIA-SMI has failed because it could not talk to the driver.\n", 0),
        (None, b"", 0),
    ],
)
def test_a_runner_says_what_computer_it_runs_on(
    monkeypatch: pytest.MonkeyPatch, code: int | None, printed: bytes, cards: int
) -> None:
    def run(command: list[str], **_: Any) -> Any:
        assert command[0] == "nvidia-smi"
        if code is None:
            raise FileNotFoundError(command[0])
        return subprocess.CompletedProcess(command, code, printed, b"")

    monkeypatch.setattr(subprocess, "run", run)
    said = experiments.this_computer()
    assert said["machine"].startswith(socket.gethostname())
    assert said["cards"] == ["Card A, 49140 MiB, 570.1", "Card B, 24564 MiB, 570.1"][:cards]


def test_machines_made_from_one_image_are_two_computers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As GitHub's are: their name and the number of their Linux are the same on every one."""
    no_card = subprocess.CompletedProcess([], 9, b"", b"")
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: no_card)

    def called(folder: str, **addresses: str) -> str:
        root = tmp_path / folder
        (root / "etc").mkdir(parents=True)
        (root / "etc" / "machine-id").write_text("0123456789abcdef" * 2 + "\n")
        for card, address in addresses.items():
            there = root / "sys" / "class" / "net" / card
            there.mkdir(parents=True)
            (there / "address").write_text(address + "\n")
            if card.startswith("eth"):  # only a card has a device behind it
                (there / "device").mkdir()
        monkeypatch.setattr(experiments, "_ROOT", root)
        return str(experiments.this_computer()["machine"])

    one = called("one", eth0="7c:1e:52:00:00:01")
    other = called("other", eth0="7c:1e:52:00:00:02")
    assert one != other
    assert one[:-6] == other[:-6] == socket.gethostname() + "-"
    # what Docker sets up beside the card is another one after a start of the machine
    assert called("again", eth0="7c:1e:52:00:00:01", docker0="02:42:00:00:00:03") == one


OF_ONE_COMMIT = {"robolab": "b" * 40, "roboglot": "a" * 12}


@pytest.mark.parametrize(
    ("versions", "words"),
    [
        (OF_ONE_COMMIT, ""),
        ({"robolab": "unknown", "python": "3.11"}, ""),
        (
            {**OF_ONE_COMMIT, "robolab": "b" * 40 + " with changes"},
            f"the engine's RoboLab is at {'b' * 40}+changes, and no commit has those",
        ),
        (
            {**OF_ONE_COMMIT, "roboglot": "c" * 40},
            f"the engine has Roboglot at {'c' * 40}, and this runner is at {'a' * 40}",
        ),
        (
            {**OF_ONE_COMMIT, "roboglot": "a" * 40 + " with changes"},
            f"the engine has Roboglot at {'a' * 40}+changes, and this runner",
        ),
    ],
)
def test_an_engine_of_other_code_flies_no_entry_and_practice_with_a_warning(
    sims: Callable[..., Sim], versions: dict[str, str], words: str
) -> None:
    for practice in (False, True):
        sim = sims(tasks=["A", "B"], plans=[[None, "win"]], practice=practice)
        sim.versions = versions
        flies = practice or not words
        assert sim.fly() == (DONE if flies else WRONG)
        assert len(sim.sessions) == (4 if flies else 0)
        said = [line for line in sim.said if words and words in line]
        if words and practice:  # two engines, and one line of it
            assert len(said) == 1
            assert "practice, since the engine" in said[0]
        elif words:
            assert "can be no entry for the leaderboard's form" in said[0]


def test_code_that_changes_under_a_run_stops_it(sims: Callable[..., Sim]) -> None:
    sim = sims(plans=[[None, "win"]])
    fine = iter(["", "it changed"])
    new = Runner.__init__

    def init(self: Runner, *given: Any, **more: Any) -> None:
        new(self, *given, **more, changed=lambda: next(fine))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Runner, "__init__", init)
        assert sim.fly() == WRONG
    assert len(sim.sessions) == 1
    assert sim.events("runner_end")[0]["why"] == "it changed"


# ── pack ──────────────────────────────────────────────────────────────────────────────────────


def test_pack_names_every_row_that_is_at_fault(sims: Callable[..., Sim], tmp_path: Path) -> None:
    sim = sims(tasks=["A", "B"], episodes=4, plans=[[None, "act", "win"]])
    assert sim.fly() == DONE
    out = tmp_path / "out"
    timing_of = sim.experiment.root / "slots" / "0"
    for task in "AB":
        (timing_of / task / "farend-1.jsonl").write_text("", "utf-8")
    assert pack.pack(sim.experiment, out, {"sim_gpu": "a GPU"})["numbers"]["successes"] == 8
    assert "a GPU" in (out / "form.md").read_text("utf-8")
    with pytest.raises(Refusal, match="is not empty"):
        pack.pack(sim.experiment, out, {})

    path = timing_of / "A" / "output" / results.NAME
    lines = path.read_text("utf-8").splitlines()
    turned = json.loads(lines[2])
    turned["success"] = False
    extra = {**json.loads(lines[3]), "run": 7, "episode": 7}
    # run 0 twice, run 1 gone, run 2's verdict turned over, and one that nobody asked for
    kept = [lines[0], lines[0], json.dumps(turned), lines[3], json.dumps(extra)]
    path.write_text("\n".join(kept) + "\n", "utf-8")
    faults = pack.check(sim.experiment).faults
    assert faults == [
        "A run 7: it has a row and nobody asked for it",
        "A run 0: it has 2 rows",
        "A run 1: the ledger has its verdict and its row is gone",
        "A run 2: its row is not the one the ledger read its verdict from",
        "A run 2: its row says success False and the ledger True",
    ]
    nowhere = tmp_path / "nowhere"
    with pytest.raises(Refusal, match="5 faults") as refused:
        pack.pack(sim.experiment, nowhere, {}, rehearsal=True)
    assert "A run 1: the ledger has its verdict" in str(refused.value)
    assert not nowhere.exists()


def test_pack_refuses_what_is_half_flown_or_flown_two_ways(sims: Callable[..., Sim]) -> None:
    sim = sims(tasks=["A", "B"], plans=[[None, "win"]])
    assert sim.fly(max_sessions=1) == STOPPED
    faults = pack.check(sim.experiment).faults
    assert "A run 1: it has no row, and the ledger says it is open" in faults
    assert "B: none of its 2 runs was flown" in faults
    assert sim.fly() == DONE
    sim.check()
    ledger = sim.experiment.ledger
    whole = ledger.read_text("utf-8")
    ledger.write_text(whole.replace('"isaac":"1"', '"isaac":"2"', 1), "utf-8")
    assert any("2 sets of versions" in f for f in pack.check(sim.experiment).faults)
    first, second = (e["session"] for e in sim.events("begin")[:2])
    ledger.write_text(whole.replace(second, first), "utf-8")
    assert f"session {first} flew 2 episodes" in pack.check(sim.experiment).faults


def test_a_row_without_a_verdict_stops_nothing_and_is_named_everywhere(
    sims: Callable[..., Sim], tmp_path: Path
) -> None:
    """One such row once stopped the runner, and every start after it, and no pack could be
    written (22 December 2026)."""
    sim = sims(
        episodes=3, faults=("gives no verdict",), plans=[[None, "act", "act"], [None, "win"]]
    )
    assert sim.fly(max_sessions=2) == STOPPED
    assert any("no verdict in its row" in line for line in sim.said)
    assert sim.fly() == DONE
    sim.check()
    flights = [sim.flight(run) for run in range(3)]
    assert [(f.success, f.no_verdict) for f in flights] == [
        (False, True),
        (True, False),
        (True, False),
    ]
    said = statuses.survey(sim.experiment)
    assert (said["episodes"]["successes"], said["no_verdict"]) == (2, ["A run 0"])
    text = "\n".join(statuses.table(said))
    assert "no verdict   1 row, counted as failures as RoboLab counts them: A run 0" in text
    assert timing.measure(sim.experiment)["episodes_without"] == 3  # no far end's log is here

    out = tmp_path / "out"
    numbers = pack.pack(sim.experiment, out, {})["numbers"]
    assert (numbers["successes"], numbers["rows_without_a_verdict"]) == (2, ["A run 0"])
    kept = [json.loads(line) for line in (out / "output" / results.NAME).open("rb")]
    assert [row["success"] for row in kept] == [None, True, True]
    assert json.loads((out / "output" / "results.json").read_text("utf-8"))["failure"] == ["AEnv_0"]
    form = (out / "form.md").read_text("utf-8")
    assert "1 row with no verdict, as RoboLab wrote them (`success: null`): A run 0" in form


def test_the_terminal_says_what_was_packed_and_that_practice_is_not_to_be_sent(
    sims: Callable[..., Sim],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What is packed without `--rehearsal` can be practice all the same."""
    tasks = ["A", "B", "C"]
    sim = sims(tasks=tasks, episodes=1, plans=[[None, "win"], [None, "act"]], practice=True)
    assert sim.fly() == DONE
    root, out = str(sim.experiment.root), tmp_path / "out"
    assert cli.main(["pack", root, str(out), "--groups", "7:2"]) == REFUSED
    assert "each of its tasks has to be in one of them" in capsys.readouterr().err
    assert not out.exists()

    assert cli.main(["pack", root, str(out), "--groups", "7:2,1"]) == DONE
    said = capsys.readouterr().out.splitlines()
    first = experiments.draw(tasks, 7, 2)
    assert said[:3] == [
        "1 of 3 episodes succeeded",
        f"tasks 1 to 2: {first.count('A')} of 2",
        f"tasks 3 to 3: {1 - first.count('A')} of 1",
    ]
    bare = (
        "3 of 3 episodes lack one of RoboLab's two videos, or it breaks off: "
        "AEnv run 0, BEnv run 0, CEnv run 0"
    )
    assert said[3] == bare
    assert len(said) == 5
    assert said[4].startswith(f"packed into {out}, and it is not to be sent: ")
    assert "it flies 3 tasks, and the benchmark has 120; " in said[4]
    assert "it was called practice as it began, by --practice" in said[4]

    monkeypatch.setattr(pack, "_practice", lambda *_: [])  # as if it were an entry
    assert cli.main(["pack", root, str(tmp_path / "entry")]) == DONE
    assert capsys.readouterr().out.splitlines() == [
        "1 of 3 episodes succeeded",
        bare,
        f"packed into {tmp_path / 'entry'}: read form.md there before anything is sent",
    ]


def test_an_experiment_that_may_not_be_sent(sims: Callable[..., Sim]) -> None:
    commits = {
        "roboglot": {"version": "0.37.0", "commit": "a" * 40 + "+changes", "code_sha256": ""},
        "robolab": {"commit": ""},
    }
    sim = sims(plans=[[None, "win"]], **commits)
    assert sim.fly() == DONE
    ledger = sim.experiment.ledger
    ledger.write_text(ledger.read_text("utf-8").replace('"robolab"', '"world"'), "utf-8")
    assert pack.check(sim.experiment).unfit == [
        "it was flown in the small world of this package and not in RoboLab",
        "Roboglot was flown with changes its commit aaaaaaaaaaaa does not have",
        "experiment.json does not say RoboLab's commit",
    ]


# ── probe ─────────────────────────────────────────────────────────────────────────────────────


def test_probe_says_whether_a_session_may_fly(
    field: Field, capsys: pytest.CaptureFixture[str]
) -> None:
    """And whether a pilot can be sent on in it, where that is asked for: it is asked for its word
    twice then, and the turns it took and what they opened with are told."""
    tools = [f"mcp__robot__{name}" for name in pilot.OFFERED]
    more = {"tools": [*tools, "Bash"]}
    well, on = "this session may fly", ["--send-on"]
    for plan, flags, code, words, asked in (
        ({}, [], DONE, (well,), 1),
        ({}, on, DONE, (well, "2 in one process, with 2 opening events"), 2),
        ({"opens_once": True}, on, DONE, (well, "2 in one process, with 1 opening"), 2),
        ({"leaves": True}, on, WRONG, ("MAY NOT FLY", "left after its first turn"), 1),
        ({"opens": more}, [], WRONG, ("it has tools that are not the robot's: Bash",), 1),
        (
            {"steps": [["llm", "claude-haiku-5-5"], ["think", 0.1]]},
            [],
            WRONG,
            ("MAY NOT FLY", f"claude-haiku-5-5 answered in place of {LLM}"),
            1,
        ),
    ):
        field.script.write_text(json.dumps({"sessions": [plan]}), "utf-8")
        record = field.folder / "probe"
        started = ["probe", *field.session_flags(), "--folder", str(record), *flags]
        assert cli.main(started) == code
        said = capsys.readouterr().out
        for one in (*words, VERSION):
            assert one in said, said
        if code == DONE:  # one that was refused may have come to its first account or not
            assert "counted by the session's own account" in said
        [*_, call] = field.calls()
        assert call["told"] == [probe.ASK] * asked
        assert not list((record / "air").iterdir())
