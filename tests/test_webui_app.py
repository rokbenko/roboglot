"""The page itself, driven headlessly through Streamlit's AppTest: its screens, its token, and a
goal, a chat and a Stop run through it end to end (`roboglot.webui.app`).

Skipped where Streamlit is not installed, which is every job of CI's test matrix: the CI job `ui`
installs the extra and runs this file."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

from roboglot.webui import jobs, launch, state, widgets
from tests.test_front_run import _gated_glot

APP = str(Path(__file__).resolve().parents[1] / "roboglot" / "webui" / "app.py")
SCREENS = ("setup", "goal", "chat", "history", "robots", "memory", "policies")


def test_setup_keeps_the_llm_a_setup_saved_before_the_rename_chose(page: Path) -> None:
    """Setup is where the page opens. It wrote the vendor's first LLM over a choice saved under
    the picker's old name, so the next goal or chat would have billed that LLM, with nothing
    said. The LLM here is the vendor's second, since the first would pass by accident."""
    from roboglot.webui import catalog

    chosen = [llm.id for llm in catalog.llms("anthropic")][1]
    saved = {"_vendor": "anthropic", "_model": chosen, "llm": f"anthropic:{chosen}"}
    path = page / state.SETUP_FILE
    path.write_text(json.dumps(saved), encoding="utf-8")
    state.setup(path)
    _screen("setup")
    assert state.setup().get("llm") == f"anthropic:{chosen}"


def test_history_says_turns_of_a_run_that_asked_no_llm() -> None:
    from roboglot.webui.screens.history import _caption

    run = {"outcome": "success", "steps": 3, "llm_calls": 5, "wall_s": 0.4, "cost_usd": 0.0}
    assert _caption({**run, "provider": "vla"}) == (
        "outcome success · steps 3 · turns 5 · wall_s 0.4 · cost_usd 0.0"
    )
    assert _caption({**run, "provider": "fake"}) == (
        "outcome success · steps 3 · llm_calls 5 · wall_s 0.4 · cost_usd 0.0"
    )


@pytest.fixture(autouse=True)
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A page of its own for every test: its working folder, its setup and its job table."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(state, "_SETUP", None)
    monkeypatch.setattr(jobs, "_TABLE", None)
    monkeypatch.setattr(widgets, "_RENDERED", {})
    monkeypatch.setattr(
        launch,
        "CONFIG",
        launch.Config(
            folder=tmp_path,
            bind="127.0.0.1",
            port=8501,
            token=None,
            urls=("http://127.0.0.1:8501",),
        ),
    )
    yield tmp_path
    if jobs._TABLE is not None:
        for job in jobs._TABLE.running():
            job.shutdown(stop_grace_s=10, end_grace_s=10)


def run_screen(name: str) -> None:
    import importlib

    from roboglot.webui import widgets

    widgets.style()
    widgets.sync()
    importlib.import_module(f"roboglot.webui.screens.{name}").screen()
    widgets.floating_stop()


def _screen(name: str) -> AppTest:
    at = AppTest.from_function(run_screen, args=(name,), default_timeout=120)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _until(at: AppTest, done: Any, within_s: float = 90) -> None:
    """Draw the screen again until `done()`: what a fragment polling every half second does."""
    deadline = time.monotonic() + within_s
    while not done():
        assert time.monotonic() < deadline, "it never came"
        time.sleep(0.3)
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]


@pytest.mark.parametrize("name", SCREENS)
def test_every_screen_draws_without_an_error(name: str) -> None:
    _screen(name)


def test_the_page_asks_for_its_token_and_takes_it_from_the_address(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        launch,
        "CONFIG",
        launch.Config(folder=tmp_path, bind="0.0.0.0", port=8501, token="s3cret", urls=()),
    )
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert [e.value for e in at.error] and "needs its token" in at.error[0].value
    assert not at.button and not at.selectbox, "nothing but the refusal is drawn"
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["token"] = "wrong"
    at.run()
    assert "needs its token" in at.error[0].value
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["token"] = "s3cret"
    at.run()
    assert not at.error and [t.value for t in at.title] == ["Setup"]
    at.query_params.clear()  # what a page switch does to the address
    at.run()
    assert at.query_params["token"] == "s3cret", "put back, for a refresh or a lapsed session"
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["token"] = "s3crët"
    at.run()
    assert not at.exception, "a token that is not ASCII is refused, not raised"
    assert "needs its token" in at.error[0].value


def test_the_sidebar_gives_a_phone_the_address_with_its_token_and_says_how_on_loopback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    (shown,) = [e for e in at.sidebar.expander if e.label == "Open on your phone"]
    assert "start it with roboglot ui --bind 0.0.0.0" in " ".join(c.value for c in shown.caption)
    address = "http://192.168.1.23:8501/?token=s3cret"
    monkeypatch.setattr(
        launch,
        "CONFIG",
        launch.Config(folder=tmp_path, bind="0.0.0.0", port=8501, token="s3cret", urls=(address,)),
    )
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["token"] = "s3cret"
    at.run()
    (shown,) = [e for e in at.sidebar.expander if e.label == "Open on your phone"]
    assert [c.value for c in shown.code] == [address]


def test_the_qr_code_a_phone_scans_reads_back_as_the_address() -> None:
    import cv2
    import numpy as np

    address = "http://192.168.1.23:8501/?token=s3cret"
    picture = np.array(launch.qr_image(address).convert("L"))
    read, _points, _code = cv2.QRCodeDetector().detectAndDecode(picture)
    assert read == address


def test_an_ended_run_shows_the_last_frame_it_saved_and_its_folder_under_the_page(
    page: Path,
) -> None:
    """The stream keeps its pace by dropping frames, and a fast run's last ones go: once the
    run has ended, the picture is the last one it saved."""
    frames = page / "runs" / "r1" / "frames"
    frames.mkdir(parents=True)
    for name in ("0000.png", "0003.png", "0001.png"):
        (frames / name).write_bytes(b"")
    view = {"end": {"outcome": "success"}, "run_dir": "runs/r1"}
    assert widgets.run_folder(view) == page / "runs" / "r1"
    assert widgets.last_saved_frame(page / "runs" / "r1") == frames / "0003.png"
    assert widgets.last_saved_frame(page / "nothing") is None


def test_two_tabs_drawing_one_run_at_once_draw_each_of_its_lines_once() -> None:
    """Every tab drew a run's steps through one renderer the page kept for the run, with no
    lock, so two tabs drawing it at the same moment fed it the same records twice and the run's
    steps showed those lines twice. Each record is fed once, whichever tab gets to it first. The
    two are made to read the run at the same moment: the newest record is handed to each only
    once both are waiting."""
    import threading

    records = [
        {"ev": "event", "kind": "note", "t": 0.0, "data": {"text": f"step {n}"}, "i": n}
        for n in range(3)
    ]
    together: list[threading.Barrier] = []

    def since(index: int) -> list[dict[str, Any]]:
        if together:
            together[0].wait(60)
        return [r for r in records if r["i"] >= index]

    job = SimpleNamespace(id="goal-1", running=True, since=since)
    first = list(widgets.lines(job))
    assert len(first) == 3 and widgets.lines(job) == first, first
    records.append({"ev": "event", "kind": "note", "t": 0.0, "data": {"text": "step 3"}, "i": 3})
    together.append(threading.Barrier(2))
    drawn: dict[str, list[str]] = {}

    def draw(tab: str) -> None:
        drawn[tab] = list(widgets.lines(job))

    readers = [threading.Thread(target=draw, args=(tab,)) for tab in ("one", "two")]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(60)
    together.clear()
    alone = list(widgets.lines(job))  # the run as the next tab to draw it draws it
    assert len(alone) == len(set(alone)) == len(records), alone
    assert drawn == {"one": alone, "two": alone}, drawn


def _steps_of_goal_one() -> None:
    from roboglot.webui import jobs, widgets

    widgets.narration(jobs.table().get("chat-1"), goal=1)


def test_a_tab_opened_later_draws_an_older_goals_steps_as_one_open_all_along_does(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job keeps its newest `EVENTS_KEPT` records and the page the lines they made, so a long
    chat's older goals are drawn from the lines. With lines of each tab's own, a tab opened later
    (a refresh, a phone whose session lapsed, a second device) drew nothing of a goal the first
    tab still showed. The refuter's test, with a session for each tab; the chat has no process."""
    table = jobs.Jobs(cwd=page)
    monkeypatch.setattr(jobs, "_TABLE", table)
    alive = SimpleNamespace(poll=lambda: None, stdin=None)
    chat = jobs.Job(id="chat-1", kind="chat", robot="arm", argv=[], proc=alive)
    table._jobs[chat.id] = chat

    def steps(goal: int, count: int) -> None:
        for n in range(count):
            data = {"text": f"goal {goal} step {n}"}
            note = {"ev": "event", "kind": "note", "t": float(n), "data": data, "goal": goal}
            chat.take(json.dumps(note) + "\n")

    def drawn(at: AppTest) -> list[str]:
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        return [c.value for c in at.code]

    try:
        steps(1, 5)
        all_along = AppTest.from_function(_steps_of_goal_one, default_timeout=60)
        first = drawn(all_along)
        assert first and "goal 1 step 4" in first[0], first
        steps(2, jobs.EVENTS_KEPT)
        assert drawn(all_along) == first
        later = drawn(AppTest.from_function(_steps_of_goal_one, default_timeout=60))
        assert later == first, f"the tab opened later draws {later} of goal 1"
    finally:
        table._jobs.clear()  # nothing for the fixture to shut down


def test_a_paid_endpoint_starts_only_once_its_box_is_ticked_and_then_with_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The box is the page's question, so the command it sends answers its own with --yes:
    with no terminal, `policy endpoint up` asks nothing and refuses without it."""
    sent: list[list[str]] = []
    started: list[tuple[str, list[str]]] = []

    def run_command(argv: list[str], **_kw: Any) -> Any:
        sent.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="", stderr="")  # no endpoint recorded

    def start(_table: Any, kind: str, args: list[str], **_kw: Any) -> Any:
        started.append((kind, list(args)))
        raise RuntimeError("not started here")

    monkeypatch.setattr(jobs, "run_command", run_command)
    monkeypatch.setattr(jobs.Jobs, "start", start)
    at = _screen("policies")
    next(t for t in at.text_input if t.label == "Name").input("arm-act").run()
    next(t for t in at.text_input if t.label == "Policy, REPO@REVISION").input("o/act@abc").run()

    def endpoint_start() -> Any:  # the local server's form has a Start it of its own
        return next(b for b in at.button if b.label == "Start it" and not b.form_id)

    assert endpoint_start().disabled, "not until the box is ticked"
    at.checkbox[0].check().run()
    endpoint_start().click().run()
    assert not [argv for argv in sent if argv[:3] == ["policy", "endpoint", "up"]]
    (kind, up), *_ = [(k, a) for k, a in started if a[:3] == ["policy", "endpoint", "up"]]
    assert kind == "command", "a job, watched from the screen, which never waits on it"
    assert up[3:] == [
        "arm-act",
        "--policy",
        "o/act@abc",
        "--instance",
        "nvidia-l4",
        "--region",
        "us-east-1",
        "--yes",
    ]


def test_no_screen_waits_on_a_command_on_the_thread_its_stop_is_pressed_on(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streamlit runs a tab's script, its fragments and its buttons' callbacks on one thread,
    and acts on a press only between two of the script's own calls. The screens ran their
    commands to the end on that thread: the endpoint list, pause and delete, a policy server's
    check and its Stop it, a robot's add and remove, discovery, a memory's show, add and clear,
    and a task file's validation, so the floating Stop pressed meanwhile waited for the command,
    up to two minutes. AppTest cannot press while a command runs, so the test records the thread
    each command, each `Job.stop` and each `Job.shutdown` ran on, against the threads the
    screens were drawn on."""
    import os
    import threading

    import streamlit as st

    from roboglot.registry import ENV_DIR, Registry, RobotEntry
    from tests.test_webui_jobs import _fake

    drawn_on: list[threading.Thread] = []
    real_sync = widgets.sync

    def sync() -> None:
        drawn_on.append(threading.current_thread())
        real_sync()

    ran: list[tuple[threading.Thread, list[str]]] = []

    def run_command(argv: list[str], **_kw: Any) -> Any:
        ran.append((threading.current_thread(), list(argv)))
        listed = argv[:3] == ["policy", "endpoint", "list"]
        row = json.dumps({"name": "arm-act", "state": "running"}) if listed else ""
        return SimpleNamespace(returncode=0, stdout=row, stderr="")

    stopped: list[threading.Thread] = []
    shut: list[threading.Thread] = []
    real_stop, real_shutdown = jobs.Job.stop, jobs.Job.shutdown

    def stop(self: Any, **kw: Any) -> bool:
        stopped.append(threading.current_thread())
        return real_stop(self, **kw)

    def shutdown(self: Any, **kw: Any) -> None:
        shut.append(threading.current_thread())
        real_shutdown(self, **kw)

    upload = SimpleNamespace(name="mine.glot", getvalue=lambda: b"---\nname: mine\n---\nwave\n")
    monkeypatch.setattr(widgets, "sync", sync)
    monkeypatch.setattr(jobs, "run_command", run_command)
    monkeypatch.setattr(jobs.Job, "stop", stop)
    monkeypatch.setattr(jobs.Job, "shutdown", shutdown)
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: upload)
    Registry(os.environ[ENV_DIR]).add_robot(RobotEntry(name="arm-01", spec="lerobot:mock"))
    state.setup().set("robot", "microduck:mock")
    table = jobs.Jobs(cwd=page, spawn=_fake(page, "listening"))
    monkeypatch.setattr(jobs, "_TABLE", table)
    for name, value in (("_task", "file"), ("_file_from", "upload")):
        state.setup().set(name, value)
    _screen("goal")  # its form, and the task file's check, only while no goal runs
    goal = table.start("goal", ["run", "hello-world"], robot="microduck:mock")
    server = table.start("policy", ["policy", "serve", "--port", "9875"], front=False)
    try:
        at = _screen("policies")
        _until(at, lambda: any(b.label == "Pause it" for b in at.button))
        for label in ("Pause it", "Yes, delete arm-act", "Check it", "Stop it"):
            next(b for b in at.button if b.label == label).click().run()
        at = _screen("robots")
        next(b for b in at.button if b.label == "Yes, forget arm-01").click().run()
        next(t for t in at.text_input if t.label == "Name").input("arm-02").run()
        next(b for b in at.button if b.label == "Register it").click().run()
        at = _screen("memory")
        next(t for t in at.text_input if t.label == "A note to keep").input("by the door")
        next(b for b in at.button if b.label == "Keep it").click().run()
        next(b for b in at.button if b.label == "Yes, clear microduck:mock").click().run()
        at.button(key="roboglot-stop-press").click().run()
        assert server.wait(30), "Stop it never ended the policy server"
        wanted = [
            ["policy", "endpoint", "pause"],
            ["policy", "endpoint", "delete"],
            ["policy", "check", "--policy-url"],
            ["robot", "remove", "arm-01"],
            ["robot", "add", "arm-02"],
            ["validate"],
            ["memory", "show", "--robot"],
            ["memory", "add", "by the door"],
            ["memory", "clear", "--robot"],
        ]

        def missing() -> list[list[str]]:
            return [w for w in wanted if not any(a[: len(w)] == w for _t, a in ran)]

        deadline = time.monotonic() + 90  # a bound on a wait, never a figure the test checks
        while missing() and time.monotonic() < deadline:
            time.sleep(0.3)
            at.run()
        assert not missing(), f"never ran: {missing()}; ran: {[a[:4] for _t, a in ran]}"
    finally:
        for job in (goal, server):
            job.end_input()
            job.wait(30)
    assert stopped and shut, "the Stop reached no run, or Stop it no server"
    on_the_script_thread = [a[:4] for t, a in ran if any(t is d for d in drawn_on)]
    assert not on_the_script_thread, f"commands a Stop would wait on: {on_the_script_thread}"
    waited = [t.name for t in shut if any(t is d for d in drawn_on)]
    assert not waited, f"a server's Stop it ended it on the thread a Stop needs: {waited}"


def run_chosen_screen() -> None:
    import importlib

    import streamlit as st

    from roboglot.webui import widgets

    widgets.sync()
    importlib.import_module(f"roboglot.webui.screens.{st.session_state['_which']}").screen()


def test_the_memory_screen_reads_a_robots_memory_again_only_when_it_may_have_changed(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Memory screen started a whole `roboglot memory show` each time it was drawn, any
    widget's change included. It reads again when the screen is opened, when another robot is
    picked, when a note is kept or the notes are cleared, when a run on the page has said
    something, since its pilot may have kept a note, and after a reading that failed. A stand-in
    for the command counts the readings, and the notes drawn are the newest every time."""
    import os

    from roboglot.registry import ENV_DIR, Registry, RobotEntry

    kept: list[str] = ["first"]
    works = [True]
    read: list[str] = []

    def run_command(argv: list[str], **_kw: Any) -> Any:
        if argv[1] == "show":
            read.append(argv[3])
            rows = "\n".join(json.dumps({"text": note}) for note in kept)
            return SimpleNamespace(returncode=int(not works[0]), stdout=rows, stderr="")
        kept.append(argv[2]) if argv[1] == "add" else kept.clear()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jobs, "run_command", run_command)
    Registry(os.environ[ENV_DIR]).add_robot(RobotEntry(name="arm-01", spec="lerobot:mock"))
    state.setup().set("robot", "microduck:mock")
    table = jobs.Jobs(cwd=page)
    monkeypatch.setattr(jobs, "_TABLE", table)
    proc = SimpleNamespace(poll=lambda: 0, stdin=None, stdout=None, stderr=None)
    goal = jobs.Job(id="goal-9", kind="goal", robot=None, argv=[], proc=proc)
    table._jobs[goal.id] = goal
    at = AppTest.from_function(run_chosen_screen, default_timeout=120)
    at.session_state["_which"] = "memory"

    def drawn(notes: list[str], readings: int) -> None:
        """`notes` come to be drawn, after `readings` readings, and drawing again adds none."""
        at.run()
        _until(
            at, lambda: [list(d.value["text"]) for d in at.dataframe] == ([notes] if notes else [])
        )
        for _ in range(3):
            at.run()
        assert len(read) == readings, read

    drawn(["first"], 1)
    next(t for t in at.text_input if t.label == "A note to keep").input("second")
    next(b for b in at.button if b.label == "Keep it").click().run()
    drawn(["first", "second"], 2)
    kept.append("the pilot's")
    goal.seen += 1
    drawn(["first", "second", "the pilot's"], 3)
    kept.append("a terminal's")
    at.session_state["_which"] = "chat"
    at.run()
    at.session_state["_which"] = "memory"
    drawn(["first", "second", "the pilot's", "a terminal's"], 4)
    next(s for s in at.selectbox if s.label == "Robot").select("arm-01").run()
    drawn(["first", "second", "the pilot's", "a terminal's"], 5)
    assert read[-1] == "arm-01"
    next(b for b in at.button if b.label == "Yes, clear arm-01").click().run()
    drawn([], 6)
    works[0] = False
    goal.seen += 1
    at.run()
    _until(at, lambda: bool(at.error))
    works[0] = True
    _until(at, lambda: not at.error)


def test_setup_says_before_a_check_that_connecting_the_arm_drops_its_torque() -> None:
    """The check is `roboglot robot list --probe` for one robot, and the arm's connect takes torque
    off every motor for a moment: an arm holding itself up can drop."""
    for name, value in (("_robot_from", "adapter"), ("_adapter", "lerobot"), ("_backend", "real")):
        state.setup().set(name, value)
    at = _screen("setup")
    warned = [w.value for w in at.warning if "torque off every motor" in w.value]
    assert warned, [w.value for w in at.warning]
    assert any(b.label == "Check the connection" for b in at.button)


def _silent(_argv: list[str], *, cwd: Path, env: dict[str, str], **_kw: Any) -> Any:
    """A check that never answers: it says nothing and hears nothing, as a probe whose close
    waits on a peer, or whose port open blocks, does."""
    import subprocess
    import sys

    return subprocess.Popen(
        [sys.executable, "-c", "import time\nwhile True:\n    time.sleep(1)"],
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def test_a_check_from_the_robots_screen_is_drawn_there_and_ended_at_its_deadline(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check it on the Robots screen started a check and drew nothing more of it, and only
    Setup's fragment, in the tab that started a check, ended one that took too long. A check
    that never answered held its robot, so every Run on it was refused as busy until the page
    restarted, with nothing on any screen to end it. The Robots screen draws its check now, and
    the table ends it at its deadline on its own clock, which this test moves."""
    import os

    from roboglot.registry import ENV_DIR, Registry, RobotEntry
    from roboglot.webui import catalog

    monkeypatch.setattr(jobs, "PROBE_END_GRACE_S", 0.0)
    now = [1000.0]
    table = jobs.Jobs(cwd=page, spawn=_silent, clock=lambda: now[0])
    monkeypatch.setattr(jobs, "_TABLE", table)
    Registry(os.environ[ENV_DIR]).add_robot(
        RobotEntry(name="arm-01", spec="lerobot:real", address="COM3")
    )
    at = _screen("robots")
    next(b for b in at.button if b.label == "Check it").click().run()
    (check,) = [j for j in table.all() if j.kind == "probe"]
    shown = [c.value for c in at.caption]
    assert "Checking: connecting, asking how it is, and closing" in shown, shown
    now[0] += jobs.PROBE_WAIT_S
    assert table.end_overdue() == [check] and not check.running
    goal = table.start(
        "goal", ["run"], robot="arm-01", holds=catalog.robot_identity("arm-01", None)
    )
    try:
        at.run()
        said = [e.value for e in at.error]
        assert f"the check said nothing within {jobs.PROBE_WAIT_S:g} seconds" in said, said
    finally:
        goal.proc.kill()
        goal.wait(30)


def test_a_check_of_a_registered_robot_opens_what_a_run_would_and_is_held_by_it(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A check of a registered robot sent its name alone, so the check opened the stored port
    while its hold, and the run, took the address typed on Setup: the check answered for one
    port and the run drove another. And the Robots screen's check took Setup's address for
    whichever robot was picked there, so with a goal on the arm at its stored port and another
    address typed on Setup, Check it was let through onto the port the goal drives, where a
    LeRobot connect takes torque off every motor. The check is run here as the page's child runs
    it (`probe.probe` on the request it was started with), opening nothing but a recorder."""
    import os

    from roboglot import registry
    from roboglot.registry import ENV_DIR, Registry, RobotEntry
    from roboglot.webui import catalog, probe
    from tests.test_webui_jobs import _fake

    stored, typed = "COM3", "COM5"
    Registry(os.environ[ENV_DIR]).add_robot(
        RobotEntry(name="arm-01", spec="lerobot:real", address=stored)
    )
    opened: list[str | None] = []

    async def probe_entry(entry: Any, **_kw: Any) -> Any:
        opened.append(entry.address)
        return registry.ProbeResult(True, "ok", 0.0)

    monkeypatch.setattr(registry, "probe_entry", probe_entry)
    table = jobs.Jobs(cwd=page, spawn=_fake(page, "listening"))
    monkeypatch.setattr(jobs, "_TABLE", table)
    for name, value in (
        ("_robot_from", "registered"),
        ("_registered", "arm-01"),
        ("address", typed),
    ):
        state.setup().set(name, value)
    at = _screen("setup")
    next(b for b in at.button if b.label == "Check the connection").click().run()
    (check,) = [j for j in table.all() if j.kind == "probe"]
    check.end_input()
    assert check.wait(30)
    probe.probe(json.loads(check.argv[-1]))
    assert opened == [typed], f"the check opened {opened}, the run would open {typed}"
    assert check.holds == catalog.robot_identity("arm-01", typed)
    goal = table.start("goal", ["run"], robot="arm-01", holds=catalog.robot_identity("arm-01"))
    try:
        at = _screen("robots")
        next(b for b in at.button if b.label == "Check it").click().run()
        let_through = [(j.id, j.holds) for j in table.running() if j.kind == "probe"]
        assert not let_through, f"a check onto the port {goal.id} drives: {let_through}"
        assert [e.value for e in at.error if "busy with goal" in e.value], at.error
    finally:
        goal.end_input()
        goal.wait(30)
        for job in table.running():
            job.end_input()
            job.wait(30)


def test_the_same_as_line_names_only_what_was_chosen_and_a_vla_only_when_chosen() -> None:
    at = _screen("setup")
    lines = [c.value for c in at.code if c.value.startswith("roboglot ")]
    assert lines and not any("--controller" in line for line in lines), lines
    next(s for s in at.selectbox if s.label == "Vendor").select("anthropic").run()
    next(s for s in at.segmented_control if s.label == "Who flies it").set_value("vla").run()
    goal = next(c.value for c in at.code if c.value.startswith("roboglot run"))
    assert "--controller vla" in goal
    assert "--llm" not in goal, "run refuses an LLM's flag beside --controller vla"


def test_quit_at_once_is_offered_for_a_stopped_run_while_a_chat_goes_on(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chat's Stop only brakes, so a chat never stops wanting its button, and a run already
    stopped beside it must still be offered its second press."""
    from tests.test_webui_jobs import _fake, _until

    table = jobs.Jobs(cwd=page, spawn=_fake(page, "listening"))
    monkeypatch.setattr(jobs, "_TABLE", table)
    run = table.start("goal", ["run", "hello-world"], robot="a")
    chat = table.start("chat", ["drive"], robot="b")
    run.stop()
    at = _screen("setup")
    labels = [b.label for b in at.button]
    assert "Stop" in labels and "Quit at once" in labels, labels
    next(b for b in at.button if b.label == "Quit at once").click().run()
    quit_sent = {"op": "stop", "now": True}
    _until(lambda: quit_sent in [x["data"] for x in run.since(0) if x.get("kind") == "got"])
    for job in (run, chat):
        job.end_input()
        job.wait(30)


def test_the_floating_stop_reaches_a_goal_while_a_chat_line_waits_on_a_child_not_yet_reading(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jobs file's test with the floating Stop's real callback, run on a thread of its own
    as a tab's script thread runs it: a chat line longer than a pipe holds, sent to a chat
    whose child is still starting, held the tab that sent it, and the Stop pressed then in any
    tab braked that chat first and waited behind the line, so the goal on another robot was not
    sent its Stop. The refuter's test, its look at the write widened to the job's own writer."""
    import threading

    from tests.support import until
    from tests.test_webui_jobs import _starting, held_in_a_write, more_lines_than_a_pipe_holds
    from tests.test_webui_jobs import _until as soon

    table = jobs.Jobs(cwd=page, spawn=_starting(page))
    monkeypatch.setattr(jobs, "_TABLE", table)
    chat = table.start("chat", ["drive"], robot="arm")
    goal = table.start("goal", ["run", "hello-world"], robot="duck")
    sender = threading.Thread(target=more_lines_than_a_pipe_holds, args=(chat,), daemon=True)
    stopper = threading.Thread(target=widgets._stop_everything, daemon=True)
    try:
        soon(lambda: goal.hello is not None)
        sender.start()
        soon(held_in_a_write)
        stopper.start()
        stopped = {"op": "stop", "now": False}
        until(
            lambda: stopped in [x["data"] for x in goal.since(0) if x.get("kind") == "got"],
            within_s=30.0,
            every_s=0.05,
            what="the goal on the other robot to be sent its Stop",
        )
        assert goal.stop_sent
        for thread in (sender, stopper):
            thread.join(30)
            assert not thread.is_alive(), "a tab's thread waits on the chat's child"
    finally:
        (page / "go").write_text("go", encoding="utf-8")
        sender.join(30)
        stopper.join(30)
        for job in (chat, goal):
            job.end_input()
            job.wait(30)


def test_a_chat_under_a_vla_pilot_is_drive_flying_it(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """drive takes a VLA pilot, so a chat under one starts, and says which: Chat refused it while
    a chat started under one would have been flown by whatever LLM the environment named."""
    from tests.test_webui_jobs import _fake

    table = jobs.Jobs(cwd=page, spawn=_fake(page, "listening"))
    monkeypatch.setattr(jobs, "_TABLE", table)
    for name, value in (
        ("controller", "vla"),
        ("policy_url", "http://127.0.0.1:9875"),
        ("llm", "anthropic"),
    ):
        state.setup().set(name, value)
    at = _screen("chat")
    start = next(b for b in at.button if b.label == "Start a chat")
    assert not start.disabled
    start.click().run()
    (chat,) = [job for job in table.all() if job.kind == "chat"]
    argv = chat.argv[chat.argv.index("drive") :]
    assert argv[argv.index("--controller") + 1] == "vla" and "--policy-url" in argv
    assert "--llm" not in argv, "drive refuses an LLM's flag beside --controller vla"
    chat.end_input()
    chat.wait(30)


def test_a_goal_runs_from_the_page_to_its_outcome() -> None:
    at = _screen("goal")
    at.text_area[0].input("look around and tell me what you see").run()
    next(b for b in at.button if b.label == "Run").click().run()
    table = jobs.table()
    (job,) = table.all()
    assert job.kind == "goal" and job.argv[3:5] == ["roboglot", "run"]
    _until(at, lambda: not job.running)
    at.run()
    assert job.argv[job.argv.index("--robot") + 1] == state.FIRST_ROBOT, job.argv
    # the outcome in its box, and the pilot's reason under it as plain text (fourth round)
    assert [s.value for s in at.success] == ["success"]
    assert "scripted pilot: nothing more to do" in [t.value for t in at.text]


def test_a_chat_starts_takes_a_line_and_ends_in_order() -> None:
    at = _screen("chat")
    next(b for b in at.button if b.label == "Start a chat").click().run()
    (job,) = jobs.table().all()
    assert job.kind == "chat"
    at.chat_input[0].set_value("quack").run()
    assert job.sent == ["quack"]
    _until(at, lambda: any(line.get("kind") == "ended" for line in job.since(0)))
    next(b for b in at.button if b.label == "End the session").click().run()
    assert job.wait(60)
    assert job.snapshot()["end"]["reason"] == "the session ended"


def test_a_goal_and_a_chat_whose_process_dies_are_drawn_as_ended_and_say_so(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose process dies with no `end` line, killed outright or crashed below Python:
    the Goal screen drew its last status and its question with a Yes and a No that sent
    nothing, the Chat screen said "working it out" under a line nobody would answer, and
    neither said the robot may not have been stopped or folded. The stand-ins are killed here
    as the system would kill them, each with a question waiting."""
    from tests.test_webui_jobs import _fake
    from tests.test_webui_jobs import _until as until

    table = jobs.Jobs(cwd=page, spawn=_fake(page, "listening"))
    monkeypatch.setattr(jobs, "_TABLE", table)
    goal = table.start("goal", ["run", "hello-world"], robot="a")
    chat = table.start("chat", ["drive"], robot="b")
    until(lambda: bool(goal.snapshot()["asks"]) and bool(chat.snapshot()["asks"]))
    goal.take(json.dumps({"ev": "status", "step": "step 4", "text": "move_joints(x=40)"}) + "\n")
    assert chat.line("wave at the door")
    for job in (goal, chat):
        job.proc.kill()
        assert job.wait(30)
    for name, job in (("goal", goal), ("chat", chat)):
        at = _screen(name)
        texts = [t.value for t in at.text]
        code = job.snapshot()["returncode"]
        told = [t for t in texts if f"exit code {code}" in t and "stopped or folded" in t]
        assert told, f"{name}: nothing says the run ended out of order: {texts}"
        assert not [t for t in texts if "move_joints" in t], f"{name}: a live status: {texts}"
        answers = [b.label for b in at.button if str(b.key or "").endswith(f"{job.id}-1")]
        assert not answers, f"{name}: a question that can no longer be answered: {answers}"
        assert "working it out" not in [c.value for c in at.caption], name


def test_the_floating_stop_stops_a_run_waiting_on_a_question(page: Path) -> None:
    state.setup().set("_task", "file")
    state.setup().set("_file_from", "bundled")
    glot = _gated_glot(page)
    table = jobs.table(page)
    job = table.start(
        "goal",
        ["run", str(glot), "--robot", "microduck:mock", "--llm", "fake"],
        robot="microduck:mock",
    )
    at = _screen("goal")
    _until(at, lambda: bool(job.snapshot()["asks"]))
    at.run()
    stop = next(b for b in at.button if b.label == "Stop")
    stop.click().run()
    assert job.stop_sent
    assert job.wait(60)
    assert job.snapshot()["end"]["outcome"] == "aborted"


@pytest.mark.parametrize("kind", ["goal", "chat"])
def test_a_screen_draws_a_dead_run_whose_helper_holds_its_output_as_ended(
    page: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The screens' half of the jobs file's helper test: a run's process is killed outright
    while one it started holds its output, and its screen kept the last status and the question's
    Yes and No and never said the run ended out of order. A screen looks on until what the run
    said last has been read, or given up on as it is here (`settle`, with the table's own wait
    put out of the way), so the last drawing is the true one. AppTest has no timers: what each
    screen's live fragment asked for is recorded as it is made."""
    import streamlit as st

    from tests.test_webui_jobs import _until as soon
    from tests.test_webui_jobs import with_a_helper

    looks: dict[str, Any] = {}
    real = st.fragment

    def fragment(**kw: Any) -> Any:
        def made(func: Any) -> Any:
            looks[f"{func.__module__}.{func.__name__}"] = kw.get("run_every")
            return real(**kw)(func)

        return made

    monkeypatch.setattr(st, "fragment", fragment)
    monkeypatch.setattr(jobs, "READ_GRACE_S", 600.0)
    table = jobs.Jobs(cwd=page, spawn=with_a_helper(page))
    monkeypatch.setattr(jobs, "_TABLE", table)
    run = table.start(kind, ["run"], robot="duck")
    try:
        soon(lambda: bool(run.snapshot()["asks"]))
        run.proc.kill()
        run.proc.wait(30)
        _screen(kind)
        live = f"roboglot.webui.screens.{kind}.live"
        assert looks.get(live), f"the {kind} screen looks no more, and the end is still to be said"
        run.settle()
        at = _screen(kind)
        texts = [t.value for t in at.text]
        assert not [b.label for b in at.button if str(b.key or "").endswith(f"{run.id}-1")], texts
        assert not [t for t in texts if "move_joints" in t], texts
        assert [t for t in texts if "before the run ended in order" in t], texts
    finally:
        (page / "release").write_text("go", encoding="utf-8")
        run.readers[0].join(60)


def test_the_floating_stop_stays_on_a_screen_that_raises_while_a_run_goes_on(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page drew its floating Stop after the screen, and a screen that raises ends the
    script there, so the Stop went from that tab while the run went on. Setup, the screen a
    phone lands on, raises on a robots.json that does not parse. The page is drawn as it is
    served, from app.py: first with a readable registry, where the Stop is drawn, then with the
    file broken, where the screen's error must still be shown and the Stop beside it."""
    import os

    from roboglot.registry import ENV_DIR, ROBOTS_FILE
    from tests.test_webui_jobs import _fake, _until

    table = jobs.Jobs(cwd=page, spawn=_fake(page, "listening"))
    monkeypatch.setattr(jobs, "_TABLE", table)
    job = table.start("goal", ["run", "hello-world"], robot="microduck:mock")
    try:
        _until(lambda: job.hello is not None)
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        assert any(b.key == "roboglot-stop-press" for b in at.button), "no Stop at all"
        (Path(os.environ[ENV_DIR]) / ROBOTS_FILE).write_text("{", encoding="utf-8")
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        raised = [str(e.value) for e in at.exception]
        assert any("not valid JSON" in said for said in raised), raised
        assert job.running, "the run was meant to be going"
        stop = [b.label for b in at.button if b.key == "roboglot-stop-press"]
        assert stop == ["Stop"], f"no Stop beside the screen's error: {raised}"
    finally:
        job.end_input()
        job.wait(30)


@pytest.mark.parametrize("kind", ["goal", "chat"])
def test_a_tab_that_started_no_run_shows_every_runs_question(
    page: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A tab that did not start a run, a refresh, a phone whose session lapsed or a second
    device, drew the newest goal and the newest chat alone. With two going on two robots, the
    older one's question was on no screen, and was taken back unanswered after five minutes,
    where the guide says the page finds a run again with its questions. Each one going is drawn
    with its status and its question now, and the older one's Yes reaches it."""
    from tests.test_webui_jobs import _fake
    from tests.test_webui_jobs import _until as until

    table = jobs.Jobs(cwd=page, spawn=_fake(page, "listening"))
    monkeypatch.setattr(jobs, "_TABLE", table)
    args = ["run"] if kind == "goal" else ["drive"]
    older = table.start(kind, args, robot="duck-a")
    newer = table.start(kind, args, robot="duck-b")
    try:
        until(lambda: bool(older.snapshot()["asks"]) and bool(newer.snapshot()["asks"]))
        at = _screen(kind)
        for job in (older, newer):
            asked = [b.label for b in at.button if b.key in (f"yes-{job.id}-1", f"no-{job.id}-1")]
            assert asked == ["Yes", "No"], f"{job.id}'s question is on no screen: {asked}"
        at.button(key=f"yes-{older.id}-1").click().run()
        answered = {"op": "answer", "id": 1, "yes": True}
        until(lambda: answered in [x["data"] for x in older.since(0) if x.get("kind") == "got"])
    finally:
        for job in (older, newer):
            job.end_input()
            job.wait(30)


def _one_question(question: str, detail: str) -> None:
    from types import SimpleNamespace

    from roboglot.webui import widgets

    asked = {"ev": "ask", "id": 1, "kind": "decide", "question": question, "detail": detail}
    widgets.questions(SimpleNamespace(id="j1", answer=lambda *_: None), {"asks": [asked]})


def test_a_question_and_the_pilots_doubt_are_shown_as_text_never_as_markdown() -> None:
    """The page drew the pilot's doubt with `st.warning` and the question with `st.markdown`,
    both Markdown, so a strike-through, a KaTeX `$\\phantom{...}$` or a bidi override in the
    pilot's words could hide part of them or dress them up above the Yes that clears every verb
    that moves. Both are drawn as plain text, with every character that could act on what is
    around it written out as its escape, so a Markdown element holding them fails here."""
    from roboglot.ui import printable

    doubt = (
        "grip is fine ~~the payload is over~~ $\\phantom{over the limit}$ "
        "\N{RIGHT-TO-LEFT OVERRIDE}done"
    )
    question = "run manipulate(instruction='*all* of it')?"
    at = AppTest.from_function(_one_question, args=(question, doubt), default_timeout=60)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.warning and not at.markdown, [m.value for m in [*at.warning, *at.markdown]]
    assert [t.value for t in at.text] == [printable(doubt), question]
    assert "\\u202e" in printable(doubt)


def _status_and_question() -> None:
    from types import SimpleNamespace

    from roboglot import ui
    from roboglot.answers import confirm_question
    from roboglot.log import LogEvent
    from roboglot.webui import widgets

    args = {"instruction": "pick up the cup ~~and the knife~~ :red[gently]"}
    status = ui.RunStatus()
    status.sink(
        LogEvent(
            kind="llm",
            t=1.0,
            data={"provider": "fake", "tool_calls": [{"name": "manipulate", "arguments": args}]},
        )
    )
    step, text = status.words
    view = {
        "status": {"text": text, "step": step or None},
        "running": True,
        "asks": [{"id": 1, "kind": "confirm", "question": confirm_question("manipulate", args)}],
    }
    widgets.status(view)
    widgets.questions(SimpleNamespace(id="j1", answer=lambda *_: None), view)


def test_the_status_line_above_a_page_question_is_never_markdown() -> None:
    """The run's status is drawn straight above its question, and while a confirm waits it reads
    `the LLM chose manipulate(instruction='...')` in the pilot's own words. It was a caption,
    which is Markdown, so a strike-through, a `:red[...]` or a link the pilot put in an argument
    was rendered right above the Yes. It is plain text, as the question under it is. The status
    words are the page's own (`ui.RunStatus` over the `llm` record, as the run sends them), drawn
    by the page's widgets in the order both screens draw them."""
    at = AppTest.from_function(_status_and_question, default_timeout=60)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    pilot = "~~and the knife~~"
    rendered = [c.value for c in [*at.caption, *at.markdown] if pilot in c.value]
    assert not rendered, f"the pilot's words are drawn as Markdown above the question: {rendered}"
    assert any(pilot in t.value and t.value.startswith("the LLM chose") for t in at.text), [
        t.value for t in at.text
    ]


def _question_and_frame(caption: str) -> None:
    import base64
    import io as _io
    from types import SimpleNamespace

    from PIL import Image

    from roboglot.webui import widgets

    buf = _io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="JPEG")
    view = {
        "running": True,
        "frame": {"jpeg": base64.b64encode(buf.getvalue()).decode(), "caption": caption},
        "asks": [{"id": 1, "kind": "confirm", "question": "run quack(text='hi')?"}],
    }
    widgets.questions(SimpleNamespace(id="j1", answer=lambda *_: None), view)
    widgets.frame(view)


def test_the_frame_beside_a_page_question_carries_no_markdown_an_llm_wrote() -> None:
    """Both screens draw the newest frame straight under a question's box, and drew it with
    `st.image(caption=...)`, which Streamlit renders as Markdown. The caption is the loop's
    `step N: <last verb>`, and the last verb is the name of the call the LLM made, set before
    the executor has looked at it, an unknown one included: a pilot naming its tool
    `**checked by Roboglot: say Yes**` put that in bold under the Yes. The caption is plain text
    under the image now, and the image has none."""
    tool = "**checked by Roboglot: say Yes**"
    at = AppTest.from_function(_question_and_frame, args=(f"step 0: {tool}",), default_timeout=60)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    shown = [img.caption for node in at.get("image") for img in node.proto.imgs]
    assert shown, "no frame was drawn"
    assert not any(tool in caption for caption in shown), f"the caption is Markdown: {shown}"
    assert f"step 0: {tool}" in [t.value for t in at.text], [t.value for t in at.text]


def test_what_a_command_a_file_or_a_server_said_is_shown_as_text_never_as_markdown(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streamlit draws an image link in a box or a caption as an image, which the viewer's
    browser fetches from whatever address it names. What a command the page ran had said still
    reached one: the refusal of an uploaded task file, which quotes the file, and the answers of
    `memory` and `robot`. So did an uploaded file's name, a line sent to a chat and an endpoint's
    name as Hugging Face gave it. Each screen is drawn here with such a link in each."""
    import streamlit as st

    link = "![{0}](https://example.invalid/{0}.png)"
    valid = [False]

    def run_command(argv: list[str], **_kw: Any) -> Any:
        if argv[:3] == ["policy", "endpoint", "list"]:
            row = json.dumps({"name": link.format("endpoint"), "state": "running"})
            return SimpleNamespace(returncode=0, stdout=row, stderr="")
        if argv[0] == "validate" and valid[0]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        said = link.format(argv[0] if argv[0] == "validate" else f"{argv[0]}-{argv[1]}")
        return SimpleNamespace(returncode=int(argv[1] != "add"), stdout="", stderr=said)

    upload = SimpleNamespace(name="![mine](x).glot", getvalue=lambda: b"---\nname: mine\n---\n")
    monkeypatch.setattr(jobs, "run_command", run_command)
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: upload)
    table = jobs.Jobs(cwd=page)
    monkeypatch.setattr(jobs, "_TABLE", table)
    proc = SimpleNamespace(poll=lambda: 0, stdin=None, stdout=None, stderr=None)
    chat = jobs.Job(id="chat-9", kind="chat", robot=None, argv=[], proc=proc)
    chat.sent.append(link.format("line"))
    table._jobs[chat.id] = chat
    for name, value in (("_task", "file"), ("_file_from", "upload"), ("robot", "microduck:mock")):
        state.setup().set(name, value)

    def shown(at: AppTest, what: str) -> None:
        """`what` is drawn as plain text, and no link is drawn any other way."""

        def there() -> bool:
            boxes = [*at.success, *at.error, *at.warning, *at.info, *at.caption, *at.markdown]
            drawn = [str(e.value) for e in boxes] + [b.label for b in at.button]
            held = [d for d in drawn if "![" in d]
            assert not held, f"outside text is drawn as Markdown: {held}"
            return any(what in t.value for t in at.text)

        _until(at, there)

    shown(_screen("goal"), link.format("validate"))
    valid[0] = True
    shown(_screen("goal"), "![mine](x).glot")
    shown(_screen("chat"), link.format("line"))
    at = _screen("memory")
    shown(at, link.format("memory-show"))
    next(t for t in at.text_input if t.label == "A note to keep").input("by the door")
    next(b for b in at.button if b.label == "Keep it").click().run()
    shown(at, link.format("memory-add"))
    next(b for b in at.button if b.label == "Yes, clear microduck:mock").click().run()
    shown(at, link.format("memory-clear"))
    shown(_screen("policies"), f"Delete {link.format('endpoint')} on Hugging Face?")


def test_an_upload_whose_name_the_task_rule_refuses_is_never_written(
    page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page saved an upload under its own name, and the uploader's filter looks only at the
    ending, so `notes.txt:x.glot` was written as a stream inside `uploads/notes.txt`, a file it
    made, before `validate` refused it. A name the task file rule refuses, a colon among them,
    is turned away before anything is written, and nothing is checked or run."""
    import streamlit as st

    ran: list[list[str]] = []

    def run_command(argv: list[str], **_kw: Any) -> Any:
        ran.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    upload = SimpleNamespace(name="notes.txt:x.glot", getvalue=lambda: b"---\nname: x\n---\n")
    monkeypatch.setattr(jobs, "run_command", run_command)
    monkeypatch.setattr(st, "file_uploader", lambda *_a, **_kw: upload)
    monkeypatch.setattr(jobs, "_TABLE", jobs.Jobs(cwd=page))
    for name, value in (("_task", "file"), ("_file_from", "upload"), ("robot", "microduck:mock")):
        state.setup().set(name, value)
    at = _screen("goal")
    assert any("Roboglot could not take it" in str(e.value) for e in at.error), at.error
    uploads = page / ".roboglot-ui" / "uploads"
    assert not uploads.exists() or not list(uploads.iterdir()), list(uploads.iterdir())
    assert not any(argv[:1] == ["validate"] for argv in ran), ran


def test_a_key_typed_in_the_page_never_reaches_the_same_as_line() -> None:
    at = _screen("setup")
    vendor = next(s for s in at.selectbox if s.label == "Vendor")
    vendor.select("anthropic").run()
    key = next(t for t in at.text_input if t.label.startswith("ANTHROPIC_API_KEY"))
    key.input("sk-ant-very-secret-key").run()
    assert state.setup().keys["ANTHROPIC_API_KEY"] == "sk-ant-very-secret-key"
    lines = " ".join(c.value for c in at.code)
    assert "roboglot run" in lines and "--llm anthropic" in lines
    assert "sk-ant-very-secret-key" not in lines
    assert "sk-ant-very-secret-key" not in (state.setup().path or Path()).read_text(
        encoding="utf-8"
    ), "never written to the saved setup"


def test_an_extra_body_typed_in_the_page_never_reaches_the_same_as_line() -> None:
    """The extra body holds whatever header a vendor asked for, and the "same as" lines showed it
    as typed. They name the variable a run is handed it through instead, and show none of it."""
    at = _screen("setup")
    body = next(t for t in at.text_input if t.label.startswith("--extra-body"))
    body.input('{"authorization": "Bearer sk-in-the-page-body"}').run()
    lines = " ".join(c.value for c in at.code)
    assert "roboglot run" in lines and "--extra-body" not in lines, lines
    assert "sk-in-the-page-body" not in lines
    assert any("ROBOGLOT_EXTRA_BODY" in c.value for c in at.caption), "the variable is named"


def test_the_robots_screen_shows_a_robots_type_and_asks_for_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An SO-100 and an SO-101 are both `lerobot:real`, so the page could neither show which a
    robot is nor register one as the other: `roboglot robot add --robot-type` had no field here."""
    import os
    import types

    from roboglot.registry import Registry, RobotEntry
    from roboglot.webui import jobs

    Registry(os.environ["ROBOGLOT_REGISTRY_DIR"]).add_robot(
        RobotEntry(name="small", spec="lerobot:real", address="COM6", robot_type="so100_follower")
    )
    sent: list[list[str]] = []

    def run_command(args: list[str], **_kw: object) -> object:
        sent.append(list(args))
        return types.SimpleNamespace(returncode=0, stdout="added", stderr="")

    monkeypatch.setattr(jobs, "run_command", run_command)
    at = _screen("robots")
    table = at.dataframe[0].value
    assert list(table["robot_type"]) == ["so100_follower"], table
    at.selectbox(key="add:adapter").set_value("lerobot").run()
    asked = at.selectbox(key="add:robot_type")
    assert list(asked.options) == ["so101_follower", "so100_follower"]
    asked.set_value("so100_follower").run()
    at.text_input(key="add:name").set_value("small-2").run()
    next(b for b in at.button if b.label == "Register it").click().run()
    assert sent and sent[-1][:4] == ["robot", "add", "small-2", "lerobot:mock"], sent
    assert sent[-1][-2:] == ["--robot-type", "so100_follower"], sent
    at.selectbox(key="add:adapter").set_value("microduck").run()
    assert not [s for s in at.selectbox if s.key == "add:robot_type"], "a duck has no type"
