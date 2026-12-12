"""Chat: give a goal, the robot does it, give the next, with the robot kept connected between them.

It is `roboglot drive`, started as a child of the job table: each line goes to the session the
moment it is sent, as a keyboard's does, so a command such as `forward` runs at once, a goal goes
to the pilot, `stop` brakes, and a newer line ends the one moving. Questions are answered with the
buttons, never by typing: a line is always a command.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from roboglot.ui import printable, printable_lines
from roboglot.webui import catalog, jobs, widgets
from roboglot.webui.options import argv_for, body_refusal, environment_for
from roboglot.webui.state import setup


def _current() -> Any:
    table = jobs.table()
    job = table.get(st.session_state.get("chat_job", ""))
    if job is None:
        chats = [j for j in table.all() if j.kind == "chat"]
        job = chats[-1] if chats else None
    return job


def screen() -> None:
    st.title("Chat")
    job = _current()
    widgets.others("chat", job)  # every other chat going, so no question is on no screen
    if job is None or not job.going:
        if job is not None:
            view = job.snapshot()
            _conversation(job, gone=view["end"] is None)
            widgets.outcome(view)
        if st.button("Start a chat", type="primary", width="stretch"):
            _start()
        st.caption("The chat runs with the robot and pilot chosen on Setup.")
        return
    _watch(job)
    from roboglot.front import CHAT_LINE_MAX

    # held to what the run takes in as one line (`roboglot.front.OP_LINE_MAX`), so a paste too
    # long is refused here rather than dropped by the run
    said = st.chat_input(
        "A goal, or a command such as forward or stop. A newer line ends the one moving.",
        max_chars=CHAT_LINE_MAX,
    )
    if said and said.strip():
        job.line(said.strip())
        st.rerun()
    if st.button(
        "End the session", help="The robot is stopped, folded where it folds, and let go of."
    ):
        job.quit()
        st.rerun()


def _start() -> None:
    shared = setup()
    values = shared.options()
    if (refused := body_refusal("drive", values)) is not None:
        st.error(refused)
        return
    try:
        job = jobs.table().start(
            "chat",
            argv_for("drive", values),
            robot=str(values.get("robot") or "") or None,
            holds=catalog.robot_identity(values.get("robot"), values.get("address")),
            env={**catalog.session_environment(shared.keys), **environment_for("drive", values)},
        )
    except RuntimeError as e:
        st.error(str(e))
        return
    st.session_state["chat_job"] = job.id
    st.rerun()


def _records(job: Any) -> dict[int, dict[str, Any]]:
    """What drive's own records say of each line: its lane once routed, its end once over."""
    lines: dict[int, dict[str, Any]] = {}
    for line in job.since(0):
        if line.get("ev") != "event" or "goal" in line:
            continue
        kind, data = line.get("kind"), line.get("data") or {}
        if kind in ("routed", "ended") and isinstance(data.get("n"), int):
            lines.setdefault(data["n"], {})[kind] = data
    return lines


def _conversation(job: Any, *, gone: bool = False) -> None:
    """Each line sent and what became of it. `gone` is a session whose process ended with no
    end record: nothing is working out a line it left unanswered, and the notice under the
    conversation says what became of the robot."""
    records = _records(job)
    for n, text in enumerate(list(job.sent), start=1):
        with st.chat_message("user"):
            st.text(printable_lines(text))  # as it was sent: never Markdown, whoever wrote it
        said = records.get(n, {})
        routed, ended = said.get("routed"), said.get("ended")
        if routed is None and gone:
            continue
        with st.chat_message("assistant"):
            if routed is None:
                st.caption("working it out")
                continue
            # what the router read the line as, a decision LLM's reading among them, and what a
            # pilot or a robot said it came to: plain text, as everything beside a question
            # waiting on this screen is, never Markdown (`widgets.questions`)
            label = routed.get("label") or routed.get("note") or ""
            st.text(printable(f"{routed.get('lane')} · {label}".rstrip(" ·")))
            goal = _goal_number(routed)
            if goal is not None:
                with st.expander(f"goal {goal}, step by step", expanded=ended is None):
                    widgets.narration(job, goal=goal, tail=120)
            if ended is not None:
                outcome = f"{ended.get('outcome')}: {ended.get('summary') or ''}".rstrip(": ")
                st.text(printable_lines(outcome))


def _goal_number(routed: dict[str, Any]) -> int | None:
    label = str(routed.get("label") or "")
    if routed.get("lane") == "pilot" and label.startswith("goal "):
        try:
            return int(label.split()[1])
        except (IndexError, ValueError):
            return None
    return None


def _watch(job: Any) -> None:
    @st.fragment(run_every=0.5)
    def live() -> None:
        view = job.snapshot()
        widgets.status(view)
        widgets.questions(job, view)
        widgets.frame(view)
        with st.container(height=520, autoscroll=True):
            _conversation(job)
        if not view["going"]:
            st.rerun()

    live()
