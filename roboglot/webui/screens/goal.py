"""Goal: one goal in your own words, or a task file, run once with the setup's robot and pilot.

It is `roboglot run`, started as a child of the job table and watched as it goes: what the run is
waiting on, the camera, the steps as a terminal narrates them, the questions it puts, and how it
ended. A task file written for a team is not offered: the page drives one robot at a time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from roboglot.glotfile.parser import upload_name_refused
from roboglot.ui import printable
from roboglot.webui import catalog, jobs, launch, widgets
from roboglot.webui.options import argv_for, body_refusal, environment_for
from roboglot.webui.state import setup


@st.cache_data(show_spinner=False)
def bundled() -> list[str]:
    """The task files that ship with Roboglot and drive one robot, by name."""
    from roboglot.glotfile.parser import list_bundled_tasks, load_glot

    names = []
    for path in list_bundled_tasks():
        try:
            if load_glot(str(path)).frontmatter.team is None:
                names.append(path.stem)
        except Exception:  # a file this Roboglot cannot read is not offered
            continue
    return sorted(names)


def _folder() -> Path:
    return launch.CONFIG.folder if launch.CONFIG is not None else Path.cwd()


def _current() -> Any:
    """The goal this tab started, else the newest one the page has, so a refreshed page or a
    phone finds the run that is going."""
    table = jobs.table()
    job = table.get(st.session_state.get("goal_job", ""))
    if job is None:
        goals = [j for j in table.all() if j.kind == "goal"]
        job = goals[-1] if goals else None
    return job


def screen() -> None:
    st.title("Goal")
    job = _current()
    widgets.others("goal", job)  # every other goal going, so no question is on no screen
    if job is None or not job.running:
        _form()
    if job is not None:
        _watch(job)


def _form() -> None:
    shared = setup()
    kind = widgets.pick(
        "_task",
        "Task",
        ["goal", "file"],
        default="goal",
        shown=lambda v: {"goal": "A goal in your own words", "file": "A task file"}[v],
        segmented=True,
    )
    task: dict[str, Any] = {}
    if kind == "goal":
        key = "opt:_goal_text"
        if key not in st.session_state:
            st.session_state[key] = shared.get("_goal_text") or ""
        goal = st.text_area("Goal", key=key, placeholder="find the ball and kick it")
        widgets.write("_goal_text", goal)
        if goal.strip():
            task = {"goal": goal.strip()}
    else:
        source = widgets.pick(
            "_file_from",
            "From",
            ["bundled", "upload"],
            shown=lambda v: {"bundled": "One that ships with Roboglot", "upload": "My own"}[v],
            segmented=True,
        )
        if source == "bundled":
            names = bundled()
            if names:
                task = {
                    "glotfile": widgets.pick("_glot", "Task file", names, default="hello-world")
                }
        else:
            uploaded = st.file_uploader("A .glot file", type=["glot", "task", "brief"])
            if uploaded is not None and upload_name_refused(uploaded.name):
                # written under its own name, such a name would land somewhere else than a task
                # file: a stream inside another file, or a device on Windows
                st.error(
                    "Roboglot could not take it: give the file a plain name that ends in "
                    ".glot, .task or .brief"
                )
            elif uploaded is not None:
                folder = _folder() / ".roboglot-ui" / "uploads"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / Path(uploaded.name).name
                data = uploaded.getvalue()
                path.write_bytes(data)
                # checked off the script thread, once for each file as uploaded, so the Stop
                # over the screen never waits on the check
                held = st.session_state.get("_validated")
                if held is None or held[0] != (str(path), data):
                    check = jobs.Command(["validate", str(path)], cwd=_folder())
                    st.session_state["_validated"] = held = ((str(path), data), check)
                checked = held[1]
                # Run waits for the answer, whose arrival draws the screen again
                if not widgets.until(checked.done.is_set, "Checking it"):
                    # the file's name, and the refusal, which quotes the file: plain text under
                    # the box, never the box's Markdown
                    if checked.ok:
                        st.success("This is a task Roboglot can run")
                        st.text(printable(path.name))
                        task = {"glotfile": str(path)}
                    else:
                        st.error("Roboglot could not take it")
                        widgets.said(checked)
    if st.button("Run", type="primary", disabled=not task, width="stretch"):
        _start(task)


def _start(task: dict[str, Any]) -> None:
    shared = setup()
    values = {**shared.options(), **task}
    argv = argv_for("run", values)
    if (refused := body_refusal("run", values)) is not None:
        st.error(refused)
        return
    try:
        job = jobs.table().start(
            "goal",
            argv,
            robot=str(values.get("robot") or "") or None,
            holds=catalog.robot_identity(values.get("robot"), values.get("address")),
            env={**catalog.session_environment(shared.keys), **environment_for("run", values)},
        )
    except RuntimeError as e:
        st.error(str(e))
        return
    st.session_state["goal_job"] = job.id
    st.rerun()


def _watch(job: Any) -> None:
    @st.fragment(run_every=0.5 if job.going else None)
    def live() -> None:
        view = job.snapshot()
        widgets.status(view)
        widgets.questions(job, view)
        left, right = st.columns([2, 3])
        with left:
            widgets.frame(view)
        with right, st.container(height=480, autoscroll=True):
            widgets.narration(job)
        widgets.outcome(view)
        run_dir = widgets.run_folder(view) if view.get("end") else None
        if run_dir is not None:
            st.text(printable(f"Run folder: {run_dir}"))
        widgets.terminal(view)
        # once the run has ended, and what it said last has been read, the whole screen is drawn
        # again, so the form comes back above it
        if view["going"]:
            st.session_state["_goal_live"] = job.id
        elif st.session_state.pop("_goal_live", None) == job.id:
            st.rerun()

    live()
