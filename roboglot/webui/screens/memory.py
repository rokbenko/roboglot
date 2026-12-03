"""Memory: what a robot remembers between runs (`roboglot memory`): read, added to, cleared."""

from __future__ import annotations

import json

import streamlit as st

from roboglot.webui import catalog, jobs, widgets
from roboglot.webui.state import setup

_WRITTEN = [object()]
"""A new object each time a note was kept or cleared on the page, for every tab."""


def _written() -> None:
    _WRITTEN[0] = object()


def screen() -> None:
    st.title("Memory")
    st.caption(
        "What a robot keeps from one run to the next: the notes its pilot reads at the start."
    )
    chosen = setup().get("robot")
    # the robot set up on the page and every registered one: there is no default body to offer
    choices = sorted(
        {*([str(chosen)] if chosen else []), *(r["name"] for r in catalog.registered())}
    )
    if not choices:
        st.info("Set up a robot, or register one, and its notes are read here.")
        return
    robot = widgets.pick("_memory_robot", "Robot", choices, default=setup().get("robot"))
    # every command here runs off the script thread, so the Stop over the screen never waits
    show = ["memory", "show", "--robot", robot, "--raw"]
    # a note is kept or cleared here, in any tab, or by the pilot of a run, which says so as it goes
    runs = [(job.id, job.seen) for job in jobs.table().all() if job.kind in ("goal", "chat")]
    as_of = (_WRITTEN[0], runs)
    shown = widgets.reread("memory:show", show, "Reading what it remembers", as_of)
    if shown is not None:  # None while the first reading is on its way, which `reread` says
        notes = []
        for line in shown.stdout.splitlines():
            try:
                notes.append(json.loads(line))
            except ValueError:
                continue
        if notes:
            st.dataframe(notes, hide_index=True, width="stretch")
        elif not shown.ok:
            st.error("What it remembers could not be read")
            widgets.said(shown)
        else:
            st.caption(f"{robot} remembers nothing yet.")
    with st.form("memory-add", clear_on_submit=True):
        text = st.text_input("A note to keep", placeholder="the charger is by the door")
        add = ["memory", "add", text.strip(), "--robot", robot]
        start = add if st.form_submit_button("Keep it") and text.strip() else None
        widgets.pressed("memory:add", start, "Keeping it", widgets.told("kept"), then=_written)
    with st.popover("Clear it"):
        st.write(f"Forget everything {robot} remembers?")
        clear = ["memory", "clear", "--robot", robot, "--yes"]
        start = clear if st.button(f"Yes, clear {robot}", type="primary") else None
        cleared = widgets.told("cleared")
        widgets.pressed("memory:clear", start, "Clearing it", cleared, then=_written)
