"""Memory: what a robot remembers between runs (`roboglot memory`): read, added to, cleared."""

from __future__ import annotations

import json

import streamlit as st

from roboglot.webui import catalog, widgets
from roboglot.webui.state import setup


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
    shown = widgets.reread("memory:show", show, "Reading what it remembers")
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
            st.error(shown.said)
        else:
            st.caption(f"{robot} remembers nothing yet.")
    with st.form("memory-add", clear_on_submit=True):
        text = st.text_input("A note to keep", placeholder="the charger is by the door")
        add = ["memory", "add", text.strip(), "--robot", robot]
        start = add if st.form_submit_button("Keep it") and text.strip() else None
        widgets.pressed("memory:add", start, "Keeping it", widgets.told("kept"))
    with st.popover("Clear it"):
        st.write(f"Forget everything {robot} remembers?")
        clear = ["memory", "clear", "--robot", robot, "--yes"]
        start = clear if st.button(f"Yes, clear {robot}", type="primary") else None
        widgets.pressed("memory:clear", start, "Clearing it", widgets.told("cleared"))
