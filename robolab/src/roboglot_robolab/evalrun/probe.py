"""`roboglot-robolab probe`: one session that calls nothing, for the price of a few tokens.

It is started as an episode's session is, but on a robot that brings its own small world, and it is
told to answer one word. What matters is its opening event, which is held to what the runner asks
of every session: a new version of Claude Code is tried out this way before an experiment freezes
it.

Where a pilot that stops is sent on, the session is asked for its word a second time, in a second
turn of the same process, as a pilot would be told that its episode runs on. So the probe also shows
what no page of Claude Code's says: whether a turn opens with an event of its own, and that the
second account holds the first turn too. Both was so in a real session of 2.1.354, on 22 December
2026."""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .loops import SPEECHLESS
from .pilot import Air, Recipe, Session
from .stream import Record, ending_of, is_ours, objections, signed_in_by

ASK = "Reply with the one word: ready. Call no tool."
LONGEST_S = 600.0
"""How long the whole session may take. The robot's server may take three minutes to start."""
OPENING = (
    "claude_code_version",
    "model",
    "apiKeySource",
    "permissionMode",
    "tools",
    "mcp_servers",
    "slash_commands",
    "skills",
    "agents",
    "output_style",
    "cwd",
)
"""What is shown of the opening event, by its own names."""


def probe(
    recipe: Recipe, folder: Path, base: Mapping[str, str], *, longest_s: float = LONGEST_S
) -> dict[str, Any]:
    """Runs the session and answers everything it said of itself. Its record is left in `folder`.
    One that opened with anything but what was asked for is ended there and then."""
    session_id = str(uuid.uuid4())
    air = Air.make(folder / "air", session_id)
    record = Record(folder / "stream.jsonl", secrets=recipe.secrets(base))
    session = Session(
        recipe,
        air,
        record,
        session=session_id,
        instruction=ASK,
        address=None,
        base=base,
        folder=folder,
    )
    opened_s: float | None = None
    found: list[str] = []
    turns = 0
    began = time.monotonic()
    try:
        session.start()
        while session.runs and not found and time.monotonic() - began < longest_s:
            if record.init is not None and opened_s is None:
                opened_s = time.monotonic() - began
                found = objections(record.init, session.expected)
            if session.waits and not found:
                turns += 1
                if turns == 1 and ending_of(record).kind == "done":
                    record.send_on(session_id, ASK)
                    session.say(ASK)
                else:
                    session.finish()
            time.sleep(0.05)
        late = session.runs and not found
        if late or found:
            session.stop()
        ending = session.ending()
        if record.init is not None:
            opened_s = opened_s if opened_s is not None else time.monotonic() - began
            found = objections(record.init, session.expected)
        left = record.unheard or (ending.kind == "done" and turns < 2)
        if recipe.send_on and left and not late and not found:
            found = ["its process left after its first turn, so no pilot can be sent on in it"]
        # the runner ends a run over this, and here it costs nothing yet
        others = [name for name in record.llms if not is_ours(name, recipe.llm)]
        found += [f"{name} answered in place of {recipe.llm}" for name in others]
        words = str((record.result or {}).get("result") or "")
        if ending.why == SPEECHLESS:
            # in an episode that is the LLM's own failure, and here it may be the service's: one
            # that hands over nothing but its thinking, say
            found.append(f"the LLM came to no answer: {words}")
        ended = f"it was stopped after {longest_s:g} s" if late else ending.why
        kind = "stopped" if late or found else ending.kind
    finally:
        session.stop()
        record.close()
        air.clear()
    init = record.init or {}
    totals = record.totals()
    return {
        "fit": record.init is not None and not found and kind == "done",
        "objections": found,
        "ended": kind,
        "why": ended,
        "seconds_to_open": None if opened_s is None else round(opened_s, 1),
        "seconds": round(time.monotonic() - began, 1),
        "init": {name: init[name] for name in OPENING if name in init},
        "said": words[:200],
        "turns": turns,
        "opening_events": record.openings,
        "totals": totals,
    }


def table(said: Mapping[str, Any]) -> list[str]:
    init = said["init"]
    servers = [
        f"{s.get('name')} ({s.get('status')})"
        for s in init.get("mcp_servers") or []
        if isinstance(s, dict)
    ]
    totals = said["totals"]
    lines = [
        "this session may fly" if said["fit"] else "THIS SESSION MAY NOT FLY",
        *(f"  {one}" for one in said["objections"]),
        f"opened after {said['seconds_to_open']} s and ended after {said['seconds']} s: "
        f"{said['ended']}, {said['why']}",
        f"claude code  {init.get('claude_code_version') or 'has no part in this'}",
        f"llm          {init.get('model')}, answered by {', '.join(totals['llms']) or 'nobody'}",
        f"signed in by {signed_in_by(init)}",
        f"servers      {', '.join(servers) or 'none'}",
        f"tools        {', '.join(init.get('tools') or []) or 'none'}",
        f"beside them  {len(init.get('slash_commands') or [])} slash commands, "
        f"{len(init.get('skills') or [])} skills, agents: "
        f"{', '.join(str(a) for a in init.get('agents') or []) or 'none'}",
        f"tokens       {totals['tokens']}, counted by {totals['counted_by']}",
        f"it said      {said['said']!r}",
    ]
    if said["turns"]:
        lines.append(
            f"turns        {said['turns']} in one process, with {said['opening_events']} opening "
            "events"
        )
    for name, window in ((totals["limits"]["last"] or {}).get("windows") or {}).items():
        lines.append(f"limit        {name}: {window['used']:.1%} used")
    return lines


__all__ = ["ASK", "probe", "table"]
