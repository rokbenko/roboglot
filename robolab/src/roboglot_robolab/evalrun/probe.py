"""`roboglot-robolab probe`: one session that calls nothing, for the price of a few tokens.

It is started as an episode's session is, but on a robot that brings its own small world, and it is
told to answer one word. What matters is its opening event, which is held to what the runner asks
of every session: a new version of Claude Code is tried out this way before an experiment freezes
it."""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .pilot import Air, Recipe, Session
from .stream import Record, objections, signed_in_by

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
    began = time.monotonic()
    try:
        session.start()
        while session.runs and not found and time.monotonic() - began < longest_s:
            if record.init is not None and opened_s is None:
                opened_s = time.monotonic() - began
                found = objections(record.init, session.expected)
            time.sleep(0.05)
        late = session.runs and not found
        if late or found:
            session.stop()
        ending = session.ending()
        if record.init is not None:
            opened_s = opened_s if opened_s is not None else time.monotonic() - began
            found = objections(record.init, session.expected)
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
        "said": str((record.result or {}).get("result") or "")[:200],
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
        f"claude code  {init.get('claude_code_version')}",
        f"llm          {init.get('model')}, answered by {', '.join(totals['llms']) or 'nobody'}",
        f"signed in by {signed_in_by(init)}",
        f"servers      {', '.join(servers) or 'none'}",
        f"tools        {', '.join(init.get('tools') or []) or 'none'}",
        f"beside them  {len(init.get('slash_commands') or [])} slash commands, "
        f"{len(init.get('skills') or [])} skills, agents: "
        f"{', '.join(str(a) for a in init.get('agents') or []) or 'none'}",
        f"tokens       {totals['tokens']}",
        f"it said      {said['said']!r}",
    ]
    for name, window in ((totals["limits"]["last"] or {}).get("windows") or {}).items():
        lines.append(f"limit        {name}: {window['used']:.1%} used")
    return lines


__all__ = ["ASK", "probe", "table"]
