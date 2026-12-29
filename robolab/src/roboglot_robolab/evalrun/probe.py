"""`roboglot-robolab probe`: one session that calls nothing, for the price of a few tokens.

It is started as an episode's session is, but on a robot that brings its own small world, and it is
told to answer one word. What matters is its opening event, which is held to what the runner asks
of every session: a new version of Claude Code is tried out this way before an experiment freezes
it.

Where a pilot that stops is sent on, the session is asked for its word a second time, in a second
turn of the same process, as a pilot would be told that its episode runs on. So the probe also shows
what no page of Claude Code's says: whether a turn opens with an event of its own, and that the
second account holds the first turn too. Both was so in a real session of 2.1.354, on 22 December
2026.

An LLM behind a Chat Completions API is asked one thing more, before that session: where four marks
are in a picture that is drawn here (`points_of`). One that counts a pixel in another way than
`--points-in` says flies without a single error, and beside everything."""

from __future__ import annotations

import base64
import io
import math
import statistics
import time
import uuid
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .chat import RETRIES_S, WAITED_OUT, Answer, Service, Trouble, answer_of
from .llms import Ways, ways_of
from .loops import SPEECHLESS
from .pilot import APIS, BILLINGS, Air, Recipe, Session
from .pointing import UNITS, USUAL, WHOLE, Pointing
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

MARKS = {"red": (1130, 610), "green": (860, 420), "blue": (1010, 140), "black": (330, 560)}
"""The middle of each disc of that colour, in pixels of a picture as large as `USUAL`. The same
place in thousandths is more than 200 pixels away from each of them."""
MARK_PX = 26
NEAR_PX = 40
"""How far off the middle one of them may be. What stands on the table is about as large."""
WHERE = (
    "Where in the picture is the middle of each of the four discs? Say it with one call of point."
)
POINT = {
    "type": "function",
    "function": {
        "name": "point",
        "description": "Points at spots in the picture.",
        "parameters": {
            "type": "object",
            "properties": {
                "spots": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "colour": {"type": "string", "enum": [*MARKS]},
                            "u": {"type": "number", "description": "the pixel's column"},
                            "v": {"type": "number", "description": "the pixel's row"},
                        },
                        "required": ["colour", "u", "v"],
                    },
                }
            },
            "required": ["spots"],
        },
    },
}


def probe(
    recipe: Recipe, folder: Path, base: Mapping[str, str], *, longest_s: float = LONGEST_S
) -> dict[str, Any]:
    """Runs the session and answers everything it said of itself. Its record is left in `folder`.
    One that opened with anything but what was asked for is ended there and then."""
    points: dict[str, Any] = {}
    if recipe.by_chat:
        points = points_of(recipe, base)
        ways = recipe.ways or ways_of(recipe.llm)
        recipe = replace(recipe, ways=replace(ways, points_in=points["unit"]))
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
        found += points.get("objections", [])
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
        "points": points,
        "totals": totals,
    }


def points_of(recipe: Recipe, base: Mapping[str, str]) -> dict[str, Any]:
    """Asks the LLM where `MARKS` are, told of a pixel what a pilot is told, and answers how many
    pixels off it is. Where nobody has said what it counts one in, it is asked by each of `UNITS`
    and flown with the one that fits best. What it does by itself would not tell: Nemotron counts
    along the picture's width in thousandths then, and along its height in neither."""
    ways = recipe.ways or ways_of(recipe.llm)
    named = ways.points_in
    off: dict[str, int | None] = {}
    spots: dict[str, dict[str, tuple[float, float]]] = {}
    try:
        for unit in sorted(("pixels", "thousandths"), key=lambda one: one != named):
            spots[unit] = _spots(_asked(recipe, ways, unit, base))
            off[unit] = _off(spots[unit], unit)
            if unit == named and _near(off[unit]):
                break
    except Trouble as e:
        # the session meets the same trouble, and says it as an episode's would
        return {"unit": named or UNITS[0], "why": f"it was not asked: {e.error}"}
    best = min(off, key=lambda unit: _far(off[unit]))
    found: dict[str, Any] = {"unit": named or best, "spots": spots, "off_px": off}
    if not _near(off[best]):
        found["objections"] = [f"it points beside the marks in a picture: {_by(off)}"]
    elif named and best != named:
        found["objections"] = [f"--points-in {named} is wrong for it: {_by(off)}"]
    return found


def _asked(recipe: Recipe, ways: Ways, unit: str, base: Mapping[str, str]) -> Answer:
    """The LLM's answer to one request, asked as a session asks (`chat.Pilot`)."""
    told = Pointing(unit).words
    drawn = {"temperature": ways.temperature, "top_p": ways.top_p}
    service = Service(
        recipe.api or APIS[recipe.billing],
        base[BILLINGS[recipe.billing]].strip(),
        {
            "model": recipe.llm,
            "reasoning_effort": recipe.effort,
            "max_tokens": ways.longest_answer,
            **{name: float(value) for name, value in drawn.items() if value},
            "tools": [POINT],
            "tool_choice": "auto",
        },
    )
    look = {"type": "image_url", "image_url": {"url": _picture()}}
    messages: list[dict[str, Any]] = [
        *([{"role": "system", "content": told}] if told else []),
        {"role": "user", "content": [{"type": "text", "text": WHERE}, look]},
    ]
    waits = iter(RETRIES_S)
    while True:
        try:
            return answer_of(service.ask(messages), 1, set())
        except Trouble as e:
            wait_s = next(waits, None)
            if wait_s is None or e.error not in WAITED_OUT:
                raise
            time.sleep(max(wait_s, e.after_s))


def _picture() -> str:
    """The marks on a grey ground, as an address that has the picture in it."""
    drawn = Image.new("RGB", USUAL, (200, 200, 200))
    pen = ImageDraw.Draw(drawn)
    for colour, (u, v) in MARKS.items():
        pen.ellipse((u - MARK_PX, v - MARK_PX, u + MARK_PX, v + MARK_PX), fill=colour)
    kept = io.BytesIO()
    drawn.save(kept, "PNG")
    return "data:image/png;base64," + base64.b64encode(kept.getvalue()).decode("ascii")


def _spots(answer: Answer) -> dict[str, tuple[float, float]]:
    """Where it said that each mark is, in its own numbers."""
    found = {}
    for call in answer.calls:
        spots = call.asked.get("spots")
        for spot in spots if isinstance(spots, list) else []:
            try:
                u, v = float(spot["u"]), float(spot["v"])
            except (KeyError, TypeError, ValueError):
                continue
            if spot.get("colour") in MARKS and math.isfinite(u) and math.isfinite(v):
                found[str(spot["colour"])] = (u, v)
    return found


def _off(said: Mapping[str, tuple[float, float]], unit: str) -> int | None:
    """How far from its mark the middle one of these spots is, in pixels, if this is their unit."""
    wide, high = (side / WHOLE if unit == "thousandths" else 1 for side in USUAL)
    far = [math.dist(MARKS[colour], (u * wide, v * high)) for colour, (u, v) in said.items()]
    return round(statistics.median(far)) if far else None


def _far(off: int | None) -> float:
    return math.inf if off is None else off


def _near(off: int | None) -> bool:
    return _far(off) <= NEAR_PX


def _by(off: Mapping[str, int | None]) -> str:
    """How far off it is, by each unit that it was asked for."""
    return " and ".join(
        f"asked for {unit} it named none" if px is None else f"asked for {unit} it is {px} px off"
        for unit, px in off.items()
    )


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
    if said["points"]:
        points = said["points"]
        lines.append(
            f"points in    {points['unit']} (--points-in): "
            f"{points.get('why') or _by(points['off_px'])}"
        )
    for name, window in ((totals["limits"]["last"] or {}).get("windows") or {}).items():
        lines.append(f"limit        {name}: {window['used']:.1%} used")
    return lines


__all__ = ["ASK", "MARKS", "points_of", "probe", "table"]
