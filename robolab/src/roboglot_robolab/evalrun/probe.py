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
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .chat import (
    POOR_IN_A_ROW,
    RETRIES_S,
    WAITED_OUT,
    Answer,
    Call,
    Conversation,
    Service,
    Trouble,
    answer_of,
    as_said,
    saved_at,
)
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
"""How far off each of them may be. What stands on the table is about as large."""
TIMES = 3
"""How often it is asked in each unit, and the worst answer counts. On 29 December 2026 Qwen3.8 27B,
asked for pixels, was 250, 16 and 10 off: it counts them otherwise from one answer to the next. Kimi
K3.1 Pro was 1 off at most in 20 answers, and Nemotron 3.5 Super VL, by thousandths, 16."""
TOLD = "One of your tools takes a picture, and with the other you point at spots in it."
WHERE = (
    "Take one picture. Then say where in it the middle of each of the four discs is, all four with "
    "one call of point."
)


def _tool(name: str, does: str, **takes: Any) -> dict[str, Any]:
    asked = {"type": "object", "properties": takes, "required": [*takes]}
    return {
        "type": "function",
        "function": {"name": name, "description": does, "parameters": asked},
    }


LOOK = _tool("look", "Takes a picture.")
POINT = _tool(
    "point",
    "Points at spots in the picture.",
    spots={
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
    },
)


def probe(
    recipe: Recipe, folder: Path, base: Mapping[str, str], *, longest_s: float = LONGEST_S
) -> dict[str, Any]:
    """Runs the session and answers everything it said of itself. Its record is left in `folder`.
    One that opened with anything but what was asked for is ended there and then."""
    points: dict[str, Any] = {}
    if recipe.by_chat:
        points = points_of(recipe, base, folder, longest_s=longest_s)
        ways = recipe.ways or ways_of(recipe.llm)
        recipe = replace(recipe, ways=replace(ways, points_in=points["unit"] or UNITS[0]))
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


@dataclass(frozen=True)
class Found:
    """What came of asking in one unit: its worst answer."""

    why: str = ""
    """What kept it from an answer that names all four marks."""
    off_px: int | None = None
    """How far off the worst of the four is, if this is their unit."""
    spots: dict[str, tuple[float, float]] = field(default_factory=dict)
    silent: bool = False
    """Whether the service gave no answer at all."""

    @property
    def far(self) -> float:
        return math.inf if self.off_px is None else self.off_px

    @property
    def near(self) -> bool:
        return self.far <= NEAR_PX

    @property
    def words(self) -> str:
        return self.why or f"it is {self.off_px} px off" + " at most" * self.near


def points_of(
    recipe: Recipe, base: Mapping[str, str], folder: Path, *, longest_s: float = LONGEST_S
) -> dict[str, Any]:
    """Asks the LLM where `MARKS` are, told of a pixel what a pilot is told, and answers how many
    pixels off it is. Where nobody has said what it counts one in, it is asked by each of `UNITS`
    and flown with the one that fits best. A question that got no answer is no pass: a session that
    calls nothing may go well all the same, and the flights would go beside everything. It is the
    last question too, since the next one would get none either."""
    ways = recipe.ways or ways_of(recipe.llm)
    named, until = ways.points_in, time.monotonic() + longest_s
    folder.mkdir(parents=True, exist_ok=True)
    asked: dict[str, Found] = {}
    for unit in sorted(("pixels", "thousandths"), key=lambda one: one != named):
        one = _asked(recipe, ways, unit, base, folder / f"points-{unit}.jsonl", until)
        asked[unit] = one
        if one.silent or (unit == named and one.near):
            break
    best = min(asked, key=lambda unit: asked[unit].far)
    found: dict[str, Any] = {
        "unit": named or (best if asked[best].near else ""),
        "asked": {unit: {"said": one.words, **vars(one)} for unit, one in asked.items()},
    }
    what = ""
    if not asked[best].near:
        silent = any(one.silent for one in asked.values())
        what = "whether it finds the marks in a picture did not come out"
        what = what if silent else "it did not find the marks in a picture"
    elif named and best != named:
        unsure = f"whether --points-in {named} is right did not come out"
        what = unsure if asked[named].off_px is None else f"--points-in {named} is wrong for it"
    if what:
        found["objections"] = [f"{what}: {_by(found)}"]
    return found


def _asked(
    recipe: Recipe, ways: Ways, unit: str, base: Mapping[str, str], kept: Path, until: float
) -> Found:
    """What it answers, asked as a session asks: by the same conversation, with the picture where a
    flight has it, and again after an answer that is none. No request goes out after `until`, nor
    after an answer that is far off."""
    key = base[BILLINGS[recipe.billing]].strip()
    drawn = {"temperature": ways.temperature, "top_p": ways.top_p}
    service = Service(
        recipe.api or APIS[recipe.billing],
        key,
        {
            "model": recipe.llm,
            "reasoning_effort": recipe.effort,
            "max_tokens": ways.longest_answer,
            **{name: float(value) for name, value in drawn.items() if value},
            "tools": [LOOK, POINT],
            "tool_choice": "auto",
        },
    )
    messages = _question(kept, ways, unit)
    whole: list[Found] = []
    poor = 0
    while len(whole) < TIMES and (not whole or whole[-1].near):
        try:
            if time.monotonic() > until:
                raise Trouble("unknown", "the time was up")
            answer = _answer(service, messages, until)
        except Trouble as e:
            words = e.words.replace(key, "<removed>")[:200]
            return Found(f"no answer came: {words}", silent=True)
        spots = _spots(answer)
        if len(spots) == len(MARKS):
            whole.append(Found("", _off(spots, unit), spots))
            poor = 0
        elif (poor := poor + 1) == POOR_IN_A_ROW:
            what = f"it named {len(spots) or 'none'} of the {len(MARKS)} marks"
            return Found(f"its answer was {answer.poor}" if answer.poor else what, None, spots)
    return max(whole, key=lambda one: one.far)


def _question(kept: Path, ways: Ways, unit: str) -> list[dict[str, Any]]:
    """A look that the LLM has taken, and its picture, as `chat.Conversation` tells them in a
    flight."""
    look = Call("call-0-1", "look", {})
    asks = as_said(Answer("", "", "", "", (look,), ""))
    mime, data = saved_at(ways.picture_quality, "image/png", _picture())
    picture = {"mime": mime, "data": data, "caption": "camera marks:"}
    talk = Conversation(kept, resume=False)
    try:
        talk.add("said", words=WHERE)
        talk.add("answer", llm="", usage={}, calls=[{"id": look.id, "tool": "look"}], message=asks)
        talk.add("result", call=look.id, tool="look", text="It is taken.", pictures=[picture])
        told = [TOLD, *filter(None, [Pointing(unit).words])]
        return talk.messages("\n\n".join(told), in_answers=ways.pictures_in == "answers")
    finally:
        talk.close()


def _answer(service: Service, messages: Sequence[Mapping[str, Any]], until: float) -> Answer:
    """The service's answer, which is waited for as in a session, and with a word on each wait."""
    waits = iter(RETRIES_S)
    while True:
        try:
            return answer_of(service.ask(messages), 1, set())
        except Trouble as e:
            wait_s = max(next(waits, math.inf), e.after_s)
            if e.error not in WAITED_OUT or time.monotonic() + wait_s > until:
                raise
            sys.stderr.write(f"no answer yet ({e.error}): asked again in {wait_s:g} s\n")
            sys.stderr.flush()
            time.sleep(wait_s)


def _picture() -> str:
    """The marks on a grey ground."""
    drawn = Image.new("RGB", USUAL, (200, 200, 200))
    pen = ImageDraw.Draw(drawn)
    for colour, (u, v) in MARKS.items():
        pen.ellipse((u - MARK_PX, v - MARK_PX, u + MARK_PX, v + MARK_PX), fill=colour)
    kept = io.BytesIO()
    drawn.save(kept, "PNG")
    return base64.b64encode(kept.getvalue()).decode("ascii")


def _spots(answer: Answer) -> dict[str, tuple[float, float]]:
    """Where it said that each mark is, in its own numbers."""
    found = {}
    for call in answer.calls:
        spots = call.asked.get("spots")
        for spot in spots if isinstance(spots, list) else []:
            try:
                colour, u, v = str(spot["colour"]).lower(), float(spot["u"]), float(spot["v"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if colour in MARKS and math.isfinite(u) and math.isfinite(v):
                found[colour] = (u, v)
    return found


def _off(said: Mapping[str, tuple[float, float]], unit: str) -> int:
    """How far from its mark the worst of these spots is, in pixels, if this is their unit."""
    wide, high = (side / WHOLE if unit == "thousandths" else 1 for side in USUAL)
    return round(max(math.dist(MARKS[one], (u * wide, v * high)) for one, (u, v) in said.items()))


def _by(points: Mapping[str, Any]) -> str:
    """What came of it by each unit that it was asked for."""
    return " and ".join(f"asked for {unit} {one['said']}" for unit, one in points["asked"].items())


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
            f"points in    {points['unit'] or 'nobody knows what'} (--points-in): {_by(points)}"
        )
    for name, window in ((totals["limits"]["last"] or {}).get("windows") or {}).items():
        lines.append(f"limit        {name}: {window['used']:.1%} used")
    return lines


__all__ = ["ASK", "MARKS", "Found", "points_of", "probe", "table"]
