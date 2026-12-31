"""What is told otherwise of a run by the loop that its sessions were flown in: Claude Code, or our
own (`chat.py`), which flies an LLM behind a Chat Completions API.

The robot, its tools and the runner are the same for both, and so is most of what `pack`, `status`,
`timing` and `compare` say. Whatever is not the same stands here, side by side, and their sentences
take it from here. `pack.hosted` has the same for the LLM and whoever hosts it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .ledger import HOW, LONG_WAIT_S, Flight
from .llms import KNOWN
from .pilot import CHAT

WINDOW = "CLAUDE_CODE_AUTO_COMPACT_WINDOW"
"""The setting that says how full a session's context may get before Claude Code sums it up."""
CAPPED = "max_answers"
"""Why a pilot has stopped, by the ledger, where its session had had as many answers as
`--most-answers` gives it."""
SPEECHLESS = "no_answer"
"""And where the LLM came to no answer: each was cut off at its most tokens, or empty."""
LONG = f"longer than {LONG_WAIT_S / 60:g} minutes at a stretch"
"""How long our loop waits for the service until the ledger has that as a wait."""


@dataclass(frozen=True)
class Service:
    """Whoever hosts LLMs behind a Chat Completions API, in words."""

    host: str
    name: str
    """What that host calls the service."""
    effort: str
    """What its own description says of an effort."""


SERVICES = {
    "nebius": Service(
        host="Nebius",
        name="Nebius Token Factory",
        effort="Nebius's API takes that value, and the API's own description, as it was read on "
        "28 December 2026, does not say what comes of it",
    )
}
"""By `--billing`, and at the address that `APIS` has for it. The description is Nebius's
openapi.json, version 20261222-08d2c6485: `reasoning_effort` may be none, minimal, low, medium,
high, xhigh or max."""


@dataclass(frozen=True)
class Loop:
    """Whatever calls the LLM and hands its calls to the robot's server, in words."""

    ours: bool
    """Whether it is `chat.py`."""
    name: str
    """What it is called among the parts of the system."""
    version: str
    """And where it is told which one it was."""
    prompt: str
    """What the hash beside it is of."""
    does: str
    """What it is there for in an episode."""
    harness: str
    """How it is set up, before its tools are named."""
    plays: str
    """What it makes of an answer. Claude Code's makers tell that of theirs."""
    shows: str
    """How the pictures reach the LLM."""
    names: str
    """What is told of a picture's file."""
    begins: str
    """What there is of RoboLab in the part of its system prompt that is not our prompt."""
    memory: str
    anew: str
    """What each session has of its own."""
    alone: str
    """The same, as a disclosure."""
    set_up: str
    """The disclosure of its flags and its settings."""
    full: str
    """What happens as the context fills, with room for what was counted."""
    shown_by: str
    """What tells that something was taken out, before the number of sessions."""
    breaks: str
    """What a session breaks off for, and goes on after."""
    lost: str
    """What becomes of a call that was in the air then."""
    waits: str
    """What neither the pilot's time nor a decision's holds."""
    waited: str
    """How often it waited by itself, with room for that number."""
    fell: str
    """Why a decision is left out of the two times."""
    held: str
    """Which waits are in them all the same."""
    accounts: str
    """Who says what a session came to."""
    ends: Mapping[str, str]
    """`ledger.HOW` as it holds here, by what `end_of` answers."""
    # in the lines of `status` and `timing`
    summed_up: str
    cut: str
    waiting: str
    left_out: str
    stands_still: str
    unless: str
    price: str
    no_price: str


def loop_of(frozen: Mapping[str, Any]) -> Loop:
    """The loop that a run with these settings was flown in, or one that a survey tells of."""
    return _ours(frozen) if by_chat(frozen) else _claude_code(frozen)


def by_chat(frozen: Mapping[str, Any]) -> bool:
    return (frozen.get("session") or {}).get("billing") in CHAT


def kept_of(frozen: Mapping[str, Any]) -> dict[str, Any]:
    """What a survey keeps of these settings, so that `loop_of` still tells whose loop it was. It
    is nothing for Claude Code's, which is what a survey without it is taken for."""
    return {"session": {"billing": frozen["session"]["billing"]}} if by_chat(frozen) else {}


def end_of(flight: Flight) -> str:
    """How a flight ended, as `ledger.HOW` has it, but for a session that was given no more answers,
    and one whose LLM came to none. To the ledger the pilot of each has stopped, and whoever reads
    of it has to know them apart."""
    named = (why for why in (CAPPED, SPEECHLESS) if flight.why.startswith(why))
    return next(named, flight.how) if flight.how == "pilot_done" else flight.how


def flag(frozen: Mapping[str, Any], name: str) -> str:
    """What followed this flag as the sessions were started, or nothing where it was not given."""
    flags = [str(word) for word in frozen["session"].get("flags") or []]
    return flags[flags.index(name) + 1] if name in flags[:-1] else ""


def _claude_code(frozen: Mapping[str, Any]) -> Loop:
    session = frozen.get("session") or {}
    own = bool(session.get("own_sign_in"))
    window = str((session.get("environment") or {}).get(WINDOW) or "")
    when = (
        f"nears {int(window):,} tokens, or the LLM's own limit where that is less"
        if window.isdigit()
        else "nears a limit that is Claude Code's own"
    )
    folders = (
        "an empty working folder. It is signed in as Claude Code is on that computer, and has what "
        "else is set up for it there"
        if own
        else "an empty working folder and a new configuration folder"
    )
    version = f"Claude Code {frozen.get('claude_code', '')}"
    breaks = "a usage limit, an outage, a lost connection or a crash of Claude Code"
    return Loop(
        ours=False,
        name="Claude Code",
        version=version,
        prompt="one system prompt",
        does="Claude Code, which calls it and keeps its session",
        harness=f"{version}, headless, one session an episode. Its system prompt is replaced by "
        "ours and its built-in tools are removed.",
        plays="",
        shows="",
        names=", and the path of the file that Claude Code keeps it in, which says nothing of the "
        "task",
        begins="",
        memory="Roboglot's own memory and Claude Code's are both off.",
        anew=" and an empty working folder"
        if own
        else ", an empty working folder and a new configuration folder",
        alone=f"Each episode has a Claude Code session of its own, with {folders}. Its memory, "
        "CLAUDE.md files and connectors are off, so nothing carries over from one episode to the "
        "next.",
        set_up="Claude Code's system prompt is replaced by ours and its built-in tools are "
        "removed. Its flags: {flags}. Its settings: {settings}.",
        full=f"Claude Code sums a session up by itself once its context {when}.{{summed}} And it "
        "takes the oldest pictures out, without a word, once all of them together are too much for "
        "one request.{cut}{left}",
        shown_by="That shows in an answer that had less to read than the one before it, and did in",
        breaks=breaks,
        lost="",
        waits="a wait for a limit or an outage",
        waited="Claude Code waited for a usage limit by itself in {limits} of {sessions}, and "
        "nothing is said to the LLM then.",
        fell=f"{breaks} fell in them",
        held="",
        accounts="Claude Code's accounts of the sessions",
        ends=HOW,
        summed_up="summed up by Claude Code on its way",
        cut="went on with less to read, as where Claude Code takes the oldest pictures out",
        waiting="waiting for a limit or an outage",
        stands_still="any wait for a usage limit among it",
        left_out="a limit, an outage or a crash",
        unless="if no usage limit stops it before",
        price="at list price, as Claude Code reckons it",
        no_price="",
    )


def _ours(frozen: Mapping[str, Any]) -> Loop:
    from .chat import ANSWER_S, CONNECT_S, CUT_OFF, FULL_TRIES, POOR_IN_A_ROW, WRITTEN

    longest, most = flag(frozen, "--longest-answer"), flag(frozen, "--pictures")
    answers, host = flag(frozen, "--most-answers"), SERVICES[frozen["session"]["billing"]].host
    cut_off = f"cut off at {int(longest):,} tokens" if longest.isdigit() else "cut off"
    capped = (
        f" A session has {int(answers):,} answers at most. After the last of them no request goes "
        "out, and it ends, also where the episode still runs."
        if answers.isdigit()
        else ""
    )
    pictures = (
        f"One request holds at most {most} pictures. Where there would be more, the oldest are "
        f"taken out until {int(most) // 2} or fewer are left, or only those of the last look, "
        "and a line in their place says so."
        if most.isdigit()
        else "The oldest pictures are taken out, and a line in their place says so."
    )
    pictures += (
        f" Once the service has turned a request down {FULL_TRIES} times because it was busy, "
        "every other try has none but those of the last look, and where it takes one of these, the "
        "older ones are gone in the same way. Where that look was a close-up alone, the last one "
        "at the whole stays too.{busy}"
    )
    where = "a message right after the tools' answers"
    if flag(frozen, "--pictures-in") == "answers":
        where = "the answer of the tool that took it"
    *more, last_mark = (f"`{one}`" for one in WRITTEN)
    marks = f"it begins with {', '.join(more)} or {last_mark}"
    quality = flag(frozen, "--picture-quality")
    again = f", which our loop saves again at quality {quality} in the same size" if quality else ""
    known = KNOWN.get(str(frozen.get("llm")))
    dropped = "" if known and not known.drops else ", or of thinking that its template dropped"
    unit = counted = last = ""
    if flag(frozen, "--points-in") == "thousandths":
        unit = " but the unit of its pixels"
        counted = (
            " It is told that a pixel is counted in thousandths of its picture's width and "
            "height. Our loop makes those into pixels for Roboglot's server, and the pixels in "
            "what that says into thousandths."
        )
        last = ", and last what a pixel is counted in (`WORDS` in `evalrun/pointing.py`)"
    return Loop(
        ours=True,
        name="our own loop",
        version="our own loop that calls it (`evalrun/chat.py`)",
        prompt="one prompt of ours",
        does="our own loop, which calls it, hands what it asks for to Roboglot's server and keeps "
        "its session",
        harness="Custom: an agent loop of our own, `evalrun/chat.py`, open source with the rest of "
        "Roboglot, one session an episode. Its system prompt is what Roboglot's server says of "
        f"itself to every pilot, and then ours{last}. Our loop leaves out of the server's words on "
        "itself and on its tools whatever this pilot has not got: the other tools, task files, "
        "other robots and somebody to ask, and the three fields of a verdict that are for those "
        "(`NOT_HERE` and `NOT_ASKED` in `evalrun/chat.py`).",
        plays=" The calls of one answer are played one after another in the LLM's order, and "
        f"nothing is changed in what it asked for{unit}: arguments that are no JSON come back to "
        "it as an error, and are left out of its own call in what it is sent from then on."
        f"{counted} An answer "
        "without a call ends its turn. So does the word of Roboglot's server that the episode is "
        f"over: no request goes out after that. An answer that was {cut_off}, was empty, or had a "
        f"call written into its text that the service did not read as one ({marks}), is dropped "
        "and asked for again, after a cut with a message that says so and has the LLM think less, "
        f"and {POOR_IN_A_ROW} such in a row end the session. A "
        "request that meets a rate limit, or a service that is busy or gone, is sent again after "
        f"a wait, and one that is not connected within {CONNECT_S:g} seconds or not answered "
        f"within {ANSWER_S[0]:g} is given up and sent again, the first time at once.{capped}",
        shows=f"{again}, in {where}, each under the caption that Roboglot's server gave it",
        names=". No path of a file comes with them",
        begins=" Nor has what the server says of itself, with which the system prompt begins.",
        memory="Roboglot's own memory is off, and our loop has none.",
        anew=", an empty working folder and a new file for its conversation",
        alone="Each episode has a session of its own, with an empty working folder and a new file "
        "for its conversation. Our loop reads and keeps nothing else, so nothing carries over from "
        "one episode to the next.",
        set_up="The system prompt is what Roboglot's server says of itself to every pilot "
        "(`INSTRUCTIONS` in `roboglot/mcp_server.py`), without what this one has not got "
        f"(`NOT_HERE` in `evalrun/chat.py`), and then ours{last}. The flags of our loop: "
        "{flags}. It has no other settings.",
        full=f"Nothing is ever summed up, and our loop takes no text out.{{held}} {pictures} A "
        "request that the service turns down for its pictures or its length goes again with as "
        "many of them as it names, or with half as many, and there are never more from then "
        "on.{fewer} What it turns down even so ends the session.{cut}{left}",
        shown_by="An answer that had less to read than the one before it tells of pictures that "
        f"went{dropped}, and there was one in",
        breaks="a rate limit, an overload or an outage of the service, a lost connection or a "
        "crash of our loop",
        lost=f' A call whose answer was lost with it is answered with: "{CUT_OFF}"',
        waits="a wait for a rate limit, an overload or an outage of the service",
        waited="Where a request meets a rate limit, or a service that is busy or gone, our loop "
        "waits and sends it again by itself, and says nothing of it to the LLM but the line in the "
        f"place of pictures that it takes out.{{retried}} It waited for {LONG} in {{long}} of "
        "{sessions}.",
        fell=f"their session broke off in them, or waited for the service for {LONG}",
        held=" Where our loop waited for less than that, before it sent a request again that had "
        "met a rate limit or a service that was busy or gone, that is in the times.",
        accounts="our loop's accounts of the sessions",
        ends={
            **HOW,
            "outage": "a rate limit or an outage of the service outlasted the wait allowed",
            CAPPED: "the session had had all the answers it may have, with the episode still "
            "running",
            SPEECHLESS: f"the LLM came to no answer, {POOR_IN_A_ROW} times in a row, with the "
            "episode still running",
        },
        summed_up="summed up (our loop never does that)",
        cut="went on with less to read, as where our loop takes the oldest pictures out",
        waiting="waiting for the service, or for a session that broke off to go on",
        stands_still="any wait for a rate limit or an outage among it",
        left_out="a break of the session or a long wait for the service",
        unless="if no rate limit and no outage holds it up",
        price=f"at {host}'s list price",
        no_price="what it cost is not known here, since the LLM has no price in `llms.KNOWN`",
    )


__all__ = [
    "SERVICES",
    "WINDOW",
    "Loop",
    "Service",
    "by_chat",
    "end_of",
    "flag",
    "kept_of",
    "loop_of",
]
