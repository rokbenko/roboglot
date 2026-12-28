"""What is told otherwise of a run by the loop that its sessions were flown in: Claude Code, or our
own (`chat.py`), which flies an LLM behind a Chat Completions API.

The robot, its tools and the runner are the same for both, and so is most of what `pack`, `status`,
`timing` and `compare` say. Whatever is not the same stands here, side by side, and their sentences
take it from here. `pack.HOSTED` has the same for the LLM and whoever hosts it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .ledger import HOW
from .pilot import CHAT

WINDOW = "CLAUDE_CODE_AUTO_COMPACT_WINDOW"
"""The setting that says how full a session's context may get before Claude Code sums it up."""


@dataclass(frozen=True)
class Loop:
    """Whatever calls the LLM and hands its calls to the robot's server, in words."""

    ours: bool
    """Whether it is `chat.py`."""
    name: str
    """What it is called among the parts of the system."""
    version: str
    """And where it is told which one it was."""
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
    held: str
    """What the two times hold of such waits."""
    accounts: str
    """Who says what a session came to."""
    ends: Mapping[str, str]
    """`ledger.HOW` as it holds here."""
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
    return Loop(
        ours=False,
        name="Claude Code",
        version=version,
        does="Claude Code, which calls it and keeps its session",
        harness=f"{version}, headless, one session an episode. Its system prompt is replaced by "
        "ours and its built-in tools are removed.",
        plays="",
        shows="",
        names=", and the path of the file that Claude Code keeps it in, which says nothing of the "
        "task",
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
        breaks="a usage limit, an outage, a lost connection or a crash of Claude Code",
        lost="",
        waits="a wait for a limit or an outage",
        waited="Claude Code waited for a usage limit by itself in {limits} of {sessions}, and "
        "nothing is said to the LLM then.",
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
    from .chat import CUT_OFF, POOR_IN_A_ROW

    longest, most = flag(frozen, "--longest-answer"), flag(frozen, "--pictures")
    cut_off = f"cut off at {int(longest):,} tokens" if longest.isdigit() else "cut off"
    pictures = (
        f"One request holds at most {most} pictures. Where there would be more the oldest are "
        f"taken out, down to {int(most) // 2} at once, and a line in their place says so."
        if most.isdigit()
        else "The oldest pictures are taken out, and a line in their place says so."
    )
    return Loop(
        ours=True,
        name="our own loop",
        version="our own loop that calls it (`evalrun/chat.py`)",
        does="our own loop, which calls it, hands what it asks for to Roboglot's server and keeps "
        "its session",
        harness="Custom: an agent loop of our own, `evalrun/chat.py`, open source with the rest of "
        "Roboglot, one session an episode. Its system prompt is what Roboglot's server says of "
        "itself to every pilot, and then ours.",
        plays=" The calls of one answer are played one after another in the LLM's order, and "
        "nothing is changed in what it asked for: arguments that are no JSON come back to it as an "
        f"error. An answer without a call ends its turn. One that was {cut_off}, or was empty, is "
        f"asked for again, and after {POOR_IN_A_ROW} such in a row the session ends. A service "
        "that is busy or gone is waited out.",
        shows=", in a message right after the tools' answers, each under its camera's caption",
        names=". No path of a file comes with them",
        memory="Roboglot's own memory is off, and our loop has none.",
        anew=", an empty working folder and a new file for its conversation",
        alone="Each episode has a session of its own, with an empty working folder and a new file "
        "for its conversation. Our loop reads and keeps nothing else, so nothing carries over from "
        "one episode to the next.",
        set_up="The system prompt is what Roboglot's server says of itself to every pilot "
        "(`INSTRUCTIONS` in `roboglot/mcp_server.py`), and then ours. The flags of our loop: "
        "{flags}. It has no other settings.",
        full=f"Nothing is ever summed up, and our loop takes no text out.{{held}} {pictures} A "
        "request that the service turns down for its pictures or its length goes again with as "
        "many of them as it names, or with half as many, and there are never more from then "
        "on.{fewer} What it turns down even so ends the session.{cut}{left}",
        shown_by="An answer that had less to read than the one before it tells of pictures that "
        "went, or of thinking that the LLM's chat template dropped, and there was one in",
        breaks="a service that was busy or gone, a lost connection or a crash of our loop",
        lost=f' A call whose answer was lost with it is answered with: "{CUT_OFF}"',
        waits="a wait for a service that is busy or gone",
        waited="Our loop asks a service that is busy or gone again by itself, and says nothing of "
        "it to the LLM.{retried}",
        held=" What our loop waited by itself, before it asked a busy service again, is in the "
        "times.",
        accounts="our loop's accounts of the sessions",
        ends={**HOW, "outage": "a service that was busy or gone outlasted the wait allowed"},
        summed_up="summed up, which our loop never does",
        cut="went on with less to read, as where our loop takes the oldest pictures out",
        waiting="waiting out a service that was busy or gone",
        stands_still="any wait for the service among it",
        left_out="a service that was busy or gone, or a crash,",
        unless="if the service stays up",
        price="at the service's list price",
        no_price="what it cost is not known here, since the LLM has no price in `chat.PRICES`",
    )


__all__ = ["WINDOW", "Loop", "by_chat", "flag", "kept_of", "loop_of"]
