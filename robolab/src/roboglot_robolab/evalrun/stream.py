"""What a session says while it runs: read line by line as it comes, kept, added up and judged.

`claude -p --output-format stream-json --verbose` prints one JSON object a line. Each goes into the
episode's `stream.jsonl` as it arrives, with every picture replaced by what it was (`sha256`,
`bytes`, `width`, `height`): the frames themselves are in RoboLab's own files, and one episode's
pictures would otherwise be a hundred megabytes of text. The runner adds `received`, the Unix time
the line came, and lines of its own of the type `runner`.

Three questions are answered here from those lines:

- **May this session fly?** `objections` holds its opening `system/init` event to what the runner
  asked for: the robot's tools and nothing else, the one server connected, the LLM, the version of
  Claude Code and the sign-in it was told to use.
- **What did it come to?** `Record.totals`: turns, tool calls, tokens, the LLMs that really
  answered, the cost as Claude Code reports it, and the share of each usage limit.
- **Why did it end?** `ending_of`, for a turn as for its process. A usage limit, an outage, a lost
  connection or a crash is not the pilot's doing, and the same session goes on after it. Everything
  else is how the episode ended, or how a turn did that the runner sends on (`pilot.SEND_ON`).

`chat.py`, which flies in Claude Code's place where the LLM is not Claude, prints the same events.

The shapes are those of a real session of Claude Code 2.1.353 and of the pages at
code.claude.com/docs (headless, agent-sdk/typescript, errors), read on 21 December 2026.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import io
import json
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

LONGEST_TEXT = 100_000
"""A string longer than this is kept as its beginning and its hash. No answer of Roboglot's or of
an LLM's is near it, so it is a file or a picture in a wrapping this module does not know."""
PICTURE_HEADS = ("iVBORw0KGgo", "/9j/")
PICTURE_FORMATS = ("PNG", "JPEG")
"""How the two kinds of picture that can arrive begin in base64, and what a decoder may take them
for. The robot's server sends one of them, and Claude Code is free to make the other of it."""

SESSIONS_OWN = "the session's own account"
OUR_SUM = "our sum over its answers, with the output counted short"
"""Who counted an episode's tokens."""

OUTSIDE = ("rate_limit", "overloaded", "server_error")
"""The errors of Claude Code's `error` field that are the service's state and not the session's:
a usage limit or a throttle, a server at capacity, a server that failed (agent-sdk/typescript)."""
OPERATORS = (
    "authentication_failed",
    "oauth_org_not_allowed",
    "account_on_hold",
    "billing_error",
    "cloud_credential_error",
    "model_not_found",
)
"""Those that are the account's or the settings', so the next session would end the same way."""
OUTSIDE_STATUS = (408, 429, *range(500, 600))
"""HTTP answers that say the same of the service where the `error` field is `unknown`."""
NETWORK_WORDS = (
    "unable to connect",
    "connection refused",
    "connection error",
    "connection dropped",
    "connection lost",
    "connection closed",
    "connection was closed",
    "can't reach the api server",
    "no internet route",
    "couldn't connect through your proxy",
    "timed out",
    "idle timeout",
    "response stalled",
    "response stopped arriving",
    "response never arrived",
    "response above may be incomplete",
    "before a response was produced",
    "no response from api",
    "went to sleep",
    "was aborted",
    "terminated",
    "fetch failed",
    "getaddrinfo",
    "econnre",
    "temporarily limiting requests",
)
"""How a lost connection or a short throttle reads: the messages of the errors page, and those the
network library under Claude Code has of its own. There is no HTTP status with them, and the `error`
field is not documented to be any one value."""


def without_pictures(value: Any, keep: Path | None = None) -> Any:
    """`value` with each picture in it replaced by what it was."""
    if isinstance(value, dict):
        return {key: without_pictures(item, keep) for key, item in value.items()}
    if isinstance(value, list):
        return [without_pictures(item, keep) for item in value]
    if isinstance(value, str) and len(value) > 64:
        head = value[:64]
        bare = value.split("base64,", 1)[1] if "base64," in head else value
        if bare.startswith(PICTURE_HEADS):
            picture = picture_facts(bare, keep)
            if picture is not None:
                return picture
        if len(value) > LONGEST_TEXT:
            whole = hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()
            return {"sha256": whole, "characters": len(value), "begins": value[:200]}
    return value


def picture_facts(text: str, keep: Path | None = None) -> dict[str, Any] | None:
    """What a record says of a picture in place of it, or nothing where this is none."""
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None
    sha = hashlib.sha256(data).hexdigest()
    width = height = 0
    kind = "bin"
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data), formats=PICTURE_FORMATS) as image:
            width, height = image.size
            kind = (image.format or "bin").lower()
    except Exception:  # Pillow raises whatever a broken file makes its readers raise
        pass
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        path = keep / f"{sha}.{kind}"
        if not path.exists():
            path.write_bytes(data)
    return {"sha256": sha, "bytes": len(data), "width": width, "height": height, "kind": kind}


def windows_of(info: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """A `rate_limit_event`'s windows by name: the share used, when it resets, and its status.

    `unifiedWindows` holds each of them on the subscription (seen: `seven_day`; every other is
    read alike). An event without that map says one window's numbers at its top."""
    windows = info.get("unifiedWindows")
    if not isinstance(windows, dict) or not windows:
        windows = {str(info.get("rateLimitType") or "limit"): info}
    found: dict[str, dict[str, Any]] = {}
    for name, said in windows.items():
        if isinstance(said, dict) and isinstance(said.get("utilization"), int | float):
            found[str(name)] = {
                "used": float(said["utilization"]),
                "resets": _number(said.get("resetsAt")),
                "status": str(said.get("status") or ""),
            }
    named = str(info.get("rateLimitType") or "limit")
    if info.get("status") == "rejected" and named not in found:
        # the one that turned the session away is used up, whether or not a share is said of it
        resets = _number(info.get("resetsAt"))
        found[named] = {"used": 1.0, "resets": resets, "status": "rejected"}
    return found


def _number(said: Any) -> float:
    """What a field holds that should be a number, and 0 where it is none."""
    try:
        return float(said or 0)
    except (TypeError, ValueError):
        return 0.0


def _pictures_in(kept: Any) -> list[dict[str, Any]]:
    """The pictures of what `without_pictures` answered."""
    if isinstance(kept, dict):
        if "sha256" in kept and "width" in kept:
            return [kept]
        kept = list(kept.values())
    if not isinstance(kept, list):
        return []
    return [picture for item in kept for picture in _pictures_in(item)]


def limits_of(event: Mapping[str, Any]) -> dict[str, Any]:
    """What a `rate_limit_event` says that a run is steered by, and when it said so."""
    info = event.get("rate_limit_info")
    info = info if isinstance(info, dict) else {}
    return {
        "at": _number(event.get("received")),
        "windows": windows_of(info),
        "status": str(info.get("status") or ""),
        "resets": _number(info.get("resetsAt")),
        "overage": bool(info.get("isUsingOverage")),
    }


class Record:
    """One episode's stream, across every process its session was run in.

    One thread feeds it, the one that reads the session's output. What it has understood is in
    plain attributes any thread may look at."""

    def __init__(
        self, path: Path, *, secrets: Sequence[str] = (), pictures: Path | None = None
    ) -> None:
        """`secrets` are never written, whoever says them. `pictures` is a folder to keep each
        picture in, by its hash, for a person to look at what the pilot saw."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = open(path, "ab")  # noqa: SIM115 - it lives as long as the record
        self._writing = threading.Lock()
        self._secrets = [secret.encode() for secret in secrets if secret]
        self._pictures = pictures
        self._unkept = 0

        self.init: dict[str, Any] | None = None
        """The opening event of the process running now, or of its turn. `result` is what its turn
        ended with, and None while one runs."""
        self.result: dict[str, Any] | None = None
        self.error = ""
        """The `error` of its last answer that was one, and the words that came with it."""
        self.error_words = ""
        self.heard = time.monotonic()
        """When the last line came."""
        self.waits_until = 0.0
        """Until when, on `time.monotonic`'s clock, Claude Code said it waits before a retry."""
        self.failed_s = 0.0
        """How long the requests took, all together, that our own loop said brought no answer."""
        self.retrying = ""
        """The error Claude Code said last that it tries again after, until something else comes."""
        self.retrying_words = ""
        """And the service's own words for it, where our own loop asked."""
        self.unanswered = 0.0
        """Since when, in Unix time, the service has answered nothing that it was asked, and 0 where
        it has. A usage limit is no such case, and is in `limit_waits`."""
        self.waiting_for_limit = False
        self.limit_waits: list[list[float]] = []
        """From when to when Claude Code itself waited for a usage limit, in Unix time."""
        self.first_limits: dict[str, Any] = {}
        self.last_limits: dict[str, Any] = {}

        self._results: dict[str, Any] = {}
        self._answers: dict[str, dict[str, Any]] = {}
        self._calls: dict[str, tuple[str, str]] = {}
        self._chains: dict[str, dict[str, Any]] = {}
        """What came of each `robot_run_verbs`, which is several verbs in one call: whether every
        step was done, whether the episode ended in it, and the verbs of the steps that ran."""
        self._given = 0.0
        """When it was last given anything to go on from: its opening, or a tool's answer."""
        self._spans: dict[str, list[float]] = {}
        """From when to when the robot could be doing what each answer asked for: since the last
        thing the LLM was given before it, until the last of its own calls was answered."""
        self._asked_in: dict[str, str] = {}
        """Which answer each call is in."""
        self._pictures_seen = self._picture_bytes = 0
        self._summed_up: list[int] = []
        """How many answers there were each time its context was summed up."""
        self._fewer = 0
        """The most pictures the service took in one request, where it turned more of them down."""
        self._busy_cuts = 0
        """How often all pictures but the last look's went, since the service was full."""
        self.sent_on = 0
        """How often it was sent on after a turn that ended while its episode ran."""
        self.unheard = False
        """Whether it was sent on and has said nothing since."""
        self.openings = 0
        """How many opening events there were."""
        self._retries: Counter[str] = Counter()
        self._denied: Counter[str] = Counter()

    @classmethod
    def reread(cls, path: Path, session: str) -> Record:
        """What a kept stream says of one session, for a runner that was not there when it flew.
        The file is only read."""
        record = cls(Path(os.devnull))
        record.path = path
        with open(path, "rb") as kept:
            for line in kept:
                with contextlib.suppress(ValueError, TypeError, AttributeError):
                    event = json.loads(line)
                    if event.get("type") == "runner":
                        if event.get("session") == session:
                            record._marked(event)
                    elif event.get("session_id") == session:
                        record._understand(event)
        record.close()
        return record

    # ── the lines ────────────────────────────────────────────────────────────────────────────

    def begin_process(self, **said: Any) -> None:
        """Another process of the session, or of another try at one, speaks from here on."""
        self.init = None
        self.waits_until, self.waiting_for_limit = 0.0, False
        self.mark("start", **said)

    def send_on(self, session: str, words: str) -> None:
        """The session is told `words` after a turn that ended while its episode runs on."""
        self.mark("sent_on", session=session, said=words)

    def _marked(self, line: Mapping[str, Any]) -> None:
        """What a line of the runner's own changes. A `start` begins another process of the session,
        and `sent_on` another turn: what the one before ended with is no word on that one."""
        if line["event"] not in ("start", "sent_on"):
            return
        self.result = None
        self.error = self.error_words = self.retrying = ""
        self.unanswered = 0.0
        self.heard = time.monotonic()
        self.unheard = line["event"] == "sent_on"
        self.sent_on += self.unheard

    def forget(self) -> None:
        """What a session that never could act added up to is not the episode's."""
        self._results, self._answers, self._calls, self._chains = {}, {}, {}, {}
        self._spans, self._asked_in = {}, {}
        self._pictures_seen = self._picture_bytes = self.sent_on = 0
        self._fewer = self._busy_cuts = 0
        self._summed_up = []
        self._retries, self._denied = Counter(), Counter()
        self.limit_waits = []

    def mark(self, event: str, **said: Any) -> None:
        """A line of the runner's own."""
        line = {"type": "runner", "event": event, "received": round(time.time(), 3), **said}
        self._write(line)
        self._marked(line)

    def _write(self, line: Mapping[str, Any]) -> None:
        data = as_line(line, self._secrets)
        with self._writing:
            if self._file.closed:
                return
            try:
                self._file.write(data)
                self._file.flush()
            except OSError:
                # a full disk: what the line says counts all the same, and the ledger, which has
                # no room either, is what stops the run
                self._unkept += 1

    def close(self) -> None:
        with self._writing:
            self._file.close()

    def feed(self, line: bytes) -> dict[str, Any] | None:
        """Takes one line of the session's output, keeps it, and answers the event it was.

        Whatever a line does here costs no more than what it said. The thread that reads the
        session reads on, or the pipe would fill and the session stand still for ever."""
        self.heard = time.monotonic()
        # before anything is made of it: an error's words go to the ledger and the terminal too
        line = clean(line, self._secrets)
        if not line.strip():
            return None
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            event = None
        if not isinstance(event, dict):
            self.mark("not_json", line=line[:2000].decode("utf-8", "replace"))
            return None
        try:
            event = without_pictures(event, self._pictures)
            event["received"] = round(time.time(), 3)
            self._write(event)
            self._understand(event)
        except Exception as e:
            words = line[:2000].decode("utf-8", "replace")
            self.mark("not_understood", why=f"{type(e).__name__}: {e}"[:500], line=words)
        return event

    def _understand(self, event: dict[str, Any]) -> None:
        self.unheard = False
        kind, subtype = event.get("type"), event.get("subtype")
        received = float(event.get("received") or time.time())
        failed_s = _number(event.get("failed_after_ms")) / 1000
        self.failed_s += failed_s
        if kind in ("assistant", "user", "result"):
            self.retrying = ""
            if self.waiting_for_limit:
                self.limit_waits[-1][1] = received
                self.waiting_for_limit = False
        if kind == "system" and subtype == "init":
            self.init = event
            self.openings += 1
            self._given = received
        elif kind == "system" and subtype == "api_retry":
            self.retrying = str(event.get("error") or "unknown")
            self.retrying_words = str(event.get("words") or "")
            self._retries[self.retrying] += 1
            wait_s = _number(event.get("retry_delay_ms")) / 1000
            self.waits_until = time.monotonic() + wait_s
            if isinstance(event.get("usage_limit"), dict):
                if not self.waiting_for_limit:
                    self.limit_waits.append([received, received])
                self.waiting_for_limit = True
                self.limit_waits[-1][1] = received + wait_s
            elif not self.unanswered:
                self.unanswered = received - failed_s
        elif kind == "system" and subtype == "compact_boundary":
            self._summed_up.append(len(self._answers))
        elif kind == "system" and subtype == "fewer_pictures":
            self._fewer = int(_number(event.get("most")))
        elif kind == "system" and subtype == "last_look_alone":
            self._busy_cuts += 1
        elif kind == "system" and subtype == "permission_denied":
            self._denied[str(event.get("tool_name") or "")] += 1
        elif kind == "rate_limit_event":
            self.last_limits = limits_of(event)
            self.first_limits = self.first_limits or self.last_limits
        elif kind == "assistant":
            self.waits_until = 0.0
            self._answered(event)
        elif kind == "user":
            # in the message, which is what the LLM is given: the event has them once more, as the
            # tool gave them
            given = _pictures_in(event.get("message"))
            self._pictures_seen += len(given)
            self._picture_bytes += sum(int(_number(picture.get("bytes"))) for picture in given)
            self._called_back(event.get("message"), received)
            self._given = received
        elif kind == "result":
            self.result = event
            self._results = event

    def _answered(self, event: dict[str, Any]) -> None:
        message = event.get("message")
        message = message if isinstance(message, dict) else {}
        blocks = [b for b in message.get("content") or [] if isinstance(b, dict)]
        if event.get("error"):
            self.error = str(event["error"])
            self.error_words = " ".join(str(b.get("text") or "") for b in blocks).strip()
            return
        self.error = self.error_words = ""
        self.unanswered = 0.0  # which an error is not: with one of those a session gives up
        llm, answer = str(message.get("model") or ""), str(message.get("id"))
        # Claude Code writes its own notices under the name `<synthetic>`, which is no LLM's
        if event.get("parent_tool_use_id") is None and not llm.startswith("<"):
            # One answer comes as several events of one id, a block each, and they repeat its usage.
            self._answers[answer] = {
                "llm": llm,
                "usage": message.get("usage") or {},
                "cut_short": bool(event.get("aborted")),
            }
        for block in blocks:
            if block.get("type") == "tool_use":
                asked = block.get("input")
                verb = asked.get("verb") if isinstance(asked, dict) else None
                call = str(block.get("id"))
                self._calls[call] = (str(block.get("name")), str(verb or ""))
                self._asked_in[call] = answer
                self._spans.setdefault(answer, [self._given, self._given])

    def _called_back(self, message: Any, received: float) -> None:
        """What the tools answered. Of a chain that is which of its steps ran and whether all were
        done, in its own words: a step that was asked for and never tried was no call."""
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            call = str(block.get("tool_use_id"))
            if call in self._asked_in:
                self._spans[self._asked_in[call]][1] = received
            if self._calls.get(call, ("", ""))[0].endswith("__robot_run_verbs"):
                report = _report_in(block.get("content"))
                told = report.get("steps")
                steps = [s for s in (told if isinstance(told, list) else []) if isinstance(s, dict)]
                self._chains[call] = {
                    "done": report.get("ok") is True,
                    "over": any(str(step.get("summary")).startswith(OVER) for step in steps),
                    "verbs": [str(step.get("verb")) for step in steps],
                }

    # ── what it came to ──────────────────────────────────────────────────────────────────────

    @property
    def calls(self) -> int:
        """How many tools the pilot has called."""
        return len(self._calls)

    @property
    def llms(self) -> list[str]:
        """The LLMs whose answers these are, in no more than their names."""
        return sorted({answer["llm"] for answer in self._answers.values()} - {""})

    def totals(self) -> dict[str, Any]:
        """The session's account, as the ledger keeps it.

        Each `result` counts the session from its beginning, over every turn and every process it
        was resumed in (`modelUsage` in the agent-sdk/cost-tracking page), so the last one is taken
        and nothing is summed over them. A session that was stopped has no last result, and one
        that crashed may have one without its numbers, which are then less than its answers read.
        `whole` is false for both. Their tokens are our own sum of what the answers say of
        themselves, each answer once, and `counted_by` says so. The output is counted short in it,
        since an answer's event says what had been written when the answer began (a real one said 2
        where the result said 221).

        A turn is one answer of the LLM's, by our own count. The result's `num_turns` is something
        else: it was 16 after 8 answers that called 15 tools (22 December 2026)."""
        result = self._results
        by_llm: dict[str, dict[str, Any]] = {
            str(name): {
                "input": int(_number(said.get("inputTokens"))),
                "output": int(_number(said.get("outputTokens"))),
                "cache_read": int(_number(said.get("cacheReadInputTokens"))),
                "cache_write": int(_number(said.get("cacheCreationInputTokens"))),
                "cost_usd": _number(said["costUSD"]) if "costUSD" in said else None,
            }
            for name, said in (result.get("modelUsage") or {}).items()
            if isinstance(said, dict)
        }
        each = [_tokens(answer["usage"]) for answer in self._answers.values()]
        theirs = sum(_read(part) for part in by_llm.values())
        # an answer that was cut short may be in the account or not
        ours = sum(_read(_tokens(a["usage"])) for a in self._answers.values() if not a["cut_short"])
        whole = bool(by_llm) and self.result is not None and theirs >= ours
        tokens: Counter[str] = Counter({name: 0 for name in USAGE})
        for part in by_llm.values() if whole else each:
            tokens.update({name: part[name] for name in tokens})
        names = Counter(name.removeprefix("mcp__robot__") for name, _verb in self._calls.values())
        verbs = Counter(verb for _name, verb in self._calls.values() if verb)
        verbs.update(verb for chain in self._chains.values() for verb in chain["verbs"])
        return {
            "whole": whole,
            "counted_by": SESSIONS_OWN if whole else OUR_SUM,
            "turns": len(self._answers),
            # how often it stopped while its episode ran on, and was told so
            "sent_on": self.sent_on,
            "tool_calls": dict(sorted(names.items())),
            # each step of a chain that ran is a call of its verb, and the chain one of its tool
            "verbs": dict(sorted(verbs.items())),
            "chains": [
                {"steps": len(chain["verbs"]), "done": chain["done"], "over": chain["over"]}
                for chain in self._chains.values()
            ],
            "acted": [span for span in self._spans.values() if span[0] < span[1]],
            "llms": self.llms,
            "tokens": dict(tokens),
            "by_llm": by_llm,
            # `chat.py` leaves both out where it knows no price
            "cost_usd": _number(result["total_cost_usd"])
            if whole and "total_cost_usd" in result
            else None,
            "pictures": self._pictures_seen,
            "picture_bytes": self._picture_bytes,
            # how full its context got, how often it was summed up to make room, and how often it
            # was cut without that
            "largest_context": max((_read(t) for t in each), default=0),
            "compactions": len(self._summed_up),
            "context_cuts": self._cuts([_read(t) for t in each]),
            # to how many pictures in one request `chat.py` went down, where the service wanted that
            **({"fewer_pictures": self._fewer} if self._fewer else {}),
            # and how often it went on with the last look's alone, where the service was full
            **({"busy_cuts": self._busy_cuts} if self._busy_cuts else {}),
            "retries": dict(sorted(self._retries.items())),
            "denied": dict(sorted(self._denied.items())),
            "limit_waits": self.limit_waits,
            "limits": {"first": self.first_limits, "last": self.last_limits},
            **({"lines_not_kept": self._unkept} if self._unkept else {}),
        }

    def _cuts(self, read: Sequence[int]) -> int:
        """How often an answer had less to read than the one before it, with no summary in between.

        A conversation only grows, so something older was taken out of this one. Claude Code does
        that to the oldest pictures where a request would hold too many bytes of them (the page on
        prompt caching, "Accumulating many images"), and no event says so."""
        return sum(
            0 < later < earlier and answers not in self._summed_up
            for answers, (earlier, later) in enumerate(pairwise(read), 1)
        )


OVER = "the episode is over"
"""How everything begins that the arm's verbs say once the episode has ended."""
HEARD_OVER = "episode_over"
"""The `terminal_reason` of a session of our own loop that ended since a tool had said so."""
_VERB_SAID = re.compile(rf"(?:cannot \w+: )?{OVER}\b")
"""How the report on a verb begins that says it: the episode ended while it ran, or before."""
_LOOK_SAID = re.compile(rf"\S+: cannot observe: {OVER}\b")
"""And the answer of `robot_observe`, which names the robot first and is no JSON."""


def says_over(tool: str, content: Any) -> bool:
    """Whether the robot's server says with this answer of a tool that the episode has ended.

    An LLM can write those words too, so it goes by where they stand: at the beginning of what the
    server reports on a verb that was not done. What an LLM wrote never comes first there. A verb
    that there is not and a param that is wrong are told of in a sentence of the server's, and its
    verdict comes back from another tool, which is not asked here. Nor is what a picture shows."""
    if tool == "robot_observe":
        return _LOOK_SAID.match(_first_text(content)) is not None
    if tool not in ("robot_run_verb", "robot_run_verbs"):
        return False
    report = _report_in(content)
    steps = report.get("steps")
    each = [report, *(steps if isinstance(steps, list) else [])]
    failed = (one for one in each if isinstance(one, dict) and one.get("ok") is False)
    return any(_VERB_SAID.match(str(one.get("summary"))) for one in failed)


def _first_text(content: Any) -> str:
    """The first words of a tool's answer, which is a text or a list of blocks."""
    if isinstance(content, list):
        texts = (block.get("text") for block in content if isinstance(block, dict))
        content = next(filter(None, texts), "")
    return content if isinstance(content, str) else ""


def _report_in(content: Any) -> dict[str, Any]:
    """The report that a verb or several of them are answered with: the first text, as JSON."""
    with contextlib.suppress(ValueError, RecursionError):
        report = json.loads(_first_text(content))
        if isinstance(report, dict):
            return report
    return {}


USAGE = {
    "input": "input_tokens",
    "output": "output_tokens",
    "cache_read": "cache_read_input_tokens",
    "cache_write": "cache_creation_input_tokens",
}
"""Our names for the four counts of an answer's `usage`, and the Messages API's. All but the output
are what the LLM was given to read for it."""


def _tokens(usage: Any) -> dict[str, int]:
    said = usage if isinstance(usage, dict) else {}
    return {ours: int(_number(said.get(theirs))) for ours, theirs in USAGE.items()}


def _read(tokens: Mapping[str, float]) -> int:
    """How much the LLM was given to read for one answer: everything said until then."""
    return int(sum(tokens[name] for name in USAGE if name != "output"))


def as_line(said: Mapping[str, Any], secrets: Sequence[bytes]) -> bytes:
    """One line of a file of JSON Lines, without the secrets. Half a character, which an answer that
    was cut short can end in, is written as the escape it came as."""
    text = json.dumps(said, ensure_ascii=False, separators=(",", ":"))
    return clean(text.encode("utf-8", "backslashreplace"), secrets) + b"\n"


def clean(data: bytes, secrets: Sequence[bytes]) -> bytes:
    """`data` without the secrets, should anything ever have said one."""
    for secret in secrets:
        data = data.replace(secret, b"<removed>")
    return data


# ── may it fly ────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Expected:
    """What a session's opening event must say."""

    tools: tuple[str, ...]
    server: str
    llm: str
    claude_code: str
    session: str
    sign_in: tuple[str, ...] = ("none",)
    """What `apiKeySource` may be: `none` is a subscription."""


def objections(init: Mapping[str, Any], expected: Expected) -> list[str]:
    """Everything in the opening event that is not as asked, in words. Empty where all is."""
    found: list[str] = []
    tools = {str(tool) for tool in init.get("tools") or []}
    extra, missing = sorted(tools - set(expected.tools)), sorted(set(expected.tools) - tools)
    if extra:
        found.append(f"it has tools that are not the robot's: {', '.join(extra)}")
    if missing:
        found.append(f"it lacks {', '.join(missing)}")
    servers = [s for s in init.get("mcp_servers") or [] if isinstance(s, dict)]
    others = sorted(str(s.get("name")) for s in servers if s.get("name") != expected.server)
    if others:
        found.append(f"it has MCP servers nobody asked for: {', '.join(others)}")
    said = [str(s.get("status")) for s in servers if s.get("name") == expected.server]
    if said != ["connected"]:
        found.append(f"the {expected.server} server is {', '.join(said) or 'not there'}")
    if init.get("mcp_server_errors"):
        found.append(f"its MCP configuration was refused: {init['mcp_server_errors']}")
    for name, want in (
        ("model", expected.llm),
        ("claude_code_version", expected.claude_code),
        ("session_id", expected.session),
        ("permissionMode", "dontAsk"),
    ):
        if want and init.get(name) != want:
            found.append(f"its {name.replace('_', ' ')} is {init.get(name)!r}, not {want!r}")
    if signed_in_by(init) not in expected.sign_in:
        allowed = " or ".join(expected.sign_in)
        found.append(f"it signed in by {signed_in_by(init)!r}, not {allowed!r}")
    return found


def signed_in_by(init: Mapping[str, Any]) -> str:
    """What the opening event says of the sign-in under `apiKeySource`: `none` for a subscription,
    or the name of what held the key, and never a key.

    It is found among the event's names and not looked up by its own. This word is printed, and a
    checker that sees something looked up under such a name takes it for the key itself."""
    return next((str(said) for name, said in init.items() if name == "apiKeySource"), "")


def is_ours(name: str, asked: str) -> bool:
    """Whether an answer came from the LLM that was asked for: it names itself so, or so and with
    its date.

    A name with its maker in it is that of a hosted LLM, and the servers there may leave the maker
    out, write it in other capitals, or have its size and precision behind it: NVIDIA's own examples
    serve `nvidia/Nemotron-3.5-Super-VL` as `nemotron-3.5-super-vl`."""
    ours = asked.removesuffix("[1m]")
    if "/" not in ours:
        return name == ours or name.startswith(f"{ours}-20")
    maker, _, bare = map(re.escape, ours.partition("/"))
    known = rf"({maker}/)?({maker}-)?{bare}(-\d+B\b.*)?"
    return re.fullmatch(known, name, re.IGNORECASE) is not None


def server_failed(init: Mapping[str, Any], expected: Expected) -> bool:
    """Whether the robot's server is there and simply did not come up: no tool of any kind was
    listed, so whatever the LLM then said, nothing it could say reached the robot."""
    servers = [s for s in init.get("mcp_servers") or [] if isinstance(s, dict)]
    return (
        not init.get("tools")
        and [s.get("name") for s in servers] == [expected.server]
        and servers[0].get("status") in ("failed", "pending")
    )


# ── why it ended ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Ending:
    """Why a session's process ended by itself, or a turn of it."""

    kind: str
    """`done`: the pilot's last word. `declined`: the LLM refused to answer, as it would again.
    `outside`: a limit, an outage, a lost connection or a crash, after which the same session may
    go on. `operator`: the account or the settings, so every session would end so. `error`: anything
    else. `never_began`: it ended before its opening event."""
    why: str
    resets: float = 0.0
    """Unix time when the limit it ran into resets, where it said."""
    sure: bool = True
    """Whether an `outside` is known to end. An error that names no cause at all and a crash may
    come again at the same place, so the runner gives such a session a few tries and no more."""


def ending_of(record: Record, code: int | None = None, stderr: str = "") -> Ending:
    """Judges a process that has ended, from its last lines and its exit code, or a turn that has,
    from its `result`."""
    result = record.result or {}
    listed = result.get("errors")
    words = str(result.get("result") or "").strip() or record.error_words
    if not words and isinstance(listed, list):
        words = "; ".join(str(one) for one in listed)
    status = result.get("api_error_status")
    failed = bool(result.get("is_error")) or not result
    if result.get("stop_reason") == "refusal":
        # with `is_error` or without it, and with any `terminal_reason` (agent-sdk/python)
        return Ending("declined", f"the LLM declined to answer: {words}"[:500])
    if not failed:
        return Ending("done", str(result.get("terminal_reason") or result.get("subtype") or ""))
    resets = _reset_of(record)
    error = record.error
    # an answer of the service's own that it will not have this request, however often it is sent
    turned_down = isinstance(status, int) and 400 <= status < 500
    heard = words or ("" if result else stderr.strip()[-500:])
    if error in OPERATORS:
        return Ending("operator", f"{error}: {words}"[:500])
    if error in OUTSIDE or (isinstance(status, int) and status in OUTSIDE_STATUS):
        return Ending("outside", f"{error or status}: {words}"[:500], resets)
    if not turned_down and any(phrase in heard.lower() for phrase in NETWORK_WORDS):
        return Ending("outside", f"connection: {heard}"[:500])
    if record.init is None:
        reason = result.get("startup_failure_reason") or words or stderr.strip()[-500:]
        return Ending("never_began", f"exit code {code}: {reason or 'it said nothing'}")
    if not result:
        # Claude Code crashed or was killed, and its pilot has not said its last word. The changelog
        # speaks of a session that is resumed after either.
        how = f"it ended with exit code {code} and no result"
        if record.retrying:
            how = f"{record.retrying}, and it ended as it waited to try again"
        return Ending("outside", ": ".join(filter(None, (how, heard)))[:500], sure=False)
    subtype = str(result.get("subtype") or "error")
    why = f"{error or result.get('terminal_reason') or subtype}: {words}"[:500]
    # the second is what is left behind where a crash leaves a result (agent-sdk/cost-tracking)
    if not turned_down and (error == "unknown" or subtype == "error_during_execution"):
        return Ending("outside", why, sure=False)
    return Ending("error", why)


def _reset_of(record: Record) -> float:
    """When the limit that turned the session away resets: the rejected window's time, or what the
    event says at its top."""
    said = record.last_limits
    if not said or (said["status"] != "rejected" and not _rejected(said)):
        return 0.0
    return max([w["resets"] for w in _rejected(said)], default=0.0) or float(said["resets"])


def _rejected(said: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [w for w in said["windows"].values() if w["status"] == "rejected"]


__all__ = [
    "HEARD_OVER",
    "Ending",
    "Expected",
    "Record",
    "as_line",
    "clean",
    "ending_of",
    "is_ours",
    "limits_of",
    "objections",
    "says_over",
    "server_failed",
    "signed_in_by",
    "windows_of",
    "without_pictures",
]
