"""A stand-in for `claude -p`, and one for what stands on either side of it.

    python robolab_fake_claude.py claude --script FILE  <the flags `claude -p` is started with>
    python robolab_fake_claude.py robot  <what `roboglot serve-mcp` is started with>
    python robolab_fake_claude.py engine <the flags every engine takes>

**`claude`** takes the flags the runner gives the real one, and refuses one it does not know as the
real one does. It starts the MCP servers `--mcp-config` names, speaks MCP to them over stdio, calls
the tools its script says, prints the events of `--output-format stream-json`, and keeps enough
under `CLAUDE_CONFIG_DIR` for `--resume` to go on from there. What a flag or a variable is there to
prevent happens where it is missing: without `--tools ""` it lists built-in tools, without
`--strict-mcp-config` another server joins, and so on. So a runner that drops one fails its tests.

The script is JSON: `{"sessions": [SESSION, ...]}`, one for each new session in the order they
start, the last one again for every session after it; or `{"sessions": {PROMPT: SESSION, ...}}`,
which says what a session does by the prompt it is given. A session is `{"opens": {...}, "steps":
[...]}`. `opens` bends the opening event, and a step is one of:

    ["stop"]                  end the turn there, as a pilot does that thinks it is done
    ["call", TOOL, {...}]     call one of the robot's tools
    ["think", S]              think for S seconds, saying so
    ["windows", {NAME: SHARE}, OVERAGE]     say how much of each usage limit is used
    ["wait", S]               wait for a usage limit inside the session, S seconds, and go on
    ["limit", S]              end on a usage limit that resets in S seconds
    ["outage"], ["lost"]      end on a server at capacity, on a lost connection
    ["error"]                 end on an error of the session's own
    ["crash", CODE]           end with that exit code and no last event
    ["hang"], ["chatter"]     say nothing more, say something for ever, and never end
    ["llm", NAME]             have another LLM answer from here on

A session that comes to the end of its steps ends as one whose pilot is done. One that is resumed
goes on with the step after the one it ended on. Every start is a file in the folder `FILE.calls`,
named so that they sort as they started, with all that the session was `told`.

With `--input-format stream-json` its messages come on its standard input, a line of JSON each. The
end of a turn is then not its own end: it waits for the next message and goes on with the step
after, for as long as that input is open, after an error too. A session with `"leaves": true` ends
with its turn all the same, and one with `"opens_once": true` prints no opening event but the first.

**Where the shapes come from.** `init`, `thinking_tokens`, `assistant`, `rate_limit_event`, the last
`result`, and the `user` event that carries a tool's answer with its pictures are two real sessions'
of Claude Code 2.1.353 and 2.1.354, of 21 and 22 December 2026, key for key where a runner reads
them. A probe of 2.1.354 on the second day took two turns in one process: each opened with an event
of its own and ended with a `result`, the second of which held the first turn too, and the exit code
was 0 once standard input had closed. That `modelUsage` runs on over processes as well is documented
(agent-sdk/cost-tracking) and not seen. GUESSED from the documentation and the SDK's published
types, and never seen: `system/api_retry`, and the `result` of a session that failed.

**`robot`** is a quick robot server with the names of the real one's tools, on the real far end's
wire. The real one takes seconds to start. **`engine`** is a quick engine behind the real far end:
an episode succeeds once the pilot closes the gripper, and `--fault` has it die or hang where asked.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

VERSION = "2.1.354"
FAREND = Path(__file__).resolve().parents[1] / "robolab" / "src" / "roboglot_robolab"
TOOLS = (
    "robot_list",
    "robot_list_verbs",
    "robot_assess_task",
    "robot_run_verb",
    "robot_run_verbs",
    "robot_observe",
    "robot_say",
    "robot_load_glotfile",
    "robot_recall",
    "robot_remember",
)
"""What the robot's server offers, and below it what a session has once the runner's flags have
kept the others back."""
OFFERED = ("robot_assess_task", "robot_run_verb", "robot_run_verbs", "robot_observe")
OVER = (
    "the episode is over: nothing sent from here does anything. Write one closing sentence and "
    "call no more tools"
)
ENDED = (
    "the episode is over: it ended during this call. Write one closing sentence and call no more "
    "tools"
)
"""What the real server says of a verb once the episode has ended, and of the one that ran then."""
BUILT_IN = ["Bash", "Edit", "Glob", "Grep", "Read", "Task", "WebFetch", "Write"]


def png(width: int, height: int, shade: int) -> bytes:
    """A picture of one grey."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(b"\0" + bytes([shade]) * width for _ in range(height))
    head = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


# ── the events ────────────────────────────────────────────────────────────────────────────────


class Events:
    """What a session prints, as Python objects: the module's docstring says which are guesses."""

    def __init__(self, session: str, llm: str, cwd: str = "") -> None:
        self.session = session
        self.llm = llm
        self.cwd = cwd
        self.turns = 0
        self.usage: dict[str, dict[str, int]] = {}

    def _with_ids(self, event: dict[str, Any]) -> dict[str, Any]:
        return {**event, "session_id": self.session, "uuid": str(uuid.uuid4())}

    def init(self, **changes: Any) -> dict[str, Any]:
        return self._with_ids(
            {
                "type": "system",
                "subtype": "init",
                "cwd": self.cwd,
                "tools": [f"mcp__robot__{name}" for name in OFFERED],
                "mcp_servers": [{"name": "robot", "status": "connected", "source": "dynamic"}],
                "model": self.llm,
                "permissionMode": "dontAsk",
                "slash_commands": [],
                "apiKeySource": "none",
                "claude_code_version": VERSION,
                "output_style": "default",
                "agents": ["general-purpose"],
                "skills": [],
                "plugins": [],
                **changes,
            }
        )

    def thinking(self, tokens: int = 50) -> dict[str, Any]:
        return self._with_ids(
            {
                "type": "system",
                "subtype": "thinking_tokens",
                "estimated_tokens": tokens,
                "estimated_tokens_delta": tokens,
            }
        )

    def answer(self, block: dict[str, Any]) -> dict[str, Any]:
        """One answer of the LLM's, which is one turn."""
        self.turns += 1
        used = self.usage.setdefault(self.llm, {"input": 0, "output": 0, "read": 0, "write": 0})
        for name, tokens in (("input", 10), ("output", 40), ("read", 1000), ("write", 200)):
            used[name] += tokens
        return self._with_ids(
            {
                "type": "assistant",
                "message": {
                    "model": self.llm,
                    "id": f"msg_{uuid.uuid4().hex}",
                    "type": "message",
                    "role": "assistant",
                    "content": [block],
                    "stop_reason": None,
                    "usage": {
                        "input_tokens": 10,
                        "cache_creation_input_tokens": 200,
                        "cache_read_input_tokens": 1000,
                        "output_tokens": 1,
                    },
                },
                "parent_tool_use_id": None,
                "request_id": f"req_{uuid.uuid4().hex[:12]}",
            }
        )

    def says(self, text: str) -> dict[str, Any]:
        return self.answer({"type": "text", "text": text})

    def calls(self, tool: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return self.answer(
            {
                "type": "tool_use",
                "id": f"toolu_{uuid.uuid4().hex[:20]}",
                "name": f"mcp__robot__{tool}",
                "input": dict(arguments),
            }
        )

    def answered(self, call: Mapping[str, Any], content: list[dict[str, Any]]) -> dict[str, Any]:
        """A tool's answer, which is in the event twice. MCP's picture becomes an image block of the
        Messages API, and Claude Code adds a line that says where it saved it."""
        blocks: list[dict[str, Any]] = []
        for part in content:
            if part["type"] != "image":
                blocks.append(part)
                continue
            source = {"type": "base64", "media_type": part["mimeType"], "data": part["data"]}
            blocks.append({"type": "image", "source": source})
            blocks.append({"type": "text", "text": f"[Image: source: {self.cwd}/1.png]"})
        asked = call["message"]["content"][0]["id"]
        return self._with_ids(
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"tool_use_id": asked, "type": "tool_result", "content": blocks}],
                },
                "parent_tool_use_id": None,
                "tool_use_result": {"content": blocks},
            }
        )

    def limits(
        self,
        windows: Mapping[str, float],
        *,
        overage: bool = False,
        status: str = "allowed",
        resets: float | None = None,
    ) -> dict[str, Any]:
        resets = int(time.time() + 86400) if resets is None else resets
        first = next(iter(windows))
        return self._with_ids(
            {
                "type": "rate_limit_event",
                "rate_limit_info": {
                    "status": status,
                    "resetsAt": resets,
                    "rateLimitType": first,
                    "overageStatus": "rejected",
                    "overageDisabledReason": "org_level_disabled",
                    "isUsingOverage": overage,
                    "unifiedWindows": {
                        name: {"utilization": share, "resetsAt": resets, "status": status}
                        for name, share in windows.items()
                    },
                },
            }
        )

    def retry(self, wait_s: float, **usage_limit: Any) -> dict[str, Any]:
        """GUESSED from the headless page's table."""
        return self._with_ids(
            {
                "type": "system",
                "subtype": "api_retry",
                "attempt": 1,
                "max_retries": 10,
                "retry_delay_ms": round(wait_s * 1000),
                "error_status": 429,
                "error": "rate_limit",
                **({"usage_limit": usage_limit} if usage_limit else {}),
            }
        )

    def compacted(self, tokens: int = 967_000) -> dict[str, Any]:
        """The conversation was summed up to make room (agent-sdk/typescript)."""
        return self._with_ids(
            {
                "type": "system",
                "subtype": "compact_boundary",
                "compact_metadata": {"trigger": "auto", "pre_tokens": tokens},
            }
        )

    def failed(self, error: str, words: str) -> dict[str, Any]:
        """An error in the LLM's place, which Claude Code writes itself."""
        event = self.answer({"type": "text", "text": words})
        self.turns -= 1
        self.usage[self.llm]["output"] -= 40
        event["message"]["model"] = "<synthetic>"
        return {**event, "error": error}

    def result(self, text: str = "", **changes: Any) -> dict[str, Any]:
        return self._with_ids(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "api_error_status": None,
                "duration_ms": 1000,
                "duration_api_ms": 900,
                "num_turns": self.turns,
                "result": text,
                "stop_reason": "end_turn",
                "total_cost_usd": round(0.01 * self.turns, 4),
                "usage": {},
                "modelUsage": {
                    name: {
                        "inputTokens": used["input"],
                        "outputTokens": used["output"],
                        "cacheReadInputTokens": used["read"],
                        "cacheCreationInputTokens": used["write"],
                        "costUSD": round(0.01 * self.turns, 4),
                    }
                    for name, used in self.usage.items()
                },
                "permission_denials": [],
                "terminal_reason": "completed",
                **changes,
            }
        )

    def broke(self, status: int | None, words: str) -> dict[str, Any]:
        """GUESSED: the last event of a session an API error ended."""
        return self.result(
            words, is_error=True, api_error_status=status, terminal_reason="api_error"
        )


# ── claude ────────────────────────────────────────────────────────────────────────────────────

LLM_FLAG = "--" + "model"
ONE = (
    LLM_FLAG,
    "--effort",
    "--system-prompt",
    "--permission-mode",
    "--input-format",
    "--output-format",
    "--session-id",
    "--resume",
)
MANY = ("--tools", "--allowedTools", "--disallowedTools", "--mcp-config")
NONE = (
    "-p",
    "--restricted",
    "--strict-mcp-config",
    "--disable-slash-commands",
    "--verbose",
)


def flags(argv: Sequence[str]) -> tuple[dict[str, Any], list[str]]:
    """The flags and the words beside them, as the real one tells them apart: a flag of many words
    takes every word that follows it and is no flag, so a prompt behind one is lost."""
    said: dict[str, Any] = {}
    beside: list[str] = []
    words = list(argv)
    while words:
        word = words.pop(0)
        if word in NONE:
            said[word] = True
        elif word in ONE:
            if not words:
                raise SystemExit(f"error: option '{word} <value>' argument missing")
            said[word] = words.pop(0)
        elif word in MANY:
            taken = []
            while words and not words[0].startswith("-"):
                taken.append(words.pop(0))
            said[word] = taken
        elif word.startswith("-") and len(word) > 1:
            raise SystemExit(f"error: unknown option '{word}'")
        else:
            beside.append(word)
    return said, beside


class Server:
    """One MCP server over stdio, as its client sees it."""

    def __init__(self, entry: Mapping[str, Any]) -> None:
        # it gets everything there is, the sign-in too, but for what its entry puts in the way
        self.process = subprocess.Popen(
            [entry["command"], *entry["args"]],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            env={**os.environ, **entry.get("env", {})},
        )
        self._said: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._asked = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self._said.put(json.loads(line))
        self._said.put(None)

    def _send(self, message: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n")
        self.process.stdin.flush()

    def ask(self, method: str, params: Mapping[str, Any], timeout_s: float) -> dict[str, Any]:
        self._asked += 1
        self._send({"id": self._asked, "method": method, "params": dict(params)})
        by = time.monotonic() + timeout_s
        while True:
            said = self._said.get(timeout=max(0.0, by - time.monotonic()))
            if said is None:
                raise OSError("the server has gone")
            if said.get("id") == self._asked and "method" not in said:
                if "error" in said:
                    raise OSError(str(said["error"]))
                result = said["result"]
                assert isinstance(result, dict)
                return result

    def open(self, timeout_s: float) -> list[str]:
        """Connects, and answers the names of its tools."""
        about = {"name": "stand-in", "version": "1"}
        params = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": about}
        self.ask("initialize", params, timeout_s)
        self._send({"method": "notifications/initialized"})
        return [tool["name"] for tool in self.ask("tools/list", {}, timeout_s)["tools"]]

    def close(self) -> None:
        assert self.process.stdin is not None
        try:
            self.process.stdin.close()
            self.process.wait(20)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()


def calls(script: Path) -> list[dict[str, Any]]:
    """Every start of the stand-in with this script, in their order."""
    return [
        json.loads(path.read_text("utf-8"))
        for path in sorted(Path(f"{script}.calls").glob("*.json"))
    ]


class Claude:
    """One process of one session."""

    def __init__(self, script: Path, said: dict[str, Any], prompt: str, streams: bool) -> None:
        """`streams` says that what it is told comes on its standard input, `prompt` first."""
        self.script = script
        self.said = said
        self.prompt = prompt
        self.streams = streams
        self.session = said.get("--resume") or said.get("--session-id") or str(uuid.uuid4())
        self.events = Events(self.session, said.get(LLM_FLAG, ""), os.getcwd())
        config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
        self.kept = config / "projects" / f"{self.session}.json"
        self.servers: dict[str, Server] = {}
        self.at = 0
        self.gone = False

    def say(self, event: dict[str, Any]) -> None:
        sys.stdout.buffer.write(json.dumps(event).encode() + b"\n")
        sys.stdout.buffer.flush()

    def note(self, call: dict[str, Any]) -> None:
        """Leaves word of this start, whole or not at all: two may start at once."""
        folder = Path(f"{self.script}.calls")
        folder.mkdir(exist_ok=True)
        self.noted = folder / f"{time.time_ns()}-{os.getpid()}.json"
        self.call = call
        self.write()

    def write(self) -> None:
        part = self.noted.with_suffix(".part")
        part.write_text(json.dumps(self.call), "utf-8")
        part.replace(self.noted)

    def keep(self) -> None:
        """What `--resume` goes on from."""
        self.kept.parent.mkdir(parents=True, exist_ok=True)
        said = {"plan": self.plan, "at": self.at, "turns": self.events.turns}
        self.kept.write_text(json.dumps({**said, "usage": self.events.usage}), "utf-8")

    def run(self) -> int:
        resumed = "--resume" in self.said
        self.note(
            {
                "session": self.session,
                "resumed": resumed,
                "prompt": self.prompt,
                "told": [self.prompt],
                "argv": sys.argv[1:],
                "env": sorted(os.environ),
                "cwd": os.getcwd(),
                "cwd_holds": sorted(os.listdir()),
                "pid": os.getpid(),
            }
        )
        if resumed:
            if not self.kept.exists():
                sys.stderr.write(f"No conversation found with session ID: {self.session}\n")
                return 1
            kept = json.loads(self.kept.read_text("utf-8"))
            self.plan, self.at = kept["plan"], kept["at"]
            self.events.turns, self.events.usage = kept["turns"], kept["usage"]
        else:
            if self.kept.exists():
                sys.stderr.write(f"Error: Session ID {self.session} is already in use.\n")
                return 1
            plans = json.loads(self.script.read_text("utf-8"))["sessions"]
            if isinstance(plans, dict):
                self.plan = plans[self.prompt]
            else:
                number = sum(not call["resumed"] for call in calls(self.script))
                self.plan = plans[min(number, len(plans)) - 1]
        try:
            return self.fly()
        finally:
            for server in self.servers.values():
                server.close()

    def fly(self) -> int:
        self.keep()
        opening = {**self.opening(), **(self.plan.get("opens") or {})}
        self.say(self.events.init(**opening))
        self.say(self.events.limits(self.plan.get("windows") or {"seven_day": 0.17}))
        while True:
            code = self.turn()
            if self.gone or not self.streams or self.plan.get("leaves"):
                return code
            words = told(sys.stdin.buffer.readline())
            if words is None:
                return code
            self.call["told"].append(words)
            self.write()
            if not self.plan.get("opens_once"):
                self.say(self.events.init(**opening))

    def turn(self) -> int:
        """Its steps until one that ends a turn, or all of them. Answers the exit code there."""
        steps = self.plan.get("steps") or []
        if not self.servers:
            # a real one whose server had failed had no tool to call: it said a sentence, and ended
            # with a `success` and exit code 0
            steps = []
        while self.at < len(steps):
            name, *given = steps[self.at]
            self.at += 1
            code = getattr(self, f"_{name}")(*given)
            self.keep()
            if code is not None:
                return int(code)
        code = self._stop()
        self.keep()
        return code

    def opening(self) -> dict[str, Any]:
        """The servers and the tools there really are, with whatever a missing flag lets in."""
        tools: list[str] = []
        servers: list[dict[str, str]] = []
        limit_s = float(os.environ.get("MCP_TIMEOUT", "30000")) / 1000
        for path in self.said.get("--mcp-config", []):
            entries = json.loads(Path(path).read_text("utf-8"))["mcpServers"]
            for name, entry in entries.items():
                server = Server(entry)
                status = "connected"
                try:
                    tools += [f"mcp__{name}__{tool}" for tool in server.open(limit_s)]
                    self.servers[name] = server
                except (OSError, queue.Empty):
                    server.process.kill()
                    status = "failed"
                servers.append({"name": name, "status": status, "source": "dynamic"})
        tools = [name for name in tools if name not in self.said.get("--disallowedTools", [])]
        if self.said.get("--tools") != [""]:
            tools = [*BUILT_IN, *tools]
        if "--strict-mcp-config" not in self.said:
            servers.append({"name": "of-this-computer", "status": "connected", "source": "user"})
        if os.environ.get("ENABLE_CLAUDEAI_MCP_SERVERS") != "false":
            servers.append({"name": "claude.ai Drive", "status": "connected", "source": "claudeai"})
        key = "ANTHROPIC_API_KEY"
        asked = self.said.get("--permission-mode", "default")
        # a real 2.1.354 said so on its stderr and in this event
        hardened = os.environ.get("CLAUDE_CODE_SUBPROCESS_ENV_SCRUB", "0") != "0"
        return {
            "tools": tools,
            "mcp_servers": servers,
            "permissionMode": "default" if hardened else asked,
            "slash_commands": [] if "--disable-slash-commands" in self.said else ["compact"],
            "apiKeySource": key if key in os.environ else "none",
        }

    # ── the steps ────────────────────────────────────────────────────────────────────────────

    def _stop(self) -> int:
        self.say(self.events.says("Done."))
        self.say(self.events.result("Done."))
        return 0

    def _call(self, tool: str, arguments: Mapping[str, Any]) -> None:
        if "mcp__robot__*" not in self.said.get("--allowedTools", []):
            raise SystemExit("the robot's tools were not allowed")
        call = self.events.calls(tool, arguments)
        self.say(call)
        limit_s = float(os.environ.get("MCP_TOOL_TIMEOUT", "60000")) / 1000
        params = {"name": tool, "arguments": dict(arguments)}
        answer = self.servers["robot"].ask("tools/call", params, limit_s)
        self.say(self.events.answered(call, answer["content"]))

    def _think(self, seconds: float) -> None:
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.say(self.events.thinking())
            time.sleep(min(0.1, seconds))

    def _windows(self, shares: Mapping[str, float], overage: bool = False) -> None:
        self.say(self.events.limits(shares, overage=overage))

    def _wait(self, seconds: float) -> None:
        self.say(self.events.retry(seconds, resets_at=int(time.time() + seconds)))
        time.sleep(seconds)

    def _limit(self, seconds: float) -> int:
        resets = time.time() + seconds
        self.say(self.events.limits({"five_hour": 1.0}, status="rejected", resets=resets))
        words = "You've hit your session limit"
        self.say(self.events.failed("rate_limit", words))
        self.say(self.events.broke(429, words))
        return 1

    def _outage(self) -> int:
        words = "API Error: 529 Overloaded"
        self.say(self.events.failed("overloaded", words))
        self.say(self.events.broke(529, words))
        return 1

    def _lost(self) -> int:
        words = "API Error: Unable to connect to API (ConnectionRefused)"
        self.say(self.events.failed("unknown", words))
        self.say(self.events.broke(None, words))
        return 1

    def _error(self) -> int:
        self.say(self.events.failed("invalid_request", "API Error: 400 prompt is too long"))
        self.say(self.events.broke(400, "API Error: 400 prompt is too long"))
        return 1

    def _crash(self, code: int) -> int:
        sys.stderr.write("it crashed\n")
        self.gone = True
        return code

    def _hang(self) -> None:
        self.keep()
        threading.Event().wait()

    def _chatter(self) -> None:
        self.keep()
        while True:
            self.say(self.events.thinking())
            time.sleep(0.05)

    def _llm(self, name: str) -> None:
        self.events.llm = name


def told(line: bytes) -> str | None:
    """The words of one message on standard input, or None at its end."""
    if not line.strip():
        return None
    said = json.loads(line)
    message = said.get("message") or {}
    # the three fields of the published type that are not optional
    if (said.get("type"), message.get("role")) != (
        "user",
        "user",
    ) or "parent_tool_use_id" not in said:
        raise SystemExit(f"Error: this is no user message: {line!r}")
    return str(message["content"])


def claude(argv: Sequence[str]) -> int:
    script = Path(argv[argv.index("--script") + 1]) if argv[:1] == ["--script"] else None
    given = list(argv[2:]) if script else list(argv)
    if given == ["--version"]:
        sys.stdout.write(f"{VERSION} (Claude Code)\n")
        return 0
    assert script is not None, "the stand-in needs --script FILE"
    said, beside = flags(given)
    streams = said.get("--input-format") == "stream-json"
    if "-p" not in said or len(beside) != (0 if streams else 1):
        sys.stderr.write("Error: Input must be provided either through stdin or as a prompt\n")
        return 1
    if said.get("--output-format") != "stream-json" or "--verbose" not in said:
        sys.stderr.write("Error: --output-format=stream-json requires --verbose\n")
        return 1
    if "CLAUDE_CODE_OAUTH_TOKEN" not in os.environ and "ANTHROPIC_API_KEY" not in os.environ:
        sys.stderr.write("Not logged in\n")
        return 1
    prompt = told(sys.stdin.buffer.readline()) if streams else beside[0]
    if prompt is None:
        return 0  # nobody said anything
    return Claude(script, said, prompt, streams).run()


# ── the robot's server ────────────────────────────────────────────────────────────────────────


class Pilot:
    """The pilot's end of the wire, as blocking calls."""

    def __init__(self, address: str) -> None:
        from farend.wirecodec import WIRE, encode, receive

        self._encode, self._receive = encode, receive
        place, _, only = address.partition("/")
        host, _, port = place.rpartition(":")
        self.sock = socket.create_connection((host, int(port)), 60)
        self._asked = 0
        said = self.ask("hello", {"wire": WIRE, "role": "pilot", "who": "roboglot stand-in"})
        self.episode = said.header["status"]["episode"]
        if only != str(self.episode):
            raise SystemExit(f"this server is for episode {only}, and {self.episode} runs")
        self.tool = None

    def ask(self, kind: str, header: Mapping[str, Any], arrays: Any = None) -> Any:
        self._asked += 1
        self.sock.sendall(self._encode(kind, self._asked, header, arrays))
        answer = self._receive(self.sock)
        if answer is None:
            raise OSError("the far end hung up")
        return answer


def robot(argv: Sequence[str]) -> int:
    """`--fails FILE` before the rest has as many starts fail as the number in FILE says, and
    `--slow-s S` has each take that long."""
    argv = list(argv)
    slow_s = 0.0
    while argv[0] != "serve-mcp":
        flag, value = argv.pop(0), argv.pop(0)
        if flag == "--slow-s":
            slow_s = float(value)
        elif flag == "--fails":
            left = int(Path(value).read_text("utf-8"))
            if left > 0:
                Path(value).write_text(str(left - 1), "utf-8")
                sys.stderr.write("the robot's server failed as it was asked to\n")
                return 1
    if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY"):
        sys.stderr.write("the robot's server was handed the LLM's sign-in\n")
        return 1
    time.sleep(slow_s)
    sys.path.insert(0, str(FAREND))
    import numpy as np
    from farend.wirecodec import State

    pilot = Pilot(argv[argv.index("--address") + 1]) if "--address" in argv else None

    def refused(header: Mapping[str, Any]) -> str:
        """Why the far end would not have it, in the real server's words where that is the end."""
        return OVER if header.get("code") == "episode_over" else json.dumps(header)

    def play(params: Mapping[str, Any]) -> tuple[bool, str]:
        """Whether a verb did what it was asked, and what the server reports of it."""
        assert pilot is not None
        if pilot.tool is None:
            said = pilot.ask("observe", {"episode": pilot.episode, "cameras": None})
            if said.kind == "refused":
                return False, f"cannot move: {refused(said.header)}"
            pilot.tool = State.from_row(said.arrays["state"]).tool
        row = [*pilot.tool, float(bool(params.get("closed")))]
        targets = np.array([row] * int(params.get("steps", 5)))
        said = pilot.ask("act", {"episode": pilot.episode}, {"targets": targets})
        if said.kind == "refused":
            return False, f"cannot move: {refused(said.header)}"
        return (False, ENDED) if said.header["over"] else (True, json.dumps(said.header))

    def run_verbs(steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """The real one's report on a chain, which ends at the first step that is refused."""
        ran: list[dict[str, Any]] = []
        for number, step in enumerate(steps, 1):
            ok, said = play(step.get("params") or {})
            ran.append({"step": number, "verb": step["verb"], "ok": ok, "summary": said})
            if not ok:
                break
        done = sum(step["ok"] for step in ran)
        return {"ok": ran[-1]["ok"], "summary": f"{done} of {len(steps)} done", "steps": ran}

    def observe() -> list[dict[str, Any]]:
        assert pilot is not None
        said = pilot.ask("observe", {"episode": pilot.episode, "cameras": None})
        if said.kind == "refused":
            why = refused(said.header)
            return [{"type": "text", "text": f"arm: cannot observe: {why}"}]
        shade = int(said.arrays["front.rgb"][0, 0, 0])
        picture = base64.b64encode(png(64, 48, shade)).decode()
        return [
            {"type": "image", "data": picture, "mimeType": "image/png"},
            {"type": "text", "text": "what the camera sees"},
        ]

    def answer(method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            return {
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "roboglot", "version": "0"},
            }
        if method == "tools/list":
            return {"tools": [{"name": name, "inputSchema": {"type": "object"}} for name in TOOLS]}
        given = params.get("arguments") or {}
        content = [{"type": "text", "text": "{}"}]
        if params["name"] == "robot_run_verb":
            ok, words = play(given.get("params") or {})
            content = [{"type": "text", "text": json.dumps({"ok": ok, "summary": words})}]
        elif params["name"] == "robot_run_verbs":
            said = json.dumps(run_verbs(given["steps"]), separators=(",", ":"))
            content = [{"type": "text", "text": said}]
        elif params["name"] == "robot_observe":
            content = observe()
        return {"content": content, "isError": False}

    for line in sys.stdin.buffer:
        asked = json.loads(line)
        if "id" in asked:
            result = answer(asked["method"], asked.get("params") or {})
            said = {"jsonrpc": "2.0", "id": asked["id"], "result": result}
            sys.stdout.buffer.write(json.dumps(said).encode() + b"\n")
            sys.stdout.buffer.flush()
    return 0


# ── the engine ────────────────────────────────────────────────────────────────────────────────


def engine(argv: Sequence[str]) -> int:
    """`--steps N` is an episode's length. `--fault KIND@RUN` happens once in each output folder:
    `die` as the pilot's first move is played, `mute` keeps Python's lock to itself for a second
    there, `blind` has no picture to give in that run, `tear` ends in the middle of the row's line,
    `hang` once the episode is over and before its row, `skip` leaves the row out."""
    import argparse
    import ctypes
    import itertools

    sys.path.insert(0, str(FAREND))
    import numpy as np
    from farend.server import FarEnd, write_ready
    from farend.wirecodec import Camera, CameraSpec, State

    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("--ready-file", "--output-dir", "--farend-log"):
        parser.add_argument(name, type=Path, required=True)
    for name in ("--port", "--num-runs", "--run-index-offset", "--seed"):
        parser.add_argument(name, type=int, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--action-space", required=True)
    parser.add_argument("--init-pose-noise", type=float, nargs="+")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--fault", default="")
    parser.add_argument("--version-file", type=Path)
    args = parser.parse_args(argv)

    kind, _, at = args.fault.partition("@")
    marker = args.output_dir / "fault-has-been"

    def fault(name: str, run: int) -> bool:
        if kind != name or run != int(at) or marker.exists():
            return False
        marker.write_text("", "utf-8")
        return True

    results = args.output_dir / "episode_results.jsonl"
    done = set()
    if results.exists():
        for line in results.read_text("utf-8").splitlines():
            with contextlib.suppress(ValueError):
                done.add(json.loads(line)["episode"])
    version = args.version_file.read_text("utf-8") if args.version_file else "1"
    cameras = [CameraSpec("front", 8, 6)]
    far = FarEnd(
        engine="stand-in",
        action_space=args.action_space,
        step_s=1 / 15,
        cameras=cameras,
        versions={"stand-in": version},
        port=args.port,
        log=args.farend_log,
    )
    far.start()
    write_ready(args.ready_file, far.port)
    env_name = f"{args.task}Env"
    shades = itertools.count(1)

    def state(steps: int) -> Any:
        tool = np.array([0.4, 0.0, 0.3, 0.0, 1.0, 0.0, 0.0])
        return State(t=steps / 15, steps=steps, tool=tool, q=np.zeros(7), gripper=0.0)

    blind = False

    def look(names: Sequence[str] | None) -> list[Any]:
        if blind:
            raise RuntimeError("the renderer has nothing")
        rgb = np.full((6, 8, 3), next(shades) % 256, dtype=np.uint8)
        depth = np.ones((6, 8), dtype=np.float32)
        return [Camera("front", rgb, depth, np.eye(3), np.eye(4))]

    try:
        for run in range(args.run_index_offset, args.run_index_offset + args.num_runs):
            if run in done:
                continue
            blind = fault("blind", run)
            instruction = f"Do what the test asks, run {run}."
            far.begin(instruction, args.steps / 15, run=run)
            steps, success, trace = 0, False, None
            while steps < args.steps and not success:
                targets = far.next_targets(state(steps), look, trace)
                if targets is None:
                    steps, trace = args.steps, None
                    break
                rows = []
                for target in targets:
                    steps += 1
                    if fault("die", run):
                        os._exit(9)
                    if fault("mute", run):
                        # `PyDLL` calls a function without letting go of the lock
                        if sys.platform == "win32":
                            ctypes.PyDLL("kernel32").Sleep(1000)
                        else:
                            ctypes.PyDLL(None).sleep(1)
                    success = bool(target[7] > 0.5)
                    rows.append(state(steps).row())
                    if success or steps >= args.steps:
                        break
                trace = np.array(rows)
            far.over(state(steps), trace)
            if fault("hang", run):
                threading.Event().wait()
            (args.output_dir / env_name).mkdir(exist_ok=True)
            (args.output_dir / env_name / f"log_{run}_env0.json").write_text("{}", "utf-8")
            (args.output_dir / env_name / f"run_{run}.hdf5").write_bytes(b"frames")
            row = {
                "env_name": env_name,
                "task_name": args.task,
                "run": run,
                "episode": run,
                "env_id": 0,
                "success": success,
                "episode_step": steps,
                "instruction": instruction,
            }
            text = json.dumps(row)
            if fault("skip", run):
                continue
            with open(results, "a", encoding="utf-8", newline="\n") as f:
                if fault("tear", run):
                    f.write(text[: len(text) // 2])
                    f.flush()
                    os._exit(9)
                f.write(text + "\n")
    finally:
        far.close()
    return 0


ROLES: dict[str, Callable[[Sequence[str]], int]] = {
    "claude": claude,
    "robot": robot,
    "engine": engine,
}


if __name__ == "__main__":
    raise SystemExit(ROLES[sys.argv[1]](sys.argv[2:]))
