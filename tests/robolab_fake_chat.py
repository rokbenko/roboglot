"""A stand-in for a service that answers by the Chat Completions API, and for what stands on either
side of the program that asks it.

    with Chat(says("Done.")) as service:       in a test: an HTTP server on a port of this computer
    python robolab_fake_chat.py robot PLAN  <what `roboglot serve-mcp` is started with>
    python robolab_fake_chat.py chat WAITS ANSWER_S  <what `chat.py` is started with>

**`Chat`** gives the answers it was made with, one for each request in their order, and keeps every
request for a test to look at. It is as strict as a vLLM server that reads what was said before: it
turns a request down (400) whose earlier calls have arguments that are no JSON object, whose `tool`
messages do not follow at once on the answer that made those calls, or which leaves a call without
one. `most_pictures` is a limit of its own, in vLLM's words. A request that was turned down for one
of these takes no answer from the script, and one that comes after the script's end is turned down
with 418, which no service says.

**`robot`** is a quick robot server with the names of the real one's tools. PLAN is a JSON file:
`{"instructions": TEXT, "starts": true, "calls": [CALL, ...]}`. The calls are answered in their
order over every process that has the plan, and one beyond the list is simply done. A CALL has
`text`, `pictures` (how many, each under a caption as the real server has them), `photo` (one that
can be looked at, a PNG in base64), `failed`, `refused` (a JSON-RPC error in place of an answer),
and `then`: `dies` or `hangs` in the middle of the call.
What it was asked is in `PLAN.log`, a line as each call begins and one as it ends.

**`chat`** is the program itself, with its waits cut short from outside. WAITS is how long it waits
before each new try, such as `0.1,0.2`. An answer or a call whose `id` begins with `dies` is the end
of it, as if somebody had killed it: before it has made anything of the answer, or once the call has
been played and before it has heard so.

**Where the shapes come from.** The errors are the examples of Nebius Token Factory's own
description (`DOCUMENTED`), and the rest is the published reference of the API and vLLM's source as
they are remembered. None has been seen on the service that is flown with: there was no key.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import importlib.util
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

KEY = "stand-in-key-0123456789"
LLM = "nvidia/Nemotron-3.5-Super-VL"
PATIENCE_S = 240.0
"""How long is waited here for another process, on a machine that is busy with everything else: the
program has taken more than 90 s to start on one."""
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
PICTURES = ("data:image/png;base64", "data:image/jpeg;base64")
USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 50,
    "total_tokens": 1050,
    "prompt_tokens_details": {"cached_tokens": 600},
}


# ── the service ───────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Reply:
    """One answer of the script."""

    status: int = 200
    body: Any = None
    """JSON for whatever is no bytes."""
    headers: Mapping[str, str] = field(default_factory=dict)
    chunked: bool = False
    hangs_up: str = ""
    """`at once`, or `halfway` through the body."""
    held: threading.Event | None = None
    """It comes once this is set."""
    after_s: float = 0.0
    """It comes after so long."""
    drips: bool = False
    """It begins to come and never ends: blanks, one at a time, as from a service that keeps the
    line open while its LLM thinks."""


def answer(
    text: str | None = None,
    calls: Sequence[Mapping[str, Any]] | None = None,
    *,
    thinks: str | None = None,
    finish: str | None = None,
    usage: Mapping[str, Any] | None = USAGE,
    llm: str = LLM,
    id: str | None = None,
    **reply: Any,
) -> Reply:
    """An answer of the LLM's. Without calls the field is null, as vLLM has it."""
    message: dict[str, Any] = {"role": "assistant", "content": text, "tool_calls": calls}
    if thinks is not None:
        message["reasoning_content"] = thinks
    choice = {
        "index": 0,
        "message": message,
        "finish_reason": finish or ("tool_calls" if calls else "stop"),
        "logprobs": None,
    }
    return Reply(
        body={
            "id": id or f"chatcmpl-{next(_NUMBERS)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": llm,
            "choices": [choice],
            "usage": usage,
        },
        **reply,
    )


def _numbers() -> Iterator[int]:
    number = 0
    while True:
        number += 1
        yield number


_NUMBERS = _numbers()


def says(text: str, **more: Any) -> Reply:
    return answer(text, **more)


def call(name: str, arguments: Any = None, *, id: str | None = "") -> dict[str, Any]:
    """One call. Arguments that are a string stand there as they are, and `id=None` leaves out the
    call's name."""
    said = arguments if isinstance(arguments, str) else json.dumps(arguments or {})
    made = {"type": "function", "function": {"name": name, "arguments": said}}
    return made if id is None else {"id": id or f"chatcmpl-tool-{next(_NUMBERS)}", **made}


def calls(*asked: Mapping[str, Any], text: str | None = None, **more: Any) -> Reply:
    return answer(text, asked, **more)


def refuses(
    status: int,
    words: str = "",
    kind: str = "invalid_request_error",
    code: str | None = None,
    **headers: str,
) -> Reply:
    """An error in the service's own shape, with `Retry_After="2"` and the like as headers. Its
    code is a word, the status as a string where it hands on what vLLM said, or not there at all
    (`""`)."""
    words = words or f"it says {status}"
    error = {"type": kind, "message": words, "code": str(status) if code is None else code}
    if not error["code"]:
        del error["code"]
    before = "Invalid request. Please check the parameters and try again. Details: "
    return Reply(
        status,
        {"error": error, "detail": f"{before if status < 500 else ''}{words}"},
        {name.replace("_", "-"): value for name, value in headers.items()},
    )


TOO_MANY = "At most {} image(s) may be provided in one prompt."
TOO_LONG = (
    "This model's maximum context length is 131072 tokens. However, you requested 140000 tokens "
    "(123616 in the messages, 16384 in the completion). Please reduce the length of the messages."
)
"""How vLLM words two limits, as remembered."""
TOO_BIG = "Request body exceeds the maximum size of 128 MiB"
LATER = "Unable to process request. Repeat the request later."

DOCUMENTED: tuple[tuple[Reply, str], ...] = (
    (refuses(400, "Project ID is missing or invalid", code=""), "invalid_request"),
    (
        refuses(
            400,
            "Requested sample logprobs of 100, which is greater than max allowed: 20 "
            "(parameter=logprobs, value=100)",
            "BadRequestError",
        ),
        "invalid_request",
    ),
    (
        refuses(
            401,
            "Couldn't authenticate. Reason: token is not present",
            code="unauthenticated",
        ),
        "authentication_failed",
    ),
    (
        refuses(
            402,
            "Payment Required: You have exhausted your budget. Please add funds to continue using "
            "the API.",
            "insufficient_quota",
            "credit_balance_exhausted",
        ),
        "billing_error",
    ),
    (
        refuses(
            403,
            "You don't have access to the resource or it does not exist",
            code="unauthorized",
        ),
        "authentication_failed",
    ),
    (
        refuses(404, "The model `unknown-model` does not exist.", code="model_not_found"),
        "model_not_found",
    ),
    (refuses(413, TOO_BIG, code=""), "invalid_request"),
    (refuses(415, "Unsupported Content-Encoding", code=""), "invalid_request"),
    (refuses(422, "body.model: Field required", code=""), "invalid_request"),
    (
        refuses(
            429,
            f"You exceeded your rate limits for `{LLM}`. Retry the request after 30 sec. Read "
            "more: https://docs.tokenfactory.nebius.com/ai-models-inference/rate-limits",
            "rate_limit_error",
            "rate_limit_exceeded",
            Retry_After="30",
        ),
        "rate_limit",
    ),
    (refuses(429, "System is overloaded", "rate_limit_error", "slow_down"), "overloaded"),
    (refuses(429, "Time to first token exceeded 30 s", "timeout", "slow_down"), "overloaded"),
    (refuses(500, LATER, "server_error", ""), "server_error"),
    (
        refuses(500, "The model failed to process the request.", "InternalServerError"),
        "server_error",
    ),
    (refuses(503, LATER, "service_unavailable_error", ""), "overloaded"),
    (refuses(503, "No available endpoints\n", "service_unavailable_error", ""), "overloaded"),
    (refuses(529, "System is overloaded\n", "server_error", ""), "overloaded"),
)
"""Every error that the service's own description shows for this path (its version of 22 December
2026, read on the 28th), and what each is in the words of Claude Code's `error` field."""


@dataclass(frozen=True)
class Asked:
    """One request as it came in."""

    body: dict[str, Any]
    headers: dict[str, str]
    """Their names in small letters, without the key's own."""
    signed_in: bool
    """Whether it came with the key that was expected."""
    length: int

    @property
    def messages(self) -> list[dict[str, Any]]:
        found = self.body["messages"]
        assert isinstance(found, list)
        return found

    @property
    def pictures(self) -> list[str]:
        """What stands in each picture of it, in their order (`picture`)."""
        return [
            base64.b64decode(part["image_url"]["url"].split("base64,", 1)[1])[8:].decode().rstrip()
            for message in self.messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
            if part["type"] == "image_url"
        ]

    def told(self, role: str) -> list[Any]:
        """The contents of all messages of one role."""
        return [message["content"] for message in self.messages if message["role"] == role]


class Chat:
    """The service, for as long as the `with` lasts."""

    def __init__(self, *script: Reply, most_pictures: int | None = None) -> None:
        self.script = list(script)
        self.most_pictures = most_pictures
        self.asked: list[Asked] = []
        """Every request, those among them that were turned down."""
        self.at = 0
        """How many answers of the script were given."""
        self._changed = threading.Condition()
        self._closing = threading.Event()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self) -> Chat:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._closing.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(10.0)

    def more(self, *script: Reply) -> None:
        """Adds to the script."""
        with self._changed:
            self.script += script

    def soon(self, requests: int) -> None:
        """Returns once so many requests have come in."""
        with self._changed:
            assert self._changed.wait_for(lambda: len(self.asked) >= requests, PATIENCE_S), (
                f"{len(self.asked)} requests came in, and not {requests}"
            )

    def _take(self, asked: Asked, path: str) -> Reply:
        """Keeps a request, and says what it is answered with."""
        with self._changed:
            self.asked.append(asked)
            self._changed.notify_all()
            if path != "/v1/chat/completions":
                return refuses(404, f"nothing is at {path}")
            if not asked.signed_in:
                return refuses(401, "that is not the key")
            if wrong := objection(asked.body):
                return refuses(400, wrong)
            if self.most_pictures is not None and len(asked.pictures) > self.most_pictures:
                return refuses(400, TOO_MANY.format(self.most_pictures))
            if self.at >= len(self.script):
                return refuses(418, "the script is over")
            self.at += 1
            return self.script[self.at - 1]

    def _handler(service) -> type[BaseHTTPRequestHandler]:
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"  # a connection stays open unless somebody closes it

            def do_POST(self) -> None:
                data = self.rfile.read(int(self.headers["Content-Length"]))
                headers = {name.lower(): value for name, value in self.headers.items()}
                signed_in = headers.pop("authorization", "") == f"Bearer {KEY}"
                asked = Asked(json.loads(data), headers, signed_in, len(data))
                self._give(service._take(asked, self.path))

            def _give(self, reply: Reply) -> None:
                if reply.held is not None:
                    while not reply.held.wait(0.02):
                        if service._closing.is_set():
                            return
                if reply.hangs_up == "at once" or service._closing.wait(reply.after_s):
                    self.close_connection = True
                    return
                body = reply.body if isinstance(reply.body, bytes) else json.dumps(reply.body)
                data = body if isinstance(body, bytes) else body.encode()
                with contextlib.suppress(OSError):  # whoever asked may have gone
                    self.send_response(reply.status)
                    self.send_header("Content-Type", "application/json")
                    for name, value in reply.headers.items():
                        self.send_header(name, value)
                    if reply.drips:
                        self.close_connection = True
                        self.end_headers()
                        while not service._closing.wait(0.05):
                            self.wfile.write(b" ")
                        return
                    if reply.chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        for at in range(0, len(data), 100):
                            part = data[at : at + 100]
                            self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
                        self.wfile.write(b"0\r\n\r\n")
                        return
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    halfway = reply.hangs_up == "halfway"
                    self.wfile.write(data[: len(data) // 2] if halfway else data)
                    self.close_connection = self.close_connection or halfway

            def log_message(self, *_: Any) -> None:
                pass

        return Handler


def objection(body: Mapping[str, Any]) -> str:
    """What a strict server has against a request, or nothing."""
    said = body.get("messages")
    if not isinstance(said, list) or not said:
        return "messages: a list is expected"
    owed: list[str] = []
    """The calls of the last answer that nobody has answered yet."""
    seen: set[str] = set()
    for number, message in enumerate(said):
        role, content = message.get("role"), message.get("content")
        if role == "tool":
            if message.get("tool_call_id") not in owed:
                return f"messages[{number}] answers no call of the message before it"
            if isinstance(content, list) and (wrong := _no_content(content)):
                return f"messages[{number}]: {wrong}"
            if not isinstance(content, str | list):
                return f"messages[{number}]: a tool's answer is neither a string nor a list"
            owed.remove(message["tool_call_id"])
            continue
        if owed:
            return f"messages[{number}] follows on calls without an answer: {owed}"
        if role == "system":
            if number or not isinstance(content, str):
                return f"messages[{number}]: a system message is the first, and a string"
        elif role == "user":
            if wrong := _no_content(content):
                return f"messages[{number}]: {wrong}"
        elif role == "assistant":
            for made in message.get("tool_calls") or []:
                try:
                    given = json.loads(made["function"]["arguments"], parse_constant=_no_number)
                except ValueError as e:
                    return f"messages[{number}]: a call's arguments are no JSON: {e}"
                if not isinstance(given, dict):
                    return f"messages[{number}]: a call's arguments are no object"
                if not made["id"] or made["id"] in seen:
                    return f"messages[{number}]: a call's id is missing or was there before"
                seen.add(made["id"])
                owed.append(made["id"])
            if not isinstance(content, str) and not owed:
                return f"messages[{number}]: neither words nor calls"
        else:
            return f"messages[{number}]: there is no role {role!r}"
    if owed:
        return f"calls without an answer: {owed}"
    return "" if said[-1]["role"] in ("user", "tool") else "nobody has asked anything"


def _no_number(said: str) -> None:
    raise ValueError(f"{said} is no JSON")


def _no_content(content: Any) -> str:
    """What is wrong with a user's message."""
    if isinstance(content, str):
        return "" if content else "it is empty"
    if not isinstance(content, list) or not content:
        return "it is neither a string nor a list of parts"
    for part in content:
        if part.get("type") == "text" and isinstance(part.get("text"), str) and part["text"]:
            continue
        head, _, data = str((part.get("image_url") or {}).get("url") or "").partition(",")
        if part.get("type") != "image_url" or head not in PICTURES:
            return f"a part is neither a text nor a picture: {str(part)[:80]}"
        try:
            base64.b64decode(data, validate=True)
        except binascii.Error:
            return "a picture is no base64"
    return ""


# ── the robot's server ────────────────────────────────────────────────────────────────────────


def picture(words: str) -> bytes:
    """A PNG's first bytes and some words. Nothing here looks at a picture, and a test wants to know
    each one again."""
    return b"\x89PNG\r\n\x1a\n" + words.encode().ljust(60)


def log_of(plan: Path) -> list[dict[str, Any]]:
    """What the robot's servers with this plan were asked."""
    path = Path(f"{plan}.log")
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def robot(argv: Sequence[str]) -> int:
    plan = json.loads(Path(argv[0]).read_text("utf-8"))

    def note(**said: Any) -> None:
        with open(f"{argv[0]}.log", "a", encoding="utf-8", newline="\n") as log:
            log.write(json.dumps(said) + "\n")

    note(started=list(argv[1:]), env=sorted(os.environ), key_in=_with_the_key(os.environ))
    if not plan.get("starts", True):
        sys.stderr.write("the robot's server failed as it was asked to\n")
        return 1
    number = sum("began" in line for line in log_of(Path(argv[0])))

    def played(params: Mapping[str, Any]) -> dict[str, Any]:
        nonlocal number
        script = plan.get("calls") or []
        does = script[number] if number < len(script) else {}
        number += 1
        note(began=params["name"], asked=params.get("arguments") or {})
        if does.get("then") == "dies":
            os._exit(9)
        if does.get("then") == "hangs":
            threading.Event().wait()
        content: list[dict[str, Any]] = [
            {"type": "text", "text": does.get("text", f"call {number} is done")}
        ]
        views = [picture(f"{number}.{view}") for view in range(1, 1 + does.get("pictures", 0))]
        shown = [base64.b64encode(view).decode() for view in views]
        for view, data in enumerate([*shown, *filter(None, [does.get("photo")])], 1):
            content.append({"type": "text", "text": f"camera {view}:"})
            content.append({"type": "image", "data": data, "mimeType": "image/png"})
        note(ended=params["name"])
        if "refused" in does:
            raise ValueError(does["refused"])
        return {"content": content, "isError": bool(does.get("failed"))}

    def answered(method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            return {
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "roboglot", "version": "0"},
                "instructions": plan.get("instructions", ""),
            }
        if method == "tools/list":
            told = {"inputSchema": {"type": "object"}}
            return {"tools": [{"name": n, "description": f"What {n} does.", **told} for n in TOOLS]}
        return played(params) if method == "tools/call" else {}

    for line in sys.stdin.buffer:
        asked = json.loads(line)
        if "id" not in asked:
            continue
        said: dict[str, Any] = {"jsonrpc": "2.0", "id": asked["id"]}
        try:
            said["result"] = answered(asked["method"], asked.get("params") or {})
        except ValueError as e:
            said["error"] = {"code": -32602, "message": str(e)}
        sys.stdout.buffer.write(json.dumps(said).encode() + b"\n")
        sys.stdout.buffer.flush()
    return 0


def _with_the_key(env: Mapping[str, str]) -> list[str]:
    return sorted(name for name, value in env.items() if KEY in value)


# ── the program itself, in a hurry ────────────────────────────────────────────────────────────


def chat(argv: Sequence[str]) -> int:
    # The package as it is found, without what its own first file brings: that is the simulator's
    # side, which takes longer to import than all that a test asks of the program.
    package = importlib.util.find_spec("roboglot_robolab")
    assert package is not None
    sys.modules[package.name] = importlib.util.module_from_spec(package)
    from roboglot_robolab.evalrun import chat as program

    waits, answer_s, *rest = argv
    program.RETRIES_S = tuple(float(wait) for wait in waits.split(","))
    program.ANSWER_S = (float(answer_s),)
    ask, play = program.Service.ask, program.Robot.call

    def asked(service: Any, *said: Any, **more: Any) -> dict[str, Any]:
        body = ask(service, *said, **more)
        if str(body.get("id")).startswith("dies"):
            os._exit(9)
        return body

    async def played(robot: Any, one: Any) -> Any:
        said = await play(robot, one)
        if one.id.startswith("dies"):
            os._exit(9)
        return said

    program.Service.ask, program.Robot.call = asked, played  # type: ignore[method-assign]
    return program.main(rest)


ROLES: dict[str, Callable[[Sequence[str]], int]] = {"robot": robot, "chat": chat}

__all__ = ["KEY", "LLM", "Asked", "Chat", "Reply", "answer", "call", "calls", "refuses", "replace"]

if __name__ == "__main__":
    code = ROLES[sys.argv[1]](sys.argv[2:])
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # as `chat.py` does, since a request may still be out
