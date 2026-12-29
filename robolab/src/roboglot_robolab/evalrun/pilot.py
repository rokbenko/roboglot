"""One episode's pilot: a headless session whose only tools are the robot's, of Claude Code where
Claude flies, and of our own `chat.py` where the LLM answers by a Chat Completions API.

`Recipe` says how every session of an experiment is started, and is part of what the experiment
freezes. `Air` is the folder one session flies from. `Session` is its process, resumed where the
service and not the pilot broke it off.

**What the pilot may not learn from its surroundings.** Claude Code tells the LLM where it saved
each picture, so the paths a session can see are part of its prompt. They name no task: the folder
is called after the session's own random id, and the record is kept elsewhere. Its configuration
folder is new for each episode, so nothing of another episode, or of whoever runs this, is in it.
Its environment is built from a short list of names and not copied, so no credential but the one it
signs in with can reach it, and that one is on no command line, in no file and in no record.

**A pilot that stops has stopped.** A session has its one prompt on the command line, and its first
turn is its last. `--send-on` is for practice. A pilot that stops before its episode is over is then
told that it runs on (`SEND_ON`): its session reads that from its standard input, which stays open,
so that the end of a turn is not the end of its process, and the robot's server, its seat at the
robot and all that it was told live on into the next turn.

Every flag of Claude Code's is in `claude --help` of 2.1.353 and ran in real sessions of 21 and 22
December 2026. `--resume` did so after the session's process had been killed in the middle of an
episode: the LLM went on from all it had seen, and the server, which was a new process, asked it for
its verdict on the task once more.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from .kept import Kept
from .stream import Ending, Expected, Record, clean, ending_of

SERVER = "robot"
"""The MCP server's name in the session, and so the middle of each tool's: `mcp__robot__...`."""
ROBOT_TOOLS = (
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
"""What `roboglot serve-mcp` offers. A test holds this to `roboglot.mcp_server.TOOL_NAMES`, which
is not imported here because it brings the whole of the server with it."""
KEPT_BACK = (
    "robot_list",
    "robot_list_verbs",
    "robot_say",
    "robot_load_glotfile",
    "robot_recall",
    "robot_remember",
)
"""Those of them that the pilot is not given. The first two answer with what its prompt says of the
arm and its verbs, and the server's own words tell every pilot to begin with them. In 48 practice
episodes the small LLM called the first in all and the second in 43, and their 29,000 characters
went along in every request after that. The first also calls the robot by its adapter's name, which
is the benchmark's. The other four do nothing here that a pilot alone at a table has a use for."""
OFFERED = tuple(name for name in ROBOT_TOOLS if name not in KEPT_BACK)
"""The tools that the pilot has. A real 2.1.354 told a session of no other (24 December 2026)."""
CHAIN_MAX = 12
"""The most verbs that one `robot_run_verbs` takes, held to the server's own number likewise."""

SERVER_START_MS = 600_000
"""How long the robot's server may take to come up. On a machine under load it took 71 seconds,
and Claude Code's own limit of 30 let the session go on without a robot (a real session, 21
December 2026). With 180 the robot was still not there in 9 of 690 practice sessions, on a machine
with nothing to spare. It also holds the arm still for the episode's first second before it is up,
and a simulator's first steps are its slowest."""
TOOL_CALL_MS = CHAIN_MAX * 600_000
"""How long one tool call may take. A verb ends itself within 600 seconds of wall time, and a chain
is up to `CHAIN_MAX` of them."""

COMPACT_WINDOW = 1_000_000
"""How full a session's context may get, in tokens, before Claude Code sums it up and goes on from
the summary: as full as the LLM's own window lets it, which takes no more than there is. Left alone
it is a number Anthropic tunes, 400,000 when Claude Code's pages were read on 21 December 2026, so
it could change within an experiment, and a summary takes every picture from the pilot in the middle
of its work. The first real sessions grew by 3,300 to 3,900 tokens an answer (22 December 2026). So
400,000 come after some 100 answers, and this after some 250.

Long before either it may take the oldest pictures out, where a request would hold too many bytes of
them, and its pages name no setting for that. How often each happens is counted
(`stream.Record.totals`)."""

SETTINGS: tuple[tuple[str, str, str], ...] = (
    ("CLAUDE_CODE_DISABLE_CLAUDE_MDS", "1", "no CLAUDE.md of anybody's is read"),
    ("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "1", "nothing is remembered from one episode to the next"),
    ("ENABLE_CLAUDEAI_MCP_SERVERS", "false", "no connector of the account's joins the robot"),
    ("ENABLE_TOOL_SEARCH", "false", "every tool is there from the first turn"),
    ("MCP_TIMEOUT", str(SERVER_START_MS), "how long the robot's server may take to start"),
    ("MCP_CONNECT_TIMEOUT_MS", str(SERVER_START_MS), "and how long the first turn waits for it"),
    ("MCP_CONNECTION_NONBLOCKING", "0", "which it does"),
    ("MCP_TOOL_TIMEOUT", str(TOOL_CALL_MS), "how long one tool call may take"),
    ("CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT", str(TOOL_CALL_MS), "and may be silent"),
    ("CLAUDE_CODE_MCP_AUTO_BACKGROUND_MS", "0", "no long move goes on behind the pilot's back"),
    ("CLAUDE_CODE_DISABLE_BACKGROUND_TASKS", "1", "nor anything else"),
    ("CLAUDE_CODE_MAX_TOOL_USE_CONCURRENCY", "1", "calls made together run one after another"),
    ("MAX_MCP_OUTPUT_TOKENS", "200000", "pictures count against this, and none is cut"),
    ("CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH", "65536", "the server's instructions arrive whole"),
    ("CLAUDE_CODE_AUTO_COMPACT_WINDOW", str(COMPACT_WINDOW), "no session is summed up early"),
    ("CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK", "1", "no other LLM takes over where one refuses"),
    ("CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK", "1", "nor where one is not to be had"),
    ("CLAUDE_CODE_RETRY_WATCHDOG", "1", "a limit or a busy service is waited out"),
    ("CLAUDE_CODE_RETRY_WATCHDOG_USAGE_LIMIT_RECHECK_MS", "600000", "and a reset is noticed"),
    ("CLAUDE_CODE_STARTUP_FAILURE_RESULTS", "1", "a start that is refused says why"),
    ("DISABLE_AUTOUPDATER", "1", "the version stays the one the experiment froze"),
    ("DISABLE_UPDATES", "1", "whoever asks"),
)
"""The session's environment, name by name, with what each is for. All of them are in the env-vars
page of code.claude.com/docs as read on 21 December 2026. That page says `MCP_TIMEOUT` is the
server's start and `MCP_TOOL_TIMEOUT` one tool call."""
WAIT_CAP = "CLAUDE_CODE_RETRY_WATCHDOG_MAX_USAGE_LIMIT_WAIT_MS"
"""The longest the watchdog waits for a usage limit, which follows `--max-wait-hours`. It is in the
errors page ("Tune retry behavior") and has no row in the env-vars page."""

PASSED_ON = (
    *("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TERM"),
    *("TMPDIR", "TEMP", "TMP", "LD_LIBRARY_PATH", "XDG_RUNTIME_DIR"),
    *("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "OS", "USERNAME"),
    *("USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA"),
    *("PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES"),
    *("NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"),
    *("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS"),
)
"""What a session keeps of the runner's own environment: what a program needs to run at all and to
reach the network. Everything else stays behind, every credential among it."""

ONE_THREAD = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
"""What tells numpy to stay in one thread. A Python that had imported it held 273 MB on a
machine of 8 threads, and 48 like this."""

BILLINGS = {
    "subscription": "CLAUDE_CODE_OAUTH_TOKEN",
    "api": "ANTHROPIC_API_KEY",
    "nebius": "NEBIUS_API_KEY",
}
"""The one credential each way of paying signs in with. `claude setup-token` makes the first."""
SIGN_IN_NAMES = ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "NEBIUS_API_KEY")
"""The same names, for the lines that say them. Whatever is looked up in `BILLINGS` is then looked
up in an environment, and a line for a person takes no part in that."""
KEY_SOURCES = {
    "subscription": ("none",),
    "api": ("ANTHROPIC_API_KEY",),
    "nebius": ("NEBIUS_API_KEY",),
}
"""What `apiKeySource` then is in the opening event, from the table in the agent-sdk/typescript
page: `none` is a sign-in that is no API key, a subscription's token among them."""
EFFORTS = ("low", "medium", "high", "xhigh", "max")

CHAT = ("nebius",)
"""The ways of paying whose LLM answers by a Chat Completions API. `chat.py` flies those, and Claude
Code has no part in it."""
APIS = {"nebius": "https://api.tokenfactory.nebius.com/v1"}
"""Where each of them answers, unless `--api` says another place."""
CHAT_PROGRAM = (sys.executable, "-m", "roboglot_robolab.evalrun.chat")
LONGEST_ANSWER = 16_384
"""The most tokens of one answer, its thinking among them: as many as NVIDIA's own examples for
Nemotron 3.5 Super VL ask for (its card on Hugging Face, read on 28 December 2026)."""
SAMPLING = (("--temperature", "0.6"), ("--top-p", "0.95"))
"""What the same card recommends for Nemotron where pictures are in the request."""
PICTURES = 8
"""The most pictures in one request (`chat.Conversation.make_room`): four looks of the arm's two
cameras, and after a cut the last two. Nebius takes no more of them for Nemotron 3.5 Super VL. None
of its pages says so, but its refusal does: "At most 8 image(s) may be provided in one prompt" (29
December 2026). Where a refusal names fewer, that is kept to."""
PLACES = ("answers", "message")
PICTURES_IN = "answers"
"""Where the pictures of a look stand: in the answer of the tool that took them, or in a `message`
of a user's after it. NVIDIA's chat template for Nemotron takes both, and with the second it drops
all that the LLM thought before. Asked at Nebius on 29 December 2026 it saw the pictures in both,
and knew what it had thought in the first alone."""
POINTS_IN = "thousandths"
"""What the LLM counts a pixel in, one of `pointing.UNITS`. That module says why."""
MOST_ANSWERS = 300
"""The most answers of one session, those that were asked for again among them. A pilot that goes
round in a loop without a move would go on for as long as the runner lets it, and each answer is
paid for. The longest of 91 practice sessions of Opus 5.6 had 83 (December 2026)."""

RESUME_PROMPT = "Continue from where you left off."
"""What a session is told when it goes on after an outage: Claude Code's own default words for it
(`CLAUDE_CODE_RESUME_PROMPT`), so nothing is said to the pilot that this runner made up."""

SEND_ON = (
    "The episode is still running, N s are left. Look and go on until a tool says that it is over."
)
"""What a pilot is told with `--send-on` whose turn ended by itself while its episode runs on, with
the seconds that are left for the N. It is one fixed message, the same for every task and every
episode. But RoboLab ends an episode the moment its success check passes, so whoever hears that it
runs on after his last word can tell that it has not passed. In our practice flights 97 pilots were
sent on so, and 3 of them won after it."""
SENT_IN_A_ROW = 3
"""How often in a row it is told so without the simulator's clock having moved since. After that its
word stands, and its session ends."""

ROBOGLOT = (sys.executable, "-m", "roboglot")
"""Roboglot as it is installed beside this runner."""

LONGEST_COMMAND = 32_000
"""Windows takes 32,767 characters of command line, and the pilot's prompt is on it. The rest is
for the keeper it is started under."""


def passed_on(base: Mapping[str, str]) -> dict[str, str]:
    """What a session keeps of the environment this runner was started in."""
    return {name: value for name, value in base.items() if name.upper() in PASSED_ON}


def full_name(llm: str, billing: str = "subscription") -> bool:
    """Whether this names one LLM for good. `opus` and the like are aliases, which move. Where many
    makers' LLMs are to be had, the maker is a part of the name."""
    if billing in CHAT:
        return re.fullmatch(r"[\w.\-]+/[\w.\-]*\d[\w.\-]*", llm, re.ASCII) is not None
    return re.fullmatch(r"claude-[a-z0-9.\-]*\d[a-z0-9.\-]*(\[1m\])?", llm) is not None


@dataclass(frozen=True)
class Recipe:
    """How a session is started: the same way for every episode of an experiment."""

    claude: tuple[str, ...]
    """The command that is Claude Code, and nothing where it has no part (`CHAT`)."""
    claude_code: str
    """The version it says it is."""
    llm: str
    effort: str
    prompt: str
    """The pilot's system prompt, whole."""
    glotfile: Path | None
    """The task contract, or None for a robot flown without one, which `probe` alone does."""
    robot: str = "robolab:sim"
    server: tuple[str, ...] = ROBOGLOT
    """The command that is Roboglot."""
    billing: str = "subscription"
    own_sign_in: bool = False
    """Uses the sign-in Claude Code already has on this computer, and with it that configuration
    folder: for trying things out where there is no token."""
    wait_s: float = 6 * 3600.0
    """How long a session may wait for a limit or an outage."""
    send_on: bool = False
    """Whether a pilot that stops while its episode runs on is told so (`SEND_ON`)."""
    api: str = ""
    """Where the LLM answers, for one of `CHAT`: another place than `APIS` has for it."""

    @property
    def by_chat(self) -> bool:
        """Whether `chat.py` flies, and not Claude Code."""
        return self.billing in CHAT

    def flags(self, mcp_config: str) -> list[str]:
        """Everything after the prompt that is the same for each session but its id."""
        if self.by_chat:
            return [
                "--llm",
                self.llm,
                "--effort",
                self.effort,
                "--system-prompt",
                self.prompt,
                "--mcp-config",
                mcp_config,
                "--api",
                self.api or APIS[self.billing],
                "--longest-answer",
                str(LONGEST_ANSWER),
                *(word for pair in SAMPLING for word in pair),
                "--pictures",
                str(PICTURES),
                "--pictures-in",
                PICTURES_IN,
                "--points-in",
                POINTS_IN,
                "--most-answers",
                str(MOST_ANSWERS),
                *(["--input-format", "stream-json"] if self.send_on else []),
            ]
        return [
            "--" + "model",
            self.llm,
            "--effort",
            self.effort,
            "--system-prompt",
            self.prompt,
            "--restricted",
            "--tools",
            "",
            "--strict-mcp-config",
            "--mcp-config",
            mcp_config,
            "--allowedTools",
            f"mcp__{SERVER}__*",
            "--disallowedTools",
            *(f"mcp__{SERVER}__{name}" for name in KEPT_BACK),
            "--permission-mode",
            "dontAsk",
            "--disable-slash-commands",
            *(["--input-format", "stream-json"] if self.send_on else []),
            "--output-format",
            "stream-json",
            "--verbose",
        ]

    def command(self, air: Air, words: str, session: str, *, resume: bool) -> list[str]:
        """The command line of a session whose first message is `words`. Where it is sent on, they
        come on its standard input (`message`). Where not, they stand right after `-p`, since
        `--tools`, `--mcp-config`, `--allowedTools` and `--disallowedTools` each take as many
        words as follow them."""
        which = ["--resume", session] if resume else ["--session-id", session]
        prompt = [] if self.send_on else [words]
        flags = self.flags(str(air.robot_json))
        if self.by_chat:
            # The words may begin with a dash of their own. Where they come later there is no `--`
            # either: the keeper takes one at the very end for a command that was left out.
            behind = ["--", *prompt] if prompt else []
            return [*CHAT_PROGRAM, *which, "--folder", str(air.config), *flags, *behind]
        return [*self.claude, "-p", *prompt, *which, *flags]

    def settings(self) -> dict[str, str]:
        """The variables a session is given, less its folder and its credential. All of them are
        Claude Code's, and `chat.py` has what it needs on its command line."""
        if self.by_chat:
            return {}
        return {
            **{name: value for name, value, _why in SETTINGS},
            WAIT_CAP: str(int(self.wait_s * 1000)),
        }

    def environment(self, air: Air, base: Mapping[str, str]) -> dict[str, str]:
        """The session's whole environment, from the runner's."""
        given = {**passed_on(base), **self.settings()}
        if self.by_chat:
            given |= dict.fromkeys(ONE_THREAD, "1")
        if not self.own_sign_in:
            if not self.by_chat:
                given["CLAUDE_CONFIG_DIR"] = str(air.config)
            name = BILLINGS[self.billing]
            given[name] = base[name]
        return given

    def secrets(self, base: Mapping[str, str]) -> list[str]:
        """The values that may be written nowhere: this run's credential, and any other there is. A
        shell may have left a line's end on one, with which nobody would say it again."""
        given = (base.get(name, "").strip() for name in BILLINGS.values())
        return [value for value in given if value]

    def sign_in_missing(self, base: Mapping[str, str]) -> str | None:
        """Why a session could not sign in, in words, or None where it could."""
        if self.own_sign_in or base.get(BILLINGS[self.billing]):
            return None
        by_subscription, *by_key = SIGN_IN_NAMES
        for billing, name in zip(("api", "nebius"), by_key, strict=True):
            if self.billing == billing:
                return f"--billing {billing} signs in with {name}, and it is not set"
        return (
            f"{by_subscription} is not set. `claude setup-token` prints a token for a "
            "subscription: put it in this shell's environment, never on a command line. To try "
            "something on a computer where Claude Code is signed in already, pass --own-sign-in "
            "instead"
        )

    def servers(self, air: Air, address: str | None) -> dict[str, Any]:
        """What `--mcp-config` names: the one server there is. The address is `HOST:PORT/N` for the
        far end's episode N and no other, so a session that is resumed too late, or a server that
        is slow to come up, finds its own episode or none. Without an address the robot brings its
        own world, as `robolab:mock` does. Its log is off: it would repeat every call and every
        intent in each answer, for the LLM to read, and `stream.jsonl` has all of it."""
        there = [] if address is None else ["--address", address]
        contract = (
            [] if self.glotfile is None else ["--glotfile", str(self.glotfile), "--lock-glotfile"]
        )
        command, *args = self.server
        return {
            "mcpServers": {
                SERVER: {
                    "type": "stdio",
                    "command": command,
                    "args": [
                        *args,
                        "serve-mcp",
                        "--robot",
                        self.robot,
                        *there,
                        *contract,
                        "--yes",
                        "--no-memory",
                        "--no-log",
                    ],
                    "env": {
                        "ROBOGLOT_MEMORY_DIR": str(air.root / "memory"),
                        "ROBOGLOT_REGISTRY_DIR": str(air.root / "registry"),
                        # The server has no use for the sign-in, so it is handed an empty one.
                        # CLAUDE_CODE_SUBPROCESS_ENV_SCRUB would see to it as well, and turns
                        # dontAsk back into the default mode (2.1.354, 22 December 2026).
                        **dict.fromkeys(BILLINGS.values(), ""),
                        # numpy keeps memory for every thread it might use, and this one works
                        # out nothing larger than an arm of seven joints.
                        **dict.fromkeys(ONE_THREAD, "1"),
                    },
                    "alwaysLoad": True,
                }
            }
        }

    def expected(self, session: str) -> Expected:
        return Expected(
            tools=tuple(f"mcp__{SERVER}__{name}" for name in OFFERED),
            server=SERVER,
            llm=self.llm,
            claude_code=self.claude_code,
            session=session,
            sign_in=KEY_SOURCES[self.billing],
        )

    def said(self) -> dict[str, Any]:
        """The recipe as an experiment freezes it and a submission discloses it. The prompt and the
        contract are in it by their hashes, elsewhere, and paths of this computer are not. How
        long a session may wait for the service is left out, since it may differ between starts."""
        flags = self.flags("robot.json")
        flags[flags.index("--system-prompt") + 1] = "pilot.md"
        ours = self.server == ROBOGLOT
        return {
            "robot": self.robot,
            "server": "roboglot" if ours else list(self.server),
            "billing": self.billing,
            "own_sign_in": self.own_sign_in,
            "flags": flags,
            "environment": {} if self.by_chat else {name: value for name, value, _why in SETTINGS},
            "send_on": SEND_ON if self.send_on else "",
            **({"api": self.api or APIS[self.billing]} if self.by_chat else {}),
        }


def message(words: str) -> bytes:
    """One message for a session that reads them from its standard input: a line of JSON, in the
    shape the agent-sdk/typescript page gives as `SDKUserMessage`."""
    said = {
        "type": "user",
        "message": {"role": "user", "content": words},
        "parent_tool_use_id": None,
    }
    return json.dumps(said).encode("ascii") + b"\n"


@dataclass(frozen=True)
class Air:
    """The folder one session flies from, named by nothing but its id."""

    root: Path

    @property
    def work(self) -> Path:
        """Where the session is started, and it stays empty."""
        return self.root / "work"

    @property
    def config(self) -> Path:
        return self.root / "config"

    @property
    def robot_json(self) -> Path:
        return self.root / "robot.json"

    @classmethod
    def make(cls, under: Path, session: str) -> Air:
        air = cls(under / session[:8])
        for folder in (air.work, air.config, *(air.root / n for n in ("memory", "registry"))):
            folder.mkdir(parents=True, exist_ok=True)
        return air

    def clear(self) -> bool:
        """Deletes the folder: Claude Code's own transcript is in it, with every picture. Windows
        keeps a file a moment after the process that had it open, so this looks again."""
        for pause in (0.0, 0.2, 1.0, 3.0):
            time.sleep(pause)
            shutil.rmtree(self.root, ignore_errors=True)
            if not self.root.exists():
                return True
        return False


class Session:
    """One session's process, and the next one where it is resumed."""

    def __init__(
        self,
        recipe: Recipe,
        air: Air,
        record: Record,
        *,
        session: str,
        instruction: str,
        address: str | None,
        base: Mapping[str, str],
        folder: Path,
    ) -> None:
        """`base` is the environment to build from, and `folder` where the episode's record is."""
        self.recipe = recipe
        self.air = air
        self.record = record
        self.id = session
        self.instruction = instruction
        self.expected = recipe.expected(session)
        self._base = base
        self._folder = folder
        self._secrets = [secret.encode() for secret in recipe.secrets(base)]
        self._kept: Kept | None = None
        self._open = False
        """Whether something may still be said to it."""
        self._readers: list[threading.Thread] = []
        self._stderr: deque[str] = deque(maxlen=40)
        air.robot_json.write_text(json.dumps(recipe.servers(air, address), indent=1), "utf-8")

    def start(self, *, resume: bool = False, words: str = "") -> None:
        """Starts the process, and tells it `words`: without any, the task's instruction, or what
        there is to say after an outage. What it says itself goes to the record on a thread of its
        own, or a line with three pictures in it would fill the pipe and stop the session."""
        words = words or (RESUME_PROMPT if resume else self.instruction)
        command = self.recipe.command(self.air, words, self.id, resume=resume)
        env = self.recipe.environment(self.air, self._base)
        self.record.begin_process(
            session=self.id,
            resume=resume,
            said=words,
            argv=command,
            environment={**self.recipe.settings(), "names_passed_on": sorted(env)},
        )
        self._stderr.clear()
        self._open = self.recipe.send_on
        self._kept = kept = Kept(
            command,
            env=env,
            cwd=self.air.work,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            feed=self._open,
        )
        if self._open:
            kept.say(message(words))
        errors = kept.stderr
        self._readers = [
            threading.Thread(target=self._read, args=(kept.stdout,), daemon=True),
            threading.Thread(target=self._read_errors, args=(errors,), daemon=True),
        ]
        for reader in self._readers:
            reader.start()

    def _read(self, pipe: IO[bytes]) -> None:
        with contextlib.suppress(OSError, ValueError):
            for line in pipe:
                self.record.feed(line)

    def _read_errors(self, pipe: IO[bytes]) -> None:
        with (
            contextlib.suppress(OSError, ValueError),
            open(self._folder / "stderr.log", "ab") as log,
        ):
            for line in pipe:
                line = clean(line, self._secrets)
                log.write(line)
                log.flush()
                self._stderr.append(line.decode("utf-8", "replace"))

    @property
    def runs(self) -> bool:
        return self._kept is not None and self._kept.poll() is None

    @property
    def waits(self) -> bool:
        """Whether its turn has ended while its process runs on, to be told more or to `finish`."""
        return self._open and self.record.result is not None and self.runs

    def say(self, words: str) -> None:
        """Begins another turn of the same session."""
        assert self._kept is not None
        self._kept.say(message(words))

    def finish(self) -> None:
        """Nothing more is said to it, so its process ends once its turn has."""
        if self._open and self._kept is not None:
            self._kept.hush()
        self._open = False

    def interrupt(self) -> None:
        """Ctrl-C, where the system has one to send: the turn ends and the session says its last
        account. Windows has none for a process without a console."""
        if self._kept is not None:
            self._kept.tell("interrupt")

    def stop(self, *, ask_s: float = 0.0) -> None:
        """Ends the session, its server and all, and returns once they are gone. `ask_s` is how
        long it may take to end by itself first, where it can be asked."""
        kept = self._kept
        if kept is None:
            return
        if ask_s > 0 and sys.platform != "win32" and kept.poll() is None:
            self.interrupt()
            self.finish()
            kept.wait(ask_s)
        kept.stop()
        self._drain()

    def ending(self) -> Ending:
        """Why it ended, once it has by itself."""
        assert self._kept is not None
        code = self._kept.wait()
        self._kept.close()
        self._drain()
        return ending_of(self.record, code, "".join(self._stderr))

    def _drain(self) -> None:
        """The last lines are read before anything is made of them."""
        for reader in self._readers:
            reader.join(30.0)


def claude_version(claude: Sequence[str]) -> str:
    """The version Claude Code says it is, asked in the one way that starts no session."""
    try:
        said = subprocess.run(
            [*claude, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=120,
            check=False,
        ).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ValueError(f"{claude[0]} --version did not answer: {e}") from e
    found = re.match(r"\s*(\d+\.\d+\.\d+\S*)", said)
    if found is None:
        raise ValueError(f"{claude[0]} --version said {said[:200]!r}, which names no version")
    return found.group(1)


def command_length(recipe: Recipe) -> int:
    """How long a session's command line is as Windows counts it, for an instruction and a folder
    that are longer than any there is."""
    air = Air(Path(os.sep) / ("x" * 200))
    words = recipe.command(air, "x" * 1000, "x" * 36, resume=False)
    return len(subprocess.list2cmdline(words))


def too_long(recipe: Recipe) -> str | None:
    """Why the command line would not be taken, or None. The prompt is on it, and Windows has the
    shortest there is."""
    length = command_length(recipe)
    if sys.platform == "win32" and length > LONGEST_COMMAND:
        return (
            f"the pilot's prompt makes a command line of {length} characters, and Windows takes "
            f"{LONGEST_COMMAND}: shorten it, or run this on Linux"
        )
    return None


__all__ = [
    "APIS",
    "BILLINGS",
    "CHAIN_MAX",
    "CHAT",
    "COMPACT_WINDOW",
    "EFFORTS",
    "KEPT_BACK",
    "LONGEST_ANSWER",
    "MOST_ANSWERS",
    "OFFERED",
    "PICTURES",
    "PICTURES_IN",
    "PLACES",
    "POINTS_IN",
    "RESUME_PROMPT",
    "ROBOGLOT",
    "ROBOT_TOOLS",
    "SAMPLING",
    "SEND_ON",
    "SENT_IN_A_ROW",
    "SERVER",
    "SETTINGS",
    "SIGN_IN_NAMES",
    "Air",
    "Recipe",
    "Session",
    "claude_version",
    "command_length",
    "full_name",
    "message",
    "passed_on",
    "too_long",
]
