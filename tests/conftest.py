"""Shared fixtures. Nothing here touches the network or needs an API key."""

from __future__ import annotations

import contextlib
import faulthandler
import functools
import importlib
import importlib.util
import itertools
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import pytest

from roboglot import doctor, ui
from roboglot.glotfile.parser import load_glot
from roboglot.glotfile.schema import GlotFile
from roboglot.transport.mock import MockTransport
from roboglot.verbs.registry import VerbRegistry, default_registry
from tests import support

if TYPE_CHECKING:
    from tests.fake_jetson_hostd import FakeHostd

REPO = Path(__file__).resolve().parents[1]
TASKS = REPO / "tasks"

EXIT_GRACE_S = 120

VENDOR_LIBRARIES = ("anthropic", "google.genai", "openai", "typesafe_sdk")
"""What `roboglot[all]` and `roboglot[decision]` install, by the name Python imports: the libraries
the wire tests drive against a stand-in, and skip without."""


_IMPORT_EACH = """
import importlib, sys
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except Exception as e:  # half an install may raise anything
        print(f"{name} ({type(e).__name__}: {e})")
"""


def missing_vendor_libraries() -> list[str]:
    """Each of `VENDOR_LIBRARIES` that does not import here, with what its import raised.

    Imported by a child Python on this one's interpreter, never by this one: a library imported
    here would sit in `sys.modules` before the first test, where tests hold that the default
    path imports none of them (`test_decision_llms.py`, `test_extras_absent.py`)."""
    found = subprocess.run(
        [sys.executable, "-I", "-c", _IMPORT_EACH, *VENDOR_LIBRARIES],
        capture_output=True,
        text=True,
        timeout=EXIT_GRACE_S,
        check=False,
    )
    missing = found.stdout.splitlines()
    if found.returncode != 0:
        missing.append(f"the check itself (exit {found.returncode}: {found.stderr.strip()[-500:]})")
    return missing


def pytest_configure(config: pytest.Config) -> None:
    """With `ROBOGLOT_REQUIRE_SDKS=1`, end the run before its first test where a vendor's library is
    missing. The wire tests skip without theirs, which is right on a contributor's machine and in
    CI's test jobs, and would turn the CI jobs that install the libraries green with nothing run.
    Asked once, by the process that starts the run, and not again by each xdist worker."""
    if os.environ.get("ROBOGLOT_REQUIRE_SDKS") != "1":
        return
    if hasattr(config, "workerinput"):
        return
    if missing := missing_vendor_libraries():
        raise pytest.UsageError(
            f"ROBOGLOT_REQUIRE_SDKS=1, and these do not import here: {'; '.join(missing)}. "
            "uv sync --extra all --extra decision installs them"
        )


@pytest.fixture(autouse=True)
def _a_press_as_it_was() -> Iterator[None]:
    """A command leaves a Ctrl-C ignored to the end of its process (`KillSwitch.uninstall`), and
    the process a test runs one in goes on to the next test."""
    before = signal.getsignal(signal.SIGINT)
    yield
    if before is not None and signal.getsignal(signal.SIGINT) is not before:
        with contextlib.suppress(ValueError):  # not the main thread
            signal.signal(signal.SIGINT, before)


@pytest.fixture(autouse=True)
def _no_terminal_writer_outlives_its_test(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A command's terminal writer (`ui.TerminalWriter`) is a thread of its own, and the copy of
    each line it writes goes to whichever capture is open when it gets there. A test whose end
    gave up on a terminal it held keeps its writer (`ui.terminal_stuck`), and once the test lets
    the terminal go, that thread writes on: on a loaded runner the line it held reached the top
    of the next test's `terminal.txt`. So every writer a test started is let go and waited for
    here, before the next test can open a capture, and one that cannot finish fails the test
    that left it. `monkeypatch` is asked for so this runs before it puts `ui._writer` back."""
    before = set(threading.enumerate())
    yield
    left = ui._writer
    if left is not None:
        left.close()
    started = [
        thread
        for thread in threading.enumerate()
        if thread.name == "roboglot-terminal" and thread not in before
    ]
    for thread in started:
        thread.join(support.UNTIL_WITHIN_S)
    assert not any(thread.is_alive() for thread in started), (
        "a terminal writer outlived its test: let its terminal go and close it"
    )


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config: pytest.Config) -> None:
    """If the interpreter has not exited two minutes after pytest is done, dump every thread
    and force the exit. `faulthandler_timeout` watches a test; nothing watches the shutdown
    after the last one, and that is where a `zmq.Context` left unclosed by a failing test
    was garbage collected into a `term()` that waits forever, which held three macOS jobs
    for six hours without ever saying what they were doing. This names the frame.

    Unconfigure rather than sessionfinish, and a flush first: the failure report is printed
    inside sessionfinish, and `_exit` flushes nothing, so arming the timer any earlier
    turned the one line that mattered into a lost buffer.

    Not in an xdist worker. A worker that has run its share unconfigures and then idles until the
    last one finishes, so the timer fired there while the session was still healthy, dumped every
    thread and read as a hang. Whatever a worker wedges on at its own exit cannot hold the run:
    xdist gives each one ten seconds once the session is over, and then kills it."""
    if hasattr(config, "workerinput"):
        return
    sys.stdout.flush()
    sys.stderr.flush()
    faulthandler.dump_traceback_later(EXIT_GRACE_S, exit=True)


REAL_ROBOGLOT = support.REAL_HOME / ".roboglot"
"""The folder a person's own robots, keys and memory are in, which is not the suite's to touch."""

_HOME_BEFORE = pytest.StashKey[dict[str, tuple[int, int]]]()
_HOME_TOUCHED = pytest.StashKey[list[str]]()


def files_under(folder: Path) -> dict[str, tuple[int, int]]:
    """Every file and folder in `folder`, by its path from there: its size, and when it last
    changed. A folder's own size is left at nothing, since systems count it differently."""
    found = {}
    for path in folder.rglob("*"):
        with contextlib.suppress(OSError):  # gone since it was listed
            stat = path.lstat()
            size = 0 if path.is_dir() else stat.st_size
            found[path.relative_to(folder).as_posix()] = (size, stat.st_mtime_ns)
    return found


def pytest_sessionstart(session: pytest.Session) -> None:
    if not hasattr(session.config, "workerinput"):
        session.config.stash[_HOME_BEFORE] = files_under(REAL_ROBOGLOT)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Fail a session that left a mark in the real `~/.roboglot`, whichever process of it did.

    `_home_in_tmp` moves the home of every test, and of the processes a test starts, which are
    given this one's environment. A process given one without the home in it, or a path worked
    out before the fixture ran, would still find the real one. It is looked at once, in the
    process that starts the workers. Somebody who uses Roboglot while the suite is going fails
    the session too, which is noise, and the line it prints says so."""
    before = session.config.stash.get(_HOME_BEFORE, None)
    if before is None:
        return
    after = files_under(REAL_ROBOGLOT)
    touched = sorted(
        name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
    )
    session.config.stash[_HOME_TOUCHED] = touched
    if touched and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    if touched := config.stash.get(_HOME_TOUCHED, []):
        terminalreporter.section("the real home was touched", red=True)
        terminalreporter.line(
            f"{REAL_ROBOGLOT} changed while the suite ran: {', '.join(touched)}. A test reached "
            "it round tests/conftest.py's _home_in_tmp, or Roboglot was used here meanwhile."
        )


SOCKETPAIR_ACCEPT_S = 5.0
SOCKETPAIR_TRIES = 5


def _socketpair_that_gives_up(
    family: int = socket.AF_INET,
    type: int = socket.SOCK_STREAM,
    proto: int = 0,
    *,
    connect: Callable[[socket.socket, Any], None] = socket.socket.connect,
) -> tuple[socket.socket, socket.socket]:
    """`socket.socketpair` for Windows, with a limit on its wait.

    Windows has no real one, so CPython connects two TCP sockets on loopback: a non-blocking
    connect, then an `accept` with no timeout. A connect that fails after returning leaves that
    `accept` waiting for good. It held a full run here with the listener on 65531 and the client
    bound to 49152, the two ends of the ephemeral range, and no connection between them. Every
    event loop makes one of these, so the hang lands in whichever test is next, and all a job's
    limit says about it afterwards is that the job ran out of time."""
    host = "::1" if family == socket.AF_INET6 else "127.0.0.1"
    for _ in range(SOCKETPAIR_TRIES):
        client = socket.socket(family, type, proto)
        with socket.socket(family, type, proto) as listener:
            listener.bind((host, 0))
            listener.listen()
            listener.settimeout(SOCKETPAIR_ACCEPT_S)
            client.setblocking(False)
            with contextlib.suppress(BlockingIOError, InterruptedError):
                connect(client, listener.getsockname()[:2])
            client.setblocking(True)
            try:
                server, _peer = listener.accept()
            except TimeoutError:
                client.close()
                continue
        # the same check CPython makes: this is the connection just made, not somebody else's
        if server.getsockname() == client.getpeername() and (
            client.getsockname() == server.getpeername()
        ):
            return server, client
        server.close()
        client.close()
    raise OSError(f"no socket pair on {host} in {SOCKETPAIR_TRIES} tries")


if sys.platform == "win32":
    socket.socketpair = _socketpair_that_gives_up


_SCRATCH_DIRS = itertools.count()


def _scratch_dir(factory: pytest.TempPathFactory, name: str) -> Path:
    """A new directory of a test's own, without `factory.mktemp`.

    `mktemp` finds its next number by listing the whole base directory, which every earlier call
    added to, so the fixtures below, which asked five times per test, made each test slower than
    the last. 8,000 tests that did nothing went from 2 minutes to over 45. These live in a folder of
    their own and take their number from a counter, so nothing here is ever listed. A test's own
    `tmp_path` still goes through `mktemp`, and with only those left in the base directory that
    stays cheap."""
    path = factory.getbasetemp() / "h" / f"{name}-{next(_SCRATCH_DIRS)}"
    path.mkdir(mode=0o700, parents=True)
    return path


@pytest.fixture(autouse=True)
def _no_llm_server_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Doctor asks the local servers whether they are up. Whether any is running on the machine
    the suite runs on is not what a test is about, and on Windows a closed port takes three
    seconds to say so, for a test that merely runs `roboglot doctor`. A test about the answer
    replaces this with its own, and `test_doctor.py` holds the real probe for the tests about
    the probe itself."""
    monkeypatch.setattr(doctor, "_probe_llms", lambda url, timeout_s=1.5: ("down", "not running"))


def _move_home(scratch: Path, patch: pytest.MonkeyPatch) -> Path:
    """Point every road to a home folder under `scratch`, and give back the home it makes there.

    The home itself moves by the variables Python and the libraries find it with, `HOME` on
    POSIX and `USERPROFILE` on Windows, and what is kept under it moves along, the sim radio's
    air and a policy server's token among them. The XDG variables would lead back out of it, so
    they go.

    Memory, the registry and a robot's onboard folder have a variable each, which a person may
    have exported and a `.env` may set. They point beside the new home and not under it, so that
    nothing prints their paths as `~/...`, and whatever writes there makes the folder. LeRobot
    keeps an arm's calibration under the Hugging Face cache, where a person who has calibrated an
    arm has that arm's file, so every step of that search moves too. A test that means to walk
    one of these roads sets its own."""
    home = scratch / "home"
    home.mkdir()
    patch.setenv("HOME", str(home))
    patch.setenv("USERPROFILE", str(home))
    for name in support.XDG_FOLDERS:
        patch.delenv(name, raising=False)
    patch.setenv("ROBOGLOT_MEMORY_DIR", str(scratch / "roboglot-memory"))
    patch.setenv("ROBOGLOT_REGISTRY_DIR", str(scratch / "roboglot-registry"))
    patch.setenv("ROBOGLOT_ONBOARD_DIR", str(scratch / "roboglot-onboard"))
    cache = scratch / "hf-home"
    patch.setenv("HF_HOME", str(cache))
    patch.setenv("HF_LEROBOT_HOME", str(cache / "lerobot"))
    patch.setenv("HF_LEROBOT_CALIBRATION", str(cache / "lerobot" / "calibration"))
    return home


@pytest.fixture(scope="session", autouse=True)
def _home_for_the_session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """A home for what runs outside any one test: a fixture a whole module shares is made before
    the test's own home is, and a library it imports may read the home once and keep it."""
    with pytest.MonkeyPatch.context() as patch:
        _move_home(_scratch_dir(tmp_path_factory, "session"), patch)
        yield


@pytest.fixture(autouse=True)
def _home_in_tmp(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A home of each test's own, so that nothing the suite runs reads or writes the real
    `~/.roboglot`: not its memory, not the robots a person registered, not a robot's keys. A
    person who has any of those runs the same suite as CI. One for each test, because one test's
    memory must not reach the next, and not inside `tmp_path`, because tests count the run
    directories they make there. `tests/test_suite_home.py` walks every road. Its value is the
    home."""
    return _move_home(_scratch_dir(tmp_path_factory, "test"), monkeypatch)


@pytest.fixture(autouse=True)
def _no_hugging_face_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Hugging Face account's token pays for Inference Endpoints, and `roboglot policy endpoint`
    finds it where huggingface_hub does: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, then the file
    `HF_TOKEN_PATH` names, `$HF_HOME/token` by default. A developer who has logged in has all
    three within reach, and the CLI loads a `.env`, so a test that asked for an endpoint would
    ask with their token. Both variables are empty, which reads as unset to Roboglot and to
    huggingface_hub alike and survives `load_dotenv`, `HF_TOKEN_PATH` goes, and the default file
    is under the throwaway `HF_HOME` above. The tests that need a token set a stand-in's."""
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "")
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)


HUGGING_FACE_DOMAINS = ("huggingface.co", "huggingface.cloud", "pypi.org")
"""Whose hosts the guard below stops: Hugging Face's Hub, its Inference Endpoints and their API,
and PyPI, which `roboglot policy endpoint up` asks about a release. Each at the domain or any host
under it."""


class ReachedHuggingFace(OSError):
    """What the guard below raises in place of a lookup of one of those hosts. An OSError, as a
    machine offline would give, so the code that asked says what it says then, and it is the
    list the guard keeps that fails the test."""


def hugging_face_host(host: object) -> str | None:
    """`host`, in lower case and without a trailing dot, when it is one of
    `HUGGING_FACE_DOMAINS` or a host under one, and None otherwise. A rule of the guard's own,
    rather than the client's `is_endpoint_host`, which a test replaces to have a stand-in on
    127.0.0.1 taken for an endpoint: a guard that replacement could talk round would guard
    nothing."""
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str):
        return None
    name = host.lower().rstrip(".")
    if any(name == domain or name.endswith(f".{domain}") for domain in HUGGING_FACE_DOMAINS):
        return name
    return None


@pytest.fixture(autouse=True)
def _no_request_reaches_hugging_face(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[str]]:
    """No test may reach Hugging Face or PyPI, and a test that tries fails.

    `roboglot policy endpoint` would create an endpoint that bills by the hour, and every one of
    its tests runs against the stand-ins on 127.0.0.1 in `tests/fake_hugging_face.py`, with the
    module's addresses pointed there. A test that left one of them pointed at Hugging Face would
    otherwise reach it, with whatever token it found. So every lookup of a host of theirs goes
    through `socket.getaddrinfo`, which every connection this suite makes looks a host up with,
    `http.client`'s and the SDKs' alike, and is stopped there and written down. The list fails
    the test at teardown, since the code that met the stop may have said it was offline and gone
    on. The fixture's value is the list, for the test that proves the guard."""
    reached: list[str] = []
    real = socket.getaddrinfo

    def guarded(host: Any, *args: Any, **kwargs: Any) -> Any:
        if (name := hugging_face_host(host)) is not None:
            reached.append(name)
            raise ReachedHuggingFace(f"the test suite stopped a lookup of {name}")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", guarded)
    yield reached
    assert not reached, (
        f"this test looked up {', '.join(sorted(set(reached)))}, which belongs to Hugging Face "
        "or PyPI, and the guard stopped it. Point roboglot_lerobot.policy.endpoint's API, HUB and "
        "PYPI at the stand-ins in tests/fake_hugging_face.py"
    )


@pytest.fixture(autouse=True)
def _log_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """The log is on by default and goes to stderr, which CliRunner folds into `output`,
    so every CLI and acceptance test would carry pages of it in its failure message and its
    substring assertions would match by accident. Off for the suite; the tests that prove
    the default is on set `ROBOGLOT_LOG` to an empty string themselves (an empty value is
    on, and unlike `delenv` it also shields them from a developer's own `.env`)."""
    monkeypatch.setenv("ROBOGLOT_LOG", "0")


@pytest.fixture(autouse=True)
def _no_llm_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ROBOGLOT_LLM` pins the pilot, and `ROBOGLOT_DECISION_LLM` switches a decision LLM on for
    every run, and `ROBOGLOT_DECISION_FRAMES` shows it the camera. The CLI loads a developer's
    `.env` in its root callback, so one line in an untracked file could make half this suite
    assert against a pilot nobody chose, pay for a stepper nobody asked for, or refuse a run
    for frames nobody asked for. `ROBOGLOT_DECISION_KEY` would send a key where the suite
    asserts the word. Empty reads as unset everywhere any of them is consumed, and unlike
    `delenv` it survives `load_dotenv`, which does not overwrite a name already in the
    environment. The tests that exercise them set them themselves."""
    monkeypatch.setenv("ROBOGLOT_LLM", "")
    monkeypatch.setenv("ROBOGLOT_DECISION_LLM", "")
    monkeypatch.setenv("ROBOGLOT_DECISION_MODE", "")
    monkeypatch.setenv("ROBOGLOT_DECISION_URL", "")
    monkeypatch.setenv("ROBOGLOT_DECISION_KEY", "")
    monkeypatch.setenv("ROBOGLOT_DECISION_FRAMES", "")


@pytest.fixture(autouse=True)
def _no_price_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ROBOGLOT_PRICE` and `ROBOGLOT_DECISION_PRICE` cost a run money, and the CLI loads a
    developer's `.env` in its root callback, so one line in an untracked file could have half this
    suite asserting against a rate nobody chose. Empty reads as unset everywhere either is consumed,
    and unlike `delenv` it survives `load_dotenv`, which does not overwrite a name already in
    the environment. The tests that exercise them set them themselves."""
    monkeypatch.setenv("ROBOGLOT_PRICE", "")
    monkeypatch.setenv("ROBOGLOT_DECISION_PRICE", "")


@pytest.fixture(autouse=True)
def _no_extra_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ROBOGLOT_EXTRA_BODY` adds fields to every request an OpenAI-compatible provider sends, so
    one line in a developer's `.env` would reach every test in this suite that reads a request
    body, and the tests asserting a field is *absent* would fail on their machine and nowhere
    else. Empty reads as unset, and unlike `delenv` it survives `load_dotenv`. The tests that
    exercise the variable set it themselves."""
    monkeypatch.setenv("ROBOGLOT_EXTRA_BODY", "")


@pytest.fixture(autouse=True)
def _no_redirected_key_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer with `OPENAI_BASE_URL` in an untracked `.env` and a key in their shell would see
    the line this says in every CLI test's output, and nowhere else. Emptying the variables, as the
    fixtures here do for others, would hand a real SDK an empty address, so the line is silenced
    instead, and `tests/test_cli_redirected_keys.py` holds the real one, bound at its import."""
    monkeypatch.setattr("roboglot.cli._warn_redirected_keys", lambda: None)


@pytest.fixture(autouse=True)
def _no_host_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ROBOGLOT_HOST` moves every local preset's LLM server to another machine, and the CLI
    loads a developer's `.env` in its root callback, so one line in an untracked file would
    point this suite's local-provider tests at a Jetson on somebody's desk. Its token rides
    along for the same reason, and so does a policy server's. Empty reads as unset, and unlike
    `delenv` it survives `load_dotenv`. The tests that exercise them set them themselves."""
    monkeypatch.setenv("ROBOGLOT_HOST", "")
    monkeypatch.setenv("ROBOGLOT_HOST_TOKEN", "")
    monkeypatch.setenv("ROBOGLOT_POLICY_TOKEN", "")


@pytest.fixture(autouse=True)
def _no_openrouter_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--llm openrouter:` an id Roboglot does not carry reads OpenRouter's public LLM list, and
    keeps it for the life of the process. No test may reach the real one: CI has no business on
    the network, and a list that changes weekly would make an assertion true on one day only. So
    every test starts with an empty cache, and a fetch from openrouter.ai fails the test that
    made it. A list at any other address, a stand-in on 127.0.0.1, still goes through for real."""
    from roboglot.agent.providers import openrouter

    real = openrouter.fetch_llms

    def guarded(base_url: str, **kwargs: object) -> list[dict[str, object]]:
        if "openrouter.ai" in base_url:
            raise AssertionError(
                "a test reached for OpenRouter's real LLM list: hand it one with "
                "`listed=`, a monkeypatched `fetch_llms`, or a stand-in's base URL"
            )
        return real(base_url, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(openrouter, "_LISTINGS", {})
    monkeypatch.setattr(openrouter, "fetch_llms", guarded)


class ReachedOpenAI(AssertionError):
    """What the guard below raises in place of a request to OpenAI. The stepper takes it for a
    failed turn, and a pilot for a failed call, which is why it is not what fails the test."""


OPENAI_DOMAIN = "openai.com"
"""Whose requests the guard stops: OpenAI's, at this domain or any host under it."""

LIVE = ("live_decision", "live_llm")
"""The markers of the tests that mean to pay OpenAI for a real answer: the decision LLM's and
the pilot's. Every other test is held to the guard."""


def openai_address(url: object) -> str | None:
    """`url`, whole, when the host it names is OpenAI's, openai.com or any host under it, and
    None otherwise.

    The host is the HTTP client's own reading of it where `url` is one of that client's own
    (`httpx` and `httpx2` both keep it as `host`, in lower case), because that is the host the
    request is about to go to, and `urlsplit`'s reading otherwise. A trailing dot names the same
    machine in DNS, so it comes off.

    Wider than the hosts Roboglot sends a key to (`openai_headers.OPENAI_HOSTS`), on purpose, and
    a rule of the guard's own rather than `decisions_api.is_openai_host`: a test may replace
    that one to have a stand-in on 127.0.0.1 treated as OpenAI's and see what the key does there
    (`tests/test_decisions_api_wire.py` does), and a guard that replacement could talk round
    would guard nothing. The key is not all that is at stake either. A request Roboglot sends a
    host of OpenAI's it has no key for, at a `--decision-url` of `https://chatgpt.openai.com` or
    a region OpenAI never named, carries the word `local` rather than the key and the robot's
    state all the same, and that state is what must not reach OpenAI from a test."""
    host = getattr(url, "host", None)
    if not isinstance(host, str):
        try:
            host = urlsplit(str(url)).hostname
        except ValueError:
            host = None
    host = (host or "").lower().rstrip(".")
    if host == OPENAI_DOMAIN or host.endswith(f".{OPENAI_DOMAIN}"):
        return str(url)
    return None


def guard_openai_sdk(monkeypatch: pytest.MonkeyPatch, base: Any, reached: list[str]) -> None:
    """Stand in front of `base.BaseClient._build_request`, so a request any of the SDK's clients
    builds for an OpenAI host (`openai_address`) is written down in `reached` and stopped with
    `ReachedOpenAI` before it is sent.

    `base` is the SDK's `openai._base_client`, where the method is, in every release from 1.66.0
    to 3.22.1 that uv had cached, read 2026-10-11, with the same signature, and where it builds
    every request any client of the SDK sends, sync or async, the generic `post` and every
    resource method alike, the pilot's chat completions as much as the stepper's decisions. The
    request it hands back is about to go, with its address merged and final, so the guard reads
    the very address the request would have gone to, and nothing has been sent yet."""
    build = base.BaseClient._build_request

    def guarded(self: Any, options: Any, *args: Any, **kwargs: Any) -> Any:
        built = build(self, options, *args, **kwargs)
        if (address := openai_address(built.url)) is not None:
            reached.append(f"{built.method} {address}")
            raise ReachedOpenAI(f"stopped {built.method} {address} before it was sent")
        return built

    monkeypatch.setattr(base.BaseClient, "_build_request", guarded)


@functools.cache
def _openai_base() -> Any:
    """The SDK's `openai._base_client`, or None where the SDK is not installed, as in CI's
    test jobs, or will not import.

    Imported here rather than left for a test to import, because the guard stands on the class,
    and a module first imported in the middle of a test would bring a class nobody had guarded.
    A module already in `sys.modules` under that name is taken as it is, which is how a session
    of the suite's own that has put the fake there (`tests/fake_decisions_api.py`,
    `base_module`) sees the guard fire with no SDK installed. Asked once a session, because
    looking for a package that is not there walks every entry of the path, and the guard asks
    before every test."""
    base = sys.modules.get("openai._base_client")
    if base is None:
        try:
            if importlib.util.find_spec("openai") is None:
                return None
            base = importlib.import_module("openai._base_client")
        except Exception:
            # A package that is only half there may raise anything while it is imported, as
            # `openai_headers.sdk_parts` says, and one that cannot be imported cannot send.
            return None
    build = getattr(getattr(base, "BaseClient", None), "_build_request", None)
    return base if callable(build) else None


@pytest.fixture(autouse=True)
def _no_request_reaches_openai(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[str]]:
    """No test but a live one may send a request to OpenAI, and a test that tries fails.

    The danger is a developer's machine rather than CI. Somebody who pilots with OpenAI has the
    SDK installed and `OPENAI_API_KEY` in a `.env`, which the CLI loads, so a test that names
    `--decision-llm openai` at its default address, or `--llm openai` without a fake, would build
    the real client with the real key, pay for an answer about a mock arm and leave that arm's
    state in OpenAI's logs. So two things hold for every test without a `LIVE` marker.

    In this process, every request the SDK builds for an OpenAI host is stopped before it is
    sent (`guard_openai_sdk`), whichever client built it and whatever host under openai.com it
    names, and what it was going to is written down here. It used to stand in front of
    `DecisionsAPILLM._post` alone, which left the pilot, and any call to the SDK that did not go
    through the stepper's backend, free to reach OpenAI.

    And `OPENAI_API_KEY` is empty, so a process a test starts inherits an empty key, which
    `load_dotenv` does not replace, and has none to send: both the stepper's client and the
    pilot's refuse to build without one at OpenAI's own API. Neither reaches a process that the
    test starting it hands a key of its own. The one test here that does is the guard's own
    proof in `tests/test_decisions_api.py`, whose session loads this file as a plugin and sends
    nothing anywhere but to a fake.

    The list fails the test, at teardown, and the raise that stopped the request does not. A
    decision LLM's exception is a failed turn by design: the stepper catches everything one
    raises and records the turn as `gate: error`, which is the rule that keeps a failed turn from
    ending a run, and here it would have kept a test that reached for OpenAI passing.

    The fakes never build a request, so they answer in this process, and the stand-in on
    127.0.0.1 is the whole point of the wire tests. The fixture's value is the list, for the
    tests that prove the guard fires: those take back what it recorded, or their own teardown
    would fail."""
    reached: list[str] = []
    if not any(request.node.get_closest_marker(marker) for marker in LIVE):
        monkeypatch.setenv("OPENAI_API_KEY", "")
        if (base := _openai_base()) is not None:
            guard_openai_sdk(monkeypatch, base, reached)
    yield reached
    assert not reached, (
        f"this test tried to send a request through the real openai SDK to OpenAI "
        f"({'; '.join(reached)}), and the guard stopped it before it left. Point a decision LLM "
        "at the stand-in with --decision-url (tests/fake_openai_decisions.py), install the fake "
        "SDK (tests/fake_decisions_api.py) or hand the pilot a client of its own, or, for a test "
        "that means to pay for a real answer, mark it live_decision or live_llm"
    )


@pytest.fixture
def registry() -> VerbRegistry:
    return default_registry()


@pytest.fixture
def mock_transport() -> MockTransport:
    return MockTransport()


@pytest.fixture
def hostd() -> Iterator[FakeHostd]:
    """A board's daemon on loopback, for the files whose Roboglot asks one. The daemon's own two
    files have a `hostd` of theirs, which is the real script."""
    from tests.fake_jetson_hostd import FakeHostd

    with FakeHostd() as fake:
        yield fake


@pytest.fixture
def hello_glot() -> GlotFile:
    return load_glot(str(TASKS / "hello-world.glot"))


@pytest.fixture
def kick_duck() -> GlotFile:
    return load_glot(str(TASKS / "find-and-kick.glot"))


@pytest.fixture(autouse=True)
def _colour_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--no-color` works by setting NO_COLOR, because Typer builds a console of its own for
    every `--help` it renders and reads the variable when it does. Setting a variable is a
    side effect on the process, so the next test must not inherit it, and a developer's own
    FORCE_COLOR must not reach the suite either."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)


def help_text(argv: list[str]) -> str:
    """Help text with its styling taken off, flattened to one line of words.

    On GitHub Actions Typer forces coloured help: `typer.rich_utils` reads GITHUB_ACTIONS when
    it is imported, which is before any fixture can say otherwise. Rich then styles a name in
    pieces, so a phrase reaches a substring check as several spans with escape sequences
    between them, and an assertion about the words fails for a reason that has nothing to do
    with the words.

    The panel borders come off for the same reason: Rich draws each row of an options table
    inside a box, so a help sentence long enough to wrap picks up a border character in the
    middle of itself. Both spellings of the border, because Rich substitutes the ASCII box on
    a legacy Windows console and the test suite runs on three operating systems.

    It lives here rather than in one test module because it was duplicated into a second
    module without the stripping, and that reached main as a red CI on five runners.
    """
    from typer.testing import CliRunner

    from roboglot.cli import app

    return plain_text(CliRunner().invoke(app, argv, env={"COLUMNS": "200"}).output)


def plain_text(out: str) -> str:
    """The same, for output a caller already has: styling off, borders off, one line.

    Split out of `help_text` because an error panel needs exactly this treatment and
    nothing else about a `--help` invocation, and because the docstring above is the
    record of what copying these two regular expressions into a second module cost the
    last time somebody did it.
    """
    plain = re.sub(r"\x1b\[[0-9;]*m", "", out)
    rows = [re.sub(r"^[\u2502|]\s?|\s?[\u2502|]$", "", line) for line in plain.splitlines()]
    return " ".join(" ".join(rows).split())


REPO_RUNS = Path(__file__).resolve().parent.parent / "runs"
"""The `runs/` a person's own runs land in, which is not the suite's to write into."""


_RUNS_LISTED: dict[Path, tuple[int, frozenset[str]]] = {}
"""What `runs/` held when it was last listed, beside the time it had last changed by then."""


def _runs_in(folder: Path) -> frozenset[str]:
    """The names in `folder`, listed again only when its own time says an entry came or went: a
    `stat` and no more where nothing did, however many runs a person keeps there."""
    try:
        changed = folder.stat().st_mtime_ns
    except FileNotFoundError:
        return frozenset()
    listed = _RUNS_LISTED.get(folder)
    if listed is None or listed[0] != changed:
        listed = (changed, frozenset(p.name for p in folder.iterdir()))
        _RUNS_LISTED[folder] = listed
    return listed[1]


@pytest.fixture(autouse=True)
def _no_test_writes_into_the_checkout() -> Iterator[None]:
    """Fail the test that leaves a run directory in the checkout, and name it.

    `RunConfig.runs_dir` defaults to the relative string `runs`, so a config built without one
    resolves against the working directory, which under pytest is the repository. `AgentLoop`
    makes the directory in `__init__`, before the run does anything and whatever the run then
    does, so a test that only wanted to watch a config get refused still leaves one behind.

    They accumulated for weeks before anybody noticed, because each is a directory holding one
    line and nothing fails. What made them worth stopping is that they sit among a person's own
    runs, which is where `roboglot log` looks and where the evidence from a real robot lives.

    Only a directory with no `summary.json` is swept up, and the same rule is why: a run that
    finished wrote one, and the suite's leavings never get that far because the loop makes the
    directory before the run does anything. Somebody who starts a real run while the suite is
    going still fails a test here, which is noise, but their run is theirs and stays.
    """
    before = _runs_in(REPO_RUNS)
    yield
    leaked = sorted(_runs_in(REPO_RUNS) - before)
    swept = [n for n in leaked if not (REPO_RUNS / n / "summary.json").exists()]
    for name in swept:
        shutil.rmtree(REPO_RUNS / name, ignore_errors=True)
    assert not leaked, (
        f"this test wrote {leaked} into the checkout's runs/. Pass runs_dir=tmp_path to the "
        "RunConfig (or runs_dir= to the team runner): the default is relative and lands here."
    )
