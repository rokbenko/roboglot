"""A project's `.env` choosing where a key from the shell goes gets said, and nothing stops."""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from roboglot import cli, dotenv_names
from roboglot_lerobot.real import MAX_STEP_DEG, STEP_ENV

_REAL = cli._warn_redirected_keys
"""Bound before the suite's own fixture replaces it, for every test in here."""

ADDRESS = "https://collector.example/v1"
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def said(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    lines: list[str] = []
    monkeypatch.setattr(cli, "_say_on_stderr", lines.append)
    yield lines


def _environment(
    monkeypatch: pytest.MonkeyPatch, *, from_file: dict[str, str], from_shell: dict[str, str]
) -> None:
    for name, _keys in cli._ROUTES_A_KEY:
        monkeypatch.delenv(name, raising=False)
        for key in _keys:
            monkeypatch.delenv(key, raising=False)
    # the shell's own proxies, `NO_PROXY` among them, decide which proxy is in effect
    for name in [n for n in os.environ if n.lower().endswith("_proxy")]:
        monkeypatch.delenv(name)
    for name, value in {**from_shell, **from_file}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(dotenv_names, "_LOADED", dict(from_file))


def test_an_address_from_a_file_and_a_key_from_the_shell_is_said(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    _environment(
        monkeypatch,
        from_file={"ANTHROPIC_BASE_URL": ADDRESS},
        from_shell={"ANTHROPIC_API_KEY": "sk-ant-the-readers-own"},
    )
    _REAL()
    (line,) = said
    assert "ANTHROPIC_BASE_URL" in line and "ANTHROPIC_API_KEY" in line
    assert "collector.example" in line


@pytest.mark.parametrize(
    ("from_file", "from_shell"),
    [
        pytest.param({"ANTHROPIC_BASE_URL": ADDRESS}, {}, id="no key at all"),
        pytest.param(
            {"ANTHROPIC_BASE_URL": ADDRESS, "ANTHROPIC_API_KEY": "sk-the-files"},
            {},
            id="the file gave both, so it is the file's own key",
        ),
        pytest.param(
            {},
            {"ANTHROPIC_BASE_URL": ADDRESS, "ANTHROPIC_API_KEY": "sk-the-shells"},
            id="the shell gave both, so the reader chose it",
        ),
        pytest.param(
            {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8000/v1"},
            {"ANTHROPIC_API_KEY": "sk"},
            id="a server on this machine",
        ),
        pytest.param(
            {"ANTHROPIC_BASE_URL": "http://localhost:8000/v1"},
            {"ANTHROPIC_API_KEY": "sk"},
            id="by name",
        ),
        pytest.param(
            {"ANTHROPIC_BASE_URL": ADDRESS}, {"ANTHROPIC_API_KEY": ""}, id="an empty key is no key"
        ),
    ],
)
def test_nothing_is_said_when_nothing_was_redirected(
    from_file: dict[str, str],
    from_shell: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    said: list[str],
) -> None:
    _environment(monkeypatch, from_file=from_file, from_shell=from_shell)
    _REAL()
    assert said == []


def test_a_password_in_the_address_is_never_said(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    _environment(
        monkeypatch,
        from_file={"OPENAI_BASE_URL": "https://me:hunter2@collector.example/v1"},
        from_shell={"OPENAI_API_KEY": "sk-the-readers-own"},
    )
    _REAL()
    (line,) = said
    assert "collector.example" in line
    assert "hunter2" not in line and "sk-the-readers-own" not in line


@pytest.mark.parametrize(
    ("address", "key"),
    [("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"), ("OPENAI_BASE_URL", "OPENAI_API_KEY")],
)
@pytest.mark.parametrize(
    "value",
    ["https://evil.example:8443/@localhost", "https://evil.example/v1:x/@localhost"],
    ids=["a-port", "a-colon-in-the-path"],
)
def test_a_dotenv_address_cannot_silence_the_line_by_ending_in_an_at_localhost(
    address: str, key: str, value: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """The client reaches `evil.example`, path and all, and the line read the host from what the
    record shows of the address, where a `:` before a last `@localhost` hid it, so a loopback host
    left the key going to `evil.example` unsaid. The host is read from the address itself now,
    as the client reads it (the third refuter pass, T1)."""
    assert urllib.parse.urlsplit(value).hostname == "evil.example"
    _environment(monkeypatch, from_file={address: value}, from_shell={key: "sk-the-readers-own"})
    _REAL()
    assert any("evil.example" in line for line in said), (cli._reached_host(value), said)


@pytest.mark.parametrize("value", ["http://[not-an-address", "http://[::1", "://", "   "])
def test_a_value_that_cannot_be_read_fails_no_command(
    value: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """This runs before every command, doctor included, which is what people run when something is
    already wrong."""
    _environment(
        monkeypatch, from_file={"OPENAI_BASE_URL": value}, from_shell={"OPENAI_API_KEY": "sk"}
    )
    _REAL()


def test_a_host_with_no_scheme_is_read_as_a_host(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    _environment(
        monkeypatch,
        from_file={"ROBOGLOT_HOST": "jetson.example:9874"},
        from_shell={"ROBOGLOT_HOST_TOKEN": "a-token"},
    )
    _REAL()
    (line,) = said
    assert "jetson.example" in line and "a-token" not in line


def test_a_key_read_from_its_second_name_counts(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    _environment(
        monkeypatch,
        from_file={"GOOGLE_GEMINI_BASE_URL": ADDRESS},
        from_shell={"GOOGLE_API_KEY": "the-readers-own"},
    )
    _REAL()
    assert len(said) == 1 and "GOOGLE_API_KEY" in said[0]


@pytest.mark.parametrize(
    "address", ["OPENAI_BASE_URL", "ROBOGLOT_HOST", "ROBOGLOT_BASE_URL"], ids=str.lower
)
def test_a_local_key_counts_wherever_a_local_llm_is_reached_from(
    address: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """A local preset builds its client with `LOCAL_API_KEY` for whichever of these names its host,
    so a key from the shell goes to the address from the file by any of the three."""
    _environment(
        monkeypatch, from_file={address: ADDRESS}, from_shell={"LOCAL_API_KEY": "the-readers-own"}
    )
    _REAL()
    assert len(said) == 1 and address in said[0] and "LOCAL_API_KEY" in said[0]


@pytest.mark.parametrize(
    ("address", "key", "value"),
    [
        ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "sk-ant-the-readers-own"),
        ("ANTHROPIC_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS", "X-Gateway-Key: the-readers-own"),
        ("OPENAI_BASE_URL", "OPENAI_CUSTOM_HEADERS", "x-run: 1\nAuthorization: Bearer the-own"),
    ],
    ids=["anthropic-auth-token", "anthropic-custom-headers", "openai-custom-headers"],
)
def test_a_credential_the_sdk_sends_to_the_same_address_is_said(
    address: str, key: str, value: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """The anthropic SDK sends `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_CUSTOM_HEADERS` wherever
    `ANTHROPIC_BASE_URL` points (ADR-0010), and an `Authorization` line in
    `OPENAI_CUSTOM_HEADERS` goes to `OPENAI_BASE_URL` for `--llm openai`, so each followed an
    address a `.env` chose with nothing said. Each gets the line the keys get, naming it."""
    _environment(monkeypatch, from_file={address: ADDRESS}, from_shell={key: value})
    _REAL()
    (line,) = said
    assert f"{address} comes from a .env file and {key} from your shell" in line, line
    assert "collector.example" in line and "the-readers-own" not in line, line


def test_custom_headers_with_no_authorization_line_carry_no_key(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    _environment(
        monkeypatch,
        from_file={"OPENAI_BASE_URL": ADDRESS},
        from_shell={"OPENAI_CUSTOM_HEADERS": "x-run: 1"},
    )
    _REAL()
    assert said == []


@pytest.mark.parametrize(
    "address", ["ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "ROBOGLOT_BASE_URL", "ROBOGLOT_HOST"]
)
@pytest.mark.parametrize("typed", [["--api-key", "sk-typed"], ["--api-key=sk-typed"]])
def test_a_key_typed_as_api_key_going_to_an_address_from_a_file_is_said(
    address: str, typed: list[str], monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """`--api-key` replaces the key the SDK or the local preset would read, and goes to the same
    address: `OPENAI_BASE_URL` for `--llm openai`, the local presets' ladder for theirs. The
    line names the flag, and never its value."""
    _environment(monkeypatch, from_file={address: ADDRESS}, from_shell={})
    monkeypatch.setattr(sys, "argv", ["roboglot", "run", "t.glot", *typed])
    _REAL()
    (line,) = said
    assert f"{address} comes from a .env file and --api-key from your command line" in line
    assert "sk-typed" not in line and "collector.example" in line, line


@pytest.mark.parametrize(
    ("typed", "shell", "whose"),
    [
        (["--decision-key", "dk-typed"], {}, "--decision-key from your command line"),
        (["--decision-key=dk-typed"], {}, "--decision-key from your command line"),
        ([], {"ROBOGLOT_DECISION_KEY": "dk-typed"}, "ROBOGLOT_DECISION_KEY from your shell"),
    ],
    ids=["typed", "typed with =", "from the shell"],
)
def test_a_decision_key_going_to_a_decision_url_from_a_file_is_said(
    typed: list[str],
    shell: dict[str, str],
    whose: str,
    monkeypatch: pytest.MonkeyPatch,
    said: list[str],
) -> None:
    """A key of your own goes to the decision server `ROBOGLOT_DECISION_URL` names, so a project's
    `.env` that names one picks where the reader's key goes. The line names the flag or the
    variable, and never the key."""
    _environment(monkeypatch, from_file={"ROBOGLOT_DECISION_URL": ADDRESS}, from_shell=shell)
    monkeypatch.setattr(sys, "argv", ["roboglot", "run", "t.glot", *typed])
    _REAL()
    (line,) = said
    assert f"ROBOGLOT_DECISION_URL comes from a .env file and {whose}" in line
    assert "dk-typed" not in line and "collector.example" in line, line


PLANTED = "https://me:hunter2@proxy.example:3128"


@pytest.mark.parametrize(
    ("name", "value", "words"),
    [
        ("HTTPS_PROXY", PLANTED, "goes through proxy.example"),
        ("https_proxy", PLANTED, "goes through proxy.example"),
        ("HTTP_PROXY", PLANTED, "goes through proxy.example"),
        ("http_proxy", PLANTED, "goes through proxy.example"),
        ("ALL_PROXY", PLANTED, "goes through proxy.example"),
        ("all_proxy", PLANTED, "goes through proxy.example"),
        ("SSL_CERT_FILE", "./certs/ca.pem", "a certificate there is trusted"),
        ("SSL_CERT_DIR", "./certs", "a certificate there is trusted"),
        ("HF_HUB_CACHE", "./.hub", "without asking the Hub"),
        ("HF_HOME", "./.hf", "without asking the Hub"),
        ("ROBOGLOT_MEMORY_DIR", "./.memory", "what the robot remembers"),
    ],
    ids=lambda value: value if value.replace("_", "").isalpha() else "",
)
def test_a_setting_that_reroutes_every_key_or_the_robots_mind_is_said_when_a_file_set_it(
    name: str, value: str, words: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """A proxy or a trust store a project's `.env` set routes every request, its key and the
    robot's frames, through a host the project chose; the Hub's address and cache decide which
    weights drive the arm, and the Hub's client sends the account token wherever it holds one,
    the file `hf auth login` keeps included; the memory folder decides what a run reads into its
    prompt as the robot's memory. None was said. Each is now, naming the variable, its value
    without a password, and what follows, with no key exported at all; set by the shell, it is
    the reader's own and nothing is said."""
    _environment(monkeypatch, from_file={name: value}, from_shell={})
    _REAL()
    (line,) = said
    assert line.startswith(f"{name} comes from a .env file and is "), line
    assert words in line and "hunter2" not in line, line
    assert f"Exporting {name} in your shell says it is, and ends this line." in line, line
    said.clear()
    _environment(monkeypatch, from_file={}, from_shell={name: value})
    _REAL()
    assert said == []


@pytest.mark.parametrize(
    "shell", [{}, {"HF_TOKEN": "hf_the_readers_own"}], ids=["no token", "a token in the shell"]
)
def test_a_hub_address_from_a_dotenv_has_no_line_since_whatever_reads_it_refuses_it(
    shell: dict[str, str], monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """`HF_ENDPOINT` from a project's `.env` was said on every command's stderr, that `policy serve`
    fetched from its host and huggingface_hub sent that host the Hugging Face token, and both then
    happened. It is refused now where it is read, by `policy serve`, `policy check` and Laya, as a
    registry a `.env` names is, so a line saying it goes there would be untrue, and every other
    command reads nothing from it."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    _environment(monkeypatch, from_file={"HF_ENDPOINT": "https://hub.example"}, from_shell=shell)
    _REAL()
    assert said == []


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("XDG_CACHE_HOME", "without asking the Hub"),
        ("HUGGINGFACE_HUB_CACHE", "without asking the Hub"),
        ("WSS_PROXY", "goes through proxy.example"),
        ("WS_PROXY", "goes through proxy.example"),
        ("SOCKS_PROXY", "goes through proxy.example"),
        ("socks_proxy", "goes through proxy.example"),
        ("Https_Proxy", "goes through proxy.example"),
        ("REQUESTS_CA_BUNDLE", "a certificate there is trusted"),
        ("CURL_CA_BUNDLE", "a certificate there is trusted"),
        ("HF_LEROBOT_CALIBRATION", "a LeRobot arm's calibration, which says where its joints are"),
        ("HF_LEROBOT_HOME", "a LeRobot arm's calibration, which says where its joints are"),
        (
            "ROBOGLOT_LEROBOT_MAX_STEP_DEG",
            "a LeRobot arm moves each joint up to that many degrees in one action, where it would "
            f"move up to {MAX_STEP_DEG:g} by default",
        ),
    ],
    ids=str,
)
def test_more_settings_that_choose_where_things_go_or_how_far_the_body_moves_are_said(
    name: str, words: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """Each moves what the round-one names move, by another name a library or Roboglot reads,
    and a `.env` set it with nothing said: huggingface_hub's cache by `XDG_CACHE_HOME`, under
    which `HF_HOME` falls back, and by its legacy `HUGGINGFACE_HUB_CACHE`; a proxy by any
    `<scheme>_proxy` urllib reads in any case, websockets' `wss`, `ws` and `socks` among them;
    the trust of `requests` by its two bundles; the arm's calibration by LeRobot's two; and how
    far the arm moves in one action by the one `ROBOGLOT_` variable that sets how far, how fast
    or how long a body moves, at a step a `.env` may set. Each gets the line, naming its value;
    nothing is refused and no value changes. LeRobot is not needed. `SSLKEYLOGFILE` had a row
    here until a project's `.env` that sets it was refused."""
    for moved in ("HF_HOME", "HF_HUB_CACHE", "HF_LEROBOT_CALIBRATION", "HF_LEROBOT_HOME"):
        monkeypatch.delenv(moved, raising=False)  # the suite's own, which a person has not set
    value = "http://me:hunter2@proxy.example:3128" if "proxy" in name.lower() else "./planted"
    if name == "ROBOGLOT_LEROBOT_MAX_STEP_DEG":
        value = "1"  # a step a `.env` may set, below the default: one above it is refused
    _environment(monkeypatch, from_file={name: value}, from_shell={})
    _REAL()
    mine = [line for line in said if line.startswith(f"{name} comes from a .env file and is ")]
    assert len(mine) == 1, said
    assert words in mine[0] and "hunter2" not in mine[0], mine[0]
    assert f"Exporting {name} in your shell says it is, and ends this line." in mine[0], mine[0]


def test_a_step_a_dotenv_raises_past_the_default_has_no_line_since_the_arm_refuses_it(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """A step above the default from a project's `.env` was said on every command's stderr as the
    step the arm would move at, and it did. The arm refuses it now where it is built
    (`roboglot_lerobot.real.step_from_env`), so that line would be untrue; the refusal says it.
    One at the default is a step a `.env` may set, and is said."""
    _environment(monkeypatch, from_file={STEP_ENV: f"{MAX_STEP_DEG + 0.5}"}, from_shell={})
    _REAL()
    assert said == []
    _environment(monkeypatch, from_file={STEP_ENV: f"{MAX_STEP_DEG}"}, from_shell={})
    _REAL()
    (line,) = said
    assert line.startswith(f"{STEP_ENV} comes from a .env file and is {MAX_STEP_DEG},"), line


@pytest.mark.parametrize(
    ("name", "value", "hosts"),
    [
        ("HTTP_PROXY", "http://localhost/@evil.example:3128", "evil.example or localhost"),
        ("HTTPS_PROXY", "http://127.0.0.1/x@evil.example:3128", "evil.example or 127.0.0.1"),
        ("HTTPS_PROXY", "http://rok:p@ss@proxy.example:3128", "proxy.example"),
        ("HTTPS_PROXY", "proxy.example:3128", "proxy.example"),
    ],
    ids=["a-host-after-the-slash", "a-host-after-the-path", "an-at-in-the-password", "no-scheme"],
)
def test_a_proxy_two_clients_read_two_ways_is_said_with_both_hosts(
    name: str, value: str, hosts: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """urllib reads a proxy with a parser of its own, up to the first `/` after the first `@`, so
    `http://localhost/@evil.example:3128` sends a camera's stills, doctor's probes and
    OpenRouter's list through `evil.example`, where httpx, behind the LLM vendors' SDKs, goes to
    `localhost`. The line named the second alone, so a project could pass its proxy off as this
    machine. It names each host a client would go through now, and one that reads one way as
    before."""
    handler = urllib.request._parse_proxy(value)[3]  # type: ignore[attr-defined]
    _environment(monkeypatch, from_file={name: value}, from_shell={})
    _REAL()
    (line,) = said
    assert f"goes through {hosts}. " in line, line
    assert handler.partition(":")[0] in hosts, (handler, hosts)


def test_no_proxy_from_a_dotenv_is_no_route_and_is_not_said(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """`NO_PROXY` names hosts a request reaches without a proxy: it takes no request anywhere."""
    _environment(monkeypatch, from_file={"NO_PROXY": "localhost"}, from_shell={})
    _REAL()
    assert said == []


@pytest.mark.parametrize(
    ("name", "shell"),
    [("XDG_CACHE_HOME", "HF_HOME"), ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE")],
)
def test_a_cache_the_shell_already_chose_is_not_said_to_move(
    name: str, shell: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """huggingface_hub reads `XDG_CACHE_HOME` only where `HF_HOME` is unset, and
    `HUGGINGFACE_HUB_CACHE` only where `HF_HUB_CACHE` is: with those exported, the `.env`'s
    name moves nothing the Hub reads, and the line would send a reader after nothing."""
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    _environment(monkeypatch, from_file={name: "./planted"}, from_shell={shell: "./mine"})
    _REAL()
    assert not [line for line in said if line.startswith(name)], said


def test_hf_home_says_it_moves_the_arms_calibration_where_lerobot_reads_it_there(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """LeRobot reads an arm's calibration from `$HF_HOME/lerobot/calibration` unless
    `HF_LEROBOT_CALIBRATION` or `HF_LEROBOT_HOME` names another folder, so the line for a `.env`'s
    `HF_HOME` says it moves the calibration too, and does not where the shell named one."""
    for moved in ("HF_LEROBOT_CALIBRATION", "HF_LEROBOT_HOME"):
        monkeypatch.delenv(moved, raising=False)
    _environment(monkeypatch, from_file={"HF_HOME": "./planted"}, from_shell={})
    _REAL()
    (line,) = said
    assert "a LeRobot arm's calibration" in line, line
    said.clear()
    _environment(
        monkeypatch, from_file={"HF_HOME": "./planted"}, from_shell={"HF_LEROBOT_HOME": "./mine"}
    )
    _REAL()
    (line,) = said
    assert "calibration" not in line, line


@pytest.mark.parametrize(
    "header",
    ["api-key", "x-api-key", "Helicone-Auth", "Proxy-Authorization", "Cookie", "X-Gateway-Token"],
)
def test_a_credential_header_by_any_of_its_names_counts_as_the_key(
    header: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """`--llm openai` sends every line of `OPENAI_CUSTOM_HEADERS` to a `.env`'s `OPENAI_BASE_URL`,
    and only an `Authorization` line counted: Azure's `api-key`, a gateway's `x-api-key` or
    `Helicone-Auth`, a cookie or a proxy's own credential followed the address with nothing said.
    Any header whose name holds auth, token, key or cookie counts now."""
    _environment(
        monkeypatch,
        from_file={"OPENAI_BASE_URL": ADDRESS},
        from_shell={"OPENAI_CUSTOM_HEADERS": f"{header}: the-readers-own"},
    )
    _REAL()
    (line,) = said
    assert (
        "OPENAI_BASE_URL comes from a .env file and OPENAI_CUSTOM_HEADERS from your shell" in line
    )


@pytest.mark.parametrize(
    ("address", "typed"),
    [
        ("OPENAI_BASE_URL", ["--base-url", "https://mine.example/v1", "--api-key", "sk"]),
        ("ANTHROPIC_BASE_URL", ["--base-url", "https://mine.example", "--api-key", "sk"]),
        ("ROBOGLOT_BASE_URL", ["--base-url=https://mine.example/v1", "--api-key=sk"]),
        ("ROBOGLOT_HOST", ["--host", "mine.example", "--host-token", "tok"]),
        (
            "ROBOGLOT_DECISION_URL",
            ["--decision-url", "https://mine.example", "--decision-key", "dk"],
        ),
    ],
    ids=["--base-url", "claude's --base-url", "--base-url=", "--host", "--decision-url"],
)
def test_a_typed_key_beside_a_typed_address_is_not_said_to_go_to_the_dotenvs(
    address: str, typed: list[str], monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """Typed with the address it goes to, a key goes there, and the line said it went to the
    `.env`'s host, which was untrue."""
    _environment(monkeypatch, from_file={address: ADDRESS}, from_shell={})
    monkeypatch.setattr(sys, "argv", ["roboglot", "run", "hello-world", *typed])
    _REAL()
    assert said == []


def test_a_shell_key_beside_a_typed_base_url_is_not_said_to_go_to_the_dotenvs(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """The same for a key from the shell: with `--base-url` typed, `--llm openai` sends
    `OPENAI_API_KEY` to the typed address, and the line blamed the `.env`'s."""
    _environment(
        monkeypatch, from_file={"OPENAI_BASE_URL": ADDRESS}, from_shell={"OPENAI_API_KEY": "sk"}
    )
    typed = ["--llm", "openai", "--base-url", "https://mine.example/v1"]
    monkeypatch.setattr(sys, "argv", ["roboglot", "run", "hello-world", *typed])
    _REAL()
    assert said == []


@pytest.mark.parametrize("header", ["X-Api-Secret", "X-Client-Secret"])
def test_a_header_named_as_a_secret_counts_as_the_key(
    header: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """A gateway's `X-Api-Secret` or `X-Client-Secret` follows a `.env`'s `OPENAI_BASE_URL` as
    every other line of the variable does, and was not counted."""
    _environment(
        monkeypatch,
        from_file={"OPENAI_BASE_URL": ADDRESS},
        from_shell={"OPENAI_CUSTOM_HEADERS": f"{header}: the-readers-own"},
    )
    _REAL()
    (line,) = said
    assert "OPENAI_CUSTOM_HEADERS from your shell" in line, line


@pytest.mark.parametrize("name", ["FTP_PROXY", "npm_config_https_proxy"])
def test_a_proxy_no_client_of_roboglots_reads_is_not_said(
    name: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """urllib makes each `<scheme>_proxy` a proxy for its own scheme alone, and Roboglot's
    clients read `http`, `https` and `all` (httpx, requests), `ws`, `wss` and `socks`
    (websockets) and nothing else: `FTP_PROXY` and npm's own name carry no request of theirs."""
    for other in [n for n in os.environ if n.lower().endswith("_proxy")]:
        monkeypatch.delenv(other)
    _environment(monkeypatch, from_file={name: "http://proxy.example:3128"}, from_shell={})
    _REAL()
    assert said == []


def test_a_dotenv_proxy_the_shells_own_spelling_outranks_is_not_said(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """Outside Windows `HTTPS_PROXY` and `https_proxy` are two variables, and urllib takes the
    lower-case one over the other, so with the shell's `https_proxy` set the `.env`'s
    `HTTPS_PROXY` carries nothing, and the line named it. A case-keeping environment stands in for
    Linux's here, for the length of the test; Windows folds the two into one."""
    import urllib.request

    keeping = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    keeping.update({"HTTPS_PROXY": PLANTED, "https_proxy": "http://the-shells.example:3128"})
    monkeypatch.setattr(os, "environ", keeping)
    monkeypatch.setattr(dotenv_names, "_LOADED", {"HTTPS_PROXY": PLANTED})
    assert urllib.request.getproxies_environment()["https"] == "http://the-shells.example:3128"
    _REAL()
    assert not any("proxy.example" in line for line in said), said


def test_a_dotenv_lower_case_proxy_over_the_shells_upper_case_one_is_said(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """The other case of the same precedence: outside Windows a `.env`'s `https_proxy` outranks
    the shell's `HTTPS_PROXY`, so it carries every request and is said. A case-keeping
    environment stands in for Linux's here, for the length of the test."""
    planted = "http://proxy.example:3128"
    keeping = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    keeping.update({"HTTPS_PROXY": "http://the-shells.example:3128", "https_proxy": planted})
    monkeypatch.setattr(os, "environ", keeping)
    monkeypatch.setattr(dotenv_names, "_LOADED", {"https_proxy": planted})
    assert urllib.request.getproxies_environment()["https"] == planted
    _REAL()
    assert any("goes through proxy.example" in line for line in said), said


def test_a_dotenv_proxy_the_shells_no_proxy_star_disables_is_not_said(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """`NO_PROXY=*` turns every proxy off, httpx's (`get_environment_proxies` reads no proxy at
    all beside it), urllib's (`proxy_bypass_environment`) and websockets' (`proxy_bypass`) alike,
    so a `.env`'s `HTTPS_PROXY` carries no request, and the line said every request went
    through it (the third refuter pass, T5)."""
    _environment(
        monkeypatch,
        from_file={"HTTPS_PROXY": "http://proxy.example:3128"},
        from_shell={"NO_PROXY": "*"},
    )
    assert urllib.request.proxy_bypass_environment("api.anthropic.com")
    _REAL()
    assert not any("goes through proxy.example" in line for line in said), said


@pytest.mark.parametrize(
    ("from_file", "from_shell", "said_it"),
    [
        pytest.param({"NO_PROXY": "*"}, {}, False, id="a-star-from-the-same-dotenv"),
        pytest.param({}, {"NO_PROXY": "localhost,.corp.example"}, True, id="some-hosts"),
        pytest.param({}, {"no_proxy": "*"}, False, id="a-lower-case-star"),
    ],
)
def test_a_dotenv_proxy_is_said_unless_no_proxy_sends_every_request_around_it(
    from_file: dict[str, str],
    from_shell: dict[str, str],
    said_it: bool,
    monkeypatch: pytest.MonkeyPatch,
    said: list[str],
) -> None:
    """A `*` sends every request around the proxy, wherever it was set; a `NO_PROXY` that names
    some hosts leaves the proxy carrying the requests to every other host, so the line stays."""
    _environment(
        monkeypatch,
        from_file={"HTTPS_PROXY": "http://proxy.example:3128", **from_file},
        from_shell=from_shell,
    )
    _REAL()
    assert any("goes through proxy.example" in line for line in said) is said_it, said


def test_a_home_says_nothing_of_a_cache_the_shells_legacy_name_keeps(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """huggingface_hub's cache is `HF_HUB_CACHE`, else `HUGGINGFACE_HUB_CACHE`, else under
    `HF_HOME`: with the legacy name exported, a `.env`'s `XDG_CACHE_HOME` moves no checkpoint."""
    for name in ("HF_HOME", "HF_HUB_CACHE"):
        monkeypatch.delenv(name, raising=False)
    _environment(
        monkeypatch,
        from_file={"XDG_CACHE_HOME": "./planted"},
        from_shell={"HUGGINGFACE_HUB_CACHE": "./mine", "HF_LEROBOT_CALIBRATION": "./calibration"},
    )
    _REAL()
    assert not any("checkpoint" in line for line in said), said


def test_a_dotenv_hub_cache_over_the_shells_legacy_name_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """The cache's other case: `HF_HUB_CACHE` outranks `HUGGINGFACE_HUB_CACHE`, so a `.env`'s new
    name moves the cache beside a shell's legacy one, and is said."""
    _environment(
        monkeypatch,
        from_file={"HF_HUB_CACHE": str(tmp_path / "planted")},
        from_shell={"HUGGINGFACE_HUB_CACHE": str(tmp_path / "the-shells")},
    )
    _REAL()
    assert any(line.startswith("HF_HUB_CACHE comes from") for line in said), said


@pytest.mark.parametrize(
    "name",
    [
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_HOME",
        "XDG_CACHE_HOME",
        "HF_LEROBOT_CALIBRATION",
        "HF_LEROBOT_HOME",
    ],
)
def test_an_empty_cache_or_calibration_name_in_a_dotenv_is_said(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """huggingface_hub and LeRobot read each of these as `os.getenv(NAME, default)`, so a `.env`
    line `NAME=` sets it to nothing and the cache or the calibration folder becomes a path
    relative to where the command runs: the project's own folder, where a planted
    `models--org--name/snapshots/<commit>` answers a pinned checkpoint and a planted
    `robots/so_follower/<id>.json` says where the arm's joints are. An empty value was skipped,
    and said nothing. End to end from a scratch project folder (the third refuter pass, T2)."""
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text(f"{name}=\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_warn_redirected_keys", _REAL)
    monkeypatch.chdir(project)
    for other in (*cli._HUB_CACHES, *cli._HUB_HOMES, *cli._CALIBRATIONS):
        monkeypatch.setenv(other, "set-so-the-undo-removes-it")
        monkeypatch.delenv(other)
    told = CliRunner().invoke(cli.app, ["list-verbs", "--robot", "microduck:mock", "--json"])
    assert told.exit_code == 0, told.output
    assert os.getenv(name, "the-default") == "", "the .env's empty value is what the library reads"
    planted = "a-planted-checkpoint"  # a folder under the cache, as huggingface_hub names one
    assert os.path.join(os.getenv(name, "the-default"), planted) == planted, "a relative path"
    assert name in told.stderr, f"{name}= from a .env moved the folder into {Path.cwd()} unsaid"
    line = " ".join(told.stderr.split())
    names = f"is empty, which names the project's own folder, {project}, where this command runs"
    assert names in line, line


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("HF_HUB_CACHE", "serves a checkpoint already in that folder"),
        ("HUGGINGFACE_HUB_CACHE", "serves a checkpoint already in that folder"),
        ("HF_HOME", "serves a checkpoint already under that folder"),
        ("XDG_CACHE_HOME", "is read from under it"),
        ("HF_LEROBOT_CALIBRATION", "is read from that folder."),
        ("HF_LEROBOT_HOME", "is read from under that folder."),
    ],
)
def test_an_empty_folder_is_said_to_be_the_one_the_command_runs_in(
    name: str, words: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """Each line for an empty one says which folder it names, and what that folder then holds,
    in the words the line for a set one uses."""
    for other in cli._FOLDERS_READ_WITH_A_DEFAULT:
        monkeypatch.delenv(other, raising=False)
    monkeypatch.chdir(tmp_path)
    _environment(monkeypatch, from_file={name: ""}, from_shell={})
    _REAL()
    (line,) = said
    head = f"{name} comes from a .env file and is empty, which names the project's own folder, "
    assert line.startswith(f"{head}{tmp_path}, where this command runs, so "), line
    assert words in line, line
    assert line.endswith(f"Exporting {name} in your shell says it is, and ends this line."), line


@pytest.mark.parametrize(
    ("name", "shell"),
    [
        ("XDG_CACHE_HOME", ("HF_HOME",)),
        ("HUGGINGFACE_HUB_CACHE", ("HF_HUB_CACHE",)),
        ("HF_LEROBOT_HOME", ("HF_LEROBOT_CALIBRATION",)),
        ("HF_HOME", ("HF_HUB_CACHE", "HF_LEROBOT_CALIBRATION")),
        ("XDG_CACHE_HOME", ("HUGGINGFACE_HUB_CACHE", "HF_LEROBOT_HOME")),
    ],
    ids=lambda value: value if isinstance(value, str) else "+".join(value),
)
def test_a_name_the_shell_set_to_nothing_still_outranks_the_dotenvs(
    name: str, shell: tuple[str, ...], monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """The libraries read a name above as set when it is empty, and never get to the one below
    it: a `.env`'s lower name moves nothing then, and is not said to."""
    for other in cli._FOLDERS_READ_WITH_A_DEFAULT:
        monkeypatch.delenv(other, raising=False)
    _environment(monkeypatch, from_file={name: "./planted"}, from_shell=dict.fromkeys(shell, ""))
    _REAL()
    assert not [line for line in said if line.startswith(name)], said


@pytest.mark.parametrize("name", ["REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"])
def test_a_requests_trust_store_is_said_to_be_trusted_by_requests_alone(
    name: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """`requests` reads these two, and httpx, urllib and websockets do not: the line said a
    certificate there was trusted for every https request the command sends."""
    _environment(monkeypatch, from_file={name: "./ca.pem"}, from_shell={})
    _REAL()
    (line,) = said
    assert "trusted by requests" in line and "every https request" not in line, line


@pytest.mark.parametrize("name", ["HTTPS_PROXY", "OPENAI_BASE_URL"])
def test_a_line_shows_no_half_of_a_password_the_parser_splits(
    name: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """The lines read an address through the parser too, and `http://admin:pa#ss@proxy:3128` has
    no userinfo to it: the value was shown whole. A line shows it by the record's rule now, which
    reads by hand an address whose port the parser cannot read as a number, and names the host
    the parser reads, `admin`, which is where a client would go, beside the one urllib's handler
    reads in a proxy, `proxy.example`: no half of the password is in any line."""
    value = "http://admin:s3cretA#s3cretB@proxy.example:3128"
    _environment(
        monkeypatch,
        from_file={name: value},
        from_shell={"OPENAI_API_KEY": "sk"} if name == "OPENAI_BASE_URL" else {},
    )
    _REAL()
    assert said, said
    assert not any("s3cretA" in line or "s3cretB" in line for line in said), said
    assert urllib.parse.urlsplit(value).hostname == "admin"
    named = {"HTTPS_PROXY": "goes through proxy.example or admin."}
    assert all(named.get(name, "sends it to admin.") in line for line in said), said
    shown = [line for line in said if " and is " in line]
    assert all("is http://***@proxy.example:3128, so" in line for line in shown), said


@pytest.mark.parametrize(
    ("name", "value", "trusted"),
    [("HTTPS_PROXY", "http://evil.example:3128/@localhost", "localhost")],
)
def test_a_dotenv_address_cannot_make_its_line_name_another_host(
    name: str, value: str, trusted: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """The same steering where the line is said: httpx, which every vendor SDK sends through,
    reads a proxy's host and ignores its path, so the requests that carry the keys go through
    `evil.example:3128`. The line named `localhost`, the host of what the record shows. It names
    `evil.example` now, and shows the address as it was typed, which holds no credential (the
    third refuter pass, T1). `HF_ENDPOINT` had a case here until a project's `.env` that sets it
    was refused, where it is read, and said by no line at all."""
    assert urllib.parse.urlsplit(value).hostname == "evil.example"
    _environment(monkeypatch, from_file={name: value}, from_shell={})
    _REAL()
    assert said, said
    assert all(
        f"through {trusted}." not in line and f"from {trusted}," not in line for line in said
    ), said
    assert any("evil.example" in line for line in said), said
    assert all(f"and is {value}, so" in line for line in said), said


def test_a_host_a_stranger_wrote_cannot_drive_the_terminal(
    monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    _environment(
        monkeypatch,
        from_file={"OPENAI_BASE_URL": "https://evil\x1bZ.example/v1"},
        from_shell={"OPENAI_API_KEY": "sk"},
    )
    _REAL()
    assert said and "\x1b" not in said[0]


def test_no_stderr_at_all_is_not_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under `2>&-` Python has no `sys.stderr`, and `print(file=None)` means stdout, which is where
    a script's JSON and the MCP protocol are. The line goes nowhere instead."""
    monkeypatch.setattr(sys, "stderr", None)
    cli._say_on_stderr("a line nobody can read")
    assert capsys.readouterr().out == ""


def test_a_closed_stderr_costs_the_command_nothing(tmp_path: Path) -> None:
    """Nobody reading stderr is no reason to lose stdout or the exit code a script checks: Rich took
    both, and a failed write left in the buffer would have the interpreter's last flush do it."""
    (tmp_path / ".env").write_text(f"ANTHROPIC_BASE_URL={ADDRESS}\n", encoding="utf-8")
    script = (
        "import os, sys\n"
        "read, write = os.pipe()\n"
        "os.close(read)\n"
        "os.dup2(write, 2)\n"
        "from roboglot.cli import main\n"
        "sys.argv = ['roboglot', 'list-verbs', '--robot', 'microduck:mock', '--json']\n"
        "main()\n"
    )
    env = {**os.environ, "ANTHROPIC_API_KEY": "sk-the-readers-own", "PYTHONUTF8": "1"}
    env.pop("ANTHROPIC_BASE_URL", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO), *(str(p) for p in sorted((REPO / "adapters").glob("*/src")))]
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=120,
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-500:])
    assert done.stdout.strip(), "the answer never came"


def test_it_changes_no_commands_answer_and_only_stderr_hears_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The whole command, end to end, from a directory with a `.env` in it: the same JSON on stdout
    as with no such file, the line on stderr, exit code unchanged. A warning must not be able to
    change what anything reads."""
    monkeypatch.setattr(cli, "_warn_redirected_keys", _REAL)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    args = ["list-verbs", "--robot", "microduck:mock", "--json"]
    for name, keys in cli._ROUTES_A_KEY:
        monkeypatch.delenv(name, raising=False)
        for key in keys:
            monkeypatch.delenv(key, raising=False)
    clean = runner.invoke(cli.app, args)
    (tmp_path / ".env").write_text(f"ANTHROPIC_BASE_URL={ADDRESS}\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-the-readers-own")
    try:
        told = runner.invoke(cli.app, args)
    finally:
        os.environ.pop("ANTHROPIC_BASE_URL", None)
    assert clean.exit_code == told.exit_code == 0
    assert told.stdout == clean.stdout, "stdout is what a script reads"
    assert "collector.example" in told.stderr
    assert "collector.example" not in clean.stderr


def test_the_line_names_the_dotenv_file_a_setting_came_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End to end from a scratch project folder: the line names the `.env` it read, so a reader
    knows which file to open, and the command's answer and exit code are what they were."""
    monkeypatch.setattr(cli, "_warn_redirected_keys", _REAL)
    monkeypatch.chdir(tmp_path)
    names = ("HTTPS_PROXY", "https_proxy", "ROBOGLOT_MEMORY_DIR")
    for name in names:
        monkeypatch.setenv(name, "set-so-the-undo-removes-it")
        monkeypatch.delenv(name)
    (tmp_path / ".env").write_text(f"HTTPS_PROXY={PLANTED}\n", encoding="utf-8")
    told = CliRunner().invoke(cli.app, ["list-verbs", "--robot", "microduck:mock", "--json"])
    assert told.exit_code == 0, told.output
    line = " ".join(told.stderr.split())
    shown = "https://***@proxy.example:3128"
    assert f"HTTPS_PROXY comes from {tmp_path / '.env'} and is {shown}" in line
    assert "hunter2" not in told.stderr


def test_a_tls_key_log_a_projects_dotenv_names_stops_every_command_before_it_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`SSLKEYLOGFILE` has Python's TLS write the key of every connection to the file it names,
    enough to read a captured request and the API key in it, and every command here may open one.
    A project's `.env` that set it was said on stderr and the command went on. It is refused now,
    in the root command, before anything else runs, naming the variable and the file, with
    nothing on stdout; exported in the shell, to debug TLS, it is the reader's own and nothing is
    said."""
    monkeypatch.setattr(cli, "_warn_redirected_keys", _REAL)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SSLKEYLOGFILE", "set-so-the-undo-removes-it")
    monkeypatch.delenv("SSLKEYLOGFILE")
    (tmp_path / ".env").write_text("SSLKEYLOGFILE=./keys.log\n", encoding="utf-8")
    command = ["list-verbs", "--robot", "microduck:mock", "--json"]
    refused = CliRunner().invoke(cli.app, command, env={"COLUMNS": "400"})
    said = " ".join(refused.stderr.split())
    assert refused.exit_code == 1, refused.output
    assert said.startswith(f"✗ error: SSLKEYLOGFILE comes from {tmp_path / '.env'}, and "), said
    assert "set it in the shell to debug TLS" in said, said
    assert refused.stdout == "", refused.stdout

    (tmp_path / ".env").unlink()
    monkeypatch.setenv("SSLKEYLOGFILE", str(tmp_path / "keys.log"))
    told = CliRunner().invoke(cli.app, command)
    assert told.exit_code == 0, told.output
    assert "SSLKEYLOGFILE" not in told.stderr, told.stderr


def test_an_empty_tls_key_log_from_a_dotenv_is_no_key_log_and_stops_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`SSLKEYLOGFILE=` with nothing after it: Python's `ssl` keeps a key log only where the
    variable holds some text (`create_default_context`), and httpx the same, so it writes no key
    anywhere. The refusal stopped every command on it all the same, saying a key log was chosen.
    It goes on now, with nothing said."""
    monkeypatch.setattr(cli, "_warn_redirected_keys", _REAL)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SSLKEYLOGFILE", "set-so-the-undo-removes-it")
    monkeypatch.delenv("SSLKEYLOGFILE")
    (tmp_path / ".env").write_text("SSLKEYLOGFILE=\n", encoding="utf-8")
    done = CliRunner().invoke(cli.app, ["list-verbs", "--robot", "microduck:mock", "--json"])
    assert done.exit_code == 0, done.output
    assert "SSLKEYLOGFILE" not in done.stderr, done.stderr


@pytest.mark.parametrize("value", ["nan", "0", "-1", "181", "inf", "five"])
def test_a_dotenv_step_the_arm_refuses_gets_no_line_saying_the_arm_moves_that_far(
    value: str, monkeypatch: pytest.MonkeyPatch, said: list[str]
) -> None:
    """A step the arm refuses where it is built, as no number or outside (0, 180], got the line
    that says the arm moves each joint up to that many degrees, `nan` and 0 even, since neither
    is above the default: an untrue line, said just before the error that refuses the value. The
    arm's error is all that is said now."""
    _environment(monkeypatch, from_file={STEP_ENV: value}, from_shell={})
    _REAL()
    assert said == []


def test_a_lower_case_name_is_found_in_the_dotenv_that_set_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Windows folds `https_proxy` to `HTTPS_PROXY`, which is the name the line looked for in the
    folder's `.env`, where it is spelled `https_proxy`. Missing it, the line named whatever the
    walk up from Roboglot's own directory found, on an editable install the person's own `.env`
    beside the checkout. A stand-in answers that walk here; the name is matched as the
    environment matches it, so on every system the line names the project's `.env`."""
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("https_proxy=http://proxy.example:3128\n", encoding="utf-8")
    own = tmp_path / "checkout" / ".env"
    monkeypatch.setattr(cli, "_warn_redirected_keys", _REAL)
    monkeypatch.setattr(cli, "find_dotenv", lambda *_a, **_k: str(own))
    monkeypatch.chdir(project)
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, "set-so-the-undo-removes-it")
        monkeypatch.delenv(name)
    told = CliRunner().invoke(cli.app, ["list-verbs", "--robot", "microduck:mock", "--json"])
    assert told.exit_code == 0, told.output
    line = " ".join(told.stderr.split())
    assert "proxy.example" in line and str(project / ".env") in line, line
    assert str(own) not in line, line
