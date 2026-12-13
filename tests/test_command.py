"""The line the record keeps: `roboglot` in front, the secrets gone, everything else verbatim."""

from __future__ import annotations

import json
import shlex
import sys
from typing import Any
from urllib.parse import urlsplit

import pytest

from roboglot.command import (
    HIDDEN,
    SECRET_FLAGS,
    URL_FLAGS,
    command_line,
    command_text,
    redacted_argv,
    redacted_body,
    redacted_url,
)


@pytest.mark.parametrize("flag", SECRET_FLAGS)
def test_both_shell_spellings_of_a_secret_are_hidden(flag: str) -> None:
    """Parametrised over the real tuple, so a third secret flag cannot be added untested."""
    assert redacted_argv([flag, "sk-live-1234"]) == [flag, HIDDEN]
    assert redacted_argv([f"{flag}=sk-live-1234"]) == [f"{flag}={HIDDEN}"]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        # A whole line, with the flag still readable next to the hidden value.
        (
            [
                "run",
                "tasks/fetch.glot",
                "--api-key",
                "sk-live-1234",
                "--llm",
                "anthropic:claude-opus-5",
            ],
            ["run", "tasks/fetch.glot", "--api-key", HIDDEN, "--llm", "anthropic:claude-opus-5"],
        ),
        # Both flags on one line, one spelling each.
        (
            ["run", "--api-key", "sk-live-1234", "--token=ghp-5678"],
            ["run", "--api-key", HIDDEN, f"--token={HIDDEN}"],
        ),
        # A value that merely looks like a flag is a value, and is hidden like one.
        (["--api-key", "--llm"], ["--api-key", HIDDEN]),
        # An unrelated argument that carries an `=` is not a secret and is not touched.
        (["--goal=go=home", "--budget=12"], ["--goal=go=home", "--budget=12"]),
        # Nothing to hide leaves the line exactly as it was.
        (["run", "tasks/fetch.glot", "--yes"], ["run", "tasks/fetch.glot", "--yes"]),
        ([], []),
    ],
)
def test_what_the_record_shows_of_each_argument(argv: list[str], expected: list[str]) -> None:
    assert redacted_argv(argv) == expected


def test_a_secret_flag_with_nothing_after_it_stays_as_it_was_typed() -> None:
    """There is no secret to hide, and the record should show the mistake as it was made."""
    argv = ["run", "tasks/fetch.glot", "--api-key"]
    assert redacted_argv(argv) == argv
    assert HIDDEN not in redacted_argv(argv)
    assert argv[-1] == "--api-key"  # and the caller's own list is not rewritten under it


def test_a_secret_is_hidden_by_the_flag_it_followed_and_not_by_how_it_looks() -> None:
    """A task can legitimately mention something key-shaped, and a guess at value shapes
    would either eat it or miss the next key format a vendor invents."""
    argv = ["run", "--goal", "post sk-live-1234 to the board", "--task-name", "ghp-5678"]
    assert redacted_argv(argv) == argv


@pytest.mark.parametrize(
    "argv0",
    [
        "/home/rok/.local/bin/roboglot",
        r"C:\Users\rok\AppData\Local\roboglot\Scripts\roboglot.exe",
        "/home/rok/roboglot/.venv/lib/python3.11/site-packages/roboglot/__main__.py",
    ],
)
def test_the_line_starts_with_roboglot_whatever_argv0_was(
    monkeypatch: pytest.MonkeyPatch, argv0: str
) -> None:
    monkeypatch.setattr(sys, "argv", [argv0, "run", "tasks/fetch.glot", "--api-key", "sk-live"])
    assert command_line() == ["roboglot", "run", "tasks/fetch.glot", "--api-key", HIDDEN]


def test_an_explicit_argv_is_never_the_process_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    """The team members and the tests hand their own list in, and an empty one is a list
    and not a request to go and read `sys.argv`."""
    monkeypatch.setattr(sys, "argv", ["roboglot", "run", "--api-key", "sk-live-1234"])
    assert command_line(["record", "--robot", "microduck"]) == [
        "roboglot",
        "record",
        "--robot",
        "microduck",
    ]
    assert command_line([]) == ["roboglot"]


def test_the_text_quotes_an_argument_that_would_otherwise_come_apart() -> None:
    assert command_text(["run", "--goal", "pick up the ball"]) == (
        "roboglot run --goal 'pick up the ball'"
    )
    assert command_text(["--api-key", "sk-live-1234"]) == "roboglot --api-key '***'"


def test_the_quoting_is_posix_on_every_platform() -> None:
    """`shlex.join` and not a Windows spelling, so the same run reads the same whether the
    directory is copied off the bench laptop or off a Linux box."""
    argv = ["run", "tasks/fetch.glot", "--goal", "pick up the ball"]
    assert command_text(argv) == shlex.join(["roboglot", *argv])
    assert "'pick up the ball'" in command_text(argv)


def test_a_secret_flag_standing_where_a_value_belongs_is_read_as_a_flag() -> None:
    """`--api-key --token sk-live-...` is somebody who lost their place while typing.

    The shell's own reading of it hands `--api-key` the literal text `--token` and leaves the
    real key as a stray argument, and that reading writes a live key into the record in the
    clear. A flag name is never worth hiding and a key always is, so the tie goes to hiding.
    """
    assert redacted_argv(["--api-key", "--token", "sk-live-1234"]) == [
        "--api-key",
        "--token",
        HIDDEN,
    ]
    assert "sk-live-1234" not in redacted_argv(["--token", "--api-key", "sk-live-1234"])


def test_a_secret_flag_given_nothing_after_the_sign_is_left_as_it_was() -> None:
    """The same rule the trailing bare `--api-key` follows, and for the same reason: writing
    `***` where nothing was typed puts a secret in the record that never existed."""
    assert redacted_argv(["--api-key="]) == ["--api-key="]
    assert redacted_argv(["run", "--token=", "--goal", "wave"]) == [
        "run",
        "--token=",
        "--goal",
        "wave",
    ]


def test_the_policy_servers_url_and_token_are_redacted_like_the_rest() -> None:
    """The policy server's two flags, which reach a server whose answers move the arm: its
    token is hidden whole, and a password typed into its URL is taken out."""
    assert "--policy-token" in SECRET_FLAGS and "--policy-url" in URL_FLAGS
    line = redacted_argv(
        [
            "policy",
            "check",
            "--policy-url",
            "https://rok:hunter2@gpu.example.com:9875",
            "--policy-token=0123abcd",
        ]
    )
    assert line == [
        "policy",
        "check",
        "--policy-url",
        f"https://{HIDDEN}@gpu.example.com:9875",
        f"--policy-token={HIDDEN}",
    ]


@pytest.mark.parametrize("flag", URL_FLAGS)
def test_both_shell_spellings_of_a_url_flag_lose_the_password(flag: str) -> None:
    """Parametrised over the real tuple, so a fourth URL flag cannot be added untested."""
    typed = "https://rok:hunter2@gateway.example.com:8443/v1/chat"
    clean = f"https://{HIDDEN}@gateway.example.com:8443/v1/chat"
    assert redacted_argv([flag, typed]) == [flag, clean]
    assert redacted_argv([f"{flag}={typed}"]) == [f"{flag}={clean}"]


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        # An LLM proxy, which is what `--base-url` is pointed at.
        (
            "https://rok:hunter2@gateway.example.com:8443/v1",
            f"https://{HIDDEN}@gateway.example.com:8443/v1",
        ),
        # A rosbridge, which is what `--address` is pointed at.
        ("ws://rok:hunter2@rosbridge.local:9090", f"ws://{HIDDEN}@rosbridge.local:9090"),
        # An IP camera's snapshot, which is what `--camera-url` is pointed at.
        (
            "http://admin:letmein@camera.local/snapshot.jpg",
            f"http://{HIDDEN}@camera.local/snapshot.jpg",
        ),
    ],
)
def test_a_url_keeps_the_half_a_reader_needs_and_loses_the_half_that_rotates(
    typed: str, expected: str
) -> None:
    """Somebody reading a failed run has to see which gateway it was pointed at. The userinfo
    goes whole, the user name with the password, since a token is often typed as the user name."""
    cleaned = redacted_url(typed)
    assert cleaned == expected
    assert "hunter2" not in cleaned
    assert "letmein" not in cleaned
    assert urlsplit(cleaned).scheme == urlsplit(typed).scheme
    assert urlsplit(cleaned).port == urlsplit(typed).port
    assert urlsplit(cleaned).path == urlsplit(typed).path
    assert urlsplit(cleaned).hostname == urlsplit(typed).hostname
    assert urlsplit(cleaned).username == HIDDEN


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        (
            "https://gw.example.com/v1?api_key=sk-live-1234&model=qwen3",
            f"https://gw.example.com/v1?api_key={HIDDEN}&model=qwen3",
        ),
        # The same name as a vendor spells it, because a query string is nobody's to style.
        (
            "https://gw.example.com/v1?API_KEY=sk-live-1234&model=qwen3",
            f"https://gw.example.com/v1?API_KEY={HIDDEN}&model=qwen3",
        ),
        (
            "https://gw.example.com/v1?Api-Key=sk-live-1234&model=qwen3",
            f"https://gw.example.com/v1?Api-Key={HIDDEN}&model=qwen3",
        ),
        # The secret in the middle, so the parameters on both sides of it are watched.
        (
            "https://gw.example.com/v1?model=qwen3&Token=sk-live-1234&stream=true",
            f"https://gw.example.com/v1?model=qwen3&Token={HIDDEN}&stream=true",
        ),
    ],
)
def test_only_the_credential_named_query_parameter_is_replaced(typed: str, expected: str) -> None:
    """`?api_key=` is the other place vendors put a key, and they disagree about its spelling,
    so the name is matched without its case and the parameter next to it is left alone."""
    cleaned = redacted_url(typed)
    assert cleaned == expected
    assert "sk-live-1234" not in cleaned
    assert "model=qwen3" in cleaned


def test_a_url_with_no_credential_in_it_comes_back_byte_identical() -> None:
    """The record is read to find out which gateway a run failed against, and a URL that
    comes back re-spelled is one a reader cannot paste back into curl."""
    typed = "https://gateway.example.com:8443/v1/chat/completions?model=qwen3&stream=true"
    assert redacted_url(typed) == typed


@pytest.mark.parametrize(
    "typed",
    [
        "not a url at all",
        "localhost:8000",
        "/home/rok/tasks/fetch.glot",
        "gateway.example.com/v1",
        "",
    ],
)
def test_a_value_that_is_not_a_url_is_returned_as_it_was_typed(typed: str) -> None:
    """A mangled value in the record sends a reader after the wrong bug, so a value that
    does not look like a URL is written down rather than guessed at."""
    assert redacted_url(typed) == typed


def test_a_url_that_does_not_parse_is_returned_as_it_was_typed() -> None:
    """An unclosed IPv6 bracket is the parser's own error and not Roboglot's to raise. The
    run is already over by the time the record is written and a typo in a flag is not worth
    a traceback on top of it."""
    typed = "http://[::1"
    with pytest.raises(ValueError, match="IPv6"):
        urlsplit(typed)
    assert redacted_url(typed) == typed


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("rok:s3cret-typed@gateway.example/api/v1", f"{HIDDEN}@gateway.example/api/v1"),
        ("rok:s3cret-typed@duck.local:9871", f"{HIDDEN}@duck.local:9871"),
        ("tcp://rok:s3cret-typed@[duck.local:9870", f"tcp://{HIDDEN}@[duck.local:9870"),
        ("http://rok:s3cret-typed@[::1", f"http://{HIDDEN}@[::1"),
        ("gateway.example/v1?token=s3cret-typed&x=1", f"gateway.example/v1?token={HIDDEN}&x=1"),
    ],
    ids=["no-scheme", "no-scheme-with-a-port", "a-stray-bracket", "an-unclosed-ipv6", "a-query"],
)
def test_an_address_redaction_cannot_read_loses_its_credentials_all_the_same(
    typed: str, expected: str
) -> None:
    """A URL flag typed without its scheme reads as the scheme `rok` and no host, and one stray
    `[` makes the parser raise, and either way the address was written into the record as typed,
    password and all. What comes before the last `@` of its authority goes, as does a
    credential-named query value, and the rest is carried across as it was typed."""
    assert redacted_url(typed) == expected


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("http://admin:pa#ss@cam.local/snapshot.jpg", f"http://{HIDDEN}@cam.local/snapshot.jpg"),
        ("http://admin:pa?ss@cam.local/snapshot.jpg", f"http://{HIDDEN}@cam.local/snapshot.jpg"),
        ("https://rok:p/ss@gw.example/v1", f"https://{HIDDEN}@gw.example/v1"),
        ("admin:pa#ss@cam.local/snapshot.jpg", f"{HIDDEN}@cam.local/snapshot.jpg"),
        ("//rok:pw@gw.example/v1", f"//{HIDDEN}@gw.example/v1"),
        ("http:/rok:pw@gw.example/v1", f"http:/{HIDDEN}@gw.example/v1"),
        ("http://rok:pw@gw.example:abc/v1", f"http://{HIDDEN}@gw.example:abc/v1"),
        ("https://rok:pw%40corp@gw.example/v1", f"https://{HIDDEN}@gw.example/v1"),
        ("HTTP://rok:pw@GW.example/v1", f"HTTP://{HIDDEN}@GW.example/v1"),
        ("https://rok:pw@gw.example/v1 ", f"https://{HIDDEN}@gw.example/v1 "),
        (" https://rok:pw@gw.example/v1", f" https://{HIDDEN}@gw.example/v1"),
        ("https://sk-live-abc@gw.example/v1", f"https://{HIDDEN}@gw.example/v1"),
        ("rok@gw.example", f"{HIDDEN}@gw.example"),
        ("ws://duck.local:9090/?token=abc&x=1", f"ws://duck.local:9090/?token={HIDDEN}&x=1"),
    ],
)
def test_the_userinfo_is_found_where_a_person_typed_it_not_where_the_parser_ends_it(
    typed: str, expected: str
) -> None:
    """A password holding an unencoded `#`, `?` or `/`, as an IP camera's often does, is no
    userinfo to the parser: `http://admin:pa#ss@cam/...` reads as the host `admin`, the port `pa`
    and the fragment `ss@cam/...`, so nothing was taken out and the record held the password
    whole. So were `//user:pw@host` and the one-slash typo `http:/user:pw@host`. An address the
    clients read goes with the userinfo they read in it, whole; one they cannot read, whose
    parse raises, finds no host or finds a port that is not a number, is read as it was typed:
    from where the authority starts to the last `@` with a `:` before it, or one before the
    authority's first `/`, `?` or `#`, everything is `***`."""
    assert redacted_url(typed) == expected


@pytest.mark.parametrize(
    "typed",
    [
        "HTTP://Gw.Example/v1",
        "http://gw.example/v1?",
        "http://gw.example/v1#",
        " http://gw.example/v1",
        "http://gw.example/a b",
        "http://gw.example/v1?q=a%20b&r=%26",
        "http://[::1]:8000/v1",
        "localhost:8000",
        "COM3",
        "/dev/ttyACM0",
        "unix:///run/robotd.sock",
        "opencv://0?width=640",
        "hf:arm-policy",
        "tcp://duck.local:9870",
        "http://gw.example/@team/v1",
        "gw.example/@team/v1",
        "http://h\tost/v1",
        "https://gw.example/v1#access_token=abc",
        "https://gw.example/v1;token=abc",
        "https://gw.example/v1?api_token=abc",
    ],
)
def test_an_address_with_no_credential_in_it_comes_back_byte_for_byte(typed: str) -> None:
    """The parser rebuilt every address it read: an upper-case scheme came back lower, an empty
    `?` or `#` was dropped, a leading space or a tab inside went. No rebuilding now: an address
    with no `@` where a userinfo stands, and no credential-named query value, is the record's as
    it was typed, an `@` in a path among them."""
    assert redacted_url(typed) == typed


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        (
            "http://admin:P@ssw0rd#1@cam.local/snapshot.jpg",
            f"http://{HIDDEN}@cam.local/snapshot.jpg",
        ),
        (
            "http://admin:P@ssw0rd/1@cam.local/snapshot.jpg",
            f"http://{HIDDEN}@cam.local/snapshot.jpg",
        ),
        (
            "http://admin:P@ssw0rd?1@cam.local/snapshot.jpg",
            f"http://{HIDDEN}@cam.local/snapshot.jpg",
        ),
        ("https://rok:pw@gw.example/teams/@ops/v1", f"https://{HIDDEN}@ops/v1"),
    ],
    ids=["hash", "slash", "question-mark", "an-at-sign-in-the-path"],
)
def test_a_password_with_an_at_sign_before_its_hash_is_hidden_whole(
    typed: str, expected: str
) -> None:
    """`P@ssw0rd#1` holds an `@` and then a `#`, so the clients read a userinfo in it and can use
    it: the password `P`, the host `ssw0rd` and the fragment `1@cam.local/...`. Only `admin:P`
    was taken out, and the rest of the password was in the record, doctor and every refusal.
    Where an address has a userinfo and another `@` after it, everything up to the last one goes,
    which hides the host too of an address with a userinfo and an `@` in its path."""
    assert redacted_url(typed) == expected


def test_a_port_before_an_at_sign_in_the_path_keeps_the_host() -> None:
    """A port and then an `@` in the path read as a userinfo by hand, and the host went with it:
    the record named `ops` for an address the client sends to `gw.example`. The clients read this
    address, and find no userinfo in it, so it is the record's as it was typed."""
    typed = "http://gw.example:8080/teams/@ops/v1"
    assert redacted_url(typed) == typed


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("https://gw.example/v1?since=12:00&mention=@ops", "gw.example"),
        ("http://[fe80::2]/@ops/snapshot.jpg", "[fe80::2]"),
        ("https://gw.example/teams/a:b/@ops/v1", "gw.example"),
    ],
    ids=["a-colon-in-the-query", "an-ipv6-host", "a-colon-in-the-path"],
)
def test_a_clean_address_keeps_its_host(value: str, kept: str) -> None:
    """A colon anywhere before an `@` read as a userinfo by hand, a time in a query, an IPv6 host
    or a colon in a path among them, and the record named the host after the `@` (the third
    refuter pass, T3). Each is read as the clients read it now, and comes back as typed."""
    assert kept in redacted_url(value), redacted_url(value)
    assert redacted_url(value) == value


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("\thttps://rok:pw@gw.example/a:b/v1", f"\thttps://{HIDDEN}@gw.example/a:b/v1"),
        ("ht\ttps://us\ter:p\nw@gw.example/v1", f"ht\ttps://{HIDDEN}@gw.example/v1"),
        ("https://gw.example/v1?to\tken=abc&x=1", f"https://gw.example/v1?to\tken={HIDDEN}&x=1"),
    ],
    ids=["a-tab-before-the-scheme", "tabs-and-a-line-break-inside", "a-tab-in-a-query-name"],
)
def test_what_the_parser_strips_before_it_reads_hides_nothing_it_reads(
    typed: str, expected: str
) -> None:
    """The parser strips the start of an address and takes every tab and line break out before it
    reads one, so the userinfo and the query names it reads are found through what it kept: the
    password it reads goes whole, and the rest stays as typed."""
    assert redacted_url(typed) == expected


def test_an_address_the_parser_reads_another_way_is_read_by_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where the parser's netloc is not in the text where this reading looks for it, as a parser
    that took out more than a tab or a line break would leave it, the address is read by hand,
    which hides at least the userinfo the parser reads."""
    from roboglot import command

    monkeypatch.setattr(command, "_REMOVED", "")
    assert redacted_url("ht\ttps://rok:pw@gw.example/v1") == f"{HIDDEN}@gw.example/v1"


@pytest.mark.parametrize(
    "typed",
    [
        "http://admin:s3cretA#s3cretB@cam.local/snapshot.jpg",
        "http://admin:s3cretA?s3cretB@cam.local/snapshot.jpg",
        "https://rok:s3cretA/s3cretB@gateway.example/v1",
        "admin:s3cretA#s3cretB@cam.local/snapshot.jpg",
        "//rok:s3cretAs3cretB@gateway.example/v1",
        "http:/rok:s3cretAs3cretB@gateway.example/v1",
    ],
    ids=["hash", "question-mark", "slash", "hash-no-scheme", "no-scheme-two-slashes", "one-slash"],
)
@pytest.mark.parametrize("spelling", ["separate", "equals"])
def test_a_password_the_parser_splits_never_reaches_the_record(typed: str, spelling: str) -> None:
    """The same through the function every record is written from (`command_line`)."""
    argv = (
        ["run", "hello-world", "--camera-url", typed]
        if spelling == "separate"
        else ["run", "hello-world", f"--camera-url={typed}"]
    )
    written = command_text(argv)
    assert "s3cretA" not in written and "s3cretB" not in written, written


@pytest.mark.parametrize(
    ("flag", "typed"),
    [
        ("--base-url", "rok:s3cret-typed@gateway.example/api/v1"),
        ("--address", "rok:s3cret-typed@duck.local:9871"),
        ("--decision-url", "rok:s3cret-typed@stepper.example:8000/v1"),
    ],
)
@pytest.mark.parametrize("spelling", ["separate", "equals"])
def test_a_password_in_a_url_flag_with_no_scheme_never_reaches_the_record(
    flag: str, typed: str, spelling: str
) -> None:
    """The same mistake through the function every record is written from (`command_line`):
    `run_start.command`, `summary.json`, the first line of `terminal.txt` and a team's summary."""
    argv = ["run", "hello-world", flag, typed] if spelling == "separate" else [f"{flag}={typed}"]
    assert "s3cret-typed" not in " ".join(command_line(argv)), command_line(argv)
    assert "s3cret-typed" not in command_text(argv)


@pytest.mark.parametrize(
    "typed",
    ["https://sk-live-the-token@gw.example/v1", "https://sk-live-the-token:@gw.example/v1"],
    ids=["a-user-name", "a-user-name-and-no-password"],
)
def test_an_address_is_written_down_with_no_userinfo_at_all(typed: str) -> None:
    """A token is often the user name, as in `https://<token>@gw/v1`, and the user name was kept
    as the half a reader needed. The whole userinfo goes now: the scheme, the host, the port and
    the path are what tells a reader which gateway it was."""
    assert redacted_url(typed) == f"https://{HIDDEN}@gw.example/v1"


@pytest.mark.parametrize("flag", ["--goal", "--task-name", "--llm"])
def test_a_url_on_a_flag_that_is_not_a_url_flag_is_not_touched(flag: str) -> None:
    """Redaction goes by the flag a value followed and never by how the value looks. A task
    can legitimately name a URL, and a guess at value shapes would eat it."""
    typed = "https://rok:hunter2@gateway.example.com:8443/v1"
    assert redacted_argv([flag, typed]) == [flag, typed]
    assert redacted_argv([f"{flag}={typed}"]) == [f"{flag}={typed}"]


def test_a_password_in_a_url_never_reaches_the_line_the_record_keeps() -> None:
    """The whole point of the module, through the function the record actually calls."""
    line = command_text(["run", "--base-url", "https://rok:hunter2@gw.example.com/v1", "--yes"])
    assert "hunter2" not in line
    assert f"https://{HIDDEN}@gw.example.com/v1" in line
    assert command_line(["--camera-url=http://admin:letmein@camera.local/snapshot.jpg"]) == [
        "roboglot",
        f"--camera-url=http://{HIDDEN}@camera.local/snapshot.jpg",
    ]


def test_a_credential_named_key_is_replaced_wherever_it_sits_in_the_body() -> None:
    """A vendor's nesting is nobody's to predict, so the body is walked to the bottom. The
    `authorization` header is the canonical field somebody puts in `--extra-body`, and no
    argv redaction reaches it when it arrives through `ROBOGLOT_EXTRA_BODY`."""
    body = {
        "authorization": "Bearer sk-live-1234",
        "headers": {"Authorization": "Bearer sk-live-5678", "x-run": "fetch"},
        "messages": [{"api_key": "sk-live-9012", "role": "system"}, {"role": "user"}],
        "temperature": 0.2,
    }
    assert redacted_body(body) == {
        "authorization": HIDDEN,
        "headers": {"Authorization": HIDDEN, "x-run": "fetch"},
        "messages": [{"api_key": HIDDEN, "role": "system"}, {"role": "user"}],
        "temperature": 0.2,
    }


EXTRA_BODY_SECRET = "sk-live-in-the-body"
EXTRA_BODY_TYPED = (
    '{"authorization": "Bearer ' + EXTRA_BODY_SECRET + '", "provider": {"sort": "price"}}'
)


def test_the_extra_body_on_the_command_line_hides_the_keys_its_record_hides() -> None:
    """`--extra-body` is a JSON object a vendor asked for, and `run_start` already writes the
    parsed object with its credential-named keys as `***`. The command line beside it was
    written as typed, so the same record showed the key hidden in one field and in full in the
    next. Both spellings a shell allows, since a separate value and an `=` take different
    branches; the masked keys are exactly `redacted_body`'s, and the rest of the object stays."""
    hidden = json.dumps(redacted_body(json.loads(EXTRA_BODY_TYPED)))
    assert redacted_argv(["--extra-body", EXTRA_BODY_TYPED]) == ["--extra-body", hidden]
    assert redacted_argv([f"--extra-body={EXTRA_BODY_TYPED}"]) == [f"--extra-body={hidden}"]
    for argv in (
        ["run", "t.glot", "--extra-body", EXTRA_BODY_TYPED],
        [f"--extra-body={EXTRA_BODY_TYPED}"],
    ):
        line = command_text(argv)
        assert EXTRA_BODY_SECRET not in line and '"provider": {"sort": "price"}' in line, line


@pytest.mark.parametrize(
    "typed",
    [
        '{"authorization": "Bearer sk-live-in-the-body"',
        "authorization=sk-live-in-the-body",
        "{'a': 1}",
        '"Bearer sk-live-in-the-body"',
    ],
    ids=["cut-short", "not-json-at-all", "python-quotes", "a-bare-string"],
)
def test_an_extra_body_that_does_not_parse_is_hidden_whole(typed: str) -> None:
    """A value that is not JSON cannot be searched for a credential-named key, and a body cut
    short by a shell or a `.env` is exactly what a pasted header looks like. Hiding it whole is
    the only reading that writes no key into the record. A bare JSON string is no body either,
    and it is the shape a key pasted into the wrong flag takes."""
    assert redacted_argv(["--extra-body", typed]) == ["--extra-body", HIDDEN]
    assert redacted_argv([f"--extra-body={typed}"]) == [f"--extra-body={HIDDEN}"]


@pytest.mark.parametrize(
    "typed",
    ['{"chat_template_kwargs":{"enable_thinking":false}}', "{}", "", "  "],
    ids=["no-credential", "empty-object", "empty", "blank"],
)
def test_an_extra_body_with_no_credential_in_it_stays_as_it_was_typed(typed: str) -> None:
    """Only a value that showed a secret changes: a body with no credential-named key comes
    back byte for byte, spacing and all, and an empty one is the mistake as it was made."""
    assert redacted_argv(["--extra-body", typed]) == ["--extra-body", typed]
    assert redacted_argv([f"--extra-body={typed}"]) == [f"--extra-body={typed}"]


def test_a_secret_flag_standing_where_the_extra_body_belongs_is_read_as_a_flag() -> None:
    """The same tie as for the other flags: `--extra-body --api-key sk-...` is somebody who lost
    their place, and the key is hidden as the key it is."""
    assert redacted_argv(["--extra-body", "--api-key", "sk-live-1234"]) == [
        "--extra-body",
        "--api-key",
        HIDDEN,
    ]


def test_the_extra_body_the_published_qwen3_runs_use_survives_untouched() -> None:
    """The documented reason the flag exists. A redaction that ate it would make the flag
    useless and the record a lie about what was sent."""
    body: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
    cleaned = redacted_body(body)
    assert cleaned == {"chat_template_kwargs": {"enable_thinking": False}}
    assert HIDDEN not in str(cleaned)
    assert body == {"chat_template_kwargs": {"enable_thinking": False}}  # and the caller's
    assert cleaned is not body  # own object is not rewritten under it


@pytest.mark.parametrize("body", [None, "a string", ["one", "two"], [1, 2, 3], 12, True])
def test_a_body_that_is_not_an_object_comes_back_as_it_was(body: Any) -> None:
    """`--extra-body` is whatever JSON a vendor asked for, and the record is written after a
    run has already failed. Nothing here is worth raising over."""
    assert redacted_body(body) == body


def test_no_flag_that_could_carry_a_credential_is_missing_from_the_two_lists() -> None:
    """The lists are by hand, and a flag added to the CLI without being added to one of them
    puts a password in the record with nothing going red.

    Matched on the flag's own name, which is the same judgement somebody adding one would
    make: anything spelled like a key or a token is a secret, and anything spelled like a URL
    or an address can carry one in its userinfo. A new flag that trips this and genuinely
    holds no credential goes in the exemption below with a reason, which is the point:
    somebody has to look at it once.

    Through `typer.main.get_command` rather than `app.registered_commands`, because Typer
    builds the Click parameters when it builds the command and the registered list has none:
    a guard written against it passes because it inspects nothing.
    """
    import typer.main

    from roboglot.cli import app

    exempt = {
        "--registry-dir",  # a directory, and any secret in it is a secret on disk already
        "--memory-dir",  # the same
        # a machine, never a URL: `parse_host` refuses a value with an `@` in it, without
        # quoting it, before any record exists, so no credential it could carry gets that far
        "--host",
        # `roboglot policy serve`'s: it names the file the token is in and never holds the value,
        # which is the reason the flag exists rather than a `--token` on that command
        "--token-file",
        # `roboglot policy serve`'s too: it names the variable the token is in and never holds the
        # value, and a value that is not a variable's name is refused without being quoted
        "--token-env",
        # `roboglot policy endpoint up`'s: it names the variable a Hub token for a gated checkpoint
        # is in and never holds the value, which goes into the endpoint's secrets and nowhere
        # a record or a terminal could show it
        "--hub-token-from",
        # `roboglot ui`'s: a switch that makes the page a new token and carries none itself
        "--new-token",
        # `roboglot robot add` and `edit`'s, beside `--token-env`: it names the variable the
        # board's token is in and never holds the value, and a value that is not a variable's
        # name is refused without being quoted
        "--host-token-env",
        # `roboglot onboard`'s: the path of an owner key file from the owner's first robot, sealed
        # with their passphrase, and never a key itself; the passphrase is asked for, or read from
        # the file `--passphrase-file` names, and is on no command line
        "--owner-key",
    }
    secret_words = ("key", "token", "secret", "password", "passwd", "credential")
    url_words = ("url", "address", "endpoint", "host", "broker")

    seen: set[str] = set()

    def walk(command: Any) -> None:
        for param in getattr(command, "params", None) or []:
            for name in getattr(param, "opts", None) or []:
                if name.startswith("--"):
                    seen.add(name)
        for sub in (getattr(command, "commands", None) or {}).values():
            walk(sub)

    walk(typer.main.get_command(app))
    assert len(seen) > 40, f"the walk found only {len(seen)} flags, so it is not walking the CLI"

    missed: list[tuple[str, str]] = []
    for name in sorted(seen - exempt):
        bare = name.lstrip("-").replace("-", "")
        if name in SECRET_FLAGS:
            # hidden whole, which covers anything a URL shape could carry too: `--host-token`
            # is spelled like both and needs only the stronger of the two
            continue
        if any(w in bare for w in secret_words):
            missed.append((name, "SECRET_FLAGS"))
        elif any(w in bare for w in url_words) and name not in URL_FLAGS:
            missed.append((name, "URL_FLAGS"))
    assert not missed, f"flags shaped like a credential and redacted nowhere: {missed}"


def test_the_record_leaves_out_the_page_front_and_keeps_every_other_word() -> None:
    """`--front jsonl` is how the page starts a run, and a terminal given it answers in JSON
    lines, so the command a record names, the one to type for the same run, leaves it out."""
    from roboglot.command import without_front

    assert command_line(["run", "hello-world", "--front", "jsonl", "--robot", "x"]) == [
        "roboglot",
        "run",
        "hello-world",
        "--robot",
        "x",
    ]
    assert command_line(["drive", "--front=jsonl", "--llm", "fake"]) == [
        "roboglot",
        "drive",
        "--llm",
        "fake",
    ]
    assert without_front(["--goal", "find the front door"]) == ["--goal", "find the front door"]


def test_a_scheme_is_read_only_at_the_very_start_of_a_value() -> None:
    """The scheme's pattern is anchored where it is written, not only by `match`: a search with
    it finds no scheme past the start. Tried at every start of a long value with no `:`, as a
    search tries it, the unanchored pattern took time growing with the square of the length."""
    from roboglot import command

    assert command._SCHEME.search("not a scheme: here") is None
    assert command._SCHEME.match("https://example.org") is not None
