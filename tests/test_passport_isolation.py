"""`roboglot/passport/` imports nothing else from Roboglot.

The protocol is written to leave Roboglot one day, and this package is meant to leave with it
whole (ADR-0057). An import of `roboglot.registry` or `roboglot.ui` slipped in for convenience is
exactly what would make that a rewrite instead of a move, so it fails here first.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "roboglot" / "passport"
ALLOWED_THIRD_PARTY = {"cryptography"}


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
    return names


def test_the_passport_package_imports_only_itself_the_stdlib_and_cryptography() -> None:
    import sys

    files = sorted(PACKAGE.glob("*.py"))
    assert files, "roboglot/passport/ moved, so this test checks nothing"
    stray = []
    for path in files:
        for name in _imports(path):
            top = name.split(".")[0]
            if name.startswith("roboglot.passport") or name == "__future__":
                continue
            outside = top not in sys.stdlib_module_names and top not in ALLOWED_THIRD_PARTY
            if top == "roboglot" or outside:
                stray.append(f"{path.name}: {name}")
    assert not stray, f"roboglot/passport/ must stand on its own: {stray}"


ADDRESSES = (
    "https://rok:s3cret@duck.example/p.json",
    "https://rok@duck.example/p.json",
    "https://a:b:c@duck.example/p.json",
    "https://duck.example/p.json?token=t0k&x=1",
    "https://duck.example/p.json?Api_Key=k&SIG=s&sig",
    "https://duck.example/p.json?goal=pick%20up&key=a%26b",
    "https://rok:pw@duck.example:8790/.well-known/robot-passport.json?password=x#frag",
    "https://duck.example:8790/.well-known/robot-passport.json",
    "http://duck.example/p?",
    "ftp://rok:pw@duck.example/p.json?auth=x",
    "http://rok:pw@[::1",
    "duck.example/p.json?token=t0k",
    "rok:pw@duck.example/p.json?key=k#x",
    "tcp://rok:pw@[duck.local:9870/p?sig=s",
    "https://sk-the-token@duck.example/p.json",
    "http://[::1",
    "",
    # the second refuter's 35, credential and clean alike
    "http://admin:pa#ss@cam.local/snapshot.jpg",
    "http://admin:pa?ss@cam.local/snapshot.jpg",
    "https://rok:p/ss@gw.example/v1",
    "admin:pa#ss@cam.local/snapshot.jpg",
    "//rok:pw@gw.example/v1",
    "http:/rok:pw@gw.example/v1",
    "http://rok:pw@gw.example:abc/v1",
    "https://gw.example/v1#access_token=abc",
    "https://gw.example/v1;token=abc",
    "https://gw.example/v1?api_token=abc",
    "ws://duck.local:9090/?token=abc&x=1",
    "rok@gw.example",
    "https://sk-live-abc@gw.example/v1",
    "HTTP://rok:pw@GW.example/v1",
    " https://rok:pw@gw.example/v1",
    "https://rok:pw@gw.example/v1 ",
    "https://rok:pw%40corp@gw.example/v1",
    "\thttps://rok:pw@gw.example/v1",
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
    "https://evil.example:8443/@localhost",
    "https://evil.example/v1:x/@localhost",
    "https://gw.example/v1?since=12:00&mention=@ops",
    "http://[fe80::2]/@ops/snapshot.jpg",
    "https://gw.example/teams/a:b/@ops/v1",
    "http://gw.example:8080/teams/@ops/v1",
    "http://admin:P@ssw0rd#1@cam.local/snapshot.jpg",
    "http://admin:P@ssw0rd/1@cam.local/snapshot.jpg",
    "http://admin:P@ssw0rd?1@cam.local/snapshot.jpg",
    "https://rok:pw@gw.example/teams/@ops/v1",
    "http://10.0.0.5:8790/.well-known/robot-passport.json?since=12:00&by=@ops",
    "\thttps://rok:pw@gw.example/a:b/@ops",
    "ht\ttps://us\ter:p\nw@gw.example/v1",
    "https://gw.example/v1?to\tken=abc&x=1",
    "http://rok:pw@gw.example:99999/v1",
    "http://@duck.example/p.json",
    "http://rok@/p.json",
)
"""Addresses a passport message may quote: a password, one holding a `#`, a `?` or a `/`, a
user name alone and one that is a token, a credential in the query under the names in either
case, a value holding an escape, a fragment, an empty query, another scheme, ones the parser
cannot read, with and without a credential, ones with no scheme, a tab or a line break the
parser takes out, a port out of range, no host, and the clean values a reader must find as they
were typed, a colon before an `@` in a path or a query, and an IPv6 host, among them."""


def test_the_passports_rule_for_an_address_it_quotes_is_the_cores() -> None:
    """The package keeps its own copy of the rule a refusal quotes a url by, since it may import
    nothing of Roboglot's (above), and the copy had the userinfo alone: a passport url's
    `?token=` was quoted in full where the core's `redacted_url` hides it. The two are held equal
    here, on the parameter names and on what each makes of every address."""
    from roboglot.command import SECRET_QUERY_KEYS, redacted_url
    from roboglot.passport import fetch

    assert fetch.SECRET_QUERY_KEYS == SECRET_QUERY_KEYS
    differ = [(a, fetch._shown(a), redacted_url(a)) for a in ADDRESSES]
    assert all(mine == core for _a, mine, core in differ), differ
    assert "t0k" not in fetch._shown("https://duck.example/p.json?token=t0k&x=1")


def test_no_message_of_the_fetch_formats_the_url_as_it_was_typed() -> None:
    """A passport behind a password is fetched with it in the url, so a message names the url by
    `_shown` and never by itself. Read off the source: the messages are many, and three about the
    fetch's deadline, written on another branch, quoted it whole when the two were joined."""
    tree = ast.parse((PACKAGE / "fetch.py").read_text(encoding="utf-8"))
    raw = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.FormattedValue)
        and isinstance(node.value, ast.Name)
        and node.value.id == "url"
    ]
    assert raw == [], f"fetch.py formats the url itself on lines {raw}"
