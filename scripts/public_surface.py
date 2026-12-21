"""What a person, a script or another program relies on without reading Roboglot's source.

RELEASING.md says what the public surface is, and that a removed flag, a changed default or a
renamed tool makes a minor release. Nothing showed one: a default could move in a pull request about
something else, and the first to learn of it was whoever's script broke. This prints the surface, a
line for each fact. `tests/golden/public_surface.txt` holds every line, and
`tests/test_public_surface.py` holds the two equal, so a change to the surface is a line of the diff
somebody reads.

    uv run --no-sync python scripts/public_surface.py            # print it
    uv run --no-sync python scripts/public_surface.py --write    # take what it is now as meant

Read from the code and never by hand: the command tree Typer builds, the tools an MCP client is
listed, the adapter interface's own signatures, the extras and Pythons of `pyproject.toml`, the
protocols that carry a version, the variables the code reads and what `--json` prints for a script.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import sys
import tempfile
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "tests" / "golden" / "public_surface.txt"

JSON_OF = (
    ("list-adapters", "--json"),
    ("list-models", "--json"),
    ("policy", "list", "--json"),
    ("list-verbs", "--robot", "lerobot:mock", "--json"),
    ("validate", "tasks/hello-world.glot", "--json"),
    ("robot", "add", "duck", "microduck:mock"),
    ("robot", "list", "--json"),
    ("robot", "show", "duck", "--json"),
)
"""Commands whose `--json` needs no robot, no network and no key, run in one scratch registry. The
one with no `--json` puts the robot there that the two after it print."""


TYPERS_OWN = {"help", "install_completion", "show_completion"}
"""Flags Typer puts on a command by itself, two of which differ with the shell it finds."""

DATA_KEYS = (".tiers", ".joints", ".rest_pose", ".properties", ".params", ".limits")
"""Where an object's keys are data and not names a script relies on: a backend, a joint, a verb's
parameter. They are printed as `*`, so that a new backend is no new key."""


def _default(value: Any) -> str:
    """A default as it is written, a person's home left out of it."""
    if value is None or value is False or value == [] or value == ():
        return ""
    said = json.dumps(str(value) if isinstance(value, Path) else value, default=str)
    home = json.dumps(str(Path.home()))[1:-1]
    return " = " + said.replace(home, "~").replace("\\\\", "/")


CLICK_TYPES = {
    "text": "str",
    "integer": "int",
    "integer range": "int",
    "float": "float",
    "float range": "float",
    "boolean": "bool",
    "path": "Path",
}
"""Click's name for a type, as a Typer before 0.29 keeps it, by the annotation 0.29 keeps: the
surface is what a parameter takes, not which Typer read it. A name not here is printed as it is,
so a new kind shows in the diff."""


def _type(param: Any) -> str:
    """The kind of value a parameter takes, where the installed Typer keeps it."""
    descriptor = getattr(param, "type_descriptor", None)
    if descriptor is not None:
        annotation = descriptor.annotation
        plain = not getattr(annotation, "__args__", None)
        return str(getattr(annotation, "__name__", annotation) if plain else annotation)
    name = str(getattr(getattr(param, "type", None), "name", ""))
    name = CLICK_TYPES.get(name, name)
    many = getattr(param, "multiple", False) or getattr(param, "nargs", 1) == -1
    return f"list[{name}]" if many else name


def commands() -> Iterator[str]:
    """Every command, argument and flag, the hidden ones among them: a script may use one."""
    import typer.main

    from roboglot.cli import app

    def walk(command: Any, path: str) -> Iterator[str]:
        for param in getattr(command, "params", None) or []:
            if param.name in TYPERS_OWN:
                continue
            hidden = " (hidden)" if getattr(param, "hidden", False) else ""
            needed = " (required)" if getattr(param, "required", False) else ""
            if getattr(param, "param_type_name", "") == "argument":
                yield f"argument  {path} {param.name.upper()} <{_type(param)}>{needed}"
                continue
            names = ", ".join(
                sorted(param.opts, key=lambda name: (not name.startswith("--"), name))
            )
            if param.secondary_opts:
                names += " / " + ", ".join(param.secondary_opts)
            kind = "switch" if param.is_flag else _type(param)
            reads = f" (or ${param.envvar})" if getattr(param, "envvar", None) else ""
            told = f"<{kind}>{_default(param.default)}{reads}{needed}{hidden}"
            yield f"flag      {path} {names} {told}"
        for name, sub in sorted((getattr(command, "commands", None) or {}).items()):
            hidden = " (hidden)" if getattr(sub, "hidden", False) else ""
            yield f"command   {path} {name}{hidden}"
            yield from walk(sub, f"{path} {name}")

    yield from walk(typer.main.get_command(app), "roboglot")


def _schema_type(schema: dict[str, Any]) -> str:
    if "anyOf" in schema:
        return " or ".join(_schema_type(part) for part in schema["anyOf"])
    if "enum" in schema:
        return "|".join(str(value) for value in schema["enum"])
    return str(schema.get("type", "any"))


def tools() -> Iterator[str]:
    """The MCP server's tools and their parameters, as a client is listed them."""
    from roboglot.mcp_server import build_server
    from roboglot.transport.mock import MockTransport

    async def listed() -> list[Any]:
        server, _session = build_server(MockTransport(), memory=False, log=False)
        return list(await server.list_tools())

    for tool in sorted(asyncio.run(listed()), key=lambda tool: tool.name):
        schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
        needed = set(schema.get("required", ()))
        yield f"mcp tool  {tool.name}"
        for name, one in schema.get("properties", {}).items():
            must = " (required)" if name in needed else ""
            kind = _schema_type(one) + _default(one.get("default"))
            yield f"mcp tool  {tool.name}({name}: {kind}){must}"


def adapter_interface() -> Iterator[str]:
    """What a third party's adapter implements, by the interface's own signatures."""
    from roboglot.adapters import base as adapters
    from roboglot.transport import base as transports

    for owner in (adapters.RobotAdapter, transports.RobotTransport):
        for name, member in sorted(vars(owner).items()):
            if name.startswith("_") or not inspect.isfunction(member):
                continue
            how = "async " if inspect.iscoroutinefunction(member) else ""
            said = str(inspect.signature(member)).replace("'", "")
            yield f"adapter   {owner.__name__}.{how}{name}{said}"
        for name, kind in sorted(getattr(owner, "__annotations__", {}).items()):
            yield f"adapter   {owner.__name__}.{name}: {kind}"


def packaging() -> Iterator[str]:
    """The extras' names, the packages beside the core, which are the adapters, roboglot-caap and
    roboglot-robolab, and the Pythons Roboglot says it runs on."""
    root = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    yield f"python    {root['requires-python']}"
    for extra in sorted(root["optional-dependencies"]):
        yield f"extra     roboglot[{extra}]"
    beside = [REPO / "caap/pyproject.toml", REPO / "robolab/pyproject.toml"]
    members = [*sorted((REPO / "adapters").glob("*/pyproject.toml")), *beside]
    for path in members:
        one = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
        yield f"package   {one['name']}"


def _sources() -> Iterator[Path]:
    # roboglot-caap by its source alone: its results/ and policies/ are evidence, not its code
    for folder in ("roboglot", "adapters", "caap/src", "robolab/src", "bridge"):
        for path in sorted((REPO / folder).rglob("*.py")):
            # an environment on any Python is no source, as `.gitignore`'s `.venv*/` says
            parts = set(path.parts)
            if not {"build", "dist"} & parts and not any(p.startswith(".venv") for p in parts):
                yield path


def protocols_and_variables() -> Iterator[str]:
    """The wire protocols with a version of their own, and every variable the code names."""
    protocols: dict[str, str] = {}
    variables: set[str] = set()
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        name = re.search(r'^PROTOCOL = "([\w-]+)"$', text, flags=re.M)
        version = re.search(r"^PROTOCOL_VERSION = (\d+)$", text, flags=re.M)
        if name and version:
            said = protocols.setdefault(name[1], version[1])
            assert said == version[1], f"{name[1]} has two versions, {said} and {version[1]}"
        variables |= set(re.findall(r"[\"'](ROBOGLOT_[A-Z0-9_]+)[\"']", text))
    for name_, version_ in sorted(protocols.items()):
        yield f"protocol  {name_} {version_}"
    for variable in sorted(variables):
        yield f"variable  {variable}"


def _keys(value: Any, at: str = "") -> Iterator[str]:
    """Each key of what a command printed, with the types of its values."""
    if isinstance(value, dict):
        for key, inner in value.items():
            here = f"{at}.*" if at.endswith(DATA_KEYS) else f"{at}.{key}"
            yield f"{here}: {type(inner).__name__}"
            yield from _keys(inner, here)
    elif isinstance(value, list):
        for inner in value:
            yield from _keys(inner, f"{at}[]")


def printed_json() -> Iterator[str]:
    """What `--json` prints for a script, a key a line. Where a key holds one type here and another
    there, as a verdict that is a word or nothing, the line says both."""
    import os

    from typer.testing import CliRunner

    from roboglot.cli import app

    with tempfile.TemporaryDirectory() as scratch:
        env = {
            **{name: None for name in os.environ if name.startswith("ROBOGLOT_")},
            "ROBOGLOT_REGISTRY_DIR": str(Path(scratch) / "registry"),
            "ROBOGLOT_MEMORY_DIR": str(Path(scratch) / "memory"),
            "NO_COLOR": "1",
        }
        for command in JSON_OF:
            args = [str(REPO / arg) if arg.startswith("tasks/") else arg for arg in command]
            ran = CliRunner().invoke(app, args, env=env)
            assert ran.exit_code == 0, (command, ran.output, ran.exception)
            if "--json" not in command:
                continue
            types: dict[str, set[str]] = {}
            for line in ran.stdout.splitlines():
                for key in _keys(json.loads(line)):
                    name, _, kind = key.rpartition(": ")
                    types.setdefault(name, set()).add(kind)
            said = " ".join(command)
            for name, kinds in sorted(types.items()):
                yield f"json      roboglot {said}  {name}: {' or '.join(sorted(kinds))}"


def surface() -> str:
    parts = (commands, tools, printed_json, adapter_interface, protocols_and_variables, packaging)
    return "\n".join(line for part in parts for line in part()) + "\n"


def main(argv: list[str]) -> int:
    now = surface()
    if "--write" in argv:
        GOLDEN.write_text(now, encoding="utf-8", newline="\n")
        print(f"wrote {GOLDEN.relative_to(REPO).as_posix()}, {now.count(chr(10))} lines")
    else:
        sys.stdout.write(now)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
