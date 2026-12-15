"""What the page's pickers offer: robots, pilots, policies, decision LLMs and keys, read from the
catalogues Roboglot already keeps, never copied into the page.

Everything here is data a terminal command already prints in its own way (`list-adapters`,
`list-models`, `robot list`, `doctor`), read through the same functions, so the page and the CLI
cannot disagree about what a robot or an LLM is.

**`.env` is read, never loaded.** The page shows which keys are set, and a key a project's `.env`
holds counts. But the page's own environment is what every run it starts inherits, and a value it
loaded from a file would reach a run looking as if the shell had exported it, past the checks that
keep some settings out of a project's `.env` (`dotenv_names`). So the files are read as text with
`dotenv_values`, and each run loads its `.env` itself, as at a terminal.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ── robots ──


def adapters() -> list[dict[str, Any]]:
    """`roboglot list-adapters` as rows: every official adapter, installed or not, then any other
    installed, each with its backends, its status and the extra that installs it."""
    from roboglot.adapters.factory import list_adapters

    return list_adapters()


def is_mock(backend: str | None) -> bool:
    """Whether a backend is a mock: nothing to connect, nothing to plug in."""
    from roboglot.perception import is_mock as mock

    return mock(backend)


def drives(adapter: str) -> bool:
    """Whether `adapter` drives a robot at all. False only for the described row (ADR-0077),
    whose backends are bodies Roboglot lists and reasons about and moves no part of: nothing to
    connect, so the page shows no connect block for one."""
    from roboglot.adapters.factory import drives as drives_a_robot

    return drives_a_robot(adapter)


def connect(adapter: str, backend: str) -> Any | None:
    """What connecting `adapter`'s real `backend` needs, as its catalogue row or its own module
    says (`AdapterInfo.connect`), or None where it says nothing."""
    from roboglot.adapters.factory import info

    try:
        known = info(adapter)
    except Exception:  # an adapter that is not installed and is not one of the eight
        return None
    return dict(getattr(known, "connect", None) or {}).get(backend)


def robot_identity(
    robot: str | None, address: str | None = None, registry_dir: str | None = None
) -> str | None:
    """The body a run would drive, as one key: a registered name and its spec at the same address
    are one robot, so the page holds them as one job. The address is the one the run connects
    to, the backend's own default where none is given or stored, read as its adapter reads it
    (`_place`). The spec alone where there is no address at all, as for a mock."""
    if not robot:
        return None
    spec, where = robot.strip(), (address or "").strip()
    with contextlib.suppress(Exception):  # a registry that cannot be read names nothing
        from roboglot.registry import Registry

        entry = Registry(registry_dir).robots().get(spec)
        if entry is not None:
            spec, where = entry.spec, where or (entry.address or "")
    spec = spec.lower()
    adapter, _, backend = spec.partition(":")
    if is_mock(backend):  # a body of the run's own, whatever the address asks of it
        return f"{spec}@{where.lower()}" if where else spec
    block = connect(adapter, backend)
    default = str(getattr(block, "default", None) or UNSAID_DEFAULTS.get(spec, ""))
    where = where or default
    example = str(getattr(block, "example", None) or "")
    return f"{spec}@{_place(where, default, example)}" if where else spec


UNSAID_DEFAULTS = {"rosarm:ws": "ws://localhost:9090"}
"""The default of a backend whose catalogue row says nothing of connecting it, as its transport
has it. A test reads each back from its adapter."""

NAMES_A_BODY = {"cmd_vel": "/cmd_vel", "action": ""}
"""What in an address's query tells one body from another behind one rosbridge server, and what
it is where not given: the topic a base is driven by, and the action an arm is. The rest of a
query is options of the one body: which version of it, a side port, a topic that is read."""


def _place(address: str, default: str, example: str) -> str:
    """Where a run connects for `address`, written one way, as the backend's adapter reads it: a
    host alone takes the default's scheme and port, an address with no port the default's, and
    of a query only `NAMES_A_BODY` counts. `localhost` and every loopback address are one host,
    and a user name, a password and a trailing slash are nothing. `default` and `example` are the
    catalogue's, so no adapter is imported to ask it: a test holds this to each one's reader. A
    backend whose addresses have no scheme takes a serial port (`_serial_port`)."""
    import os
    from urllib.parse import parse_qs, urlsplit

    scheme, shaped, _ = (default or example).partition("://")
    if "://" not in address:
        if not shaped:
            return _serial_port(address)
        address = f"{'unix' if address.startswith('/') else scheme}://{address}"
    try:
        parts = urlsplit(address)
        port = parts.port or urlsplit(default).port
    except ValueError:  # a bracket left open, a port that is no number: the run refuses it itself
        return address.lower()
    host = (parts.hostname or "").rstrip(".")
    if not host:  # a socket's path, which may be a link to it
        return f"{parts.scheme}:{os.path.realpath(parts.path)}" if parts.path else address.lower()
    query = {name: values[-1] for name, values in parse_qs(parts.query).items()}
    named = [f"{n}={query[n]}" for n, usual in NAMES_A_BODY.items() if query.get(n, usual) != usual]
    where = "127.0.0.1" if _loopback(host) else host
    return " ".join([f"{where}:{port}" if port else where, *named])


def _serial_port(name: str) -> str:
    """A serial port, one way: `\\\\.\\COM5` is `COM5`, macOS names one port `cu.` and `tty.`, and
    a `/dev/serial/by-id` link is the device it leads to."""
    import os

    if name.startswith(("\\\\.\\", "\\\\?\\")):
        name = name[4:]
    elif name.startswith("/") or os.path.isabs(name):
        name = os.path.realpath(name.replace("/dev/cu.", "/dev/tty.", 1))
    return name.lower()


def _loopback(host: str) -> bool:
    """Whether `host` is this computer on its loopback: `localhost`, or a loopback address."""
    import ipaddress

    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:  # a name rather than an address, and only `localhost` is known to be here
        return False


def registered(registry_dir: str | None = None) -> list[dict[str, Any]]:
    """The robots `roboglot robot add` registered, tokens hidden, as `roboglot robot list` shows."""
    from roboglot.registry import Registry

    return [entry.public() for entry in Registry(registry_dir).robots().values()]


# ── pilots ──


def vendors() -> tuple[str, ...]:
    """Every pilot `--llm` names: the scripted one, the cloud vendors, the local presets."""
    from roboglot.agent.providers.catalogue import PROVIDER_NAMES

    return tuple(PROVIDER_NAMES)


def llms(vendor: str) -> list[Any]:
    """The LLM rows a vendor offers, its default first. Empty for a local preset, whose server
    serves whatever LLM it was started with, and for the scripted pilot."""
    from roboglot.agent.providers.catalogue import llms_for

    return list(llms_for(vendor))


def default_llm(vendor: str) -> str | None:
    from roboglot.agent.providers.catalogue import default_llm_for

    return default_llm_for(vendor)


def local_presets() -> dict[str, str | None]:
    """The local LLM servers Roboglot knows, and the address each listens on by default."""
    from roboglot.agent.providers.local import PRESETS

    return dict(PRESETS)


def decision_llms() -> list[Any]:
    """Every decision LLM `--decision-llm` names, built-in or installed as a plugin."""
    from roboglot.agent.decision.factory import find_preset, preset_names

    return [find_preset(name) for name in preset_names()]


def decision_server(spec: Any) -> bool:
    """Whether the decision LLM `spec` is reached over a network, where a server of your own may
    answer for it and be sent `ROBOGLOT_DECISION_KEY` in place of the word: not a row in this
    process, which sends nothing anywhere, and not a plugin, whose own client decides what it
    sends (`factory.sends_your_key`)."""
    from roboglot.agent.decision.catalogue import DECISIONS_API, SYSTEM_ONE

    return bool(spec.backend in (SYSTEM_ONE, DECISIONS_API))


def policy_families() -> tuple[Any, ...]:
    """The policy types Roboglot's policy server serves (`roboglot policy serve`)."""
    from roboglot.adapters.policies import FAMILIES

    return tuple(FAMILIES)


def policies_not_served() -> tuple[Any, ...]:
    from roboglot.adapters.policies import NOT_SERVED

    return tuple(NOT_SERVED)


# ── keys ──


def dotenv(folder: Path | str) -> dict[str, str]:
    """What a run started in `folder` reads from `.env`, without loading it: the file beside the
    run, then the first one up from Roboglot's own installed directory, the first to name a
    variable winning, as the CLI's root callback reads them."""
    from dotenv import dotenv_values

    import roboglot

    found: dict[str, str] = {}
    candidates = [Path(folder) / ".env"]
    here = Path(roboglot.__file__).resolve().parent
    for parent in (here, *here.parents):
        if (parent / ".env").is_file():
            candidates.append(parent / ".env")
            break
    for path in candidates:
        if path.is_file():
            for name, value in dotenv_values(path).items():
                if value is not None:
                    found.setdefault(name, value)
    return found


@dataclass(frozen=True)
class Key:
    """Where a key a run needs would come from, and nothing of the key itself but its mask."""

    env: str
    """The variable Roboglot reads it from."""
    source: str | None
    """`environment`, `.env`, `session` (typed into the page), or None where it is not set."""
    shown: str
    """The key masked as `roboglot doctor` masks it, or the empty string."""
    fallback: str | None = None
    """The second variable it was found under, where the first was empty."""


def _masked(value: str) -> str:
    from roboglot.doctor import _mask

    return _mask(value)


def key_for(
    env: str,
    *,
    environment: Mapping[str, str],
    dotenv_values: Mapping[str, str],
    session: Mapping[str, str],
    fallback: str | None = None,
) -> Key:
    """Where `env` would come from for a run the page starts, in the order the run itself finds
    it: the key typed into the page for this session, which the run is started with in its
    environment, over the shell's; then the shell's environment; then `.env`, which a run loads
    without replacing either. Name by name, as a vendor reads its first name before its second."""
    for name in (env, fallback):
        if not name:
            continue
        for source, values in (
            ("session", session),
            ("environment", environment),
            (".env", dotenv_values),
        ):
            value = (values.get(name) or "").strip()
            if value:
                return Key(env, source, _masked(value), None if name == env else name)
    return Key(env, None, "")


def vendor_key(vendor: str) -> tuple[str, str | None] | None:
    """The variable a vendor's key is read from, and its second name, or None where the vendor
    needs no key: the scripted pilot. A local preset's key is optional."""
    from roboglot.agent.providers.catalogue import KEY_FALLBACKS
    from roboglot.agent.providers.factory import KEY_ENV

    env = KEY_ENV.get(vendor)
    return None if env is None else (env, KEY_FALLBACKS.get(vendor))


def install_line(row: Mapping[str, Any]) -> str:
    """The command that installs an adapter this machine lacks, from its catalogue row, whose
    `extra` names the package already: `uv pip install "roboglot[lerobot]"`. The setup page put a
    second `roboglot[...]` round it, and printed `roboglot[roboglot[lerobot]]`. A third party's
    adapter that names no extra has no command Roboglot could give, and said `uv pip install
    "None"`."""
    extra = row.get("extra")
    if not extra:
        name = row.get("name")
        return (
            f"install the {name} adapter as its maker says, since Roboglot names no package for it"
        )
    return f'uv pip install "{extra}"'


def vendor_extra(vendor: str) -> tuple[str, bool] | None:
    """The `roboglot[...]` extra a vendor's SDK comes with, and whether that SDK is installed."""
    from roboglot.agent.providers.factory import EXTRA_FOR, SDK_FOR

    extra, sdk = EXTRA_FOR.get(vendor), SDK_FOR.get(vendor)
    if extra is None or sdk is None:
        return None
    return extra, installed(sdk)


def installed(module: str) -> bool:
    """Whether `module` could be imported here, found without importing it, which for a module
    that pulls torch would take seconds and gigabytes of memory into the page."""
    from roboglot.doctor import _METADATA_ONLY

    distribution = _METADATA_ONLY.get(module)
    if distribution is not None:
        try:
            importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            return False
        return True
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def extras() -> list[tuple[str, str, bool]]:
    """`roboglot doctor`'s extras table: what each is for, its install, and whether it is here."""
    from roboglot.doctor import EXTRAS

    return [(label, install, installed(module)) for label, (module, install) in EXTRAS.items()]


def session_environment(
    keys: Mapping[str, str], names: Sequence[str] | None = None
) -> dict[str, str]:
    """The keys typed into the page, as the environment a run is started with: only the ones
    with a value, and only `names` where given. Never a file, never a command line."""
    chosen = keys if names is None else {k: keys[k] for k in names if k in keys}
    return {name: value.strip() for name, value in chosen.items() if value and value.strip()}
