"""What the page's pickers offer, read from Roboglot's own catalogues, and the probe that checks a
robot from a child process (`roboglot.webui.catalog`, `roboglot.webui.probe`). No Streamlit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from roboglot.agent.providers.catalogue import PROVIDER_NAMES, default_llm_for
from roboglot.doctor import EXTRAS
from roboglot.webui import catalog


def test_the_robots_are_list_adapters_own_rows() -> None:
    from roboglot.adapters.factory import list_adapters

    assert catalog.adapters() == list_adapters()
    microduck = next(row for row in catalog.adapters() if row["name"] == "microduck")
    assert "mock" in microduck["backends"]
    assert catalog.is_mock("mock")
    assert not catalog.is_mock("jsonrpc")


def test_the_pilots_are_the_catalogues_own() -> None:
    assert catalog.vendors() == tuple(PROVIDER_NAMES)
    assert catalog.default_llm("anthropic") == default_llm_for("anthropic")
    assert catalog.llms("anthropic")[0].id == default_llm_for("anthropic")
    assert catalog.llms("ollama") == [], "a local server serves what it was started with"
    assert "ollama" in catalog.local_presets()
    assert catalog.decision_llms() and catalog.policy_families()


def test_a_key_comes_from_the_page_then_the_shell_then_dotenv_and_is_only_ever_masked() -> None:
    """In the order a run the page starts finds it: a key typed into the page is put in the
    run's environment over the shell's, and a run loads `.env` without replacing either."""
    env, dot, session = {"ANTHROPIC_API_KEY": ""}, {"ANTHROPIC_API_KEY": "sk-ant-from-dotenv"}, {}
    key = catalog.key_for("ANTHROPIC_API_KEY", environment=env, dotenv_values=dot, session=session)
    assert (key.source, key.shown) == (".env", "sk-a…nv")
    shell = {"ANTHROPIC_API_KEY": "sk-ant-from-the-shell"}
    key = catalog.key_for("ANTHROPIC_API_KEY", environment=shell, dotenv_values=dot, session={})
    assert key.source == "environment", "a run reads its environment before its .env"
    typed = {"ANTHROPIC_API_KEY": "sk-ant-typed-in-the-page"}
    key = catalog.key_for("ANTHROPIC_API_KEY", environment={}, dotenv_values={}, session=typed)
    assert key.source == "session" and "typed" not in key.shown
    key = catalog.key_for("ANTHROPIC_API_KEY", environment=shell, dotenv_values=dot, session=typed)
    assert key.source == "session", "the key typed into the page is the one the run is given"
    none = catalog.key_for("ANTHROPIC_API_KEY", environment={}, dotenv_values={}, session={})
    assert (none.source, none.shown) == (None, "")


def test_a_vendors_second_name_for_its_key_counts() -> None:
    env, fallback = catalog.vendor_key("gemini") or ("", None)
    assert (env, fallback) == ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    key = catalog.key_for(
        env,
        environment={"GOOGLE_API_KEY": "AIza-long-enough"},
        dotenv_values={},
        session={},
        fallback=fallback,
    )
    assert (key.source, key.fallback) == ("environment", "GOOGLE_API_KEY")
    assert catalog.vendor_key("fake") is None, "the scripted pilot needs no key"


def test_dotenv_is_read_and_never_loaded_into_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value the page loaded would reach every run it starts looking as if the shell had set
    it, past the checks that keep some settings out of a project's `.env`."""
    monkeypatch.delenv("ROBOGLOT_UI_TEST_VALUE", raising=False)
    (tmp_path / ".env").write_text("ROBOGLOT_UI_TEST_VALUE=from-the-file\n", encoding="utf-8")
    assert catalog.dotenv(tmp_path)["ROBOGLOT_UI_TEST_VALUE"] == "from-the-file"
    assert "ROBOGLOT_UI_TEST_VALUE" not in os.environ


def test_the_line_that_installs_an_adapter_names_its_extra_once() -> None:
    """The row's `extra` is the whole of what goes in the quotes, `roboglot[lerobot]`, and the setup
    page wrapped it in a second `roboglot[...]`."""
    rows = [row for row in catalog.adapters() if row.get("extra")]
    assert rows
    for row in rows:
        assert catalog.install_line(row) == f'uv pip install "{row["extra"]}"'
        assert "roboglot[roboglot[" not in catalog.install_line(row)
    (arm,) = [row for row in rows if row["name"] == "lerobot"]
    assert catalog.install_line(arm) == 'uv pip install "roboglot[lerobot]"'


def test_an_adapter_that_names_no_extra_is_given_no_command_for_one() -> None:
    """A third party's adapter whose SDK is missing reads as not installed, and the setup page
    told its owner to run `uv pip install "None"`."""
    said = catalog.install_line({"name": "acme", "extra": None})
    assert "None" not in said and "acme" in said and "uv pip install" not in said


def test_an_extra_is_found_without_importing_it() -> None:
    rows = catalog.extras()
    assert [label for label, _install, _here in rows] == list(EXTRAS)
    assert catalog.installed("json") and not catalog.installed("no_such_module_anywhere")
    before = set(sys.modules)  # lerobot is read from its metadata: `installed` never imports it
    catalog.installed("lerobot")
    assert "lerobot" not in set(sys.modules) - before


def test_only_the_keys_typed_with_a_value_reach_a_run() -> None:
    keys = {"ANTHROPIC_API_KEY": " sk-1 ", "OPENAI_API_KEY": "", "XAI_API_KEY": "x"}
    assert catalog.session_environment(keys) == {"ANTHROPIC_API_KEY": "sk-1", "XAI_API_KEY": "x"}
    assert catalog.session_environment(keys, ["XAI_API_KEY"]) == {"XAI_API_KEY": "x"}


def _probe(tmp_path: Path, request: object) -> dict[str, object]:
    done = subprocess.run(
        [sys.executable, "-P", "-m", "roboglot.webui.probe", json.dumps(request)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_probe_checks_a_robot_in_a_child_and_answers_in_one_line(tmp_path: Path) -> None:
    mock = _probe(tmp_path, {"spec": "microduck:mock"})
    assert mock["reachable"] is not False, mock
    broken = _probe(tmp_path, {"spec": "no-such-adapter:x"})
    assert broken["reachable"] is False and broken["detail"]
    nonsense = _probe(tmp_path, ["not", "an", "object"])
    assert nonsense == {
        "reachable": False,
        "detail": "the request is not a JSON object",
        "elapsed_s": 0.0,
    }


def test_one_body_is_one_key_at_its_backends_default_and_however_its_host_is_written(
    tmp_path: Path,
) -> None:
    """The page's one-job-per-robot key was the spec and the address as typed. A robot
    registered with no address, which a run connects at its backend's default, and the same
    body named at that default were two keys, as were one host written `localhost` and
    `127.0.0.1`, in capitals, or with a trailing slash, so a second goal or chat started on a
    body a run already drove. Two robots at two addresses keep two keys."""
    from urllib.parse import urlsplit

    from roboglot.registry import Registry, RobotEntry
    from roboglot.webui.jobs import Jobs
    from tests.test_webui_jobs import _fake

    where = str(tmp_path)
    Registry(tmp_path).add_robot(RobotEntry(name="duck-a", spec="xlerobot:zmq"))
    default = catalog.connect("xlerobot", "zmq").default
    host = urlsplit(default).hostname or ""
    assert default and host, "the backend's own default address"
    spellings = [
        ("duck-a", None),
        ("xlerobot:zmq", None),
        ("xlerobot:zmq", default),
        ("xlerobot:zmq", default.replace(host, "localhost")),
        ("xlerobot:zmq", default.replace(host, "[::1]")),
        ("xlerobot:zmq", default.upper() + "/"),
    ]
    keys = {catalog.robot_identity(r, a, registry_dir=where) for r, a in spellings}
    assert len(keys) == 1, f"one body, {len(keys)} keys: {sorted(map(str, keys))}"
    port = urlsplit(default).port
    others = [default.replace(host, "192.0.2.7"), default.replace(f":{port}", f":{port + 1}")]
    for address in others:
        assert catalog.robot_identity("xlerobot:zmq", address, registry_dir=where) not in keys
    jobs = Jobs(cwd=tmp_path, spawn=_fake(tmp_path, "listening"))
    (named,) = keys
    goal = jobs.start("goal", ["run"], robot="duck-a", holds=named)
    try:
        spelled = catalog.robot_identity("xlerobot:zmq", spellings[3][1], registry_dir=where)
        with pytest.raises(RuntimeError, match="busy with goal"):
            jobs.start("chat", ["drive"], robot="xlerobot:zmq", holds=spelled)
    finally:
        goal.end_input()
        goal.wait(30)


@pytest.mark.parametrize(
    ("spec", "module", "reader", "spellings"),
    [
        (
            "xlerobot:zmq",
            "roboglot_xlerobot.zmq_host",
            "split_address",
            [
                "tcp://192.168.1.42:5555",
                "192.168.1.42",
                "192.168.1.42:5555",
                "tcp://192.168.1.42",
                "tcp://192.168.1.42:5555?variant=omni3",
            ],
        ),
        (
            "alohamini:zmq",
            "roboglot_alohamini.zmq_host",
            "split_address",
            ["tcp://192.168.1.50:5555", "192.168.1.50", "tcp://192.168.1.50?obs=5556"],
        ),
        (
            "xlerobot:zmq",
            "roboglot_xlerobot.zmq_host",
            "split_address",
            [None, "tcp://127.0.0.1:5555", "127.0.0.1", "127.0.0.1:5555"],
        ),
        (
            "open_duck:bridge",
            "roboglot_open_duck.bridge",
            "parse_address",
            ["tcp://192.168.1.60:9871", "192.168.1.60", "tcp://192.168.1.60"],
        ),
        (
            "toddlerbot:bridge",
            "roboglot_toddlerbot.bridge",
            "parse_address",
            ["tcp://192.168.1.61:9873", "192.168.1.61", "192.168.1.61:9873"],
        ),
        (
            "microduck:jsonrpc",
            "roboglot_microduck.transports.jsonrpc_unix",
            "parse_address",
            ["unix:///run/robotd.sock", "/run/robotd.sock"],
        ),
        (
            "rosbridge:ws",
            "roboglot_rosbridge.ws",
            "parse_address",
            [
                "ws://robot.local:9090",
                "ws://ROBOT.local",
                "ws://robot.local:9090/?cmd_vel=/cmd_vel&odom=/odom",
            ],
        ),
    ],
)
def test_one_body_is_one_key_however_its_adapter_lets_its_address_be_written(
    spec: str, module: str, reader: str, spellings: list[str | None]
) -> None:
    """The key kept an address without a scheme as typed, filled in no default port and kept the
    query, while the adapters take a host alone, fill in their own scheme and port and read
    options from the query: XLeRobot's `192.168.1.42` and `tcp://192.168.1.42:5555?variant=omni3`,
    or an adapter's own default and the same place written out, were two robots, and a second run
    started on a body one already drove. The oracle is the adapter's own reader, the function its
    transport connects with, which must first read every spelling as one place."""
    read = getattr(pytest.importorskip(module), reader)
    places = [read(address) for address in spellings]
    assert all(place == places[0] for place in places), f"the adapter reads several: {places}"
    keys = {catalog.robot_identity(spec, address) for address in spellings}
    assert len(keys) == 1, f"one body, {len(keys)} keys: {sorted(map(str, keys))}"


def test_two_bodies_behind_one_rosbridge_server_keep_two_keys() -> None:
    """What an address's query names is an option of the one body, but for the topic a base is
    driven by and the action an arm is, which tell two bodies behind one server apart. The
    defaults the key fills in without importing an adapter are read back from them here."""
    server = "ws://robot.local:9090"

    def key(spec: str, query: str = "", where: str | None = server) -> str | None:
        return catalog.robot_identity(spec, None if where is None else where + query)

    assert key("rosbridge:ws") != key("rosbridge:ws", "?cmd_vel=/second/cmd_vel")
    assert key("rosbridge:ws") == key("rosbridge:ws", "?image=/camera/image/compressed")
    assert key("rosarm:ws", "?action=/left/follow") != key("rosarm:ws", "?action=/right/follow")
    assert key("rosarm:ws", where=None) == key("rosarm:ws", where="ws://127.0.0.1")
    ws = pytest.importorskip("roboglot_rosbridge.ws")
    assert catalog.NAMES_A_BODY["cmd_vel"] == ws.DEFAULT_CMD_VEL
    arm = pytest.importorskip("roboglot_rosarm.transport")
    assert catalog.UNSAID_DEFAULTS == {"rosarm:ws": arm.DEFAULT_ADDRESS}


def test_a_serial_port_is_one_key_however_it_is_spelled(tmp_path: Path) -> None:
    """A check of an arm stored at `COM5` was let onto the port a run drove as `\\\\.\\COM5`, where
    a LeRobot connect takes torque off every motor: Windows opens one port by both names, macOS
    by `cu.` and `tty.`, and Linux by the device and by its `/dev/serial/by-id` link."""
    com = catalog.robot_identity("lerobot:real", "COM5")
    assert com == catalog.robot_identity("lerobot:real", "\\\\.\\COM5")
    assert com != catalog.robot_identity("lerobot:real", "COM6")
    assert catalog.robot_identity("lerobot:real", "/dev/cu.usbmodem101") == (
        catalog.robot_identity("lerobot:real", "/dev/tty.usbmodem101")
    )
    device, link = tmp_path / "ttyACM0", tmp_path / "usb-arm-if00"
    device.write_bytes(b"")
    try:
        link.symlink_to(device)
    except OSError:
        return  # Windows lets an account make no link, and has no by-id links either
    linked = catalog.robot_identity("lerobot:real", link.as_posix())
    assert linked == catalog.robot_identity("lerobot:real", device.as_posix())


def test_a_registered_name_and_its_spec_at_the_same_address_are_one_robot(tmp_path: Path) -> None:
    """The page holds one job per body, whichever way the body is named."""
    from roboglot.registry import Registry, RobotEntry

    Registry(tmp_path).add_robot(RobotEntry(name="arm-01", spec="lerobot:real", address="COM5"))
    named = catalog.robot_identity("arm-01", None, registry_dir=str(tmp_path))
    spelled = catalog.robot_identity("lerobot:real", "com5", registry_dir=str(tmp_path))
    assert named == spelled == "lerobot:real@com5"
    other = catalog.robot_identity("lerobot:real", "COM6", registry_dir=str(tmp_path))
    assert other != named
    assert catalog.robot_identity("microduck:mock", None, registry_dir=str(tmp_path)) == (
        "microduck:mock"
    )
    assert catalog.robot_identity(None) is None
