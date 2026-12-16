"""Roboglot's AlohaMini host wrapper: the thing that makes the arms real.

Upstream's own host leaves the arms limp, so Roboglot ships a wrapper that turns torque back on
and says so in every observation. The adapter refuses the arm verbs unless it can see that
field, so this file is what makes that refusal meaningful rather than superstitious.

The wrapper runs on the robot, in upstream's environment, and must never import roboglot. These
tests drive its two pure functions with fakes, and prove it imports with Roboglot absent.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from functools import partial
from types import ModuleType
from typing import Any, NamedTuple

import pytest

from roboglot_alohamini import upstream_api as up
from tests.conftest import REPO
from tests.support import load_script

WRAPPER = REPO / "bridge" / "alohamini" / "roboglot_alohamini_host.py"

CAMERA_STREAM_PORT = 5557
"""Where upstream's host binds the camera stream that its `--camera-stream` starts, in a thread of
its own: `AlohaMiniHostConfig.port_zmq_camera_stream` (config_alohamini.py:175 at the pin)."""
PORTS = (int(up.PORT_ZMQ_CMD.name), int(up.PORT_ZMQ_OBSERVATIONS.name), CAMERA_STREAM_PORT)
"""Every port upstream's host binds, in the order it binds them."""


# It lives outside the package on purpose: Roboglot's core must never import it.
load_wrapper = partial(load_script, WRAPPER, "roboglot_alohamini_host")


class _FakeBus:
    def __init__(self) -> None:
        self.torque = False

    def enable_torque(self) -> None:
        self.torque = True


class _FakeLift:
    def __init__(self) -> None:
        self.stopped = 0

    def stop(self) -> None:
        self.stopped += 1


class _FakeRobot:
    """Everything the wrapper touches, and nothing else."""

    is_calibrated = True

    def __init__(self, *, right: bool = True) -> None:
        self.left_bus = _FakeBus()
        self.right_bus = _FakeBus() if right else None
        self.lift = _FakeLift()

    def connect(self, calibrate: bool = True) -> str:
        return "connected"

    def get_observation(self) -> dict[str, float]:
        return {"x.vel": 0.0, "arm_left_gripper.pos": 12.0}


def test_it_enables_torque_on_both_arms_and_stops_the_lift() -> None:
    """The lift matters as much as the torque: homing left full-speed descent in its register
    and upstream's zeroing write is commented out, so the robot is travelling until told."""
    module = load_wrapper()
    robot = _FakeRobot()
    assert module.enable_arm_torque(robot) is True
    assert robot.left_bus.torque and robot.right_bus is not None and robot.right_bus.torque
    assert robot.lift.stopped == 1


def test_a_no_follower_robot_has_one_bus_and_that_is_fine() -> None:
    module = load_wrapper()
    robot = _FakeRobot(right=False)
    assert module.enable_arm_torque(robot) is True
    assert robot.left_bus.torque


def test_a_robot_with_no_bus_at_all_reports_failure_rather_than_raising() -> None:
    module = load_wrapper()

    class _Bare:
        pass

    assert module.enable_arm_torque(_Bare()) is False


class _OrderedBus:
    """A bus that writes down when its torque came on, in one list with the lift's zero."""

    def __init__(self, name: str, calls: list[str], *, fails: bool = False) -> None:
        self.name, self.calls, self.fails = name, calls, fails

    def enable_torque(self) -> None:
        if self.fails:  # one lost packet, and upstream retries none on this bus
            self.calls.append(f"{self.name} raised")
            raise ConnectionError(f"there is no status packet on the {self.name}")
        self.calls.append(f"{self.name} torque")


class _OrderedLift:
    def __init__(self, calls: list[str], *, fails: bool = False) -> None:
        self.calls, self.fails = calls, fails

    def stop(self) -> None:
        if self.fails:
            self.calls.append("lift zero raised")
            raise ConnectionError("there is no status packet on the left_bus")
        self.calls.append("lift zero")


class _OrderedRobot:
    """`_FakeRobot`, with every call written down in the order it happened."""

    is_calibrated = True

    def __init__(
        self,
        *,
        left: bool = True,
        lift: bool = True,
        right_fails: bool = False,
        lift_fails: bool = False,
    ) -> None:
        self.calls: list[str] = []
        self.left_bus = _OrderedBus("left_bus", self.calls) if left else None
        self.right_bus = _OrderedBus("right_bus", self.calls, fails=right_fails)
        self.lift = _OrderedLift(self.calls, fails=lift_fails) if lift else None

    def connect(self) -> str:
        return "connected"

    def get_observation(self) -> dict[str, float]:
        return {}


def test_the_lift_is_zeroed_before_any_torque_and_the_log_says_only_what_was_done(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`home()` leaves full-speed descent in the lift's Goal_Velocity, and the lift shares the
    left bus. The wrapper energised both buses and only then wrote the lift's zero, so a raise
    from the right bus skipped the zero altogether, and with no left bus it returned before
    the zero while the log said "lift stopped". The zero must go out before any torque on
    every path, nothing may be energised when the zero itself fails, and the log says only
    what was done.

    What this cannot show: what the lift's register holds on a real robot when torque comes
    on, or that `enable_torque()` with no argument reaches the lift's motor. Both rest on the
    notes in the adapter's `upstream_api.py`, not on a robot."""
    module = load_wrapper()

    robot = _OrderedRobot()
    assert module.enable_arm_torque(robot) is True
    assert robot.calls == ["lift zero", "left_bus torque", "right_bus torque"]

    robot = _OrderedRobot(right_fails=True)
    with pytest.raises(ConnectionError):
        module.enable_arm_torque(robot)
    assert robot.calls == ["lift zero", "left_bus torque", "right_bus raised"]

    robot = _OrderedRobot(lift_fails=True)
    with pytest.raises(ConnectionError):
        module.enable_arm_torque(robot)
    assert robot.calls == ["lift zero raised"], "a failed zero must energise nothing"

    def connect_says(**shape: bool) -> tuple[list[str], list[str]]:
        cls = type("_Robot", (_OrderedRobot,), {})
        module.install(cls)
        robot = cls(**shape)
        caplog.clear()
        with caplog.at_level(logging.INFO):
            robot.connect()
        return robot.calls, [r.getMessage() for r in caplog.records]

    assert connect_says() == (
        ["lift zero", "left_bus torque", "right_bus torque"],
        ["Roboglot host: arm torque enabled, lift stopped"],
    ), "the line a working robot logs is unchanged"
    assert connect_says(left=False) == (
        ["lift zero"],
        ["Roboglot host: arm torque NOT enabled, lift stopped"],
    )
    calls, said = connect_says(lift=False)
    assert calls == ["left_bus torque", "right_bus torque"]
    assert len(said) == 1 and "lift stopped" not in said[0], said


def test_every_observation_carries_the_three_fields_roboglot_looks_for() -> None:
    module = load_wrapper()
    robot = _FakeRobot()
    obs = module.annotate({"x.vel": 0.0}, robot, torque=True)
    assert obs[module.FIELD_TORQUE] is True
    assert obs[module.FIELD_CALIBRATED] is True
    assert obs[module.FIELD_VERSION] == module.VERSION
    assert obs["x.vel"] == 0.0, "upstream's own keys are untouched"


def _fresh_class() -> type:
    """A new subclass per test: `install` patches a class in place, and restoring the original
    afterwards is fiddlier than never sharing one."""
    return type("_Robot", (_FakeRobot,), {})


def test_installing_wraps_connect_and_observation_without_replacing_them() -> None:
    module = load_wrapper()
    cls = _fresh_class()
    module.install(cls)
    robot = cls()
    assert robot.connect() == "connected", "upstream's own return value survives"
    assert robot.left_bus.torque, "connect enabled torque on the way through"
    obs = robot.get_observation()
    assert obs["arm_left_gripper.pos"] == 12.0, "upstream's own observation survives"
    assert obs[module.FIELD_TORQUE] is True


def test_calibration_is_asked_of_the_motors_once_and_not_with_every_observation() -> None:
    """Upstream's `is_calibrated` reads three registers of every motor, each in a call of its own
    (feetech.py:228-266 at the pin), and the wrapper asked it with every observation: 54 reads of
    the serial bus in each cycle of the host's loop, on a robot of eighteen motors. Once a cycle
    that loop answers Roboglot, takes a command and looks at its watchdog, and a stop to a host from
    upstream's main holds the lift a cycle at a time until it is still. What it says cannot change
    while the host runs: calibrating is a program of its own."""
    module = load_wrapper()
    cls = _fresh_class()
    asked: list[bool] = []

    def is_calibrated(self: object) -> bool:
        asked.append(True)
        return len(asked) == 1  # the one answer there is stands

    cls.is_calibrated = property(is_calibrated)  # type: ignore[attr-defined]
    module.install(cls)
    robot = cls()
    robot.connect()
    said = [robot.get_observation()[module.FIELD_CALIBRATED] for _ in range(5)]
    assert said == [True] * 5
    assert len(asked) == 1, "the motors were asked again"


def test_installing_twice_does_not_stack_wrappers() -> None:
    module = load_wrapper()
    cls = _fresh_class()
    module.install(cls)
    module.install(cls)
    robot = cls()
    robot.connect()
    assert robot.lift.stopped == 1, "the lift was stopped once, not twice"


def test_it_says_what_to_install_when_upstream_is_absent() -> None:
    """It runs on the robot, where a missing upstream is the likely first failure."""
    script = (
        "import sys\n"
        "sys.modules['lerobot'] = None\n"
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('w', r'{WRAPPER}')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "raise SystemExit(m.main([]))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 2
    assert "lerobot_alohamini" in result.stderr


def test_it_starts_under_python_dash_oo_which_strips_its_docstring() -> None:
    """`--help` was built from `__doc__.splitlines()`, and `python -OO` strips docstrings, so
    `__doc__` was None and the wrapper died on an AttributeError before it had parsed a flag.
    The description it shows is the docstring's first line still, spelled out once."""
    result = subprocess.run(
        [sys.executable, "-OO", str(WRAPPER), "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    module = load_wrapper()
    assert module.__doc__ is not None and module.__doc__.splitlines()[0] == module.DESCRIPTION
    assert module.DESCRIPTION in " ".join(result.stdout.split())


class _Upstream(NamedTuple):
    """Upstream's host as the wrapper finds it on a robot (`upstream`): the arguments its `main`
    was started with, once a start, and every address one of its sockets was bound at."""

    ran: list[list[str]]
    bound: list[str]


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> _Upstream:
    """Upstream's host where the wrapper imports it from, whose `main` makes its sockets as
    upstream's does: its two, and the camera stream's in a thread of its own, each bound at
    `tcp://*:` and its port. None is bound for real: pyzmq's own `bind` is one that writes the
    address down, and it is put back after the test with whatever the wrapper put around it."""
    zmq = pytest.importorskip("zmq", reason="upstream's host needs pyzmq, which it binds with")
    ran: list[list[str]] = []
    bound: list[str] = []

    def bind(self: Any, addr: str) -> None:
        bound.append(addr)

    monkeypatch.setattr(zmq.Socket, "bind", bind)

    def main() -> None:
        ran.append(sys.argv[1:])
        cmd, obs, camera = PORTS
        ctx = zmq.Context()
        try:
            for kind, port in ((zmq.PULL, cmd), (zmq.ROUTER, obs)):
                with ctx.socket(kind) as sock:
                    sock.bind(f"{up.BINDS_EVERY_ADDRESS.name}{port}")

            def stream() -> None:
                with ctx.socket(zmq.XPUB) as sock:
                    sock.bind(f"{up.BINDS_EVERY_ADDRESS.name}{camera}")

            streaming = threading.Thread(target=stream)
            streaming.start()
            streaming.join()
        finally:
            ctx.term()

    host = ModuleType("lerobot.robots.alohamini.alohamini_host")
    vars(host).update(main=main)
    robot = ModuleType("lerobot.robots.alohamini.alohamini")
    vars(robot).update(AlohaMini=_fresh_class())
    package = ModuleType("lerobot.robots.alohamini")
    vars(package).update(alohamini_host=host, alohamini=robot)
    for module in (package, host, robot):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sys, "argv", [str(WRAPPER)])
    return _Upstream(ran, bound)


@pytest.mark.parametrize(
    "where",
    [
        pytest.param([], id="every-address-as-upstream-binds"),
        pytest.param(["--bind", "0.0.0.0"], id="0.0.0.0"),
        pytest.param(["--bind", "192.168.1.50"], id="an-address-on-the-lan"),
    ],
)
def test_a_host_beyond_loopback_with_no_token_is_refused_before_it_starts(
    where: list[str], upstream: _Upstream, capsys: pytest.CaptureFixture[str]
) -> None:
    """Upstream's host binds every address the robot has, and nothing on its wire says who is
    speaking, so anything that could reach the robot could drive its wheels, its lift and its
    arms, and the wrapper started it so without a word. The owner's rule for every bridge is that
    an address beyond loopback with no token is refused unless --allow-no-token says it is on
    purpose. It is refused before upstream's `main`, which connects the motors, saying both ways
    to start."""
    module = load_wrapper()
    assert module.main([*where, "--robot_model", "alohamini2"]) == 2
    said = " ".join(capsys.readouterr().err.split())
    assert upstream.ran == [] and upstream.bound == [], "upstream's host started"
    assert "refusing to bind" in said, said
    assert "--allow-no-token" in said and "--bind 127.0.0.1" in said, said


def test_allow_no_token_starts_it_on_every_address_and_warns(
    upstream: _Upstream, capsys: pytest.CaptureFixture[str]
) -> None:
    """--allow-no-token is a person's word that an open host is what they want: it starts as
    upstream's own does, each socket bound where upstream binds it, and says what that leaves
    open."""
    module = load_wrapper()
    assert module.main(["--allow-no-token", "--robot_model", "alohamini2"]) == 0
    assert upstream.ran == [["--robot_model", "alohamini2"]]
    assert upstream.bound == [f"{up.BINDS_EVERY_ADDRESS.name}{port}" for port in PORTS]
    said = " ".join(capsys.readouterr().err.split())
    assert "with no token, on purpose" in said, said


@pytest.mark.parametrize("loopback", ["127.0.0.1", "localhost", "127.1"])
def test_bind_keeps_every_socket_upstream_binds_to_loopback_and_starts_with_no_flag(
    loopback: str, upstream: _Upstream, capsys: pytest.CaptureFixture[str]
) -> None:
    """Upstream's host takes no address, so an ssh tunnel kept nothing to loopback: its sockets
    were on every address whatever a person did. --bind 127.0.0.1 binds each of them there, its
    two and the camera stream's in a thread of its own, and a host on loopback alone starts with
    no flag and no warning. `localhost` and `127.1` are that address too, spelled as libzmq would
    not take them."""
    module = load_wrapper()
    assert module.main(["--bind", loopback, "--robot_model", "alohamini2"]) == 0
    assert upstream.ran == [["--robot_model", "alohamini2"]]
    assert upstream.bound == [f"tcp://127.0.0.1:{port}" for port in PORTS]
    assert capsys.readouterr().err == ""


def test_check_still_installs_the_wrappers_and_exits_whatever_the_address(
    upstream: _Upstream, capsys: pytest.CaptureFixture[str]
) -> None:
    """--check is how a person sees that the imports resolve before the arms are powered, and it
    starts nothing, so an address a start would refuse is no reason for it to fail."""
    module = load_wrapper()
    assert module.main(["--check"]) == 0
    assert upstream.ran == [] and upstream.bound == []
    assert "wrappers installed, not starting" in capsys.readouterr().err


def test_an_address_that_is_no_ipv4_one_is_refused_as_a_flag(upstream: _Upstream) -> None:
    """libzmq binds a number or an interface, never a host's name, so `robot.local` would have
    failed inside upstream's host after the motors had connected. It fails as the flag it is."""
    module = load_wrapper()
    with pytest.raises(SystemExit) as refused:
        module.main(["--bind", "robot.local"])
    assert refused.value.code == 2 and upstream.ran == []


def test_the_wrapper_never_imports_roboglot() -> None:
    """Roboglot's dependencies do not belong on a robot, and this file is the proof."""
    source = WRAPPER.read_text(encoding="utf-8")
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import ", "from ")):
            assert "roboglot" not in stripped, f"the wrapper imports Roboglot: {stripped}"


def test_it_ships_in_the_sdist_and_never_in_the_wheel() -> None:
    import tomllib

    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    build = pyproject["tool"]["hatch"]["build"]["targets"]
    assert build["wheel"]["packages"] == ["roboglot"], "the wheel carries the package only"
    assert "bridge" in build["sdist"]["include"]
