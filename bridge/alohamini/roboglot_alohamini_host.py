#!/usr/bin/env python3
"""Roboglot's AlohaMini host: upstream's own host, with the arms switched on.

Run this on the robot instead of `python -m lerobot.robots.alohamini.alohamini_host`. It is
upstream's host loop, unmodified, with three things done around it:

1. **Arm torque is enabled after connect.** Upstream's `configure()` disables torque on both
   arm buses and both of its `enable_torque()` calls are commented out, so a stock robot's
   arms are limp: a joint command moves nothing and a stop cannot hold. Nothing else in the
   driver turns it back on.
2. **The lift is stopped once, immediately, before any torque.** `home()` runs during connect,
   drives the lift down at full speed, and the write that would zero that register afterwards
   is commented out. Until something writes a zero, the lift is still travelling, and it
   shares the left arm bus, so its zero goes out before either arm bus is energised.
3. **Every observation says so**, with three `roboglot_` fields. Roboglot refuses the arm verbs
   unless it can see them, which is how a stock host is told apart from this one.

Upstream's host binds every address the robot has, and nothing on its wire is authenticated, so
the wrapper refuses to start it there unless `--allow-no-token` says that is on purpose.
`--bind 127.0.0.1` keeps its sockets to the robot itself, for an ssh tunnel (`bind_only`).

This file must never import roboglot: Roboglot's dependencies do not belong on a robot. It ships
in the sdist and never in the wheel. It is plain standard library plus whatever upstream
already needed, and the two functions that do the work take any object with the right
attributes, so they are tested with fakes and no robot.

Requires upstream installed on the robot, at the commit Roboglot read. Roboglot speaks to a robot on
an older one as well, back to ab4462b of 2026-07-24, and stops the lift of each as it takes it
(docs/adapters/alohamini/README.md):
    git clone https://github.com/liyiteng/lerobot_alohamini
    cd lerobot_alohamini
    git checkout 92b05d1a3978577fa87f84f6ed0f17beed8e4c8b
    pip install -e ".[all]"
    python roboglot_alohamini_host.py --robot_model alohamini2 --bind 127.0.0.1
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import socket
import sys
from typing import Any

VERSION = "2"
"""Stamped into every observation under FIELD_VERSION. Roboglot does not read it yet, so no
version is refused. It stayed "1" when 0.35.0 renamed the fields below, and is "2" from when the
wrapper refused an address beyond loopback unless `--allow-no-token`."""
DESCRIPTION = "Roboglot's AlohaMini host: upstream's own host, with the arms switched on."
"""What `--help` opens with: this module docstring's first line, spelled out because `python -OO`
strips docstrings, and building it from `__doc__` died before a flag was parsed."""

FIELD_TORQUE = "roboglot_arm_torque"
FIELD_CALIBRATED = "roboglot_calibrated"
FIELD_VERSION = "roboglot_host_version"

EVERY_ADDRESS = "*"
"""Where upstream's host binds its sockets, `tcp://*:` and a port (alohamini_host.py:39 and 47 at
92b05d1, 34 and 42 at ab4462b), and its camera stream its own (camera_stream.py:172): every address
the robot has. Its config has no field for another and its host no flag, so this is what `--bind`
means when it is not given."""
LOOPBACK = "127.0.0.1"
"""The address `--bind` keeps upstream's sockets to, for an ssh tunnel, as every bridge's own is."""


def enable_arm_torque(robot: Any) -> bool:
    """Stop the lift that homing left travelling, and then turn the arms back on.

    Returns whether both arm buses reported torque enabled. Takes any object with `left_bus`,
    an optional `right_bus` and a `lift`, so a test can drive it with fakes.

    The lift's zero goes out first, before any torque, on every path. The lift shares the left
    bus, and its zero used to come after both buses were energised, so the lift met torque
    with homing's full-speed descent still in its register, a raise from the right bus skipped
    the zero altogether, and a robot with no left bus was never zeroed at all. If the zero
    itself fails, nothing is energised and the error goes up."""
    lift = getattr(robot, "lift", None)
    if lift is not None:
        # home() left full speed descent in the register and never zeroed it
        lift.stop()
    left = getattr(robot, "left_bus", None)
    right = getattr(robot, "right_bus", None)
    if left is None:
        return False
    left.enable_torque()
    if right is not None:
        right.enable_torque()
    return True


def annotate(observation: dict[str, Any], robot: Any, *, torque: bool) -> dict[str, Any]:
    """Add the three fields Roboglot looks for. Everything else is upstream's, untouched."""
    observation[FIELD_TORQUE] = bool(torque)
    calibrated = getattr(robot, "_roboglot_calibrated", None)  # what it said before (`install`)
    if calibrated is None:
        calibrated = bool(getattr(robot, "is_calibrated", False))
    observation[FIELD_CALIBRATED] = calibrated
    observation[FIELD_VERSION] = VERSION
    return observation


def install(robot_cls: Any) -> None:
    """Wrap `connect` and `get_observation` on upstream's own class, before anything runs.

    Wrapping rather than reimplementing is deliberate: upstream's loop reads the cameras, the
    currents and the over-current trip, and transcribing that would mean owning a copy of it
    that drifts. The two wrappers are additive and nothing else changes."""
    if getattr(robot_cls, "_roboglot_installed", False):
        return
    original_connect = robot_cls.connect
    original_observation = robot_cls.get_observation

    def connect(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original_connect(self, *args, **kwargs)
        self._roboglot_torque = enable_arm_torque(self)
        logging.info(
            "Roboglot host: arm torque %s, %s",
            "enabled" if self._roboglot_torque else "NOT enabled",
            # enable_arm_torque zeroes a lift before anything else or raises, so a lift that is
            # there has been stopped by now, and a robot with none must not be told it was
            "lift stopped" if getattr(self, "lift", None) is not None else "no lift to stop",
        )
        return result

    def get_observation(self: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        observation = original_observation(self, *args, **kwargs)
        annotate(observation, self, torque=getattr(self, "_roboglot_torque", False))
        # Asked once, with the first observation, and said with every one after it. Upstream's
        # `is_calibrated` reads three registers of every motor, each in a call of its own, and that
        # was 54 reads of the serial bus in each cycle of a loop that answers Roboglot, takes its
        # commands and looks at the watchdog once a cycle. It cannot change while the host runs.
        self._roboglot_calibrated = observation[FIELD_CALIBRATED]
        return observation

    robot_cls.connect = connect
    robot_cls.get_observation = get_observation
    robot_cls._roboglot_installed = True


def bind_address(text: str) -> str:
    """`--bind`: every address (`EVERY_ADDRESS`), as upstream binds, or one IPv4 address, spelled
    as libzmq takes it. libzmq binds a number or an interface and never a host's name, so
    `localhost` is `LOOPBACK`, and `127.1` is read as the socket layer reads it, as 127.0.0.1."""
    if text == EVERY_ADDRESS:
        return text
    if text.lower() == "localhost":
        return LOOPBACK
    try:
        return str(ipaddress.IPv4Address(socket.inet_aton(text)))
    except OSError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is neither {EVERY_ADDRESS} nor an IPv4 address"
        ) from None


def is_loopback(bind: str) -> bool:
    """Whether `bind` reaches this robot alone: the name localhost in any case, or an address the
    address module calls loopback, read as the socket layer reads it, so `127.1` is 127.0.0.1.
    Upstream's host has no token and no way to add one, so anywhere else it starts only with
    --allow-no-token: the owner's decision of 2026-11-16 for every bridge, a copy of the rule in
    each of their daemons, since this file imports nothing of Roboglot's."""
    if bind.lower() == "localhost":
        return True
    try:
        address = ipaddress.ip_address(bind)
    except ValueError:  # not in the address module's spelling: try the socket layer's for IPv4
        try:
            address = ipaddress.ip_address(socket.inet_aton(bind))
        except OSError:  # no address at all, such as every address or a name other than localhost
            return False
    return address.is_loopback


def _where(bind: str) -> str:
    return f"every address ({EVERY_ADDRESS})" if bind == EVERY_ADDRESS else repr(bind)


def wide_bind_refusal(bind: str, *, allow_no_token: bool) -> str | None:
    """Why upstream's host will not start: an address beyond loopback, not asked for on purpose.
    The wrapper used to start it there without a word, as upstream's own host does."""
    if is_loopback(bind) or allow_no_token:
        return None
    return (
        f"refusing to bind {_where(bind)}: it is not a loopback address, and upstream's host takes "
        "commands that drive this robot's wheels, lift and arms, and answers with what its cameras "
        "see, with no authentication and no way to add any, from anything that can reach it. "
        f"Pass --bind {LOOPBACK} and reach it with ssh -L, or pass --allow-no-token to serve it "
        "there on purpose."
    )


def wide_bind_warning(bind: str) -> str | None:
    """What to say when upstream's host starts beyond loopback, as `--allow-no-token` asked."""
    if is_loopback(bind):
        return None
    return (
        f"binding {_where(bind)} with no token, on purpose (--allow-no-token): anything that can "
        "reach this robot's ports can drive its wheels, lift and arms, and see what its cameras "
        f"see. Prefer --bind {LOOPBACK} and an ssh tunnel."
    )


def bind_only(address: str, socket_cls: Any) -> None:
    """Have each socket of `socket_cls` that binds every address (`EVERY_ADDRESS`) bind `address`
    alone. Upstream's host takes no address, so this is the one way to keep it to loopback that
    leaves its loop as it is: it binds its sockets where it always did, at the address given, its
    camera stream's in a thread of its own as well. Rebinding them after its own bind left them
    open meanwhile, and missed that thread's."""
    every = f"tcp://{EVERY_ADDRESS}:"
    original = socket_cls.bind

    def bind(self: Any, addr: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(addr, str) and addr.startswith(every):
            addr = f"tcp://{address}:{addr.removeprefix(every)}"
        return original(self, addr, *args, **kwargs)

    socket_cls.bind = bind


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--check", action="store_true", help="Install the wrappers and exit.")
    parser.add_argument(
        "--bind",
        type=bind_address,
        default=EVERY_ADDRESS,
        help=f"the IPv4 address upstream's host binds its sockets to. Every address by default, "
        f"as upstream binds, which is refused without --allow-no-token: {LOOPBACK} keeps them to "
        "this robot, for an ssh tunnel",
    )
    parser.add_argument(
        "--allow-no-token",
        action="store_true",
        help="start on an address beyond loopback, on purpose. Upstream's host has no token, so "
        "without this the wrapper refuses to",
    )
    args, rest = parser.parse_known_args(argv)

    try:
        from lerobot.robots.alohamini import alohamini_host
        from lerobot.robots.alohamini.alohamini import AlohaMini
    except ImportError as e:
        # stderr rather than print: bridge code follows the same no-print rule as the package
        sys.stderr.write(
            "Roboglot's AlohaMini host needs upstream installed on this robot, at the commit\n"
            "Roboglot read:\n"
            "  git clone https://github.com/liyiteng/lerobot_alohamini\n"
            "  cd lerobot_alohamini\n"
            "  git checkout 92b05d1a3978577fa87f84f6ed0f17beed8e4c8b\n"
            '  pip install -e ".[all]"\n'
            f"({e})\n"
        )
        return 2

    install(AlohaMini)
    if args.check:
        sys.stderr.write(f"Roboglot alohamini host v{VERSION}: wrappers installed, not starting\n")
        return 0
    # before upstream's main(), which connects the motors before it binds a socket
    refusal = wide_bind_refusal(args.bind, allow_no_token=args.allow_no_token)
    if refusal is not None:
        sys.stderr.write(f"Roboglot alohamini host: {refusal}\n")
        return 2
    if (warning := wide_bind_warning(args.bind)) is not None:
        sys.stderr.write(f"Roboglot alohamini host: {warning}\n")
    if args.bind != EVERY_ADDRESS:
        import zmq  # upstream's own, which its host binds with

        bind_only(args.bind, zmq.Socket)
    # upstream's own main() parses its own arguments from sys.argv
    sys.argv = [sys.argv[0], *rest]
    alohamini_host.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
