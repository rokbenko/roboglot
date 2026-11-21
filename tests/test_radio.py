"""The radio's seam: `open_radio` picks a radio or says plainly why this machine cannot have it,
and the stand-in a robot keeps instead never fails to start and never pretends to dial."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import logging
import platform
import selectors
import sys
import types
from collections import Counter
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar

import pytest

import roboglot.radio as radio
from roboglot.onboard import radio_side
from roboglot.radio import (
    ONBOARD_INSTALL,
    NoRadio,
    RadioStatus,
    RadioUnavailable,
    Sighting,
    open_radio,
)
from tests.support import until_async


def test_off_is_a_radio_that_starts_hears_nothing_and_refuses_to_dial() -> None:
    off = open_radio("off")
    assert isinstance(off, NoRadio)
    heard: list[Sighting] = []

    async def go() -> RadioStatus:
        status = await off.start(advert=bytes(10), on_sighting=heard.append, on_link=print)
        await off.set_advert(bytes(10))
        with pytest.raises(RadioUnavailable) as refused:
            await off.connect("sim:anybody", timeout=1.0)
        assert refused.value.state == "disabled"
        await off.stop()
        return status

    status = asyncio.run(go())
    assert status.state == "disabled" and not status.ready and not status.hears
    assert not (status.advertising or status.scanning or status.accepting)
    assert "LAN" in status.detail
    assert heard == []


def test_a_radio_that_could_not_be_had_leaves_a_stand_in_that_says_why() -> None:
    error = RadioUnavailable("not-installed", "no bleak here", ONBOARD_INSTALL)
    stand_in = NoRadio.instead_of(error, kind="bluez")
    status = stand_in.status()
    assert (status.state, status.kind, status.detail, status.hint) == (
        "not-installed",
        "bluez",
        "no bleak here",
        ONBOARD_INSTALL,
    )
    assert asyncio.run(stand_in.start(advert=bytes(10), on_sighting=print, on_link=print)) == status


def test_bluez_off_linux_is_refused_naming_the_platform_and_the_sim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    with pytest.raises(RadioUnavailable) as refused:
        open_radio("bluez")
    assert refused.value.state == "unsupported"
    assert "Linux" in str(refused.value) and "Windows" in str(refused.value)
    assert "--board sim" in (refused.value.hint or "")


def test_bluez_without_the_extra_names_the_extra_and_imports_nothing_bluetooth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name in radio.BLUEZ_PACKAGES else real(name, *a),
    )
    before = set(sys.modules)
    with pytest.raises(RadioUnavailable) as refused:
        open_radio("bluez")
    assert refused.value.state == "not-installed"
    assert refused.value.hint == ONBOARD_INSTALL == 'uv tool install "roboglot[onboard]"'
    for name in radio.BLUEZ_PACKAGES:
        assert name in str(refused.value)
    assert not [m for m in set(sys.modules) - before if m.startswith("roboglot.radio.bluez")]


def test_a_radio_nobody_wrote_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="bluez, sim, fake or off"):
        open_radio("wifi")  # type: ignore[arg-type]


def test_what_a_radio_reports_is_plain_frozen_data() -> None:
    seen = Sighting("00112233aabbccdd", 0x03, -61.5, "sim:b", 12.0)
    assert seen.true_m is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        seen.rssi = -40.0  # type: ignore[misc]
    degraded = RadioStatus("degraded", "bluez", scanning=True, detail="advertising refused")
    assert degraded.hears and not degraded.ready
    assert not RadioStatus("degraded", "bluez").hears


def test_on_linux_with_the_extra_bluez_is_the_real_radio_built_and_not_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in radio.BLUEZ_PACKAGES:
        pytest.importorskip(name, reason="the onboard extra installs it, on Linux")
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    from roboglot.radio.bluez.radio import BlueZRadio

    built = open_radio("bluez", adapter="hci1", bus="session")
    assert isinstance(built, BlueZRadio) and built.kind == "bluez" and built.adapter == "hci1"
    assert built.status().state == "off" and built.status().detail == "not started"


def test_a_central_gone_closes_only_the_links_this_robot_dialled_to_it() -> None:
    for name in radio.BLUEZ_PACKAGES:
        pytest.importorskip(name, reason="the onboard extra installs it, on Linux")
    from roboglot.radio.bluez.core import ClientPipe
    from roboglot.radio.bluez.radio import BlueZRadio

    class Client:
        def __init__(self, address: str) -> None:
            self.address = address

    built = BlueZRadio(bus="session")
    to_it = ClientPipe(Client("11:22:33:44:55:66"), "rx", "tx", 20)  # type: ignore[arg-type]
    elsewhere = ClientPipe(Client("AA:BB:CC:DD:EE:FF"), "rx", "tx", 20)  # type: ignore[arg-type]
    nameless = ClientPipe(Client(""), "rx", "tx", 20)  # type: ignore[arg-type]
    built._pipes = {to_it, elsewhere, nameless}
    built._device_gone("/org/bluez/hci0/dev_11_22_33_44_55_66")
    assert to_it.closed and not elsewhere.closed and not nameless.closed


def _bluez_radio() -> object:
    for name in radio.BLUEZ_PACKAGES:
        pytest.importorskip(name, reason="the onboard extra installs it, on Linux")
    from roboglot.radio.bluez.radio import BlueZRadio

    return BlueZRadio(bus="session")


async def test_every_advert_handed_in_while_one_registers_goes_out_the_newest_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: Any = _bluez_radio()
    import roboglot.radio.bluez.radio as bluez_radio

    monkeypatch.setattr(bluez_radio, "ADVERT_EVERY_S", 0.0)
    gate, registered = asyncio.Event(), []

    class Peripheral:
        async def advertise(self, advert: bytes) -> None:
            registered.append(advert)
            await gate.wait()

    built._peripheral = Peripheral()
    await built.set_advert(b"first")
    await asyncio.sleep(0.01)  # the first is with BlueZ now
    await built.set_advert(b"second")
    await built.set_advert(b"third")
    gate.set()
    await asyncio.wait_for(built._advert_task, 2)
    assert registered == [b"first", b"third"]


async def test_dials_at_once_pause_the_scanner_once_and_the_last_starts_it_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: Any = _bluez_radio()
    import roboglot.radio.bluez.radio as bluez_radio

    calls: list[str] = []
    gates = [asyncio.Event(), asyncio.Event()]

    class Scanner:
        running = True
        devices: dict[str, object] = {}

        async def stop(self) -> None:
            calls.append("stop")
            self.running = False

        async def start(self) -> None:
            calls.append("start")
            self.running = True

    async def open_pipe(target: str, *, adapter: str, timeout: float) -> object:  # noqa: ASYNC109
        await gates[int(target)].wait()
        calls.append(f"open {target}")
        raise OSError("no one there")

    monkeypatch.setattr(bluez_radio, "open_pipe", open_pipe)
    built._scanner, built._bus = Scanner(), object()
    built._status = radio.RadioStatus("ready", "bluez")
    first = asyncio.create_task(built.connect("0", timeout=1))
    second = asyncio.create_task(built.connect("1", timeout=1))
    await asyncio.sleep(0.01)
    gates[0].set()
    with pytest.raises(ConnectionError):
        await first
    assert calls == ["stop", "open 0"]  # the second dial is still under way: still paused
    gates[1].set()
    with pytest.raises(ConnectionError):
        await second
    assert calls == ["stop", "open 0", "open 1", "start"]


@pytest.mark.parametrize("how", ["raises", "is cancelled"])
def test_a_dial_whose_scanner_pause_fails_leaves_the_scanner_running_and_the_next_dial_pausing_it(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """A dial counted itself before the `try` whose `finally` counts it out, and paused the
    scanner there too, so a pause that raised, or a dial cancelled while it paused, left the
    count one too high for the life of the radio: the scanner was never started again, so the
    radio heard nobody, and no later dial paused it, since only the first of them does. The
    scanner's stop here raises, or never answers and the dial is cancelled, as a caller's bound
    does; then a second dial must pause the scanner and start it again as the first should."""
    if how == "raises":
        module, tried = bluez_with_parts(monkeypatch, refuse={"stop": {1}})
    else:
        module, tried = bluez_with_parts(monkeypatch, hang={"stop": {1}})

    async def nobody(target: str, *, adapter: str, timeout: float) -> object:  # noqa: ASYNC109
        raise OSError("no one there")

    module.open_pipe = nobody

    async def go() -> tuple[Any, Counter[str], Any, Counter[str]]:
        built = module.BlueZRadio(scan=True)
        await built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None)
        try:
            dial = asyncio.ensure_future(built.connect("AA:BB:CC:DD:EE:FF", timeout=1))
            if how == "raises":
                with pytest.raises(ConnectionError):
                    await dial
            else:
                await until_async(lambda: tried["stop"], what="the scanner asked to stop")
                dial.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await dial
            after_first, tried_first = built.status(), Counter(tried)
            with pytest.raises(ConnectionError):
                await built.connect("AA:BB:CC:DD:EE:FF", timeout=1)
            return after_first, tried_first, built.status(), Counter(tried)
        finally:
            await built.stop()

    after_first, tried_first, after_second, tried_second = on_its_own_clock(go())
    assert after_first.scanning and after_first.hears, (after_first, tried_first)
    assert tried_first["start"] == 2, "started again once the dial was over"
    assert (tried_second["stop"], tried_second["start"]) == (2, 3), "the next dial paused it"
    assert after_second.state == "ready" and after_second.scanning, after_second


def test_a_scanner_that_would_not_start_again_after_a_dial_is_degraded_and_started_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scanner a dial paused was started again with every error swallowed and said to be
    scanning whatever happened, so one that would not start left a radio that read as ready and
    heard nobody, and the watchdog, which tries only a radio that is not ready, never started
    it. Its second start here raises: the radio must read degraded and say why, and the
    watchdog must start it on its first wait."""
    module, tried = bluez_with_parts(monkeypatch, refuse={"start": {2}})

    async def nobody(target: str, *, adapter: str, timeout: float) -> object:  # noqa: ASYNC109
        raise OSError("no one there")

    module.open_pipe = nobody

    async def go() -> tuple[Any, Any]:
        built = module.BlueZRadio(scan=True)
        await built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None)
        try:
            with pytest.raises(ConnectionError):
                await built.connect("AA:BB:CC:DD:EE:FF", timeout=1)
            after_dial = built.status()
            await asyncio.sleep(1.5 * module.RETRY_S[0])
            return after_dial, built.status()
        finally:
            await built.stop()

    after_dial, later = on_its_own_clock(go())
    assert after_dial.state == "degraded" and not after_dial.scanning, after_dial
    assert "scanning would not start again after a dial" in after_dial.detail, after_dial
    assert later.state == "ready" and later.scanning and tried["start"] == 3, (later, tried)


def test_a_dial_cancelled_while_it_starts_the_scanner_again_leaves_a_radio_degraded_and_mended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dial whose `finally` was starting the scanner again, and was cancelled there, as the
    meeter's bound on a dial does, recorded nothing, since a cancel is no `Exception`: the
    radio read ready with the scanner off, heard nobody, and the watchdog, which leaves a
    ready radio alone, never started it. The scanner's second start never answers here: the
    radio must read degraded and say why, and the watchdog must start it on its next try."""
    module, tried = bluez_with_parts(monkeypatch, hang={"start": {2}})

    async def nobody(target: str, *, adapter: str, timeout: float) -> object:  # noqa: ASYNC109
        raise OSError("no one there")

    module.open_pipe = nobody

    async def go() -> tuple[Any, Any]:
        built = module.BlueZRadio(scan=True)
        await built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None)
        try:
            dial = asyncio.ensure_future(built.connect("AA:BB:CC:DD:EE:FF", timeout=1))
            await until_async(lambda: tried["start"] == 2, what="the scanner asked to start")
            dial.cancel()
            with pytest.raises(asyncio.CancelledError):
                await dial
            cut = built.status()
            # the watchdog was in its wait on a ready radio: one more, and it mends
            await asyncio.sleep(2.5 * module.RETRY_S[0])
            return cut, built.status()
        finally:
            await built.stop()

    cut, later = on_its_own_clock(go())
    assert cut.state == "degraded" and not cut.scanning, cut
    assert "the dial was cancelled" in cut.detail, cut
    assert later.state == "ready" and later.scanning and tried["start"] == 3, (later, tried)


def test_a_bring_up_during_a_dial_leaves_a_radio_that_hears_reading_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """bluetoothd restarting while a dial had the scanner paused brought the radio up with a
    new scanner, running; the dial's end then started that running scanner again, which BlueZ
    answers with InProgress, and the radio read degraded for good, every mend refused the
    same way, while it heard, served and advertised. The scanner here refuses a start while it
    runs, as BlueZ does a second StartDiscovery: the radio must read ready, and stay so."""
    module, tried = bluez_with_parts(monkeypatch)

    class InProgress(module.Scanner):  # type: ignore[name-defined,misc]
        async def start(self) -> None:
            if self.running:
                tried["start while running"] += 1
                raise Refused("org.bluez.Error.InProgress: Operation already in progress")
            await super().start()

    module.Scanner = InProgress
    gate = asyncio.Event()

    async def slow(target: str, *, adapter: str, timeout: float) -> object:  # noqa: ASYNC109
        await gate.wait()
        raise OSError("the link went with bluetoothd")

    module.open_pipe = slow

    def owner(old: str, new: str) -> Any:
        body = [module.BLUEZ, old, new]
        return types.SimpleNamespace(message_type="signal", member="NameOwnerChanged", body=body)

    async def go() -> tuple[Any, Any]:
        built = module.BlueZRadio(scan=True)
        await built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None)
        try:
            dial = asyncio.ensure_future(built.connect("AA:BB:CC:DD:EE:FF", timeout=1))
            await until_async(lambda: tried["stop"] == 1, what="the dial paused the scanner")
            built._signal(owner(":1.4", ""))  # bluetoothd gone
            built._signal(owner("", ":1.9"))  # and back: the restart
            await until_async(
                lambda: tried["start"] == 2 and not built._lifecycle.locked(),
                what="the restart brought the radio up",
            )
            gate.set()
            with pytest.raises(ConnectionError):
                await dial
            after_dial = built.status()
            await asyncio.sleep(3 * module.RETRY_S[-1])
            return after_dial, built.status()
        finally:
            await built.stop()

    after_dial, later = on_its_own_clock(go())
    assert after_dial.state == later.state == "ready", (after_dial, later, tried)
    assert later.scanning and later.advertising and later.accepting, later
    assert tried["start while running"] == 0, tried


def bluez_on_stand_ins(monkeypatch: pytest.MonkeyPatch, probe: Any) -> Any:
    """roboglot/radio/bluez/radio.py, loaded under a name of its own with its D-Bus and bleak
    edges stood in for, so it runs where neither is installed: a bus that answers nothing, an
    adapter `probe` reports, a peripheral that takes the GATT service and the advert, a scanner
    that starts. Every stand-in leaves `sys.modules` as the test found it."""
    import roboglot.radio.bluez as package

    class Bus:
        def add_message_handler(self, handler: Any) -> None:
            return None

        def disconnect(self) -> None:
            return None

    class Peripheral:
        def __init__(self, bus: Any, adapter: str, core: Any) -> None:
            self.serving = self.advertising = False

        async def serve(self) -> None:
            self.serving = True

        async def advertise(self, advert: bytes) -> None:
            self.advertising = True

        async def close(self) -> None:
            self.serving = self.advertising = False

    class Scanner:
        def __init__(self, *, adapter: str, on_sighting: Any) -> None:
            self.running, self.devices, self.heard = False, {}, 0

        async def start(self) -> None:
            self.running = True

        async def stop(self) -> None:
            self.running = False

    async def connect_bus(kind: str, address: str | None = None) -> Bus:
        return Bus()

    async def call(*args: Any, **kwargs: Any) -> list[Any]:
        return []  # a bus that answers every call with nothing

    def stub(name: str, **members: Any) -> None:
        module = types.ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)

    names = types.SimpleNamespace(SIGNAL="signal", SYSTEM=1, SESSION=2)
    stub("dbus_fast", Message=object, MessageType=names, BusType=names, Variant=object)
    stub("dbus_fast.aio", MessageBus=Bus)
    stub(
        "roboglot.radio.bluez.probe",
        DBUS="org.freedesktop.DBus",
        Probe=object,
        connect_bus=connect_bus,
        probe=probe,
    )
    stub("roboglot.radio.bluez.peripheral", BlueZError=OSError, Peripheral=Peripheral, call=call)
    stub("roboglot.radio.bluez.central", Scanner=Scanner, open_pipe=None)
    stub("roboglot.radio.bluez.objects", plain=lambda value: value)
    path = Path(package.__file__).with_name("radio.py")
    spec = importlib.util.spec_from_file_location("bluez_radio_on_stand_ins", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Refused(Exception):
    """What BlueZ, or bleak, answers a call it will not take with: not a denial, so the radio
    reads degraded rather than denied."""

    denied = False


def bluez_with_parts(
    monkeypatch: pytest.MonkeyPatch,
    *,
    refuse: dict[str, set[int]] | None = None,
    hang: dict[str, set[int]] | None = None,
) -> tuple[Any, Counter[str]]:
    """`bluez_on_stand_ins` over an adapter that is up, with parts that count each try: the
    GATT service's `serve`, the advert's `advertise`, and the scanner's `start` and `stop`. A
    part's tries named in `refuse` raise, and those named in `hang` never answer, as a
    bluetoothd that is alive and has stopped answering would not, counted from 1."""
    tried: Counter[str] = Counter()

    async def attempt(part: str) -> None:
        tried[part] += 1
        if tried[part] in (refuse or {}).get(part, set()):
            raise Refused(f"org.bluez.Error.Failed: {part} refused on try {tried[part]}")
        if tried[part] in (hang or {}).get(part, set()):
            await asyncio.Event().wait()

    class Peripheral:
        def __init__(self, bus: Any, adapter: str, core: Any) -> None:
            self.serving = self.advertising = False

        async def serve(self) -> None:
            await attempt("serve")
            self.serving = True

        async def advertise(self, advert: bytes) -> None:
            await attempt("advertise")
            self.advertising = True

        async def close(self) -> None:
            self.serving = self.advertising = False

    class Scanner:
        def __init__(self, *, adapter: str, on_sighting: Any) -> None:
            self.running, self.devices, self.heard = False, {}, 0

        async def start(self) -> None:
            await attempt("start")
            self.running = True

        async def stop(self) -> None:
            if self.running:  # as `Scanner.stop` in central.py: not running before it asks
                self.running = False
                await attempt("stop")

    async def probe(bus: Any, adapter: str) -> Any:
        return types.SimpleNamespace(
            state="ready", detail=f"{adapter} is up", hint=None, adapter=None
        )

    module = bluez_on_stand_ins(monkeypatch, probe)
    module.Peripheral, module.Scanner, module.BlueZError = Peripheral, Scanner, Refused
    return module, tried


class _Jumps(selectors.DefaultSelector):
    """A selector that moves its clock to the end of a wait at once, rather than waiting: the
    loop asks it to wait only when no task can run, so time on this clock passes only while
    every task waits on it, and how fast the machine is changes nothing a test sees."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
        ready = super().select(0)
        if ready or timeout == 0:
            return ready
        if timeout is None:
            raise AssertionError("the loop would wait for ever on something not on its clock")
        self.now += timeout
        return []


class _OnItsOwnClock(asyncio.SelectorEventLoop):
    """An event loop whose time is `_Jumps`'s: `asyncio.sleep` and `asyncio.timeout` run on it."""

    def __init__(self) -> None:
        self.clock = _Jumps()
        super().__init__(self.clock)

    def time(self) -> float:
        return self.clock.now


T = TypeVar("T")


def on_its_own_clock(main: Coroutine[Any, Any, T]) -> T:
    """Run `main` on a loop whose clock the test moves (`_Jumps`): the watchdog's waits and a
    bring-up's deadline pass in no time, in the order the code sets them."""
    with asyncio.Runner(loop_factory=_OnItsOwnClock) as runner:
        return runner.run(main)


#: How long the two tests below wait for the watchdog to bring a radio up: generous, so a slow
#: machine passes too; a radio that comes up stops the wait at once.
WATCHDOG_DEADLINE_S = 60.0


async def test_a_start_cut_off_by_its_callers_bound_is_tried_again_by_the_watchdog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watchdog that tries a radio again while it is down was made only once the first
    bring-up returned, so a start its caller cut off, as the onboard service's does after its
    bound with BlueZ slow at boot, never made one: the radio stayed `off`, `not started`, for
    the life of the service. The first look at the adapter here takes longer than the caller
    waits, and the caller cancels it, as `LoopThread.call` does."""
    looks: list[str] = []
    bound_s, retry_s = 0.2, 0.05

    async def probe(bus: Any, adapter: str) -> Any:
        looks.append(adapter)
        if len(looks) == 1:
            await asyncio.sleep(5 * bound_s)
        return types.SimpleNamespace(
            state="ready", detail=f"{adapter} is up", hint=None, adapter=None
        )

    module = bluez_on_stand_ins(monkeypatch, probe)
    module.RETRY_S = (retry_s,)
    built = module.BlueZRadio(scan=True)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None),
            bound_s,
        )
    try:
        for _ in range(int(WATCHDOG_DEADLINE_S / retry_s)):
            if built.status().state == "ready":
                break
            await asyncio.sleep(retry_s)
        status = built.status()
        assert status.state == "ready" and status.scanning, (status, looks)
        assert len(looks) >= 2, "looked again"
    finally:
        await built.stop()


async def test_a_start_cut_off_in_its_listen_hears_bluez_once_the_watchdog_brings_it_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bus and the handler for BlueZ's signals were set up only while the radio had no bus,
    so a start cut off after the bus connected and before the handler went in was brought to
    `ready` by the watchdog with no handler: it never heard a central gone, the adapter powered
    off, or bluetoothd restarting, which forgets the advert and the GATT service. The first
    AddMatch here answers after five times the caller's bound, as a D-Bus daemon slow at boot
    would, and the caller cancels the start, as `LoopThread.call` does."""
    bound_s, retry_s = 0.2, 0.05
    handlers: list[Any] = []
    matches: list[Any] = []

    async def probe(bus: Any, adapter: str) -> Any:
        return types.SimpleNamespace(
            state="ready", detail=f"{adapter} is up", hint=None, adapter=None
        )

    class Bus:
        def add_message_handler(self, handler: Any) -> None:
            handlers.append(handler)

        def disconnect(self) -> None:
            return None

    async def connect_bus(kind: str, address: str | None = None) -> Bus:
        return Bus()

    async def call(*args: Any, **kwargs: Any) -> list[Any]:
        matches.append(args)
        if len(matches) == 1:
            await asyncio.sleep(5 * bound_s)
        return []

    module = bluez_on_stand_ins(monkeypatch, probe)
    module.RETRY_S = (retry_s,)
    module.connect_bus, module.call = connect_bus, call
    built = module.BlueZRadio(scan=True)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None),
            bound_s,
        )
    try:
        for _ in range(int(WATCHDOG_DEADLINE_S / retry_s)):
            if built.status().state == "ready":
                break
            await asyncio.sleep(retry_s)
        assert built.status().state == "ready", built.status()
        assert handlers, f"ready with no handler for BlueZ's signals; {len(matches)} AddMatch"
    finally:
        await built.stop()


@pytest.mark.parametrize(
    ("part", "asked"),
    [
        ("the GATT service", "serve"),
        ("the advert", "advertise"),
        ("scanning", "start"),
        (None, None),
    ],
    ids=["the GATT service", "the advert", "scanning", "nothing failed"],
)
def test_a_part_that_failed_once_is_tried_again_on_the_watchdogs_wait_and_the_radio_is_ready(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    part: str | None,
    asked: str | None,
) -> None:
    """The watchdog took a degraded radio for one that was up and never tried a failed part
    again: a scanner whose start raised once, or a GATT service or an advert BlueZ refused once,
    stayed down for the life of the service, and with scanning down the radio heard nobody, so
    no robot was near or met again while only the status said degraded. The part fails its
    first try here: it must be tried again once the watchdog's first wait is over and not
    before, the parts that run must be left alone, the radio must read ready, and the log must
    say the part came back. A radio that came up whole is left as it is."""
    module, tried = bluez_with_parts(monkeypatch, refuse={asked: {1}} if asked else {})
    caplog.set_level(logging.WARNING, logger=module.log.name)
    wait = module.RETRY_S[0]

    async def go() -> tuple[Any, Any, Counter[str], Any]:
        built = module.BlueZRadio(scan=True)
        first = await built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None)
        try:
            await asyncio.sleep(wait / 2)
            before = built.status()
            await asyncio.sleep(wait)
            return first, before, Counter(tried), built.status()
        finally:
            await built.stop()

    first, before, counts, later = on_its_own_clock(go())
    came_back = [r.getMessage() for r in caplog.records if "came back" in r.getMessage()]
    assert later.state == "ready", later
    assert later.accepting and later.advertising and later.scanning and later.hears, later
    if part is None:
        assert first.state == before.state == "ready" and came_back == [], (first, came_back)
        assert counts == Counter(serve=1, advertise=1, start=1), counts
        return
    assert first.state == before.state == "degraded" and part in first.detail, (first, before)
    assert counts == Counter(serve=1, advertise=1, start=1) + Counter({asked: 1}), counts
    assert came_back == [f"radio bluez: {part} came back, tried again after: {first.detail}"]


def test_a_bring_up_bluez_holds_is_cut_at_its_deadline_said_and_tried_again(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No D-Bus call the radio makes has a deadline, and nor had a bring-up, so a bluetoothd
    that is alive and has stopped answering held the watchdog's bring-up, and the lock every
    other bring-up and the stop take, for ever: the radio was never tried again and nothing
    said why. Here bluetoothd is missing at the start, its first look after that never
    answers, and the next answers: the held bring-up must end at `BRING_UP_S`, the status and
    the log must say so, and the watchdog's next try must bring the radio up."""
    looks: list[str] = []

    async def probe(bus: Any, adapter: str) -> Any:
        looks.append(adapter)
        if len(looks) == 1:
            return types.SimpleNamespace(
                state="missing", detail="bluetoothd is not running", hint=None, adapter=None
            )
        if len(looks) == 2:
            await asyncio.Event().wait()  # alive on the bus, and answering nothing
        return types.SimpleNamespace(
            state="ready", detail=f"{adapter} is up", hint=None, adapter=None
        )

    module = bluez_on_stand_ins(monkeypatch, probe)
    caplog.set_level(logging.WARNING, logger=module.log.name)
    first_wait, second_wait, bound = module.RETRY_S[0], module.RETRY_S[1], module.BRING_UP_S
    assert bound > radio_side.START_S, "the service's own bound on a start says first"

    async def go() -> tuple[Any, Any, Any]:
        built = module.BlueZRadio(scan=True)
        await built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None)
        try:
            await asyncio.sleep(first_wait + bound / 2)
            held = built.status()
            await asyncio.sleep(bound / 2 + second_wait / 2)
            cut = built.status()
            await asyncio.sleep(second_wait)
            return held, cut, built.status()
        finally:
            await built.stop()

    held, cut, later = on_its_own_clock(go())
    assert held.state == "missing" and len(looks) >= 2, (held, looks)
    said = f"BlueZ did not answer within {bound:g} s"
    assert (cut.state, cut.detail, cut.hint) == ("off", said, module.RESTART_HINT), cut
    assert f"radio bluez: off, {said}" in [r.getMessage() for r in caplog.records]
    assert later.state == "ready" and len(looks) == 3, (later, looks)


@pytest.mark.parametrize("where", ["the watchdog", "the restart"])
def test_a_bring_up_that_raises_anything_is_said_and_the_watchdog_tries_again(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, where: str
) -> None:
    """A bring-up that raised anything but BlueZ's own error ended the watchdog, or the restart
    bluetoothd coming back starts, and nobody awaits either, so the radio was never tried
    again and nothing was said but asyncio's note on a task nobody read. Its second look at the
    adapter raises a `RuntimeError` here, in the watchdog's first try after bluetoothd was
    missing, or in the restart bluetoothd's return starts: the status and the log must name it,
    and the watchdog must bring the radio up on its next try."""
    looks: list[str] = []

    async def probe(bus: Any, adapter: str) -> Any:
        looks.append(adapter)
        if len(looks) == 2:
            raise RuntimeError("not one of BlueZ's errors")
        if len(looks) == 1 and where == "the watchdog":
            return types.SimpleNamespace(
                state="missing", detail="bluetoothd is not running", hint=None, adapter=None
            )
        return types.SimpleNamespace(
            state="ready", detail=f"{adapter} is up", hint=None, adapter=None
        )

    module = bluez_on_stand_ins(monkeypatch, probe)
    caplog.set_level(logging.WARNING, logger=module.log.name)
    wait = module.RETRY_S[0]
    back = types.SimpleNamespace(
        message_type=module.MessageType.SIGNAL,
        member="NameOwnerChanged",
        body=[module.BLUEZ, "", ":1.9"],
    )

    async def go() -> tuple[Any, Any]:
        built = module.BlueZRadio(scan=True)
        await built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None)
        try:
            if where == "the restart":
                built._signal(back)  # bluetoothd came back on the bus
                await asyncio.sleep(wait / 2)
            else:
                await asyncio.sleep(1.5 * wait)
            failed = built.status()
            await asyncio.sleep(2 * wait)
            return failed, built.status()
        finally:
            await built.stop()

    failed, later = on_its_own_clock(go())
    said = "the radio could not come up: RuntimeError: not one of BlueZ's errors"
    assert (failed.state, failed.detail) == ("off", said), failed
    [record] = [r for r in caplog.records if r.getMessage() == f"radio bluez: off, {said}"]
    assert record.exc_info is not None and record.levelno == logging.WARNING
    assert later.state == "ready" and len(looks) == 3, (later, looks)


@pytest.mark.parametrize("then", ["the call answers", "the call is refused"])
@pytest.mark.parametrize("lost", ["powered off", "adapter removed"])
def test_an_adapter_lost_while_a_mend_is_with_bluez_stays_lost_and_is_brought_up_whole(
    monkeypatch: pytest.MonkeyPatch, lost: str, then: str
) -> None:
    """The watchdog's try at a degraded radio's failed parts ended by writing ready, or
    degraded, over what BlueZ had said while one of its calls was out: an adapter powered off
    or gone read ready, which nothing tries again, or degraded, which is only ever mended,
    never brought up whole on an adapter that comes back. The advert is refused once here and
    its next try is held while the adapter goes, then answered or refused: the radio must stay
    as BlueZ's word left it, and the watchdog's next try must bring it up whole."""
    module, tried = bluez_with_parts(monkeypatch, refuse={"advertise": {1}})
    gate = asyncio.Event()

    class Held(module.Peripheral):  # type: ignore[name-defined,misc]
        async def advertise(self, advert: bytes) -> None:
            if tried["advertise"] == 1:
                tried["advertise"] += 1
                await gate.wait()  # BlueZ has the call
                if then == "the call is refused":
                    raise Refused("org.bluez.Error.NotReady: Resource Not Ready")
                self.advertising = True
                return
            await super().advertise(advert)

    module.Peripheral = Held
    if lost == "powered off":
        word = types.SimpleNamespace(
            message_type=module.MessageType.SIGNAL,
            member="PropertiesChanged",
            body=[module.ADAPTER_IFACE, {"Powered": False}],
            path="/org/bluez/hci0",
        )
    else:
        word = types.SimpleNamespace(
            message_type=module.MessageType.SIGNAL,
            member="InterfacesRemoved",
            body=["/org/bluez/hci0", [module.ADAPTER_IFACE]],
            path="/",
        )

    async def go() -> tuple[Any, Any, Any]:
        built = module.BlueZRadio(scan=True)
        await built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None)
        try:
            await until_async(lambda: tried["advertise"] == 2, what="the mend's advert")
            built._signal(word)
            said = built.status()
            gate.set()
            await until_async(lambda: not built._lifecycle.locked(), what="the mend ended")
            after = built.status()
            await asyncio.sleep(2 * module.RETRY_S[0])
            return said, after, built.status()
        finally:
            await built.stop()

    said, after, later = on_its_own_clock(go())
    assert said.state in ("off", "missing"), said
    assert (after.state, after.detail) == (said.state, said.detail), (said, after)
    assert later.state == "ready" and tried["serve"] == 2, (later, tried)


def test_a_mend_cut_at_its_bound_after_bluez_said_bluetoothd_went_says_what_bluez_said(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A loss BlueZ reported during a mend stood only where the mend's call came back: one
    whose call never answered was cut at `BRING_UP_S`, and the cut wrote `off`, `BlueZ did not
    answer`, over the `missing`, `bluetoothd stopped` BlueZ had said meanwhile, with the wrong
    hint. The refuter's case: the mend's advert never answers, bluetoothd goes, and the cut
    must leave what BlueZ said, with the log saying the try was cut."""
    module, tried = bluez_with_parts(
        monkeypatch, refuse={"advertise": {1}}, hang={"advertise": {2}}
    )
    caplog.set_level(logging.WARNING, logger=module.log.name)
    gone = types.SimpleNamespace(
        message_type=module.MessageType.SIGNAL,
        member="NameOwnerChanged",
        body=[module.BLUEZ, ":1.4", ""],
        path="/org/freedesktop/DBus",
    )

    async def go() -> tuple[Any, Any]:
        built = module.BlueZRadio(scan=True)
        await built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None)
        try:
            await until_async(lambda: tried["advertise"] == 2, what="the mend's advert")
            built._signal(gone)
            said = built.status()
            await asyncio.sleep(module.BRING_UP_S + 1)
            return said, built.status()
        finally:
            await built.stop()

    said, later = on_its_own_clock(go())
    assert said.state == "missing", said
    assert (later.state, later.detail, later.hint) == (said.state, said.detail, said.hint), later
    cut = f"the try under way was cut at {module.BRING_UP_S:g} s"
    assert [r for r in caplog.records if cut in r.getMessage()], caplog.records


def test_stop_cancels_a_restart_bluez_holds_and_ends_within_the_services_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The radio's stop cancelled the watchdog and the advert's task, but not the restart that
    bluetoothd coming back starts, and then waited for the lock that restart held: for as long
    as BlueZ held its bring-up, past the bound the service's close gives a stop, which then
    went on without the radio's take-down. Here the restart's look at the adapter never
    answers: the stop must end within that bound, with every part down."""
    looks: list[str] = []

    async def probe(bus: Any, adapter: str) -> Any:
        looks.append(adapter)
        if len(looks) >= 2:
            await asyncio.Event().wait()
        return types.SimpleNamespace(
            state="ready", detail=f"{adapter} is up", hint=None, adapter=None
        )

    module, _tried = bluez_with_parts(monkeypatch)
    module.probe = probe

    def owner(old: str, new: str) -> Any:
        body = [module.BLUEZ, old, new]
        return types.SimpleNamespace(message_type="signal", member="NameOwnerChanged", body=body)

    async def go() -> tuple[bool, Any]:
        built = module.BlueZRadio(scan=True)
        await built.start(advert=b"", on_sighting=lambda s: None, on_link=lambda p, a: None)
        built._signal(owner(":1.4", ""))
        built._signal(owner("", ":1.9"))
        await until_async(lambda: len(looks) == 2, what="the restart looked again")
        try:
            async with asyncio.timeout(radio_side.CALL_S):
                await built.stop()
        except TimeoutError:
            return False, built.status()
        return True, built.status()

    ended, after = on_its_own_clock(go())
    assert ended, f"the stop still waited after CALL_S, {radio_side.CALL_S:g} s"
    assert after.state == "off" and not (after.scanning or after.advertising), after


async def test_closing_a_link_a_robot_opened_never_drops_one_this_robot_dialled_to_it() -> None:
    from roboglot.radio.bluez.core import ClientPipe

    built: Any = _bluez_radio()
    asked: list[str] = []

    class Peripheral:
        async def disconnect(self, device: str) -> None:
            asked.append(device)

    class Client:
        address = "11:22:33:44:55:66"

    built._peripheral = Peripheral()
    built._pipes = {ClientPipe(Client(), "rx", "tx", 20)}  # type: ignore[arg-type]
    built._disconnect("/org/bluez/hci0/dev_11_22_33_44_55_66")
    built._disconnect("/org/bluez/hci0/dev_AA_BB_CC_DD_EE_FF")
    await asyncio.sleep(0)
    assert asked == ["/org/bluez/hci0/dev_AA_BB_CC_DD_EE_FF"]
