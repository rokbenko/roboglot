"""The LAN half of meeting: a browse that keeps every robot's passport record and finds one by the
beacon id its advert carries, through rotations and departures. zeroconf is a stand-in here, as
in test_lan.py; the records are the ones `passport_record` registers."""

from __future__ import annotations

import enum
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from roboglot.lan.lookup import LanRecord
from roboglot.lan.passports import PassportBrowser, passport_record, record_from_info
from roboglot.passport.beacon import SERVICE_TYPE, new_beacon_id

SHORT_ID = "0123456789abcdef"


class Change(enum.Enum):
    Added = 1
    Removed = 2
    Updated = 3


class Browser:
    def __init__(self, handlers: list[Any]) -> None:
        self.handlers = handlers
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class Zc:
    def __init__(self) -> None:
        self.infos: dict[str, Any] = {}
        self.closed = False

    def get_service_info(self, service_type: str, name: str, timeout: int = 0) -> Any:
        info = self.infos.get(name)
        if isinstance(info, Exception):
            raise info
        return info

    def close(self) -> None:
        self.closed = True


class Zeroconf:
    """The three names of the zeroconf module the browser uses."""

    ServiceStateChange = Change

    def __init__(self) -> None:
        self.browsers: list[Browser] = []
        self.made: list[Zc] = []

    def ServiceBrowser(self, zc: Any, service_type: str, handlers: list[Any]) -> Browser:
        assert service_type == SERVICE_TYPE
        browser = Browser(handlers)
        self.browsers.append(browser)
        return browser

    def Zeroconf(self) -> Zc:
        self.made.append(Zc())
        return self.made[-1]


def announce(
    zc: Zc, name: str, beacon: str | None, *, address: str = "192.0.2.7", short_id: str = SHORT_ID
) -> str:
    record = passport_record(
        instance=name,
        port=8790,
        short_id=short_id,
        digest="ab" * 8,
        beacon=beacon,
        host="robot.local.",
        addresses=[address],
    )
    zc.infos[record.name] = record
    return record.name


def changed(module: Zeroconf, name: str, change: Change) -> None:
    for handler in module.browsers[-1].handlers:
        handler(zeroconf=None, service_type=SERVICE_TYPE, name=name, state_change=change)


def test_a_robot_announced_is_found_by_the_beacon_id_it_advertises() -> None:
    module, zc = Zeroconf(), Zc()
    browser = PassportBrowser(zc=zc, zeroconf=module).start()
    beacon = new_beacon_id()
    name = announce(zc, "courier", beacon)
    assert browser.lookup(beacon) is None
    changed(module, name, Change.Added)
    assert browser.lookup(beacon) == LanRecord("192.0.2.7", 8790, SHORT_ID, beacon)
    assert browser.lookup(new_beacon_id()) is None
    assert browser.records() == [LanRecord("192.0.2.7", 8790, SHORT_ID, beacon)]


def test_a_rotation_replaces_the_record_and_a_departure_drops_it() -> None:
    module, zc = Zeroconf(), Zc()
    browser = PassportBrowser(zc=zc, zeroconf=module).start()
    first, second = new_beacon_id(), new_beacon_id()
    name = announce(zc, "courier", first)
    changed(module, name, Change.Added)
    announce(zc, "courier", second)
    changed(module, name, Change.Updated)
    assert browser.lookup(first) is None
    found = browser.lookup(second)
    assert found is not None and found.short_id == SHORT_ID
    changed(module, name, Change.Removed)
    assert browser.lookup(second) is None and browser.records() == []


def test_a_record_with_no_beacon_id_or_that_will_not_resolve_is_no_robot_found() -> None:
    module, zc = Zeroconf(), Zc()
    browser = PassportBrowser(zc=zc, zeroconf=module).start()
    changed(module, announce(zc, "quiet", None), Change.Added)
    zc.infos["broken._robot-passport._tcp.local."] = OSError("no answer")
    changed(module, "broken._robot-passport._tcp.local.", Change.Added)
    changed(module, "gone._robot-passport._tcp.local.", Change.Added)
    assert browser.records() == []
    # a robot that stops carrying a beacon id loses the record it had
    beacon = new_beacon_id()
    name = announce(zc, "courier", beacon)
    changed(module, name, Change.Added)
    announce(zc, "courier", None)
    changed(module, name, Change.Updated)
    assert browser.lookup(beacon) is None


def test_an_ipv6_only_robot_is_reached_at_its_address_and_the_table_stays_bounded() -> None:
    module, zc = Zeroconf(), Zc()
    browser = PassportBrowser(zc=zc, zeroconf=module, max_records=3).start()
    beacon = new_beacon_id()
    changed(module, announce(zc, "six", beacon, address="2001:db8::7"), Change.Added)
    found = browser.lookup(beacon)
    assert found is not None and found.host == "2001:db8::7"
    for i in range(10):
        changed(
            module, announce(zc, f"robot{i}", new_beacon_id(), short_id=f"{i:016x}"), Change.Added
        )
    assert len(browser.records()) == 3


def test_closing_cancels_the_browse_and_closes_a_zeroconf_it_made() -> None:
    module = Zeroconf()
    browser = PassportBrowser(zeroconf=module).start()
    browser.close()
    assert module.browsers[-1].cancelled and module.made[-1].closed
    given = Zc()
    kept = PassportBrowser(zc=given, zeroconf=module).start()
    kept.close()
    assert not given.closed


def test_the_status_says_how_many_lan_records_name_only_an_address_no_robot_can_be_at() -> None:
    """A record naming only an unspecified or a multicast address is passed over, and nothing
    said so: the robot's status showed no record and no reason. It counts each such record now,
    once however often it is announced again, and no more once it is withdrawn or named a real
    address. The status is the radio's part of status.json, on a robot with no radio."""
    from roboglot.onboard.radio_side import DnsSdLan, RadioSide
    from roboglot.radio import NoRadio

    module, zc = Zeroconf(), Zc()
    browser = PassportBrowser(zc=zc, zeroconf=module).start()
    side = RadioSide(
        NoRadio(),
        lan=DnsSdLan(instance="duck-01", browser=browser),
        server_host="127.0.0.1",
        record_host="",
    )
    assert side.status()["lan_passed_over"] == 0
    unspecified = announce(zc, "a", new_beacon_id(), address="0.0.0.0")
    multicast = announce(zc, "b", new_beacon_id(), address="224.0.0.251")
    real = announce(zc, "c", new_beacon_id())
    for name in (unspecified, multicast, real, unspecified):
        changed(module, name, Change.Added if name != unspecified else Change.Updated)
    assert side.status()["lan_passed_over"] == 2
    changed(module, multicast, Change.Removed)
    announce(zc, "a", new_beacon_id(), address="192.0.2.9")
    changed(module, unspecified, Change.Updated)
    assert side.status()["lan_passed_over"] == 0
    # a robot on the sim board has no such count
    bare = RadioSide(NoRadio(), lan=None, server_host="127.0.0.1", record_host="")
    assert "lan_passed_over" not in bare.status()


class NonUniqueNameException(Exception):
    """python-zeroconf's refusal of a name another host on the LAN already announces."""


def test_a_lan_record_that_cannot_be_announced_says_why_once_and_again_when_the_reason_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DnsSdLan.publish` swallowed what registering raised, with no line in the service's log,
    and the robot publishes again at every beacon rotation, so a robot whose name another host
    holds was off the LAN with nothing to say why. It says so once a reason, again when the
    reason changes, and afresh after a record that registered. Zeroconf is a stand-in module
    whose `register_service` raises what the test sets."""
    from roboglot.lan import passports
    from roboglot.onboard.radio_side import DnsSdLan

    failing: list[BaseException | None] = []

    class Registrar:
        def __init__(self) -> None:
            self.closed = False

        def register_service(self, info: Any) -> None:
            if failing[0] is not None:
                raise failing[0]

        def unregister_service(self, info: Any) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    module = SimpleNamespace(
        Zeroconf=Registrar, ServiceInfo=lambda kind, name, **kw: SimpleNamespace(name=name)
    )
    monkeypatch.setattr(passports, "require_zeroconf", lambda _what: module)
    lines: list[str] = []
    lan = DnsSdLan(instance="jetson-01", log=lines.append)
    txt = {"id": SHORT_ID, "sha": "ab" * 32, "bt": new_beacon_id()}
    taken = NonUniqueNameException("jetson-01._robot-passport._tcp.local. is taken")
    for reason in (taken, taken, OSError("no network yet"), None, taken):
        failing[:] = [reason]
        assert lan.publish(txt, host="", port=8790) is (reason is None)
    said = "radio: the LAN record was not announced: "
    assert lines == [
        said + "NonUniqueNameException: jetson-01._robot-passport._tcp.local. is taken",
        said + "OSError: no network yet",
        said + "NonUniqueNameException: jetson-01._robot-passport._tcp.local. is taken",
    ]
    lan.close()


def test_record_from_info_needs_the_version_two_fields() -> None:
    beacon = new_beacon_id()
    record = passport_record(
        instance="x",
        port=1,
        short_id=SHORT_ID,
        digest="ab" * 8,
        beacon=beacon,
        addresses=["10.0.0.9"],
    )
    assert record_from_info(record) == LanRecord("10.0.0.9", 1, SHORT_ID, beacon)
    old = passport_record(
        instance="x", port=1, short_id=SHORT_ID, digest="ab" * 8, addresses=["10.0.0.9"]
    )
    assert record_from_info(old) is None


@pytest.mark.parametrize(
    "nowhere",
    ["0.0.0.0", "::", "224.0.0.251", "ff02::fb", "::ffff:0.0.0.0", "::ffff:224.0.0.251"],
)
def test_a_record_naming_only_an_address_no_robot_can_be_at_is_no_robot_found(
    nowhere: str,
) -> None:
    """An unspecified or a multicast address is no robot's, and a record naming one aimed the
    signed hello wherever such a post goes. A record that names a real address beside one is
    read at the real one. An IPv4 address written as IPv6 is the address it maps, which
    Python 3.11's `ipaddress` does not look through by itself."""

    def record(*addresses: str) -> Any:
        return passport_record(
            instance="x",
            port=1,
            short_id=SHORT_ID,
            digest="ab" * 8,
            beacon=new_beacon_id(),
            addresses=list(addresses),
        )

    assert record_from_info(record(nowhere)) is None
    found = record_from_info(record(nowhere, "10.0.0.9"))
    assert found is not None and found.host == "10.0.0.9"
    assert nowhere not in found.addresses


# ── loopback: only a record this process announced ─────────────────────────────────────────


class Registrar:
    """Stands in for `zeroconf.Zeroconf` where a record is announced, with the record itself as
    its `ServiceInfo` (`info_factory=lambda r: r`)."""

    def __init__(self) -> None:
        self.registered: list[Any] = []

    def register_service(self, info: Any) -> None:
        self.registered.append(info)

    def unregister_service(self, info: Any) -> None:
        if info in self.registered:
            self.registered.remove(info)

    def close(self) -> None:
        pass


def lan_record(address: str, *, instance: str = "courier", port: int = 8790) -> Any:
    return passport_record(
        instance=instance,
        port=port,
        short_id=SHORT_ID,
        digest="ab" * 8,
        beacon=new_beacon_id(),
        host="robot.local.",
        addresses=[address],
    )


def announced_here(record: Any) -> Any:
    from roboglot.lan.passports import announce_passport

    return announce_passport(record, zc=Registrar(), info_factory=lambda r: r)


LOOPBACKS = ["127.0.0.1", "127.8.9.10", "::1", "::ffff:127.0.0.1", "::ffff:127.255.0.1"]


@pytest.mark.parametrize("loopback", LOOPBACKS)
def test_a_loopback_record_this_process_did_not_announce_is_dropped(loopback: str) -> None:
    """A record from another machine that named a loopback address made this robot post its
    signed hello to a service of its own machine, whatever listened there. Only a record this
    process announced may lead to loopback now; a record naming a real address beside one is
    read at the real one, and the browse counts a record left with nothing as passed over."""
    assert record_from_info(lan_record(loopback)) is None
    found = record_from_info(replace(lan_record(loopback), addresses=(loopback, "10.0.0.9")))
    assert found is not None and found.host == "10.0.0.9"
    assert loopback not in found.addresses
    module, zc = Zeroconf(), Zc()
    browser = PassportBrowser(zc=zc, zeroconf=module).start()
    name = lan_record(loopback).name
    zc.infos[name] = lan_record(loopback)
    changed(module, name, Change.Added)
    assert browser.records() == [] and browser.passed_over() == 1


def test_a_loopback_record_named_as_one_this_process_announced_is_dropped_elsewhere() -> None:
    """The instance name is the one thing a record says that another host can copy freely. A
    loopback record that takes the name of one this process announced, at another loopback
    address or on another port, is still somebody else's, and is dropped. Only the very name,
    address and port this process announced lead to it, an IPv4 address written as IPv6
    among them."""
    ours = lan_record("127.0.0.1")
    announcement = announced_here(ours)
    try:
        assert record_from_info(lan_record("127.0.0.2")) is None
        assert record_from_info(lan_record("::1")) is None
        assert record_from_info(lan_record("127.0.0.1", port=8791)) is None
        assert record_from_info(lan_record("127.0.0.1", instance="courier-2")) is None
        found = record_from_info(lan_record("127.0.0.1"))
        assert found is not None and (found.host, found.port) == ("127.0.0.1", 8790)
        mapped = record_from_info(lan_record("::ffff:127.0.0.1"))
        assert mapped is not None and mapped.port == 8790
    finally:
        announcement.close()


def test_a_robot_announced_and_browsed_by_this_process_on_loopback_keeps_meeting() -> None:
    """Two robots in one process on one machine meet over loopback, as the suite's test of the
    real library does: a browse finds the record this process announced at 127.0.0.1, by its
    beacon id, as it did before loopback records from elsewhere were dropped."""
    record = lan_record("127.0.0.1")
    announcement = announced_here(record)
    try:
        module, zc = Zeroconf(), Zc()
        browser = PassportBrowser(zc=zc, zeroconf=module).start()
        zc.infos[record.name] = record
        changed(module, record.name, Change.Added)
        beacon = record.properties["bt"]
        assert browser.lookup(beacon) == LanRecord("127.0.0.1", 8790, SHORT_ID, beacon)
        assert browser.passed_over() == 0
    finally:
        announcement.close()


def test_a_loopback_record_withdrawn_by_this_process_is_dropped_from_then_on() -> None:
    """A record this process announced and then withdrew is no longer its own: another process
    or host may announce the same name, address and port next, so once `close()` has run the
    record is dropped like any other loopback record, and closing twice changes nothing."""
    record = lan_record("127.0.0.1")
    announcement = announced_here(record)
    assert record_from_info(record) is not None
    announcement.close()
    assert record_from_info(record) is None
    announcement.close()
    assert record_from_info(record) is None
    # two announcements of one record: withdrawing one leaves the other's
    first, second = announced_here(record), announced_here(record)
    first.close()
    assert record_from_info(record) is not None
    second.close()
    assert record_from_info(record) is None


@pytest.mark.parametrize("link_local", ["169.254.10.20", "fe80::1c2b:3aff:fe4d:5e6f"])
def test_a_link_local_record_is_kept(link_local: str) -> None:
    """The owner chose to keep link-local records, for robots on a cable with no DHCP: a record
    that names a link-local address is read as before, wherever it came from."""
    found = record_from_info(lan_record(link_local))
    assert found is not None and found.host == link_local


def test_without_zeroconf_installed_the_browser_names_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from roboglot.lan import LanNotInstalled

    monkeypatch.setitem(sys.modules, "zeroconf", None)
    with pytest.raises(LanNotInstalled):
        PassportBrowser().start()


def test_with_real_zeroconf_a_robot_announced_on_loopback_is_found_by_its_beacon_id() -> None:
    """The library itself, where the onboard extra installed it: one robot announced and found
    again on the loopback interface, with no network beyond this machine."""
    zeroconf = pytest.importorskip("zeroconf", reason="the onboard and lan extras install it")
    import time

    from roboglot.lan.passports import announce_passport

    zc = zeroconf.Zeroconf(interfaces=["127.0.0.1"])
    browser = PassportBrowser(zc=zc).start()
    beacon = new_beacon_id()
    record = passport_record(
        instance="loopback-robot",
        port=8790,
        short_id=SHORT_ID,
        digest="ab" * 8,
        beacon=beacon,
        addresses=["127.0.0.1"],
    )
    announcement = announce_passport(record, zc=zc)
    try:
        deadline = time.monotonic() + 10
        while browser.lookup(beacon) is None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert browser.lookup(beacon) == LanRecord("127.0.0.1", 8790, SHORT_ID, beacon)
    finally:
        announcement.close()
        browser.close()
        zc.close()


def test_with_real_zeroconf_another_process_loopback_record_is_dropped_and_ours_kept() -> None:
    """The library itself, with another process on this machine as the stranger, since one
    process alone cannot show that a record it did not announce is dropped. The other process
    (tests/lan_announcer.py) announces `stranger` at 127.0.0.1:8791 and `mixed` at 127.0.0.1 and
    192.0.2.7 on 8792. This one announces `ours` at 127.0.0.1:8790 through a Zeroconf of its
    own and browses through another, as a robot's service does. The browse keeps ours, drops
    the stranger and counts it, and reads `mixed` at 192.0.2.7 alone. Nothing leaves the
    loopback interface. It waits for what it asserts, up to a minute, and no more."""
    zeroconf = pytest.importorskip("zeroconf", reason="the onboard and lan extras install it")
    import subprocess
    import sys
    import time
    from pathlib import Path

    from roboglot.lan.passports import announce_passport

    stranger, mixed, ours = new_beacon_id(), new_beacon_id(), new_beacon_id()
    announcer = Path(__file__).with_name("lan_announcer.py")
    groups = ["stranger", "127.0.0.1", "8791", stranger, "mixed", "127.0.0.1,192.0.2.7", "8792"]
    child = subprocess.Popen(
        [sys.executable, "-X", "utf8", str(announcer), *groups, mixed],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    zc_browse = zeroconf.Zeroconf(interfaces=["127.0.0.1"])
    zc_announce = zeroconf.Zeroconf(interfaces=["127.0.0.1"])
    browser = PassportBrowser(zc=zc_browse).start()
    record = passport_record(
        instance="ours",
        port=8790,
        short_id=SHORT_ID,
        digest="ab" * 8,
        beacon=ours,
        addresses=["127.0.0.1"],
        host="ours-host.local.",
    )
    announcement = announce_passport(record, zc=zc_announce)
    out = b""
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not (
            browser.lookup(ours) and browser.lookup(mixed) and browser.passed_over() >= 1
        ):
            time.sleep(0.1)
        seen = (browser.lookup(ours), browser.lookup(mixed), browser.lookup(stranger))
        passed = browser.passed_over()
    finally:
        announcement.close()
        browser.close()
        zc_announce.close()
        zc_browse.close()
        try:
            out, _ = child.communicate(b"\n", timeout=60)
        except subprocess.TimeoutExpired:
            child.kill()
            out, _ = child.communicate()
    said = out.decode("utf-8", "replace")
    assert seen[0] is not None and seen[0].host == "127.0.0.1", (seen, said)
    assert seen[1] is not None and seen[1].host == "192.0.2.7", (seen, said)
    assert "127.0.0.1" not in seen[1].addresses
    assert seen[2] is None and passed == 1, (seen, passed, said)
