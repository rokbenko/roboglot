"""Another process on this machine, for tests/test_lan_passport_browser.py: it announces passport
records on the loopback interface with the real python-zeroconf, prints `ready`, and withdraws
them when a line arrives on its stdin.

argv: name address[,address...] port beacon_id, repeated in groups of four. Each record gets a
server name of its own, since the library merges address records by server name."""

from __future__ import annotations

import sys

import zeroconf

from roboglot.lan.passports import PassportAnnouncement, announce_passport, passport_record


def main(args: list[str]) -> int:
    zc = zeroconf.Zeroconf(interfaces=["127.0.0.1"])
    done: list[PassportAnnouncement] = []
    try:
        for i in range(0, len(args), 4):
            name, addresses, port, beacon = args[i : i + 4]
            record = passport_record(
                instance=name,
                port=int(port),
                short_id="0123456789abcdef",
                digest="ab" * 8,
                beacon=beacon,
                addresses=addresses.split(","),
                host=f"{name}-host.local.",
            )
            done.append(announce_passport(record, zc=zc))
        print("ready", flush=True)
        sys.stdin.readline()
    finally:
        for announcement in done:
            try:
                announcement.close()
            except Exception as e:  # said to the test, which prints this output when it fails
                print(f"close failed: {e}", flush=True)
        zc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
