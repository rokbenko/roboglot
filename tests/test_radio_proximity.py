"""Proximity on a clock the test turns: near after a held median at the threshold, far after a
held one below the hysteresis, or silence, or a lost link; and the table that never grows past
its bound. Every threshold and hold is read off `ProximityPolicy`."""

from __future__ import annotations

import math

import pytest

from roboglot.radio import Sighting
from roboglot.radio.proximity import ProximityEvent, ProximityPolicy, Tracker

POLICY = ProximityPolicy()
PEER = "00112233aabbccdd"
STEP = 0.2  # five adverts a second, as the sim and a BLE advertiser at 200 ms send


def heard(at: float, rssi: float, beacon: str = PEER, flags: int = 3) -> Sighting:
    return Sighting(beacon, flags, rssi, "sim:peer", at)


def feed(
    tracker: Tracker, start: float, until: float, rssi: float, beacon: str = PEER
) -> list[ProximityEvent]:
    events: list[ProximityEvent] = []
    t = start
    while t <= until + 1e-9:
        events += tracker.observe(heard(t, rssi, beacon))
        events += tracker.tick(t)
        t = round(t + STEP, 6)
    return events


def kinds(events: list[ProximityEvent]) -> list[str]:
    return [e.kind for e in events]


def test_the_thresholds_are_the_model_at_the_meeting_distance() -> None:
    assert POLICY.near_dbm == pytest.approx(
        POLICY.rssi_at_1m - 10 * POLICY.path_loss_n * math.log10(POLICY.meet_within_m)
    )
    assert POLICY.far_dbm == POLICY.near_dbm - POLICY.hysteresis_db
    assert POLICY.metres(POLICY.near_dbm) == pytest.approx(POLICY.meet_within_m)
    assert POLICY.metres(POLICY.rssi_at_1m) == pytest.approx(1.0)
    # the plan's figures, which the docs quote: 2 m at -59 dBm and n 2.2
    assert round(POLICY.near_dbm, 1) == -65.6 and round(POLICY.far_dbm, 1) == -71.6


def test_a_robot_is_near_once_its_median_has_held_at_the_threshold_long_enough() -> None:
    tracker = Tracker(POLICY)
    events = feed(tracker, 0.0, POLICY.near_hold_s - STEP, POLICY.near_dbm + 1)
    assert kinds(events) == ["seen"]
    assert not tracker.is_near(PEER)
    events = feed(tracker, POLICY.near_hold_s, POLICY.near_hold_s + 2 * STEP, POLICY.near_dbm + 1)
    near = [e for e in events if e.kind == "near"]
    assert len(near) == 1 and tracker.is_near(PEER)
    assert f">= {POLICY.near_dbm:.1f} dBm" in near[0].reason
    assert near[0].metres is not None and near[0].metres < POLICY.meet_within_m


def test_one_loud_advert_is_not_near_and_one_deep_dip_is_not_far() -> None:
    tracker = Tracker(POLICY)
    tracker.observe(heard(0.0, -30.0))
    assert tracker.tick(POLICY.near_hold_s * 3) == [] and not tracker.is_near(PEER)
    tracker = Tracker(POLICY)
    feed(tracker, 0.0, POLICY.near_hold_s + 1, POLICY.near_dbm + 3)
    assert tracker.is_near(PEER)
    start = POLICY.near_hold_s + 1 + STEP
    # one advert in three, one advertising channel of three, lost in a 30 dB multipath dip,
    # for longer than far takes: a median does not move, where a mean would fall past far
    t, events = start, []
    while t < start + POLICY.window_s + POLICY.far_hold_s * 2:
        dip = round((t - start) / STEP) % 3 == 0
        events += tracker.observe(heard(t, POLICY.near_dbm + 3 - (30 if dip else 0)))
        events += tracker.tick(t)
        t = round(t + STEP, 6)
    assert "far" not in kinds(events) and tracker.is_near(PEER)


def test_far_takes_the_hysteresis_held_for_the_far_hold() -> None:
    tracker = Tracker(POLICY)
    feed(tracker, 0.0, 2.0, POLICY.near_dbm + 2)
    assert tracker.is_near(PEER)
    # between the two thresholds: neither near nor far changes
    events = feed(tracker, 2.2, 2.2 + POLICY.far_hold_s * 2, POLICY.far_dbm + 1)
    assert "far" not in kinds(events) and tracker.is_near(PEER)
    start = 2.2 + POLICY.far_hold_s * 2 + STEP
    weak = POLICY.far_dbm - 1
    events = feed(tracker, start, start + POLICY.window_s + POLICY.far_hold_s + 1, weak)
    far = [e for e in events if e.kind == "far"]
    assert len(far) == 1 and far[0].reason.startswith("weak:")
    # the median has to have been weak for the whole hold, so far comes after it, not before
    assert far[0].at - start >= POLICY.far_hold_s


def test_a_robot_unheard_for_the_stale_time_is_far_unless_a_link_holds_it() -> None:
    tracker = Tracker(POLICY)
    feed(tracker, 0.0, 2.0, POLICY.near_dbm + 2)
    assert tracker.tick(2.0 + POLICY.stale_s - STEP) == []
    events = tracker.tick(2.0 + POLICY.stale_s + STEP)
    assert kinds(events) == ["far"] and events[0].reason.startswith("stale:")
    held = Tracker(POLICY)
    feed(held, 0.0, 2.0, POLICY.near_dbm + 2)
    held.hold(PEER, 2.0)
    assert held.tick(2.0 + POLICY.stale_s * 3) == [] and held.is_near(PEER)
    # a hold keeps silence from meaning far, never quiet adverts
    events = feed(held, 30.0, 30.0 + POLICY.window_s + POLICY.far_hold_s + 1, POLICY.far_dbm - 2)
    assert "far" in kinds(events)


def test_a_lost_link_is_far_at_once_and_a_closed_one_changes_nothing() -> None:
    tracker = Tracker(POLICY)
    feed(tracker, 0.0, 2.0, POLICY.near_dbm + 2)
    tracker.hold(PEER, 2.0)
    assert tracker.release(PEER, 2.1, lost=False) == [] and tracker.is_near(PEER)
    tracker.hold(PEER, 2.2)
    events = tracker.release(PEER, 2.3, lost=True)
    assert kinds(events) == ["far"] and events[0].reason == "link lost"
    assert tracker.release("ffffffffffffffff", 2.4, lost=True) == []


def test_a_suspended_tracker_lets_no_time_pass() -> None:
    tracker = Tracker(POLICY)
    feed(tracker, 0.0, 2.0, POLICY.near_dbm + 2)
    tracker.suspend(2.0)
    assert tracker.suspended and tracker.tick(500.0) == []
    tracker.resume(500.0)
    assert not tracker.suspended
    # as if it were still 2.0: no staler than then, and stale once the stale time passes after
    assert tracker.tick(500.0 + STEP) == []
    events = tracker.tick(500.0 + POLICY.stale_s + STEP)
    assert kinds(events) == ["far"]


def test_heard_answers_for_recent_adverts_and_open_links() -> None:
    tracker = Tracker(POLICY)
    tracker.observe(heard(10.0, -80.0))
    assert tracker.heard(PEER, within_s=8, now=17.9)
    assert not tracker.heard(PEER, within_s=8, now=18.1)
    tracker.hold(PEER, 18.1)
    assert tracker.heard(PEER, within_s=8, now=40.0)
    assert not tracker.heard("ffffffffffffffff", within_s=8, now=10.0)


def test_seen_is_said_when_first_heard_and_again_now_and_then() -> None:
    tracker = Tracker(POLICY)
    events = feed(tracker, 0.0, POLICY.seen_every_s * 2.5, POLICY.far_dbm - 10)
    seen = [e for e in events if e.kind == "seen"]
    assert [e.reason for e in seen] == ["first heard", "still heard", "still heard"]


def test_its_own_beacon_and_a_strength_that_is_no_number_are_never_peers() -> None:
    tracker = Tracker(POLICY, me=PEER)
    assert tracker.observe(heard(0.0, -40.0)) == []
    assert tracker.observe(heard(0.0, math.nan, "ffffffffffffffff")) == []
    assert tracker.peers(0.0) == []


def test_the_table_stays_bounded_and_a_quiet_flood_never_pushes_out_a_robot_that_is_near() -> None:
    tracker = Tracker(POLICY, max_peers=8)
    feed(tracker, 0.0, 2.0, POLICY.near_dbm + 3)
    assert tracker.is_near(PEER)
    for i in range(100):
        tracker.observe(heard(3.0 + i * 0.01, -90.0, f"{i:016x}"))
    assert len(tracker.peers(5.0)) == 8 and tracker.is_near(PEER)


def test_a_loud_robot_heard_while_the_table_is_full_takes_the_place_of_one_heard_least() -> None:
    """A radio loud enough to read as near, which any sender can be, could fill the table with
    made-up beacon ids, and a robot heard after that was not tracked at all until they went:
    the table made room only from robots neither near nor held. Here the table is full of
    robots near: a loud robot heard now must be tracked in the place of the one heard least
    over the window, which goes far and says why. A robot held by a link never goes, nor one
    in the table for less time than coming near takes. A table with no robot to spare, every
    one held, still takes no more."""
    full = Tracker(POLICY, max_peers=3)
    for start, beacon in ((0.0, "aa" * 8), (2.2, "bb" * 8), (4.4, "dd" * 8)):
        feed(full, start, start + 2.0, POLICY.near_dbm + 3, beacon)
    assert all(full.is_near(b) for b in ("aa" * 8, "bb" * 8, "dd" * 8))
    full.hold("aa" * 8, 6.4)  # heard least, and held: it stays
    events = full.observe(heard(7.0, -40.0, "cc" * 8))
    assert [(e.kind, e.beacon_id) for e in events] == [("far", "bb" * 8), ("seen", "cc" * 8)]
    assert events[0].reason == "forgotten: heard 2 times in 3 s, the least of a full table"
    assert {p.beacon_id for p in full.peers(7.0)} == {"aa" * 8, "cc" * 8, "dd" * 8}
    assert not full.is_near("bb" * 8)
    # dd, heard most and only lately come, and cc, just come: neither makes way
    assert full.observe(heard(7.1, -40.0, "ee" * 8)) == []
    held = Tracker(POLICY, max_peers=2)
    for beacon in ("aa" * 8, "bb" * 8):
        feed(held, 0.0, 2.0, POLICY.near_dbm + 3, beacon)
        held.hold(beacon, 2.0)
    assert held.observe(heard(3.0, -40.0, "cc" * 8)) == []
    assert {p.beacon_id for p in held.peers(3.0)} == {"aa" * 8, "bb" * 8}


def flood_near(tracker: Tracker, ids: list[str], period: float, until: float) -> float:
    """Every id in `ids` heard loud, round robin, each once a `period`, from 0 to `until`: the
    time it got to."""
    t, step = 0.0, period / len(ids)
    while t < until:
        for i, beacon in enumerate(ids):
            tracker.observe(heard(t + i * step, POLICY.near_dbm + POLICY.hysteresis_db, beacon))
        t += period
    return t


@pytest.mark.parametrize("period_in_holds", [0.5, 0.25])
def test_a_robot_heard_more_often_than_any_made_up_id_comes_near_and_stays_near_while_they_go_on(
    period_in_holds: float,
) -> None:
    """With a full table of made-up ids near that go on being heard, a robot that took the
    place of one was itself pushed out by that id's next advert, as the robot heard longest
    ago of the only robots neither near nor held, and so on, so it never had the adverts to
    come near. As many made-up ids as the table holds are heard here, each once a
    `period_in_holds` of the near hold, and a real robot ten times as often: it must come near
    within ten near holds, and still be near and in the table at their end."""
    tracker = Tracker(POLICY)
    ids = [f"{i:016x}" for i in range(tracker.max_peers)]
    period = period_in_holds * POLICY.near_hold_s
    t = flood_near(tracker, ids, period, until=4 * POLICY.near_hold_s + POLICY.window_s)
    assert all(tracker.is_near(b) for b in ids)
    real, real_every, step = "feedfacecafebeef", period / 10, period / len(ids)
    next_real, end, came_near = t, t + 10 * POLICY.near_hold_s, False
    while t < end:
        for i, beacon in enumerate(ids):
            at = t + i * step
            while next_real <= at:
                loud = POLICY.near_dbm + POLICY.hysteresis_db
                events = tracker.observe(heard(next_real, loud, real))
                came_near |= any(e.kind == "near" and e.beacon_id == real for e in events)
                next_real += real_every
            tracker.observe(heard(at, POLICY.near_dbm + POLICY.hysteresis_db, beacon))
        t += period
    assert came_near and tracker.is_near(real), real in {p.beacon_id for p in tracker.peers(t)}


class Counted(int):
    """A count of samples that counts each comparison made with it, so a test can count the
    work that ranking a table takes, whatever the machine's speed."""

    compared = 0

    def _count(self) -> None:
        Counted.compared += 1

    def __lt__(self, other: object) -> bool:
        self._count()
        return int(self) < other  # type: ignore[operator]

    def __le__(self, other: object) -> bool:
        self._count()
        return int(self) <= other  # type: ignore[operator]

    def __gt__(self, other: object) -> bool:
        self._count()
        return int(self) > other  # type: ignore[operator]

    def __ge__(self, other: object) -> bool:
        self._count()
        return int(self) >= other  # type: ignore[operator]

    def __eq__(self, other: object) -> bool:
        self._count()
        return int(self) == other

    __hash__ = int.__hash__


def work_per_fresh_loud_id(max_peers: int, fresh: int) -> tuple[float, float, float]:
    """A table of `max_peers` full of made-up ids near, each heard `max_samples` times in the
    window and past its grace, then `fresh` ids new to it, loud: per new id, how many times
    `keep` was asked, how many robots' samples were counted, and how many comparisons the
    counts took."""
    asked = [0]

    def keep(beacon: str) -> bool:
        asked[0] += 1
        return False

    table = Tracker(POLICY, max_peers=max_peers, keep=keep)
    ids = [f"{k:016x}" for k in range(max_peers)]
    period, t = POLICY.window_s / POLICY.max_samples, 0.0
    for _ in range(int((POLICY.near_hold_s + 2 * POLICY.window_s) / period) + 1):
        for k, beacon in enumerate(ids):
            table.observe(heard(t + k * period / max_peers, POLICY.near_dbm + 6, beacon))
        t += period
    assert all(table.is_near(b) for b in ids)
    counted = [0]
    real = table._heard

    def heard_counted(times: list[float], now: float) -> int:
        counted[0] += 1
        return Counted(real(times, now))

    table._heard = heard_counted  # type: ignore[method-assign]
    asked[0], Counted.compared = 0, 0
    for c in range(fresh):
        table.observe(heard(t + c * period, POLICY.near_dbm + 6, f"{2**40 + c:016x}"))
    return asked[0] / fresh, counted[0] / fresh, Counted.compared / fresh


def test_making_room_in_a_full_table_reads_each_robot_once_and_asks_keep_of_the_one_that_goes() -> (
    None
):
    """Making room asked `keep`, which takes the planner's lock, of every robot in the table,
    and for each one counted every other robot heard at least as often: the square of the
    table for each new id, which any sender can send, on the loop that also runs the links,
    the dials and the service's tick. Counted here by the work, not the clock: `keep` must be
    asked once for a new id when nobody is kept, each robot's samples counted once, and the
    comparisons must grow with the table, not with its square: four times the table, at most
    twice four times the comparisons, where the square gives sixteen."""
    fresh = 16
    small_keep, small_read, small_compared = work_per_fresh_loud_id(64, fresh)
    keep_asked, read, compared = work_per_fresh_loud_id(256, fresh)
    assert small_keep == keep_asked == 1, (small_keep, keep_asked)
    assert small_read <= 64 + 1 and read <= 256 + 1, (small_read, read)
    assert compared / small_compared < 2 * 256 / 64, (small_compared, compared)


def test_a_robots_count_after_a_dial_pause_is_the_count_each_sample_gives() -> None:
    """Making room counted a robot's samples by halving on their times, which is right only
    while they are in time order, and `resume` moves the older ones on by the pause past the
    adverts heard before the next tick told it. A robot heard every sixteenth of a second for
    two, paused for a dial eight, and heard three times before the resume: over the next two
    windows the count must be the one testing each sample gives, and nothing in the tracker
    may rely on the samples' order."""
    tracker = Tracker(POLICY)
    loud = POLICY.near_dbm + POLICY.hysteresis_db
    t = 0.0
    while t < 2.0:
        tracker.observe(heard(t, loud))
        t += 0.125
    tracker.suspend(2.0)
    for at in (9.5, 9.625, 9.75):
        tracker.observe(heard(at, loud))
    tracker.resume(10.0)
    samples = tracker._peers[PEER].samples
    times = [at for at, _r in samples]
    assert times != sorted(times), "the pause left them in order: nothing tested"
    wrong = []
    for k in range(int(2 * POLICY.window_s * 16)):
        now = 10.0 + k / 16
        truly = sum(1 for at in times if now - at <= POLICY.window_s)
        if tracker._heard(samples, now) != truly:
            wrong.append((now, tracker._heard(samples, now), truly))
    assert wrong == [], wrong[:5]


def test_a_full_table_after_a_dial_pause_pushes_out_the_robot_truly_heard_least() -> None:
    """In a table of two, robot a goes through the dial pause above, and robot b, as long in
    the table and near too, is heard every three quarters of a second throughout. A loud
    newcomer at each sixteenth over the next three seconds must push out the robot heard fewer
    times in the window, as testing each sample counts them, and its line must give that count:
    halving over a's moved samples counted it 5 where it was heard 3, and pushed out b."""
    loud = POLICY.near_dbm + POLICY.hysteresis_db
    a, b, c = "a" * 16, "b" * 16, "c" * 16
    wrong = []
    for k in range(3 * 16):
        tracker = Tracker(POLICY, max_peers=2)
        for t in (0.0, 0.75, 1.5):
            tracker.observe(heard(t, loud, b))
        t = 0.0
        while t < 2.0:
            tracker.observe(heard(t, loud, a))
            t += 0.125
        tracker.suspend(2.0)
        for at in (9.5, 9.625, 9.75):
            tracker.observe(heard(at, loud, a))
        tracker.resume(10.0)
        now, t = 10.0 + k / 16, 10.0
        while t <= now:
            tracker.observe(heard(t, loud, b))
            t += 0.75
        counts = {
            beacon: sum(
                1 for at, _r in tracker._peers[beacon].samples if now - at <= POLICY.window_s
            )
            for beacon in (a, b)
        }
        events = tracker.observe(heard(now, loud, c))
        gone = [e for e in events if e.kind == "far"]
        if not gone:
            continue  # a tie of the most heard keeps both, by the rule a newcomer meets
        least = min(counts.values())
        said = f"forgotten: heard {counts[gone[0].beacon_id]} times"
        if counts[gone[0].beacon_id] != least or not gone[0].reason.startswith(said):
            wrong.append((now, counts, gone[0].beacon_id, gone[0].reason))
    assert wrong == [], wrong[:3]


def test_a_table_of_no_places_refuses_each_robot_as_main_does() -> None:
    """`Tracker(max_peers=0)` builds a table that is also full, and its first new robot raised
    ValueError from `max()` of nothing, out of `observe` on the radio's loop. As on main, such
    a table is built and refuses each robot, loud or quiet, with no events and nothing tracked;
    a table of one place still takes one."""
    for size in (0, -1):
        table = Tracker(POLICY, max_peers=size)
        for rssi in (-40.0, -90.0):
            assert table.observe(heard(0.0, rssi)) == []
        assert table.peers(0.0) == []
    one = Tracker(POLICY, max_peers=1)
    assert one.observe(heard(0.0, -40.0)) and {p.beacon_id for p in one.peers(0.0)} == {PEER}


def test_a_robot_forgotten_and_heard_again_takes_no_place_from_one_heard_more_often() -> None:
    """A made-up id pushed out of a full table, heard again, could push out whichever robot
    the table could spare, a real one heard far more often included, so ids that keep coming
    back churned a real robot out. Here a robot heard five times a second shares a table of
    two with an id heard once a second; a new id takes the id's place, which leaves the
    robot the only one that may go; the id comes back, and then an id new to the table is
    heard: neither may take the robot's place, heard more often than either and than every
    other robot in the table."""
    often, rarely = PEER, "bb" * 8
    table = Tracker(POLICY, max_peers=2)
    t = 0.0
    while t <= 5.0 + 1e-9:
        table.observe(heard(t, POLICY.near_dbm + 3, often))
        if round(t / STEP) % 5 == 0:
            table.observe(heard(t, POLICY.near_dbm + 3, rarely))
        t = round(t + STEP, 6)
    assert table.is_near(often) and table.is_near(rarely)
    events = table.observe(heard(5.1, -40.0, "cc" * 8))
    assert ("far", rarely) in [(e.kind, e.beacon_id) for e in events]
    assert table.observe(heard(5.2, -40.0, rarely)) == []
    assert table.observe(heard(5.3, -40.0, "dd" * 8)) == []
    assert table.is_near(often) and {p.beacon_id for p in table.peers(5.3)} == {often, "cc" * 8}


def test_a_robot_being_met_or_met_by_any_road_is_never_forgotten_to_make_room() -> None:
    """A robot met over the LAN holds no link, so the hold never covered it, and a flood of
    made-up ids near could push it out of a full table: it went far, and the planner parted
    from a robot it had met. Robots `keep` names, those being met or met, never make way: here
    the robot met has been heard least of all, and a loud id new to the table must take no
    place at all rather than its."""
    met = PEER
    full = Tracker(POLICY, max_peers=3, keep=lambda beacon: beacon == met)
    feed(full, 0.0, 2.0, POLICY.near_dbm + 3, met)
    for start, beacon in ((2.2, "bb" * 8), (4.4, "dd" * 8)):
        feed(full, start, start + 2.0, POLICY.near_dbm + 3, beacon)
    events = full.observe(heard(9.0, -40.0, "cc" * 8))
    assert ("far", met) not in [(e.kind, e.beacon_id) for e in events]
    assert full.is_near(met) and met in {p.beacon_id for p in full.peers(9.0)}
    unkept = Tracker(POLICY, max_peers=3)
    feed(unkept, 0.0, 2.0, POLICY.near_dbm + 3, met)
    for start, beacon in ((2.2, "bb" * 8), (4.4, "dd" * 8)):
        feed(unkept, start, start + 2.0, POLICY.near_dbm + 3, beacon)
    assert ("far", met) in [
        (e.kind, e.beacon_id) for e in unkept.observe(heard(9.0, -40.0, "cc" * 8))
    ]


def test_robots_long_gone_are_forgotten_and_the_rest_listed_loudest_first() -> None:
    tracker = Tracker(POLICY)
    tracker.observe(heard(0.0, -80.0, "aa" * 8))
    tracker.observe(heard(0.0, -60.0, "bb" * 8))
    views = tracker.peers(0.1)
    assert [v.beacon_id for v in views] == ["bb" * 8, "aa" * 8]
    assert views[0].metres == pytest.approx(POLICY.metres(-60.0), abs=0.01)
    tracker.tick(2 * POLICY.stale_s + 1)
    assert tracker.peers(2 * POLICY.stale_s + 1) == []


def test_a_fast_scene_scales_every_clock_and_no_threshold() -> None:
    fast = POLICY.scaled(4.0)
    assert fast.near_hold_s == POLICY.near_hold_s / 4 and fast.stale_s == POLICY.stale_s / 4
    assert fast.window_s == POLICY.window_s / 4 and fast.far_hold_s == POLICY.far_hold_s / 4
    assert fast.near_dbm == POLICY.near_dbm and fast.far_dbm == POLICY.far_dbm
    with pytest.raises(ValueError):
        POLICY.scaled(0)


def test_an_advert_heard_while_the_tracker_was_paused_keeps_the_time_it_was_heard() -> None:
    """The scanner can start again after a connect, and an advert arrive, before the service
    tells the tracker to resume: that advert is not moved on by the length of the pause."""
    tracker = Tracker(POLICY)
    feed(tracker, 0.0, 2.0, POLICY.near_dbm + 2)
    tracker.suspend(10.0)
    tracker.observe(heard(11.0, POLICY.near_dbm + 2))
    tracker.resume(12.0)
    # unheard since 11.0: far once the stale time has passed from then, not from later
    assert tracker.tick(11.0 + POLICY.stale_s - STEP) == []
    assert kinds(tracker.tick(11.0 + POLICY.stale_s + STEP)) == ["far"]


def test_a_link_that_opened_before_its_robot_was_heard_still_holds_it() -> None:
    tracker = Tracker(POLICY)
    tracker.hold(PEER, 0.0)  # a link, before any advert of it was heard
    feed(tracker, 0.0, 2.0, POLICY.near_dbm + 2)
    tracker.hold(PEER, 2.0)  # a second link
    tracker.release(PEER, 2.1, lost=False)  # the first closes
    assert tracker.peers(2.2)[0].held
    assert tracker.tick(2.0 + POLICY.stale_s * 3) == [] and tracker.is_near(PEER)
    assert tracker.heard(PEER, within_s=1, now=2.0 + POLICY.stale_s * 3)
    tracker.release(PEER, 50.0, lost=False)
    assert kinds(tracker.tick(50.1)) == ["far"]
