"""The days an SO-101 ran Roboglot: `ARM_BENCH`, the committed logs that bear it out, and the
pages `scripts/hardware_docs.py` writes it into.

The arm's history was typed by hand into every page that mentions the arm, and each bench day made
some thirty sentences false. `ARM_BENCH` is the one place it is written now, and these tests fail
when a log and the table, or the table and a page, say different things.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from roboglot.adapters.catalogue import ARM_BENCH, BY_NAME, arm_history

from .support import load_script

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "docs" / "examples" / "lerobot"
ARM_PAGE = REPO / "docs" / "adapters" / "lerobot" / "README.md"

LEROBOT_070_SINCE = "2026-11-10T13:10"
"""When the environment the arm is driven from took LeRobot 0.7.0, in UTC: the owner's word, and
the one thing in the table no run records."""

script = load_script(REPO / "scripts" / "hardware_docs.py", "hardware_docs")


def _logged() -> Iterator[tuple[str, str, str]]:
    """Each committed log of a run on the real arm: when it started, the release, the example."""
    for path in sorted(EXAMPLES.glob("e*/log/**/*.json")):
        if path.name not in ("summary.json", "record.json"):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["transport"] == "real":
            example = path.relative_to(EXAMPLES).parts[0].upper()
            yield record["started_at"], record["version"], example


def test_every_log_of_a_run_on_the_arm_is_in_the_table_and_the_table_has_no_other() -> None:
    """Both ways. A log of a day the table lacks is an arm the pages do not know ran, and an
    example in the table with no log of that day is a run nobody can check."""
    logs = {(started[:10], version, example) for started, version, example in _logged()}
    table = {
        (day.day, runs.roboglot, example)
        for day in ARM_BENCH
        for runs in day.runs
        for example in runs.examples
    }
    assert logs, "no committed log of a run on the arm was read"
    assert not logs - table, (
        f"logs ARM_BENCH in roboglot/adapters/catalogue.py has no row for: {sorted(logs - table)}. "
        "Add them, and run uv run --no-sync python scripts/hardware_docs.py"
    )
    assert not table - logs, f"ARM_BENCH rows no committed log bears out: {sorted(table - logs)}"


def test_the_table_says_the_lerobot_each_log_ran_on() -> None:
    """No run records LeRobot's release, so the table's is held to the minute it changed."""
    said = {(day.day, runs.roboglot): runs.lerobot for day in ARM_BENCH for runs in day.runs}
    for started, version, example in _logged():
        ran_on = "0.7.0" if started >= LEROBOT_070_SINCE else "0.6.1"
        assert said[started[:10], version] == ran_on, f"{example}, started {started}"


def test_a_day_with_no_log_is_told_on_the_arms_page() -> None:
    """Three days ran before there were logs, or had theirs replaced. They are in the table on an
    account alone, so the account has to be somewhere a reader can find it, with the day and the
    release, and outside the block the table itself writes."""
    page = re.sub(
        r"<!-- generated: arm-days.*?<!-- end generated: arm-days -->",
        "",
        ARM_PAGE.read_text(encoding="utf-8"),
        flags=re.S,
    )
    paragraphs = [" ".join(part.split()) for part in page.split("\n\n")]
    for day in ARM_BENCH:
        for runs in day.runs:
            assert bool(runs.examples) != bool(day.account), f"{day.day}: a log, or an account"
            if day.account:
                assert any(
                    day.day in said and f"Roboglot {runs.roboglot}" in said for said in paragraphs
                ), f"the arm's page tells no {day.day} on Roboglot {runs.roboglot}"


def test_the_days_are_in_order_and_each_is_there_once() -> None:
    """The first row is the day the tier was earned and the last is the newest release an arm has
    run, so a row out of its place says something false in the note and on every page."""
    days = [day.day for day in ARM_BENCH]
    assert days == sorted(set(days))


def test_the_arms_tier_says_what_the_table_says() -> None:
    """The note `roboglot list-adapters` prints, the arm type's own tier and the backend's status
    were each typed by hand, and between them named two different last days, both out of date."""
    from roboglot_lerobot import real
    from roboglot_lerobot.arms import ARMS

    newest = ARM_BENCH[-1].runs[-1]
    for needle in (
        f"{len(ARM_BENCH)} recorded days",
        ARM_BENCH[0].day,
        ARM_BENCH[-1].day,
        f"Roboglot {newest.roboglot}",
        f"LeRobot {newest.lerobot}",
    ):
        assert needle in arm_history()
    tier, own = BY_NAME["lerobot"].tiers["real"], ARMS["so101_follower"].tier
    assert tier.date == own.date == ARM_BENCH[0].day
    for said in (tier.note, own.note, real.STATUS):
        assert arm_history() in said


@pytest.mark.parametrize("name", script.PAGES)
def test_the_pages_hold_what_the_script_writes(name: str) -> None:
    """A rendered block that nothing renders again is a stale block with a comment on it. Read off
    the page as well, since a renderer that dropped a day would agree with itself."""
    committed = (REPO / name).read_text(encoding="utf-8").replace("\r\n", "\n")
    if script.rewrite(committed, name) != committed:
        # not an assert: pytest takes minutes to diff two pages this long
        pytest.fail(
            f"{name} is not what scripts/hardware_docs.py writes from ARM_BENCH: run "
            "uv run --no-sync python scripts/hardware_docs.py and commit what it changes"
        )
    block = committed.split("<!-- generated: arm-", 1)[1].split("<!-- end generated: arm-", 1)[0]
    for day in ARM_BENCH:
        assert day.day in block, f"{name} does not list {day.day}"


def test_the_script_refuses_a_page_whose_block_is_gone_or_doubled() -> None:
    """It writes between markers it finds, and a page that lost one is told so rather than guessed
    at, which would write the block over whatever came next."""
    name = "docs/concepts/safety.md"
    text = (REPO / name).read_text(encoding="utf-8").replace("\r\n", "\n")
    start = script.start_marker("arm-history")
    with pytest.raises(ValueError, match="carries the blocks"):
        script.rewrite(text.replace(start, ""), name)
    with pytest.raises(ValueError, match="carries the blocks"):
        script.rewrite(text + "\n" + start + "\n", name)
    with pytest.raises(ValueError, match="no end marker"):
        script.rewrite(text.replace("<!-- end generated: arm-history -->", ""), name)
