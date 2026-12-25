"""What `roboglot-robolab join` makes of a run that was flown in parts, and what it refuses.

The parts are written by hand (`Flown` of `test_robolab_pack.py`), so each test has exactly the ones
it is about. That a real runner flies a part is held by `test_robolab_evalrun.py`."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.evalrun import cli, join, ledger, pack, status, timing
from roboglot_robolab.evalrun.experiment import Experiment, Refusal
from roboglot_robolab.evalrun.rows import NAME
from tests.test_robolab_pack import TASKS, VERSIONS, Flown, settings, stand_in

CARD = "NVIDIA RTX A6000, 49140 MiB, 570.172.08"


@pytest.fixture(autouse=True)
def the_benchmark_is_ours(monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in(monkeypatch)


def part(
    root: Path,
    number: int,
    *,
    of: int = 2,
    whole: Sequence[str] = TASKS[:4],
    machine: str = "",
    **changes: Any,
) -> Flown:
    """One part of a run of two episodes of each of four tasks, before its first episode."""
    which = {"number": number, "of": of, "whole": list(whole)}
    tasks = list(whole[number - 1 :: of])
    made = Flown(root, tasks=tasks, part=which, **{"episodes": 2, **changes})
    made.lines[-1] |= {"machine": machine or f"box-{number}", "cards": [CARD]}
    return made


def landed(flown: Flown) -> Path:
    """Its folder after its last episode, with the kinds of files that a real one has."""
    root = flown.land().root
    for task, run in flown.experiment.keys:
        env = flown.folder(task) / "output" / f"{task}Env"
        (env / f"run_{run}.mp4").write_bytes(f"video of {task} {run}".encode())
        (env / f"log_{run}.json").write_text("{}", "utf-8")
        pilot = flown.experiment.episode((task, run))
        pilot.mkdir(parents=True)
        (pilot / "stream.jsonl").write_text('{"said":1}\n', "utf-8")
    for task in flown.experiment.tasks:
        (flown.folder(task) / "engine-1.log").write_text("ready\n", "utf-8")
    return root


def files(*roots: Path) -> dict[Path, bytes]:
    """All that is in them but for locks, which nobody else may read on Windows while held."""
    found = [path for root in roots for path in root.rglob("*") if path.is_file()]
    return {path: path.read_bytes() for path in found if path.suffix != ".lock"}


def refused(out: Path, *roots: Path) -> str:
    """Why these are not joined, and that nothing was written."""
    before = files(*roots)
    with pytest.raises(Refusal) as why:
        join.join(out, roots)
    assert not out.with_name(out.name + ".building").exists()
    assert {path: before[path] for path in before} == {
        path: said for path, said in files(*roots).items() if path in before
    }
    return str(why.value)


# ── two halves are one run ────────────────────────────────────────────────────────────────────


def test_two_halves_are_one_run(tmp_path: Path) -> None:
    halves = part(tmp_path / "a", 1), part(tmp_path / "b", 2)
    halves[0].fly(TASKS[0], 1, success=True)
    halves[1].fly(TASKS[3], 0, success=True, how="engine_died", row_lost=True)
    a, b = map(landed, halves)
    said = join.join(tmp_path / "out", [b, a])  # in whatever order they are named
    assert (said["tasks"], said["episodes"]) == (4, 8)

    joined = Experiment.load(tmp_path / "out")
    assert joined.tasks == TASKS[:4]
    one = Experiment.load(a).frozen
    changed = {"tasks", "part", "parts"}
    assert {k: v for k, v in joined.frozen.items() if k not in changed} == {
        k: v for k, v in one.items() if k not in changed
    }
    # its ledger is theirs, line by line
    lines = [Experiment(root).ledger.read_bytes().splitlines()[1:] for root in (a, b)]
    mine = [
        line
        for line in joined.ledger.read_bytes().splitlines()
        if json.loads(line)["event"] not in ("experiment", "part")
    ]
    assert [json.loads(line) for line in mine] == [json.loads(s) for some in lines for s in some]

    assert pack.check(joined).faults == []
    told = status.survey(joined)
    assert told["in_short"] == "all 8 episodes are flown. Next are `timing` and `pack`"
    assert (told["episodes"]["done"], told["episodes"]["successes"]) == (8, 2)
    assert told["lost"] == {"engine_died": 1}
    times = [timing.measure(Experiment.load(root)) for root in (tmp_path / "out", a, b)]
    assert times[0]["decisions"] == times[1]["decisions"] + times[2]["decisions"] > 0

    answers = pack.pack(joined, tmp_path / "packed", {})
    assert answers["numbers"]["successes"] == 2
    rows = (tmp_path / "packed" / "output" / NAME).read_text("utf-8").splitlines()
    theirs = [
        path.read_text("utf-8").splitlines()
        for path in tmp_path.glob(f"[ab]/slots/0/*/output/{NAME}")
    ]
    assert sorted(rows) == sorted(row for some in theirs for row in some)
    videos = sorted(path.name for path in (tmp_path / "packed").rglob("*.mp4"))
    assert videos == ["run_0.mp4", "run_1.mp4"] * 4 or sorted(videos) == videos
    assert len(videos) == 8


def test_the_whole_benchmark_in_halves_is_an_entry_and_a_half_is_none(tmp_path: Path) -> None:
    halves = [
        part(tmp_path / str(n), n, whole=TASKS, episodes=pack.RUNS).land().root for n in (1, 2)
    ]
    join.join(tmp_path / "out", halves)
    checked = pack.check(Experiment.load(tmp_path / "out"))
    assert (checked.faults, checked.unfit, checked.practice) == ([], [], [])
    assert len(checked.whole) == 1200
    alone = pack.check(Experiment.load(halves[0]))
    assert alone.practice == ["it flies 60 tasks, and the benchmark has 120"]


def test_whatever_is_done_in_the_new_folder_leaves_the_parts_as_they_are(tmp_path: Path) -> None:
    roots = [landed(part(tmp_path / name, n)) for n, name in enumerate("ab", 1)]
    before = files(*roots)
    said = join.join(tmp_path / "out", roots)
    assert before.items() <= files(*roots).items()
    for path in (tmp_path / "out").rglob("*"):
        if path.suffix in join.GROWS:
            with open(path, "ab") as f:
                f.write(b"more\n")
    assert before.items() <= files(*roots).items()
    # and what no program adds to is not on the disk twice
    videos = list((tmp_path / "out").rglob("*.mp4"))
    assert len(videos) == 8
    assert {os.stat(path).st_nlink for path in videos} == {2}
    assert said["linked"] == 2 * len(videos), "the videos, and RoboLab's own log of each episode"
    grown = [path for path in before if path.suffix in join.GROWS and path.name != "ledger.jsonl"]
    assert said["copied"] == len(grown)
    assert said["bytes"] == sum(len(before[path]) for path in grown)


def test_what_cannot_be_linked_is_copied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    roots = [landed(part(tmp_path / name, n)) for n, name in enumerate("ab", 1)]

    def another_disk(*_: Any) -> None:
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", another_disk)
    said = join.join(tmp_path / "out", roots)
    assert said["linked"] == 0
    for path in (tmp_path / "out").rglob("*.mp4"):
        [there] = [
            root / path.relative_to(tmp_path / "out")
            for root in roots
            if (root / path.relative_to(tmp_path / "out")).exists()
        ]
        assert path.read_bytes() == there.read_bytes()
    assert pack.check(Experiment.load(tmp_path / "out")).faults == []


def test_nobody_flies_on_in_the_new_folder(tmp_path: Path) -> None:
    roots = [part(tmp_path / str(n), n).land().root for n in (1, 2)]
    join.join(tmp_path / "out", roots)
    with pytest.raises(Refusal, match="parts: it has"):
        Experiment.freeze(tmp_path / "out", settings(tasks=TASKS[:4], episodes=2))


# ── what is no run ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"llm": "claude-haiku-5-5"}, ["llm: part 1, ", '"claude-opus-5-6"', '"claude-haiku-5-5"']),
        ({"effort": "low"}, ["effort: "]),
        ({"seed": 1}, ["seed: "]),
        ({"episodes": 3}, ["episodes: "]),
        ({"practice": True}, ["practice: "]),
        ({"session_minutes": 30.0}, ["session_minutes: "]),
        ({"prompt_sha256": "9" * 64}, ["prompt_sha256: "]),
        ({"glotfile_sha256": "9" * 64}, ["glotfile_sha256: "]),
        ({"roboglot": {"commit": "c" * 40}}, ["roboglot.commit: "]),
        ({"roboglot": {"code_sha256": "3" * 64}}, ["roboglot.code_sha256: "]),
        ({"robolab": {"commit": "c" * 40}}, ["robolab.commit: "]),
        ({"engine": {"command": ["python", "run.py", "--views"]}}, ["engine.command: "]),
        ({"engine": {"env": {"A": "1"}}}, ["engine.env"]),
        ({"seed": 1, "effort": "low"}, ["seed: ", "effort: "]),
        ({"whole": TASKS[4:8]}, ["tasks: "]),
        ({"of": 3}, ["part.of: ", " has 2, and ", " has 3"]),
    ],
)
def test_parts_that_were_flown_two_ways_are_refused_by_name(
    tmp_path: Path, changes: dict[str, Any], words: Sequence[str]
) -> None:
    a = part(tmp_path / "a", 1).land().root
    b = part(tmp_path / "b", 2, **changes).land().root
    said = refused(tmp_path / "out", a, b)
    for word in [*words, str(a), str(b)]:
        assert word in said
    assert not (tmp_path / "out").exists()


def test_two_computers_may_call_their_users_otherwise(tmp_path: Path) -> None:
    def command(home: str) -> dict[str, Any]:
        return {"command": ["bash", f"/home/{home}/setup_box.sh", "python", "/workspace/run.py"]}

    roots = [
        part(tmp_path / home, n, engine=command(home)).land().root
        for n, home in enumerate(("ubuntu", "robolab"), 1)
    ]
    join.join(tmp_path / "out", roots)
    assert pack.check(Experiment.load(tmp_path / "out")).faults == []


def test_which_folders_make_up_a_run_is_said_before_they_are_flown(tmp_path: Path) -> None:
    a = part(tmp_path / "a", 1).land().root
    b = Flown(tmp_path / "b", tasks=TASKS[1:4:2], episodes=2).land().root
    said = refused(tmp_path / "out", a, b)
    assert f"{b} is no part of a run, since it was begun without --part" in said


def test_every_part_is_there_once(tmp_path: Path) -> None:
    a = part(tmp_path / "a", 1).land().root
    again = part(tmp_path / "again", 1).land().root
    assert "part 2 of 2 is not among them" in refused(tmp_path / "out", a)
    said = refused(tmp_path / "out", a, again)
    assert "part 2 of 2 is not among them" in said
    assert "2 folders are part 1" in said


def test_a_part_that_is_not_flown_to_its_end_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = part(tmp_path / "a", 1).land().root
    half = part(tmp_path / "b", 2)
    b = half.land().root
    lines = half.experiment.ledger.read_bytes().splitlines(keepends=True)
    half.experiment.ledger.write_bytes(b"".join(lines[:-3]))
    said = refused(tmp_path / "out", a, b)
    assert f"part 2, {b}: 1 of its 4 episodes are left" in said
    with half.experiment.held():
        said = refused(tmp_path / "out", a, b)
    assert "a runner is flying it now, and 1 of its 4 episodes are left" in said


def test_a_part_with_a_fault_is_refused_as_pack_refuses_it(tmp_path: Path) -> None:
    a, b = part(tmp_path / "a", 1), part(tmp_path / "b", 2)
    roots = a.land().root, b.land().root
    rows = b.folder(TASKS[1]) / "output" / NAME
    rows.write_text(rows.read_text("utf-8").splitlines(keepends=True)[0], "utf-8")
    assert (
        f"part 2, {roots[1]}: {TASKS[1]} run 1: the ledger has its verdict and its row is gone"
        in (refused(tmp_path / "out", *roots))
    )
    with a.experiment.held():
        assert f"part 1, {roots[0]}: a runner is flying it now" in refused(tmp_path / "out", *roots)


def test_what_two_whole_parts_cannot_both_have_is_refused(tmp_path: Path) -> None:
    a, b = part(tmp_path / "a", 1), part(tmp_path / "b", 2)
    a.land()
    b.land()
    text = b.experiment.ledger.read_text("utf-8")
    twice = text.replace(f'"session": "{TASKS[1]}-0"', f'"session": "{TASKS[0]}-0"')
    b.experiment.ledger.write_text(twice, "utf-8", newline="\n")
    said = refused(tmp_path / "out", a.experiment.root, b.experiment.root)
    assert f"session {TASKS[0]}-0 is in {TASKS[0]} and {TASKS[1]}" in said

    other = part(tmp_path / "c", 2, versions={**VERSIONS, "isaacsim": "5.1.0.0"}).land().root
    said = refused(tmp_path / "out", a.experiment.root, other)
    assert "the engines differ by isaacsim: part 1, " in said


def test_a_folder_that_is_there_is_not_written_to(tmp_path: Path) -> None:
    roots = [part(tmp_path / str(n), n).land().root for n in (1, 2)]
    (tmp_path / "out").mkdir()
    assert "is there already" in refused(tmp_path / "out", *roots)
    assert "is inside" in refused(roots[0] / "out", *roots)
    (tmp_path / "new.building").mkdir()
    with pytest.raises(Refusal, match="did not finish: delete it first"):
        join.join(tmp_path / "new", roots)


# ── what is told of it ────────────────────────────────────────────────────────────────────────


def test_a_reader_is_told_what_was_flown_where(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = (
        part(tmp_path / "a", 1, machine="secret-one"),
        part(tmp_path / "b", 2, machine="secret-two"),
    )
    b.fly(TASKS[1], 0)
    # its computer died, and another flew what was left
    b.say(
        "runner", pid=7, slots=1, max_sessions=9, machine="secret-one", cards=["Another, 1 MiB, 2"]
    )
    roots = a.land().root, b.land().root
    out = tmp_path / "out"
    assert cli.main(["join", str(out), *map(str, roots)]) == 0
    said = capsys.readouterr().out
    assert (
        f"2 tasks, 1 episode on secret-two with {CARD}; 3 episodes on secret-one with Another"
        in said
    )
    assert "8 episodes of 4 tasks. Next are `timing` and `pack`" in said

    joined = Experiment.load(out)
    told = join.told(joined.frozen, ledger.read(joined.ledger))
    assert (
        "flown in 2 parts, on 2 computers at the same time: part 1 has 2 tasks, 4 episodes on "
        in told
    )
    assert (
        "part 2 has 2 tasks, 1 episode on computer 2 with NVIDIA RTX A6000 and 3 episodes on "
        in told
    )
    assert "part N has every second task of the list" in told
    # and so is everybody who reads the form, wherever it asks for what this changes
    form = pack.pack(joined, tmp_path / "packed", {})
    assert told in form["disclosures"] and told in form["answers"]["notes"]
    ran = "One simulator ran at a time on each of two computers. The harness ran on each"
    assert ran in form["answers"]["timing_notes"]
    assert form["left_to_fill_in"]["timing_notes"] == [
        "whoever ran the simulator: where those computers stood"
    ]
    assert "It was flown in two parts, all of them by these" in form["boxes"][0]["what_there_is"]
    published = b"".join(files(tmp_path / "packed").values())
    assert b"secret-" not in published
    assert str(tmp_path).encode() not in published


def test_parts_that_were_flown_one_after_the_other_are_not_called_flown_at_once(
    tmp_path: Path,
) -> None:
    a, b = (part(tmp_path / str(n), n, machine="box") for n in (1, 2))
    b.now += 1e6
    roots = a.land().root, b.land().root
    join.join(tmp_path / "out", roots)
    joined = Experiment.load(tmp_path / "out")
    told = join.told(joined.frozen, ledger.read(joined.ledger))
    assert "flown in 2 parts, on 1 computer: part 1 has" in told


def test_a_run_that_was_flown_whole_has_nothing_to_tell_of_parts(tmp_path: Path) -> None:
    whole = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1).land()
    assert join.told(whole.frozen, ledger.read(whole.ledger)) == ""
    form = pack.pack(whole, tmp_path / "packed", {})
    assert not any(said.startswith("Parts.") for said in form["disclosures"])
    assert "parts" not in form["boxes"][0]["what_there_is"]
    ran = "One simulator ran at a time. The harness ran on the simulator's computer and used no GPU"
    assert ran in form["answers"]["timing_notes"]
