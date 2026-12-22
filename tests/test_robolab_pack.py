"""What `roboglot-robolab pack` makes of a run: whether it is one for the form, and what it tells.

The runs here are written by hand (`Flown`): the ledger as a runner leaves it, RoboLab's rows and
the far end's log. So each test has exactly the run it is about, and 1,200 episodes cost a second.
That a real runner leaves such files is held by `test_robolab_evalrun.py`, which packs what it flew.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.evalrun import engine, pack
from roboglot_robolab.evalrun.experiment import Experiment, Refusal, draw
from roboglot_robolab.evalrun.figures import wilson
from roboglot_robolab.evalrun.rows import NAME

LLM = "claude-opus-5-6"
ROBOGLOT, ROBOLAB = "a" * 40, "b" * 40
TASKS = [f"Task{number:03}" for number in range(pack.TASKS)]
"""As many as the benchmark has, by names that are none of its own."""
VERSIONS = {"robolab": ROBOLAB, "roboglot": ROBOGLOT, "isaaclab": "2.2.0", "isaacsim": "5.0.0.0"}
CAMERAS = [
    {"name": "over_shoulder_left_camera", "width": 1280, "height": 720},
    {"name": "wrist_cam", "width": 1280, "height": 720},
]


def settings(**changes: Any) -> dict[str, Any]:
    """What `run` freezes for the scored run. A group of settings is changed by its members."""
    made: dict[str, Any] = {
        "llm": LLM,
        "effort": "high",
        "claude_code": "2.1.354",
        "prompt_sha256": "0" * 64,
        "glotfile_sha256": "1" * 64,
        "action_space": "abs_ik",
        "init_pose_noise": [],
        "seed": 0,
        "tasks": TASKS,
        "draw": None,
        "episodes": pack.RUNS,
        "practice": False,
        "roboglot": {"version": "0.37.0", "commit": ROBOGLOT, "code_sha256": "2" * 64},
        "robolab": {"commit": ROBOLAB},
        "engine": {"command": ["python", "run.py"], "env": {}, "cwd": ""},
        "session": {
            "robot": "robolab:sim",
            "server": "roboglot",
            "billing": "subscription",
            "own_sign_in": False,
            "flags": ["--effort", "high"],
            "environment": {},
        },
        "session_minutes": 90.0,
    }
    for name, value in changes.items():
        made[name] = {**made[name], **value} if isinstance(made[name], dict) else value
    return made


class Flown:
    """An experiment's folder after its last episode."""

    def __init__(
        self,
        root: Path,
        *,
        named: str = "robolab",
        versions: Mapping[str, str] = VERSIONS,
        **changes: Any,
    ) -> None:
        """`named` and `versions` are what its engines say of themselves."""
        self.experiment = Experiment.freeze(root, settings(**changes))
        self.named, self.versions = named, dict(versions)
        self.now = 1_800_000_000.0
        self.lines: list[dict[str, Any]] = []
        self.begun: set[str] = set()
        self.say("experiment", id=self.experiment.id)
        self.say("runner", pid=1, slots=1, max_sessions=2000)

    def say(self, event: str, **said: Any) -> None:
        self.now += 1.0
        self.lines.append({"event": event, "at": "", "time": self.now, **said})

    def folder(self, task: str) -> Path:
        return self.experiment.root / "slots" / "0" / task

    def fly(self, task: str, run: int, *, success: bool = False) -> None:
        """One episode, from its session's start to its row."""
        output = self.folder(task) / "output"
        if task not in self.begun:
            self.begun.add(task)
            (output / f"{task}Env").mkdir(parents=True)
            self.say("task", task=task, folder=f"slots/0/{task}")
            self.say(
                "engine_ready",
                task=task,
                start=1,
                engine=self.named,
                versions=self.versions,
                cameras=CAMERAS,
                step_s=1 / 15,
            )
        at = {"task": task, "run": run}
        self.say("begin", **at, session=f"{task}-{run}", slot=0, start=1, episode=run + 1)
        self.say("ended", **at, how="episode_over", why="", played=30, told={"llms": [LLM]})
        env = f"{task}Env"
        row = {"env_name": env, "run": run, "episode": run, "success": success, "episode_step": 30}
        text = json.dumps(row)
        with open(output / NAME, "a", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
        found = hashlib.sha256(text.encode()).hexdigest()
        self.say("closed", **at, success=success, steps=30, env_name=env, row=found)

    def land(self) -> Experiment:
        """Flies whatever was not, and writes the ledger."""
        flown = {(line["task"], line["run"]) for line in self.lines if line["event"] == "begin"}
        for key in self.experiment.keys:
            if key not in flown:
                self.fly(*key)
        text = "".join(json.dumps(line) + "\n" for line in self.lines)
        with open(self.experiment.ledger, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return self.experiment


@pytest.fixture(autouse=True)
def the_benchmark_is_ours(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The names of `TASKS` stand in for the benchmark's."""
    monkeypatch.setattr(pack, "TASKS_SHA256", pack.names_hash(TASKS))
    yield


# ── is it one for the form ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"action_space": "joint", "session": {"billing": "api"}},
        # flown in an order that a seed decided, and more often than it had to be
        {"tasks": TASKS[::-1], "draw": {"seed": 7, "skip": 0, "of": 120}, "episodes": 20},
        {"robolab": {"commit": "b" * 8}, "session_minutes": 30.0},
    ],
)
def test_a_run_of_the_whole_benchmark_is_one_for_the_form(changes: dict[str, Any]) -> None:
    assert pack.not_for_the_form(settings(**changes)) == []


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"tasks": TASKS[:40]}, "it flies 40 tasks, and the benchmark has 120"),
        ({"tasks": [*TASKS, "One"]}, "it flies 121 tasks, and the benchmark has 120"),
        ({"tasks": [*TASKS[1:], "One"]}, "its 120 tasks are not the 120 that RoboLab lists"),
        ({"episodes": 3}, "it flies 3 runs of each task, and an entry has 10"),
        ({"init_pose_noise": [0.1]}, "moved, by --init-pose-noise 0.1"),
        ({"init_pose_noise": [0.05, 10.0]}, "moved, by --init-pose-noise 0.05 10"),
        ({"seed": 7}, "seed is 7, and RoboLab's own runs take 0"),
        ({"roboglot": {"commit": ""}}, "Roboglot's commit is not known"),
        ({"roboglot": {"commit": ROBOGLOT + "+changes"}}, "changes that its commit aaaaaaaaaaaa"),
        ({"robolab": {"commit": ""}}, "RoboLab's commit is not known: give --robolab"),
        ({"robolab": {"commit": ROBOLAB + "+changes"}}, "changes that its commit bbbbbbbbbbbb"),
        ({"robolab": {"commit": "main"}}, "given as 'main', which is no commit's hash"),
        ({"session": {"own_sign_in": True}}, "with a token and not with --own-sign-in"),
        ({"session": {"robot": "robolab:mock"}}, "its robot is robolab:mock"),
        ({"claude_code": "unknown"}, "Claude Code's version is not known"),
        ({"engine": {"command": engine.world()[0]}}, "the small world of this package"),
    ],
)
def test_whatever_makes_a_run_practice_is_told_from_its_settings_alone(
    changes: dict[str, Any], words: str
) -> None:
    [line] = pack.not_for_the_form(settings(**changes))
    assert words in line
    assert "\n" not in line


def test_a_stand_in_for_roboglot_is_told_and_not_where_it_is() -> None:
    where = ["python", "/home/somebody/stand_in.py"]
    [line] = pack.not_for_the_form(settings(session={"server": where}))
    assert "a stand-in and not Roboglot" in line
    assert "somebody" not in line


def test_everything_that_is_wrong_is_told_at_once() -> None:
    practice = settings(tasks=TASKS[:2], episodes=1, init_pose_noise=[0.1], robolab={"commit": ""})
    assert len(pack.not_for_the_form(practice)) == 4


@pytest.mark.parametrize(
    ("said", "words"),
    [
        ({}, []),
        ({"named": "world"}, ["its engine is the small world of this package and not RoboLab"]),
        ({"named": "stand-in"}, ["its engine calls itself 'stand-in', not RoboLab"]),
        (
            {"versions": {**VERSIONS, "robolab": f"{ROBOLAB} with changes"}},
            [
                "RoboLab has changes that its commit bbbbbbbbbbbb does not have: "
                "fly a clean checkout"
            ],
        ),
        (
            {"versions": {**VERSIONS, "roboglot": "c" * 40}},
            [
                f"its engine had Roboglot's end of the wire at {'c' * 40}, and the experiment "
                f"froze Roboglot at {ROBOGLOT}"
            ],
        ),
        (
            {"versions": {**VERSIONS, "roboglot": f"{ROBOGLOT} with changes"}},
            [
                f"its engine had Roboglot's end of the wire at {ROBOGLOT}+changes, and the "
                f"experiment froze Roboglot at {ROBOGLOT}"
            ],
        ),
        ({"versions": {"robolab": "unknown", "python": "3.11"}}, []),
    ],
)
def test_what_an_engine_said_of_itself_counts_as_well(
    tmp_path: Path, said: dict[str, Any], words: Sequence[str]
) -> None:
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, **said)
    size = pack.not_for_the_form(flown.experiment.frozen)
    checked = pack.check(flown.land())
    assert checked.faults == []
    assert sorted(checked.practice) == sorted([*size, *words])


def test_a_run_that_was_called_practice_stays_it(tmp_path: Path) -> None:
    assert pack.not_for_the_form(settings(practice=True)) == []
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, practice=True)
    checked = pack.check(flown.land())
    assert checked.practice[-1] == "it was called practice as it began, by --practice"
    assert checked.unfit == []


@pytest.mark.parametrize(
    ("named", "words"),
    [
        ("robolab", ""),
        ("world", "it was flown in the small world of this package and not in RoboLab"),
        ("another", "it was flown in an engine named 'another' and not in RoboLab"),
    ],
)
def test_only_robolab_leaves_a_folder_for_its_environment(
    tmp_path: Path, named: str, words: str
) -> None:
    """The small world never did, and none of its flights could be packed, not even to look at."""
    flown = Flown(tmp_path / "run", named=named, tasks=TASKS[:1], episodes=1)
    experiment = flown.land()
    (flown.folder(TASKS[0]) / "output" / f"{TASKS[0]}Env").rmdir()
    checked = pack.check(experiment)
    if not words:
        [fault] = checked.faults
        assert "with its logs and videos, is not there" in fault
        return
    assert checked.faults == []
    assert checked.unfit == [words]
    with pytest.raises(Refusal, match="may not be sent"):
        pack.pack(experiment, tmp_path / "out", {})
    pack.pack(experiment, tmp_path / "out", {}, rehearsal=True)
    assert "A rehearsal, not to be sent" in (tmp_path / "out" / "form.md").read_text("utf-8")


def test_robolabs_commit_may_be_its_engines_word(tmp_path: Path) -> None:
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, robolab={"commit": ""})
    assert any(
        "RoboLab's commit" in line for line in pack.not_for_the_form(flown.experiment.frozen)
    )
    checked = pack.check(flown.land())
    assert not any("RoboLab's commit" in line for line in checked.practice)
    assert checked.unfit == []


def test_success_is_told_for_each_group_of_the_tasks_apart(tmp_path: Path) -> None:
    """The groups are cut as `experiment.draw` drew the practice, whatever order they flew in."""
    tasks = TASKS[:6]
    flown = Flown(tmp_path / "run", tasks=tasks, episodes=4)
    first, second, third = draw(tasks, 7, 3), draw(tasks, 7, 2, 3), draw(tasks, 7, 1, 5)
    wins = {first[0]: 4, first[2]: 1, second[1]: 2}
    for task in tasks:
        for run in range(4):
            flown.fly(task, run, success=run < wins.get(task, 0))
    experiment = flown.land()

    numbers = pack.pack(experiment, tmp_path / "out", {}, groups="7:3,2,1")["numbers"]
    assert (numbers["successes"], numbers["episodes"]) == (7, 24)
    assert numbers["groups"] == {
        name: {
            "tasks": len(members),
            "names_sha256": pack.names_hash(members),
            "episodes": 4 * len(members),
            "successes": successes,
            "success_rate": successes / (4 * len(members)),
            "wilson_95": wilson(successes, 4 * len(members)),
        }
        for name, members, successes in (
            ("1 to 3", first, 5),
            ("4 to 5", second, 2),
            ("6 to 6", third, 0),
        )
    }
    form = (tmp_path / "out" / "form.md").read_text("utf-8")
    assert "| 1 to 3 | 3 | 5 of 12, 41.7% | 19.3% to 68.0% |" in form
    assert "| 6 to 6 | 1 | 0 of 4, 0.0% | 0.0% to 49.0% |" in form

    assert pack.pack(experiment, tmp_path / "whole", {})["numbers"]["groups"] == {}
    assert "| 1 to 3 |" not in (tmp_path / "whole" / "form.md").read_text("utf-8")
    with pytest.raises(Refusal, match="each of its tasks has to be in one of them"):
        pack.pack(experiment, tmp_path / "nowhere", {}, groups="7:3,2")
    assert not (tmp_path / "nowhere").exists()


def test_practice_is_packed_and_says_what_it_is(tmp_path: Path) -> None:
    experiment = Flown(tmp_path / "run", tasks=TASKS[:2], episodes=3, init_pose_noise=[0.1]).land()
    pack.pack(experiment, tmp_path / "out", {})
    why = pack.not_for_the_form(experiment.frozen)
    assert len(why) == 3
    for name in ("form.json", "manifest.json"):
        assert json.loads((tmp_path / "out" / name).read_text("utf-8"))["not_to_be_sent"] == why
    form = (tmp_path / "out" / "form.md").read_text("utf-8")
    assert all(f"- {line}\n" in form for line in why)
