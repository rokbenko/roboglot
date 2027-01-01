"""What `roboglot-robolab pack` makes of a run: whether it is one for the form, and what it tells.

The runs here are written by hand (`Flown`): the ledger as a runner leaves it, RoboLab's rows and
the far end's log. So each test has exactly the run it is about, and 1,200 episodes cost seconds.
That a real runner leaves such files is held by `test_robolab_evalrun.py`, which packs what it flew.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("roboglot_robolab")

import roboglot_robolab
from roboglot_robolab import sideways, transport, verbs, wrist
from roboglot_robolab.evalrun import engine, far, pack
from roboglot_robolab.evalrun.experiment import Experiment, Refusal, draw, text_hash
from roboglot_robolab.evalrun.figures import wilson
from roboglot_robolab.evalrun.ledger import HOW
from roboglot_robolab.evalrun.pilot import KEPT_BACK, OFFERED
from roboglot_robolab.evalrun.rows import NAME
from roboglot_robolab.movements import MOVEMENTS, over

LLM = "claude-opus-5-6"
ROBOGLOT, ROBOLAB, CODE = "a" * 40, "b" * 40, "2" * 64
TASKS = [f"Task{number:03}" for number in range(pack.TASKS)]
"""As many as the benchmark has, by names that are none of its own."""
VERSIONS = {"robolab": ROBOLAB, "roboglot": ROBOGLOT, "isaaclab": "2.2.0", "isaacsim": "5.0.0.0"}
CAMERAS = [
    {"name": "over_shoulder_left_camera", "width": 1280, "height": 720},
    {"name": "wrist_cam", "width": 1280, "height": 720},
]
THINKS_S, LOOKS_S = 12.0, 0.4
"""How long the LLM of these runs takes to decide, and the simulator to give it its pictures."""
TOLD = {"llms": [LLM], "compactions": 0, "context_cuts": 0, "largest_context": 40_000}
TOLD |= {"pictures": 2, "picture_bytes": 900_000}


def settings(**changes: Any) -> dict[str, Any]:
    """What `run` freezes for the scored run. A group of settings is changed by its members."""
    made: dict[str, Any] = {
        "llm": LLM,
        "effort": "high",
        "claude_code": "2.1.354",
        "prompt_sha256": "0" * 64,
        "glotfile_sha256": "1" * 64,
        "verbs": [*verbs.robolab_verbs(), "stop"],
        "action_space": "joint",
        "init_pose_noise": [],
        "seed": 0,
        "tasks": TASKS,
        "draw": None,
        "episodes": pack.RUNS,
        "practice": False,
        "roboglot": {"version": "0.37.0", "commit": ROBOGLOT, "code_sha256": CODE},
        "robolab": {"commit": ROBOLAB},
        "engine": {"command": ["python", "run.py"], "env": {}, "cwd": ""},
        "session": {
            "robot": "robolab:sim",
            "server": "roboglot",
            "billing": "subscription",
            "own_sign_in": False,
            "flags": ["--effort", "high"],
            "environment": {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "1000000"},
        },
        "session_minutes": 90.0,
    }
    for name, value in changes.items():
        made[name] = {**made[name], **value} if isinstance(made.get(name), dict) else value
    return made


class Flown:
    """An experiment's folder after its last episode."""

    def __init__(
        self,
        root: Path,
        *,
        named: str = "robolab",
        versions: Mapping[str, str] = VERSIONS,
        cameras: Sequence[Mapping[str, Any]] = CAMERAS,
        slots: int = 1,
        air: str = "/tmp/a",
        **changes: Any,
    ) -> None:
        """`named`, `versions` and `cameras` are what its engines say of themselves, and `air` is
        the folder that its sessions flew from."""
        self.experiment = Experiment.freeze(root, settings(**changes))
        self.named, self.versions, self.cameras = named, dict(versions), list(cameras)
        self.now = 1_800_000_000.0
        self.lines: list[dict[str, Any]] = []
        self.rows: dict[str, list[str]] = {}
        self.logs: dict[str, list[dict[str, Any]]] = {}
        self.say("experiment", id=self.experiment.id)
        self.say("runner", pid=1, slots=slots, max_sessions=2000, air=air)

    def say(self, event: str, **said: Any) -> None:
        self.now += 1.0
        self.lines.append({"event": event, "at": "", "time": self.now, **said})

    def folder(self, task: str) -> Path:
        return self.experiment.root / "slots" / "0" / task

    def begin(self, task: str) -> None:
        """Its engine's start."""
        self.rows[task], self.logs[task] = [], []
        self.say("task", task=task, folder=f"slots/0/{task}")
        self.say(
            "engine_ready",
            task=task,
            start=1,
            engine=self.named,
            versions=self.versions,
            cameras=self.cameras,
            step_s=1 / 15,
        )

    def fly(
        self,
        task: str,
        run: int,
        *,
        success: bool | None = False,
        how: str = "episode_over",
        why: str = "",
        moves: Sequence[Sequence[int]] = ((1, 14), (15,)),
        grounded: Sequence[str] = (),
        waits: Sequence[tuple[str, float]] = (),
        inside: Sequence[tuple[str, float]] = (),
        row_lost: bool = False,
        score: float | None = 0.5,
        **told: Any,
    ) -> None:
        """One episode, from its session's start to its row. `moves` are the control steps of each
        part of each, `grounded` why earlier sessions could not act, `waits` why and for how long
        this one was broken off, `inside` the same of what it waited by itself, and `told` what its
        record adds up to besides."""
        if task not in self.rows:
            self.begin(task)
        at, env = {"task": task, "run": run}, f"{task}Env"
        begin = {**at, "slot": 0, "start": 1, "episode": run + 1}
        for number, reason in enumerate(grounded):
            self.say("begin", **begin, session=f"{task}-{run}-{number}")
            self.say("grounded", **at, why=reason)
        self.say("begin", **begin, session=f"{task}-{run}")
        for reason, seconds in waits:
            self.say("wait", **at, why=reason, for_s=seconds)
            self.now += seconds - 1
            self.say("resume", **at)
        for reason, seconds in inside:
            self.say("wait", **at, why=reason, inside=True, since=self.now)
            self.now += seconds - 1
            self.say("resume", **at)
        self.logs[task] += played(moves, run + 1)
        steps = sum(map(sum, moves))
        self.say("ended", **at, how=how, why=why, played=steps, told={**TOLD, **told})
        if row_lost:
            self.say("row_lost", **at, why="it ended with exit code 1")
        row = {"env_name": env, "run": run, "episode": run, "success": success, "score": score}
        text = json.dumps({**row, "episode_step": None if success is None else steps})
        self.rows[task].append(text)
        self.say(
            "closed",
            **at,
            success=bool(success),
            steps=steps,
            env_name=env,
            row=hashlib.sha256(text.encode()).hexdigest(),
            **({"no_verdict": True} if success is None else {}),
        )

    def land(self) -> Experiment:
        """Flies whatever was not, and writes everything down."""
        flown = {(line["task"], line["run"]) for line in self.lines if line["event"] == "begin"}
        for key in self.experiment.keys:
            if key not in flown:
                self.fly(*key)
        for task, rows in self.rows.items():
            (self.folder(task) / "output" / f"{task}Env").mkdir(parents=True)
            write(self.folder(task) / "output" / NAME, rows)
            write(self.folder(task) / "farend-1.jsonl", [json.dumps(r) for r in self.logs[task]])
        write(self.experiment.ledger, [json.dumps(line) for line in self.lines])
        return self.experiment


def played(moves: Sequence[Sequence[int]], episode: int) -> Iterator[dict[str, Any]]:
    """The far end's log of an episode whose LLM looks before each of its moves, as
    `farend/server.py` writes it."""
    seated, by = 0.0, {"episode": episode, "who": "roboglot", "wall": 1_800_000_000.0}
    for parts in moves:
        yield {**by, "kind": "observe", "stood_s": 1.0, "seated_s": seated, "took_s": LOOKS_S}
        stood = THINKS_S + LOOKS_S
        for steps in parts:
            seated += stood
            yield {**by, "kind": "act", "stood_s": stood, "seated_s": seated, "played": steps}
            stood = 0.01


def write(path: Path, lines: Sequence[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(line + "\n" for line in lines)


def stand_in(patch: pytest.MonkeyPatch) -> None:
    """The names of `TASKS` are the benchmark's, and the code that packs is the code that flew."""
    patch.setattr(pack, "TASKS_SHA256", pack.names_hash(TASKS))
    patch.setattr(pack, "Code", lambda: SimpleNamespace(hash=lambda: CODE))


@pytest.fixture(autouse=True)
def the_benchmark_is_ours(monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in(monkeypatch)


# ── is it one for the form ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"action_space": "abs_ik", "session": {"billing": "api"}},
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
        ({"episodes": 3}, "it flies 3 runs of each task, and an entry needs 10"),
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


def video(*kinds: str, ends: bool = True) -> bytes:
    """An MP4 of these boxes. Without `ends` the last was never closed, as when its writer died."""
    boxes = [(16).to_bytes(4, "big") + kind.encode() + bytes(8) for kind in kinds]
    if not ends:
        boxes[-1] = bytes(4) + kinds[-1].encode() + bytes(100)
    return b"".join(boxes)


def test_an_episode_without_both_its_videos_is_named(tmp_path: Path) -> None:
    """Named as RoboLab names them, `INSTRUCTION_RUN.mp4` and `INSTRUCTION_RUN_viewport.mp4`."""
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=12)
    experiment, name = flown.land(), f"{TASKS[0]}Env"
    folder = flown.folder(TASKS[0]) / "output" / name
    whole = video("ftyp", "moov", "mdat")
    for run in range(12):
        for end in ("", "_viewport"):
            (folder / f"Stack_2_of_3_{run}{end}.mp4").write_bytes(whole)
    pack.pack(experiment, tmp_path / "out", {})
    assert pack.without_videos(tmp_path / "out") == []

    long = (1).to_bytes(4, "big") + b"mdat" + (40).to_bytes(8, "big") + bytes(24)
    (folder / "Stack_2_of_3_0.mp4").write_bytes(video("ftyp") + long + video("moov"))
    (folder / "Stack_2_of_3_1.mp4").unlink()  # that of run 11 is no video of run 1
    (folder / "Stack_2_of_3_2_viewport.mp4").unlink()
    (folder / "Stack_2_of_3_3.mp4").write_bytes(b"")
    (folder / "Stack_2_of_3_4_viewport.mp4").write_bytes(video("ftyp", "mdat", ends=False))
    (folder / "Stack_2_of_3_5.mp4").write_bytes(video("ftyp", "mdat"))
    pack.pack(experiment, tmp_path / "again", {})
    unread = tmp_path / "again" / "output" / name / "Stack_2_of_3_6.mp4"
    unread.unlink()
    unread.mkdir()  # which no system opens as a file
    assert pack.without_videos(tmp_path / "again") == [f"{name} run {run}" for run in range(1, 7)]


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
    # on top of everything that is written, whichever of it somebody opens
    out, label = tmp_path / "out", "PRACTICE, not for the form"
    for name in ("form.json", "manifest.json"):
        said = json.loads((out / name).read_text("utf-8"))
        assert list(said)[:2] == ["label", "not_to_be_sent"]
        assert (said["label"], said["not_to_be_sent"]) == (label, why)
    accounts = (out / "episodes.jsonl").read_text("utf-8").splitlines()
    assert len(accounts) == 6
    assert all(line.startswith(f'{{"label": "{label}", ') for line in accounts)
    beside = (out / "output" / f"{label}.txt").read_text("utf-8")
    assert beside.startswith(f"{label}:\n") and all(f"\n- {one}\n" in beside for one in why)
    assert (out / "form.md").read_text("utf-8").startswith(f"# {label}\n")
    form = (tmp_path / "out" / "form.md").read_text("utf-8")
    assert all(f"- {line}\n" in form for line in why)


# ── the form ──────────────────────────────────────────────────────────────────────────────────

IDS = [name for _section, asked in pack.QUESTIONS for name, _title in asked]


@pytest.fixture(scope="module")
def scored(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """The scored run, whole and packed: `told` is what `pack` answered, `out` where it wrote. A
    few of its 1,200 episodes went another way than the rest."""
    flown = Flown(tmp_path_factory.mktemp("scored") / "run", slots=3)
    for number, task in enumerate(TASKS):
        for run in range(number % 10):
            flown.fly(task, run, success=True)
    flown.fly(TASKS[0], 0, moves=((1, 2, 1), (200,)), compactions=2, largest_context=967_000)
    flown.fly(TASKS[10], 0, waits=[("rate_limit: over", 60.0), ("connection: lost", 30.0)])
    flown.fly(TASKS[20], 0, waits=[("the session fell silent", 30.0)], compactions=1)
    flown.fly(TASKS[30], 0, context_cuts=3)
    out = tmp_path_factory.mktemp("packed") / "out"
    with pytest.MonkeyPatch.context() as patch:
        stand_in(patch)
        experiment = flown.land()
        told = pack.pack(experiment, out, {})
    form = (out / "form.md").read_text("utf-8")
    return SimpleNamespace(experiment=experiment, out=out, told=told, form=form)


def answers_of(tmp_path: Path, flown: Flown | None = None, **changes: Any) -> dict[str, Any]:
    """The form's answers for a run of one episode, or for `flown`."""
    flown = flown or Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, **changes)
    answers: dict[str, Any] = pack.pack(flown.land(), tmp_path / "out", {})["answers"]
    return answers


def test_no_question_of_the_form_is_passed_over(scored: SimpleNamespace) -> None:
    """The table was held to the form's own `questionnaire.json` by a script, on 24 December 2026:
    52 questions, 41 of which have to be answered."""
    assert len(IDS) == len(set(IDS)) == 52
    answers = scored.told["answers"]
    assert list(answers) == IDS
    assert all(answers.values())
    assert json.loads((scored.out / "form.json").read_text("utf-8"))["answers"] == answers
    # and to read: every one of them under its title, in the same order
    titles = [
        f"### {title} (`{name}`)" for _section, asked in pack.QUESTIONS for name, title in asked
    ]
    assert re.findall(r"^### .*$", scored.form, re.MULTILINE) == titles
    for said in answers.values():
        assert all(line in scored.form for line in ([said] if isinstance(said, str) else said))
    # the form has a single line for each of these, which may not keep a break in what is pasted
    for name in ("name", "version", "robot", "obs_resolution", "action_horizon", "control_rate"):
        assert "\n" not in answers[name]
    for name in ("lm_model", "lm_harness_name", "lm_action_gen_name"):
        assert "\n" not in answers[name]
    # and there it asks for no more than a name: how the actions come about has its paragraph
    assert len(answers["lm_action_gen_name"]) < 500
    assert answers["lm_action_gen_name"].endswith(" stands under What's new.")


def test_what_only_a_person_can_say_is_marked_with_who_that_is(scored: SimpleNamespace) -> None:
    left = scored.told["left_to_fill_in"]
    assert pack.PLANNER in settings()["verbs"]
    # by the form's own words any planner makes an entry a system, so a person has to ask
    [asks] = left.pop("policy_type")
    assert asks.startswith("the submitter: what the organizers answered on `travel`. It has a path")
    track = f"General Purpose {pack.MODEL.title()} (LM) [TO FILL"
    assert scored.told["answers"]["policy_type"].startswith(track)
    assert {name: said[0].partition(":")[0] for name, said in left.items()} == {
        "institution": "the submitter",
        "institution_website": "the submitter",
        "contact_names": "the submitter",
        "contact_email": "the submitter",
        "name": "the submitter",
        "open_source": "the submitter",
        "results_link": "whoever uploads output/",
        "sim_gpu": "whoever ran the simulator",
        "timing_notes": "whoever ran the simulator",
        "share_links": "the submitter",
        "attestation": "the submitter",
        "data_license": "the submitter",
        "notes": "the submitter",
    }
    for name, said in left.items():
        assert f"(`{name}`), by {said[0]}\n" in scored.form
    # the organizers do not only ask whose entry it is
    assert "reject an entry where they cannot" in left["institution"][0]
    # one that stands inside an answer is taken out of it whole, and nothing after it
    assert left["timing_notes"] == [
        "whoever ran the simulator: where that computer stood, and whether its simulators shared "
        "one GPU"
    ]
    # what is best left empty says so, and nothing the form requires does
    empty = [name for name, said in scored.told["answers"].items() if "LEAVE EMPTY" in said]
    assert empty == ["version", "model_link", "model_access_private", "citation"]


def test_what_the_command_was_told_is_no_longer_asked_for(tmp_path: Path) -> None:
    experiment = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1).land()
    said = {"results_link": "https://example.com/r", "sim_gpu": "a GPU", "isaac_version": "ours"}
    told = pack.pack(experiment, tmp_path / "out", said)
    assert {name: told["answers"][name] for name in said} == said
    assert not set(said) & set(told["left_to_fill_in"])


def test_the_answers_come_from_what_was_frozen_and_flown(scored: SimpleNamespace) -> None:
    answers = scored.told["answers"]
    assert {
        name: answers[name]
        for name in ("control_rate", "robolab_sha", "isaac_version", "action_target", "code_link")
    } == {
        "control_rate": "15 Hz",
        "robolab_sha": ROBOLAB,
        "isaac_version": "IsaacLab 2.2 / IsaacSim 5.0",
        "action_target": "Joint positions",
        "code_link": f"https://github.com/rokbenko/roboglot/tree/{ROBOGLOT}",
    }
    assert answers["cameras"] == [
        "Exterior camera left (RGB)",
        "Wrist camera (RGB)",
        "Depth from any camera (name it)",
        "Other: depth of over_shoulder_left_camera and wrist_cam",
    ]
    assert answers["obs_resolution"].startswith(
        "over_shoulder_left_camera and wrist_cam: 1280x720, as they are rendered. Our code does "
        "not resize, crop or pad them. A close-up, "
    )
    assert answers["lm_model"] == (
        "Anthropic's Claude Opus 5.6 (claude-opus-5-6) at effort high, hosted by Anthropic and "
        "reached through Claude Code, signed in with a Claude subscription"
    )
    assert "Claude Code 2.1.354, headless" in answers["lm_harness_name"]
    only = "Its only tools are four of the ten of Roboglot 0.37.0, over MCP."
    assert only in answers["lm_harness_name"]
    assert "Up to three simulators ran at a time." in answers["timing_notes"]


def test_each_camera_has_the_size_that_the_engine_said(tmp_path: Path) -> None:
    cameras = [CAMERAS[0], {"name": "wrist_cam", "width": 640, "height": 360}]
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, cameras=cameras)
    said = answers_of(tmp_path, flown)["obs_resolution"]
    assert said.startswith("over_shoulder_left_camera: 1280x720; wrist_cam: 640x360, as they are ")


def test_a_close_up_is_as_large_as_is_told(scored: SimpleNamespace) -> None:
    """The factor is `zoom`'s to refuse, and the window that it cuts is the picture's size divided
    by it, rounded down."""
    said = scored.told["answers"]["obs_resolution"]
    assert said.endswith("made 2 to 8 times larger, and then no larger than the whole")
    at = {"camera": "wrist_cam", "u": 5, "v": 5}
    for factor in (2, 8):
        verbs.ZoomParams(**at, factor=factor)
    for factor in (1.9, 8.1):
        with pytest.raises(ValueError, match="factor"):
            verbs.ZoomParams(**at, factor=factor)


def test_how_the_llm_was_paid_for_and_named_is_told_as_it_was(tmp_path: Path) -> None:
    changes = {"llm": "claude-haiku-4-5-20251001", "session": {"billing": "api"}}
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, **changes)
    flown.fly(TASKS[0], 0, llms=["claude-haiku-4-5-20251001"])
    said = answers_of(tmp_path, flown)["lm_model"]
    assert said.startswith("Anthropic's Claude Haiku 4.5 (claude-haiku-4-5-20251001) at effort")
    assert said.endswith("through Claude Code, by a key of the Claude API")


@pytest.mark.parametrize(
    ("space", "target", "words", "never"),
    [
        (
            "joint",
            "Joint positions",
            "RoboLab's stock joint position control follows those.\n\n",
            "AbsIK",
        ),
        (
            "abs_ik",
            "End-effector pose",
            "RoboLab's stock differential inverse kinematics follows it.",
            "four rules of ours",
        ),
    ],
)
def test_the_way_of_control_is_the_one_that_was_flown(
    tmp_path: Path, space: str, target: str, words: str, never: str
) -> None:
    answers = answers_of(tmp_path, action_space=space)
    assert answers["action_target"] == target
    new = answers["whats_new"]
    assert words in new
    assert ("so their names end in `AbsIK`" in answers["obs_changes"]) == (space == "abs_ik")
    assert never not in new + answers["obs_changes"]
    by = {
        "joint": "Our own inverse kinematics turns every way into joint positions.",
        "abs_ik": "RoboLab's stock differential inverse kinematics follows every way.",
    }
    for of in by:
        assert (by[of] in answers["lm_action_gen_name"]) is (of == space)
    # what is done about a weight in the hand, and that something measured goes into it
    weight = {
        "joint": (
            "commanded above the line by as much as that, up to 3 kg, as the controller of a real "
            "arm is told its load. That weight is found by how far below its target the arm "
            "measurably comes to rest.",
            "The answer says about how much the hand carries",
            "about how much the hand carries",
        ),
        "abs_ik": (
            "control steps, and RoboLab's stock differential inverse kinematics follows it.\n\n",
            "within 2 cm where nothing but the weight in the hand bends the arm off its target",
            "within 5 mm and 3 degrees, or within 2 cm where only the weight in the hand",
        ),
    }
    for of in weight:
        for name, told in zip(("whats_new", "whats_new", "lm_context"), weight[of], strict=True):
            assert (told in answers[name]) is (of == space), (of, name)
    for told in ("There is no search for a way.", "Our code sends none again that was refused"):
        assert told in new
    # the two ways that no LLM chose are told where the straight ones are, and once
    assert new.count("that goes over it by one fixed way") == 1
    assert new.count("every joint turns back to where it began") == 1


def test_the_other_way_of_a_plain_move_is_told_as_the_code_has_it(scored: SimpleNamespace) -> None:
    """No LLM asks for it, and a refusal that names another call is a rule of ours too. So its
    numbers are the code's own, and so is what it is not used for."""
    new = scored.told["answers"]["whats_new"]
    for words in (
        f"would meet something on the straight line, or pass less than {100 * over.CLEAR_M:g} cm "
        "over it, it goes to the same pose by one other way, which is the same for every task: "
        "straight up, level across, where it turns as well, and straight down, so high that it "
        f"passes {100 * over.CLEAR_M:g} cm over what is shown.",
        f"the hand goes straight if it passes by {1000 * over.CLOSE_M:g} mm or more, and else "
        "nothing moves.",
        "A path of several poses is never changed: where something stands in it nothing moves.",
        f"All this holds {pack.UNLESS} to go there even so.",
        "may name one other call, which the LLM may send or not.",
    ):
        assert words in new, words
    few = new.split("out of a fixed few: ", 1)[1].split("\n", 1)[0]
    for number in (*verbs.OTHER_ROUND, verbs.HIGHER_CM, *(100 * by for by in over.ASIDE_M[::2])):
        assert re.search(rf"\b{number:g}\b", few), number
    [box] = [one for one in scored.told["boxes"] if one["box"].startswith("No scripted")]
    ways = "a straight line, one fixed way over what the cameras' depth has shown in that, or home"
    assert ways in box["what_there_is"]
    assert pack.WAYS in told_of(scored.told, "What the tools do by themselves.")


def test_what_the_arm_is_sent_beside_the_line_is_told(scored: SimpleNamespace) -> None:
    """The LLM asks for none of it, so a reader who holds the form to the code has to find it there.
    A correction that is new in the transport fails here until it has its sentence."""
    of = {
        "wrist": "So joints 5 to 7 are commanded against that turn, by what they measurably read, "
        f"up to {wrist.MOST_NM:g} N m.",
        "sideways": f"So within {sideways.NEAR_RAD:g} rad of 0 joints 1 and 3 are commanded "
        f"farther ahead, or farther back to stop the arm, by {sideways.MOST_RAD:g} rad at the most "
        "together, for it to turn as one with hold would. That is calibrated beforehand to "
        "RoboLab's robot, from that issue and from episodes that others have published.",
    }
    source = Path(transport.__file__).read_text("utf-8")
    sent = set(re.findall(r"\bself\._(\w+)\.against\(", source))
    assert sent == set(of)
    new = scored.told["answers"]["whats_new"]
    for one in sent:
        assert of[one] in new
    for words in (
        "joint position control follows those.\n\nThe joints are not commanded that line itself",
        "None of them picks a target, changes the line or its time, or plays a motion again.\n- ",
        "make it trail: by its speed there times 0.17 s, and never past its limits.",
        "How far is reckoned at every step from what the joints measurably did in the one before, "
        "and it ends once the arm has shown that it has hold there.",
        # and what comes of it for a move that ends there, and for one that goes by what it feels
        "and the arm holds there. Where it has little hold to the side it may run on past its "
        "place. Such a move has not arrived, and its answer says how fast the arm still turns.",
        "a movement feels no push from there, and its answer says so if that was 2 cm of its way "
        "or more.",
    ):
        assert words in new


def test_the_half_second_that_the_arm_is_held_still_is_told(scored: SimpleNamespace) -> None:
    """Nobody asks for it, and the form wants to know of every such thing."""
    assert transport.SETTLE_STEPS == 8, "the form says half a second"
    answers = scored.told["answers"]
    assert f" {pack.STILL}\n\nLooking: " in answers["whats_new"]
    [box] = [one for one in scored.told["boxes"] if one["box"].startswith("No scripted")]
    held = "For the first half second of an episode the arm was held still, which no LLM asked for."
    assert held in box["what_there_is"]
    tools = told_of(scored.told, "What the tools do by themselves.")
    assert " For the first half second of an episode the arm is held still. Nothing moves " in tools
    assert "the arm had been held still at the start;" in answers["timing_notes"]


def test_a_path_planner_is_told_wherever_the_form_asks_for_it(tmp_path: Path) -> None:
    """The form counts any planner for a track of its own. `travel` has one and no other tool has,
    so what is told turns with the contract: neither text may stand where the other is true."""
    none = "There is no path planner in any of its tools."
    one = "One movement, `travel`, has a path planner in it."
    for allows in (True, False):
        verbs_ = [name for name in settings()["verbs"] if allows or name != "travel"]
        told = pack.pack(
            Flown(tmp_path / f"run{allows}", tasks=TASKS[:1], episodes=1, verbs=verbs_).land(),
            tmp_path / f"out{allows}",
            {},
        )
        answers = told["answers"]
        how, track = answers["lm_action_gen_name"], answers["policy_type"]
        assert (one in how, none in how) == (allows, not allows)
        lays = "SETTLED BY OUR CODE: It has a path planner in it: the LLM names the pose, and a"
        assert (lays in answers["whats_new"]) is allows
        assert track.startswith(f"General Purpose {pack.MODEL.title()} (LM)")
        assert ("policy_type" in told["left_to_fill_in"]) is allows
        [other] = [tool for tool in answers["lm_tools"] if tool.startswith("Other: ")]
        assert other.endswith(
            "it has both: inverse kinematics, and in `travel` a path planner"
            if allows
            else "it has inverse kinematics alone, and no planner"
        )
        [box] = [b for b in told["boxes"] if b["box"].startswith("No scripted actions")]
        assert ("the way that `travel` found by its path planner" in box["what_there_is"]) is allows
        assert ("travel" in json.dumps(told)) is allows
    # and it is the only one of the movements that looks for a way
    own = Path(roboglot_robolab.__file__).parent / "movements"
    searches = [
        path.stem for path in own.glob("*.py") if "def ways(self" in path.read_text("utf-8")
    ]
    assert searches == [pack.PLANNER]


def test_what_a_movement_settles_by_itself_is_told(scored: SimpleNamespace) -> None:
    """A strict reader asks what the code decides that the LLM did not. Each of these is a rule of
    the movement that it is told of, and one that the contract leaves out is not told."""
    settled = pack._settled()
    # what the others do their cards tell to the end
    assert {one.name for one in MOVEMENTS} - set(settled) == {"feel", "give", "press"}
    new = scored.told["answers"]["whats_new"]
    for name, said in settled.items():
        assert re.search(rf"^- `{name}`.*: {re.escape(said)}$", new, re.MULTILINE), name
        assert "`" not in said, f"{name} is told by another's name, which may be left out"
    for name, words in (
        ("take", "0.65 kg or more it lets down again at once where it stood, by our rule, unless"),
        ("take", "it lifts it from there with the hand leaning by 30 degrees, so that one finger"),
        ("take", "Else it stays closed on it as it stands, and the LLM is told the weight and"),
        ("take", "lifts by 1 cm more than it is to and goes down again by that"),
        ("take", "stops the open hand 1 cm or more before the point, it draws back by up to 1 cm"),
        ("take", "the open hand goes there first: to 10 cm before it, or to 6, with either"),
        ("take", "If none does, or what the grip was on is no longer there, nothing moves"),
        ("take", "leans by 14 degrees or more already, and a lift outside 3 to 20 cm it takes for"),
        ("take", "and what it took for light it sets back at once if that turns out heavy later"),
        ("take", "opens, draws back along the fingers by up to 10 cm and ends. For its answer the"),
        ("measure", "it names instead the call that brings it up on its side"),
        ("room", "names up to three places"),
        ("room", "and more only where the LLM asks for them, up to eight"),
        ("room", "works out for up to four of them whether the hand gets over the place with it"),
        ("room", "leaning by the least of a small fixed set of leans that goes"),
        ("carry", "the code reckons where the hand has to be for what it holds to hang over the"),
        ("carry", "Under 0.65 kg or more it leans one that does not lean by 30 degrees, by our"),
        ("carry", "down and back out, that of the least turn first. Where the arm does not get"),
        ("carry", "goes 0.3 m/s with what it knows to be lighter than that and 0.2 m/s with all"),
        ("carry", "A speed over 0.5 m/s it takes for that. At its end the code takes a picture by"),
        ("set_down", "over that place, and lets go of it there although nothing was felt"),
        ("set_down", "It goes quickly until 2 cm over that height or the one that was named"),
        ("set_down", "turns a hand that leans level once the first of what it holds stands"),
        ("set_down", "over 5 cm above that height, or above the one that the LLM named, it does"),
        ("stand_up", "it gives way upwards, by up to 4 cm"),
        ("hop", "or than 8 cm where it says nothing of that, nothing moves"),
        ("hop", "lowers what hangs there until that stands, by up to 10 cm, unless the LLM has"),
        ("hop", "or 1.7 cm or more over its height, counts as failed, so that a chain of calls"),
        ("swing", "by up to 2 cm towards the line and 3 cm away from it"),
        (
            "tip_over",
            "How hard it pushes, how fast and how far round it goes is the code's to find.",
        ),
        ("tip_over", "and the answer names the call that goes by what they show, the other way"),
        (
            "push",
            "that the fingertips would pass over it or that nothing stands on the way, unless",
        ),
        ("push", "gives way up and down, by up to 2 cm"),
        ("wipe", "ends after four control steps without one"),
        ("pull", "the way that the thing went in its last 8 cm"),
        ("pull", "it goes along the length of the thing in the hand by the cameras' depth, the"),
    ):
        assert words in settled[name]
    # and each that asks the looks before it sets out says so
    own = Path(roboglot_robolab.__file__).parent / "movements"
    asks = re.compile(
        r"to_thread\((?:in_the_way|Free\.of)|= Free\.of\(body\)|Ahead\.of\(|def ways\(|"
        r"= loaded\(body\)"
    )
    asking = {path.stem for path in own.glob("*.py") if asks.search(path.read_text("utf-8"))}
    # `bring` does it for the two that go to a grip or a place by its number
    asking = asking & {one.name for one in MOVEMENTS} | {"take", "carry"}
    assert asking == {name for name, said in settled.items() if "the cameras' depth" in said}
    # and each whose answer has a call ready to send
    sends = re.compile(r"(?<!def )\b(?:call|ready)\(")
    offers = {path.stem for path in own.glob("*.py") if sends.search(path.read_text("utf-8"))}
    offers &= {one.name for one in MOVEMENTS}
    told = {name for name, said in settled.items() if re.search(r"answer (?:may )?names?", said)}
    assert offers == told, offers ^ told
    assert {"look_at", "room", "take", "carry", "set_down", "lay_down", "hop"} <= offers
    # only of what the contract allows
    few = pack._whats_new(settings(verbs=["observe", "take", "press", "stop"]))
    assert few.count("SETTLED BY OUR CODE: ") == 1 and settled["take"] in few


def test_a_movement_that_grips_more_than_once_says_so(tmp_path: Path) -> None:
    """The form takes no retry that a hand-written rule sets off. Our code starts none again that
    has failed. But `twist` closes the hand anew on its way, and whoever judges the entry reads it
    from us: of each that the contract allows, and of no other. `hop` did it too, until the LLM
    named each hop of a longer way itself."""
    again = "may close the hand several times in one call, by our rule"
    said = {name for name, words in pack._settled().items() if again in words}
    assert said == {"twist"}
    own = Path(roboglot_robolab.__file__).parent / "movements"
    closes = {
        path.stem: len(re.findall(r"^( *)await body\.close\(\)$", path.read_text("utf-8"), re.M))
        for path in own.glob("*.py")
        if path.stem != "body"
    }
    # `twist` does it in a place of its own after the first one, and none has a loop for it
    loop = r"^( +)(?:for|while) .+:\n(?:(?:\1 .*)?\n)*?\1 +await body\.close\(\)$"
    loops = [one.stem for one in own.glob("*.py") if re.search(loop, one.read_text("utf-8"), re.M)]
    assert not loops and {name for name, count in closes.items() if count > 1} == {"twist"}
    for number, allows in enumerate((["hop"], ["twist"], ["hop", "twist", "set_down"], [])):
        verbs_ = ["observe", "move_tool", "take", *allows, "stop"]
        told = pack.pack(
            Flown(tmp_path / f"run{number}", tasks=TASKS[:1], episodes=1, verbs=verbs_).land(),
            tmp_path / f"out{number}",
            {},
        )
        how = told["answers"]["whats_new"]
        assert (f"SETTLED BY OUR CODE: It {again}" in how) == ("twist" in allows)
        assert ("SETTLED BY OUR CODE: It makes one hop a call." in how) == ("hop" in allows)
        levels = "stops that turn it ends there, the hand still closed"
        assert (levels in how) == ("set_down" in allows)
        assert "and our code does not start it again" in how
        assert "Our code sends none again that was refused or not done" in how
        assert "it lets down again at once where it stood, by our rule, unless the LLM has " in how


def scored_verbs() -> list[str]:
    """What the contract of the scored run allows."""
    contract = Path(roboglot_robolab.__file__).parent / "tasks" / "tabletop.glot"
    [allowed] = re.findall(r"^  allow: \[(.*)\]$", contract.read_text("utf-8"), re.MULTILINE)
    return allowed.split(", ")


def test_what_comes_nearest_to_a_scripted_action_is_told_by_the_contract(tmp_path: Path) -> None:
    """The form takes no motion that a hand-written rule sets off again. So the answer names each
    movement of the contract that goes by one, and says it plainly where there is none. Of what
    the scored contract leaves out not a word is told."""
    whole, scored = [*verbs.robolab_verbs(), "stop"], scored_verbs()
    out = set(whole) - set(scored)
    assert out == {"give", "travel", "twist"}
    none = (
        "No movement that the contract allows closes the hand a second time by itself, and our "
        "code begins none anew that has failed. "
    )
    heavy = "`take`, which lets down again what weighs 0.65 kg or more as it begins to lift that"
    opens = "`hop`, which opens the hand again where it sees something in its way once it has"
    keeps = "a rule of ours keeps `move_tool`, `move_tool_path`, `look_at`, `take`, `carry`, "
    keeps += "`set_down`, `lay_down`, `hop`, `tip_over` and `push` from what was asked"
    for number, allows in enumerate((scored, whole, ["observe", "twist", "stop"], ["press"])):
        told = pack.pack(
            Flown(tmp_path / f"run{number}", tasks=TASKS[:1], episodes=1, verbs=allows).land(),
            tmp_path / f"out{number}",
            {},
        )
        [box] = [b for b in told["boxes"] if b["box"].startswith("No scripted actions")]
        said = box["what_there_is"]
        again = [name for name in allows if pack.AGAIN in pack._settled().get(name, "")]
        assert ("twist" in again) is ("twist" in allows)
        assert (none in said) is (not again)
        assert ("nearest to a motion that a rule sets off again" in said) is bool(again)
        assert all(f"`{name}`" in said for name in again)
        assert (heavy in said) is ("take" in allows)
        assert (opens in said) is ("hop" in allows)
        assert (keeps in said) is ("take" in allows)
        # beside all four that the form's instructions rule out under Scripted logic
        for ruled_out in (
            "motion sequences that are written by hand and run without the LLM choosing them",
            "rules that pick or change actions by the task, the object or the scene",
            "recovery or retry motions that a hand-written rule sets off",
            "rules that override or edit what the LLM asked for",
        ):
            assert ruled_out in said
        assert "A person has to know: is any of the movements one of these?" in said
        named = {name for name in out if f"`{name}`" in json.dumps(told)}
        assert named == out & set(allows)


def test_what_the_prompt_says_of_the_simulator_is_held_up(tmp_path: Path) -> None:
    """The form wants nothing of RoboLab's in a policy, a description of the simulator among it."""
    for number, (prompt, words) in enumerate(
        (
            ("Fly it.\n", " The prompt has no word of RoboLab or of a simulator."),
            (
                "Fly it. The clock is the\nsimulator's. Go.\n",
                "and the prompt has 1 sentence on it: The clock is the simulator's.",
            ),
        )
    ):
        changes = {"prompt_sha256": text_hash(prompt), "glotfile_sha256": text_hash("glot: 1\n")}
        flown = Flown(tmp_path / f"run{number}", tasks=TASKS[:1], episodes=1, **changes)
        experiment = flown.land()
        experiment.keep(prompt, "glot: 1\n")
        told = pack.pack(experiment, tmp_path / f"out{number}", {})
        [box] = [one for one in told["boxes"] if one["box"].startswith("No task-specific")]
        given = " Neither has an answer of the tools that it is given. The server's `robot_list` "
        assert f"{words}{given}" in box["what_there_is"]
        assert box["what_there_is"].endswith("`robolab`, and the pilot does not have it.")


def test_a_path_that_names_the_simulator_is_held_up(tmp_path: Path) -> None:
    """Claude Code tells the LLM where it keeps each picture, and that is under the folder that the
    sessions fly from. Only the ledger knows which that was."""
    prompt = "Fly it.\n"
    changes = {"prompt_sha256": text_hash(prompt), "glotfile_sha256": text_hash("glot: 1\n")}
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, air="/data/robolab/a", **changes)
    experiment = flown.land()
    experiment.keep(prompt, "glot: 1\n")
    told = pack.pack(experiment, tmp_path / "out", {})
    [box] = [one for one in told["boxes"] if one["box"].startswith("No task-specific")]
    assert "and that path had the word `robolab` in it, by the folder" in box["what_there_is"]
    assert "Neither has an answer of the tools" not in box["what_there_is"]
    assert "/data" not in json.dumps(told)


def test_the_figures_in_the_texts_are_the_tools_own(scored: SimpleNamespace) -> None:
    """The contract is what the pilot is allowed, so the verbs that are told are those it names. It
    leaves `give` out: that waits for somebody to take a thing, nobody stands at RoboLab's table,
    and each card costs the LLM attention in every episode. And it leaves out `travel`, whose path
    planner would make the entry a system, and `twist`, which grips again by a rule of its own."""
    out = ("give", pack.PLANNER, "twist")
    ours = [name for name in verbs.robolab_verbs() if name not in out]
    assert scored_verbs() == [*ours, "stop"]
    count = pack._word(len(verbs.robolab_verbs()) + 1)
    assert "by default there is" not in scored.told["answers"]["obs_changes"]
    assert "and the pose of the exterior one. " in scored.told["answers"]["obs_changes"]
    said = scored.told["answers"]["whats_new"]
    for words in (
        f"it has {count} verbs on RoboLab's arm",
        "and open or close, one to six of them in a row",
        "up to twelve at a time",
        "within 5 mm and 3 degrees where the arm stops",
        "within 2 cm and 10 degrees at a waypoint it only passes",
        "That rate is reckoned and not measured: we fitted it to episodes another entry has "
        "published, 0.7 mm a second for each newton over 2.45 and 2 more for each over 4.9.",
        "with the last pixel of the nearer side and the point that lies there",
        "Chaining: up to twelve of these verbs go into one call, in the LLM's order",
        "a speed, which is 0.5 m/s, or 0.3 with something in the hand, where it gives none, and",
        "It ends early where the arm stops making progress, and where what the hand held is gone.",
        "or how far short it stopped, and the arm holds there",
        'Of a path of several moves its tool says: "It ends at the first waypoint not reached, '
        'where a grip closes on nothing and where what the hand held is gone, and says which."',
        "until the fingers have stopped, 2 s at most",
        "ends at the first that is refused or not done, and no move after that one is tried",
        "Where the last of them is `observe`, that look is taken wherever the chain ended.",
    ):
        assert words in said
    said = scored.told["answers"]["lm_context"]
    for words in (
        "within 5 mm and 3 degrees; about how much the hand carries, and how fast that slides out "
        "in motion, reckoned and not measured; about how much hangs on a hand that grips nothing; "
        "how far short",
        "and words in their place where nothing has moved since it last looked",
        "An answer may also name what would go instead or can come next, worked out by a rule in "
        "our code, and nothing of that is played unless the LLM asks for it.",
    ):
        assert words in said


def test_every_movement_is_told_by_its_own_card(scored: SimpleNamespace) -> None:
    """The form wants every component told that has a hand in the arm's actions. So what a movement
    does and what ends it stands there in all the words that the LLM has of it, and a new one whose
    card does not say what ends it fails here."""
    answers, count = scored.told["answers"], pack._word(len(MOVEMENTS))
    new, how = answers["whats_new"], answers["lm_action_gen_name"]
    ends = re.compile(r"\b(?:stops?|until|gives up|only if|not let go|straight line)\b", re.I)
    settled = pack._settled()
    assert list(pack._movements(settings())) == [one.name for one in MOVEMENTS]
    for one in MOVEMENTS:
        assert one.looks or ends.search(one.card), f"what ends {one.name}?"
        still = " (moves nothing)" if one.looks else ""
        more = f" SETTLED BY OUR CODE: {settled[one.name]}" if one.name in settled else ""
        assert f"\n- `{one.name}`{still}: {one.card}{more}\n" in new
    assert f"\n\nMovements: a library of {count} small general skills in code. No LLM is" in new
    # which is what the form calls skills, and what they never do
    assert answers["lm_action_gen"] == "Skills"
    assert how.startswith(
        "The LLM itself, by plain moves of the gripper's tool point, and by our library of "
        f"{count} small general movements in code, two of which only look. "
    )
    assert new.count(pack.NEVER) == 1
    looks = pack._listed([f"`{one.name}`" for one in MOVEMENTS if one.looks])
    assert f"Nothing moves in {looks}: there the code only looks." in new
    tools = answers["lm_tools"][-1]
    assert f"and sizes, grips and places worked out from it, by {looks}. Of " in tools
    assert "of a movement also where something stopped or touched it" in answers["lm_context"]
    assert "a library of small movements in code, with no learned robot" in answers["description"]
    [box] = [one for one in scored.told["boxes"] if one["box"].startswith("No scripted actions")]
    assert "A person has to know: is any of the movements one of these?" in box["what_there_is"]
    [box] = [one for one in scored.told["boxes"] if one["box"].startswith("No task-specific")]
    shaped = "its advice on gripping, some of its tools' defaults and the library of movements, as"
    assert shaped in box["what_there_is"]
    # and what it is fitted to, which is the robot and nothing around it
    known = "What the tools know of RoboLab is its robot, as every controller knows its arm: "
    assert known in box["what_there_is"]
    ends = "None of that hangs on a task, an object or a scene."
    assert f" and where its arm has little hold to the side. {ends}" in box["what_there_is"]
    bare = pack._of_its_robot(settings(action_space="abs_ik"))
    assert bare.startswith(known) and bare.endswith(f" and how the camera sits on the hand. {ends}")


def test_where_the_movements_come_from_is_the_protocols_log(scored: SimpleNamespace) -> None:
    """Every change since the first practice flight has its row there, and so has each movement."""
    page = Path(__file__).parents[1].joinpath(pack.PROTOCOL).read_text("utf-8")
    log = "\n".join(row for row in page.splitlines() if row.startswith("| 2"))
    assert "181 were lost" in log and "A library of small general movements" in log
    for one in MOVEMENTS:
        assert f"`{one.name}`" in log, f"the log has no row that names {one.name}"
    said = told_of(scored.told, "Where the movements come from.")
    assert said in scored.told["answers"]["notes"]
    for words in (
        "over the episodes that another entry has published, all of them together",
        "They are of the same 120 tasks.",
        "the practice engine of our own, on MuJoCo, at the practice tasks and at tables of our own",
    ):
        assert words in said


def test_a_movement_that_is_added_is_told_with_no_word_written_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = "Tap on what is there. x: where. It stops at the third tap. It says how it sounded."
    more = (*MOVEMENTS, replace(MOVEMENTS[-1], name="tap", card=card))
    monkeypatch.setattr("roboglot_robolab.movements.MOVEMENTS", more)
    frozen = settings(verbs=[one.name for one in more])
    said = pack._whats_new(frozen)
    assert f"\n- `tap`: {card}\n" in said
    assert f"a library of {pack._word(len(more))} small general skills" in said


def test_a_run_without_movements_tells_of_none(tmp_path: Path) -> None:
    ours = {one.name for one in MOVEMENTS}
    thin = [name for name in settings()["verbs"] if name not in ours]
    told = pack.pack(
        Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, verbs=thin).land(),
        tmp_path / "out",
        {},
    )
    answers = told["answers"]
    assert answers["lm_action_gen"] == "Direct output"
    assert answers["lm_action_gen_name"] == (
        "The LLM itself, by plain moves of the gripper's tool point. Our own inverse kinematics "
        "turns every way into joint positions. There is no path planner in any of its tools. How "
        "an action comes about stands under What's new."
    )
    said = json.dumps([answers, told["boxes"], told["disclosures"]])
    assert "movement" not in said and "System 0" not in said
    assert not [name for name in ours if f"`{name}`" in said]


ACT = {"kind": "act", "episode": 1, "who": "roboglot", "wall": 1_800_000_000.0}


def test_a_move_is_what_one_decision_brings_about() -> None:
    log = [
        {"kind": "begin", "episode": 1},
        # no LLM asked for the half second in which the arm is held still at the start
        {**ACT, "stood_s": 9.0, "played": 8, "why": "settling"},
        {"kind": "observe", "episode": 1, "who": "roboglot", "stood_s": 5.0, "took_s": 3.0},
        *played([[1, 2, 2], [7]], 1),
        # the pictures' own time is no thinking, so this goes on with the move before it
        {"kind": "observe", "episode": 1, "who": "roboglot", "stood_s": 0.1, "took_s": 6.0},
        {**ACT, "stood_s": 6.4, "played": 3},
        # sent as the episode was over, and never played
        {**ACT, "stood_s": 9.0, "played": 0},
        # neither the runner nor the keeper is the pilot
        {**ACT, "who": far.WHO, "stood_s": 9.0, "played": 50},
        {**ACT, "who": "keeper", "stood_s": 9.0, "played": 50},
        *played([[4]], 2),
    ]
    assert pack.moves(log, 1) == [5, 10]
    assert pack.moves(log, 2) == [4]
    assert pack.moves(log, 3) == []


def test_all_that_one_answer_asked_for_is_one_move() -> None:
    """Between two steps of a chain, or two calls of one answer, a loaded computer took over half a
    second to hand the second on, and nobody decided anything there."""
    log = [
        {**ACT, "wall": 100.0, "stood_s": 9.0, "played": 4},
        {**ACT, "wall": 103.0, "stood_s": 1.2, "played": 5},
        {**ACT, "wall": 120.0, "stood_s": 0.8, "played": 6},
    ]
    assert pack.moves(log, 1) == [4, 5, 6]
    assert pack.moves(log, 1, [(90.0, 104.0), (104.5, 121.0)]) == [9, 6]


def test_the_action_horizon_is_counted_in_the_far_ends_log(
    scored: SimpleNamespace, tmp_path: Path
) -> None:
    assert scored.told["numbers"]["moves"] == {
        "count": 2400,
        "median_steps": 15,
        "fewest_steps": 4,
        "most_steps": 200,
    }
    assert scored.told["answers"]["action_horizon"] == (
        "Varies with what the LLM asks for: a median of 15 actions an answer, from 4 to 200"
    )
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1)
    flown.fly(TASKS[0], 0, moves=())
    assert answers_of(tmp_path, flown)["action_horizon"].startswith("TO FILL IN by whoever ran")


def test_what_happens_to_a_full_context_and_a_broken_session_is_counted(
    scored: SimpleNamespace, tmp_path: Path
) -> None:
    said = scored.told["answers"]["lm_context"]
    assert (
        "once its context nears 1,000,000 tokens, or the LLM's own limit where that is less. That "
        "happened in 2 of 1200 sessions, and the fullest held 967,000 tokens. And it takes the "
        "oldest pictures out, without a word, once all of them together are too much for one "
        "request. That shows in an answer that had less to read than the one before it, and did in "
        "1 of 1200 sessions."
    ) in said
    for words in (
        "and are sent as JPEG. With each come the pixel where the tool point is and which way x "
        "and y run there, by the camera's calibration, and the path of the file",
        "They stay in the session, but for what is said under Limits.",
    ):
        assert words in said
    assert (
        'the words "Continue from where you left off.", while the simulator stood still. That '
        "happened in 2 of 1200 sessions."
    ) in said
    assert "a new session, an empty working folder and a new configuration folder" in said
    for part in ("Observation history", "Text history", "Feedback", "External memory", "Limits"):
        assert f"\n\n{part}: " in said

    # a session whose record adds up to nothing was not counted, which is not the same as never
    flown = Flown(
        tmp_path / "run",
        tasks=TASKS[:1],
        episodes=2,
        session={"environment": {}, "own_sign_in": True},
    )
    flown.fly(TASKS[0], 0)
    flown.lines[-2]["told"] = {}
    said = answers_of(tmp_path, flown)["lm_context"]
    assert "once its context nears a limit that is Claude Code's own." in said
    assert "in 0 of 1 session, and the fullest held 40,000 tokens. And it takes" in said
    assert "1 session had no count of this." in said
    assert "a new configuration folder" not in said


@pytest.mark.parametrize(
    ("lab", "sim", "said"),
    [
        ("2.3.2.post1", "5.1.0.0", "IsaacLab 2.3 / IsaacSim 5.1"),
        ("2.2.0", "5.1.0.0", "Other: IsaacLab 2.2.0 / IsaacSim 5.1.0.0"),
        ("0.44.9", "5.0.0.0", "IsaacLab 2.2 / IsaacSim 5.0"),
        ("unknown", "5.1.0.0", "TO FILL IN by whoever ran the simulator"),
    ],
)
def test_the_simulators_versions_are_the_engines_word(
    tmp_path: Path, lab: str, sim: str, said: str
) -> None:
    versions = {**VERSIONS, "isaaclab": lab, "isaacsim": sim}
    flown = Flown(tmp_path / "run", versions=versions, tasks=TASKS[:1], episodes=1)
    told = pack.pack(flown.land(), tmp_path / "out", {})
    assert told["answers"]["isaac_version"].startswith(said)
    # and where its package has another number than its release, that is said beside it
    apart = "Isaac Lab numbers its Python package apart from its releases: 0.44.9 is of 2.2."
    assert (apart in told_of(told, "The simulator is robolab ")) is lab.startswith("0.")


def test_cameras_are_named_as_the_form_names_them(tmp_path: Path) -> None:
    names = ("wrist_cam", "over_shoulder_right_camera", "one_of_ours")
    cameras = [{"name": name, "width": 64, "height": 48} for name in names]
    flown = Flown(tmp_path / "run", cameras=cameras, tasks=TASKS[:1], episodes=1)
    answers = answers_of(tmp_path, flown)
    assert answers["cameras"] == [
        "Wrist camera (RGB)",
        "Exterior camera right (RGB)",
        "Other: one_of_ours (RGB)",
        "Depth from any camera (name it)",
        "Other: depth of wrist_cam, over_shoulder_right_camera and one_of_ours",
    ]
    assert "it looks through three RGB-D cameras" in answers["description"]
    assert "one_of_ours at 64x48" in answers["lm_context"]
    # what a policy does not have by default is told where the form asks for just that
    assert (
        " Beside the two cameras that a policy has by default there is over_shoulder_right_camera "
        "and one_of_ours, by a preset of RoboLab's own. "
    ) in answers["obs_changes"]
    assert "and the pose of the exterior ones. " in answers["obs_changes"]


@pytest.mark.parametrize(
    ("noise", "words"),
    [
        ([], "Tasks, scenes, initial poses, lighting, physics, success checks and time limits"),
        ([0.1, 30.0], "Initial poses were randomized, by RoboLab's own --init-pose-noise 0.1 30."),
    ],
)
def test_layouts_that_were_moved_are_no_unmodified_poses(
    tmp_path: Path, noise: list[float], words: str
) -> None:
    said = answers_of(tmp_path, init_pose_noise=noise)["obs_changes"]
    assert words in said
    assert ("scenes, initial poses, lighting" in said) == (not noise)
    assert f"`bridge/robolab/run.py` of Roboglot at {ROBOGLOT}" in said


def test_code_that_no_commit_has_gets_no_link(tmp_path: Path) -> None:
    changes = {"roboglot": {"commit": f"{ROBOGLOT}+changes"}}
    experiment = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, **changes).land()
    told = pack.pack(experiment, tmp_path / "out", {}, rehearsal=True)
    assert told["left_to_fill_in"]["code_link"] == [
        "the submitter: a link to what was flown, which is at no commit that is known"
    ]


def test_nothing_is_attested_to_by_a_program(scored: SimpleNamespace) -> None:
    boxes = scored.told["boxes"]
    assert [one["box"] for one in boxes] == list(pack.BOXES)
    assert len(boxes) == 8
    for one in boxes:
        assert f"- [ ] {one['box']}\n  {one['what_there_is']}\n" in scored.form
    assert "- [x]" not in scored.form
    said = " ".join(one["what_there_is"] for one in boxes)
    assert "1200 episodes of 1200 are in" in said
    assert "the default layouts, 10 runs of each of 120 tasks" in said
    assert "RoboLab's subtask checks were on: every row has a score." in said


def test_rows_without_a_score_are_held_up(tmp_path: Path) -> None:
    """The form's instructions: without subtask progress checking, results have no score."""
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=3)
    flown.fly(TASKS[0], 1, score=None)
    told = pack.pack(flown.land(), tmp_path / "out", {})
    [box] = [one for one in told["boxes"] if one["box"].startswith("Results follow the official")]
    assert "1 row of 3 have no score of RoboLab's subtask checks" in box["what_there_is"]
    assert "every row has a score" not in box["what_there_is"]


# ── the disclosures ───────────────────────────────────────────────────────────────────────────


def told_of(told: Mapping[str, Any], lead: str) -> str:
    """The one disclosure that begins so."""
    [said] = [one for one in told["disclosures"] if one.startswith(lead)]
    return str(said)


def test_what_a_reader_has_to_be_told_is_told_of_the_scored_run(scored: SimpleNamespace) -> None:
    told = scored.told
    assert told["disclosures"][0] == (
        "Nothing is left out, and nothing was flown twice: 1200 episodes, 10 runs of each of 120 "
        "tasks."
    )
    # what happened to no episode is said as well
    assert told_of(told, "How the episodes ended.").endswith(
        "In 1200 of 1200 episodes it did so before the session had ended. Whichever ended first, "
        "an episode counts as RoboLab's row says."
    )
    assert told_of(told, "Time.") == (
        "Time. In one episode the robot stands and waits for its pilot for 90 minutes at most, all "
        "together. What the simulator takes to play a move is not counted, and neither is a wait "
        "for a limit or an outage. 0 of 1200 sessions used them up."
    )
    assert "every row is of the run that the LLM flew" in told_of(told, "Second starts.")
    assert told_of(told, "Verdicts.") == "Verdicts. Every row has one."
    assert told_of(told, "Sessions that could not act.").endswith("There was none.")
    assert "No layout was moved." in told_of(told, "The simulator is robolab ")
    assert "name no other" in told_of(told, "Other LLMs.")
    said = told_of(told, "Broken sessions.")
    assert "That happened in 2 of 1200 sessions." in said
    assert "The reasons: once rate_limit; once connection; once the session fell silent." in said
    assert "the fullest held 967,000 tokens. And it takes" in told_of(told, "Full sessions.")
    for one in told["disclosures"]:
        assert f"- {one}\n" in scored.form


def test_one_episode_is_told_as_one(tmp_path: Path) -> None:
    experiment = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1).land()
    told = pack.pack(experiment, tmp_path / "out", {})
    assert told["disclosures"][0] == (
        "Nothing is left out, and nothing was flown twice: 1 episode, 1 run of 1 task."
    )
    assert "In 1 of 1 episode " in told_of(told, "How the episodes ended.")


def test_what_went_wrong_is_told_in_sentences(tmp_path: Path) -> None:
    [task] = TASKS[:1]
    flown = Flown(tmp_path / "run", tasks=[task], episodes=7)
    flown.fly(task, 0, how="pilot_done")
    flown.fly(task, 1, how="out_of_time", why="it had 90 minutes")
    flown.fly(task, 2, how="engine_died", why="it ended with exit code 1", row_lost=True)
    flown.fly(task, 3, row_lost=True)
    flown.fly(task, 4, success=None)
    flown.fly(task, 5, grounded=["the robot's server did not come up", "exit code 1: no space."])
    flown.fly(
        task,
        6,
        grounded=["the robot's server did not come up"],
        waits=[
            ("rate_limit: over", 60.0),
            ("it ended with exit code 1 and no result: no memory", 30.0),
            ("rate_limit: over again", 60.0),
        ],
        limit_waits=[[1.0, 2.0]],
        by_llm={LLM: {}, f"{LLM}-20261001": {}, "claude-haiku-4-5-20251001": {}},
    )
    told = pack.pack(flown.land(), tmp_path / "out", {})
    said = told_of(told, "How the episodes ended.")
    assert "In 4 of 7 episodes it did so before the session had ended. " in said
    for how in ("pilot_done", "out_of_time", "engine_died"):
        assert f" Once {HOW[how]}." in said
    assert told_of(told, "Time.").endswith(" 1 of 7 sessions used them up.")
    assert (
        "1 episode of these had ended when the simulator failed, before it wrote the row, and "
        "1 episode had been cut off in the air."
    ) in told_of(told, "Second starts.")
    assert "1 row with no verdict, as RoboLab wrote them (`success: null`): Task000 run 4." in (
        told_of(told, "Verdicts.")
    )
    assert (
        "3 sessions, each before its LLM had asked for a step, so the next session flew the "
        "episode. The reasons: 2 times the robot's server did not come up; once exit code 1: no "
        "space."
    ) in told_of(told, "Sessions that could not act.")
    said = told_of(told, "Broken sessions.")
    assert (
        "in 1 of 7 sessions. The reasons: 2 times rate_limit; once it ended with exit code 1 and "
        "no result. Claude Code waited for a usage limit by itself in 1 of 7 sessions, and nothing "
        "is said to the LLM then."
    ) in said
    assert "a lost connection or a crash of Claude Code, went on with its own history" in said
    assert told_of(told, "Other LLMs.").endswith(": claude-haiku-4-5-20251001 in 1 session.")
    # what no other question of the form has room for is in the notes that are sent
    for lead in ("How the episodes ended.", "Second starts.", "Verdicts.", "Other LLMs."):
        assert told_of(told, lead) in told["answers"]["notes"]


def test_how_long_an_episode_took_is_not_told_where_nobody_knows_it(tmp_path: Path) -> None:
    """The runner died in the evening and was started again in the morning, and the episode it died
    with was said to have taken the whole night."""
    [task] = TASKS[:1]
    flown = Flown(tmp_path / "run", tasks=[task], episodes=3)
    for run, how in enumerate(("episode_over", "runner_died", "episode_over")):
        flown.fly(task, run, how=how)
    ended = {line["run"]: line for line in flown.lines if line["event"] == "ended"}
    ended[1]["time"] += 36_000.0  # written by the next runner
    ended[2]["time"] -= 3_600.0  # the computer's clock was set back while it flew
    pack.pack(flown.land(), tmp_path / "out", {})
    accounts = (tmp_path / "out" / "episodes.jsonl").read_text("utf-8").splitlines()
    assert [json.loads(line)["minutes"] for line in accounts] == [0.02, None, None]


def test_a_long_list_is_cut_and_says_so(tmp_path: Path) -> None:
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=25)
    for run in range(25):
        flown.fly(TASKS[0], run, success=None, grounded=[f"reason {run} " + "and so on " * 90])
    told = pack.pack(flown.land(), tmp_path / "out", {})
    assert "Task000 run 19; and 5 more, which episodes.jsonl has." in told_of(told, "Verdicts.")
    said = told_of(told, "Sessions that could not act.")
    assert said.count("once reason") == 20 and said.count(" ...") == 20 and len(said) < 5000


def test_the_tools_are_told_with_what_they_do_by_themselves(scored: SimpleNamespace) -> None:
    said = told_of(scored.told, "Its tools.")
    assert "The LLM has four of the ten tools of Roboglot's MCP server and no other: " in said
    assert not [name for name in KEPT_BACK if f"`{name}`" in said]
    count = pack._word(len(verbs.robolab_verbs()) + 1)
    assert f"it has the arm's {count} verbs, and through `robot_run_verbs` up to twelve " in said
    for name in (*OFFERED, *verbs.robolab_verbs(), "stop"):
        assert f"`{name}`" in said
    looks = [f"`{name}`" for name, verb in verbs.robolab_verbs().items() if verb.read_only]
    assert looks[:4] == ["`observe`", "`locate`", "`zoom`", "`report_state`"]
    assert f"{pack._listed(looks)} look, and cost no simulated time" in said
    said = told_of(scored.told, "What the tools do by themselves.")
    for words in (
        "Nothing moves before the LLM has given a verdict on the task.",
        "is refused before the start, with the reason",
        "No plain verb picks a target, corrects one or tries anything twice.",
        "ends at the first that is refused or not done, and leaves out every move after it. Where "
        "the last of them is `observe`, that look is taken all the same.",
        "every joint turns back to where it began",
        "Once a session has ended, the arm is held to what it was told last",
    ):
        assert words in said


def test_the_practice_that_is_told_is_the_protocols(scored: SimpleNamespace) -> None:
    """The page is what the authors hold themselves to, so nothing else may be told of it."""
    page = Path(__file__).parents[1].joinpath(pack.PROTOCOL).read_text("utf-8")
    seed, _, sizes = pack.GROUPS.partition(":")
    first, second, third = map(int, sizes.split(","))
    assert first + second + third == pack.TASKS
    for group, count, skip in (
        ("Practice", first, ""),
        ("Check", second, f" --task-draw-skip {first}"),
        ("Rest", third, f" --task-draw-skip {first + second}"),
    ):
        flags = f"--task-shuffle-seed {seed} --task-draw {count}{skip}"
        assert re.search(rf"^\| {group} \| {count} \| `{flags}` \|", page, re.MULTILINE)
    said = " ".join(page.replace("**", "").split())
    for words in ("`--init-pose-noise 0.1`", "The authors have read the public files of all 120"):
        assert words in said
    # of what others flew, what was read for and what came of it
    for words in (
        "the records of their episodes over the whole benchmark among it, for how the simulated "
        "hand behaves when it closes, holds and lets go, for how the arm turns where it has little "
        "hold to the side, and for what made their pilots fail.",
        "So counts over the same 120 tasks have shaped the prompt's advice on gripping and some of "
        "the tools' defaults. Only what holds for any object was taken from there",
    ):
        assert words in said and words in pack.READ
    # and what the harness does since then has its row in the page's log
    log = [row for row in page.splitlines() if "| Read in others' episodes" in row]
    assert any("LLM ends its turn while the episode still runs" in row for row in log)
    notes, disclosed = scored.told["answers"]["notes"], scored.told["disclosures"]
    for one in (pack.PRACTICE, pack.READ):
        assert one in notes and one in disclosed
    for words in (
        "RoboLab's public files and MuJoCo for the physics and the pictures",
        f"The seed {seed} draws 40 of the 120 tasks to practise on, 24 for one check",
        "56 that no pilot of ours flies before the scored run",
        "the 40 are among the 120 that are scored",
        "`--init-pose-noise 0.1`",
    ):
        assert words in pack.PRACTICE
    # no program can know that it went so
    assert scored.told["left_to_fill_in"]["notes"] == [
        "the submitter: that it went so, by that log, or what went otherwise"
    ]


def test_a_session_that_signs_in_as_the_computer_does_is_not_told_as_new(tmp_path: Path) -> None:
    changes = {"session": {"own_sign_in": True}}
    experiment = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, **changes).land()
    told = pack.pack(experiment, tmp_path / "out", {})
    said = told_of(told, "Each episode has a Claude Code session of its own")
    assert "signed in as Claude Code is on that computer" in said
    assert "new configuration folder" not in said


def test_the_prompt_and_the_contract_are_in_the_folder(tmp_path: Path) -> None:
    prompt, contract = "Fly it.\n", "glot: 1\n"
    changes = {"prompt_sha256": text_hash(prompt), "glotfile_sha256": text_hash(contract)}
    experiment = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, **changes).land()
    experiment.keep(prompt, contract)
    out = tmp_path / "out"
    said = told_of(pack.pack(experiment, out, {}), "One system for every task: ")
    assert said.endswith("In this folder: pilot.md and contract.glot.")
    assert (out / "pilot.md").read_text("utf-8") == prompt
    assert (out / "contract.glot").read_text("utf-8") == contract
    listed = json.loads((out / "manifest.json").read_text("utf-8"))["files"]
    assert {"pilot.md", "contract.glot"} < {file["path"] for file in listed}

    write(experiment.prompt, ["Fly it well."])
    with pytest.raises(Refusal, match=r"pilot\.md is not the text whose hash was frozen"):
        pack.pack(experiment, tmp_path / "again", {})


def test_answers_that_are_read_from_other_code_than_flew_are_not_for_the_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    experiment = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1).land()
    known = pack.check(experiment).practice
    monkeypatch.setattr(pack, "Code", lambda: SimpleNamespace(hash=lambda: "3" * 64))
    assert pack.check(experiment).practice == [
        *known,
        "the code it is packed with is not the code that flew, and the answers on the harness are "
        f"read from it: pack it from a checkout of {ROBOGLOT}",
    ]


# ── the groups of the protocol ────────────────────────────────────────────────────────────────


def test_the_whole_benchmark_is_told_by_the_protocols_groups(scored: SimpleNamespace) -> None:
    numbers, notes = scored.told["numbers"], scored.told["answers"]["notes"]
    assert numbers["successes"] == 540
    groups = (
        ("Practice, 1 to 40", 40, 0),
        ("Check, 41 to 64", 24, 40),
        ("Rest, 65 to 120", 56, 64),
    )
    assert list(numbers["groups"]) == [name for name, _count, _skip in groups]
    for name, count, skip in groups:
        members = draw(TASKS, 20261222, count, skip)
        won, of = sum(TASKS.index(task) % 10 for task in members), 10 * count
        assert numbers["groups"][name] == {
            "tasks": count,
            "names_sha256": pack.names_hash(members),
            "episodes": of,
            "successes": won,
            "success_rate": won / of,
            "wilson_95": wilson(won, of),
        }
        low, high = wilson(won, of)
        assert (
            f"{name}: {won} of {of} episodes, {won / of:.1%} (Wilson 95% interval {low:.1%} to "
            f"{high:.1%})"
        ) in notes
        assert f"| {name} | {count} | {won} of {of}, {won / of:.1%} |" in scored.form
    assert "Success. 540 of 1200 episodes, 45.0% (Wilson 95% interval 42.2% to 47.8%)." in notes
    # ten runs of one task say less than ten tasks do
    assert "The runs of one task are none, so they are narrower than they should be." in notes


def test_other_groups_go_by_their_numbers_alone() -> None:
    benchmark: Any = SimpleNamespace(tasks=TASKS)
    practice: Any = SimpleNamespace(tasks=TASKS[:3])
    assert list(pack.grouped(benchmark, None)) == list(pack.grouped(benchmark, pack.GROUPS))
    assert list(pack.grouped(benchmark, "7:60,60")) == ["1 to 60", "61 to 120"]
    assert pack.grouped(practice, None) == {}
    assert list(pack.grouped(practice, "7:2,1")) == ["1 to 2", "3 to 3"]


# ── what is published ─────────────────────────────────────────────────────────────────────────


def test_no_credential_is_in_what_is_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """None of these is real. One is this shell's, with a line's end on it, one the engine's, and
    the others only look like one."""
    signed, given = "signed-in-with-this", 'a "word" with\\marks'
    shaped, borne = "sk-ant-" + "looks-like-one", "abcdefgh.ijkl"
    # as clouds give them out
    static, token = (
        "v1." + "Cm" * 30 + ".AAAA",
        ".".join(["eyJ" + "hbGci" * 4, "e30" * 5, "s" * 20]),
    )
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", f"{signed}\r\n")
    engine = {
        "command": ["C:/Users/that-user/venv/python.exe", "/home/that-user/run.py", "--headless"],
        "env": {"DOWNLOAD_TOKEN": given, "KEYS": "1", "ACCEPT_EULA": "Y"},
        "cwd": "/home/that-user",
    }
    [task] = TASKS[:1]
    flown = Flown(tmp_path / "run", tasks=[task], episodes=3, engine=engine)
    words = f"{signed}, {given}, bearer {borne}, {static}, {token}"
    flown.fly(task, 0, how="session_failed", why=words)
    flown.fly(task, 1, grounded=[f"exit code 1: {shaped}"])
    flown.fly(task, 2, why="cut short in the middle of one \ud83d")
    out = tmp_path / "out"
    pack.pack(flown.land(), out, {})
    written = [path for path in out.rglob("*") if path.is_file()]
    assert len(written) > 5
    for path in written:
        data = path.read_bytes()
        told = (signed, given, json.dumps(given)[1:-1], shaped, borne, static, token, "that-user")
        for secret in told:
            assert secret.encode() not in data, path
    first, second, third = (
        json.loads(line) for line in (out / "episodes.jsonl").read_text("utf-8").splitlines()
    )
    assert first["why"] == "<removed>, <removed>, bearer <removed>, <removed>, <removed>"
    assert second["sessions_that_could_not_act"] == ["exit code 1: <removed>"]
    # half a character, which words that were cut short can end in, stops nothing
    assert third["why"] == "cut short in the middle of one \ud83d"
    assert "once exit code 1: <removed>." in (out / "form.md").read_text("utf-8")
    flown_with = json.loads((out / "manifest.json").read_text("utf-8"))["flown_with"]
    assert flown_with["engine"] == {
        "command": ["python.exe", "run.py", "--headless"],
        "env": ["ACCEPT_EULA", "DOWNLOAD_TOKEN", "KEYS"],
    }
    # and one character is no secret, or every 1 would be gone
    assert flown_with["roboglot"]["version"] == "0.37.0" and first["episode_step"] == 30


def test_a_credential_in_robolabs_own_files_stops_the_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "signed-in-with-that")
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1)
    experiment, out = flown.land(), tmp_path / "out"
    log = flown.folder(TASKS[0]) / "output" / "Task000Env" / "log_0.json"
    write(log, ['{"said": "signed-in-with-that"}'])
    with pytest.raises(Refusal, match=r"log_0\.json") as refused:
        pack.pack(experiment, out, {})
    assert "signed-in-with-that" not in str(refused.value)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["run"]

    write(log, ["{}"])
    pack.pack(experiment, out, {})
    assert (out / "output" / "Task000Env" / "log_0.json").read_text("utf-8") == "{}\n"


def test_the_scored_run_is_called_nothing_else(scored: SimpleNamespace) -> None:
    assert "label" not in scored.told and "not_to_be_sent" not in scored.told
    assert scored.form.startswith("# RoboLab submission\n")
    for path in scored.out.rglob("*"):
        assert pack.LABEL not in path.name
        assert not path.is_file() or pack.LABEL.encode() not in path.read_bytes()


# ── what is told only where it is so ──────────────────────────────────────────────────────────


def test_what_the_runner_says_to_a_pilot_that_stops_too_early_is_told_word_for_word(
    tmp_path: Path,
) -> None:
    words = "It still runs, N s are left. Go on."
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=4, session={"send_on": words})
    flown.fly(TASKS[0], 0, sent_on=2)
    flown.fly(TASKS[0], 1, sent_on=1)
    flown.fly(TASKS[0], 2, sent_on=0)
    told = pack.pack(flown.land(), tmp_path / "out", {})
    said = told["answers"]["lm_harness_name"]
    assert 'It is the same for every task and every episode: "It still runs, N s are left.' in said
    assert said.endswith(
        "The simulated seconds left are the only thing in it that changes. It is sent at most "
        "three times in a row without a move or a wait in between, and then the session ends."
    )
    said = told_of(told, "Turns that ended too early.")
    assert words in said
    assert said.endswith("It was sent 3 times, in 2 of 3 sessions. 1 session had no count of this.")
    assert said in told["answers"]["notes"]
    ends = "Where it ends its turn before that, it is told that the episode still runs, as Harness"
    assert ends in told["answers"]["lm_context"]
    [box] = [one for one in told["boxes"] if one["box"].startswith("No task-specific")]
    assert " and the message for a pilot that ends its turn too early, as" in box["what_there_is"]


def test_a_run_in_which_no_pilot_stopped_too_early_says_so(tmp_path: Path) -> None:
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=2, session={"send_on": "Go on."})
    for run in range(2):
        flown.fly(TASKS[0], run, sent_on=0)
    told = pack.pack(flown.land(), tmp_path / "out", {})
    said = told_of(told, "Turns that ended too early.")
    assert said.endswith("It was sent in none of 2 sessions.")


@pytest.mark.parametrize("session", [{}, {"send_on": ""}])
def test_a_pilot_that_is_told_nothing_is_not_said_to_be(
    tmp_path: Path, session: dict[str, Any]
) -> None:
    experiment = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=1, session=session).land()
    told = pack.pack(experiment, tmp_path / "out", {})
    assert told["answers"]["lm_harness_name"].endswith("over MCP.")
    assert not any(said.startswith("Turns that ended too early.") for said in told["disclosures"])
    said = told["answers"]["lm_context"]
    assert "No result of a success check reaches the LLM in any form while the episode runs" in said
    ends = "Where it ends its turn before that, its session is over, and nobody tells it that the "
    assert f"{ends}episode still runs.\n\n" in said
    assert "the message for a pilot" not in json.dumps(told)


def test_the_prompt_says_of_its_own_success_what_the_form_is_told() -> None:
    said = Path(roboglot_robolab.__file__).with_name("pilot.md").read_text("utf-8")
    assert "Nobody tells you whether the job counts as done" in said
    told = pack._context(settings(), [], {})
    assert "The prompt says that nobody tells it whether the job counts as done." in told
