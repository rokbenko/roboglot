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
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("roboglot_robolab")

import roboglot_robolab
from roboglot_robolab.evalrun import engine, far, pack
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
THINKS_S, LOOKS_S = 12.0, 0.4
"""How long the LLM of these runs takes to decide, and the simulator to give it its pictures."""
TOLD = {"llms": [LLM], "compactions": 0, "largest_context": 40_000}


def settings(**changes: Any) -> dict[str, Any]:
    """What `run` freezes for the scored run. A group of settings is changed by its members."""
    made: dict[str, Any] = {
        "llm": LLM,
        "effort": "high",
        "claude_code": "2.1.354",
        "prompt_sha256": "0" * 64,
        "glotfile_sha256": "1" * 64,
        "action_space": "joint",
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
            "environment": {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "1000000"},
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
        cameras: Sequence[Mapping[str, Any]] = CAMERAS,
        slots: int = 1,
        **changes: Any,
    ) -> None:
        """`named`, `versions` and `cameras` are what its engines say of themselves."""
        self.experiment = Experiment.freeze(root, settings(**changes))
        self.named, self.versions, self.cameras = named, dict(versions), list(cameras)
        self.now = 1_800_000_000.0
        self.lines: list[dict[str, Any]] = []
        self.rows: dict[str, list[str]] = {}
        self.logs: dict[str, list[dict[str, Any]]] = {}
        self.say("experiment", id=self.experiment.id)
        self.say("runner", pid=1, slots=slots, max_sessions=2000)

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
        row_lost: bool = False,
        **told: Any,
    ) -> None:
        """One episode, from its session's start to its row. `moves` are the control steps of each
        part of each, `grounded` why earlier sessions could not act, `waits` why and for how long
        this one was broken off, and `told` what its record adds up to besides."""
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
        self.logs[task] += played(moves, run + 1)
        steps = sum(map(sum, moves))
        self.say("ended", **at, how=how, why=why, played=steps, told={**TOLD, **told})
        if row_lost:
            self.say("row_lost", **at, why="it ended with exit code 1")
        row = {"env_name": env, "run": run, "episode": run, "success": success}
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
    out = tmp_path_factory.mktemp("packed") / "out"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pack, "TASKS_SHA256", pack.names_hash(TASKS))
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
    """The table was held to the form's own `questionnaire.json` by a script, on 22 December 2026:
    50 questions, 40 of which have to be answered."""
    assert len(IDS) == len(set(IDS)) == 50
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


def test_what_only_a_person_can_say_is_marked_with_who_that_is(scored: SimpleNamespace) -> None:
    left = scored.told["left_to_fill_in"]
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
    }
    for name, said in left.items():
        assert f"(`{name}`), by {said[0]}\n" in scored.form
    # one that stands inside an answer is taken out of it whole, and nothing after it
    assert left["timing_notes"] == [
        "whoever ran the simulator: where that computer stood, and whether its simulators shared "
        "one GPU"
    ]
    # what is best left empty says so, and nothing the form requires does
    empty = [name for name, said in scored.told["answers"].items() if "LEAVE EMPTY" in said]
    assert empty == ["model_link", "model_access_private", "citation"]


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
    assert answers["lm_model"] == (
        "Anthropic's Claude Opus 5.6 (claude-opus-5-6) at effort high, hosted by Anthropic and "
        "reached through Claude Code, signed in with a Claude subscription"
    )
    assert "Claude Code 2.1.354, headless" in answers["lm_harness_name"]
    assert "Roboglot 0.37.0, over MCP" in answers["lm_harness_name"]
    assert "Up to three simulators ran at a time." in answers["timing_notes"]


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
            "our own inverse kinematics turns it into joint positions, and RoboLab's stock joint "
            "position control follows those",
            "AbsIK",
        ),
        (
            "abs_ik",
            "End-effector pose",
            "RoboLab's stock differential inverse kinematics follows it",
            "our own inverse kinematics turns it",
        ),
    ],
)
def test_the_way_of_control_is_the_one_that_was_flown(
    tmp_path: Path, space: str, target: str, words: str, never: str
) -> None:
    answers = answers_of(tmp_path, action_space=space)
    assert answers["action_target"] == target
    assert words in answers["lm_action_gen_name"]
    assert ("so their names end in `AbsIK`" in answers["obs_changes"]) == (space == "abs_ik")
    assert never not in answers["lm_action_gen_name"] + answers["obs_changes"]
    for told in ("There is no planner", "nothing avoids an obstacle", "Nothing retries"):
        assert told in answers["lm_action_gen_name"]
    # the one way that no LLM chose is told wherever the straight ones are
    for name in ("lm_action_gen_name", "whats_new"):
        assert "every joint turns back to where it began" in answers[name]


def test_the_figures_in_the_texts_are_the_tools_own(scored: SimpleNamespace) -> None:
    """The contract is what the pilot is allowed, so the verbs that are told are those it names."""
    contract = Path(roboglot_robolab.__file__).parent / "tasks" / "tabletop.glot"
    [allowed] = re.findall(r"^  allow: \[(.*)\]$", contract.read_text("utf-8"), re.MULTILINE)
    assert len(allowed.split(", ")) == 9
    said = scored.told["answers"]["whats_new"]
    for words in (
        "it has nine verbs on RoboLab's arm",
        "or up to six in a row",
        "up to twelve at a time",
        "within 5 mm and 3 degrees where the arm stops",
        "within 2 cm and 10 degrees at a waypoint it only passes",
    ):
        assert words in said
    said = scored.told["answers"]["lm_action_gen_name"]
    assert "until the fingers have stopped, 2 s at most" in said


def test_a_move_is_what_one_decision_brings_about() -> None:
    log = [
        {"kind": "begin", "episode": 1},
        {"kind": "observe", "episode": 1, "who": "roboglot", "stood_s": 5.0, "took_s": 3.0},
        *played([[1, 2, 2], [7]], 1),
        # the pictures' own time is no thinking, so this goes on with the move before it
        {"kind": "observe", "episode": 1, "who": "roboglot", "stood_s": 0.1, "took_s": 6.0},
        {"kind": "act", "episode": 1, "who": "roboglot", "stood_s": 6.4, "played": 3},
        # sent as the episode was over, and never played
        {"kind": "act", "episode": 1, "who": "roboglot", "stood_s": 9.0, "played": 0},
        # neither the runner nor the keeper is the pilot
        {"kind": "act", "episode": 1, "who": far.WHO, "stood_s": 9.0, "played": 50},
        {"kind": "act", "episode": 1, "who": "keeper", "stood_s": 9.0, "played": 50},
        *played([[4]], 2),
    ]
    assert pack.moves(log, 1) == [5, 10]
    assert pack.moves(log, 2) == [4]
    assert pack.moves(log, 3) == []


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
        "Varies, since the LLM chooses every move: a median of 15 actions a call, from 4 to 200"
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
        "happened in 2 of 1200 sessions, and the fullest held 967,000 tokens."
    ) in said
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
    assert "in 0 of 1 session, and the fullest held 40,000 tokens. It was not counted in 1" in said
    assert "a new configuration folder" not in said


@pytest.mark.parametrize(
    ("lab", "sim", "said"),
    [
        ("2.3.2.post1", "5.1.0.0", "IsaacLab 2.3 / IsaacSim 5.1"),
        ("2.2.0", "5.1.0.0", "Other: IsaacLab 2.2.0 / IsaacSim 5.1.0.0"),
        ("unknown", "5.1.0.0", "TO FILL IN by whoever ran the simulator"),
    ],
)
def test_the_simulators_versions_are_the_engines_word(
    tmp_path: Path, lab: str, sim: str, said: str
) -> None:
    versions = {**VERSIONS, "isaaclab": lab, "isaacsim": sim}
    flown = Flown(tmp_path / "run", versions=versions, tasks=TASKS[:1], episodes=1)
    assert answers_of(tmp_path, flown)["isaac_version"].startswith(said)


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
