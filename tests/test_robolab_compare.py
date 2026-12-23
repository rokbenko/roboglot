"""What `roboglot-robolab compare` makes of two rounds of the same tasks.

The rounds are written by hand (`Flown` of `test_robolab_pack.py`), so each test has exactly the
two that it is about."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.evalrun import cli, compare, figures
from roboglot_robolab.evalrun.experiment import Experiment, Refusal
from tests.test_robolab_pack import Flown


def round_of(root: Path, flown: Mapping[str, Mapping[str, Any]], **changes: Any) -> Experiment:
    """One run of each of these tasks, flown as it says, with ten seconds for each."""
    made = Flown(root, tasks=list(flown), **{"episodes": 1, **changes})
    for task, how in flown.items():
        made.fly(task, 0, **{**spent(), **how})
        made.logs[task].append({"kind": "begin", "episode": 1, "time_limit_s": 10.0})
    return made.land()


def spent(answers: int = 10, verbs: int = 20, usd: float = 0.5, **more: Any) -> dict[str, Any]:
    """The account of a session that won."""
    tokens = {"input": answers, "cache_read": 1000, "cache_write": 100, "output": 40 * answers}
    return {
        "success": True,
        "whole": True,
        "turns": answers,
        "tool_calls": {"robot_observe": 3, "robot_run_verb": verbs},
        "verbs": {"look": 5, "move": verbs - 5},
        "tokens": tokens,
        "cost_usd": usd,
        **more,
    }


def in_words(said: Mapping[str, Any]) -> str:
    return "\n".join(compare.table(said))


def test_the_sign_test_is_the_binomial_one() -> None:
    # by hand: 2 (1 + 12 + 66 + 220 + 495) / 4096, and 2 (1 + 12 + 66) / 4096
    assert figures.sign_test(8, 4) == figures.sign_test(4, 8) == 1588 / 4096
    assert figures.sign_test(10, 2) == 158 / 4096
    assert (figures.sign_test(5, 0), figures.sign_test(0, 6)) == (2 / 32, 2 / 64)
    assert figures.sign_test(0, 0) == figures.sign_test(3, 3) == 1.0
    assert figures.sign_test(600, 600) == 1.0
    assert 0 < figures.sign_test(0, 1000) < 1e-300


def test_an_episode_is_held_against_the_other_rounds_of_the_same_task(tmp_path: Path) -> None:
    """What each took, by hand. A's third session waited ten minutes for a usage limit, which is
    none of its own minutes, and B's third left no account of its tokens."""
    waits = [("a usage limit", 600.0)]
    a = round_of(
        tmp_path / "a",
        {
            "One": spent(answers=20, verbs=30, usd=1.0, moves=[(75,)]),
            "Two": spent(answers=12, usd=0.6, success=False, how="pilot_done"),
            "Three": spent(answers=8, usd=0.3, waits=waits),
        },
    )
    chains = [{"steps": 4, "done": True}, {"steps": 2, "done": False}]
    b = round_of(
        tmp_path / "b",
        {
            "Three": spent(answers=8, usd=None, whole=False),
            "Two": spent(answers=5, usd=0.2),
            "One": spent(answers=6, verbs=10, usd=0.4, moves=[(30,)], chains=chains),
        },
    )
    said = compare.survey(a, b)
    won = said["won"]
    assert (won["a"], won["b"], won["both"], won["only_a"], won["only_b"]) == (2, 3, 2, 0, 1)
    took = said["took"]
    assert (took["answers"]["a"], took["answers"]["b"]) == (40, 19)
    assert [took["answers"][name] for name in ("median", "less", "same", "more")] == [-7, 2, 1, 0]
    assert (took["usd"]["a"], took["usd"]["b"]) == pytest.approx((1.6, 0.6)), "of those with both"
    assert took["tokens_in"]["less"] + took["tokens_in"]["same"] + took["tokens_in"]["more"] == 2
    assert said["verbs"] == {"move": [55, 35], "look": [15, 15]}
    none, two = said["chains"]
    assert set(none.values()) == {0}
    assert two == {"chains": 2, "chained": 6, "cut_short": 1}
    one, two, three = said["episodes"]
    assert (one["a"]["sim_s"], one["a"]["of_limit"]) == pytest.approx((5.0, 0.5))
    assert (one["b"]["sim_s"], one["b"]["of_limit"]) == pytest.approx((2.0, 0.2))
    assert one["a"]["tokens_in"] == 20 + 1000 + 100
    assert three["a"]["minutes"] == pytest.approx(two["a"]["minutes"], abs=0.05)
    words = in_words(said)
    assert "B: 2 calls of several verbs, 6 verbs run in them, and 1 ended early" in words
    assert "chains        A" not in words
    lines = [line.split() for line in words.splitlines()]
    assert ["One", "A", "won", "50%", "5.0", "20", "33", "30"] in [line[:8] for line in lines]
    assert ["Two", "A", "left"] in [line[:3] for line in lines]


@pytest.mark.parametrize(
    ("to_b", "to_a", "real", "words"),
    [
        (5, 0, False, "in 6.2% of such rounds (no split of so few would be)"),
        (6, 0, True, "6 tasks went B's way and 0 A's, which chance alone brings about in 3.1%"),
        (8, 4, False, "in 39% of such rounds (10 to 2 would be)"),
        (2, 10, True, "2 tasks went B's way and 10 A's"),
        (0, 0, False, "no task went to one of them alone"),
    ],
)
def test_who_won_more_is_real_only_where_the_count_carries_it(
    tmp_path: Path, to_b: int, to_a: int, real: bool, words: str
) -> None:
    ways = [(False, True)] * to_b + [(True, False)] * to_a + [(True, True)] * 3
    a, b = (
        round_of(tmp_path / who, {f"T{n}": {"success": both[i]} for n, both in enumerate(ways)})
        for i, who in enumerate("ab")
    )
    said = compare.survey(a, b)
    assert said["won"]["real"] == real
    assert words in said["in_short"]
    assert ("That is real" in said["in_short"]) == real


@pytest.mark.parametrize(
    ("tasks", "fewer", "real"),
    [
        (9, ("answers", "usd"), ["answers", "tokens_in", "tokens_out", "usd"]),
        (8, ("usd",), []),  # 0.8% would be real, had it been the one figure that was looked at
        (9, ("usd",), ["usd"]),
        (6, ("answers", "usd"), []),
    ],
)
def test_what_an_episode_took_is_real_only_beside_all_the_figures_that_were_looked_at(
    tmp_path: Path, tasks: int, fewer: tuple[str, ...], real: list[str]
) -> None:
    """One of eight figures stands out by chance far more often than one looked at alone."""
    less = spent(**{name: {"answers": 4, "usd": 0.2}[name] for name in fewer})
    a = round_of(tmp_path / "a", {f"T{n}": spent() for n in range(tasks)})
    b = round_of(tmp_path / "b", {f"T{n}": less for n in range(tasks)})
    said = compare.survey(a, b)
    assert [name for name, split in said["took"].items() if split["real"]] == real
    named = ", ".join(compare.TOOK[name][0] for name in real)
    end = (
        f"really less in B: {named}" if real else "Nothing that an episode took is shown to differ"
    )
    assert said["in_short"].endswith(end)
    ends = [line.split()[-1] for line in compare.table(said) if line]
    assert (ends.count("real"), ends.count("shown")) == (len(real), 8 - len(real))


def test_ten_runs_of_one_task_are_one_witness(tmp_path: Path) -> None:
    rounds = []
    for who, won in (("a", False), ("b", True)):
        made = Flown(tmp_path / who, tasks=["One"], episodes=10)
        for run in range(10):
            made.fly("One", run, **{**spent(), "success": won})
        rounds.append(made.land())
    said = compare.survey(*rounds)
    assert (said["won"]["only_b"], said["won"]["more"], said["won"]["real"]) == (10, 1, False)
    assert said["episodes"][0]["b"]["of_limit"] is None, "its engine's log does not say"
    assert "One run 9" in in_words(said)


@pytest.mark.parametrize(
    ("changes", "line"),
    [
        ({"roboglot": {"commit": "c" * 40}}, "code, commit: aaaaaaaa in A, cccccccc in B"),
        ({"prompt_sha256": "d" * 64}, "prompt: 00000000 in A, dddddddd in B"),
        ({"llm": "claude-opus-5-5"}, "LLM: claude-opus-5-6 in A, claude-opus-5-5 in B"),
        ({"effort": "medium"}, "effort: high in A, medium in B"),
        ({"engine": {"env": {"GRIP": "2"}}}, "engine, env.GRIP: nothing in A, 2 in B"),
        ({"versions": {"isaacsim": "6"}}, "engine, versions.isaacsim: 5.0.0.0 in A, 6 in B"),
        ({"verbs": ["look", "stop", "push"]}, "verbs allowed: move only in A; push only in B"),
        ({"slots": 2}, "flown at once: 1 in A, 2 in B"),
        ({"session_minutes": 30.0}, "session_minutes: 90.0 in A, 30.0 in B"),
    ],
)
def test_whatever_was_not_the_same_is_told(
    tmp_path: Path, changes: dict[str, Any], line: str
) -> None:
    """By `experiment.json`, whether this module has a word for the setting or not."""
    alike = {"verbs": ["look", "move", "stop"], "versions": {"isaacsim": "5.0.0.0"}}
    a = round_of(tmp_path / "a", {"One": {}}, **alike)
    b = round_of(tmp_path / "b", {"One": {}}, **{**alike, **changes})
    said = compare.survey(a, b)
    assert said["not_the_same"] == [line]
    assert f"not the same  {line}" in in_words(said)
    words = line.partition(":")[0].partition(",")[0]
    assert words not in said["the_same"]
    assert set(compare.SETTINGS.values()) - {words} == set(said["the_same"])


def test_two_rounds_flown_alike_have_nothing_that_was_not_the_same(tmp_path: Path) -> None:
    a, b = (round_of(tmp_path / who, {"One": {}}) for who in "ab")
    said = compare.survey(a, b)
    assert said["not_the_same"] == []
    assert "not the same  nothing that is kept" in in_words(said)


def test_a_round_from_before_its_verbs_were_kept_has_them_in_its_contract(tmp_path: Path) -> None:
    allowed = cli.allowed_by(cli.CONTRACT)
    a = round_of(tmp_path / "a", {"One": {}}, verbs=None)
    b = round_of(tmp_path / "b", {"One": {}}, verbs=[*allowed, "dance"])
    a.contract.write_bytes(cli.CONTRACT.read_bytes())
    assert compare.survey(a, b)["not_the_same"] == ["verbs allowed: dance only in B"]


def test_what_one_of_them_did_not_fly_to_its_end_is_named_and_left_out(tmp_path: Path) -> None:
    tasks = {"One": {}, "Two": {}, "Three": {}}
    a = round_of(tmp_path / "a", {**tasks, "Four": {}})
    b = round_of(tmp_path / "b", {**tasks, "Two": {"how": "engine_died", "success": False}})
    lines = [json.loads(line) for line in b.ledger.read_text("utf-8").splitlines()]
    kept = [json.dumps(e) for e in lines if (e["event"], e.get("task")) != ("closed", "Three")]
    b.ledger.write_text("\n".join(kept) + "\n", "utf-8")
    said = compare.survey(a, b)
    assert (said["shared"], said["compared"], said["not_done"]) == (3, 1, ["Three"])
    assert said["lost"] == ["Two (B engine died)"]
    assert said["not_the_same"] == ["tasks: 1 only in A"]
    assert [one["task"] for one in said["episodes"]] == ["One"]
    words = in_words(said)
    assert "compared      1 of the 3 episodes they share" in words
    assert "lost to what was no doing of the pilot's: Two (B engine died)" in words
    b.ledger.unlink()
    said = compare.survey(a, b)
    assert said["in_short"] == "no episode is done in both rounds yet"
    # and of an engine that has not run yet no version is told, as if it had none
    assert said["not_the_same"] == ["flown at once: 1 in A, nothing in B", "tasks: 1 only in A"]
    assert in_words(said).startswith("in short      no episode is done in both rounds yet")


def test_the_command_tells_it_in_lines_or_as_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = (round_of(tmp_path / who, {"One": {}}) for who in "ab")
    folders = [str(a.root), str(b.root)]
    assert cli.main(["compare", *folders]) == 0
    assert capsys.readouterr().out.startswith("in short      A won 1 and B 1 of 1 episode, and")
    assert cli.main(["compare", *folders, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == compare.survey(a, b)
    other = round_of(tmp_path / "c", {"Two": {}})
    with pytest.raises(Refusal, match="no episode of the same task in common"):
        compare.survey(a, other)
    assert cli.main(["compare", folders[0], str(other.root)]) != 0
