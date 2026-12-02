"""`roboglot serve-mcp --team NAME` and `--robot NAME`: the team, built from the registry.

No new tools. A stored team and `--robots name=spec` spell the same team; what the registry
adds is that each member brings its own address, token and camera, and its own memory file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from roboglot.adapters.base import AdapterError
from roboglot.mcp_server import team_from_flags
from roboglot.registry import Registry, RobotEntry, StoredTeam
from tests.test_mcp_team import _data, connected


def _seed(tmp_path: Path, robots: dict[str, dict[str, Any]], members: list[str]) -> Registry:
    registry = Registry(tmp_path)
    for name, fields in robots.items():
        registry.add_robot(RobotEntry(name=name, **fields))
    if members:
        registry.add_team(StoredTeam(name="kitchen", members=members))
    return registry


# ── building the team ──────────────────────────────────────────────────────────────────


def test_a_stored_team_gives_every_member_its_own_endpoint(tmp_path: Path) -> None:
    _seed(
        tmp_path,
        {
            "duck-a": {
                "spec": "open_duck:bridge",
                "address": "tcp://10.0.0.5:9871",
                "token": "s3cret",
            },
            "duck-b": {"spec": "open_duck:mock"},
        },
        ["duck-a", "duck-b"],
    )
    plan = team_from_flags(team="kitchen", registry_dir=str(tmp_path))
    assert list(plan.adapters) == ["duck-a", "duck-b"]
    assert plan.default == "duck-a", "the team's own order decides, not the first Microduck"
    bridge = plan.adapters["duck-a"].transport
    assert bridge.address == "tcp://10.0.0.5:9871"
    assert bridge.token == "s3cret"
    assert plan.manifests["duck-a"].id == "duck-a"
    assert plan.memory_keys == {"duck-a": "duck-a", "duck-b": "duck-b"}


def test_an_ad_hoc_team_keys_its_memory_by_the_body_as_it_always_did(tmp_path: Path) -> None:
    plan = team_from_flags(robots="a=microduck:mock,b=lerobot:mock", registry_dir=str(tmp_path))
    assert list(plan.adapters) == ["a", "b"]
    assert plan.memory_keys == {}, "nothing wrote a name down, so nothing is keyed by one"
    assert plan.default is None


def test_a_registered_robot_brings_its_endpoint_and_a_flag_still_wins(tmp_path: Path) -> None:
    _seed(
        tmp_path,
        {"scout": {"spec": "open_duck:bridge", "address": "tcp://stored:1", "token": "stored"}},
        [],
    )
    plan = team_from_flags(robot="scout", registry_dir=str(tmp_path))
    assert plan.adapters["scout"].transport.address == "tcp://stored:1"
    assert plan.memory_keys == {"scout": "scout"}
    through = team_from_flags(
        robot="scout", registry_dir=str(tmp_path), address="tcp://tunnel:9999"
    )
    assert through.adapters["scout"].transport.address == "tcp://tunnel:9999"
    assert through.adapters["scout"].transport.token == "stored", "one flag, one field"


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"team": "kitchen", "robot": "duck-a"}, "choose one"),
        ({"team": "kitchen", "robots": "a=microduck:mock"}, "choose one"),
        ({"team": "kitchen", "address": "tcp://x:1"}, "from the registry"),
        ({"team": "kitchen", "token": "x"}, "from the registry"),
        ({"team": "ghost"}, "no team called 'ghost'"),
    ],
)
def test_the_flags_that_contradict_each_other_are_refused(
    tmp_path: Path, kwargs: dict[str, Any], needle: str
) -> None:
    _seed(tmp_path, {"duck-a": {"spec": "microduck:mock"}}, ["duck-a"])
    with pytest.raises(SystemExit, match=needle):
        team_from_flags(registry_dir=str(tmp_path), **kwargs)


def test_a_dangling_team_is_refused_in_one_line(tmp_path: Path) -> None:
    _seed(tmp_path, {"duck-a": {"spec": "microduck:mock"}}, ["duck-a"])
    (tmp_path / "robots.json").write_text(
        json.dumps({"version": 1, "robots": {}}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="no longer registered"):
        team_from_flags(team="kitchen", registry_dir=str(tmp_path))


def test_a_team_task_file_is_still_refused_over_mcp(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="roboglot run"):
        team_from_flags(glotfile="team-hello", registry_dir=str(tmp_path))


@pytest.mark.parametrize("how", ["nobody", "--yes", "--robot", "a mock"])
def test_a_served_task_files_own_robot_needs_a_yes_nobody_over_mcp_can_give(
    tmp_path: Path, how: str
) -> None:
    """`serve-mcp --glotfile` took the file's `robots:` line as the robot to serve, so a shared
    file chose `open_duck:bridge` at its default address and the server connected it at its
    start, with nobody asked. Over MCP nobody can be asked, so it is refused unless `--yes` gives
    the yes or `--robot` names the robot on purpose; a file naming a mock is served as it always
    was. Nothing here connects: the plan builds the bodies and its start would connect them."""
    from tests.test_cli import _shared_lookout

    glot = _shared_lookout(tmp_path, "open_duck:mock" if how == "a mock" else "open_duck:bridge")
    kwargs: dict[str, Any] = {"glotfile": str(glot), "registry_dir": str(tmp_path)}
    if how == "--yes":
        kwargs["yes"] = True
    elif how == "--robot":
        kwargs["robot"] = "open_duck:bridge"
    if how == "nobody":
        with pytest.raises(SystemExit) as refused:
            team_from_flags(**kwargs)
        said = str(refused.value.code)
        assert said == (
            "the task file open-duck-lookout names open_duck:bridge at tcp://open-duck.local:9871,"
            " which it may connect only on a person's yes, and there is nobody here to ask: name "
            "it on purpose: --robot open_duck:bridge, or the name it is registered under, or pass "
            "--yes"
        ), said
        return
    plan = team_from_flags(**kwargs)
    ((name, adapter),) = plan.adapters.items()
    assert plan.specs[name].key == ("open_duck:mock" if how == "a mock" else "open_duck:bridge")
    if how != "a mock":
        assert adapter.transport.address == "tcp://open-duck.local:9871", "built, not connected"


def test_a_task_files_robot_is_shown_with_no_credential_in_its_address() -> None:
    """The question and both refusals name where the robot connects, and all of them are kept in
    the run's `terminal.txt`, so an address typed with a password in it is shown there as the
    record shows one."""
    from roboglot.adapters.factory import parse_robot_spec
    from roboglot.registry import files_robot, files_robots_question, files_robots_refused

    spec = parse_robot_spec("open_duck:bridge")
    robots = [files_robot(spec, "tcp://rok:s3cret@duck.local:9871")]
    assert files_robots_question(robots) == (
        "Connect open_duck:bridge at tcp://***@duck.local:9871?"
    )
    for asked in (True, False):
        line, hint = files_robots_refused("lookout", robots, asked=asked)
        assert "tcp://***@duck.local:9871" in line and "s3cret" not in line + hint, line


def test_serve_mcp_hands_its_yes_to_the_task_files_own_robot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command's `--yes` reaches the plan, and without it the command is refused in one
    line before any server is built."""
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from roboglot.cli import app
    from tests.test_cli import _shared_lookout

    built: list[list[str]] = []

    def build_team_server(adapters: Any, **_kwargs: Any) -> Any:
        built.append(list(adapters))
        return SimpleNamespace(run=lambda **_kw: None), None

    monkeypatch.setattr("roboglot.mcp_server.build_team_server", build_team_server)
    glot = str(_shared_lookout(tmp_path, "open_duck:bridge"))
    args = ["serve-mcp", "--glotfile", glot, "--no-memory", "--registry-dir", str(tmp_path)]
    refused = CliRunner().invoke(app, args)
    assert refused.exit_code == 1 and built == [], refused.output
    assert "there is nobody here to ask" in " ".join(refused.output.split()), refused.output
    served = CliRunner().invoke(app, [*args, "--yes"])
    assert served.exit_code == 0 and len(built) == 1, served.output


def test_two_cameras_on_a_one_camera_body_are_refused_before_the_server_starts(
    tmp_path: Path,
) -> None:
    """An MCP client hands its flags to the same factory the CLI does, so a body that reads
    one camera refuses a second here too, by name, before a session ever connects."""
    with pytest.raises(AdapterError, match="only lerobot:real takes several"):
        team_from_flags(
            robot="microduck:mock",
            registry_dir=str(tmp_path),
            camera_url=["opencv://1?name=top", "opencv://2?name=side"],
        )


def test_a_team_still_takes_its_cameras_from_the_registry(tmp_path: Path) -> None:
    """The refusal above is about one body. A team member's cameras are written down, so a
    camera on the command line is refused for a different reason, and still refused."""
    _seed(tmp_path, {"scout": {"spec": "microduck:mock"}}, ["scout"])
    with pytest.raises(SystemExit, match="from the registry"):
        team_from_flags(team="kitchen", registry_dir=str(tmp_path), camera_url=["a://1", "b://2"])


def test_a_served_arm_is_built_with_the_rest_pose_it_was_registered_with(tmp_path: Path) -> None:
    """Every guard that stops an arm falling over MCP reads `transport.rest_pose`, and this is
    the one place that sets it. Built without it they are all dead code, and dead in a way
    nothing shows: the session connects, the rest gate's `is not None` is False so nothing is
    driven and nothing refuses, and `close()` releases torque wherever the client left the arm.

    Asserted on the transport rather than through a run, because a run exercises the gates and
    this is about the wiring underneath them."""
    pose = {"shoulder_pan": 0.0, "shoulder_lift": -90.0, "elbow_flex": 90.0}
    _seed(tmp_path, {"arm-01": {"spec": "lerobot:mock", "rest_pose": pose}}, [])
    plan = team_from_flags(robot="arm-01", registry_dir=str(tmp_path))
    assert plan.adapters["arm-01"].rest_pose == pose, "the registry's pose never reached the arm"

    # a stored team is the other door in, and a member's pose travels the same way
    _seed(tmp_path, {"arm-02": {"spec": "lerobot:mock", "rest_pose": pose}}, ["arm-02"])
    team = team_from_flags(team="kitchen", registry_dir=str(tmp_path))
    assert team.adapters["arm-02"].rest_pose == pose


# ── serving it ──────────────────────────────────────────────────────────────────────────


async def test_a_stored_team_serves_and_names_its_members(tmp_path: Path) -> None:
    _seed(
        tmp_path,
        {"duck-a": {"spec": "microduck:mock"}, "arm": {"spec": "lerobot:mock"}},
        ["duck-a", "arm"],
    )
    plan = team_from_flags(team="kitchen", registry_dir=str(tmp_path))
    async with connected(
        plan.adapters,
        manifests=plan.manifests,
        memory_keys=plan.memory_keys,
        default=plan.default,
        memory_dir=str(tmp_path / "mem"),
    ) as (client, team):
        listed = await client.call_tool("robot_list", {})
        names = [row["name"] for row in _data(listed)["robots"]]
        assert names == ["duck-a", "arm"]
        assert team.default == "duck-a"
        await client.call_tool(
            "robot_remember", {"text": "the charger is under the desk", "robot": "duck-a"}
        )
    assert (tmp_path / "mem" / "duck-a.jsonl").exists(), "keyed by the name it was registered as"
    assert not (tmp_path / "mem" / "microduck-mock.jsonl").exists()


async def test_an_unregistered_team_still_keys_memory_by_the_body(tmp_path: Path) -> None:
    """The regression guard for the keying change: nothing about `--robots` moved."""
    plan = team_from_flags(robots="a=microduck:mock,b=microduck:mock", registry_dir=str(tmp_path))
    async with connected(
        plan.adapters,
        manifests=plan.manifests,
        memory_keys=plan.memory_keys,
        memory_dir=str(tmp_path / "mem"),
    ) as (client, _team):
        await client.call_tool("robot_remember", {"text": "a note", "robot": "a"})
    assert (tmp_path / "mem" / "microduck-mock.jsonl").exists()
    assert not (tmp_path / "mem" / "a.jsonl").exists()


def test_serve_mcp_forwards_the_team_and_the_registry_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from roboglot.cli import app

    seen: dict[str, Any] = {}
    monkeypatch.setattr("roboglot.mcp_server.serve", lambda **kw: seen.update(kw))
    result = CliRunner().invoke(
        app,
        ["serve-mcp", "--team", "kitchen", "--registry-dir", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output
    assert seen["team"] == "kitchen"
    assert seen["registry_dir"] == str(tmp_path)
