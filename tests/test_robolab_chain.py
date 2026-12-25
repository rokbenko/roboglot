"""The whole chain but the LLM, one episode through: an MCP client, `roboglot serve-mcp`'s server
under the one contract, the executor, the thin tools, the wire, the far end in a process of its
own, and the small world.

The pilot here is a script that is handed what an LLM is and nothing more: the pictures and the
words the tools answer with. It finds things by their colour, which will do in a world of plain
shapes, and asks `locate` where they are. So a picture, a pixel, a depth, a frame or a tool point
that is off by a centimetre anywhere on the way ends in a thing that is not where it should be, and
the world, which nobody here asks, writes that into its results.

It is no part of what flies a benchmark. There the LLM decides, and this file does not ship.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import re
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams
from PIL import Image

import roboglot_robolab
from roboglot.mcp_server import build_server
from roboglot_robolab import RoboLabAdapter, gate0
from roboglot_robolab.evalrun.experiment import allowed_by
from roboglot_robolab.mock import WORLD, FakeWorld
from roboglot_robolab.sideways import Sideways
from roboglot_robolab.transport import RoboLabTransport

CONTRACT = Path(roboglot_robolab.__file__).parent / "tasks" / "tabletop.glot"
TOOLS = allowed_by(CONTRACT)
SHOULDER, WRIST = "over_shoulder_left_camera", "wrist_cam"
OVER = "the episode is over"


class Pilot:
    """What an LLM has over MCP: tools to call, their words, and pictures."""

    def __init__(self, client: ClientSession) -> None:
        self.client = client
        self.rng = np.random.default_rng(0)

    async def run(self, verb: str, **params: Any) -> tuple[bool, str]:
        answer = await self.client.call_tool("robot_run_verb", {"verb": verb, "params": params})
        assert not answer.is_error, answer
        said = answer.structured_content
        assert said is not None
        return said["ok"], said["summary"]

    async def did(self, verb: str, **params: Any) -> str:
        ok, said = await self.run(verb, **params)
        assert ok, said
        return said

    async def look(self) -> tuple[str, dict[str, np.ndarray]]:
        answer = await self.client.call_tool("robot_observe", {})
        assert not answer.is_error, answer
        words, pictures, name = "", {}, ""
        for part in answer.content:
            if part.type == "text":
                if named := re.fullmatch(r"camera (\w+):", part.text):
                    name = named[1]
                else:
                    words += part.text
            else:
                assert part.type == "image" and part.mime_type == "image/jpeg"
                shown = Image.open(io.BytesIO(base64.b64decode(part.data)))
                pictures[name] = np.asarray(shown.convert("RGB"), dtype=np.float64) / 255
        return words, pictures

    async def points(self, camera: str, picture: np.ndarray, colour: str) -> np.ndarray:
        """Where 48 pixels of that colour are, `(n, 3)`: those on an edge are left out."""
        rows, columns = np.nonzero(COLOURS[colour](*np.moveaxis(picture, -1, 0)))
        assert len(rows) > 200, f"{colour} is not to be seen in {camera}: {len(rows)} pixels"
        found = []
        for chosen in np.split(self.rng.choice(len(rows), 48, replace=False), 4):
            pixels = [[int(columns[i]), int(rows[i])] for i in chosen]
            for line in (await self.did("locate", camera=camera, points=pixels)).splitlines():
                clear = re.match(r"\[\d+, \d+\]: \((.+?)\), depth [\d.]+\.$", line)
                if clear:
                    found.append([float(n) for n in clear[1].split(",")])
        assert len(found) >= 8, f"{len(found)} clear points of {colour}"
        return np.array(found)


COLOURS: dict[str, Callable[[Any, Any, Any], np.ndarray]] = {
    "teal": lambda r, g, b: (g > 0.2) & (g > 2 * r) & (b > 2 * r),
    "slate": lambda r, g, b: (b > 0.12) & (b > 1.3 * r) & (b < 2 * r) & (b > 1.1 * g),
}


def middle(points: np.ndarray) -> np.ndarray:
    """Halfway between the outermost points, in x and in y."""
    return (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2


def rounded(*numbers: float) -> list[float]:
    return [round(float(n), 3) for n in numbers]


@contextlib.asynccontextmanager
async def flown(results: Path, *more: str) -> AsyncIterator[Pilot]:
    """An episode of the small world behind the real server, as `serve-mcp` starts it for one."""
    command = [sys.executable, "-P", "-u", *WORLD, "--output-dir", str(results), *more]
    arm = RoboLabAdapter(RoboLabTransport(name="mock", world=FakeWorld(command)))
    server, _ = build_server(
        arm, glotfile=str(CONTRACT), lock_glotfile=True, yes=True, memory=False
    )
    async with create_client_server_memory_streams() as (ours, theirs):
        low = server._lowlevel_server
        serving = asyncio.create_task(
            low.run(theirs[0], theirs[1], low.create_initialization_options())
        )
        try:
            async with ClientSession(ours[0], ours[1]) as client:
                await client.initialize()
                yield Pilot(client)
        finally:
            serving.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await serving


def rows_in(results: Path) -> list[dict[str, Any]]:
    text = (results / "episode_results.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def seconds_left(said: str) -> float:
    left = re.search(r"([\d.]+) of [\d.]+ s left", said)
    assert left, said
    return float(left[1])


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
async def test_what_the_pictures_show_is_gripped_and_put_where_they_show_it(
    tmp_path: Path, space: str
) -> None:
    episode = ("--task", "one-in-the-tray", "--num-runs", "1", "--action-space", space)
    async with flown(tmp_path, *episode) as pilot:
        offered = await pilot.client.call_tool("robot_list_verbs", {})
        verbs = (offered.structured_content or {})["verbs"]
        assert sorted(v["name"] for v in verbs if v["allowed"]) == sorted(TOOLS)

        # looking is free before the verdict, and moving is not to be had
        _, pictures = await pilot.look()
        assert set(pictures) == {SHOULDER, WRIST}
        assert all(picture.shape == (720, 1280, 3) for picture in pictures.values())
        ok, said = await pilot.run("move_tool", z=0.3)
        assert not ok and "robot_assess_task" in said
        fit = {"verdict": "feasible", "reason": "an arm, a table and a gripper"}
        assert not (await pilot.client.call_tool("robot_assess_task", fit)).is_error
        full = seconds_left(await pilot.did("report_state"))

        teal = await pilot.points(SHOULDER, pictures[SHOULDER], "teal")
        top = float(teal[:, 2].max())
        thing = middle(teal[teal[:, 2] > top - 0.003])
        tray = middle(await pilot.points(SHOULDER, pictures[SHOULDER], "slate"))
        assert 0.05 < top < 0.06  # it stands 56 mm high
        assert seconds_left(await pilot.did("report_state")) == full  # none of that cost any

        x, y, z = rounded(*thing, top / 2)
        said = await pilot.did(
            "move_tool_path",
            waypoints=[
                {"x": x, "y": y, "z": 0.2, "pitch": 90, "yaw": 0},
                {"z": z, "speed": 0.2, "grip": "close"},
                {"z": 0.25},
            ],
        )
        assert re.search(r"closed on 4[0-4] mm", said), said  # it is 42 mm through
        x, y = rounded(*tray)
        ok, said = await pilot.run(
            "move_tool_path",
            waypoints=[
                {"x": x, "y": y},
                {"z": round(z + 0.02, 3), "speed": 0.2, "grip": "open"},
                {"z": 0.25},
            ],
        )
        while ok and OVER not in said:
            ok, said = await pilot.run("wait", seconds=1)
        assert OVER in said, said
        # and then nothing does anything
        for verb, params in (("observe", {}), ("move_tool", {"z": 0.3}), ("wait", {"seconds": 1})):
            ok, said = await pilot.run(verb, **params)
            assert not ok and OVER in said
    (row,) = rows_in(tmp_path)
    assert row["success"] is True, row
    assert 5 < row["episode_step"] / 15 < 30, row


async def test_an_episode_nobody_solves_runs_to_its_limit_and_is_written_down(
    tmp_path: Path,
) -> None:
    """A row for every episode, whatever became of it."""
    episode = ("--task", "one-on-the-slab", "--num-runs", "1", "--time-limit", "4")
    async with flown(tmp_path, *episode) as pilot:
        fit = {"verdict": "feasible", "reason": "an arm, a table and a gripper"}
        await pilot.client.call_tool("robot_assess_task", fit)
        ok, said = True, ""
        for _ in range(8):
            ok, said = await pilot.run("wait", seconds=1)
            if not ok:
                break
        assert not ok and OVER in said
    (row,) = rows_in(tmp_path)
    assert row["success"] is False, row


async def test_gate_0_finds_the_small_world_to_be_what_it_says_it_is() -> None:
    """The program that will hold these numbers against the simulator, held here against a world
    whose arm, lenses and fingers are known. Two of its ten poses, and its touch. By one line it is
    another arm than RoboLab's: it has its hold to the side everywhere."""
    said: list[str] = []
    command = [sys.executable, "-P", "-u", *WORLD, "--time-limit", "120"]
    robot = RoboLabAdapter(RoboLabTransport(name="mock", world=FakeWorld(command)))
    await robot.connect()
    try:
        report = await gate0.measure(robot, poses=2, say=said.append)
    finally:
        await robot.close()
    assert report.engine["engine"] == "world" and "python" in report.engine["versions"]
    wrong = [check.name for check in report.checks if check.ok is False]
    assert wrong == ["sideways, in the ring, taken for weak"], "\n".join(report.lines())
    names = [check.name for check in report.checks]
    for one in ("the chain, position", "arrival after a second, worst", "closed fingertips reach"):
        assert one in names, names
    assert said[0] == "the first look" and said[-2] == "the touch"


@pytest.mark.parametrize("dies", [False, True], ids=["to its end", "that dies on the way"])
def test_gate_0_starts_a_simulator_of_its_own_and_ends_with_one_word(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, dies: bool
) -> None:
    """The first thing on a new machine, before an LLM costs anything: the start as the runner makes
    it, one practice episode moved by a program, its row, and the way out."""
    # An arm that is weak and is held up as it should be: here it holds by itself.
    monkeypatch.setattr(Sideways, "against", lambda self, sent, now, step_s: sent)
    monkeypatch.setattr(Sideways, "feel", lambda self, *step: setattr(self, "loose", True))
    out = tmp_path / "ten"
    flags = ["--task", "one-on-the-slab", "--poses", "2", "--no-touch", "--out", str(out)]
    engine = "world --time-limit 60" + (" --fault die-at=200" if dies else "")
    assert gate0.main(["--engine", engine, *flags]) == int(dies)
    said = capsys.readouterr().out.splitlines()
    checks = {c["name"]: c for c in json.loads((out / "gate0.json").read_text("utf-8"))["checks"]}
    assert said[-1] == ("LOOK" if dies else "GOOD"), said
    assert checks["arrival after a second, worst"]["ok"] is True
    if dies:
        assert "it ended with exit code 70" in said[-2]
        assert not (out / "output/episode_results.jsonl").exists()
        assert "it broke off here" in checks["the rest"]["note"]
    else:
        for one in ("a start, until the arm can be moved", "its way out, after the row"):
            assert 0 < checks[one]["measured"] < 60, checks[one]
        (row,) = rows_in(out / "output")
        assert row["success"] is False and row["episode_step"] == 900
    with pytest.raises(SystemExit):  # what a start before this one left would be read as its own
        gate0.main(["--engine", engine, *flags])


@pytest.mark.parametrize("sticks", [False, True], ids=["as it is", "with fingers that stick"])
async def test_gate_0_tells_a_thing_that_is_held_from_a_close_that_only_looked_it(
    monkeypatch: pytest.MonkeyPatch, sticks: bool
) -> None:
    """The small world's fingers stop at what they meet and hold it. Fingers that stick are made of
    them by their reading: it stays where they stopped until the arm moves, and says then that they
    have shut."""
    command = [sys.executable, "-P", "-u", *WORLD, "--time-limit", "120"]
    robot = RoboLabAdapter(RoboLabTransport(name="mock", world=FakeWorld(command)))
    go = gate0.Arm.go
    lowest = {True: np.inf, False: np.inf}

    async def goes(self: gate0.Arm, target: Any, *, closed: bool, steps: int) -> np.ndarray:
        lowest[closed] = min(lowest[closed], target[2])
        rows = (await go(self, target, closed=closed, steps=steps)).copy()
        if sticks and closed:
            rows[:, 16] = 1.0
        return rows

    monkeypatch.setattr(gate0.Arm, "go", goes)
    said: list[str] = []
    await robot.connect()
    try:
        report = await gate0.grips(robot, closes=1 if sticks else 2, say=said.append)
    finally:
        await robot.close()
    done = report.raw["grips"]
    assert [one["word"] for one in done] == (["shut"] if sticks else ["held", "held"])
    assert all(one["bare"] is True for one in done), "by the picture it went along each time"
    assert [one["lift_m_s"] for one in done] == [0.1, 0.3][: len(done)]
    wrong = [check.name for check in report.checks if check.ok is False]
    assert bool(wrong) is sticks, "\n".join(report.lines())
    # what is held is put down where it stood, and shut fingers never go down there
    assert lowest[True] - lowest[False] == pytest.approx(gate0.LIFT_M if sticks else 0.0)
    assert len(said) == len(done)
