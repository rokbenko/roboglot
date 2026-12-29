"""Between an LLM that points in thousandths of a picture and a robot that takes pixels."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import pytest

pytest.importorskip("roboglot_robolab", reason="the RoboLab adapter is not installed")

from PIL import Image

from roboglot_robolab.evalrun.pointing import WORDS, Pointing


def picture(name: str, wide: int, high: int) -> dict[str, str]:
    """A picture as the loop keeps one, under the caption that the robot's server gives it."""
    drawn = io.BytesIO()
    Image.new("RGB", (wide, high)).save(drawn, "PNG")
    data = base64.b64encode(drawn.getvalue()).decode("ascii")
    return {"mime": "image/png", "data": data, "caption": f"camera {name}:"}


@pytest.fixture
def shares() -> Pointing:
    """Of an LLM that was shown two pictures of different sizes."""
    made = Pointing("thousandths")
    made.shown([picture("side_cam", 1280, 720), picture("wrist_cam", 640, 480)])
    return made


def test_an_llm_that_points_in_pixels_is_left_alone() -> None:
    plain = Pointing("pixels")
    plain.shown([picture("side_cam", 1280, 720)])
    asked = {"verb": "measure", "params": {"camera": "side_cam", "u": 565, "v": 520}}
    assert plain.to_robot(asked) is asked
    words = "[565, 520]: outside the picture, which is 1280 by 720."
    assert (plain.to_llm(words), plain.words) == (words, "")


def test_every_verb_that_takes_a_spot_gets_it_in_pixels(shares: Pointing) -> None:
    """By the size of the picture that it names, wherever in a call it stands."""
    one = {"verb": "measure", "params": {"camera": "side_cam", "u": 565, "v": 520}}
    assert shares.to_robot(one)["params"] == {"camera": "side_cam", "u": 723.2, "v": 374.4}
    chain = {
        "steps": [
            {"verb": "zoom", "params": {"camera": "wrist_cam", "u": 500, "v": 500, "factor": 4}},
            {
                "verb": "locate",
                "params": {"camera": "side_cam", "points": [[0, 0], [250, 750]]},
            },
            {"verb": "move_tool", "params": {"x": 0.4, "y": -0.1, "z": 0.3, "yaw": 90}},
            {"verb": "observe"},
        ],
        "robot": "droid-01",
    }
    before = json.dumps(chain)
    sent = shares.to_robot(chain)
    assert json.dumps(chain) == before, "what the LLM said is kept as it said it"
    zoom, locate, *rest = sent["steps"]
    assert zoom["params"] == {"camera": "wrist_cam", "u": 320.0, "v": 240.0, "factor": 4}
    assert locate["params"]["points"] == [[0.0, 0.0], [320.0, 540.0]]
    assert (rest, sent["robot"]) == (chain["steps"][2:], "droid-01")


def test_a_number_or_a_whole_part_may_come_as_a_string(shares: Pointing) -> None:
    """The robot's server takes both, so both are read here too, and what is wrong stays as it is
    for that server to say so."""
    params = {"camera": "side_cam", "u": "565", "v": "520"}
    right = {"camera": "side_cam", "u": 723.2, "v": 374.4}
    assert shares.to_robot({"verb": "measure", "params": params})["params"] == right
    sent = shares.to_robot({"verb": "measure", "params": json.dumps(params)})
    assert json.loads(sent["params"]) == right
    steps = json.dumps([{"verb": "measure", "params": params}])
    assert json.loads(shares.to_robot({"steps": steps})["steps"])[0]["params"] == right
    wrong: dict[str, Any]
    for wrong in (
        {"params": "no JSON"},
        {"params": "7"},
        {"u": None, "v": True},
        {"u": "left", "v": [1]},
        {"u": float("inf"), "v": "nan"},
        {"points": "none"},
        {"points": [[1], "two", None]},
    ):
        assert shares.to_robot(wrong) == wrong


def test_what_no_pilot_would_send_stops_nothing(shares: Pointing) -> None:
    """It goes on as it came, for the robot's server to turn down."""
    huge = {"camera": "side_cam", "u": 10**400, "v": 500}
    assert shares.to_robot(huge) == {**huge, "v": 360.0}
    deep: dict[str, Any] = {"u": 500}
    for _ in range(5000):
        deep = {"params": deep}
    assert shares.to_robot(deep) is deep
    for said in ("[" * 100_000, "{" * 100_000):
        assert shares.to_robot({"params": said, "steps": said}) == {"params": said, "steps": said}
        assert shares.to_llm("[640, 360]", {"params": said, "steps": said}) == "[500, 500]"


def test_the_far_edge_is_in_the_picture_and_what_is_beyond_it_is_not(shares: Pointing) -> None:
    def sent(u: float, v: float) -> tuple[float, float]:
        found = shares.to_robot({"camera": "side_cam", "u": u, "v": v})
        return found["u"], found["v"]

    assert sent(1000, 1000) == (1279.9, 719.9)
    assert sent(0, 999.99) == (0, 719.9)
    # one that counts in pixels after all is told that this is outside
    assert sent(1100, -5) == (1408.0, -3.6)


def test_every_spot_comes_back_as_the_number_it_was(shares: Pointing) -> None:
    """The robot's server repeats a spot in its answer, to six digits. An LLM that found another
    number there than the one it had sent would take it for another spot."""
    for name in ("side_cam", "wrist_cam"):
        for share in range(1001):
            sent = shares.to_robot({"camera": name, "u": share, "v": share})
            words = f"[{sent['u']:g}, {sent['v']:g}] of {name}"
            assert shares.to_llm(words) == f"[{share}, {share}] of {name}"


@pytest.mark.parametrize(
    ("said", "told"),
    [
        (
            "Tool point (0.360, 0.000, 0.342), pitch 90. side_cam: tool point at [832, 288], +x "
            "runs up-left. wrist_cam: tool point at [320, 360], +x runs down.",
            "Tool point (0.360, 0.000, 0.342), pitch 90. side_cam: tool point at [650, 400], +x "
            "runs up-left. wrist_cam: tool point at [500, 750], +x runs down.",
        ),
        (
            "close_up is wrist_cam from [160, 120] to [320, 240], 4 times larger: observe to see",
            "close_up is wrist_cam from [250, 250] to [500, 500], 4 times larger: observe to see",
        ),
        (
            "2 cm from it one is, at [64, 48] of wrist_cam, z 0.02",
            "2 cm from it one is, at [100, 100] of wrist_cam, z 0.02",
        ),
        # no picture is named in the same words, so it is one of the first camera's size
        (
            '{"ok":true,"summary":"wrist_cam: fine"},{"summary":"[640, 360]: (0.5, 0.4, 0.1)"}',
            '{"ok":true,"summary":"wrist_cam: fine"},{"summary":"[500, 500]: (0.5, 0.4, 0.1)"}',
        ),
        (
            "[640, 725]: outside the picture, which is 1280 by 720.",
            "[500, 1007]: outside the picture, which is 1000 by 1000.",
        ),
        # a place, a list and a size are no spots
        (
            '42 by 42 mm; middle (0.340, 0.163), "could": [], [1, 2, 3], [0.5], of [a, b]',
            '42 by 42 mm; middle (0.340, 0.163), "could": [], [1, 2, 3], [0.5], of [a, b]',
        ),
    ],
)
def test_what_the_tools_say_names_spots_as_the_llm_does(
    shares: Pointing, said: str, told: str
) -> None:
    assert shares.to_llm(said) == told


def test_a_spot_without_a_name_is_in_the_picture_that_was_asked_for(shares: Pointing) -> None:
    """The one of the call, or in a chain the one of the step that says it."""
    step = {"verb": "measure", "params": {"camera": "wrist_cam", "u": 500, "v": 500}}
    other = {"verb": "measure", "params": {"camera": "side_cam", "u": 500, "v": 500}}
    said, told = '{"ok": true, "summary": "[320, 240]: 42 mm"}', "[500, 500]: 42 mm"
    assert told in shares.to_llm(said, step)
    assert told in shares.to_llm(said, {**step, "params": json.dumps(step["params"])})
    # by the first picture's size where nobody names one
    assert "[250, 333]: 42 mm" in shares.to_llm(said, {"verb": "measure", "params": {"u": 500}})
    said = (
        '{"ok":false,"summary":"1 of 3 done","steps":[{"step":1,"summary":"[640, 360]: a"},'
        '{"step": 2, "summary":"[320, 240]: b"},{"step":3,"summary":"[640, 360]: c"}]}'
    )
    steps = [other, step, {"verb": "observe"}]
    for asked in (steps, json.dumps(steps)):
        heard = shares.to_llm(said, {"steps": asked})
        assert [f"[500, 500]: {one}" in heard for one in "abc"] == [True] * 3, heard


def test_a_close_up_is_a_picture_of_its_own_size(shares: Pointing) -> None:
    """One of 7 times is 1274 by 714. The LLM hears the spots that it sent there again, and the line
    under the close-up names the picture that it is a part of before its own tool point."""
    shares.shown([picture("close_up", 1274, 714)])
    for share in range(1001):
        asked = {"verb": "locate", "params": {"camera": "close_up", "points": [[share, share]]}}
        [[u, v]] = shares.to_robot(asked)["params"]["points"]
        assert shares.to_llm(f"[{u:g}, {v:g}]: ", asked) == f"[{share}, {share}]: "
    assert shares.to_llm(
        "side_cam: tool point at [640, 360], +x runs up. close_up: wrist_cam from [320, 240] to "
        "[480, 360], 7 times larger, tool point at [637, 357]."
    ) == (
        "side_cam: tool point at [500, 500], +x runs up. close_up: wrist_cam from [500, 500] to "
        "[750, 750], 7 times larger, tool point at [500, 500]."
    )


def test_before_the_first_picture_they_are_as_large_as_robolabs() -> None:
    shares = Pointing("thousandths")
    assert shares.to_robot({"camera": "any", "u": 500, "v": 500}) == {
        **{"camera": "any", "u": 640.0, "v": 360.0},
    }
    # what is no picture tells no size
    shares.shown([{"mime": "image/png", "data": "bm8gcGljdHVyZQ==", "caption": "camera any:"}])
    assert shares.to_llm("[640, 360]") == "[500, 500]"


def test_the_llm_is_told_what_it_counts_in() -> None:
    assert Pointing("thousandths").words == WORDS
    assert "from 0 to 1000" in WORDS and "thousandths of its picture" in WORDS
