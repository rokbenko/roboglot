"""How an LLM names a spot in a picture, and how the robot's server does.

The verbs take a spot as a pixel, [u, v] from the top left corner, and name spots so in what they
say. Claude points in pixels too. Nemotron 3.5 Super VL points in thousandths of a picture's width
and height, and to be told the picture's size changed that in some answers only. On 29 December 2026
it was asked as a pilot is, in 38 scenes of our practice, to measure things whose place was known.
Asked for pixels it was 200 pixels off in the middle, and none of 93 spots lay within 60 pixels of
its thing. Asked for thousandths, which were made into pixels here, it was 10 off, and 85 of 100 lay
within 30.

So with `--points-in thousandths` the LLM is told that this is what a pixel is counted in (`WORDS`),
the spots that it sends are made into pixels, and those in what the tools say into thousandths. In
the words of the robot's server two numbers in square brackets are a spot in a picture and nothing
else is: a place on the table stands in round ones. `chat.py` does this for every call. No other
word or number is touched, and Claude's sessions have no part in it.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

from .stream import picture_facts

UNITS = ("thousandths", "pixels")
WHOLE = 1000
"""A picture's width, and its height, in thousandths."""
WORDS = f"""# Pixels

Every pixel, in what you send and in what you are told, is given in thousandths of its picture: \
[u, v], counted from the top left corner, u to the right from 0 to {WHOLE} and v down from 0 to \
{WHOLE}, whatever the size of the picture."""
"""What the LLM is told of it, at the end of its system prompt."""

USUAL = (1280, 720)
"""How large the pictures of RoboLab's cameras are, until one was seen."""
_SPOT = re.compile(r"\[(-?\d+(?:\.\d+)?), (-?\d+(?:\.\d+)?)\](?= of (\w+))?")
_CAPTION = re.compile(r"camera (\w+):")
_OUTSIDE = re.compile(r"(outside the picture, which is) \d+ by \d+")
_STEP = re.compile(r'"step":\s*(\d+)')
_NESTED = ("params", "steps")
"""What may come as a string of JSON, and is taken so by the robot's server."""


class Pointing:
    """Between the LLM's way and the robot's, for the pictures that the LLM was shown."""

    def __init__(self, unit: str) -> None:
        self.shares = unit == "thousandths"
        self._sizes: dict[str, tuple[int, int]] = {}

    @property
    def words(self) -> str:
        """What the LLM has to be told, or nothing."""
        return WORDS if self.shares else ""

    def shown(self, pictures: Iterable[Mapping[str, str]]) -> None:
        """Notes how large these pictures are, each by the name in its caption."""
        for picture in pictures if self.shares else ():
            named = _CAPTION.search(picture["caption"])
            facts = picture_facts(picture["data"]) or {"width": 0, "height": 0}
            if named and facts["width"] and facts["height"]:
                self._sizes[named[1]] = (facts["width"], facts["height"])

    def _size(self, name: Any) -> tuple[int, int]:
        """How large that picture is. For a name nobody knows it is as large as the first that was
        seen: RoboLab's cameras are alike, and a close-up is a few pixels smaller at the most."""
        return self._sizes.get(str(name)) or next(iter(self._sizes.values()), USUAL)

    # ── what the LLM sends ───────────────────────────────────────────────────────────────────

    def to_robot(self, asked: dict[str, Any]) -> dict[str, Any]:
        """The arguments of a call as the robot's server takes them."""
        try:
            return self._sent(asked, None) if self.shares else asked
        except RecursionError:  # nothing that has a spot in it lies so deep, and the server says so
            return asked

    def _sent(self, said: Any, camera: Any) -> Any:
        if isinstance(said, list):
            return [self._sent(one, camera) for one in said]
        if not isinstance(said, dict):
            return said
        camera = said.get("camera", camera)
        found: dict[str, Any] = {}
        for name, value in said.items():
            if name in ("u", "v"):
                value = _pixel(value, self._size(camera)[name == "v"])
            elif name == "points" and isinstance(value, list):
                value = [self._spot(one, camera) for one in value]
            elif name in _NESTED and isinstance(value, str):
                value = self._nested(value, camera)
            else:
                value = self._sent(value, camera)
            found[name] = value
        return found

    def _spot(self, said: Any, camera: Any) -> Any:
        if isinstance(said, list) and len(said) == 2:
            return [_pixel(one, side) for one, side in zip(said, self._size(camera), strict=True)]
        return self._sent(said, camera)

    def _nested(self, said: str, camera: Any) -> str:
        try:
            meant = json.loads(said)
        except ValueError:
            return said
        return json.dumps(self._sent(meant, camera)) if isinstance(meant, dict | list) else said

    # ── what it is told ──────────────────────────────────────────────────────────────────────

    def to_llm(self, words: str, asked: Mapping[str, Any] | None = None) -> str:
        """What a tool said to that call, with its spots as the LLM names them. One that names no
        picture is in the one that was named last before it in the same words, or else in the one
        that the call, or this step of it, had asked for."""
        if not self.shares:
            return words
        cameras = _cameras(asked or {})

        def told(found: re.Match[str]) -> str:
            before = words[: found.start()]
            said = before.rsplit('"', 1)[-1]
            # a close-up's line names the picture that it is a part of, and then its own tool point
            name = r"(\w+):" if said.endswith("tool point at ") else r"\w+"
            names = [one for one in re.findall(name, said) if one in self._sizes]
            steps = _STEP.findall(before)
            asked_for = cameras.get(int(steps[-1]) if steps else 0)
            wide, high = self._size(found[3] or (names[-1] if names else asked_for))
            u, v = float(found[1]) * WHOLE / wide, float(found[2]) * WHOLE / high
            return f"[{u:.0f}, {v:.0f}]"

        return _OUTSIDE.sub(rf"\1 {WHOLE} by {WHOLE}", _SPOT.sub(told, words))


def _cameras(asked: Mapping[str, Any]) -> dict[int, str]:
    """The camera that each step of a call names, by its number, or under 0 the call alone."""
    steps = _opened(asked.get("steps"))
    found = {}
    for number, step in enumerate(steps, 1) if isinstance(steps, list) else [(0, asked)]:
        params = _opened(step.get("params")) if isinstance(step, Mapping) else None
        camera = params.get("camera") if isinstance(params, Mapping) else None
        if isinstance(camera, str):
            found[number] = camera
    return found


def _opened(said: Any) -> Any:
    """What may come as a string of JSON, read."""
    try:
        return json.loads(said) if isinstance(said, str) else said
    except (ValueError, RecursionError):
        return None


def _pixel(said: Any, side: int) -> Any:
    """A number of thousandths as pixels of a picture's side, to a tenth, so that it comes back as
    the same number. What is no number stays as it is, and the robot's server says so."""
    if isinstance(said, bool):
        return said
    try:
        share = float(said) / WHOLE  # it may come as a string, which the server takes
    except (TypeError, ValueError, OverflowError):
        return said
    if not math.isfinite(share):
        return said
    # the far edge is still in the picture, and what lies beyond it stays outside
    return round(min(share * side, side - 0.1) if share <= 1 else share * side, 1)


__all__ = ["UNITS", "WHOLE", "WORDS", "Pointing"]
