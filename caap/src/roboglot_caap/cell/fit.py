"""The marks' fit: the arm joints' offsets that put the jaws' tip where a person measured it.

A mark is a point on the table measured with a ruler from the base's origin, and the five arm
joints read with the tip touching it. Through the chain, with the cell's signs and tool offset,
each mark says where the tip should be, (x, y) on the table at z = 0, the table's height in the
chain's frame. The fit finds the offsets of the shoulder's pan and lift, the elbow and the wrist's
flex that bring the tip closest to every mark at once, by least squares (Gauss-Newton on the
chain's own Jacobian), and says how far each mark is from its tip before the fit and after it.

It suggests and never writes: `roboglot caap cell show` prints what it found, and a person who
takes it copies the offsets into the cell's `chain`. What it cannot tell:

- the wrist roll's offset, which it keeps as the cell gives it: the tip sits a few millimetres off
  the roll's axis (`roll_lever_m`), so a degree of roll moves it a tenth of a millimetre or so,
  below what a ruler reads;
- the signs, which it takes from the cell: a sign the wrong way round is a fit that leaves the
  marks far off, and says so in its distances;
- anything finer than the readings: `report_state()` prints whole degrees, so each joint can be
  half a degree from what the mark says, a few millimetres at the arm's reach, and the fit's
  distances after cannot go far below that;
- a table that is not at z = 0, such as an arm whose base stands on a plate: every height it
  gives is then off by the plate, and the fit bends the offsets to make up for it.

Three marks give nine numbers for four offsets, the fewest it fits from. Marks spread over the
table, near and far, left and right, tell the offsets apart; marks bunched together cannot, and
each offset's standard error (`stderr_deg`) says how well the marks pinned it down.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from roboglot_caap.so101 import chain
from roboglot_caap.so101.kinematics import wrap_deg
from roboglot_caap.so101.types import JOINTS

if TYPE_CHECKING:
    from roboglot_caap.cell.read import Mark

ARM = JOINTS[:5]

FITTED = ARM[:4]
"""The joints whose offsets the fit finds: every arm joint but the wrist roll."""

LEAST_MARKS = 3
"""The fewest marks the fit runs on: three points of three numbers each, for four offsets."""

MAX_STEPS = 50
"""Gauss-Newton steps before the fit gives up on settling."""

STEP_CLIP_DEG = 10.0
"""The most one step moves an offset, so that a first guess far off walks to the answer rather
than leaping past it into another branch of the arm."""

SETTLED_DEG = 1e-9
"""A step smaller than this, in degrees, on every offset, is a fit that has settled."""


@dataclass(frozen=True)
class MarkFit:
    """How far one mark is from where the chain puts the tip, in metres, before the fit (with the
    offsets the fit started from) and after it."""

    name: str
    before_m: float
    after_m: float


@dataclass(frozen=True)
class Fit:
    """What the fit found: every arm joint's offset (`offsets_deg`, the wrist roll's as it was
    given), each fitted offset's standard error (`stderr_deg`, infinite where the marks cannot
    tell it), each mark's distance before and after, and the distances' root mean square.
    `started_from_cell` says whether it started from the cell's offsets or from 0 on every joint,
    `settled` whether it settled within `MAX_STEPS`, and `roll_lever_m` how far the tip is from
    the wrist roll's axis."""

    offsets_deg: Mapping[str, float]
    stderr_deg: Mapping[str, float]
    marks: tuple[MarkFit, ...]
    rms_before_m: float
    rms_after_m: float
    started_from_cell: bool
    settled: bool
    roll_lever_m: float

    def note(self) -> str:
        """What the fit can and cannot tell, for a person reading it."""
        start = "the cell's offsets" if self.started_from_cell else "0 on every joint"
        said = (
            f"fitted from {len(self.marks)} marks, starting from {start}; the wrist roll's "
            f"offset is kept as the cell gives it, since the tip is "
            f"{self.roll_lever_m * 1000:.0f} mm off the roll's axis and a degree of roll moves "
            f"it {_roll_mm_per_deg(self.roll_lever_m):.2f} mm; it suggests, and writes nothing"
        )
        if not self.settled:
            said += f"; it did not settle in {MAX_STEPS} steps, so check the signs and the marks"
        return said

    def to_json(self) -> dict[str, Any]:
        return {
            "offsets_deg": dict(self.offsets_deg),
            "stderr_deg": {
                joint: (None if math.isinf(err) else err) for joint, err in self.stderr_deg.items()
            },
            "marks": {
                mark.name: {"before_m": mark.before_m, "after_m": mark.after_m}
                for mark in self.marks
            },
            "rms_before_m": self.rms_before_m,
            "rms_after_m": self.rms_after_m,
            "started_from_cell": self.started_from_cell,
            "settled": self.settled,
            "roll_lever_m": self.roll_lever_m,
            "note": self.note(),
        }


def _roll_mm_per_deg(lever_m: float) -> float:
    return lever_m * 1000.0 * math.pi / 180.0


def roll_lever_m(tool_offset_m: Sequence[float]) -> float:
    """How far the jaws' tip is from the wrist roll's axis: the roll turns the gripper body about
    its own z axis through its origin, so it is the tip's distance from that axis in the body."""
    local = chain.site_point(tool_offset_m)
    return float(math.hypot(local[0], local[1]))


def _residuals(
    marks: Sequence[Mark],
    sign: np.ndarray,
    offsets: np.ndarray,
    local: np.ndarray,
    *,
    jacobian: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Each mark's miss, the tip less the mark, stacked three to a mark; with `jacobian`, how the
    misses move per degree of each fitted offset."""
    misses = np.empty(3 * len(marks))
    jac = np.empty((3 * len(marks), len(FITTED))) if jacobian else None
    for i, mark in enumerate(marks):
        reading = np.array([float(mark.joints[joint]) for joint in ARM])
        q = np.radians(sign * reading + offsets)
        tip = chain.point(q, local)
        misses[3 * i : 3 * i + 3] = tip - np.array([mark.x_m, mark.y_m, 0.0])
        if jac is not None:
            # an offset adds to the chain's angle whatever the sign, so a degree of it is a
            # degree of the joint: the chain's column, per radian, over the radians in a degree
            jacp, _ = chain.jacobian(q, local)
            jac[3 * i : 3 * i + 3] = jacp[:, : len(FITTED)] * (math.pi / 180.0)
    return misses, jac


def _distances(misses: np.ndarray) -> np.ndarray:
    return np.linalg.norm(misses.reshape(-1, 3), axis=1)


def fit_marks(
    marks: Iterable[Mark],
    *,
    sign: Sequence[float],
    offset_deg: Sequence[float] | None,
    tool_offset_m: Sequence[float],
) -> Fit:
    """The offsets that bring the jaws' tip closest to `marks`, starting from `offset_deg` (the
    cell's, or 0 on every joint where it gives none), with the cell's `sign` and `tool_offset_m`.
    Fewer than `LEAST_MARKS` marks is a ValueError."""
    marks = list(marks)
    if len(marks) < LEAST_MARKS:
        raise ValueError(f"the fit needs {LEAST_MARKS} marks or more, and has {len(marks)}")
    signs = np.asarray(sign, dtype=float)
    start = np.zeros(len(ARM)) if offset_deg is None else np.asarray(offset_deg, dtype=float)
    local = chain.site_point(tool_offset_m)

    misses, _ = _residuals(marks, signs, start, local, jacobian=False)
    before = _distances(misses)
    offsets = start.copy()
    settled = False
    jac: np.ndarray | None = None
    for _ in range(MAX_STEPS):
        misses, jac = _residuals(marks, signs, offsets, local, jacobian=True)
        assert jac is not None
        step, *_ = np.linalg.lstsq(jac, -misses, rcond=None)
        biggest = float(np.abs(step).max())
        if biggest > STEP_CLIP_DEG:
            step *= STEP_CLIP_DEG / biggest
        offsets[: len(FITTED)] += step
        if biggest < SETTLED_DEG:
            settled = True
            break
    misses, jac = _residuals(marks, signs, offsets, local, jacobian=True)
    assert jac is not None
    after = _distances(misses)

    # each offset's standard error: the misses' spread left after the fit, over how strongly
    # the marks pull on that offset; an offset the marks do not pull on is told by none of them
    spare = misses.size - len(FITTED)
    spread = float(misses @ misses) / spare if spare > 0 else math.inf
    try:
        cov = np.linalg.inv(jac.T @ jac) * spread
        stderr = [math.sqrt(v) if v >= 0 and math.isfinite(v) else math.inf for v in np.diag(cov)]
    except np.linalg.LinAlgError:
        stderr = [math.inf] * len(FITTED)

    return Fit(
        offsets_deg={joint: wrap_deg(float(v)) for joint, v in zip(ARM, offsets, strict=True)},
        stderr_deg=dict(zip(FITTED, stderr, strict=True)),
        marks=tuple(
            MarkFit(mark.name, float(b), float(a))
            for mark, b, a in zip(marks, before, after, strict=True)
        ),
        rms_before_m=float(np.sqrt(np.mean(before**2))),
        rms_after_m=float(np.sqrt(np.mean(after**2))),
        started_from_cell=offset_deg is not None,
        settled=settled,
        roll_lever_m=roll_lever_m(tool_offset_m),
    )
