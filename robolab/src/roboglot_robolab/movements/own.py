"""Which of the points that a camera shows are the arm itself, its hand, or what that holds."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import as_pose, pad_forward, pad_gap, pose_matrix
from roboglot_robolab.farend.kinematics import link_points
from roboglot_robolab.movements.space import Hand, near_any

ARM_M, HELD_M = 0.135, 0.12
"""How near to the middle of the arm its skin is, which was up to 13.0 cm off it in 69 looks, and to
the tool point what the hand holds. The next look sees through any strip of the arm that is left in
an earlier one, and that then counts as something that has moved."""
ACROSS_M, THICK_M, PAST_M = 0.09, 0.05, 0.02
"""How far the open hand reaches to both sides, how far the other way, and past the tool point."""
SKIN_M = 0.003
"""How near to the shape of the hand in `space.py` its skin is."""


@dataclass(frozen=True)
class Own:
    """The arm as it stood at a look."""

    links: np.ndarray
    """The points it runs through, from the base to the hand's mount."""
    mount: np.ndarray
    """Where that is, 4 by 4."""
    ahead: float
    """How far ahead of it the tool point is."""
    holds: bool
    closure: float = 0.0
    """How far the hand is shut."""

    @classmethod
    def of(cls, seen: Any) -> Own | None:
        """None where the simulator's numbers for the arm are none. The fingers of RoboLab's own arm
        read shut on something thin, and the look says of that whether it was there."""
        state = seen.state
        if not state.readable:
            return None
        closure = float(state.gripper)
        holds = seen.pinches or v.NOTHING_MM < 1000 * pad_gap(closure) <= v.OPEN_MM
        mount = pose_matrix(as_pose(state.tool))
        return cls(link_points(state.q), mount, pad_forward(closure), holds, closure)

    def turned(self, by: np.ndarray) -> Own:
        """The same arm in a frame that is turned by a 4 by 4 matrix."""
        return replace(self, links=self.links @ by[:3, :3].T, mount=by @ self.mount)

    def nearer(self, one: np.ndarray, other: np.ndarray) -> bool:
        """Whether the hand gets to one turn, a matrix, by no more of a turn than to another."""
        now = self.mount[:3, :3]
        return float((now * one).sum()) >= float((now * other).sum()) - 1e-9

    def skin(self, points: np.ndarray) -> np.ndarray:
        """Which points, (n, 3), are on the hand itself, and not on what it holds or is round."""
        hand = Hand.of(self.closure)
        at = self.mount[:3, 3] + (hand.at + np.array([self.ahead, 0.0, 0.0])) @ self.mount[:3, :3].T
        return near_any(points, np.column_stack((at, hand.radii)), SKIN_M)

    def has(self, points: np.ndarray) -> np.ndarray:
        """Which points are the arm's, the hand's, or of what that holds."""
        flat = points.reshape(-1, 3).astype(np.float32)
        out = np.zeros(len(flat), dtype=bool)
        links, mount = self.links.astype(np.float32), self.mount.astype(np.float32)
        for a, way in zip(links[:-1], np.diff(links, axis=0), strict=True):
            share = np.clip((flat - a) @ way / max(float(way @ way), 1e-9), 0.0, 1.0)
            out |= ((flat - a - share[:, None] * way) ** 2).sum(axis=1) < ARM_M**2
        x, y, z = ((flat - mount[:3, 3]) @ mount[:3, :3]).T
        hand = (np.abs(y) < ACROSS_M) & (np.abs(z) < THICK_M)
        out |= hand & (x > 0) & (x < self.ahead + PAST_M)
        if self.holds:
            out |= (x - self.ahead) ** 2 + y**2 + z**2 < HELD_M**2
        return np.asarray(out.reshape(points.shape[:-1]))
