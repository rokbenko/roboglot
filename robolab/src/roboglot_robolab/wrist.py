"""What turns the wrist of RoboLab's own arm by itself while something thin is in its fingers.

As long as the fingers of that hand press on something, joints 5 to 7 read a turn that nothing on
the hand makes: the first four joints feel no push that would. It comes with the hand as RoboLab has
it, and not on our own engine, nor with a hand of others whose finger drive has a limit. With things
that the fingers can measure it is 1 to 5 N m, and takes the hand 1 mm off its place. On something
thin they run wholly shut, which they did with things of up to 13 mm, and then it was 8 to 60 N m in
eight of ten of 165 carries that others recorded, 37 in the middle. The drives are springs: that
would take a hand that is sent joints 16 mm off its place in the middle and 4 degrees askew, and in
one of ten 27 mm and 7 degrees. Every move would say that it did not get there. Those arms were sent
poses of the hand, and a controller that looks where the hand is brought it there.

It is read step by step, by what the joints do beside what they were sent, and used twice. The wrist
is sent against it, as the arm is against a weight in the hand. And it tells something thin in the
fingers from nothing, which their own reading cannot."""

from __future__ import annotations

import math

import numpy as np

from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import pad_forward

SHUT = 0.95
"""From how far on the fingers count as wholly shut, 1 being shut. In those recordings no carry read
between this and 0.985."""
OUTSIDE_M = 0.5
"""What turns the hand from outside turns the first four joints too, mostly, and reads as a push
there, of about 2 N for every N m. So much of the wrist's turn says nothing of what is in the
fingers for every newton that they read."""
PINCHES_NM, STEPS = 2.0, 4
"""Something thin is in the fingers from when the wrist has read more than so many N m beside that
for so many steps running, until it has read less in all for as many. That told it in 313 of 329
such grips, and never took it back, and in 50 of 1,367 others at their end, in which nothing came
along."""
SHARE, REACH_M = 0.5, 0.1
"""How much of what is new in a step the wrist is sent against in the next, but for what a push so
far beside the tool point makes: an arm that is sent against what it leans on leans on it harder.
On a reckoned arm that gets the turns of those carries the hand is 0.3 mm off its way then in the
middle of the steps after the first second, and 3 in one of ten, where it was 23 and 32."""
MOST_NM = 80.0
"""Of 170 such carries 2 read more than this in most of their steps, and 17 more than 60. What holds
the hand fast and askew, as a handle may, can look the same as a turn of its own, and no more than
this is ever pushed against it."""


class Wrist:
    """What it reads in one arm, from the step on that closes the fingers."""

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        """The fingers open, or are not wholly shut."""
        self.nm = np.zeros(3)
        """What turns joints 5 to 7 by itself, N m, as far as they are sent against it."""
        self.pinches: bool | None = None
        """Whether something thin is between fingers that are wholly shut, or None while that is not
        known."""
        self._says = [0, 0]
        """For how many steps running it has read as with nothing, and as with something thin."""

    def against(self, joints: np.ndarray) -> np.ndarray:
        """These rows of joints, or one, as they are to be sent for the wrist to keep to them."""
        if not self.nm.any():
            return joints
        off = np.append(np.zeros(4), self.nm / kinematics.STIFFNESS_NM)
        return np.asarray(np.clip(joints - off, *kinematics.LIMITS_RAD.T))

    def feel(
        self, before: np.ndarray, sent: np.ndarray, now: np.ndarray, shut: float, step_s: float
    ) -> None:
        """One control step with the fingers told to close: the joints before it, as they were sent
        and after it, and how far the fingers are shut then."""
        if not shut > SHUT or not np.isfinite(now).all():
            self.forget()
            return
        share = 1.0 - math.exp(-step_s / kinematics.LAG_S)
        turns = kinematics.STIFFNESS_NM * (before + (now - before) / share - sent)
        moves = kinematics.levers(now, pad_forward(shut))
        push = np.linalg.solve(moves[:, :4] @ moves[:, :4].T, moves[:, :4] @ turns[:4])
        own = turns[4:] - moves[:, 4:].T @ push
        whole, pushed = (float(np.linalg.norm(some)) for some in (own, push))
        for i, so in enumerate((whole < PINCHES_NM, whole - OUTSIDE_M * pushed > PINCHES_NM)):
            self._says[i] = self._says[i] + 1 if so else 0
            if self._says[i] >= STEPS:
                self.pinches = bool(i)
        own *= min(max(whole - REACH_M * pushed, 0.0), MOST_NM) / max(whole, 1e-9)
        self.nm = self.nm + SHARE * (own - self.nm) if self.pinches else np.zeros(3)
