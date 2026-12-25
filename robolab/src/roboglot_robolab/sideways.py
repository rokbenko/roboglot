"""Where RoboLab's own arm has little hold to the side, and what its drives are sent there.

With joint 2 near 0 the upper arm stands upright, and joints 1 and 3 turn about one upright line. In
RoboLab's file of the arm the links between the two have next to no inertia (issue 60 there). The
simulator's drives turn those links to and fro, and hardly the arm beyond them. One that is told to
stop on its way to the side runs on, for 10 cm and more, and one that is told to set off is late.
With the fingers straight down that is a ring about the base, some 4 cm wide, whose place hangs on
the height of the hand: about 0.44 m out for one 10 cm up, and 0.52 for one 20 cm up.

What the arm does there was read off public recordings of it in Isaac Sim 5.0, 400 episodes that
others flew. The turn `s` of both joints together goes by one law:

    s'' = HOLD * q2**2 * ((T - s) / LAG_S - s')

`T` is both targets together. Drives that have hold would make it s' = (T - s) / LAG_S at once. In
the 5,650 steps with an open hand, joint 2 within 0.06 rad of 0 and something to do the law is 0.3
mrad off after a step in the middle and 2 in nine of ten, and drives with hold are 9 and 36.

So the pull is weak there, but it stays in proportion to how far ahead the targets are, up to 0.6
rad in those recordings. The two joints are therefore sent farther ahead: by as much as it takes, by
that law, for the arm to turn in the next step as it would by the same targets if it had hold. The
line of a move and its time stay what they are.

RoboLab's own arm is known for that by the name that its far end gives (`WEAK`), from the first
step of an episode on, as the lag of its drives is. One that has hold would be thrown by it. So with
any other engine nothing is done before the arm has been seen to run on, which one with hold does
not. Then it is tried with a little, and only an arm that does not follow that gets the whole of it.
Either is taken for one with hold as soon as a step shows it to have some (`Sideways.feel`)."""

from __future__ import annotations

import math

import numpy as np

from roboglot_robolab.farend import kinematics

WEAK = "robolab"
"""How the name begins that an engine gives itself whose arm is like that: RoboLab's own is called
this and no more (`bridge/robolab/run.py`). Its makers say so in their issue 60 and kept the arm as
it was at 364f1b88, the commit that is flown, and 400 public episodes of it show it."""
HOLD = 1600.0
"""How well joints 1 and 3 have hold of the arm's turn, a second for each square radian of joint 2.
One number fits those recordings nearly as well as one for each distance from 0."""
NEAR_RAD, FULL_RAD = 0.1, 0.06
"""With joint 2 nearer to 0 than this they are sent farther ahead, and by all that the law asks for
from there on. At 0.1 the arm makes up 26 of 100 of what is left in a step, where it is 28 with full
hold."""
NUMB_RAD = 0.15
"""With joint 2 nearer to 0 than this nothing is felt from the side on an arm with little hold. It
is wider than where it is sent farther ahead: at 0.1 the arm still takes a step to come to its
speed, and that lag alone read as 2 to 6 N in 20 of 96 `carry`s on our practice engine, all where
nothing was. From here on it is there within half a step."""
SURE_RAD = 0.005
"""Joint 2 counts as so much farther from 0 than it is reckoned to be, since hold that comes back
sooner than was thought throws the arm."""
MOST_RAD = 0.8
"""How much farther ahead at the most, both together. No joint is ever sent farther from where it is
than what it trails by at its top speed, 0.435 rad (`_AHEAD`)."""
SPEEDS = 1.0
"""What a wrong speed at the end of a step counts for beside a wrong place, both a step on."""
TICKS = 8
"""Of the simulator's physics in a control step."""
RUNS_RAD, TELLS_RAD = 0.010, 0.020
"""A step on which that law and drives with hold would leave the arm so far apart tells the two from
each other: from the first of these on whether it is worth a try, and from the second for good."""
PART = 2 / 3
"""How much of the way from the one to the other it has to have gone for that. Of 27,000 steps in
those recordings with joint 2 far from 0, where that arm has hold, 19 would have been worth a try if
joint 2 had read 0.03."""
TRY_RAD = 0.1
"""How much farther ahead for a try, both together: an arm with hold goes 1 cm by that."""

_AHEAD = [float(v) * kinematics.LAG_S for v in kinematics.SPEED_RAD_S]


class _Law:
    """How the arm's turn goes on over one control step: how far it comes, `ahead * E + goes * w`,
    and how fast it turns then, `pull * E + keeps * w`, with both targets `E` ahead of it together
    and with it turning at `w`."""

    def __init__(self, before: float, after: float, step_s: float) -> None:
        tick = step_s / TICKS
        far = [(1.0, 0.0), (0.0, 1.0)]  # what is left, and the speed: from rest, and from a speed
        ends = []
        for left, speed in far:
            for n in range(TICKS):
                q2 = before + (after - before) * (n + 0.5) / TICKS
                hold = HOLD * q2 * q2 * tick
                speed = (speed + hold * left / kinematics.LAG_S) / (
                    1.0 + hold + hold * tick / kinematics.LAG_S
                )
                left -= tick * speed
            ends.append((left, speed))
        (left, self.pull), (gone, self.keeps) = ends
        self.ahead, self.goes = 1.0 - left, -gone


class Sideways:
    """What is known of one arm's hold, from the first step of an episode on."""

    def __init__(self, engine: str = "") -> None:
        self.loose, self._tries = engine.startswith(WEAK), False
        """Whether it has little hold where that law counts, as is known or as it has shown, and
        whether it ran on once and is to be tried."""
        self.went = self.speed = self._driven = 0.0
        """How fast it turned over the last step, radians a second; how fast it turns after it by
        that law, which knows nothing of what may hold it up; and how fast it would if nothing but
        its drives had set it going."""

    @staticmethod
    def near(*joints: np.ndarray) -> bool:
        """Whether any of these postures is one in which that law counts."""
        return min(abs(float(q[1])) for q in joints) < NEAR_RAD

    def against(self, sent: np.ndarray, now: np.ndarray, step_s: float) -> np.ndarray:
        """One row of targets as it is to go out, for an arm that stands at `now`, for the arm to
        turn by it as one that has hold would."""
        share = 1.0 - math.exp(-step_s / kinematics.LAG_S)
        before = float(now[1])
        after = before + share * min(max(float(sent[1]) - before, -_AHEAD[1]), _AHEAD[1])
        nearest = 0.0 if before * after < 0 else min(abs(before), abs(after))
        much = min(max((NEAR_RAD - nearest) / (NEAR_RAD - FULL_RAD), 0.0), 1.0)
        most = MOST_RAD if self.loose else TRY_RAD if self._tries else 0.0
        if not much * most:
            return sent
        begins, ends = (q + math.copysign(SURE_RAD, q) for q in (before, after))
        law = _Law(begins, ends, step_s)
        ahead = _ahead(sent, now)
        far = share * ahead
        fast = (ahead - far) / kinematics.LAG_S
        place, speed = far - law.goes * self.speed, fast - law.keeps * self.speed
        second = (SPEEDS * step_s) ** 2
        asks = (law.ahead * place + second * law.pull * speed) / (
            law.ahead**2 + second * law.pull**2 + 1e-12
        )
        more = much * min(max(asks - ahead, -most), most) / 2
        out = np.array(sent, dtype=np.float64)
        for i in (0, 2):
            there = min(max(float(sent[i]) + more, float(now[i]) - _AHEAD[i]), now[i] + _AHEAD[i])
            low, high = kinematics.LIMITS_RAD[i]
            out[i] = min(max(there, low), high)
        return out

    def feel(self, before: np.ndarray, sent: np.ndarray, now: np.ndarray, step_s: float) -> None:
        """One control step: the joints before it, as they were sent, and after it.

        What holds the arm up looks like little hold, so only one that ran on is tried. And a thing
        that pushes the arm along looks like one that runs on. So that goes by the speed which
        nothing but the drives would have given it."""
        if not (np.isfinite(before).all() and np.isfinite(now).all()):
            return
        ahead, went = _ahead(sent, before), float(now[0] + now[2] - before[0] - before[2])
        self.went = went / step_s
        law, held = _Law(float(before[1]), float(now[1]), step_s), _held(sent, before, step_s)
        loose = law.ahead * ahead + law.goes * self.speed
        if self.near(before, now):
            driven = law.ahead * ahead + law.goes * self._driven
            if abs(loose - held) > TELLS_RAD and (went - held) / (loose - held) < 1.0 - PART:
                self.loose = self._tries = False
            elif self._tries:
                if abs(loose - held) > TELLS_RAD and (went - held) / (loose - held) > PART:
                    self.loose, self._tries = True, False
            elif not self.loose and (driven - held) * self._driven > 0:
                runs = abs(driven - held) > RUNS_RAD
                self._tries = runs and (went - held) / (driven - held) > PART
        speed = law.pull * ahead + law.keeps * self.speed
        self.speed = speed + (went - loose) * law.keeps / law.goes
        self._driven = law.pull * ahead + law.keeps * self._driven


def runs_on(turns: float, q2: float) -> float:
    """How much farther an arm with little hold goes that turns at so many radians a second, until
    it stands: braked with all that joints 1 and 3 may be sent back by."""
    return turns**2 * kinematics.LAG_S / (2.0 * HOLD * MOST_RAD * max(q2 * q2, 1e-8))


def _ahead(sent: np.ndarray, now: np.ndarray) -> float:
    """How far joints 1 and 3 are sent ahead together, as far as that pulls."""
    return sum(min(max(float(sent[i] - now[i]), -_AHEAD[i]), _AHEAD[i]) for i in (0, 2))


def _held(sent: np.ndarray, now: np.ndarray, step_s: float) -> float:
    """How far both go together in a step if the arm has hold, no faster than a joint turns."""
    went = 0.0
    for i in (0, 2):
        left, most = float(sent[i] - now[i]), float(kinematics.SPEED_RAD_S[i])
        full = min(max(abs(left) / most - kinematics.LAG_S, 0.0), step_s)
        ran = math.copysign(most * full, left)
        went += ran + (left - ran) * (1.0 - math.exp((full - step_s) / kinematics.LAG_S))
    return went
