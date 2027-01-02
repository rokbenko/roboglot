"""The thin tools: each does one thing the pilot asked for, or refuses and says why.

`robolab_verbs()` returns them by name and `conditions()` the named preconditions, as every
adapter's do; `__init__.py` builds the manifest from both. `cards()` is what the tools say of
themselves, for the pilot's prompt: over MCP a pilot is told of them only by `robot_list_verbs`.

| Tool | What it does | Simulated time |
|---|---|---|
| `observe` | a picture from every camera, and the close-up while one is set | none |
| `locate` | pixels of the last look to points in the robot's frame, by the camera's depth | none |
| `zoom` | sets or ends the close-up | none |
| `report_state` | the state line, and the instruction again | none |
| `move_tool` | one straight move of the tool point, to a pose the pilot chose | the move's |
| `move_tool_path` | up to six such moves in a row, with open or close on arrival | the moves' |
| `gripper` | open or close, and what it then reads | the fingers' |
| `wait` | holds still | what was asked |
| `stop` | the core's: between two segments nothing moves, so it only ends a running tool | none |

**Simulated seconds are what is scarce.** A task allows 20 to 300 of them (RoboLab's own limits),
the clock runs only while the arm is told to move, and thinking and looking are free. So no tool
here holds the arm for a fixed time: each watches a reading and answers as soon as it says enough,
every answer ends with the time left, and one that moved says what it cost.

**The tool point** is what the pilot speaks in: midway between the two pads at the closure they
have now, not the gripper's mount. Closing carries the pads up to 14 mm further along the fingers,
so the point moves with them while the mount stands still.

**A tool decides nothing, but for one thing.** It tries nothing twice and aims nowhere but where it
was told. A move that is blocked ends there and says how far short it is. Before it sets out, each
way is held against what the looks so far show (`_freely`). Where something stands in it nothing
moves, and the answer says what, and a call that goes. `move_tool` alone, with an empty hand, first
tries one fixed way to the same place, straight up, level across and straight down, and where that
is free it goes there so and says it. `move_tool_path` goes as it was told or not at all.

**After every answer the arm holds where the state line says it is.** A move that ends short, or
is stopped on its way, lets the arm off (`_let_off`): what was sent last counts as the place it
stands at. An arm that went on pressing would tip over what stopped it after the answer was given,
and hold open the fingers it has pushed onto something. With a weight in its hand it sinks once
more by what the weight bends it, 6 to 13 mm for 0.7 kg, each time a move really ends short.

A move begins where the arm stands, whatever it was sent to before, and its whole way is worked
out before any of it is sent, so one the arm cannot make is refused and costs nothing. Then it goes
out in short segments, each one intent. Between two of them the tool looks at whether a stop came,
whether the episode is over and whether the arm still follows. RoboLab's drives trail what they are
sent like a first-order lag of 0.2 s, each joint on its own, so on a turn the tool point would leave
its line by centimetres. In the `joint` action space every row of joints goes out with their speeds,
by which the transport sends them ahead of it (`_led`), and the arm keeps to the line. In `abs_ik`
the simulator's own solver moves the joints, and nothing makes up for it.

**No pilot is left with nothing but refusals.** Joints that end at their limits can fold the arm
into a corner that few straight lines lead out of. So a refusal says what goes instead, and each
thing it names has been through the very function that refused the call. And one move is refused
from nowhere: to the start pose, where no straight line leads there, the arm goes on a curve, by
every joint turning back to where it began (`_by_joints`).

**Two things are kept from call to call** (`_Memory`): the angles the pilot gave last, since every
turn of the hand has two names and the answers use the one the pilot does; and the last look whose
pictures it was given, since the pixels it speaks of are in those.

The numbers below are from reading, some of them tried on an arm made of the same reading, and all
wait for the simulator (Gate 0).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import sys
from collections.abc import Callable, Container, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import islice, pairwise
from typing import Annotated, Any, Literal
from weakref import WeakKeyDictionary

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from roboglot.transport.base import CameraFrame, Intent, RobotState, frames_of
from roboglot.verbs.registry import (
    STOP_ENDED,
    STOPPED,
    NoParams,
    Precondition,
    Verb,
    VerbContext,
    VerbResult,
)
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    DOWN,
    Window,
    angle_between,
    as_pose,
    base_for_point,
    conjugate,
    matrix,
    multiply,
    pad_forward,
    pad_gap,
    pixel_of,
    point_ahead,
    point_at,
    segment,
    slerp,
    turned,
)
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.sideways import runs_on

# ── how the arm is moved ─────────────────────────────────────────────────────────────────────

SPEED_M_S = 0.5
"""How fast the tool point goes when the pilot says nothing. The leading public entry on RoboLab
(silos-0 at e0f332ae, `configs/submission.yaml` and `kinematics.py`) plays moves of up to 0.35 m
in 12 control steps, 0.47 m/s on average and 0.7 at the fastest."""
HOLDING_M_S = 0.3
"""The same with something in the hand. In episodes others have published of this hand, a grip that
had held was lost in 12 of 357 moves at 0.2 to 0.3 m/s and in 7 of 59 at 0.3 to 0.4."""
SPEED_MIN_M_S = 0.02
SPEED_MAX_M_S = 0.8
"""The slowest and the fastest a pilot may ask for. Past this the drives are sent more than 16 cm
ahead of the arm (`kinematics.LAG_S`), and that far they press on into whatever stops it."""
TURN_RAD_S = 2.0
"""How fast the hand turns at most. Straight down a turn is one joint's alone, and RoboLab's wrist
joints do at most 2.61 (`robolab/robots/droid.py`), so a quarter is left to catch up with. RoboLab
holds its own LLM policies to 1.5 (`eef_execution_timing_prompt` in
`policies/ai_native/common/prompts.py`), which makes a turn of 90 degrees a quarter of a second
longer."""

HALF_TURN_RAD = math.radians(10.0)
"""A turn this near to half a circle takes about as long both ways round, 0.2 s more at most. So
where the wrist runs out on the shorter way the hand goes the other, and either way the answer says
by which side it went: a pilot cannot know, and what the hand holds swings through there."""

SEGMENT_STEPS = 8
SEGMENT_M = 0.07
SEGMENT_RAD = 0.27
"""One intent carries at most this many control steps, this far, and this much of a turn. A segment
is what a stop and a blocked arm wait for, and it costs one message on the loopback, under a
millisecond beside a simulator's step, so at speed the last two bound it, to two steps."""
RAMP = (1 / 3, 2 / 3)
"""The first steps of a move that starts at rest go at these shares of its speed, and the last ones
of a move that ends at rest at the same, backwards. A joint that is sent ahead takes up its speed
within a thirtieth of a second. Reckoned for one of 0.3 kg m2 at 0.5 m/s, that pulls at 24 m/s2
without a ramp, at 16 with one step at half the speed and at 11 with these two, which end as soon;
and at 7 where nothing is sent ahead, with any ramp or none."""

ARRIVED_M = 0.005
ARRIVED_RAD = math.radians(3.0)
"""Reached: the measured tool point is this near the one asked for, and the hand turned as asked to
this. silos-0 holds its moves to the same 5 mm and to 2.9 degrees. The arm is still closing in
then, so by the next picture it is nearer."""
SAG_M = 0.02
"""Reached too in `abs_ik`, with something in the hand: this far off by its weight alone. The drives
are springs of 400 N m a radian, and RoboLab takes the weight off the arm itself and not off what it
holds (`robolab/robots/droid.py`), so a thing bends the arm by `J J^T F / 400` for as long as it is
held: 13 to 17 mm a kilogram over the table, down and a little back. In a private MuJoCo run 0.7 kg
did so in eight places, to within 2.2 mm of that direction. In `joint` the drives are told to hold
it up (`_weighed`)."""
LOAD_SHARE = 0.5
"""How much of the weight that is missing the drives are told of at each step. All of it at once
would be right for an arm that trails by exactly the lag that was read, and it does not."""
LOAD_NEAR_N, LOAD_QUIET_M = 1.0, 0.001
"""A weight is known when the drives miss no more of it than 100 g, which is 1.5 mm, and the hand
went up or down by no more than this in the last step."""
HUNG_STEPS = 6
"""How many steps at the most a hand that grips nothing is watched for something that hangs on it.
Where nothing does, the first one says so, or the last one of the way (`_hung`)."""
LOAD_BESIDE = 0.5
"""How far beside the way a weight bends the arm it may still be one, as a share of how far down. A
thing that drags on something, or hangs far off the pads, pulls aside too. In a flight on our own
engine 2.3 kg did so by a third of how far it took the hand down."""
G_M_S2 = 9.81
TELLS = 4
"""How many joints, from the first on, tell what pushes on a hand whose fingers press on something.
The wrist's three read a turn of their own then, which nothing on the hand makes and the first four
do not feel. In 497 carries that others recorded of RoboLab's own arm joint 5 read 1.5 N m of it in
the middle and 3.2 in one of ten, and 33 in the middle of 165 more, whose fingers had run wholly
shut on something thin. In RoboLab's one recording on Isaac Sim 5.0 it was 2.0. An open hand has
none of it, and there seven read what pushes with little more than half the noise of four."""
SLIDES, SLIDE_LEAN = ((2.45, 0.0007), (4.9, 0.002)), 0.3
"""RoboLab's own hand lets what it holds slide out while it moves and not while it rests: for each
newton over the first number of a pair by the second one a second, both pairs added up, and in the
main whatever its speed. It stops where more than the last share of the weight lies along the line
on which the pads close, with one finger partly under the thing. Counted in 1,200 episodes that
another entry published, over 1,200 carries: up to 0.3 kg slid by 1 mm a second, 0.5 kg by 1.4 in
free air (after its first second, in which it slid by 4), 1 kg by 13 to 18 and 1.5 kg by 21. Over
0.6 kg, 17% of the 63 that hung straight down came to their end, at 19 mm a second; 10 that leaned
slid by 0.7."""
PASSED_M = 0.02
PASSED_RAD = math.radians(10.0)
"""The same for a waypoint that is only passed. An arm that trails its line is let round the corner
by it, which saves a quarter of a second from 0.5 m/s."""
SETTLE_S = 1.5
"""The longest a move waits after its last segment for an arm that is still closing in, or for
fingers that still close. From the lag of 10 cm at 0.5 m/s an arm in free air is within `ARRIVED_M`
in 0.6 s, and one whose joints were sent ahead in 0.2."""
CREEP_M = 0.0005
CREEP_RAD = math.radians(0.3)
STILL_STEPS = 2
"""An arm that came nearer by less than this in each of so many control steps, and went no further
than this any other way, has stopped. In free air one that is 5 mm short comes 1.4 mm nearer in a
step, and with something heavy in its hand it swings beside its place before that."""
STALL_M = 0.02
STALL_RAD = math.radians(10.0)
STALL_SHARE = 0.25
"""Blocked: the arm is this much further behind than its drives explain, further than one segment
ago, and has covered less than this share of the last segment."""
HURRY_SHARE = 0.9
"""And, where the simulator's own solver moves the joints, none of them ran at this share of its top
speed meanwhile. One that does is what holds the hand back, and the arm is catching up."""
TWIST_RAD = math.radians(15.0)
"""A hand this near to the turn the pilot asked for was only pushed off it by what it touched, and
the next move takes it back there. One further off never got there, and the next move keeps it as
it is."""
RUNS_CM_S = 1.0
"""An arm with little hold to the side that turns faster than this has not stopped."""
RUNS_M = 0.08
"""One that cannot be stopped within this has not arrived, wherever it is. On our practice engine
the next second took 9 of 12 such arms 6 to 13 cm on, and 6 of 163 others that turned there by over
2 cm, 4 at the most."""
TREMBLES_M, TREMBLES_STEPS = 0.015, 3
"""And one that can be, but not at once, has arrived if it kept this near to its place for so many
steps: it goes to and fro there by a centimetre."""
RUNS_ON = 0.9
"""One that is farther from its place than `RUNS_M` and going away from it, and has more than this
of its speed left after each of `STILL_STEPS` steps, is not waited for: a tenth of it would be left
after `SETTLE_S`. Where the arm holds 0.72 are left after a step."""
LIMIT_RAD = 0.03
"""A joint this near to a limit stands at it: 1.7 degrees, more than a reading strays from a hard
stop."""
STRETCHES = 3
"""How often a leg may be given more time before its line counts as one the arm cannot follow."""
SOLVER_DAMPING = 0.01
"""What RoboLab's own solver for `abs_ik` adds to stay calm where the arm is stretched out: the
default of Isaac Lab's `DifferentialIKController` for `dls`, which `robolab/robots/droid.py` leaves
as it is."""
SOLVER_ROUNDS = 2
"""How often within one control step the reckoning works that solver out. The simulator does it at
each of its 8 physics steps. Of 60 random moves 2 told apart those that arrive as 8 did in 59, at a
quarter of the cost."""

NEAR_START_M = 0.01
"""A move that is to end this near to it is one to the start pose."""
UNFOLD_SHARE = 0.4
"""Where no straight line leads there, no joint goes home faster than this share of its top speed,
so it takes 1.6 to 3.2 s."""
UNFOLD_STEPS, UNFOLD_ROUNDS = 150, 3
CLEAR_M = 0.2
"""On that way the hand may come down to this height, and no lower unless it is lower already."""
ARM_STEPS = 3
"""The arm behind the hand is held against the looks at one in so many steps of its way: 10 cm at
the usual speed, and its spheres are 5 to 7 cm large."""
OTHER_ROUND, HIGHER_CM = (30, 60, 90), 30
"""So far the hand is turned about its own fingers, to both sides, and so many centimetres higher it
ends, in what is named instead of a move that would end in something."""
OTHER_ROUNDS, OTHER_TRIES = 2, 4
"""What is named instead may have something in its way too: so often one that goes is looked for,
among so many of the nearest each time, since every one takes as long to work out as the call."""
OTHER_TURNS = (15, 30, 45, 90)
OTHER_PLACES_M = (0.05, 0.1, 0.2, 0.3)
"""What a refusal tries for an answer: the hand turned by so many degrees, or a place so far off. A
line that goes is found in 16 ms, and one that does not is given up after 160, so the whole of it
takes 1 to 4 s of processor time, while the simulator stands still."""

# ── the gripper ──────────────────────────────────────────────────────────────────────────────

GRIP_STILL = 0.005
"""The fingers have stopped when their closure, 0 to 1, changed by less than this in each of
`GRIP_STILL_STEPS` control steps. Closing on nothing they change by about 0.14 a step: they took 7
steps in the one episode RoboLab publishes, made with Isaac Sim 5.0."""
GRIP_STILL_STEPS = 2
"""RoboLab's own simulator recorded 177 closings of our flights that waited for four such steps.
With two they end 0.15 s sooner on average, and in 2 of them, both on nothing, the fingers went on
by over 1.7 mm after that. What goes on once the arm moves is told as it moves."""
GRIP_WIDE = 0.02
"""Fingers that were told to open and read less than this are at the end of their way, and nothing
is waited for. In those recordings 140 of 149 openings read so within two steps, and stayed."""
GRIP_BEGIN_S = 0.4
"""How long a reading that has not moved at all is waited for before it counts as stopped."""
GRIP_STANDS_M = 0.001
"""And the hand stands where it went by less than this in such a step. Something thin in the fingers
turns the wrist of RoboLab's own arm by itself, and the hand comes back from that once the arm is
sent against it (`wrist.py`)."""
GRIP_MAX_S = 2.0
"""The longest the fingers are waited for. A close on nothing took 0.5 s in that episode, and takes
1.3 s with silos-0's gripper, whose physics is another."""
NOTHING_MM = 2.5
"""Pads that closed to this gap or less have nothing between them, or something this thin: 1.8 mm
is their gap at full closure (`geometry.PAD_GAP_M`), and RoboLab's own episode reads that on
nothing."""
OPEN_MM = 80.0
"""Pads told to open that stand nearer than this are held by something: open is 85 mm."""
UNDER_UP_M = 0.10
"""So much higher the hand turns level, with one finger under what is as wide as it opens and stays
in it. In two practice flights such a thing of 0.2 kg stayed through three `set_down`s, two
closings and openings, two ways aside, two leans by 45 degrees and a turn by as much. One of them
fell as the hand turned level so, the one time that was tried. On our practice engine, whose open
pads press on it with 5 to 13 N, nothing freed the hand of what is 85 to 91 mm wide: 35 tries in 7
ways, 9 of them this one. So the answer does not promise it."""
SLIPPED_MM = 2.0
"""A gap that changed by this much while the gripper was told to stay closed is worth saying."""
TIPS_PAST, TIP_M = "1 to 2 cm", 0.019
"""How far the fingertips reach past the tool point. Robotiq gives 162.8 mm from flange to tip with
the fingers closed, which is 19 mm past the pads' midpoint; silos-0 notes that in RoboLab its lowest
close left the mount 0.151 m above the table, which leaves 7."""
CLOSE_ABOVE_CM = 2.1
"""How low over a table the tool point may be to close: the open tips just clear it. On MuJoCo, with
fingers as weak and as fast as the ones in RoboLab's recordings, 16 of 16 boxes 10 to 28 mm high and
15 to 60 mm wide were held from there, and 11 of 16 before the hand was drawn back (`_Drawn`): the
tips stood on the table, and the fingers with them, wide open."""
PADS_TRY_M, PADS_FAST_M, PADS_STILL_M = 0.002, 0.0045, 0.0003
"""How the hand is drawn back while its fingers close (`_Drawn`): by the first of these to begin
with and wherever the fingers stand, to try whether that lets them go on, and by nothing in the step
after one in which the pads swung further forward than the second. Pads that move by less than the
last in a step stand. The swing is 13.6 mm in all (`geometry.PAD_FORWARD_M`), and its first step is
3.6 mm with the seven that a close on nothing took in the episode RoboLab publishes, made with Isaac
Sim 5.0. In others' recordings, made with 6.0, a close took three steps, the first of 12 mm. To
begin with 4 mm instead of 2 closed no sooner in 5 of 5 grips on MuJoCo, and lifted more."""
PADS_WAIT = 6
"""So many control steps a hand waits off its tips (`_Drawn`) for them to come free."""
PADS_HELD_M = 0.001
"""A hand that is held back by more than this while its fingers stand gives way to that (`_Drawn`).
Over a table on our practice engine, with fingers as weak as in others' recordings, it was 4 mm
where the tips stuck on the table, 59 to 61 mm apart, and under 1 mm in free air."""
PUSHED_M = 0.005
"""A hand that moved further than this while its fingers closed was pushed: what an arm that has
arrived may still have to go is less. On MuJoCo fingers that closed with the tool point 2 cm above
a table pressed on it with 106 to 170 N, and the hand slid about a centimetre."""
LEVEL_ABOVE_CM, LEANING_ABOVE_CM = 9, 2
"""How low the tool point gets over a table: with level fingers 88 mm, where the arm's wrist meets
it, rolled by 90 degrees or by 180, and 19 to 23 mm at pitch 30 to 90, where the fingertips do.
Tried on MuJoCo with Menagerie's Panda and 2F-85, whose wrist carries no camera. RoboLab's hangs
at one side of the hand and may meet a table sooner."""
LEVEL_LOW_M = 0.3
"""How high the point has to be for a level hand to go there along the line from the base: of 42
poses 0.4 to 0.7 m out, 1 of 14 goes at 0.1 to 0.2 m, 9 at 0.2 to 0.3 and 12 above that. With yaw 40
degrees and more off that line it is 12 to 14 at every height."""
FOREARM_UNDER_CM = 15
"""How far under the tool point the forearm's skin can hang behind a level hand. Of 1,166 poses over
the table, drawn at random and solved, it was at most 15 cm at pitch 0 and 12 at pitch 30, and none
hung under the point from pitch 45 on. In flights on our own engine 7 of the 11 moves that the arm
behind the hand stopped were stopped by a forearm that hung so."""
TIPS_ACROSS_CM, HAND_ACROSS_CM, HAND_BEHIND_CM = 11, 15, 2
"""How wide the open hand is, the way its pads part: at the fingertips, and from so far behind the
tool point on. Measured on MuJoCo Menagerie's meshes of the 2F-85, 109 to 115 and 148 mm. They put
the pads' midpoint 130.7 mm from the mount, and RoboLab's table 130.1."""
PALM_CM, SHALLOW_CM = 4, 1.5
"""How deep a thing fits between the fingers, from the tool point back to the palm: 40 mm by the
shapes in RoboLab's own robot file, and 41 to 43 by Menagerie's meshes. From 26 mm on the inner
links of the fingers hold what is wide, and not the pads: in another entry's recordings from RoboLab
one thing with straight sides, 58 mm apart, left the same gap from 15 to 24 mm deep, and one that
was wider by 1, 5 and 10 mm at 26, 31 and 39. It holds no worse for that. In others' episodes 307 of
340 grips 35 to 60 mm deep held for a second, and 125 of 137 at 15 to 35 mm.

With less behind the point than the second number it often slips out. In our practice flights that
was so for 14 of 46, and for 5 of 188 that were gripped deeper, what has one heavy end left aside.
What is round and lies across the pads fits with its axis at the tool point."""

# ── looking ──────────────────────────────────────────────────────────────────────────────────

CLOSE_UP = "close_up"
"""What the picture `zoom` asked for is called, among the cameras' names."""
MAX_POINTS = 12
MAX_WAYPOINTS = 6
MAX_WAIT_S = 5.0
EDGE_PX = 3
"""How far around a pixel `locate` looks for a surface that disagrees with it. At 0.9 m from a
shoulder camera three pixels are 5 mm, and at the fingertips from the wrist camera 1.5 mm."""
EDGE_M = 0.01
"""How far the depths around a pixel may lie off one plane before the pixel counts as on an edge.
A slanted surface is a plane however steep it is, so only a step or a sharp bend counts."""
BESIDE_CM = 7
"""How far from the place below it the tool point's pixel shows a table that is 10 cm further down,
the fingers pointing straight down: 67 mm in RoboLab's wrist camera, and 130 in the one that looks
over the arm's left shoulder."""

LOOKS = 6
"""So many looks before the last are kept at the most (`_Memory.looks`), of 7 MB each for two
cameras of 1280 by 720."""

OLDER = 8
"""And so many from before something was last touched, until what they show is put together
(`_Memory.stood`)."""

LOOK_TIMEOUT_S = 60.0
"""Wall time for a look: a simulator renders every camera for it."""
READ_TIMEOUT_S = 60.0
"""Wall time for a tool that only reads. Its sums take some seconds, and on a crowded computer 29 of
1,807 measurements took over 20. The clock of the episode stands still meanwhile."""
MOVE_TIMEOUT_S = 600.0
"""Wall time for a tool that moves: the longest Roboglot allows. The simulator may run well below
real time, and what bounds a move is its own simulated time."""


# ── what the pilot may say ───────────────────────────────────────────────────────────────────


def _short_schema(schema: dict[str, Any]) -> None:
    """A tool's parameters in as few words as say them: pydantic gives every one a title that
    repeats its name, and one that may be left out a second type and a default of null."""
    schema.pop("title", None)
    for entry in schema.get("properties", {}).values():
        entry.pop("title", None)
        kinds = [kind for kind in entry.pop("anyOf", ()) if kind.get("type") != "null"]
        for kind in kinds[:1]:
            entry.update(kind)
        if entry.get("default", "") is None:
            del entry["default"]


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, json_schema_extra=_short_schema)


class LocateParams(_Params):
    camera: str
    points: list[Annotated[list[float], Field(min_length=2, max_length=2)]] = Field(
        min_length=1, max_length=MAX_POINTS
    )


class ZoomParams(_Params):
    camera: str
    u: float
    v: float
    factor: float = Field(default=4, ge=2, le=8)


class MoveToolParams(_Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    yaw: float | None = Field(default=None, ge=-360, le=360)
    pitch: float | None = Field(default=None, ge=-90, le=180)
    roll: float | None = Field(default=None, ge=-180, le=180)
    speed: float | None = Field(default=None, ge=SPEED_MIN_M_S, le=SPEED_MAX_M_S)

    @model_validator(mode="after")
    def _somewhere(self) -> MoveToolParams:
        given = (self.x, self.y, self.z, self.yaw, self.pitch, self.roll)
        if all(v is None for v in (*given, getattr(self, "grip", None))):
            raise ValueError("give at least one of x, y, z, yaw, pitch and roll")
        return self


def _named(numbers: dict[str, float]) -> str:
    return ", ".join(f"{name} {value:g}" for name, value in numbers.items())


START = {"x": 0.36, "y": 0.0, "z": 0.342, "pitch": 90.0, "yaw": 0.0, "roll": 0.0}
"""The start pose as a pilot asks for it: where the open pads are with the arm at
`kinematics.START_RAD`, to the millimetre, the fingers straight down."""
START_AT = np.array([START["x"], START["y"], START["z"]])


class OneMoveParams(MoveToolParams):
    anyway: bool = False


class Waypoint(MoveToolParams):
    grip: Literal["open", "close"] | None = None


class MoveToolPathParams(_Params):
    waypoints: list[Waypoint] = Field(min_length=1, max_length=MAX_WAYPOINTS)
    anyway: bool = False


class GripperParams(_Params):
    action: Literal["open", "close"]


class WaitParams(_Params):
    seconds: float = Field(gt=0, le=MAX_WAIT_S)


# ── which way the hand points ────────────────────────────────────────────────────────────────

_X, _Y, _Z = np.eye(3)
_UPRIGHT_RAD = math.radians(3.0)
"""Fingers this near to straight up or down face nowhere: yaw and roll turn the hand about one
line there, and the whole of it is called yaw."""


Angles = tuple[float, float, float]
"""Yaw, pitch and roll, degrees."""


def rotation_of(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """The hand's rotation from the three angles the pilot speaks in, degrees: twisted by `roll`
    about its own fingers, then dipped by `pitch` below level, then faced by `yaw`. These are the
    usual roll, pitch and yaw about the fixed x, y and z axes, of a body whose forward is the way
    the fingers point."""
    faced = turned(_Z, math.radians(yaw))
    dipped = turned(_Y, math.radians(pitch))
    return multiply(faced, multiply(dipped, turned(_X, math.radians(roll))))


def angles_of(rotation: np.ndarray, like: Angles | None = None) -> Angles:
    """`rotation_of` backwards: yaw, pitch and roll in degrees.

    Every turn has two names: (yaw, pitch, roll) and, with the hand turned round and upside down,
    (yaw + 180, 180 - pitch, roll + 180). It gets the one nearer to `like`, the angles the pilot
    gave last, who thinks in those and may change one of them alone, and where both are as near,
    as after a lean to a finger's side, the one with the pitch under 90. Without any it gets the one
    whose roll is within 90 degrees of level, so that fingers that lean back past straight down
    read as a pitch over 90. Straight up and down, yaw and roll turn the hand about one line, and
    all of it that `like` does not call roll is called yaw."""
    r = matrix(rotation)
    fingers, across = r[:, 0], r[:, 1]
    level = math.hypot(fingers[0], fingers[1])
    if level < math.sin(_UPRIGHT_RAD):
        roll = 0.0 if like is None else math.radians(like[2])
        yaw = math.atan2(-across[0], across[1]) + math.copysign(1.0, -fingers[2]) * roll
        ahead = fingers[0] * math.cos(yaw) + fingers[1] * math.sin(yaw)
        return _wrapped(yaw), _wrapped(math.atan2(-fingers[2], ahead)), _wrapped(roll)
    yaw = math.atan2(fingers[1], fingers[0])
    pitch, roll = math.atan2(-fingers[2], level), math.atan2(r[2, 1], r[2, 2])
    one = (_wrapped(yaw), _wrapped(pitch), _wrapped(roll))
    other = (_wrapped(yaw + math.pi), _wrapped(math.pi - pitch), _wrapped(roll + math.pi))
    if other[1] < -90.0:  # a pitch no call takes, for fingers that point up
        return one
    if like is None:
        return one if abs(one[2]) <= 90 + 1e-6 else other
    return min(one, other, key=lambda name: _far_from(name, like) + (name[1] > 90.0))


def _far_from(name: Angles, like: Angles) -> float:
    return sum(abs(_wrapped(math.radians(a - b))) for a, b in zip(name, like, strict=True))


def _wrapped(radians: float) -> float:
    """The same angle in degrees, over -180 and up to 180."""
    return 180.0 - (180.0 - math.degrees(radians)) % 360.0


# ── one reading of the arm ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Arm:
    """The arm as the tools speak of it: by its tool point and not its mount."""

    t: float
    at: np.ndarray
    """The measured tool point."""
    turn: np.ndarray
    sent_at: np.ndarray
    """Where the pose last sent puts the tool point, at the closure the fingers have now."""
    sent_turn: np.ndarray
    closure: float
    closed: bool
    """Whether the gripper was last told to close, whatever it reads."""
    q: Any = None
    """The seven joints, radians, where they could be read."""
    q_sent: Any = None
    """And as they were sent last, which only the `joint` action space does."""
    lead_s: float = 0.0
    """By how many seconds of its speed a joint is sent ahead that comes with one."""
    load_n: float | None = None
    """What the drives were told to hold up in the last step, newtons, or None where nobody tells
    them: in `abs_ik`."""
    pinches: bool | None = False
    """Whether something thin is between fingers that read wholly shut, as the wrist tells it
    (`wrist.py`), or None while it has yet to tell."""
    loose: bool = False
    """Whether it has little hold to the side as it stands (`sideways.py`), as far as is known."""
    weak: bool = False
    """Whether it is an arm that has that with joint 2 near 0, wherever it stands."""
    turns: float = 0.0
    """How fast it turned about its base there in the last step, radians a second, to its left above
    0."""
    bare: bool = False
    """Whether the hand was shut on nothing before (`_Memory.bare`)."""

    @classmethod
    def of(cls, state: RobotState, bare: bool = False) -> Arm | None:
        """None where the simulator's numbers for the arm are none."""
        tool, closure = state.extras.get("tool"), state.extras.get("gripper")
        if tool is None or closure is None:
            return None
        sent = state.extras.get("commanded")
        ahead = pad_forward(closure)
        measured, told = as_pose(tool), as_pose(tool if sent is None else sent)
        return cls(
            t=state.t,
            at=point_ahead(measured, ahead),
            turn=measured[3:],
            sent_at=point_ahead(told, ahead),
            sent_turn=told[3:],
            closure=float(closure),
            closed=bool(state.extras.get("closed")),
            q=state.extras.get("q"),
            q_sent=state.extras.get("q_sent"),
            lead_s=float(state.extras.get("lead_s") or 0.0),
            load_n=state.extras.get("load_n"),
            pinches=state.extras.get("pinches", False),
            loose=bool(state.extras.get("loose")),
            weak=bool(state.extras.get("weak")),
            turns=float(state.extras.get("turns") or 0.0),
            bare=bare,
        )

    @property
    def gap_mm(self) -> float:
        return 1000.0 * pad_gap(self.closure)

    @property
    def holds(self) -> bool:
        """Whether something is between the pads, as far as their reading tells, or the wrist's."""
        reads = self.gap_mm > NOTHING_MM or bool(self.pinches)
        return self.closed and reads and not self.bare

    @property
    def thin(self) -> bool:
        """Whether that is something of which only the wrist tells: the fingers read shut on it."""
        return self.holds and self.gap_mm <= NOTHING_MM

    @property
    def asks(self) -> bool:
        """Whether the wrist has yet to tell if something thin is there."""
        shut = self.closed and self.gap_mm <= NOTHING_MM
        return shut and self.pinches is None and not self.bare

    @property
    def tells(self) -> int:
        """How many of its joints, from the first on, tell what pushes on the hand (`TELLS`)."""
        return TELLS if self.holds or self.asks else 7

    @property
    def bend(self) -> np.ndarray:
        """Where every newton of a weight in the hand takes the tool point, metres: down, and a
        little back."""
        moves = kinematics.levers(self.q, pad_forward(self.closure))
        return np.asarray(-(moves @ moves[2]) / kinematics.STIFFNESS_NM)

    def hangs(self, at: np.ndarray) -> bool:
        """Whether nothing but the weight of what it holds keeps it from there: it is off by up to
        `SAG_M` along the way a weight bends the arm as it stands, and beside that by no more than
        an arrival allows. What holds the hand up from below, or back from in front or beside,
        moves it another way."""
        if self.q is None or not self.holds:
            return False
        down = self.bend / np.linalg.norm(self.bend)
        off = self.at - at
        along = float(off @ down)
        return 0 < along <= SAG_M and float(np.linalg.norm(off - along * down)) <= ARRIVED_M

    def there(self, at: np.ndarray, turn: np.ndarray) -> bool:
        """Whether an arm that has come to rest here has arrived there."""
        far, askew = self.off(at, turn)
        return askew <= ARRIVED_RAD and (far <= ARRIVED_M or self.hangs(at))

    @property
    def as_sent(self) -> bool:
        """Whether the arm has got to where it was sent."""
        return self.there(self.sent_at, self.sent_turn)

    def leaves(self) -> tuple[np.ndarray, np.ndarray, Any]:
        """Where a line begins, and the joints there: where the arm was sent if it has got there,
        so that one move goes on where the last one ended, and else where it stands."""
        if self.as_sent:
            return self.sent_at, self.sent_turn, self.q if self.q_sent is None else self.q_sent
        return self.at, self.turn, self.q

    def keeps(self, like: Angles | None) -> tuple[np.ndarray, np.ndarray]:
        """What a call keeps of the numbers it leaves out. The tool point as last sent, and as it
        reads along any axis on which the arm is not there. So lifting straight up does not copy a
        millimetre the arm was still short of, and moves with a weight in the hand do not go down by
        what it bends the arm, each from the last. And the turn of the hand that the pilot asked for
        last (`like`), unless it is further than `TWIST_RAD` from that."""
        there = (np.abs(self.at - self.sent_at) <= ARRIVED_M) | self.hangs(self.sent_at)
        told = self.sent_turn if like is None else rotation_of(*like)
        near = angle_between(self.turn, told) <= TWIST_RAD
        return np.where(there, self.sent_at, self.at), told if near else self.turn

    def due(self, joints: np.ndarray) -> np.ndarray:
        """These joints, at which it is due, where what it is off by is to tell a push. With little
        hold to the side joints 1 and 3 lag and run on by themselves, so they are due where they
        are."""
        if not self.loose:
            return joints
        return np.where([n in (0, 2) for n in range(7)], self.q, joints)

    def rests(self, was: np.ndarray, now: np.ndarray, step: float) -> np.ndarray:
        """How far off its place each joint would come to rest by what pushes on the arm, from what
        it was off by a step ago and is now: in every step a drive makes up a share of what is left.
        What joints 1 and 3 are off by where they have little hold to the side is no push, and
        neither is what they were off by as they came there."""
        rest = was + (now - was) / (1.0 - math.exp(-step / kinematics.LAG_S))
        return np.where([self.loose and n in (0, 2) for n in range(7)], 0.0, rest)

    def off(self, at: np.ndarray, turn: np.ndarray) -> tuple[float, float]:
        """How far the measured tool point is from `at`, metres, and the hand from `turn`,
        radians."""
        return float(np.linalg.norm(self.at - at)), angle_between(self.turn, turn)


def _numbers(point: np.ndarray) -> str:
    """`(0.512, -0.103, 0.034)`: metres to the millimetre, and no minus zero."""
    return "(" + ", ".join(f"{round(float(v), 3) + 0.0:.3f}" for v in point) + ")"


def _facing(turn: np.ndarray, like: Angles | None = None) -> str:
    named = angles_of(turn, like)
    yaw, pitch, roll = (round(_wrapped(math.radians(round(a)))) for a in named)
    return f"pitch {pitch}, yaw {yaw}" + (f", roll {roll}" if roll else "")


def _left(state: RobotState) -> str:
    left, limit = state.extras.get("seconds_left"), state.extras.get("time_limit_s")
    if left is None or limit is None:
        return "the time left is not known"
    return f"{max(0.0, float(left)):.1f} of {float(limit):g} s left"


def state_line(state: RobotState, like: Angles | None = None, bare: bool = False) -> str:
    """The line every answer ends with: where the arm is, all of it measured, and how much time is
    left. The hand's turn goes by the name that is nearer to `like` (`angles_of`)."""
    arm = Arm.of(state, bare)
    if arm is None:
        return f"The arm's reading is not a number now; {_left(state)}."
    return (
        f"Tool point {_numbers(arm.at)}, {_facing(arm.turn, like)}, gripper "
        f"{'closed' if arm.closed else 'open'} at {arm.gap_mm:.0f} mm"
        f"{', on something thin' if arm.thin else ''}, {_left(state)}."
    )


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


# ── what the tools remember ──────────────────────────────────────────────────────────────────


Pose = tuple[np.ndarray, np.ndarray]
"""Where the tool point is, and how the hand is turned."""
Work = tuple[Angles | None, float, bool]
"""What a way is worked out by: the angles that the pilot gave last, how long a control step is, and
whether the arm goes by its joints."""


@dataclass(frozen=True)
class _Taken:
    """What the hand has closed on since the last look, or held in it."""

    grip: Pose | None
    """Where it closed on it, or None where it held it in that look."""
    gap_m: float | None = None
    """How far apart the pads were by then, metres, once the hand has opened again."""
    stands: Pose | None = None
    """Where the hand let go of it and it stands. None where nobody knows, as after a fall."""
    empty: bool = False
    """Whether the hand had closed on nothing there."""


@dataclass
class _Memory:
    """What they keep from one call to the next, of one arm and its pilot."""

    angles: Angles | None = None
    """Yaw, pitch and roll as the pilot gave them last, which is the name a turn then goes by."""
    shown: Any = None
    """The last look whose pictures the pilot was given (`transport.Seen`)."""
    whole: bool = False
    """Whether every camera answered in it."""
    close_up: Window | None = None
    """The part of a picture that came enlarged with it, if one did."""
    looks: tuple[Any, ...] = ()
    """The looks before that one since which nothing was touched, the newest first, without their
    colours: what stands somewhere in them still stands there."""
    number: int = 0
    """How many looks there have been."""
    older: tuple[tuple[int, Any], ...] = ()
    """The looks from before something was last touched, with their numbers, the newest first, whose
    points are not in `stood` yet."""
    stood: Any = None
    """What all looks before those have shown and no later one sees through (`space.Stood`). Most of
    it still stands there, though nobody knows of any of it for sure."""
    hands: tuple[tuple[int, Pose | None], ...] = ()
    """Each time that the hand has closed, and where, or opened, with the number of the look before:
    what it closed on is no longer where older looks have it."""
    touched: bool = False
    """Whether something was touched since the last look, or may have been."""
    grip: tuple[np.ndarray, np.ndarray] | None = None
    """Where the hand closed, the tool point and its turn, where that is all it has touched since
    the last look: all but what it closed on still stands where that look showed it."""
    grips: tuple[Any, ...] = ()
    """The grips that the pilot was told, with their numbers (`movements/named.py`)."""
    places: tuple[Any, ...] = ()
    """And the free places (`movements/placed.py`)."""
    overs: tuple[np.ndarray, ...] = ()
    """Where it was told to look at what is over a place before any was named there."""
    measured: tuple[Any, ...] = ()
    """The things that were measured, each as it stood then, the newest first."""
    closed: tuple[np.ndarray, np.ndarray, float] | None = None
    """Where the hand last closed, the tool point and its turn, and when: what it holds hangs from
    it as that stood there. None once it has opened."""
    taken: tuple[_Taken, ...] | None = None
    """What the hand has closed on since then, one after the other, where that and its opening again
    are all that was touched: each of these stands where it was let go of, and all else where the
    last look showed it. None where the arm met something: nobody knows what that has moved."""
    met: tuple[np.ndarray, bool, tuple[_Taken, ...] | None] | None = None
    """Where the tool point was as the arm met something, and `touched` and `taken` as they were
    before that. A hand that closes right there (`MET_M`) has met what it closes on, and nothing
    else has moved."""
    hopped: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
    """The same grip once `hop` has set over what the hand closed on there, and where the open hand
    was left round it: from there the next hop knows as much."""
    left: tuple[np.ndarray, np.ndarray] | None = None
    """Where a `take` that only weighed has left the hand, the tool point and its turn: closed on
    what stands there by itself. None once the hand has opened, or the arm met something."""
    left_by: int | None = None
    """And by which of the numbered grips, if by one."""
    swung: tuple[tuple[Any, ...], Any] | None = None
    """How what the hand holds was turned in it, as that was last worked out (`movements/tilts.py`),
    after the look, the closing and the measured thing that it goes by."""
    weight: tuple[float, float] | None = None
    """When what hangs from the hand was weighed, by the simulated time, and how many newtons that
    are. None from when the hand closes until the arm has come to rest with it, and for a hand that
    grips nothing unless something hung on it at the end of the last move (`_hung`)."""
    weighed: bool = False
    """Whether what the hand holds has shown a weight that an answer tells, since it closed. That
    stays so where `weight` is forgotten: with a move that ends on something."""
    kilos: tuple[np.ndarray, float] | None = None
    """Where the last heavy thing is that the arm has weighed, the tool point of a hand that had it,
    and how many kilograms it weighs."""
    missed: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    """Where the hand closed for a `take` that brought nothing up, or was to close and something
    stopped it before that: the tool point and its turn, but for places from near which one has
    brought something up since."""
    level: tuple[np.ndarray, Angles, np.ndarray] | None = None
    """How a hand that leans for what is heavy is to be turned where it lets go of that, which name
    that turn goes by, and how the hand leans now. `take` and `carry` lean it, `set_down` levels
    it."""
    bare: bool = False
    """Whether the hand has been shut on nothing, and neither opened nor closed since. Nothing gets
    in between its fingers then, so it holds nothing and has nothing to lose, whatever it reads. A
    push on the tips turns the wrist as something thin between them does (`wrist.py`), and so does a
    fast way through free air. In our practice flights 7 calls with such a hand ended on the way,
    with something "gone", 4 of them by what it had read since the call before."""
    asks: bool = False
    """Whether the wrist had yet to tell, as a call found the shut hand or a stop left it, if
    something thin is in there. That is so right after a loss. Where the first that it tells then is
    nothing, the hand is `bare` from that step on, and not only from the next call."""


_MEMORIES: WeakKeyDictionary[asyncio.Lock, _Memory] = WeakKeyDictionary()
"""By the arm's `move_lock`, which is its own and is handed on as it is by whatever a verb is given
in the arm's place."""


def _memory(ctx: VerbContext) -> _Memory:
    if ctx.dry_run:  # which hands out nothing that is not plain data, and moves nothing
        return _Memory()
    transport: Any = ctx.transport
    return _MEMORIES.setdefault(transport.move_lock, _Memory())


MET_M = 0.02
"""A hand that closes so near to where something has stopped it has met what it closes on."""


def _touched(ctx: VerbContext, grip: Pose | None = None, *, opened: bool = False) -> None:
    """What stands where is, or may be, no longer as the looks so far show it: the hand closed, at
    `grip`, or `opened`, or the arm met something on its way."""
    memory = _memory(ctx)
    met, memory.met = memory.met, None
    if met is not None and grip is not None and np.linalg.norm(grip[0] - met[0]) <= MET_M:
        _, memory.touched, memory.taken = met
    taken = memory.taken if memory.touched else ()
    if taken is not None and grip is not None:
        taken = (*taken, _Taken(grip))
    memory.taken = taken if opened or grip is not None else None
    memory.grip = None if memory.touched else grip
    before = ((memory.number - n, look) for n, look in enumerate(memory.looks, 1))
    memory.older = (*before, *memory.older)[:OLDER]
    if opened or grip is not None:
        memory.hands = (*memory.hands, (memory.number, grip))
    memory.looks, memory.touched, memory.hopped, memory.left = (), True, None, None


def _let_go(ctx: VerbContext, arm: Arm) -> None:
    """The hand opens, which is `arm` before it does: what it has closed on is where nobody knows,
    until somebody says that it stands (`_set_down`). But what a `take` only weighed there stands
    where it did."""
    memory = _memory(ctx)
    left = memory.left is not None and np.linalg.norm(arm.at - memory.left[0]) <= ARRIVED_M
    _touched(ctx, opened=True)
    if memory.taken is None:
        return
    *before, last = memory.taken or (_Taken(None),)
    if last.gap_m is None and (arm.holds or last.grip is not None):
        stands = last.grip if left else None
        opens = replace(last, gap_m=arm.gap_mm / 1000.0, empty=not arm.holds, stands=stands)
        memory.taken = (*before, opens)


def _as_shown(memory: _Memory) -> bool:
    """Whether all stands where the last look has it, if the hand has closed on some of it since as
    well: it only weighed that, and opened there."""
    taken = memory.taken if memory.touched else ()
    return taken is not None and all(one.stands and one.stands is one.grip for one in taken)


def _set_down(ctx: VerbContext, taken: tuple[_Taken, ...] | None, arm: Arm) -> None:
    """What the hand held stands where it let go of it, as `arm` was right before that, and nothing
    else was moved by it: so all else is known as it was before that, in `taken`."""
    if taken is not None:
        *before, last = taken or (_Taken(None),)
        stands = replace(last, gap_m=arm.gap_mm / 1000.0, stands=(arm.at, arm.turn))
        _memory(ctx).taken = (*before, stands)


def _line(ctx: VerbContext, state: RobotState) -> str:
    memory = _memory(ctx)
    return state_line(state, memory.angles, memory.bare)


# ── what ends a tool early ───────────────────────────────────────────────────────────────────


def _episode_running(state: RobotState) -> str | None:
    from roboglot_robolab.transport import EPISODE_OVER

    return EPISODE_OVER if state.extras.get("over") else None


ENDED = (
    "the episode is over: it ended during this call. Write one closing sentence and call no more "
    "tools"
)
"""What a tool says that was running when the episode ended. What every later call is told, that
nothing sent does anything, would read here as if the move had not been played."""


def conditions() -> dict[str, Precondition]:
    return {"episode_running": _episode_running}


class _Cut(Exception):
    """What a tool was doing ended before its end: why, for the pilot, and what its result carries
    for the executor."""

    def __init__(self, why: str, **data: Any) -> None:
        super().__init__(why)
        self.why = why
        self.data = data


class _No(_Cut):
    """The arm cannot go where it was asked to."""

    waypoint = 0
    """Which of the call's waypoints that is, from 0."""

    @property
    def wrong(self) -> str:
        """What is wrong, without the way round that the kinematics name beside it: they tried that
        from another place than the tool would, so what the pilot is told to do instead comes from
        `_way_round`."""
        return self.why.partition(": ")[0].removesuffix(", and no way round it was found")


UNREADABLE = (
    "the simulator's reading of the arm is not a number, so no move can be worked out: a short "
    "wait reads it again"
)


async def _read(ctx: VerbContext) -> Arm:
    """The arm as a call finds it, or as a stop has left it, which is where it shows that the hand
    is shut on nothing. Fingers that something has forced apart since do not count as shut."""
    memory = _memory(ctx)
    arm = Arm.of(await ctx.transport.get_state(), memory.bare)
    if arm is None:
        raise _Cut(UNREADABLE)
    if arm.bare:
        memory.bare = arm.closed and arm.gap_mm < NOTHING_MM + SLIPPED_MM
    else:
        memory.bare = arm.closed and not arm.holds and not arm.asks
    memory.asks = arm.asks
    return replace(arm, bare=memory.bare)


def is_bare(ctx: VerbContext, arm: Arm) -> None:
    """What the hand held is gone, and where its fingers have run shut by then they are shut on
    nothing, whatever the wrist reads after that. In practice flights the next `take` was refused
    then 13 times, since the hand was `closed on something`."""
    _memory(ctx).bare = arm.closed and arm.gap_mm < NOTHING_MM + SLIPPED_MM


def _go_on(ctx: VerbContext) -> None:
    """Nothing, or `_Cut` once a stop or the end of the run's time says that the verb ends here."""
    if (why := ctx.interrupted()) is not None:
        ended = {"ended_by": STOP_ENDED} if why == STOPPED else {}
        raise _Cut(f"{why}, so nothing more was sent", interrupted=why, **ended)


async def _sent(ctx: VerbContext, intent: Intent) -> RobotState:
    """Send one segment, and what the simulator said once it had played."""
    _go_on(ctx)
    began = ctx.transport.now()
    ack = await ctx.transport.send_intent(intent)
    state = await ctx.transport.get_state()
    if (over := _episode_running(state)) is not None:
        # a segment that the end cut short is refused, though some of it was played
        raise _Cut(ENDED if state.t > began else over)
    if not ack.accepted:
        _go_on(ctx)  # a stop cuts one short that goes out step by step
        raise _Cut(ack.reason or "the move was refused, and no reason came with it")
    return state


async def _played(ctx: VerbContext, intent: Intent) -> Arm:
    """Send one segment and read the arm after it."""
    memory = _memory(ctx)
    arm = Arm.of(await _sent(ctx, intent), memory.bare)
    if arm is None:
        raise _Cut(UNREADABLE)
    if memory.asks and not arm.asks:
        memory.asks, memory.bare = False, arm.closed and not arm.holds
        arm = replace(arm, bare=memory.bare)
    return arm


async def _failed(ctx: VerbContext, said: str, **data: Any) -> VerbResult:
    """A failure that ends with the state line, or that says only that the episode is over once it
    is: a pilot who is to stop needs no numbers."""
    state = await ctx.transport.get_state()
    if (over := _episode_running(state)) is not None:
        return VerbResult.fail(over)
    return VerbResult.fail(f"{said} {_line(ctx, state)}", **data)


# ── moving ───────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Goal:
    """One waypoint with every number filled in, whether the arm stands still before the leg to it
    and at its end, and whether the hand holds something on the way."""

    at: np.ndarray
    turn: np.ndarray
    angles: Angles
    speed: float
    grip: str | None = None
    from_rest: bool = True
    to_rest: bool = True
    holds: bool = False

    @property
    def near(self) -> tuple[float, float]:
        """How near is there, metres and radians: to stop at it, or to pass it."""
        return (ARRIVED_M, ARRIVED_RAD) if self.to_rest else (PASSED_M, PASSED_RAD)


def _goals(
    arm: Arm, asked: Sequence[MoveToolParams], like: Angles | None, turn: np.ndarray | None = None
) -> list[_Goal]:
    """What was asked for, each number left out taken from the waypoint before, and for the first
    from what the arm `keeps`, or from `turn`, whose angles go by the name the pilot gave them
    (`like`). After a waypoint where it closes, the hand counts as one that holds something: what it
    has then is not known before it is there."""
    goals: list[_Goal] = []
    at, told = arm.keeps(like)
    turn, holds = told if turn is None else turn, arm.holds
    angles, rests = angles_of(turn, like), True
    for i, point in enumerate(asked):
        given = (point.x, point.y, point.z)
        at = np.array([a if g is None else g for g, a in zip(given, at, strict=True)])
        wanted = (point.yaw, point.pitch, point.roll)
        if any(angle is not None for angle in wanted):
            yaw, pitch, roll = (a if g is None else g for g, a in zip(wanted, angles, strict=True))
            angles, turn = (yaw, pitch, roll), rotation_of(yaw, pitch, roll)
        grip = getattr(point, "grip", None)
        stops = grip is not None or i == len(asked) - 1
        speed = point.speed or (HOLDING_M_S if holds else SPEED_M_S)
        goals.append(_Goal(at, turn, angles, speed, grip, rests, stops, holds))
        rests, holds = stops, holds if grip is None else grip == "close"
    return goals


def _segments(
    strides: float, most: int, *, from_rest: bool, to_rest: bool
) -> Iterator[tuple[float, int]]:
    """A leg that is `strides` full strides long, as segments of at most `most` control steps, in
    equal strides each: the share of the leg covered at a segment's end, and its steps."""
    ends = sum(RAMP) * (from_rest + to_rest)
    if strides <= ends:  # too short for full speed, so all of it goes at what a ramp goes at
        slow = sum(RAMP) / len(RAMP)
        parts = [(strides, max(1, math.ceil(strides / slow - 1e-9)))]
    else:
        middle = strides - ends
        parts = [(share, 1) for share in RAMP] if from_rest else []
        parts.append((middle, math.ceil(middle - 1e-9)))
        parts += [(share, 1) for share in reversed(RAMP)] if to_rest else []
    covered = 0.0
    for length, steps in parts:
        for done in range(0, steps, most):
            some = min(most, steps - done)
            covered += length * some / steps
            yield min(1.0, covered / strides), some


@dataclass(frozen=True)
class _Leg:
    """The way to a goal, cut into segments. It is straight, but for the one way home that is not
    (`_by_joints`)."""

    from_at: np.ndarray
    from_turn: np.ndarray
    goal: _Goal
    closure: float
    """How far closed the fingers are that it is laid out for: the pads move along them as they
    close, and it is the mount that goes where the joints take it."""
    metres: float
    radians: float
    parts: tuple[tuple[float, int], ...]
    """For each segment how much of the way is behind the arm at its end, and its control steps."""
    stride: tuple[float, float]
    """What one full step covers, metres and radians."""
    joints: np.ndarray | None = None
    """In the `joint` action space the seven joints at every step, `(n, 7)`, which go with the
    segments. One segment does not show where the line goes on to: of the 497 lines `_leg` was
    tried on, 330 got to their end solved segment by segment, and 439 solved whole."""
    speeds: np.ndarray | None = None
    """How fast each of them turns there, radians a second (`_led`)."""
    q: Any = None
    """The joints at its end, by reckoning, where any are known: the next leg begins there."""
    curve: tuple[np.ndarray, np.ndarray] | None = None
    """Where the way is no straight line, the tool point, `(n, 3)`, and the hand's turn, `(n, 4)`,
    at every step."""
    long_way: bool = False
    """Whether the hand turns the longer way round, `radians` of it."""
    beside: float = 0.0
    """How much farther out than asked it ends, or nearer to the base below 0 (`_beside`)."""

    def where(self, upto: float) -> tuple[np.ndarray, np.ndarray]:
        if self.curve is not None:
            points, turns = self.curve
            step = round(upto * len(points)) - 1
            return points[step], turns[step]
        at = self.from_at + upto * (self.goal.at - self.from_at)
        if self.long_way:
            short = _turn(self.from_turn, slerp(self.from_turn, self.goal.turn, 0.5))
            return at, multiply(turned(-short, upto * self.radians), self.from_turn)
        return at, slerp(self.from_turn, self.goal.turn, upto)

    def mount(self, upto: float) -> np.ndarray:
        """The mount's pose there."""
        return base_for_point(*self.where(upto), pad_forward(self.closure))

    def rows(self) -> np.ndarray:
        """The mount's pose at every control step, as the transport will lay them out."""
        rows = [np.empty((0, 7))]
        last = base_for_point(self.from_at, self.from_turn, pad_forward(self.closure))
        for upto, steps in self.parts:
            rows.append(segment(last, self.mount(upto), steps))
            last = rows[-1][-1]
        return np.concatenate(rows)

    def sends(self, lead_s: float) -> np.ndarray | None:
        """What the drives are sent for each of the steps, as the transport works it out."""
        if self.joints is None or self.speeds is None:
            return self.joints
        return np.clip(self.joints + lead_s * self.speeds, *kinematics.LIMITS_RAD.T)


def _laid_out(
    at: np.ndarray,
    turn: np.ndarray,
    goal: _Goal,
    closure: float,
    step: float,
    *,
    times: float = 1.0,
    long_way: bool = False,
) -> _Leg:
    """The leg from a point and a turn to a goal, `times` as long as its speed asks for."""
    metres, radians = float(np.linalg.norm(goal.at - at)), angle_between(goal.turn, turn)
    radians = math.tau - radians if long_way else radians
    strides = times * max(metres / (goal.speed * step), radians / (TURN_RAD_S * step))
    if strides <= 1e-3:
        return _Leg(at, turn, goal, closure, metres, radians, (), (0.0, 0.0))
    stride = (metres / strides, radians / strides)
    bounds = zip(stride, (SEGMENT_M, SEGMENT_RAD), strict=True)
    most = min(
        [1 if goal.holds else SEGMENT_STEPS]  # what is held is looked after at every step
        + [max(1, math.floor(longest / one)) for one, longest in bounds if one > 1e-6]
    )
    parts = tuple(_segments(strides, most, from_rest=goal.from_rest, to_rest=goal.to_rest))
    return _Leg(at, turn, goal, closure, metres, radians, parts, stride, long_way=long_way)


def _leg(
    at: np.ndarray, turn: np.ndarray, q: Any, goal: _Goal, closure: float, step: float, joint: bool
) -> _Leg:
    """The leg with what the arm's joints make of it, or `_No` where they cannot follow, the
    shorter way round and for half a turn the other way too. It ends `_beside` its goal where the
    arm has no hold there."""
    refused: _No | None = None
    half = math.pi - angle_between(goal.turn, turn) <= HALF_TURN_RAD
    for long_way in (False, True) if half else (False,):
        lay = partial(_laid_out, at, turn, closure=closure, step=step, long_way=long_way)
        try:
            leg = _followed(partial(lay, goal), q, step, joint)
        except _No as no:
            refused = refused or no
            continue
        if by := _beside(leg):
            other = replace(goal, at=goal.at + by * _outward(goal.at))
            with contextlib.suppress(_No):
                leg = replace(_followed(partial(lay, other), q, step, joint), beside=by)
        return leg
    assert refused is not None
    raise refused


def _followed(lay: Callable[..., _Leg], q: Any, step: float, joint: bool) -> _Leg:
    """What `lay` lays out, with the joints. `q` is where they are as it begins; where nobody
    knows, nothing is refused.

    In `joint` they are `kinematics.follow`'s, and a line that lacks nothing but time gets it. In
    `abs_ik` they are the simulator's own solver's to choose, so the line is taken through that
    solver by reckoning (`_reckoned`)."""
    leg = lay()
    if q is None:
        return leg
    if not joint:
        return _reckoned(leg, np.array(q), step)
    if not leg.parts:
        return replace(leg, q=q)
    times, why = 1.0, ""
    for _ in range(1 + STRETCHES):
        way = kinematics.follow(leg.rows(), q)
        if not isinstance(way, kinematics.Unreachable):
            return replace(leg, joints=way, q=way[-1])
        why = way.why
        if way.slower is None:
            break
        times *= way.slower
        leg = lay(times=times)
    raise _No(why)


ASIDE_M, LIMP_RAD, BESIDE_M = 0.01, 0.025, 0.014
"""From how far to the side on a hand may run on where it is to come to rest, how near to 0 joint 2
is there, and how far beside that at the most the hand comes to rest instead."""


def _beside(leg: _Leg) -> float:
    """How much farther out a leg is to end, or nearer to the base below 0, for the arm to have hold
    there, where the hand comes to rest from the side. 0 where it has, and where it has none so
    near.

    With joint 2 at 0 RoboLab's arm has none to the side (`sideways.py`). In our practice flights
    and on RoboLab's own simulator such hands ran on for up to 20 cm, and the answer was that they
    were not where they were to be. On our practice engine 23 of 90 such moves came to rest, and all
    90 once they ended beside that. An arm that goes by that law alone came to rest in 418 of 420
    with joint 2 off 0 by 0.022, and in all with 0.024."""
    if leg.joints is None or not leg.goal.to_rest:
        return 0.0
    end, (at, turn), goes = leg.joints[-1], (leg.goal.at, leg.goal.turn), leg.goal.at - leg.from_at
    out, ahead = _outward(at), pad_forward(leg.closure)
    if abs(float(end[1])) >= LIMP_RAD or abs(float(np.cross(out, goes)[2])) < ASIDE_M:
        return 0.0
    for way in (math.copysign(0.001, float(end[1])), -math.copysign(0.001, float(end[1]))):
        for by in way * np.arange(1, round(1000 * BESIDE_M) + 1):
            held = kinematics.inverse(base_for_point(at + by * out, turn, ahead), end)
            if isinstance(held, kinematics.Unreachable):
                break
            if abs(float(held.q[1])) >= LIMP_RAD:
                return float(by)
    return 0.0


def _rests_beside(by: float) -> str:
    """What an answer says of a hand that came to rest so much beside where it was told."""
    way = "farther out" if by > 0 else "nearer to the base"
    return f"it rests {1000 * abs(by):.0f} mm {way}: right there the arm has no hold to the side"


def _outward(at: np.ndarray) -> np.ndarray:
    """The level way from the base out to a point, one metre of it."""
    return np.array([at[0], at[1], 0.0]) / max(math.hypot(at[0], at[1]), 1e-6)


def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """What takes the rotation `a` to `b`, the short way: its axis, as long as its angle."""
    turn = multiply(b, conjugate(a))
    turn = turn if turn[0] >= 0 else -turn
    half = float(np.linalg.norm(turn[1:]))
    about = 2.0 * math.atan2(half, float(turn[0])) / half if half > 1e-12 else 2.0
    return np.asarray(about * turn[1:])


def _solved(q: np.ndarray, pose: np.ndarray, step: float) -> np.ndarray:
    """The joints one control step on, as RoboLab's own solver takes them to a pose in `abs_ik`:
    damped least squares, worked out again from where the joints are while they move, and drives
    that trail it by their lag. It knows of no limit, so a joint that meets one stays there and the
    hand ends up somewhere else."""
    low, high = kinematics.LIMITS_RAD.T
    for _ in range(SOLVER_ROUNDS):
        here, columns = kinematics.forward(q), kinematics.jacobian(q)
        missing = np.concatenate((pose[:3] - here[:3], _turn(here[3:], pose[3:])))
        damped = columns @ columns.T + SOLVER_DAMPING**2 * np.eye(6)
        speed = columns.T @ np.linalg.solve(damped, missing) / kinematics.LAG_S
        most = kinematics.SPEED_RAD_S
        q = np.clip(q + np.clip(speed, -most, most) * step / SOLVER_ROUNDS, low, high)
    return q


def _reckoned(leg: _Leg, q: np.ndarray, step: float) -> _Leg:
    """In `abs_ik`, the leg with the joints that solver would end it at, or `_No` where it would
    end short. It is all reckoning: Gate 0 holds it to the simulator."""
    goal, ahead = leg.goal, pad_forward(leg.closure)
    end = base_for_point(goal.at, goal.turn, ahead)
    for row in leg.rows():
        q = _solved(q, row, step)
    for _ in range(round(SETTLE_S / step)):
        here = kinematics.forward(q)
        at, turn = point_ahead(here, ahead), here[3:]
        near = np.linalg.norm(at - goal.at) <= goal.near[0]
        if near and angle_between(turn, goal.turn) <= goal.near[1]:
            return replace(leg, q=q)
        q = _solved(q, end, step)
    held = kinematics.inverse(end, q)
    if isinstance(held, kinematics.Unreachable):
        raise _No(held.why)
    limits = "".join(f", joint {n} at its limit" for n in _at_limits(q))
    raise _No(f"the way it is folded now the arm would end {_apart(at, turn, goal)}{limits}")


def _led(legs: Sequence[_Leg], q: Any, step: float) -> list[_Leg]:
    """These legs with how fast each joint turns at every step: what the way into a row and the way
    out of it come to in the middle. The transport sends the joint ahead of the row by what it
    trails at that speed. It is 0 where the arm is to rest, since a joint that is sent ahead there
    runs past the end. `q` is where the joints are before the first of them.

    Reckoned over 40 turns on the spot and 40 straight moves at 0.5 m/s, the tool point was at worst
    2.3 mm off its line (median) with these, 4.9 with the way out alone, and 8.2 with neither."""
    led = list(legs)
    onward: np.ndarray | None = None
    for i in reversed(range(len(legs))):
        leg = legs[i]
        onward = None if leg.goal.to_rest else onward
        if leg.joints is None:
            continue
        before = q if i == 0 else legs[i - 1].q
        rows = np.vstack((before, leg.joints, leg.joints[-1] if onward is None else onward))
        speeds = (rows[2:] - rows[:-2]) / (2 * step)
        if onward is None:
            speeds[-1] = 0.0
        led[i], onward = replace(leg, speeds=speeds), leg.joints[0]
    return led


def _laid(
    start: tuple[np.ndarray, np.ndarray, Any],
    goals: Sequence[_Goal],
    closure: float,
    step: float,
    joint: bool,
) -> list[_Leg]:
    """The legs to these goals, one after the other from the tool point, turn and joints they start
    at, or `_No` with the first of the goals that the arm cannot go to."""
    legs: list[_Leg] = []
    at, turn, q = start
    for goal in goals:
        try:
            legs.append(_leg(at, turn, q, goal, closure, step, joint))
        except _No as no:
            no.waypoint = len(legs)
            raise
        at, turn, q = legs[-1].goal.at, goal.turn, legs[-1].q
    return _led(legs, start[2], step)


def _planned(
    arm: Arm, asked: Sequence[MoveToolParams], like: Angles | None, step: float, joint: bool
) -> tuple[list[_Goal], list[_Leg]]:
    """A goal and a leg for each waypoint, worked out before any of it is sent, or `_No` with the
    first the arm cannot go to. Where the hand is off the turn the pilot asked for and the arm
    cannot take it back there, a call that leaves the turn out keeps the one it has."""
    told = arm.keeps(like)[1]
    turns = [told, arm.turn] if angle_between(told, arm.turn) > ARRIVED_RAD else [told]
    refused: _No | None = None
    for keeps in turns:
        goals = _goals(arm, asked, like, keeps)
        try:
            legs = _laid(arm.leaves(), goals, arm.closure, step, joint)
            return [leg.goal for leg in legs], legs
        except _No as no:
            refused = refused or no
    assert refused is not None
    raise refused


# ── the way home, and other ways round ───────────────────────────────────────────────────────


def _hand(closure: float) -> np.ndarray:
    """The hand's own corners in the frame of its mount: both fingertips, its widest places, and
    the mount."""
    ahead = pad_forward(closure)
    tips, wide, behind = (cm / 100 for cm in (TIPS_ACROSS_CM, HAND_ACROSS_CM, HAND_BEHIND_CM))
    corners = [(ahead + TIP_M, side * tips / 2, 0.0) for side in (-1, 1)]
    corners += [(ahead - behind, side * wide / 2, 0.0) for side in (-1, 1)]
    return np.array([*corners, (0.0, 0.0, 0.0)])


def _by_joints(arm: Arm, goal: _Goal, step: float) -> _Leg:
    """The way to the start pose that is always there: every joint turns towards the angle it
    started at, which keeps all of them inside their limits, and the tool point goes on a curve.
    No corner of the hand goes lower on it than it stands now, or than `CLEAR_M`: whatever would
    take one lower is taken out of each step.

    Tried on 171 poses that chains of random leaning moves ended at: it got home from each. One in
    ten of them had no straight line home."""
    at, turn, q = arm.leaves()
    ahead = pad_forward(arm.closure)
    home = kinematics.inverse(base_for_point(goal.at, goal.turn, ahead), kinematics.START_RAD)
    if isinstance(home, kinematics.Unreachable):  # it cannot be: it is where the arm began
        raise _No(home.why)
    low, high = kinematics.LIMITS_RAD.T
    fastest = kinematics.SPEED_RAD_S * step
    q, hand, floor = np.clip(q, low, high), _hand(arm.closure), CLEAR_M
    rows: list[np.ndarray] = []
    poses = [kinematics.forward(q)]
    while np.abs(home.q - q).max() > 1e-4 and len(rows) < UNFOLD_STEPS:
        frame, columns = matrix(poses[-1][3:]), kinematics.jacobian(q)
        corners = hand @ frame.T
        heights = poses[-1][2] + corners[:, 2]
        floor = min(floor, float(heights.min()))
        stride = home.q - q
        moves = columns @ stride
        point = moves[:3] + np.cross(moves[3:], ahead * frame[:, 0])
        stride = stride / max(
            1.0,
            float(np.max(np.abs(stride) / (UNFOLD_SHARE * fastest))),
            float(np.linalg.norm(point)) / (goal.speed * step),
            float(np.linalg.norm(moves[3:])) / (TURN_RAD_S * step),
        )
        least, most = np.maximum(low - q, -fastest), np.minimum(high - q, fastest)
        for i in [*np.argsort(heights)] * UNFOLD_ROUNDS:
            rises = columns[2] + columns[3] * corners[i, 1] - columns[4] * corners[i, 0]
            under = floor - (heights[i] + rises @ stride)
            if under > 0:  # held up by the joints that are not at an end of what they can
                rises = rises * np.where(rises > 0, stride < most, stride > least)
                stride = stride + rises * under / max(float(rises @ rises), 1e-9)
                stride = np.clip(stride, least, most)
        q = q + stride
        rows.append(q)
        poses.append(kinematics.forward(q))
    points = np.array([point_ahead(pose, ahead) for pose in poses])
    turns = np.array([pose[3:] for pose in poses])
    stride_m = float(np.linalg.norm(np.diff(points, axis=0), axis=1).max())
    stride_rad = max(angle_between(a, b) for a, b in pairwise(turns))
    leg = _Leg(
        at,
        turn,
        goal,
        arm.closure,
        float(np.linalg.norm(goal.at - at)),
        angle_between(goal.turn, turn),
        tuple(((n + 1) / len(rows), 1) for n in range(len(rows))),
        (stride_m, stride_rad),
        joints=np.array(rows),
        q=rows[-1],
        curve=(points[1:], turns[1:]),
    )
    return _led([leg], arm.leaves()[2], step)[0]


def _worked_out(
    arm: Arm, asked: Sequence[MoveToolParams], like: Angles | None, step: float, joint: bool
) -> tuple[list[_Goal], list[_Leg], str]:
    """`_planned`, and beside it how the arm goes where that is not straight. To the start pose
    alone the arm gets from everywhere: a pilot always has one move out of a corner."""
    try:
        return *_planned(arm, asked, like, step, joint), ""
    except _No:
        goal, *others = _goals(arm, asked, like)
        far, askew = np.linalg.norm(goal.at - START_AT), angle_between(goal.turn, DOWN)
        if others or far > NEAR_START_M or askew > ARRIVED_RAD:
            raise
    leg = _by_joints(arm, goal, step)
    if not joint:
        try:
            leg = replace(_reckoned(leg, np.array(arm.q), step), joints=None, speeds=None)
        except _No:  # as it was asked for, wherever that solver ends
            return [goal], [_laid_out(*arm.leaves()[:2], goal, arm.closure, step)], ""
    return [goal], [leg], ", by its joints and on a curve, since no straight line leads there"


def _half_turned(goal: _Goal) -> dict[str, float]:
    """What asks for the same grip with the two pads changed over."""
    yaw, pitch, roll = goal.angles
    if abs(pitch - 90.0) < math.degrees(_UPRIGHT_RAD):
        return {"yaw": round(_wrapped(math.radians(yaw + 180.0)), 1)}
    return {"roll": round(_wrapped(math.radians(roll + 180.0)), 1)}


def _other_turns(goal: _Goal, *, held: bool, loaded: bool) -> Iterator[dict[str, float]]:
    """Turns of the hand near the one asked for, the nearer first, as the parameters that ask for
    them: nearer to straight down, and where no posture holds the pose, which is mostly for being
    too far out, leaning outward too. The same half a turn round is another grip on nothing, and
    for a hand that is `loaded` another way round for what it holds."""
    lean = 90.0 - goal.angles[1]
    for by in OTHER_TURNS if abs(lean) >= 1.0 else ():
        there = {"pitch": 90.0 if by >= abs(lean) else round(90.0 - lean + math.copysign(by, lean))}
        yield there
        if not loaded:
            yield {**there, **_half_turned(goal)}
        if by >= abs(lean):
            break
    away = goal.at[:2] / max(float(np.linalg.norm(goal.at[:2])), 1e-6)
    for by in () if held else OTHER_TURNS:
        tilted = multiply(turned((away[1], -away[0], 0.0), math.radians(by)), goal.turn)
        named = zip(("yaw", "pitch", "roll"), angles_of(tilted, goal.angles), strict=True)
        yield {name: round(angle) for name, angle in named}


def _other_places(goal: _Goal) -> Iterator[dict[str, float]]:
    """Places near the one asked for, the nearer first: towards the base, up, and outward. Down is
    where the table is, which nothing here knows of."""
    x, y, z = (float(v) for v in goal.at)
    away = goal.at[:2] / max(float(np.linalg.norm(goal.at[:2])), 1e-6)
    for by in OTHER_PLACES_M:
        yield {"x": round(x - by * away[0], 2) + 0.0, "y": round(y - by * away[1], 2) + 0.0}
        yield {"z": round(z + by, 2)}
        yield {"x": round(x + by * away[0], 2) + 0.0, "y": round(y + by * away[1], 2) + 0.0}


def _way_round(
    arm: Arm,
    asked: Sequence[MoveToolParams],
    waypoint: int,
    like: Angles | None,
    step: float,
    joint: bool,
    home: Callable[[], tuple[str, str]],
) -> str:
    """What to ask for instead of a call that was refused at `waypoint`. Every one of these has
    been through `_planned`, which laid out the call that was refused, so the arm can go each of
    them. `home` tells of the start pose what `over.way_home` does."""
    ahead, path = pad_forward(arm.closure), len(asked) > 1

    def holds(goal: _Goal) -> bool:
        pose = base_for_point(goal.at, goal.turn, ahead)
        return isinstance(kinematics.inverse(pose, arm.q), kinematics.Solved)

    def goes(call: Sequence[MoveToolParams], arm: Arm = arm) -> bool:
        if not all(holds(goal) for goal in _goals(arm, call, like)):
            return False  # which is known in a tenth of the time
        try:
            _planned(arm, call, like, step, joint)
        except _No:
            return False
        return True

    goals = _goals(arm, asked, like)
    goal, first, last = goals[waypoint], waypoint, waypoint
    while first > 0 and angle_between(goals[first - 1].turn, goal.turn) < 1e-6:
        first -= 1
    while last < len(goals) - 1 and angle_between(goals[last + 1].turn, goal.turn) < 1e-6:
        last += 1
    now = dict(zip(("yaw", "pitch", "roll", "x", "y", "z"), (*goal.angles, *goal.at), strict=True))

    def tried(changes: dict[str, float], where: Sequence[int]) -> str | None:
        """The call with this changed at these waypoints, in words, if it goes."""
        call = [p.model_copy(update=changes) if n in where else p for n, p in enumerate(asked)]
        if not goes(call):
            return None
        numbers = " and ".join(str(n + 1) for n in where)
        at = f" at waypoint{'s' if len(where) > 1 else ''} {numbers}" if path else ""
        return f"with {_named(changes)}{at}"

    def turned_so(turn: dict[str, float]) -> str | None:
        """Said where the turn is first asked for, and again wherever a later waypoint with the
        same turn names one of these angles itself."""
        changes = {name: v for name, v in turn.items() if abs(v - now[name]) >= 0.5}
        given = [any(getattr(point, name) is not None for name in changes) for point in asked]
        return tried(changes, [n for n in range(first, last + 1) if n == first or given[n]])

    def placed(place: dict[str, float]) -> str | None:
        changes = {name: v for name, v in place.items() if abs(v - now[name]) >= 0.005}
        return tried(changes, [waypoint])

    # the hand turns at the first of them, with what it holds by then
    half, loaded = turned_so(_half_turned(goal)), goals[first].holds
    if half is not None and not loaded:
        return f"{_capital(half)} it goes, and that is the same grip."
    held = holds(goal)
    turns = _other_turns(goal, held=held, loaded=loaded)
    ways = [next(filter(None, map(turned_so, turns)), None)]
    if held and home()[0]:
        ways.append(_after_start(arm, asked, goals[0], goes, like, step, joint))
    if not held or not any(ways):
        ways.append(next(filter(None, map(placed, _other_places(goal))), None))
    if half is not None:
        ways.append(f"{half}, but then what the hand holds is the other way round")
    if any(ways):
        return f"It goes {', or '.join(filter(None, ways))}."
    if waypoint < len(asked) - 1:
        rest = _way_round(arm, asked[: waypoint + 1], waypoint, like, step, joint, home)
        return f"Without what comes after waypoint {waypoint + 1}: {rest}"
    if waypoint > 0 and goes(asked[:waypoint]):
        return f"Without waypoint {waypoint + 1} it goes."
    return f"Nothing near it goes either. {home()[1]}"


def _after_start(
    arm: Arm,
    asked: Sequence[MoveToolParams],
    goal: _Goal,
    goes: Callable[[Sequence[MoveToolParams], Arm], bool],
    like: Angles | None,
    step: float,
    joint: bool,
) -> str | None:
    """How to ask for the same by way of the start pose, if that goes. `goal` is the first of its
    waypoints, whose numbers are all spelled out: from there, what a call leaves out is another."""
    [start], [leg], _ = _worked_out(arm, [MoveToolParams(**START)], like, step, joint)
    if leg.q is None:  # nobody knows how the arm would be folded there
        return None
    back = replace(
        arm,
        at=start.at,
        turn=start.turn,
        sent_at=start.at,
        sent_turn=start.turn,
        q=leg.q,
        q_sent=leg.q if joint else None,
    )
    places = zip(("x", "y", "z"), goal.at, strict=True)
    turns = zip(("yaw", "pitch", "roll"), goal.angles, strict=True)
    whole = {name: round(float(v), 3) for name, v in places}
    whole |= {name: round(v, 1) for name, v in turns}
    if not goes([asked[0].model_copy(update=whole), *asked[1:]], back):
        return None
    left_out = any(getattr(asked[0], name) is None for name in whole)
    again = "this again" + (f" with {_named(whole)}" if left_out else "")
    return f"from the start pose: go to {_named(START)}, then ask for {again}"


# ── looking before it goes ───────────────────────────────────────────────────────────────────


class _InTheWay(_Cut):
    """By the looks so far something stands in the way, and in the one other way that is tried."""

    def __init__(self, no: str, waypoint: int | None = None, call: str = "") -> None:
        from roboglot_robolab.movements.over import ANYWAY

        which = "" if waypoint is None else f". Waypoint {waypoint + 1}"
        super().__init__(f"Not moved{which}: {no}.{f' {call} goes.' if call else ''} {ANYWAY}")
        self.no, self.call = no, call


def _looks(ctx: VerbContext, arm: Arm, joint: bool) -> Any:
    """What the looks so far say of what stands where (`over.Free`), or None."""
    from roboglot_robolab.movements.body import Body
    from roboglot_robolab.movements.over import Free

    return Free.of(Body(ctx, arm, arm, joint))


def _home(ctx: VerbContext, arm: Arm, joint: bool) -> tuple[str, str]:
    """How the hand gets to the start pose by the looks so far (`over.way_home`)."""
    from roboglot_robolab.movements.body import Body
    from roboglot_robolab.movements.over import way_home

    return way_home(Body(ctx, arm, arm, joint), _looks(ctx, arm, joint))


@dataclass(frozen=True)
class _Way:
    """How a call goes to where it was told."""

    goals: list[_Goal]
    legs: list[_Leg]
    how: str = ""
    """How that is not the straight way, in the words of the answer."""
    shown: str = ""
    """What the looks show in its way, where it goes all the same."""


def _freely(
    free: Any,
    arm: Arm,
    asked: Sequence[MoveToolParams],
    way: _Way,
    work: Work,
    *,
    path: bool = False,
    anyway: bool = False,
    instead: int = 0,
) -> _Way:
    """The way on which by the looks so far (`over.Free`, None where they tell nothing) nothing
    stands: the one laid out, or for a single move of an empty hand the one fixed way over what
    stands in that. `_InTheWay` where neither is free, with a call that goes if one is found in so
    many rounds. A path goes as it was told or not at all, and only counts up to where it grips:
    after that nobody knows what the hand has. So it is for the start pose too, and for the curve
    that leads there: 8 such moves in practice flights went although the looks showed something in
    their way, 4 of them ran into that, and one took a container along on the arm."""
    like, step, joint = work
    if free is None:
        return way
    till = next((n for n, goal in enumerate(way.goals) if goal.grip), len(way.goals) - 1)
    poses, of = _stretches(way.legs[: till + 1])
    other: _Way | None = None

    def lay(goes: Sequence[Pose]) -> list[tuple[int, Any]] | None:
        nonlocal other
        try:
            goals, legs = _planned(arm, _through(goes, asked[0]), like, step, joint)
        except _No:
            return None
        other = _Way(goals, legs)
        return _joints(legs, range(len(legs)))

    alone = not (path or anyway or way.how)
    found = free.finds(poses, _joints(way.legs[: till + 1], of), lay if alone else None)
    if found.way is not None and other is not None:
        met = found.met
        assert met is not None
        by = max(float(at[2]) for at, _ in found.way)
        over = f"over what stands at ({met.at[0]:z.2f}, {met.at[1]:z.2f}), z {met.top:.2f}"
        return replace(other, how=f", not straight: {over}, by z {by:.2f}")
    if not found.no and (found.older is None or not instead):
        return way
    if anyway:
        return replace(way, shown=found.no)
    if not found.no:  # by what may not stand there any more it is told a way that goes, or none
        older = found.older
        if call := _another(free.more, arm, asked, poses, of, older, work, instead):
            raise _InTheWay(f"by an earlier look {older.no}", of[older.leg] if path else None, call)
        return way
    call = _another(free, arm, asked, poses, of, found, work, instead) if instead else ""
    raise _InTheWay(found.no, of[found.leg] if path else None, call)


def _stretches(legs: Sequence[_Leg]) -> tuple[list[Pose], list[int]]:
    """The poses that these legs lead through, straight from each to the next, and which of the legs
    each stretch between two is of. Half a turn has two ways round, so there it takes more poses,
    and a curve has one for each step."""
    poses, of = [(legs[0].from_at, legs[0].from_turn)], list[int]()
    for n, leg in enumerate(legs):
        many = len(leg.curve[0]) if leg.curve is not None else 4 if leg.long_way else 1
        poses += [leg.where((part + 1) / many) for part in range(many)]
        of += [n] * many
    return poses, of


def _joints(legs: Sequence[_Leg], of: Sequence[int]) -> list[tuple[int, Any]]:
    """The joints at every `ARM_STEPS`th step of these legs, where they are known, each with the
    stretch that it is on."""
    return [
        (list(of).index(n), leg.joints[i])
        for n, leg in enumerate(legs)
        if leg.joints is not None
        for i in sorted({*range(0, len(leg.joints), ARM_STEPS), len(leg.joints) - 1})
    ]


def _through(poses: Sequence[Pose], asked: MoveToolParams) -> list[MoveToolParams]:
    """What asks for a way by these poses, the first of which is where the hand is, to where one
    move was asked to go. The hand is turned from the first of them on that is turned otherwise."""
    begins, turns = poses[0][1], {n: getattr(asked, n) for n in ("yaw", "pitch", "roll")}
    out = []
    for at, turn in poses[1:]:
        place = dict(zip("xyz", map(float, at), strict=True))
        turned_ = {} if turn is begins else turns
        out.append(MoveToolParams.model_validate({**place, **turned_, "speed": asked.speed}))
    return out


def _another(
    free: Any,
    arm: Arm,
    asked: Sequence[MoveToolParams],
    poses: Sequence[Pose],
    of: Sequence[int],
    found: Any,
    work: Work,
    rounds: int,
) -> str:
    """A call ready to send that goes where this one does not, or nothing. What it names has been
    through all that refused this one."""
    from roboglot_robolab.movements.body import call

    others = _others(free, asked, poses, of, found, _goals(arm, asked, work[0]))
    for new in islice(others, OTHER_TRIES):
        path = len(new) > 1 or isinstance(new[0], Waypoint)
        try:
            goals, legs, how = _worked_out(arm, new, *work)
            way = _Way(goals, legs, how)
            _freely(free, arm, new, way, work, path=path, instead=rounds - 1)
        except _InTheWay as no:
            if no.call:
                return no.call
        except _No:
            pass
        else:
            told = [one.model_dump(exclude_none=True, exclude={"anyway"}) for one in new]
            return call("move_tool_path", waypoints=told) if path else call("move_tool", **told[0])
    return ""


def _others(
    free: Any,
    asked: Sequence[MoveToolParams],
    poses: Sequence[Pose],
    of: Sequence[int],
    found: Any,
    goals: Sequence[_Goal],
) -> Iterator[Sequence[MoveToolParams]]:
    """What may go instead, the nearest first. Where the hand or the arm would stand in something at
    the end, that is the same with the hand turned there, or less far down; else other ways to the
    same place."""
    n = of[found.leg]
    if found.met is None:
        for changes in _changes(goals[n]):
            goal = {**dict(zip(("yaw", "pitch", "roll"), goals[n].angles, strict=True)), **changes}
            turn = rotation_of(goal["yaw"], goal["pitch"], goal["roll"])
            if free.stands_in((np.array([*goals[n].at[:2], goal.get("z", goals[n].at[2])]), turn)):
                continue
            yield [one.model_copy(update=changes) if i == n else one for i, one in enumerate(asked)]
    elif not isinstance(asked[0], Waypoint):
        for way in free.others(poses):
            yield [_rounded(one) for one in _through(way, asked[0])]
    elif isinstance(way := free.over([poses[of.index(n)], (goals[n].at, goals[n].turn)]), list):
        over = [_rounded(one) for one in _through(way[:-1], asked[n])]
        there = dict(zip("xyz", (round(float(a), 3) for a in goals[n].at), strict=True))
        at = asked[n].model_copy(update=there)
        if len(asked) + len(over) <= MAX_WAYPOINTS:
            yield [*asked[:n], *over, at, *asked[n + 1 :]]


def _changes(goal: _Goal) -> Iterator[dict[str, float]]:
    """What else to ask for where the hand would stand in something at the end of its way: the
    nearer turns of the hand about its own fingers first, and then the same less far down."""
    yaw, pitch, roll = goal.angles
    upright = abs(pitch - 90.0) < math.degrees(_UPRIGHT_RAD)
    for by in (way * by for by in OTHER_ROUND for way in (1, -1)):
        about = {"yaw": yaw + by, "roll": roll} if upright else {"yaw": yaw, "roll": roll + by}
        turned_ = {name: round(_wrapped(math.radians(angle))) for name, angle in about.items()}
        yield {**turned_, "pitch": round(pitch)}
    for cm in range(1, HIGHER_CM + 1):
        yield {"z": round(float(goal.at[2]) + cm / 100, 2)}


@dataclass(frozen=True)
class _Stop:
    """What an answer says of what has stopped a move."""

    why: str = ""
    call: str = ""
    """With a call ready to send that goes on from there, as the last sentence."""
    free: bool = False
    """Whether all of the place was seen and nothing stood there: then it may be the arm itself."""


def _stop(
    ctx: VerbContext,
    free: Any,
    was: Arm,
    arm: Arm,
    goal: _Goal,
    work: Work,
    speed: float | None,
    on: Callable[[Any], str] | None = None,
) -> _Stop:
    """What the looks know of what has stopped the hand on its way to a goal: `was` as it was then,
    still sent on, and `arm` as it is now. `free`: what they told as it set out, or None where they
    told nothing any more, since something had been touched. Then the last one still tells most.
    `on` gives the call that goes on from there past what they show, if a plain move is not to."""
    from roboglot_robolab.movements.body import Body, call
    from roboglot_robolab.movements.look_at import shows
    from roboglot_robolab.movements.over import Free

    if _memory(ctx).shown is None:
        return _Stop(free=True)
    body, looks = Body(ctx, arm, arm, work[2]), f" {call('observe')} shows how it is now."
    if (old := free is None) and (free := Free.last(body)) is None:
        return _Stop(" Nobody has looked since something was touched here.", looks)
    stopped, here = free.stopped(was), free.now(arm)
    said = stopped.said.replace("By the looks", "By the last look") if old else stopped.said
    if not stopped.shown and free.more is not None and (by := free.more.stopped(was)).shown:
        stopped, said = by, by.said.replace("By the looks", "By an earlier look")
        here = free.more.now(arm)
    if stopped.shown:
        goes = on(here) if on else _on_from(here, arm, goal, work, speed)
        return _Stop(f" {said}", f" {goes} goes." if goes else "")
    if stopped.unseen is None:
        return _Stop(f" {said}", looks, free=True)
    push = was.sent_at - was.at
    look = shows(body, here, stopped.unseen, push / max(float(np.linalg.norm(push)), 1e-6))
    return _Stop(f" {said}", f" {look} shows that place." if look else looks)


def _on_from(free: Any, arm: Arm, goal: _Goal, work: Work, speed: float | None) -> str:
    """A call ready to send that takes a hand which something has stopped on to its goal, or as near
    to that as it gets, past what the looks show, or nothing."""
    numbers = dict(zip("xyz", (round(float(a), 3) for a in goal.at), strict=True))
    if angle_between(arm.turn, goal.turn) > ARRIVED_RAD:
        turns = zip(("yaw", "pitch", "roll"), goal.angles, strict=True)
        numbers |= {name: round(angle, 1) for name, angle in turns}
    again = [MoveToolParams.model_validate({**numbers, "speed": speed})]
    try:
        way = _Way(*_worked_out(arm, again, *work))
        _freely(free, arm, again, way, work, path=True, instead=OTHER_ROUNDS)
    except _InTheWay as no:
        return no.call
    except _No:
        pass
    return ""


def _rounded(asked: MoveToolParams) -> Waypoint:
    """The same as a waypoint of a path, in the numbers that an answer names."""
    numbers = {name: round(v, 3) for name, v in asked.model_dump(exclude_none=True).items()}
    return Waypoint.model_validate(numbers)


# ── sending it ───────────────────────────────────────────────────────────────────────────────


def _pose_intent(
    mount: np.ndarray,
    closed: bool,
    steps: int,
    joints: np.ndarray | None = None,
    speeds: np.ndarray | None = None,
    load_n: float | None = None,
) -> Intent:
    # to a hundredth of a millimetre: the record and the log carry every one of these
    tool = [round(float(v), 5) for v in mount]
    # its whole line has been through the simulator's own solver, or nobody knows the joints
    params: dict[str, Any] = {"tool": tool, "closed": closed, "steps": steps, "reckoned": True}
    # a row for every step, in the `joint` action space alone
    for name, rows in (("joints", joints), ("speeds", speeds)):
        if rows is not None:
            params[name] = np.round(rows, 5).tolist()
    if load_n is not None:
        params["load_n"] = round(load_n, 2)
    return Intent(kind="pose", params=params)


def _held(arm: Arm, goal: _Goal, load_n: float | None) -> Intent:
    """The tool point kept at a place for a step, wherever along the fingers the pads are now."""
    mount = base_for_point(goal.at, goal.turn, pad_forward(arm.closure))
    return _pose_intent(mount, arm.closed, 1, load_n=load_n)


def _carries(weight: tuple[float, float] | None, arm: Arm, since: float) -> str | None:
    """What an answer says of the weight in the hand, which shows that something hangs there. Where
    it was weighed before this call, the call has shown so again only if the arm would not have
    arrived without it: it would stand too high. A hand that leans may hold what is heavy, or not:
    a pilot who was told the weight alone took such a grip for solid."""
    if weight is None or (kilos := round(weight[1] / G_M_S2, 1)) < 0.1:
        return None
    if not arm.holds:
        return f"something of about {kilos:.1f} kg hangs on the hand, or holds it down or back"
    if weight[0] < since and weight[1] * float(np.linalg.norm(arm.bend)) <= ARRIVED_M:
        return None
    slides, said = 1000.0 * _slides(weight[1]), f"carries about {kilos:.1f} kg"
    if slides < 2.0:
        return said
    out = f"out by some {slides:.0f} mm a second in motion"
    if abs(float(matrix(arm.turn)[2, 1])) > SLIDE_LEAN:
        return f"{said}, which may slide {out}, though the hand leans"
    return f"{said}, which slides {out}"


STUCK = " It had shown no weight: the fingers may only have stuck, with nothing between them."
"""What an answer adds where something is lost that has shown no weight since the hand closed. Some
fingers stop on nothing and read as a grip until the arm moves (`_gripped`). Of 83 such answers in
our practice flights 25 were of a hand that had held nothing, and of 46 with a weight told 3."""


def _sticks(memory: _Memory, arm: Arm) -> bool:
    """Whether the fingers may only have stuck, as far as is known: what they hold has shown no
    weight that an answer tells. Not where they read wholly shut, on something thin of which the
    wrist tells. In `abs_ik` nobody knows weights, and nothing is said of them."""
    return arm.holds and not arm.thin and arm.load_n is not None and not memory.weighed


def _slides(newtons: float) -> float:
    """How fast what weighs so much slides out of the hand while that moves, metres a second."""
    return sum(rate * max(0.0, newtons - over) for over, rate in SLIDES)


def _dropped(arm: Arm) -> float | None:
    """What the drives are to be told of the weight in a hand that has lost it: nothing is left to
    hold up. None where they need not be told anything."""
    return 0.0 if arm.load_n and not arm.holds else None


def _without(off: np.ndarray, way: np.ndarray) -> np.ndarray:
    """What is left of `off` without as much of it as some share of `way` explains."""
    share = float(off @ way) / max(float(way @ way), 1e-12)
    return np.asarray(off - min(max(share, 0.0), 1.0) * way)


def _drifts(arm: Arm) -> float:
    """How fast the hand goes round to the side where nothing holds it up there, centimetres a
    second, to its left above 0, or 0 where it has stopped."""
    runs = 100.0 * arm.turns * math.hypot(arm.at[0], arm.at[1])
    return runs if abs(runs) >= RUNS_CM_S else 0.0


def _on(arm: Arm) -> float:
    """How far the hand goes on to the side from here before it can stand, metres."""
    if not arm.turns or arm.q is None:
        return 0.0
    return math.hypot(arm.at[0], arm.at[1]) * runs_on(arm.turns, float(arm.q[1]))


def _unheld(arm: Arm) -> bool:
    """Whether nothing holds the arm soon that turns there."""
    return _on(arm) > RUNS_M and _drifts(arm) != 0.0


def _rests(seen: Sequence[Arm], goal: _Goal) -> bool:
    """Whether the arm stays where it is by the last readings of it: it stands there or as good as,
    or it goes to and fro about its place."""
    if (on := _on(seen[-1])) <= ARRIVED_M:
        return True
    near = [one.off(goal.at, goal.turn)[0] <= TREMBLES_M for one in seen]
    return on <= RUNS_M and len(near) >= TREMBLES_STEPS and all(near[-TREMBLES_STEPS:])


def _turns_back(last: Arm, arm: Arm) -> bool:
    """Whether what little hold there is brakes the arm or draws it back: it seems to stand for a
    step or two then."""
    return 100.0 * abs(arm.turns - last.turns) * math.hypot(arm.at[0], arm.at[1]) > RUNS_CM_S / 2


def _runs_on(last: Arm, arm: Arm, goal: _Goal) -> bool:
    """Whether it goes on well away from its place, hardly slower than a step ago."""
    was, now = (one.off(goal.at, goal.turn)[0] for one in (last, arm))
    away = now > max(was, RUNS_M)
    return away and _drifts(arm) != 0.0 and abs(arm.turns) > RUNS_ON * abs(last.turns)


def _still_turns(arm: Arm, *, weak: bool = True) -> str:
    """What an answer says of it, and that the arm is `weak` there, unless something else may be
    what holds it. On our practice engine an arm that went at 0.4 m/s to a place 1 cm
    beside the middle of that ring came to a stand within 2 cm of it, and in the middle 8 mm it ran
    on for up to 55. It mostly stands beside that middle by then, and 1 cm to one side is the middle
    again: of 14 moves from there by 1 cm 5 ran on too, and by 2 cm none."""
    side, fast = "left" if arm.turns > 0 else "right", abs(_drifts(arm))
    why = " It is weak to the side at this reach, and 2 cm nearer or farther it holds."
    return f"still turns {side} at {fast:.0f} cm a second.{why if weak else ''}"


def _sags(last: Arm, arm: Arm, goal: _Goal, step: float) -> tuple[float, bool]:
    """How many newtons more hang from the hand than the drives were told to hold up, and whether
    it is a weight at all that keeps the arm from its place.

    By two readings a step apart, while the arm was held at `goal`: in each step a drive makes up a
    share of what is left, so they say where the arm will come to rest. A weight leaves it below its
    place: along `bend` once the thing hangs, and straight down while it stands on something that
    holds it fast, for the drives pull at it then with less than it weighs. What stops the hand
    from in front or beside leaves it another way. While the fingers press only the joints count
    that tell it (`TELLS`)."""
    share = 1.0 - math.exp(-step / kinematics.LAG_S)
    rest, bend = last.at + (arm.at - last.at) / share - goal.at, arm.bend
    if arm.tells < 7 and arm.q_sent is not None:  # as if the wrist were stiff
        moves = kinematics.levers(arm.q, pad_forward(arm.closure))[:, : arm.tells]
        was, now = (np.subtract(one.q, arm.q_sent) for one in (last, arm))
        rest = moves @ arm.rests(was, now, step)[: arm.tells]
        bend = -(moves @ moves[2]) / kinematics.STIFFNESS_NM
    more = float(rest[2] / bend[2])
    beside = float(np.linalg.norm(_without(rest[:2], more * bend[:2])))
    return more, beside <= max(ARRIVED_M, LOAD_BESIDE * abs(float(rest[2])))


def _weighed(
    last: Arm, arm: Arm, goal: _Goal, step: float, least_n: float
) -> tuple[float, float | None]:
    """The same, and what the drives are to be told to hold up instead, or None where that would
    change nothing or it is no weight."""
    assert arm.load_n is not None
    more, weight = _sags(last, arm, goal, step)
    if abs(more) <= LOAD_NEAR_N or not weight:
        return more, None
    load = min(max(arm.load_n + LOAD_SHARE * more, least_n), kinematics.LOAD_MAX_N)
    return more, None if math.isclose(load, arm.load_n, abs_tol=0.01) else load


async def _hung(ctx: VerbContext, arm: Arm, goal: _Goal, last: Arm | None = None) -> Arm:
    """Look whether something hangs on a hand that grips nothing, where a move ends that did not go
    down or that ended too low, and keep how heavy it is. A push from the front takes the hand down
    as well, 0.7 mm a newton, and is not told from a weight.

    A thing as wide as the open hand jams in it, and a handle or a rim hooks onto a finger. The gap
    reads then as it does without: 85 mm in 199 of 205 such cases that were counted in 1,200
    episodes of another entry, where one in four lasted over 10 s. The arm bears it all the same.

    Where the arm was held at `goal` since `last` already, those two readings are asked first. They
    said of 150 of 174 ends of ways of an open hand on RoboLab's own simulator that nothing hangs,
    and one step later 149 of these still read so. The one read a tenth of a kilogram."""
    calm, step = 0, _step_s(ctx)
    if last is not None:
        more, weight = _sags(last, arm, goal, step)
        if more <= LOAD_NEAR_N or not weight:
            return arm
    for _ in range(HUNG_STEPS):
        last, arm = arm, await _played(ctx, _held(arm, goal, _dropped(arm)))
        more, weight = _sags(last, arm, goal, step)
        if more <= LOAD_NEAR_N or not weight:
            break
        calm = calm + 1 if abs(float(arm.at[2] - last.at[2])) <= LOAD_QUIET_M else 0
        if calm == 2:
            _memory(ctx).weight = (arm.t, more)
            break
    return arm


def _step_s(ctx: VerbContext) -> float:
    """How long one control step is, as the far end said in its welcome."""
    return float(getattr(ctx.transport, "step_s", 0.0) or 1.0 / 15.0)


async def _let_off(ctx: VerbContext, *, begins: bool = False) -> Arm:
    """What was sent last comes back to where the arm stands, which costs no time: an arm that was
    stopped short presses no more, and one that is still on its way does not run on. The drives hold
    up no weight that the hand has lost: the arm would rise by it. It counts as a touch, but for a
    call that only `begins`: what has stopped the arm in the last one was told by that, and it may
    be off for another reason, such as something heavy in the hand that stands again."""
    transport: Any = ctx.transport
    memory = _memory(ctx)
    met, known = memory.met, (memory.touched, memory.taken)
    if not begins:
        _touched(ctx)
    arm = Arm.of(await transport.get_state(), memory.bare)
    if arm is not None and not begins:
        near = met is not None and np.linalg.norm(met[0] - arm.at) <= MET_M
        memory.met = met if near else (arm.at, *known)
    transport.let_off(None if arm is None else _dropped(arm))
    return await _read(ctx)


def _hurried(before: Arm, after: Arm) -> bool:
    """Whether a joint ran about as fast as it can from one reading to the next."""
    if before.q is None or after.q is None or after.t <= before.t:
        return False
    speeds = np.abs(np.subtract(after.q, before.q)) / (after.t - before.t)
    return bool((speeds >= HURRY_SHARE * kinematics.SPEED_RAD_S).any())


def _driven(q: np.ndarray, sent: np.ndarray, step: float) -> np.ndarray:
    """Where the joints are after these rows if nothing stands in their way: in each step one makes
    up a share of what is left. One that is so far behind that it would have to turn faster than it
    can goes as fast as it can until it is not, which may be in the middle of a step."""
    most, lag = kinematics.SPEED_RAD_S, kinematics.LAG_S
    for row in sent:
        left = row - q
        full = np.clip(np.abs(left) / most - lag, 0.0, step)  # seconds as fast as it can
        ran = np.sign(left) * most * full
        q = q + ran + (left - ran) * (1.0 - np.exp((full - step) / lag))
    return q


class _Lost(Exception):
    """What the hand held is gone, and the move with it: the arm as it stands, and as it was when
    the fingers last stood still on something."""

    def __init__(self, arm: Arm, firm: Arm) -> None:
        super().__init__("nothing is held any more")
        self.arm, self.firm = arm, firm


class _Kept:
    """What the hand holds while the arm moves, looked after at every step."""

    def __init__(self, arm: Arm) -> None:
        self.last = self.firm = arm

    def after(self, arm: Arm) -> Arm:
        """The arm after a step, or `_Lost` where nothing is between the pads any more."""
        if self.last.holds and arm.closed and not arm.holds:
            raise _Lost(arm, self.firm)
        if abs(arm.closure - self.last.closure) < GRIP_STILL:
            self.firm = arm
        self.last = arm
        return arm


_Place = tuple[np.ndarray, np.ndarray]
"""Where the tool point is, and how the hand is turned."""


def _behind(last: Arm, arm: Arm, was: _Place, due: _Place) -> tuple[float, float]:
    """How far the arm is off where it is due by now, metres and radians, behind it or beside. What
    it is ahead by, on the way from where it `was` due before, does not count: nothing holds up an
    arm whose drives trail by less than was read, or whose weight carries it past its point for a
    moment. Nor does what bends it that the drives were not told of: a weight in the hand they do
    not hold up yet, and one they did hold up before this segment and that is lost."""
    offs = []
    at = arm.at - due[0]
    if arm.load_n is not None:
        most = kinematics.LOAD_MAX_N if arm.holds else 0.0
        at = _without(at, max(most - arm.load_n, 0.0) * arm.bend)
        at = _without(at, -max(last.load_n or 0.0, arm.load_n) * arm.bend)
    for off, way in (
        (at, due[0] - was[0]),
        (_turn(due[1], arm.turn), _turn(was[1], due[1])),
    ):
        ahead = max(0.0, float(off @ way)) / max(float(way @ way), 1e-12)
        offs.append(float(np.linalg.norm(off - ahead * way)))
    return offs[0], offs[1]


async def _go(ctx: VerbContext, arm: Arm, leg: _Leg) -> tuple[Arm, bool]:
    """Send a leg's segments, and say whether the arm got there: near enough to stop at, or to pass
    where the path goes on.

    On the way it is held against where it would be by now if nothing stood in its way. In `joint`
    that is reckoned joint by joint from what each was sent (`_driven`). In `abs_ik` nobody knows
    what the joints are told, so there the arm may trail its line by the lag at the speed it goes.

    A move that comes to rest ends with fingers that rest too. Some that stopped on nothing go on
    closing once the arm moves, and the gap they come to is what the pilot goes by. It ends in the
    step in which what the hand held is gone (`_Lost`): the rest would carry nothing.

    In `joint` the first one after the hand closed ends with a weight that is known. What hangs from
    the hand bends the arm, so the drives are told to hold up more, step by step, until the arm
    stands where it was sent. That also takes up a thing which stands on something and is heavier
    than the move alone pulls. A later move does so again only where the arm does not arrive, and
    takes two quiet readings for it, since a heavy arm swings a little past its place. Where
    the hand hangs low even so, what was added is taken off again. One that was sent down and stands
    above its place is held up by something, so there the drives are never told less than before."""
    goal, step = leg.goal, _step_s(ctx)
    sends = leg.sends(arm.lead_s)
    due = None if sends is None or arm.q is None else np.array(arm.q)
    stalls = (STALL_M + (SAG_M if arm.holds and arm.load_n is None else 0.0), STALL_RAD)
    began_n = arm.load_n or 0.0
    may_trail = [
        more + (one / step * kinematics.LAG_S if due is None else 0.0)
        for one, more in zip(leg.stride, stalls, strict=True)
    ]
    share, sent, last, kept = 0.0, 0, arm, _Kept(arm)
    was = (leg.from_at, leg.from_turn) if due is None else (arm.at, arm.turn)
    trailed = arm.off(*was)
    for upto, steps in leg.parts:
        last, before, row = arm, arm.off(goal.at, goal.turn), slice(sent, sent + steps)
        joints, speeds = (None if rows is None else rows[row] for rows in (leg.joints, leg.speeds))
        mount, load = leg.mount(upto), _dropped(arm)
        told = _pose_intent(mount, arm.closed, steps, joints, speeds, load)
        arm = kept.after(await _played(ctx, told))
        by_now = arm.sent_at, arm.sent_turn
        if due is not None and sends is not None:
            due = arm.due(_driven(due, sends[row], step))
            pose = kinematics.forward(due)
            by_now = point_ahead(pose, pad_forward(arm.closure)), pose[3:]
        now, trails = arm.off(goal.at, goal.turn), _behind(last, arm, was, by_now)
        asked = ((upto - share) * leg.metres, (upto - share) * leg.radians)
        if not (due is None and _hurried(last, arm)) and any(
            trails[i] > max(may_trail[i], trailed[i])
            and before[i] - now[i] < STALL_SHARE * asked[i]
            for i in (0, 1)
        ):
            if not arm.holds:  # what is known of a weight is from before it was lost
                _memory(ctx).weight = None
            return arm, False
        share, sent, trailed, was = upto, sent + steps, trails, by_now
    near, still, slow, until, runs_on = goal.near, 0, False, arm.t + SETTLE_S, 0
    memory, held, more, quiet = _memory(ctx), False, 0.0, 0
    knew, least_n = memory.weight, began_n if goal.at[2] < leg.from_at[2] else 0.0
    seen = [last, arm]
    while True:
        off, runs = arm.off(goal.at, goal.turn), goal.to_rest and not _rests(seen, goal)
        there = off[0] <= near[0] and off[1] <= near[1] and not runs
        weighs, load, known = arm.holds and arm.load_n is not None, _dropped(arm), True
        if not weighs:
            memory.weight = None
            there = there or (slow and not runs and arm.there(goal.at, goal.turn))
        elif not there or (goal.to_rest and memory.weight is None):
            known = False
            if held:
                more, load = _weighed(last, arm, goal, step, least_n)
                calm = load is None and abs(float(arm.at[2] - last.at[2])) <= LOAD_QUIET_M
                quiet = quiet + 1 if calm else 0
                known = quiet > (knew is not None)
                if load is not None:
                    memory.weight = None
                elif known and abs(more) <= LOAD_NEAR_N:
                    memory.weight = (arm.t, (arm.load_n or 0.0) + more)
                    memory.weighed |= round(memory.weight[1] / G_M_S2, 1) >= 0.1
        closing = goal.to_rest and arm.closed and abs(arm.closure - last.closure) >= GRIP_STILL
        if not closing and ((there and known) or still >= STILL_STEPS):
            there = there or (not weighs and arm.there(goal.at, goal.turn))
            break
        if arm.t >= until or runs_on >= STILL_STEPS:
            break
        last, arm = arm, kept.after(await _played(ctx, _held(arm, goal, load)))
        seen.append(arm)
        held, now = True, arm.off(goal.at, goal.turn)
        runs_on = runs_on + 1 if goal.to_rest and _runs_on(last, arm, goal) else 0
        nearer = off[0] - now[0] >= CREEP_M or off[1] - now[1] >= CREEP_RAD
        moves = nearer or float(np.linalg.norm(arm.at - last.at)) >= CREEP_M
        moves = moves or _turns_back(last, arm)
        still = 0 if moves or load is not None or _hurried(last, arm) else still + 1
        # as slow as an arm in free air is that has come within `ARRIVED_M`
        share = 1.0 - math.exp(-step / kinematics.LAG_S)
        slow = float(np.linalg.norm(arm.at - last.at)) <= share * ARRIVED_M
    if weighs and not there and more > LOAD_NEAR_N:
        transport: Any = ctx.transport
        transport.let_off(began_n)
        memory.weight = knew
    low = goal.at[2] >= leg.from_at[2] or arm.at[2] < goal.at[2] - ARRIVED_M
    if goal.to_rest and low and not weighs and arm.load_n is not None:
        arm = await _hung(ctx, arm, goal, last if held else None)
    return arm, there


_WAYS = (("forward", "back"), ("left", "right"), ("up", "down"))


def _ways(metres: np.ndarray) -> str:
    """`12 mm left and 38 mm up`, in the robot's own directions, each of 2 mm and more."""
    off = [round(1000.0 * float(v)) for v in metres]
    said = [f"{abs(d)} mm {way[d < 0]}" for d, way in zip(off, _WAYS, strict=True) if abs(d) >= 2]
    return " and ".join(filter(None, [", ".join(said[:-1]), *said[-1:]]))


def _apart(at: np.ndarray, turn: np.ndarray, goal: _Goal) -> str:
    """`12 mm left and 38 mm up from there, turned 8 degrees off`: where the tool point and the hand
    are against where they were told to be, in the robot's own directions."""
    listed, askew = _ways(at - goal.at), angle_between(turn, goal.turn)
    if askew <= ARRIVED_RAD:
        return f"{listed or 'a few mm'} from there"
    where = f"{listed} from there" if listed else "at the point"
    return f"{where}, turned {math.degrees(askew):.0f} degrees off"


async def move_tool(ctx: VerbContext, p: OneMoveParams) -> VerbResult:
    return await _move(ctx, [p], path=False, anyway=p.anyway)


async def move_tool_path(ctx: VerbContext, p: MoveToolPathParams) -> VerbResult:
    return await _move(ctx, p.waypoints, path=True, anyway=p.anyway)


async def _move(
    ctx: VerbContext, asked: Sequence[MoveToolParams], *, path: bool, anyway: bool
) -> VerbResult:
    transport: Any = ctx.transport
    memory, step = _memory(ctx), _step_s(ctx)
    done: list[str] = []  # what the gripper did on the way
    where = ""
    async with transport.move_lock:
        try:
            began = arm = grip = await _read(ctx)
            sticks = _sticks(memory, arm)
            joint = (await transport.get_state()).extras.get("action_space") == "joint"
            work = (memory.angles, step, joint)
            try:  # in a thread, so that a heartbeat need not wait for the sums
                goals, legs, how = await asyncio.to_thread(_worked_out, arm, asked, *work)
            except _No as no:
                which = f"waypoint {no.waypoint + 1}: " if path else ""
                home = partial(_home, ctx, arm, joint)
                round_ = await asyncio.to_thread(_way_round, arm, asked, no.waypoint, *work, home)
                return await _failed(ctx, f"Not moved. {_capital(which + no.wrong)}. {round_}")
            free, way = await asyncio.to_thread(_looks, ctx, arm, joint), _Way(goals, legs, how)
            look = partial(_freely, path=path, anyway=anyway, instead=OTHER_ROUNDS)
            try:
                way = await asyncio.to_thread(look, free, arm, asked, way, work)
            except _InTheWay as no:
                return await _failed(ctx, no.why)
            goals, legs, how = way.goals, way.legs, way.how
            if not arm.as_sent:
                arm = await _let_off(ctx, begins=True)
            for i, goal in enumerate(goals):
                where = f" on the way to waypoint {i + 1}"
                # of a way over something the pilot has named the end alone
                told, n = (goals, i) if path else (goals[-1:], 0)
                memory.angles = goal.angles
                try:
                    arm, there = await _go(ctx, arm, legs[i])
                except _Lost as lost:
                    sticks = sticks and _sticks(memory, began)
                    memory.weight = None
                    is_bare(ctx, lost.arm)
                    await _let_off(ctx)
                    said = _lost(told, n, grip, lost, began, done, path=path, sticks=sticks)
                    return await _failed(ctx, f"{said}{_went(way)}")
                if (goal.to_rest or not there) and (slipped := _slipped(grip, arm)) is not None:
                    done.append(slipped)
                    grip = arm
                if not there:
                    hung = None if arm.holds else _carries(memory.weight, arm, began.t)
                    was, arm = arm, await _let_off(ctx)
                    looked = None if any(one.grip for one in goals[:i]) else free
                    to = told[n], (goal.angles, step, joint), asked[n].speed
                    stop = await asyncio.to_thread(_stop, ctx, looked, was, arm, *to)
                    said = _not_reached(
                        told, n, arm, began, done, hung, how, stop, path=path, joint=joint
                    )
                    return await _failed(ctx, f"{said}{_went(way)}{stop.call}")
                if legs[i].radians >= math.pi - HALF_TURN_RAD:
                    by = f"the hand turned by way of {_facing(legs[i].where(0.5)[1], goal.angles)}"
                    done.append(f"on the way to {i + 1} {by}" if path else by)
                if legs[i].beside:
                    rests = _rests_beside(legs[i].beside)
                    done.append(f"at {i + 1} {rests}" if path else rests)
                if goal.to_rest and arm.off(goal.at, goal.turn)[0] > ARRIVED_M:
                    hangs = f"with its load it stands {_apart(arm.at, arm.turn, goal)}"
                    done.append(f"at {i + 1} {hangs}" if path else hangs)
                if goal.grip is not None:
                    where = f" at waypoint {i + 1}"
                    before, arm = arm, await _grip(ctx, arm, opened=goal.grip == "open")
                    grip, empty = arm, arm is not before and arm.closed and not arm.holds
                    sticks = sticks and arm is before  # else the answer tells of the closing too
                    if empty and i < len(goals) - 1:
                        return await _failed(ctx, _missed(goals, i, arm, began, done))
                    said = f"{_gripped(arm)} at {i + 1}{_why_there(arm) if empty else ''}"
                    done.append(", and ".join(filter(None, [said, _pushed(arm)])))
                left = goals[i + 1 :]
                if left and abs(arm.closure - legs[i + 1].closure) >= GRIP_STILL:
                    # the pads have moved along the fingers since the rest was laid out
                    sent = arm.sent_at, arm.sent_turn, arm.q if arm.q_sent is None else arm.q_sent
                    rest = (sent, left, arm.closure, step, joint)
                    try:
                        legs[i + 1 :] = await asyncio.to_thread(_laid, *rest)
                        goals[i + 1 :] = [leg.goal for leg in legs[i + 1 :]]
                    except _No as no:
                        where, n = f" at waypoint {i + 1}", i + 2 + no.waypoint
                        raise _Cut(
                            f"from here the arm cannot go to waypoint {n}, {no.wrong}"
                        ) from no
        except _Cut as cut:
            stopped = f"Stopped{where if path else ''}: {cut.why}.{_before(done)}"
            return await _stopped(ctx, cut, stopped)
        if (carries := _carries(memory.weight, arm, began.t)) is not None:
            done.append(carries)
        took = f"took {arm.t - began.t:.1f} s{how}"
        reached = f"All {len(goals)} reached" if path else "Reached"
        said = "; ".join([f"{reached}, {took}", *done])
        return VerbResult.success(f"{said}.{_went(way)} {_line(ctx, await transport.get_state())}")


def _went(way: _Way) -> str:
    """What the looks showed in a way that it went all the same."""
    return f" It went anyway, though by the looks {way.shown}." if way.shown else ""


async def _stopped(ctx: VerbContext, cut: _Cut, said: str) -> VerbResult:
    """What a tool answers that ended on the way. The arm is told to stay where it is first, and
    where that is comes after: it trails what it was sent by up to 16 cm, and the next
    tool to pass time would let it run on there."""
    if cut.why == ENDED:
        return VerbResult.fail(ENDED)
    if not (await ctx.transport.get_state()).extras.get("over"):
        with contextlib.suppress(_Cut):
            await _let_off(ctx)
    return await _failed(ctx, said, **cut.data)


def _not_reached(
    goals: Sequence[_Goal],
    i: int,
    arm: Arm,
    began: Arm,
    done: Sequence[str],
    hung: str | None,
    how: str,
    stop: _Stop,
    *,
    path: bool,
    joint: bool,
) -> str:
    named = f"Waypoint {i + 1} NOT reached" if path else "NOT reached"
    unasked = "" if goals[i].grip is None else f" The hand did not {goals[i].grip}."
    bears = "" if hung is None else f" {_capital(hung)}."
    _, turn = arm.keeps(goals[i].angles)
    askew = (
        " The hand is not turned as asked: give pitch, yaw and roll with the next move, or it "
        "keeps the ones it has."
        if angle_between(turn, goals[i].turn) > ARRIVED_RAD
        else ""
    )
    weak = " It is weak to the side at this reach." if arm.loose and stop.free else ""
    stands, ends = "stopped", f", and holds there.{weak}"
    if _drifts(arm):  # nothing holds it up, and it does not hold itself
        stands, ends = "is", f", and {_still_turns(arm, weak=stop.free)}"
    return (
        f"{named}, took {arm.t - began.t:.1f} s{how}: the arm {stands} "
        f"{_apart(arm.at, arm.turn, goals[i])}{ends}{stop.why}{unasked}{bears}"
        f"{askew}{'' if joint else _folded(arm)}{_untried(goals, i)}{_before(done)}"
    )


def _lost(
    goals: Sequence[_Goal],
    i: int,
    grip: Arm,
    lost: _Lost,
    began: Arm,
    done: Sequence[str],
    *,
    path: bool,
    sticks: bool,
) -> str:
    """What a move says that ends since what it held is gone, or was never there: fingers that stop
    on nothing for a while read as a grip until the arm has moved."""
    way = f" on the way to waypoint {i + 1}" if path else ""
    gone = f"the gap went from {grip.gap_mm:.0f} to {lost.arm.gap_mm:.0f} mm"
    if lost.firm.thin:
        gone = "the wrist read nothing thin between the fingers any more"
    return (
        f"Nothing is held any more, took {lost.arm.t - began.t:.1f} s:{way} "
        f"{gone} just past {_numbers(lost.firm.at)}, so the "
        f"{'path' if path else 'move'} ends there.{STUCK if sticks else ''}"
        f"{_untried(goals, i)}{_before(done)}"
    )


def _missed(goals: Sequence[_Goal], i: int, arm: Arm, began: Arm, done: Sequence[str]) -> str:
    """What a path says that ends since a grip in it closed fully. What comes after would carry
    nothing and cost the seconds for it. A thin thing reads the same, and only a look finds it."""
    return (
        f"{_capital(_gripped(arm))} at waypoint {i + 1}, took {arm.t - began.t:.1f} s"
        f"{_why_there(arm)}, so the path ends there: look which it is."
        f"{_untried(goals, i)}{_before(done)}"
    )


def _untried(goals: Sequence[_Goal], i: int) -> str:
    return f" Nothing after waypoint {i + 1} was tried." if i < len(goals) - 1 else ""


def _at_limits(q: Any) -> list[int]:
    """The joints that stand at a limit, by number."""
    low, high = kinematics.LIMITS_RAD.T
    return [int(i) + 1 for i in np.flatnonzero(np.minimum(q - low, high - q) < LIMIT_RAD)]


def _folded(arm: Arm) -> str:
    """In `abs_ik` an arm may stop for nothing that a picture shows: the simulator's own solver
    takes a joint to its limit and the hand strays. In `joint` only what is in its way stops it."""
    ends = [] if arm.q is None else [str(n) for n in _at_limits(np.array(arm.q))]
    if not ends:
        return ""
    one = len(ends) == 1
    return (
        f" Joint{'' if one else 's'} {' and '.join(ends)} {'is at its' if one else 'are at their'} "
        "limit, so it may be the arm that goes no further, with nothing in its way: ask for "
        "another angle or place."
    )


def _before(done: Sequence[str]) -> str:
    return f" Before that: {'; '.join(done)}." if done else ""


def _slipped(before: Arm, after: Arm) -> str | None:
    """What became of a grip since it was last looked at, where the reading says anything of it."""
    if not (before.closed and after.closed) or abs(before.gap_mm - after.gap_mm) < SLIPPED_MM:
        return None
    return f"on the way the gap went from {before.gap_mm:.0f} to {after.gap_mm:.0f} mm"


# ── the gripper, and waiting ─────────────────────────────────────────────────────────────────


class _Drawn:
    """The hand drawn back along its fingers while they close, by as much as that swings the pads
    forward, so that the tool point stays where it is and the tips go no lower than they stood.

    Fingers that run ahead of the arm are waited for until they stand. The hand is then drawn back
    a little, and further for as long as that lets them go on, as it does where their tips stand on
    a table. Where it does not they stand on a thing, and that is not to be lifted.

    What holds the hand back meanwhile, against the springs of the arm, is a table too: under the
    tips, which then stick, or under the thing that the pads press on it. The hand gives way by as
    much as it is held back and no more, which lifts nothing.

    A hand that was sent too low stands on its tips before it closes. Its fingers stick wide open,
    or on their way. It lets go of that once: it rises to `PADS_TRY_M` over where it stands, waits
    there for a while, in which the fingers can go on, and comes back."""

    def __init__(self, arm: Arm) -> None:
        self.at, self.turn, self.q = arm.leaves()
        self.began = self.pads = pad_forward(arm.closure)
        self.back = 0.0
        """How far it is drawn back, metres."""
        self.rise: float | None = None
        """How much of that came with the last step."""
        self.stands = False
        self.gives = False
        """Whether that was for something that held it back, so that the fingers may go on yet."""
        self.eases: int | None = None
        """How many steps it still waits off what its tips stood on, or None before it had to."""
        self.seen = arm.at

    def _frees(self, here: float, rests: bool | None) -> bool:
        """Whether a hand whose fingers stand has to do with what its tips stand on: it comes to
        rest there first, rises off it, waits, and comes back where that freed nothing. `here`: how
        far along its fingers it is from where the tool point began."""
        out = matrix(self.turn)[:, 0]
        if self.eases is None and rests is not None and (self.rise or 0.0) <= 0:
            if not rests:
                self.gives = True
                return True
            self.at = self.at + (here - PADS_TRY_M) * out
            self.began, self.back, self.eases = self.pads, 0.0, PADS_WAIT
        if not self.eases:
            return False
        self.eases -= 1
        self.gives = self.eases > 0
        if not self.gives:
            self.at = self.at + PADS_TRY_M * out
        return True

    def _rises(self, went: float, held: float, rests: bool | None) -> float:
        """By how much more to draw it back, after a step in which the pads went this far and
        something held it so far back from where it was sent. `rests`: whether the hand stands, or
        None where it is not held back and its fingers are not wide open either."""
        ahead = self.pads - self.began - self.back
        if self.rise is None:
            return PADS_TRY_M
        if went > PADS_FAST_M:
            return 0.0
        if self.rise or self.stands:
            self.stands = went < max(self.rise / 2, PADS_STILL_M)
        gave, self.gives = self.gives, self.stands and min(ahead, held) > PADS_HELD_M
        if self.gives:
            return min(ahead, held)
        if self.stands and self._frees(ahead - held, rests):
            return 0.0
        if self.stands:  # what was tried is taken back, but not what it gave way to
            return min(ahead, 0.0) or (0.0 if gave else -min(max(self.rise, 0.0), PADS_TRY_M))
        return min(ahead + went, max(PADS_TRY_M, 2 * self.rise))

    def next(self, arm: Arm, step: float) -> Intent | None:
        """What to send for the next step, or None where the arm cannot draw the hand back."""
        went = pad_forward(arm.closure) - self.pads
        self.pads += went
        out = matrix(self.turn)[:, 0]
        sent = self.at + (self.pads - self.began - self.back) * out
        # In `abs_ik` the arm may stand beside where it was sent with nothing in its way.
        held = 0.0 if arm.load_n is None else float((sent - arm.at) @ out)
        rests = abs(float((arm.at - self.seen) @ out)) < PADS_STILL_M
        self.seen = arm.at
        tips = arm.load_n is not None and (held > PADS_HELD_M or arm.gap_mm > OPEN_MM)
        self.rise = self._rises(went, held, rests if tips else None)
        mount = base_for_point(self.at, self.turn, self.began + self.back + self.rise)
        if arm.load_n is None:  # in `abs_ik`, where the joints are the simulator's to find
            self.back += self.rise
            return _pose_intent(mount, True, 1)
        way = kinematics.follow(mount[None], self.q)
        if isinstance(way, kinematics.Unreachable):
            self.rise = 0.0
            return None
        self.back += self.rise
        most_q = kinematics.SPEED_RAD_S
        speeds, self.q = np.clip((way - self.q) / step, -most_q, most_q), way[-1]
        return _pose_intent(mount, True, 1, way, speeds)


async def _grip(ctx: VerbContext, arm: Arm, *, opened: bool) -> Arm:
    """Tell the gripper, and hold until its reading has stopped changing, or until the hand is open.
    One that was told the same before and has done it is not told again.

    The tool point stays where it is while the fingers close (`_Drawn`). While they open the hand
    stays instead: the pads and the tips draw back from what was held and from what it stands on,
    and the palm comes no nearer to it."""
    if arm.closed is not opened and (arm.closed or arm.gap_mm > OPEN_MM):
        return arm
    memory = _memory(ctx)
    if opened and arm.holds and memory.kilos is not None and memory.closed is not None:
        at, kg = memory.kilos
        if np.linalg.norm(at - memory.closed[0]) <= MET_M:  # it is what the hand holds
            memory.kilos = arm.at, kg
    memory.weight, memory.level = None, None
    memory.weighed = memory.bare = memory.asks = False
    if opened:
        _let_go(ctx, arm)
    else:
        _touched(ctx, (arm.at, arm.turn))
    half_a_step = _step_s(ctx) / 2  # so that no bound turns on a rounding
    first, still, hand = arm, 0, None if opened else _Drawn(arm)
    told = None if hand is None else hand.next(arm, _step_s(ctx))
    while True:
        before = arm
        plain = Intent(kind="gripper", params={"open": opened, "steps": 1})
        arm = await _played(ctx, told or plain)
        still = still + 1 if abs(arm.closure - before.closure) < GRIP_STILL else 0
        if hand is not None:  # the fingers may go on yet where it gave way, or does so now
            gave, told = hand.gives, hand.next(arm, _step_s(ctx))
            still = 0 if gave or hand.gives else still
        went = float(np.linalg.norm(arm.at - before.at))
        if arm.thin and (not before.thin or went >= GRIP_STANDS_M):
            still = 0
        begun = abs(arm.closure - first.closure) >= GRIP_STILL
        held = arm.t - first.t + half_a_step
        done = still >= GRIP_STILL_STEPS and (begun or held >= GRIP_BEGIN_S)
        memory.closed = None if opened else (arm.at, arm.turn, arm.t)
        wide = opened and arm.closure < GRIP_WIDE
        if wide or held >= GRIP_MAX_S or (done and not arm.asks):
            return arm


def _gripped(arm: Arm) -> str:
    """What the gripper did, as far as its reading goes. It says where the fingers stopped and not
    why: the simulator's own hand, as it comes, sometimes stops on nothing at all, stays so however
    long it is waited for, and goes on once the arm moves. In recordings of it that others have
    published, a third of such stops had hardly left the open hand."""
    if not arm.closed:
        return f"opened to {arm.gap_mm:.0f} mm"
    if arm.thin:
        return "closed on something thin"
    if arm.gap_mm <= NOTHING_MM:
        return f"closed to {arm.gap_mm:.0f} mm, on nothing"
    if arm.gap_mm > OPEN_MM:
        return f"told to close, still {arm.gap_mm:.0f} mm open"
    return f"closed on {arm.gap_mm:.0f} mm"


def _why_there(arm: Arm) -> str:
    """What may have stopped the fingers where they are, and what tells one from the other. Tips
    that press on a table did not close at all in 3 of 3 tries on MuJoCo, under 88 N and more, as
    long as the hand did not let go of the table by itself (`_Drawn`)."""
    if not arm.closed:
        return "" if arm.gap_mm > OPEN_MM else ": something holds the pads together"
    if arm.thin:
        return ", as the wrist reads: the fingers read shut on what is up to 13 mm thick"
    if arm.gap_mm <= NOTHING_MM:
        return ", or on something thinner than the reading can tell"
    if arm.gap_mm > OPEN_MM:
        return (
            ": the tips press on something, the fingers stick until the arm moves, or something as "
            "wide as the hand is jammed between them, which opening may not let go. Raise the hand "
            "2 cm and look"
        )
    return (
        ": something that thick is between the pads, or the fingers stick until the arm moves. "
        "If it lies loose, `take` from right here tells which, and a look tells what it is"
    )


def _pushed(arm: Arm) -> str | None:
    """What keeps the hand from where it was sent to close, and is not the weight of what it holds.
    That then sits elsewhere between the pads than was aimed for."""
    way = arm.at - arm.sent_at
    if not arm.closed or np.linalg.norm(way) <= PUSHED_M or arm.hangs(arm.sent_at):
        return None
    return f"something pushed the hand {_ways(way)} meanwhile"


def _one_under(arm: Arm, like: Angles | None, step: float, joint: bool) -> dict[str, float] | None:
    """The move that turns the hand level, `UNDER_UP_M` higher, with one finger under what hangs on
    it and the other above: whichever of the two the arm can bring there, or None."""
    for roll in (90, -90):
        call = {"z": round(float(arm.at[2]) + UNDER_UP_M, 2), "pitch": 0, "roll": roll}
        with contextlib.suppress(_No):
            _worked_out(arm, [MoveToolParams(**call)], like, step, joint)
            return call
    return None


async def _stays(ctx: VerbContext, before: Arm, arm: Arm) -> str:
    """What an answer says of something that still hangs on the hand that was told to open, by the
    weight the arm bears, or nothing: an open hand reads as it does without. With the call that
    frees the hand of it. What was between the fingers with room to spare is hooked on one of them:
    `set_down` has the count of that. For the rest see `UNDER_UP_M`."""
    if arm.closed or arm.load_n is None:
        return ""
    memory, (at, turn, _) = _memory(ctx), arm.leaves()
    memory.weight = None
    await _hung(ctx, arm, _Goal(at, turn, angles_of(turn), SPEED_MIN_M_S))
    kilos = 0.0 if memory.weight is None else round(memory.weight[1] / G_M_S2, 1)
    if kilos < 0.1:
        return ""
    said = f", but about {kilos:.1f} kg still hangs on the hand"
    if before.closed and before.gap_mm <= OPEN_MM:
        down = {"down_cm": min(max(math.ceil(100 * float(at[2])), 5), 40), "turn": 45}
        return (
            f"{said}, hooked on a finger. This stands it on what is under it and turns the hand "
            f"out of it: `set_down` {json.dumps(down)}"
        )
    wide = "as wide as it opens" + ("" if before.closed else ", or hooked on a finger")
    joint = (await ctx.transport.get_state()).extras.get("action_space") == "joint"
    under = await asyncio.to_thread(_one_under, arm, memory.angles, _step_s(ctx), joint)
    if under is None:
        return (
            f"{said}, {wide}: what let go of such a thing was a level hand with one finger under it"
        )
    return (
        f"{said}, {wide}. This turns the hand level with one finger under it, and it may fall off "
        f"there, ahead of the fingertips: `move_tool` {json.dumps(under)}"
    )


async def gripper(ctx: VerbContext, p: GripperParams) -> VerbResult:
    transport: Any = ctx.transport
    async with transport.move_lock:
        try:
            before = await _read(ctx)
            arm = await _grip(ctx, before, opened=p.action == "open")
            stays = await _stays(ctx, before, arm)
        except _Cut as cut:
            return await _stopped(ctx, cut, f"Stopped: {cut.why}.")
        if arm is not before:
            said = f"{_capital(_gripped(arm))}, took {arm.t - before.t:.1f} s{_why_there(arm)}"
            if (pushed := _pushed(arm)) is not None:
                said += f". {_capital(pushed)}"
        elif arm.closed and arm.gap_mm > NOTHING_MM:
            said = "Nothing sent: it is closing already. Fingers that stick go on as the arm moves"
        else:
            said = f"Nothing sent: it is {'closed' if arm.closed else 'open'} already"
        return VerbResult.success(f"{said}{stays}. {_line(ctx, await transport.get_state())}")


async def wait(ctx: VerbContext, p: WaitParams) -> VerbResult:
    """The gripper is told what it was told last, which holds the arm where it was sent last. That
    needs no reading, so it goes where every other tool is refused for want of one, and brings the
    next: a reading is of the last step that was played."""
    transport: Any = ctx.transport
    async with transport.move_lock:
        began = state = await transport.get_state()
        told = {"open": not state.extras["closed"]}
        steps = math.ceil(p.seconds / _step_s(ctx) - 1e-6)
        try:
            for done in range(0, steps, SEGMENT_STEPS):
                some: dict[str, Any] = {**told, "steps": min(SEGMENT_STEPS, steps - done)}
                if (now := Arm.of(state)) is not None and _dropped(now) is not None:
                    some["load_n"] = 0.0
                state = await _sent(ctx, Intent(kind="gripper", params=some))
        except _Cut as cut:
            return await _stopped(ctx, cut, f"Stopped: {cut.why}.")
        before, after = Arm.of(began), Arm.of(state)
        said = f"Held, took {state.t - began.t:.1f} s"
        if before is not None and after is not None and (slip := _slipped(before, after)):
            said += f"; {slip}"
        return VerbResult.success(f"{said}. {_line(ctx, state)}")


# ── looking ──────────────────────────────────────────────────────────────────────────────────


def into(window: Window, u: float, v: float) -> tuple[float, float]:
    """The close-up's pixel that shows the camera's pixel (u, v): `Window.source` backwards."""
    s = window.scale
    return (u - window.left + 0.5) * s - 0.5, (v - window.top + 0.5) * s - 0.5


_BEARINGS = ("right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right")


def _runs(camera: Camera, axis: np.ndarray) -> str:
    """Which way one of the robot's axes runs in a picture, at its middle: the wrist camera turns
    with the hand, and in no camera of an arm is forward simply up."""
    height, width = camera.depth.shape
    u, v = width / 2, height / 2
    deep = float(camera.depth[int(v), int(u)])
    deep = deep if math.isfinite(deep) and deep > 0 else 1.0
    short = 0.05 * deep
    u1, v1, ahead = pixel_of(camera, point_at(camera, u, v, deep) + short * axis)
    if math.hypot(u1 - u, v1 - v) < 0.35 * 0.05 * float(camera.k[0, 0]):
        return "away" if ahead > deep else "nearer"  # within 20 degrees of the line of sight
    return _BEARINGS[round(math.degrees(math.atan2(v - v1, u1 - u)) / 45.0) % 8]


def _window_words(w: Window) -> str:
    return (
        f"{w.camera} from [{w.left}, {w.top}] to [{w.left + w.width}, {w.top + w.height}], "
        f"{w.scale} times larger"
    )


def _placed(camera: Camera) -> bool:
    """Whether the simulator said where this camera stood and how it looks, in numbers. Without that
    its pixels are nowhere."""
    return bool(np.isfinite(camera.pose).all() and np.isfinite(camera.k).all())


NO_PLACE = "the simulator gave no numbers for where this camera is, so its pixels cannot be located"


def _picture_words(seen: Any, names: Sequence[str], window: Window | None) -> str:
    """For each picture: where the tool point falls in it, and which way x and y run."""
    point = None
    if seen.state.readable:
        point = point_ahead(seen.state.tool, pad_forward(seen.state.gripper))
    words = []
    for name in names:
        close = window if name == CLOSE_UP else None
        camera = seen.cameras.get(name if close is None else close.camera)
        if camera is None:
            continue
        said = [_window_words(close)] if close is not None else []
        if not _placed(camera):
            words.append(f"{name}: {', '.join([*said, NO_PLACE])}.")
            continue
        if point is not None:
            u, v, deep = pixel_of(camera, point)
            wide, high = _size(camera, close)
            if deep > 0:
                u, v = into(close, u, v) if close is not None else (u, v)
                if 0 <= u < wide and 0 <= v < high:
                    said.append(f"tool point at [{u:.0f}, {v:.0f}]")
        if close is None:
            said.append(f"+x runs {_runs(camera, _X)}, +y {_runs(camera, _Y)}")
        words.append(f"{name}: {', '.join(said)}.")
    return " ".join(words)


def _size(camera: Camera, window: Window | None) -> tuple[int, int]:
    """How wide and how high the picture is that the pilot sees."""
    if window is not None:
        return window.width * window.scale, window.height * window.scale
    height, width = camera.depth.shape
    return width, height


def _nobody_sees(ctx: VerbContext) -> bool:
    """Whether the pictures of this call would reach no one. Over MCP they go out with
    `robot_observe`, or at the end of a chain (`robot_run_verbs`), and both wait for them in
    `_OBSERVED` of their module; `robot_run_verb` returns a verb's words. The pilot would then name
    pixels of the pictures it had before."""
    server = sys.modules.get(str(getattr(ctx.on_frames, "__module__", "")))
    waits = getattr(server, "_OBSERVED", None)
    return waits is not None and waits.get() is None


async def observe(ctx: VerbContext, _: NoParams) -> VerbResult:
    transport: Any = ctx.transport
    if ctx.dry_run:  # which hands out pictures and states, and nothing that is not plain data
        frames = await frames_of(transport)
        line = _line(ctx, await transport.get_state())
        return _shown(ctx, frames, line) if frames else VerbResult.fail(f"No picture came. {line}")
    if _nobody_sees(ctx):
        return VerbResult.fail(
            "No picture was taken: run as a verb, observe cannot bring any. Call robot_observe."
        )
    async with transport.move_lock:  # a look asked for beside a move is of its end
        memory, window = _memory(ctx), transport.window
        if window is None and memory.shown is not None and memory.whole:
            state = await transport.get_state()
            if abs(state.t - memory.shown.state.t) < _step_s(ctx) / 2:
                return VerbResult.success(f"{SAME_PICTURES} {_line(ctx, state)}")
        frames = await frames_of(transport)
        state, missing = await transport.get_state(), getattr(transport, "camera_error", None)
        if (over := _episode_running(state)) is not None:
            return VerbResult.fail(over)
        if not frames:
            why = f": {missing}" if missing else ""
            return VerbResult.fail(
                f"No picture came{why}. Nothing has moved, so look again. {_line(ctx, state)}"
            )
        seen, before = transport.last_look, memory.shown
        closer = [frame for frame in frames if frame.name == CLOSE_UP]
        still = before is not None and before.state.steps == seen.state.steps
        if closer and still and memory.whole:
            # the simulator has stood still since the pilot saw the others
            frames = [CameraFrame(CLOSE_UP, closer[0].image, primary=True)]
        words = _picture_words(seen, [frame.name for frame in frames], window)
        said = f"{_line(ctx, state)} {words}" + (f" {_capital(missing)}." if missing else "")
        result = _shown(ctx, frames, said)
        _seen(memory, seen, whole=not missing)
        memory.close_up = window if closer else None
        if closer:  # it comes with one look
            transport.set_window(None)
        return result


def _seen(memory: _Memory, seen: Any, *, whole: bool) -> None:
    """A look that is the last one from here on. What those before it have shown is kept: with it
    where nothing was touched in between, and else with the older ones."""
    before = memory.shown
    if before is None or before.state.steps != seen.state.steps:
        if before is not None and memory.touched:
            memory.older = ((memory.number, _bare(before)), *memory.older)[:OLDER]
        elif before is not None:
            memory.looks = (_bare(before), *memory.looks)[:LOOKS]
        memory.number += 1
    memory.shown, memory.whole, memory.touched, memory.met = seen, whole, False, None


def _bare(seen: Any) -> Any:
    """A look without its colours, which take up nearly half of it."""
    none = np.empty((0, 0, 3), np.uint8)
    return replace(seen, cameras={n: replace(c, rgb=none) for n, c in seen.cameras.items()})


def _shown(ctx: VerbContext, frames: Sequence[CameraFrame], words: str) -> VerbResult:
    """The pictures handed on, and the line about them, which starts as the core's `observe` does:
    the MCP server takes that start off and names the pictures itself."""
    primary = next((frame for frame in frames if frame.primary), frames[0])
    ctx.on_frame(primary.image, "observe")
    ctx.on_frames(list(frames), "observe")
    return VerbResult.success(f"frames captured from {', '.join(f.name for f in frames)}; {words}")


async def report_state(ctx: VerbContext, _: NoParams) -> VerbResult:
    state = await ctx.transport.get_state()
    instruction = state.extras.get("instruction")
    task = f" The instruction: {instruction}" if instruction else ""
    return VerbResult.success(f"{_line(ctx, state)}{task}")


def _around(depth: np.ndarray, u: int, v: int) -> np.ndarray:
    """The depths around a pixel, cut off at the picture's border."""
    r = EDGE_PX
    return depth[max(0, v - r) : v + r + 1, max(0, u - r) : u + r + 1]


def _off_plane(patch: np.ndarray) -> float:
    """By how many metres the depths of a patch miss, at most, the one plane that fits them best. A
    plane's depth is not linear across a picture, but one over its depth is."""
    if not np.isfinite(patch).all() or (patch <= 0).any():
        return math.inf
    depths = patch.ravel().astype(np.float64)
    rows, columns = np.indices(patch.shape)
    a = np.column_stack((rows.ravel(), columns.ravel(), np.ones(patch.size)))
    fit, *_ = np.linalg.lstsq(a, 1.0 / depths, rcond=None)
    return float(np.abs((a @ fit - 1.0 / depths) * depths**2).max())


def _last_of_nearer(depth: np.ndarray, u: int, v: int) -> tuple[int, int]:
    """Of the pixels around (u, v), which is on an edge, the nearest one that is the last of the
    nearer surface: beside it the farther one begins, or nothing. What stands in front is what a
    pilot points at, and how wide it is lies between two such pixels."""
    patch = _around(depth, u, v)
    seen = np.isfinite(patch) & (patch > 0)
    halfway = (patch[seen].min() + patch[seen].max()) / 2 if seen.all() else math.inf
    near = seen & (patch <= halfway)
    ends = np.lib.stride_tricks.sliding_window_view(np.pad(~near, 1), (3, 3)).any(axis=(2, 3))
    rows, columns = np.nonzero(near & ends)
    left, up = min(u, EDGE_PX), min(v, EDGE_PX)
    at = int(np.argmin(np.hypot(columns - left, rows - up)))
    return u - left + int(columns[at]), v - up + int(rows[at])


def _point_words(camera: Camera, window: Window | None, u: float, v: float) -> tuple[str, bool]:
    """What one pixel of a picture shows, and whether that is a point at all."""
    here, (wide, high) = f"[{u:g}, {v:g}]", _size(camera, window)
    if not (0 <= u < wide and 0 <= v < high):
        return f"{here}: outside the picture, which is {wide} by {high}.", False
    a, b = window.source(u, v) if window is not None else (u, v)
    height, width = camera.depth.shape
    column, row = min(max(round(a), 0), width - 1), min(max(round(b), 0), height - 1)
    deep = float(camera.depth[row, column])
    if not math.isfinite(deep) or deep <= 0:
        return f"{here}: nothing within the camera's range.", False
    said = f"{here}: {_numbers(point_at(camera, a, b, deep))}, depth {deep:.2f}"
    patch = _around(camera.depth, column, row)
    if _off_plane(patch) <= EDGE_M:
        return f"{said}.", True
    far = float(np.max(patch))
    beyond = f"{far:.2f}" if math.isfinite(far) else "nothing"
    said += f", but on an edge: around it depths go from {float(np.min(patch)):.2f} to {beyond}"
    last = _last_of_nearer(camera.depth, column, row)
    point = point_at(camera, *last, float(camera.depth[last[1], last[0]]))
    at = into(window, *last) if window is not None else last
    return (
        f"{said}. The nearer side ends at [{at[0]:.0f}, {at[1]:.0f}]: {_numbers(point)}.",
        True,
    )


def _no_camera(name: str, seen: Any) -> VerbResult:
    return VerbResult.fail(
        f"There is no camera {name!r}: the last look has {', '.join(seen.cameras)}."
    )


NO_PICTURE = "There is no picture yet: observe first."
SAME_PICTURES = "Nothing has moved since your last look: its pictures still hold."


def _pictured(ctx: VerbContext, name: str) -> tuple[Any, Camera, Window | None] | VerbResult:
    """The last look, the camera of it that `name` calls, and what part of its picture that is if it
    is the close-up. Or why there is none."""
    transport: Any = ctx.transport
    seen, called, window = _memory(ctx).shown, name, None
    if seen is None:
        return VerbResult.fail(NO_PICTURE)
    if name == CLOSE_UP:
        window = _memory(ctx).close_up
        if window is None or transport.window is not None:
            return VerbResult.fail(
                f"You have not seen this {CLOSE_UP}: zoom sets one, and the next observe brings it."
            )
        name = window.camera
    camera = seen.cameras.get(name)
    if camera is None:
        return _no_camera(called, seen)
    if not _placed(camera):
        return VerbResult.fail(f"{_capital(NO_PLACE)}. Look again, or use another camera.")
    return seen, camera, window


async def locate(ctx: VerbContext, p: LocateParams) -> VerbResult:
    transport: Any = ctx.transport
    pictured = _pictured(ctx, p.camera)
    if isinstance(pictured, VerbResult):
        return pictured
    seen, camera, window = pictured
    found = [_point_words(camera, window, u, v) for u, v in p.points]
    state = await transport.get_state()
    said = [words for words, _ in found]
    if (age := state.t - seen.state.t) > _step_s(ctx) / 2:
        said.insert(0, f"The picture is {age:.1f} s old: what moved since is no longer there.")
    said.append(f"{_capital(_left(state))}.")
    return VerbResult(ok=any(ok for _, ok in found), summary="\n".join(said))


async def zoom(ctx: VerbContext, p: ZoomParams) -> VerbResult:
    transport: Any = ctx.transport
    seen, last, name, u, v = _memory(ctx).shown, _memory(ctx).close_up, p.camera, p.u, p.v
    if seen is None:
        return VerbResult.fail(NO_PICTURE)
    if name == CLOSE_UP and last is not None:
        name = last.camera
        u, v = last.source(u, v)
    camera = seen.cameras.get(name)
    if camera is None:
        return _no_camera(p.camera, seen)
    width, height = _size(camera, None)
    if not (0 <= u < width and 0 <= v < height):
        return VerbResult.fail(
            f"[{p.u:g}, {p.v:g}] is outside the picture, which is {width} by {height}."
        )
    factor = round(p.factor)
    wide, high = width // factor, height // factor
    left = min(max(round(u - wide / 2), 0), width - wide)
    top = min(max(round(v - high / 2), 0), height - high)
    window = Window(name, left, top, wide, high, factor)
    transport.set_window(window)
    return VerbResult.success(f"{CLOSE_UP} is {_window_words(window)}: observe to see it.")


# ── the cards ────────────────────────────────────────────────────────────────────────────────

OBSERVE = (
    "Take a picture with every camera. Like locate, zoom and report_state it takes no time. Call "
    "it as robot_observe. For each picture it says which way +x and +y run in it and at which "
    "pixel the tool point falls. That pixel shows what is behind the point, not below it: "
    f"10 cm above a table, that is {BESIDE_CM} cm beside or more. For places use locate. Right "
    f"after zoom, with nothing moved in between, only {CLOSE_UP} comes."
)
LOCATE = (
    "Turn pixels of your last look into points (x, y, z) in metres, by the camera's depth. "
    f"camera is a picture's name, {CLOSE_UP} included; points is up to {MAX_POINTS} pixels [u, v], "
    "u to the right and v down from the top left corner. A point is on the surface seen there, "
    "and says nothing of the thing's middle, its far side or what is hidden. A pixel on an edge "
    "may belong to either side: the answer says so and gives the last pixel of the nearer side. "
    "Take widths from those. After a move the answer says how old the picture is."
)
ZOOM = (
    f"Enlarge part of a picture: the next observe brings it as {CLOSE_UP}. Give camera, the pixel "
    "u, v to centre on, and factor, 2 to 8. It comes with that one look."
)
REPORT_STATE = "The state line that ends every answer, and the instruction again."
MOVE_TOOL = (
    "Move the tool point in a straight line and wait until it arrives. It is midway between the "
    f"finger pads; the fingertips reach {TIPS_PAST} past it, and the pads are 2 cm wide. "
    f"Open, the hand is {TIPS_ACROSS_CM} cm wide at the tips and {HAND_ACROSS_CM} cm from "
    f"{HAND_BEHIND_CM} cm behind the point on. Behind the point {PALM_CM} cm of a thing fit in, "
    f"up to the palm. With under {SHALLOW_CM} cm in there it often slips out.\n"
    "x, y, z: metres, x forward from the robot's base, y to its left, z up.\n"
    "pitch, yaw, roll: degrees, which way the fingers point. pitch 90 is straight down, 0 is "
    "level, 45 halfway, over 90 leans back from the way yaw faces. Level, the wrist meets a table "
    f"with the point still {LEVEL_ABOVE_CM} cm above it; from pitch 30 on it gets to "
    f"{LEANING_ABOVE_CM} cm. The forearm, 20 to 40 cm behind a level hand, can hang "
    f"{FOREARM_UNDER_CM} cm lower than the point; from pitch 45 on it stays above. "
    "yaw is where the fingers face, seen from above: 0 forward, 90 left, "
    "-90 right. The pads close along a level line across that, straight down too: at yaw 0 from "
    "left and right, at yaw 90 from front and back. To grip something long across its narrow "
    "side, set yaw to the way its length runs, atan2(dy, dx) of two points along it. "
    "Straight down, yaw + 180 is the same grip: take the one nearer to the present yaw. roll "
    "twists the hand about its fingers: level, at 90 the pads close from above and below. "
    "roll + 180 is the same grip at any pitch.\n"
    'Whatever you leave out stays as it is: {"z": 0.3} goes straight up.\n'
    f"speed: the most it goes, {SPEED_MIN_M_S:g} to {SPEED_MAX_M_S:g} metres a second. Left out it "
    f"is {SPEED_M_S:g}, and {HOLDING_M_S:g} with something in the hand. Use 0.1 to 0.2 where the "
    "fingers, or what they hold, may touch something. A turn of 90 degrees takes about a second, "
    "so turn on the way and not on the spot.\n"
    "Where your looks show something in its straight way, an empty hand goes over that, up, across "
    "and down, and says so. Where that is not free either, or something stands where it is to end, "
    "nothing moves, and the answer says what it is and names a call that goes; so too with "
    "something in the hand. anyway: true goes straight regardless. What no look has shown nothing "
    "avoids, nor anything once the arm has met something, until you look again: hand, arm and what "
    "it holds sweep straight there. "
    f"Reached means measured, within {1000 * ARRIVED_M:.0f} mm and "
    f"{math.degrees(ARRIVED_RAD):.0f} degrees. The arm makes up for a weight in the hand, up to "
    f"{kinematics.LOAD_MAX_N / 10:.0f} kg, and the answer says about how much it carries. "
    "NOT reached says where it stopped: it holds there and tries nothing further. A move also ends "
    "where what the hand held is gone. A pose the arm "
    "cannot hold, or not get to in a straight line, is refused before anything moves, and the "
    "answer says what goes instead. Straight down the arm reaches 0.78 m from its base, 0.7 m at "
    "z 0.45, and 8 cm more with the fingers leaning 15 degrees outward. Nearer to level than "
    f"pitch 30 and under z {LEVEL_LOW_M:g}, keep yaw 40 to 90 degrees off the line from the base "
    "to the point: along it hardly any way leads that low. "
    f"To the start pose, {_named(START)}, the arm gets from everywhere, on a curve where no "
    "straight line leads there."
)
MOVE_TOOL_PATH = (
    f"Up to {MAX_WAYPOINTS} moves in one call: waypoints, each with move_tool's parameters, and "
    "grip, open or close, done on arrival. What a waypoint leaves out stays as in the one before, "
    "so one with grip alone grips on the spot. "
    "The arm stops at the last one and wherever it grips; any other it only passes, within "
    f"{100 * PASSED_M:.0f} cm. It ends at the first waypoint not reached, where a grip closes on "
    "nothing and where what the hand held is gone, and says which. Up to where it grips it is held "
    "against your looks first: with something in the way nothing moves, and the answer names the "
    "waypoint and a path that goes. anyway: true goes regardless."
)
GRIPPER = (
    "action open or close, and wait until the fingers stop. To pick up what is loose use take "
    "instead, which lifts it a little and says whether it came along. The answer gives the gap "
    "between the pads: 85 mm open, 2 mm closed on nothing. It says where the fingers stopped, not "
    "why: on the thing, an edge or the table, or on nothing, since they sometimes stick until the "
    "arm moves. A gap that is still there after a short lift proves that something that thick is "
    "between them, not what it is nor that it will hold. "
    "The hand draws back as they close, so that the tool point stays, within 1 cm, and the tips do "
    "not press on a table. For a low thing of any width close with the point "
    f"{CLOSE_ABOVE_CM:g} cm above the table."
)
WAIT = (
    f"Hold still while the scene goes on, up to {MAX_WAIT_S:g} seconds, for something to stop "
    "moving. Costs what you ask for."
)


def robolab_verbs() -> dict[str, Verb]:
    from roboglot_robolab.movements import MOVEMENTS

    running: list[Precondition] = [_episode_running]
    looks: tuple[tuple[str, str, Any, type[BaseModel], float], ...] = (
        ("observe", OBSERVE, observe, NoParams, LOOK_TIMEOUT_S),
        ("locate", LOCATE, locate, LocateParams, READ_TIMEOUT_S),
        ("zoom", ZOOM, zoom, ZoomParams, READ_TIMEOUT_S),
        ("report_state", REPORT_STATE, report_state, NoParams, READ_TIMEOUT_S),
        *((m.name, m.card, m.run, m.params, READ_TIMEOUT_S) for m in MOVEMENTS if m.looks),
    )
    moves: tuple[tuple[str, str, Any, type[BaseModel], float], ...] = (
        ("move_tool", MOVE_TOOL, move_tool, OneMoveParams, MOVE_TIMEOUT_S),
        ("move_tool_path", MOVE_TOOL_PATH, move_tool_path, MoveToolPathParams, MOVE_TIMEOUT_S),
        ("gripper", GRIPPER, gripper, GripperParams, MOVE_TIMEOUT_S),
        ("wait", WAIT, wait, WaitParams, MOVE_TIMEOUT_S),
        *((m.name, m.card, m.run, m.params, MOVE_TIMEOUT_S) for m in MOVEMENTS if not m.looks),
    )
    return {
        name: Verb(
            name,
            card,
            execute,
            params,
            timeout_s=timeout,
            preconditions=list(running),
            read_only=name in {look[0] for look in looks},
            core=name in ("observe", "report_state"),
        )
        for name, card, execute, params, timeout in (*looks, *moves)
    }


def cards(allowed: Container[str] | None = None) -> str:
    """Every tool as the pilot reads it in its prompt: the call, then the card. They are the words
    `robot_list_verbs` returns, without the JSON around them, which is as long again. With
    `allowed`, the verbs of a task contract, those alone."""
    return "\n\n".join(
        f"{_call(verb.name, verb.params)}\n{verb.description}"
        for verb in robolab_verbs().values()
        if allowed is None or verb.name in allowed
    )


def _call(name: str, params: type[BaseModel]) -> str:
    """The call, and in it what counts for a value that is left out, where the verb has one of its
    own: the pilot flies by it and has to know it, whether the card has room for it or not."""
    fields = []
    for key, field in params.model_fields.items():
        own = None if field.is_required() else field.default
        fields.append(key if own is None else f"{key}={json.dumps(own).removesuffix('.0')}")
    if params is MoveToolPathParams:
        fields[0] = f"waypoints: [{{{', '.join(Waypoint.model_fields)}}}, ...]"
    return f"{name} {{{', '.join(fields)}}}"
