"""The template `roboglot caap cell new` writes: every field of a cell, each value that is measured
on the arm left empty, and above it a line on how to read it there.

The comments are the template's whole instructions, so a person at the arm needs nothing else
open: which `roboglot drive` call reads a value, which way a joint has to turn for its sign to be
1, and where the arm's travel is printed. Its numbers come from the chain and from Roboglot's own
limits, so the template says what this roboglot-caap checks.
"""

from __future__ import annotations

import string
from pathlib import Path

from roboglot_caap.cell.read import (
    PAN_AXIS_X_M,
    POCKET_M,
    RUNNER_RATE_HZ,
    SAFE_X_M,
    VERSION,
    CellError,
    Problem,
    arm_registry,
    cap_speed,
    cell_path,
)

TURNS = {
    "shoulder_pan": "turns the arm clockwise seen from above, to its right",
    "shoulder_lift": "turns the upper arm counter-clockwise seen from the arm's left side",
    "elbow_flex": "turns the forearm counter-clockwise seen from the arm's left side",
    "wrist_flex": "turns the wrist counter-clockwise seen from the arm's left side",
    "wrist_roll": "turns the jaws counter-clockwise seen from behind them",
}
"""Which way the chain turns each arm joint for a positive angle, in words a person checks on the
arm, as the template says them: a joint whose reading grows the same way has a sign of 1.
tests/test_caap_cell.py holds each against the chain's axes."""

TEMPLATE = string.Template(
    """\
# The cell of $robot: where everything on the arm and on its table is, for roboglot-caap.
# Fill it in at the arm, in `roboglot drive --robot $robot`, where move_joints(...) moves the
# arm and report_state() prints its joints. `roboglot caap cell show --robot $robot` checks it
# and says what is still to fill in. Nothing writes to this file but you.
#
# Joints are in degrees as report_state() prints them, the gripper 0 (closed) to 100 (open).
# Places are in metres from the base's origin, on the table $behind_mm mm behind the shoulder's
# turning axis (measure from the axis and add $behind_m to x): x forward, y to the arm's left,
# z up.
version: $version
robot: $robot

# home is where go_home() takes the arm and a check plays a program from first, before it plays
# it from the arm's rest pose, where a run starts it, and look where look() looks from: move the
# arm there and copy all six joints from report_state().
poses:
  home:
    shoulder_pan:
    shoulder_lift:
    elbow_flex:
    wrist_flex:
    wrist_roll:
    gripper:
  look:
    shoulder_pan:
    shoulder_lift:
    elbow_flex:
    wrist_flex:
    wrist_roll:
    gripper:

# Places on the table: lower the jaws until their tip touches the table there, and copy the five
# arm joints from report_state(); cell show gives each its x, y and z by the chain. object_m is
# the side of the cube a dry run stands there, in metres by a ruler, and a cube that is turned
# takes a line of its own, yaw_deg: its turn in degrees.
spots:
  cube:
    joints:
      shoulder_pan:
      shoulder_lift:
      elbow_flex:
      wrist_flex:
      wrist_roll:
    object_m:
  bowl:
    joints:
      shoulder_pan:
      shoulder_lift:
      elbow_flex:
      wrist_flex:
      wrist_roll:

# The spot look() and detect_cube() answer with, since no camera finds the cube yet.
detect: cube

# The bowl: the spot it stands on, its width inside its walls along x and along y, and how high
# its walls stand, in metres by a ruler. For a table with no bowl, delete this block and its spot.
bowl:
  spot: bowl
  # [along x, along y]
  inner_m:
  wall_h_m:

# How far round from the yaw a program asks for the jaws may end, where the wrist turns less: 180
# for any object, as jaws turned half a turn close on the same two faces; 90 for one square or
# round seen from above; 360 where the side the jaws or the camera come from matters. Left out,
# it is 180.
yaw_period_deg: 180

# The planner's top speeds at $rate sends a second. Measure a joint's in roboglot drive: step it
# about 30 degrees with move_joints(..., duration_s=0.2), the shortest move it takes. Its speed is
# the degrees from report_state() before the call to the reading its result gives, over the
# seconds from the call's started line to its ended line in the session's transcript.jsonl, under
# runs/. Neither may pass the $cap a second that Roboglot's step cap allows at that rate.
speeds:
  # degrees a second: the slowest arm joint's, since one speed holds for all five
  arm_deg_s:
  # the gripper's 0 to 100 a second
  gripper_per_s:

# Between each arm joint's reading and the chain: chain angle = sign * reading + offset_deg.
# sign is 1 where a positive move_joints step turns the joint as the line above it says, else -1.
# offset_deg is what cell show fits from three marks or more, or 0 to take the chain as it is.
chain:
  shoulder_pan:
    # 1 if a positive step $shoulder_pan
    sign:
    offset_deg:
  shoulder_lift:
    # 1 if a positive step $shoulder_lift
    sign:
    offset_deg:
  elbow_flex:
    # 1 if a positive step $elbow_flex
    sign:
    offset_deg:
  wrist_flex:
    # 1 if a positive step $wrist_flex
    sign:
    offset_deg:
  wrist_roll:
    # 1 if a positive step $wrist_roll
    sign:
    offset_deg:

# The jaws' tip from the gripper's site, [x, y, z] in metres in the site's frame: x toward the
# tips, z the way the jaws close. CaaP's arm runs of 2 December 2026 used [-0.033, 0.0, 0.0].
tool_offset_m:

# Each joint's [low, high] as the arm's calibration allows it: the joint_range_deg row that
# `roboglot doctor --robot $robot` prints, which connects to the arm. The row's whole {...} may
# stand after travel: in place of the six lines below it.
travel:
  shoulder_pan:
  shoulder_lift:
  elbow_flex:
  wrist_flex:
  wrist_roll:
  gripper:

# The box every waypoint of a plan stays inside, [low, high] in metres: the way to a plan's first
# waypoint and a move to a pose are not held to it. x starts in front of the shoulder's
# turning axis, past $behind_m, and well off the base, as the planner never checks the arm against
# itself. In CaaP's arm model the arm touched itself at some wrist angles for tool points up to
# x = 0.18 m, and nowhere from 0.19 to 0.30. So $safe_x is x's safe low end, as in
# x: [$safe_x, 0.30], and a lower one is your own judgement at the arm. The low end of z is the
# lowest the jaws' pocket may go, at least $pocket_mm mm above the table the spots put, as the tip
# can be that far below the pocket. CaaP's box, never checked on a table: x [0.08, 0.35],
# y [-0.25, 0.25], z [0.01, 0.30].
workspace:
  x:
  y:
  z:

# Points on the table measured with a ruler from the base's origin, and the five arm joints read
# with the jaws' tip on each: cell show fits the chain's offsets from three or more, spread near
# and far, left and right. One looks like this:
#   m1:
#     x_m: 0.25
#     y_m: 0.05
#     joints: {shoulder_pan: 0, shoulder_lift: 0, elbow_flex: 0, wrist_flex: 0, wrist_roll: 0}
marks:
"""
)
"""The template's text, with `$robot` and the numbers the chain and Roboglot's limits give still
to fill in (`template`)."""


def template(robot: str) -> str:
    """The template for `robot`'s cell, as `new_cell` writes it."""
    return TEMPLATE.substitute(
        robot=robot,
        version=VERSION,
        behind_mm=f"{PAN_AXIS_X_M * 1000:.1f}",
        behind_m=f"{PAN_AXIS_X_M:.4f}",
        pocket_mm=f"{POCKET_M * 1000:.1f}",
        safe_x=f"{SAFE_X_M:g}",
        rate=f"{RUNNER_RATE_HZ:g}",
        cap=f"{cap_speed():g}",
        **TURNS,
    )


def new_cell(robot: str, *, registry_dir: str | Path | None = None) -> Path:
    """Write the template for `robot`'s cell, once the registry has said `robot` is an SO-101 on
    `lerobot:real`, and say where. A cell that is there already is a `CellError`: it holds what a
    person measured, and nothing writes over that."""
    registry = arm_registry(robot, registry_dir)
    path = cell_path(robot, registry)
    text = template(robot)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # "x" refuses a file that is there in the same call that would write it, and newline=""
        # keeps the template's line ends LF on Windows too
        with open(path, "x", encoding="utf-8", newline="") as out:
            out.write(text)
    except FileExistsError as e:
        raise CellError(
            path,
            [
                Problem(
                    "",
                    f"{robot} has a cell already, and roboglot caap cell new writes over none: "
                    f"roboglot caap cell show --robot {robot} checks it",
                )
            ],
            robot=robot,
        ) from e
    except OSError as e:
        raise CellError(path, [Problem("", f"cannot be written: {e}")], robot=robot) from e
    return path
