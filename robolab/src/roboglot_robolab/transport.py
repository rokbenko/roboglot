"""The wire's client as a `RobotTransport`: Roboglot's end of `robolab`.

THE CONTRACT (lane A builds this; lane C's verbs and lane D's runner rely on it).

**Time is the simulator's.** `now()` is simulated seconds, and it passes only while a move plays,
so a pilot thinking costs no time and every budget counts what the benchmark counts. `sleep(s)`
holds the arm where it was last sent for that long. `heartbeat()` asks the far end's `status`,
which its wire answers even while a move plays, and never moves the clock.

**One episode per connection.** `connect()` says hello, waits for an episode to be running (up to
`EPISODE_WAIT_S` of wall time) and binds to its number. Whatever is sent afterwards names that
number, so nothing of this session can land in a later episode. A connection that drops is opened
again once and bound to the same episode, or fails.

**What a verb may use** on `ctx.transport`, all of it read-only but `send_intent`:

- `get_state()`: a `RobotState` with `t` the simulated seconds of the episode and these `extras`:

      tool          measured pose of base_link, [x, y, z, qw, qx, qy, qz], or None where unreadable
      commanded     the pose last sent, the same shape: where the next segment starts from
      closed        whether the gripper was last told to close
      gripper       its measured closure, 0 open to 1 closed, or None
      q             the seven joints, radians, or None
      time_limit_s, seconds_left   of the episode, simulated
      episode, over, instruction, action_space

- `look()`: every camera's picture with depth and calibration (`Seen`), now, no simulated time.
  Kept as `last_look`, which `locate` reads, since the pilot's pixels are of that picture.
- `get_frames()`: `look()` as the pictures the pilot sees, the primary first, and the close-up
  last while `window` is set.
- `window`: the close-up `zoom` asked for (`geometry.Window`), or None. The one thing a verb sets,
  through `set_window()`.
- `move_lock`: held by a verb from its first segment to its last.

**What moves the arm** is an intent, so the executor's gates, its brake and its record hold for
every step of it:

- `Intent(kind="pose", params={"tool": [7 numbers], "closed": bool, "steps": n})`: one straight
  segment of `n` control steps, 1 to `MAX_SEGMENT_STEPS`, from the pose last sent to `tool`, in
  equal strides (`geometry.segment`). A segment to where it already is holds for `n` steps. In the
  `joint` action space the transport turns the poses into joint targets (`farend/kinematics.py`).
- `Intent(kind="gripper", params={"open": bool, "steps": n})`: hold the pose, change the gripper.

The answer is an `Ack` once the segment has been played. It is refused, in words the pilot can act
on, when the episode is over (`EPISODE_OVER`), when the pose cannot be reached, or when the
parameters are not a segment. `stop()` sends nothing: between two segments the simulator stands
still, and a verb that is interrupted sends no more.

A verb plans its own path, speed and arrival out of these: nothing here retries, corrects or adds
a step nobody asked for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from roboglot_robolab.farend.wirecodec import Camera, State

MAX_SEGMENT_STEPS = 30
"""The most control steps one intent carries: two seconds at 15 Hz, which is the longest a brake
pressed in the middle of a segment waits for."""
EPISODE_WAIT_S = 600.0
"""How long `connect()` waits for the far end to have an episode running."""
EPISODE_OVER = (
    "the episode is over: nothing sent from here does anything. Write one closing sentence and "
    "call no more tools"
)
"""What every tool says once the episode has ended."""


@dataclass(frozen=True)
class Seen:
    """What `look()` returned: the pictures, and the reading they were taken at."""

    state: State
    cameras: dict[str, Camera] = field(default_factory=dict)
    """By name, in the far end's order."""
