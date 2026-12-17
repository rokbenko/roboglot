"""The dry run: a program played through Roboglot's real arm backend over a simulated SO-101 arm
and table, on a clock that steps the world, so a person can try a program before the arm.

It is ADR-0082's dry run, built in place of CaaP's own simulator (caap/backend_sim.py and
caap/sim_runner.py at 733c0ba, which are not copied) from Roboglot's own test doubles and CaaP's
rules, with no MuJoCo:

- `follower`: the arm package's `FakeFollower` with CaaP's servo under it, a lag and a rate
  limit, so the step cap is counted from a reading that trails its goal. It counts the sends the
  cap cut.
- `clock`: the mock's kind of clock, time that passes only when the policy loop sleeps on it,
  with the world stepped in steps of 20 ms inside each sleep.
- `world`: the table, built from a `Scene`: its items, a bowl or none, the wrist camera, CaaP's
  attach rule and judge of the bowl, and a rule for where an item let go of comes to rest, where
  MuJoCo's contacts decided it. Its docstring says what each part keeps of CaaP's simulator and
  what it leaves out.
- `cube`: CaaP's cube task as one scene, placed by CaaP's draws in CaaP's order, and its judge.
- `episode`: the backend connected over all of that, one `manipulate` segment, and the record
  of how it ended, with every answer of the runner timed on the wall.

The world is the senses a program's skills read: a detection, whether the cube is in the bowl,
and whether it is held. A scene built from the arm's cell comes with the cell, through
`Settings.scene`.
"""

from __future__ import annotations

from roboglot_caap.so101.dryrun.clock import WorldClock
from roboglot_caap.so101.dryrun.cube import cube_scene, judge_cube
from roboglot_caap.so101.dryrun.episode import (
    DryRunRecord,
    ProgramOutcome,
    Settings,
    TimedRunner,
    dry_run,
    program_hash,
    run_episode,
)
from roboglot_caap.so101.dryrun.follower import Servo, SimulatedFollower
from roboglot_caap.so101.dryrun.world import Bowl, Grasp, Item, Scene, Sight, World

__all__ = [
    "Bowl",
    "DryRunRecord",
    "Grasp",
    "Item",
    "ProgramOutcome",
    "Scene",
    "Servo",
    "Settings",
    "Sight",
    "SimulatedFollower",
    "TimedRunner",
    "World",
    "WorldClock",
    "cube_scene",
    "dry_run",
    "judge_cube",
    "program_hash",
    "run_episode",
]
