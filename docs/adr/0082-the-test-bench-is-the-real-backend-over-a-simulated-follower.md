# ADR-0082: The test bench is the arm's real backend over a simulated follower, in roboglot-caap alone, and is held to CaaP's simulator first

**Status:** accepted, amended · **Date:** 2026-12-17 · Follows [ADR-0047](0047-the-arms-simulator-runs-the-real-backend.md), superseded, whose simulator ran the real backend too, and the removal of every robot simulator in 0.35.0, whose guards stay · Not yet implemented: the bench lands in stage 1 of the merge ([ADR-0081](0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md))

**Amended 2026-12-17, later the same day:** the comparison below is paused, and MuJoCo with it.
Rok cut the merge to programs a person writes and runs on the arm
([ADR-0081](0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md)), and
the comparison is there for programs a loop wrote, which wait with that loop. Its design stands
for when the benchmarks resume. Built now is a dry run: the same real backend over a simulated
follower on a clock that steps the world, with no MuJoCo. On CaaP's cube task its world keeps
CaaP's cube, bowl, rule for a held cube and judge, and lets a released cube fall straight down by a
rule. On any other task it takes its objects from the arm's cell, one at each named spot, which
the attach rule lets the jaws hold, and a bowl where the cell names one. A program passes when it
ends with "done", with no time-out and no error, and on the cube task with the cube in the bowl as
well; whether another task succeeded is for the person at the arm to judge. The arm is served a
program only after the same file passed a dry run for that arm's cell. The dry run is held to
CaaP's records on four placements of the seed program, 100, 104, 126 and 139, at the settings
below: 10 sends a second, CaaP's servo, a cap of 60 a send and CaaP's draws in CaaP's order. A
planned move has to reach its target at Roboglot's default cap of 5 as well.

## Context

CaaP tests a program in a MuJoCo simulator of its own, `SimBackend` in `caap/backend_sim.py` at
CaaP's commit `733c0ba`. It is one of CaaP's two robot backends, beside its real one, so its skills
drive it as they drive the arm. Its docstring says how near the arm it is:

- **servos:** the description's position servos are far stiffer than the arm's, so a goal reaches
  them through a first-order lag and a speed limit, 0.08 s and 240 degrees a second in CaaP's
  `config/so101.yaml`
- **grasp:** closing the jaws with the cube inside their pocket attaches it, opening releases it,
  and a released cube is a free body that lands through ordinary contacts
- **the arm** never collides with the table, the bowl or the cube
- **camera:** `detect_cube` projects the cube's true place through the wrist camera at the look
  pose, with pixel noise, a jitter of that pose and a bias held for the episode.

Its scene is the arm's description, with a table, a bowl and a cube built of boxes at run time. It
renders the wrist camera too, and `detect_cube` never looks at that picture.

Roboglot had simulators until 0.35.0. ADR-0047's, `lerobot:mujoco`, was the arm's real backend
with a MuJoCo follower and camera under it, reached with `--robot`. The CHANGELOG says of 0.35.0
that every robot simulator is gone and each adapter's first backend is its mock, and that the
removal had no release of warning, at the project owner's word. ADR-0047's note of 2026-11-15 says
`lerobot:mujoco` went with every other simulator. No record says why, and this one does not guess.

What the removal left is what a bench needs:

- **The real backend takes from outside what ADR-0047's subclass replaced.** `LeRobotReal` is
  built with `robot=` for the follower, `camera_objects=` for the cameras, `clock=`, and
  `policy=` for a runner in the same process.
- **`lerobot:mock` is that class over a `FakeFollower`,** on a `MockClock` that moves only when
  something sleeps on it, with a scripted policy of its own. It refuses a policy server.
- **The removal's guards.** `tests/test_removed.py` refuses `lerobot:mujoco` and every other
  removed simulator at `--robot`, and `tests/test_docs.py` refuses the removed spellings, the arm's
  `sim` extra among them, on every living page and in the code.

A program reaches the arm through the real backend, its cap and the rules of its policy loop, and
CaaP's simulator ran none of them.

## Decision

**A library, not a backend.** The bench builds the arm's real backend, `LeRobotReal`, with three
things handed in:

- **a simulated follower** as `robot`: a `FakeFollower` subclass with a servo lag and a rate
  limit. It changes only how a goal lands, so the arm's cap is still counted from the follower's
  reading.
- **a clock that steps the world,** of the kind `MockClock` is.
- **the program runner** as `policy`.

The world keeps CaaP's placements, its attach rule and its judge. An episode's result is read from
the runner's own record and the world's truth, never from the segment's ending alone, since
`manipulate` is ok on `time` and on `stall`.

**In roboglot-caap alone.** The bench is never a `--robot` backend, the arm's package gains no
simulator extra, and every guard the 0.35.0 removal left stays as it is.

**MuJoCo for the cube's fall.** MuJoCo is in the bench from the start, as an extra of
`roboglot-caap` and of no other package. Its scene is a table, a cube and a bowl built of plain
boxes, as CaaP builds them. The arm is not in it: its pose comes from the chain
([ADR-0083](0083-the-arms-chain-is-a-table-of-numbers-and-its-description-stays-out.md)), and it
collides with nothing. What MuJoCo decides is where a cube the jaws let go of comes to rest.

**Where the bench lets the arm go further than CaaP's simulator did.** In CaaP's simulator the arm
never touched the table, the bowl or the cube, and in the 200 held-out episodes it never touched
itself. But near the base, at some wrist angles, the description CaaP uses lets the wrist camera's
mount meet the shoulder and the upper arm, and CaaP's simulator stopped the arm at such poses, up
to 92 mm short. The bench has no link geometry, so it will not stop the arm there.

**It does not test the camera path.** Detection in the bench is the cube's true place with noise,
as in CaaP's simulator. So the bench tests motion, the loop's rules and the cap, and says nothing
about finding the cube on the arm.

**Held to CaaP's simulator before anything is built on it.** The bench first runs the four frozen
programs: CaaP's seed program, written outside the loop, and the programs the loops ended with for
Nemotron 3.5 Super VL at its default reasoning, for the same LLM with its reasoning off, and for
Claude Sonnet 5.5. It runs them on the 50 placements CaaP held out, seeds 100 to 149, at settings
written down before the first run and never changed after a result:

- 10 sends a second
- the planner's limit at CaaP's 60 degrees a second, its `vmax_deg_s` of 120 at a speed scale of 0.5
- CaaP's servo: a first-order lag of 0.08 s on steps of 20 ms, then a limit of 240 degrees a
  second for the arm and 720 a second for the jaws, 1.6 times the 450 its skills move them at
- the bench's `max_step_deg` at 60
- CaaP's random draws, in CaaP's order (below).

CaaP's records hold 49, 45, 41 and 45 of 50. At most 2 of each file's 50 verdicts may differ from
CaaP's, each difference explained from both records, and nothing is tuned to meet that.

**The cap is set to clear the lead, not the speed.** The cap counts from the reading, and the
reading lags the goal, so what a send has to clear is how far its goal leads the reading. CaaP's
servo, simulated with a CaaP plan sent at 10 a second, puts that lead at its peak at 6.0, 7.7 and
8.2 degrees for moves of the arm of 10, 30 and 90 degrees at 60 degrees a second, and at about 51
for a full close of the jaws at 450 a second, on their scale of 0 to 100. At 10 a send the cap
would cut the jaws 12 times and stretch the close to about 1.6 s, and at 45 it would still cut
them once. So at 60 the cap cuts no move of CaaP's, as in CaaP's simulator, which had no step cap.

The run's record counts the sends the cap cut, and the count must be 0: a count above 0 means the
run was not at CaaP's speed, and is a finding.

**CaaP's random draws, in CaaP's order.** The bench draws the numbers CaaP's simulator drew, in
the order it drew them:

- `reset(seed)` draws from numpy's `default_rng(seed)`: the cube's x and y, uniform in the spawn
  region, its yaw, uniform over a full turn, then the detection's bias, two values uniform within
  5 mm.
- The episode's noise comes from a second generator, `default_rng(seed + 104729)`. It draws five
  jitter values, uniform within 1 degree, on each fresh arrival of the reading within 3 degrees of
  the look pose, which is checked on every 20 ms step of the world.
- Per detection it draws a normal noise of 2 px on u and on v once the projection succeeds, then
  a normal noise of 1 degree on the yaw once (u, v) lies at least 10 px inside the image.

A detection projects the cube with the camera at the reading plus the jitter, back-projects it with
the nominal camera at the look pose, then adds the bias. The draws decide the bar. In CaaP's
records the program Nemotron 3.5 Super VL ended with at its default reasoning fails exactly where
its first detection is off by more than about 9 mm: its 5 failures by 9.4 mm or more, every
success by 8.2 mm or less. The records' logs show that for 44 of the 45 successes. Placement 113's
record keeps only the last 12 lines of its log, which leave out its first look, and a re-run of it
in CaaP's simulator found one detection, 2.6 mm off. With other draws other placements cross that
line, so a bench could match each file's count of successes and still differ on most of the
failing placements.

**The detections are checked before the comparison.** CaaP's detections per placement, each
`detect_cube`'s x, y and yaw with the reading at the call, are captured once from a run of CaaP's
own simulator that reproduces all 200 of its records. The bench's world is held to them.

**A second run is measured, not gated.** The same four run again at Roboglot's own default cap,
`max_step_deg` 5, with a lag that fits the one move measured on Rok's arm: 0.1 s, for
[E114](../examples/lerobot/e114/README.md)'s 30 degrees a second at 9.2 sends a second, 3.3 of the
5 degrees a send allowed. At 5 degrees a send the ceiling is 50 degrees a second, under the
planner's 60. This run is where the cap's own effect shows. What it finds is reported, and gates
nothing.

**A command, and a handful in the suite.** The whole comparison is a command, run when the bench,
the runner or the skills change, and not part of the suite CI runs on every job. The suite runs a
handful of placements whose endings are known.

## What was not chosen

- **A rule in place of MuJoCo,** that a cube let go over the bowl lands in it. There would be no
  MuJoCo at all, but the rule would have to be checked against CaaP's simulator placement by
  placement.
- **A backend under `--robot`,** as `lerobot:mujoco` was. The removal's guards refuse one, and the
  bench needs none: it hands the real backend what it needs in one process.
- **Either simulator as it was.** 0.34.0's arm simulator was 5,265 lines in 11 files, and it
  fetched the arm's description at run time, where the bench needs no file of the arm's. CaaP's
  `SimBackend` is a backend of CaaP's own, beside its real one, and not a follower Roboglot's
  backend can drive.
- **A rendered camera.** It needs the arm's meshes, which stay out of the tree, and a GL context.

## Consequences

- A program runs in a sandboxed child in the bench too, and the host refuses to start one where a
  cap cannot be set ([ADR-0084](0084-code-an-llm-wrote-runs-only-in-a-sandboxed-child.md)). The
  seed program runs where the caps hold, as every program does. The programs the loops ended with
  were written by an LLM, so on each system the comparison waits until that system's caps are
  proven on CI, and so does any placement in the suite that runs one of them.
- A pass in the bench says nothing about finding the cube, and it is not a run on the arm.
- The comparison's settings and CaaP's records are what the bench answers to. When the bench, the
  runner or the skills change, the command runs again.
- The decisions here are Rok's, made on 2026-12-17 or in the plan he approved that day, and are
  his to change. The cap of 60 a send, the random draws and the check of the detections went into
  the comparison's settings later that day, before any run.
