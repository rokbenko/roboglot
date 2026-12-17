# ADR-0083: The SO-101's chain is a table of numbers in the tree, and the description it is read from stays out

**Status:** accepted, amended · **Date:** 2026-12-17 · Follows the asset rule in [CONTRIBUTING.md](../../CONTRIBUTING.md) and the reach the arm's `arms.py` reads off the maker's URDF ([the licences page](../reference/licenses.md)) · Not yet implemented: the table and the kinematics over it land in stage 1 of the merge ([ADR-0081](0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md))

**Amended 2026-12-17, later the same day:** MuJoCo is an extra of no package now, since the
bench's comparison is paused
([ADR-0082](0082-the-test-bench-is-the-real-backend-over-a-simulated-follower.md)). Only the
cross-check below uses MuJoCo, where someone installs it by hand, and the committed reference holds
the chain on CI as before.

## Context

CaaP's planner learns the arm from its description, in MuJoCo (`caap/kinematics.py` at CaaP's
commit `733c0ba`). It loads the description's file, reads the six joints and their ranges, the
`gripperframe` site and the `wrist_cam` camera, and asks MuJoCo for forward kinematics and a
Jacobian. The solver, the planner and the checks around them are numpy.

CaaP keeps that description in its own tree: MuJoCo Menagerie's `robotstudio_so101/so101.xml` at
Menagerie's commit `79a68d43`, under the Apache License 2.0, with the arm's meshes, unmodified, in
`assets/so101/` (its `SOURCE.md` says so).

Roboglot commits no upstream asset. CONTRIBUTING.md names meshes, CAD and MJCF among them:
Roboglot's licence position is that it redistributes none, and a public history does not forget.
0.34.0's arm simulator fetched the maker's description on its first run, and CI ran a stand-in
while a nightly job fetched the real one
([ADR-0047](0047-the-arms-simulator-runs-the-real-backend.md)). And Roboglot already reads numbers
off a description it does not carry: `REACH` in the arm's `arms.py` quotes four joint origins from
the maker's URDF, and [the licences page](../reference/licenses.md) says of that URDF that nothing
is vendored and nothing fetched, and that the numbers are Roboglot's arithmetic on it, cited as
facts.

## Decision

**The chain is a table of numbers in the tree.** It holds what the planner reads off the
description: where each joint sits on the link before it and which way it turns, how far each may
go, the gripper's site and the wrist camera. The decision put that at about 40 numbers, and the
table holds as many as the planner needs. They are read off the arm's upstream description, and
the table names its source beside them: the file, its commit and its licence. The kinematics are
numpy over the table, so the planner, the skills and the runner need neither MuJoCo nor the
description.

**Checked against MuJoCo where the description is, and against a committed reference on CI.** On
a machine that has the description, the table is cross-checked against MuJoCo loading that same
file. CI has neither the file nor a fetch of it, and holds the kinematics over the table to a
reference committed in the tree.

**The description never enters.** Neither the description's file nor its meshes enter the tree or
its history. Numbers read from it are not the asset, as the joint origins `arms.py` quotes are not.
The plain copy of CaaP
([ADR-0081](0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md))
leaves CaaP's `assets/so101/` behind.

**The table names which description.** CaaP's planner and simulator read Menagerie's file, and
CaaP's records were measured on it, so a table read from another description brings that
difference into the bench's comparison with them
([ADR-0082](0082-the-test-bench-is-the-real-backend-over-a-simulated-follower.md)).

ADR-0047 chose the maker's own MJCF, SO-ARM100's `Simulation/SO101/so101_new_calib_camera.xml`,
over Menagerie's file: the maker's joint names are LeRobot's motor names, and when that plan was
checked Menagerie's `wrist_roll` range disagreed with its actuator's control range. Menagerie's
changelog for the description, which CaaP keeps beside the file, says that range was fixed on
2026-09-27, the day ADR-0047 is dated, and CaaP's copy is pinned at a later commit, `79a68d43` of
2026-11-27, where the two ranges agree. So that reason no longer stands against the file CaaP
reads. `arms.py` reads the maker's URDF. Which description the table is read from, it says itself,
and its cross-check is made on that file.

## What was not chosen

- **A fetch at a pin, as 0.34.0 did.** It would cost about 708 lines for the fetch and its pin, 172
  for a stand-in and 69 for a nightly job, MuJoCo wherever a program runs, pull-request CI on a
  stand-in whose shape is not the arm's, and a new cache variable, since 0.34.0's two went with the
  simulators and the removal's guards refuse their names.
- **The description in the tree, even for one commit.** CONTRIBUTING.md refuses it, and a public
  history does not forget.

## Consequences

- Only the bench and the cross-check use MuJoCo, and MuJoCo is an extra of `roboglot-caap` alone
  ([ADR-0082](0082-the-test-bench-is-the-real-backend-over-a-simulated-follower.md)). The arm's
  side fetches nothing, and every test runs offline, as CONTRIBUTING.md asks of every test.
- The table is the arm's shape, not how the arm's degrees map onto it. CaaP's config maps them one
  to one, every sign 1 and every offset 0, with a note that the map is still to be verified
  (`config/so101.yaml` at `733c0ba`). Nothing here settles it.
- The table holds the commit it was read at, so a description that changes upstream changes
  nothing here until the table is read again.
- The decisions here are Rok's, made on 2026-12-17 or in the plan he approved that day, and are
  his to change.
