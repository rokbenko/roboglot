# Roboglot's AlohaMini host

Run this on the robot **instead of** upstream's own host, if you want the arms to work.

## Why it exists

Upstream's `AlohaMini.configure()` calls `disable_torque()` on both arm buses, and both of its
`enable_torque()` calls are commented out. Nothing else in the driver turns torque back on: the
only `Torque_Enable` write in the whole package is a zero inside `lift_axis.home()`, and
neither `configure_motors` nor `write_calibration` touches it.

So on a stock host the arms are limp. A joint command moves nothing, and a stop could not hold
them even if it wanted to. Roboglot will not pretend otherwise: without this wrapper it refuses
`move_joints`, `gripper` and `home_arms` and says why. The base, the lift and `stop` work either
way.

## What it does

It wraps upstream's own host loop rather than reimplementing it, because that loop reads the
cameras, the motor currents and the over-current trip, and a transcribed copy would drift.
Three things happen around it:

1. **Arm torque is enabled after connect**, on both buses.
2. **The lift is stopped once, immediately, before any torque.** `home()` runs during connect,
   drives the lift down at full speed, and the write that would zero that register afterwards is
   commented out upstream. Until something writes a zero, the lift is still travelling. It shares
   the left arm bus, so its zero goes out before either arm bus is energised. If that write
   fails, nothing is energised and the host stops with the error.
3. **Every observation gains three fields** so Roboglot can tell this host from a stock one:
   `roboglot_arm_torque`, `roboglot_calibrated` and `roboglot_host_version`. Whether the robot is
   calibrated is asked of its motors once, with the first: upstream's `is_calibrated` reads three
   registers of every motor, which is 54 reads of the serial bus on a robot of eighteen.

## Running it

It needs upstream installed on the robot, in upstream's own environment, at the commit Roboglot
read:

```bash
git clone https://github.com/liyiteng/lerobot_alohamini
cd lerobot_alohamini
git checkout 92b05d1a3978577fa87f84f6ed0f17beed8e4c8b
pip install -e ".[all]"
```

A robot on an older commit, back to `ab4462b` of 2026-07-24, works with Roboglot as well, and its
lift is stopped by another message, which
[the adapter's page](../../docs/adapters/alohamini/README.md) says more of. Neither has been run
on a robot by us.

A robot running an earlier release's wrapper replaces it as
[docs/guides/upgrading.md](../../docs/guides/upgrading.md#the-alohamini) says. Then, from that
environment, with this file wherever you like:

```bash
python roboglot_alohamini_host.py --robot_model alohamini2 --bind 127.0.0.1
```

Upstream's host binds its sockets on every address the robot has, and nothing on its wire says
who is speaking, so anything that can reach the robot's ports can drive it. Started that way,
which is what it does with no `--bind`, the wrapper refuses:

```text
Roboglot alohamini host: refusing to bind every address (*): it is not a loopback address, and upstream's host takes commands that drive this robot's wheels, lift and arms, and answers with what its cameras see, with no authentication and no way to add any, from anything that can reach it. Pass --bind 127.0.0.1 and reach it with ssh -L, or pass --allow-no-token to serve it there on purpose.
```

`--bind 127.0.0.1` keeps upstream's two sockets to the robot itself, and the camera stream's that
its `--camera-stream` starts, though upstream's log line for that one still says `tcp://*`. Reach
them from your computer through an ssh tunnel, and give Roboglot no `--address`, since
`127.0.0.1` is where it looks:

```bash
ssh -N -L 5555:127.0.0.1:5555 -L 5556:127.0.0.1:5556 you@your-robot
```

`--allow-no-token` starts it on every address, as upstream's own host does, on purpose, and says
so as it starts. Every other argument is passed straight through to upstream's host, so
`--no_follower` and `--profile_timing` work as they always did. `--check` installs the wrappers
and exits, whatever the address, which is a quick way to confirm the imports resolve before you
power the arms.

Roboglot reads a reply of at most 38,373,376 bytes, six cameras' 1080p frames at their raw size,
as many cameras as an `alohamini2edu` has, and refuses a larger one, saying so. If it does, make
the cameras in upstream's config on the robot fewer or smaller.

## Rules this file lives by

- **It never imports Roboglot.** Roboglot's dependencies do not belong on a robot, and a test
  enforces this by reading the file.
- **It ships in the sdist and never in the wheel**, so `packages` stays `["roboglot"]`.
- **It is testable with no hardware.** The two functions that do the work take any object with
  the right attributes, so `tests/test_alohamini_host_wrapper.py` drives them with fakes.

## Safety

Enabling torque makes the arms hold their last commanded position. If an arm is somewhere awkward
when you start this, it will stay there rather than sag, which is usually what you want and
occasionally a surprise. Support anything heavy before you start it.

Remember that upstream's `disconnect()` disables torque again, so a loaded arm falls when the host
exits. The host also exits by itself after 6000 seconds and after an over-current of a wheel or the
lift that lasts. An arm's over-current does not end it: a joint that strains and makes no headway,
against something or under a load too heavy for it, is held where it reads until it is sent back
the other way or the host restarts.

A second after the last command it took, upstream's host sends every arm joint to where it reads,
the grippers among them. Roboglot sends commands only while a verb runs, so a hand it closed on
something is not told to squeeze any more a second later. Let it hold nothing that matters until
you have seen what it does then
([the checklist](../../docs/adapters/alohamini/hardware-checklist.md), step 11).
