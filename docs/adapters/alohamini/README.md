# AlohaMini

Two follower arms on a motorised vertical lift, on a three-omniwheel holonomic base. Despite
the name it is architecturally much closer to a LeKiwi than to an ALOHA: its own bill of
materials says so. It is Roboglot's second bimanual body and its first with a lift.

**Nothing here has ever run on a robot.**

* **Upstream.** [liyiteng/lerobot_alohamini](https://github.com/liyiteng/lerobot_alohamini),
  Apache-2.0, pinned at
  [`92b05d1`](https://github.com/liyiteng/lerobot_alohamini/tree/92b05d1a3978577fa87f84f6ed0f17beed8e4c8b)
  (`main`, 2026-12-17; read 2026-12-18).
* **The hardware repository** [liyiteng/AlohaMini](https://github.com/liyiteng/AlohaMini)
  (`17c6a98d`) holds the CAD and the BOM and no software Roboglot uses.
* **Every name Roboglot spells** lives in
  [`adapters/alohamini/src/roboglot_alohamini/upstream_api.py`](../../../adapters/alohamini/src/roboglot_alohamini/upstream_api.py).

> [!NOTE]
> **Which host to run on the robot.** The one at the pin, upstream's `main` as Roboglot read it:
>
> ```bash
> git -C lerobot_alohamini checkout 92b05d1a3978577fa87f84f6ed0f17beed8e4c8b
> ```
>
> Roboglot speaks to two kinds of host, and tells them apart by itself.
>
> * **Since
>   [`9e5eb5a`](https://github.com/liyiteng/lerobot_alohamini/commit/9e5eb5a887ccdbe44817c2f70eddb9d8c8a47607)
>   (2026-09-11)** the host checks a command whole, takes one client's at a time, and stops the lift
>   only by a height. [The stop below](#the-stop-which-is-the-whole-difficulty) is another one there.
> * **A robot still on an older commit,** back to `ab4462b` of 2026-07-24, is spoken to as it always
>   was.
> * **Upstream's newest release, v0.6.0,** is older still. Its host sends its observations unasked,
>   which Roboglot cannot read, so a connect to it fails.

```bash
uv pip install 'roboglot[alohamini]'    # Roboglot's own adapter package, plus pyzmq

# offline
roboglot run alohamini-lookout --robot alohamini:mock --llm fake

# a real robot, once Roboglot's host runs on its Raspberry Pi with --allow-no-token
roboglot run alohamini-lookout --robot alohamini:zmq --address tcp://192.168.1.50:5555

# or with --bind 127.0.0.1 there, through an ssh tunnel, which is where Roboglot looks
roboglot run alohamini-lookout --robot alohamini:zmq
```

## Backends

| `--robot` | What it is | Status |
|---|---|---|
| `alohamini:mock` | base, lift and arms in memory, with a synthetic camera | ✅ every verb runs offline in the test suite |
| `alohamini:zmq` | the real robot, over the ZeroMQ host it ships | 🧪 wire format VERIFIED at the pin, exercised against a fake host over loopback, **never run on a robot** |

## Why Roboglot does not import it

The software repository is **a fork of LeRobot that calls itself `lerobot`**. It is not
published to PyPI, so it installs only from a 133 MB git clone, on Python 3.12, pulling torch,
under a distribution name that collides with HuggingFace's own package. That is not a
dependency Roboglot can express at all.

It does ship a network API, so Roboglot speaks that. `roboglot[alohamini]` is `roboglot-alohamini`,
Roboglot's own Apache-2.0 adapter package, plus `pyzmq` and nothing else. Speaking the wire also buys
something importing would not. Upstream's own client discards the host's `_images` list and trusts
its own config instead, and its `robot_model` default disagrees with the host's. Reading the wire
makes both impossible to get wrong.

**Nothing authenticates this wire.** Upstream's host binds its two ZeroMQ ports on every address the
robot has and accepts whatever arrives. There is no handshake, no token and no `--token` here,
because Roboglot is a client of someone else's protocol rather than the author of one. Anything that
can reach the port can drive the robot. A host from 2026-09-11 on takes commands from one client at
a time, by a name each client gives itself, which keeps two drivers apart and keeps nobody out.

So [Roboglot's host](#the-arms-are-limp-and-that-is-upstreams-own-state) refuses to start on every
address unless `--allow-no-token` says it is on purpose, and its `--bind 127.0.0.1` keeps the ports
to the robot, for an ssh tunnel.

## What this robot cannot do

- **`say`: there is no speaker.** Nothing in the driver produces audio, so the `sound` intent is not
  declared and `say` does not exist here.
- **`gaze`: there is no head.** No pan, no tilt, nothing. `search_scan` turns the whole base.
- **A battery reading.** Nothing reports one, so `battery_percent` is always `None` and a
  "battery below N%" abort can never fire on this robot.
- **A position.** The observation carries `x.vel`, `y.vel` and `theta.vel` and no pose at all,
  so `go_to` closes the loop on the camera alone and a lost target has no fallback.

Its datasheet, which the pilot is shown and told to judge a task against before anything moves ([reference/manifest-spec.md](../../reference/manifest-spec.md)):

| | |
|---|---|
| Actuated joints | 14 (official: the AlohaMini2 README; six joints and a gripper per arm; the lift and the base are on top of that) |
| Payload | 1 kg (official: the AlohaMini2 README; per arm) |
| Reach | 0.52 m (official: the AlohaMini2 README) |
| Not published | mass, height, endurance |

And what it cannot do whatever the task says, which is the half a refusal usually turns on, in the words the pilot is shown:

- hold more than 1 kg in one hand
- reach further than about half a metre from an arm's base
- see depth: five colour cameras, no depth sensor and no lidar

A figure nobody published is listed as not published, and the pilot is told to answer `uncertain` and name it, rather than guess, where a task turns on it. A `.glot` file can correct any of it for the build in front of you ([reference/glot-spec.md](../../reference/glot-spec.md)).

## The arms are limp, and that is upstream's own state

`configure()` calls `disable_torque()` on both arm buses, and **both of its `enable_torque()` calls
are commented out**. Nothing else in the driver turns torque on. The only `Torque_Enable` write in
the whole package is a zero inside `lift_axis.home()`, and neither `configure_motors` nor
`write_calibration` touches it. So on a stock host a joint command moves nothing, and a stop could
not hold an arm even if it wanted to.

Roboglot ships
[`bridge/alohamini/roboglot_alohamini_host.py`](../../../bridge/alohamini/roboglot_alohamini_host.py),
a small wrapper. It runs upstream's own host loop with the lift stopped and then torque enabled, and
adds three `roboglot_` fields to every observation. A robot running an earlier release's wrapper
replaces it as [guides/upgrading.md](../../guides/upgrading.md#the-alohamini) says. Run it
**instead of** upstream's host:

```bash
# on the robot, in upstream's environment
python roboglot_alohamini_host.py --robot_model alohamini2 --bind 127.0.0.1

# on your computer, which Roboglot then reaches the robot from at 127.0.0.1
ssh -N -L 5555:127.0.0.1:5555 -L 5556:127.0.0.1:5556 you@your-robot
```

With no `--bind` it would listen on every address the robot has, as upstream's own host does, and
it refuses to start that way unless `--allow-no-token` says that is on purpose
([bridge/alohamini/README.md](../../../bridge/alohamini/README.md#running-it) quotes what it says).

Without the wrapper, `arm_torque` is false on the wire, and `move_joints`, `gripper` and
`home_arms` refuse with a message naming the fix. The base, the lift and `stop` are unaffected.

A stock host does not say whether the robot is calibrated either. Roboglot's state then shows
`"calibrated": null`, unknown rather than true, and refuses nothing on it. A field that is there
vouches only as JSON `true`: `false`, `0`, `null` or any string is shown as `"calibrated": false` and
refused, and the arms' torque is on only for `true`.

## The stop, which is the whole difficulty

The lift is a servo that latches: what stands in its `Goal_Velocity` register drives it until
something else is written there. A payload with neither of the lift's two keys writes nothing
(`LiftAxis.apply_action` has no `else`). So the lift keeps travelling, while the command itself puts
off the watchdog that would have stopped it. What clears that register is not the same on every host,
so a stop is another message on each. The host says which it is: every one since 2026-09-11 sends
`_safety` in its state, and none from before does.

`home()` runs during `connect()` and leaves full-speed descent in that register, because the write
that would zero it afterwards is commented out. So **the first thing Roboglot says to this robot is a
stop**. Nothing has said yet which host it is, so that one is the older host's. A newer one refuses
it, harmlessly, with an error in its own log. The first answer says which it is, and a newer one is
stopped again as it takes it before the connect is over.

### On a host from 2026-09-11 on

```python
{"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0, "lift_axis.height_mm": 312.4}
```

1. **A command is checked whole.** One key that is not in `action_features`, or one value that is no
   finite number, and none of it is taken. `lift_axis.vel` is such a key, so the zero that stops the
   lift of an older host loses the whole stop here, the wheels' zeros with it. An arm goal goes only
   with a joint the host's newest answer shows, for the same reason.
2. **The lift has no zero but a height.** One command is one step toward its height, from where the
   lift is read in that cycle, and the step stands until the next command. It is zero only within 1
   mm. So Roboglot stops the lift as upstream's own client does when its key is let go: held at its
   last measured height.
3. **The stop is said again after each answer** until two answers running find the wheels still, the
   lift where it is held and its servo hardly turning, since one step would leave the lift running
   back the way it came. A robot that stands still takes two answers.
   * **The height** is the first the host answers with after the stop began, kept while the lift
     travels, and where it reads once it is at rest.
   * **Stops at once share it.** One that comes while another is still being said again holds the
     lift where that one does, holds an arm that has moved since as one stop alone does (below), and
     ends with it, or once a second from its own start is up, as one alone would. Each says what is
     true of itself.
   * **A height is as old as the request it answers.** One asked for more than 1000 ms ago is none:
     an answer that waited out an outage would send a lift off that has come to rest since.
   * **One answer lost** is asked for again after 200 ms.
   * **A command can wait out a lost packet** and land after answers that show everything still. So
     the stop is not over while the host says that it last wrote the arms before what stands now was
     first said. It writes them with each command it takes once it has a goal for them, as from its
     first watchdog on. Before that it says nothing to go by.
4. **One client has control at a time**, and another's command is dropped without a word. Roboglot
   gives no name, as no client did before, so one Roboglot can stop what another started. While a
   client that gives one has control, upstream's own for instance:
   * every verb that moves the robot is refused before it starts
   * `another_client_in_control` in the state is true
   * a stop goes out all the same and says it was not taken
   * what Roboglot had told the arms is forgotten, and what it had told the hands (`holding`): that
     client's stands

What such a stop says depends on what there is to go by:

| | What goes out | What the stop says of itself |
|---|---|---|
| the lift was read within the last 1000 ms | the wheels at zero and the lift held there, at once, then as above | nothing, once two answers find the wheels and the lift still |
| no height was ever read, or the last one is older, or is no number | the wheels at zero and nothing of the lift, at once: where the lift was then may be the whole of its travel away. Then the first height the host answers with, as above, and until there is one nothing is said again while the lift is not known to be still | as above |
| the lift stands still past its travel | the wheels at zero and nothing of the lift: the host holds a height to 0 to 600 mm, and would drive it back there | as above |
| no answer comes | that one message, and no other stop for the next two seconds, whoever asks for one, unless something else has been said since: every command the host takes puts its own watchdog off by another second, and with no answer that watchdog is what stops the lift | `this stop is not known to have reached it` |
| answers come, and do not show the wheels or the lift still within a second | the stop again, after each | `the host has not shown the lift still within 1 s of this stop, so the lift may still be moving`, or the wheels, or both. A speed the host could not read is not a lift at rest |
| answers come, and say nobody has control | the stop again, after each | `the host answers, and has not taken this stop`, as with the command port not forwarded |
| another client has control | the stop, until an answer says so | `another client has control of this robot`, and when its host will hear Roboglot again |

How fast a lift at full speed comes to rest turns on how fast the host answers, and how evenly. On
the stand-in the tests run against, upstream's law and a servo that lags it by up to an eighth of a
second:

* **Over a steady link, while an answer takes up to 100 ms,** every stop is over within a second,
  with the lift within 4 mm of where it was.
* **Beyond that,** more and more of them may still be moving as far as anybody can say, one in twelve
  at 120 ms and half at 160 ms. So may some over a faster link whose messages come late at random.
* **Where one may,** the lift can go on until the host's watchdog stops it: on that stand-in by up to
  15 mm over a steady link, 42 mm where each message can be up to 40 ms late, and 56 mm where one in
  seven is up to half a second late.

Nobody has measured one.

### On an older host

```python
{"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0, "lift_axis.vel": 0}
```

Every element is load-bearing, and two more upstream behaviours conspire with the latch:

1. **All three velocity keys are mandatory in every payload.** `send_action` indexes
   `base_goal_vel["x.vel"]` with no `.get()` and no default, and it does so *before* the lift
   is touched and before any bus write. Omit one and the whole action is discarded, arms
   included, and `last_cmd_time` is never refreshed. A newer host reads one left out as zero.
2. **The two lift keys are not symmetric.** The height branch runs first and the velocity
   branch second, so a payload carrying *both* ends with velocity winning and the lift frozen. On a
   newer host the height wins.

Hence Roboglot's rule, enforced in one function: **every payload carries all three velocity keys
and exactly one lift key**, the height while deliberately driving the lift and the velocity zero
the rest of the time. Two tests pin it, and a third proves the fake host really does discard a
payload that breaks rule 1.

`stop_base` writes with `num_retry=0` on a bus it shares with the lift, and the host's command
socket keeps only the newest message, which its loop takes once a cycle. So Roboglot says its stop
three times, a cycle of the slowest older host's loop apart, 33 ms at 30 Hz, and the host takes each
in a cycle of its own and writes each. If all three serial packets are lost, what stops the base and
the lift is the host's own watchdog, a second after the last command it took, if its loop still
runs.

That makes such a stop 67 ms longer. The first of the three goes as soon as the reading it holds the
arms by is back, and the second and the third are left out where a verb's word went out since, which
they would undo, and where the link was closed since. Where an answer meanwhile says the host is a
newer one, the stop is said in that host's words instead.

### On either

A stop goes to the base and the lift first, and then holds an arm on its way somewhere where it
stands. A reading here takes a request and a reply, so that comes second, one request at a time, and
the second answer after the stop began is the one used. Until then the stop says no goal of a joint
that is on its way. The host goes on to the goal it has without being told, and one that has stopped
the joint since would set it off again.

The rules are the XLeRobot's:

* **That reading within 200 ms,** or within the second a newer host's lift is given, or the joint
  goes on to its goal and `stop` names it.
* **Once for each goal,** or an arm under load would walk down a stop at a time.
* **Never a gripper,** which would open on what it holds. `gripper` has to say which way: `open` has
  no default.

From beside a verb a stop ends `lift` before its next send, `home_arms` before the next arm's, and
`move_joints` and `gripper` at once, and what they answer says which of these it was. None of this
has met a real arm, and no lift has been stopped by either message.

**`lift` ends on a stop**, as `move` does, once two readings running find the lift within 2 mm of its
goal, and says where it stands then.

* **The last step it was sent stands** until something else is said. So it used to go on for a second
  from a height it was said to be at, and the next command that carried its target was one more step:
  a hand that closed ran the lift by its goal and on, with both arms on it.
* **The wait for a reading** is in the tenth of a second between two commands and not on top of it,
  since from about a fifth on each step can carry the lift past its goal by as much as it was off, or
  more. Where the link is too slow for that it is stopped a second after it first came by.

### The arms between two commands

Every host keeps the arm goals it has taken, and until 2026-09-08 for good. Since then its watchdog
**sends every arm joint to where it reads**, the grippers among them, a second after the last command
it took. Until 2026-09-11 nothing in its answers says that it is such a host. So what follows is the
same on every one, and moves nothing on one that leaves the arms alone:

- **`move_joints` and `home_arms` say their goal for as long as they wait**, ten times a second. Told
  once, an arm that needs longer than a second was stopped on its way and said to have got there.
- **They end on what the joints read.** One that is not within 5 units of its goal once its time is up,
  and comes no nearer for half a second, is stopped, held where it stands and said: `the left arm did
  not get there: shoulder_pan stopped at 40 of 100`. `home_arms` does not send the second arm then.
  One that still comes nearer is given up to two seconds more.
- **A goal that went out is never said again later.** It goes out with the command that asks for it
  and with what is said in the half second after, since the host's socket keeps the newest message
  alone. A goal its host had put another in the place of set off an arm that stood still, as the
  base drove off, a hand opened or a stop went out.
- **A goal whose command never went out goes with the next command instead.** One kept beside it,
  which went out before, is said only in the half second after its own command. Said with it, a
  hand's open that the host had stopped short went out again with a stop two seconds later, and the
  hand went on. A joint's goal whose command the link refused goes with no later one: its verb was
  told it failed.
- **A stop never sends a joint on to a later goal.** One that began before a joint's goal was asked
  for leaves that goal out, as no stop's to send, but names a hand at the goal it has as each word
  is written, so a hand opened meanwhile opens.
- **A closed hand is not told to squeeze for long.** A second after Roboglot's last command the goal
  of a hand closed on something is where that hand stands. Whether it lets go then is the first thing
  to find out with a real one, before it holds anything that matters.

A newer host's watchdog waits for a first command, and frees the robot for another client as it fires.

A host from `92b05d1` (2026-12-17) on also holds an arm joint that strains and makes no headway,
against something or under a load too heavy for it, where it reads. Its log says so, in a line that
starts `Joint stall suspected` and ends `until the command reverses`. The hold stays once what
stopped the joint has gone, and into later sessions, until a goal for it comes at least a unit back
the other way or the host restarts. An arm's over-current no longer ends that host, as a wheel's or
the lift's still does.

Roboglot reads neither. To it a held joint is one that met something, said as above each time it is
sent on the same way. Sent back the other way, it goes.

### What a stop and the heartbeat can know

The command socket takes a send whether anything reads it or not, and ZeroMQ says nothing of a peer
that has gone, so a stop cannot know it landed.

* **This wire answers only what is asked.** So what Roboglot can know is how old the newest answer
  is, the heartbeat's or the one a stop waited for to hold an arm, and from a newer host what that
  answer says of the wheels, of the lift and of who has control. An answer can have waited in the
  socket since Roboglot last looked there and found none, so a stop counts its age from then, or
  from when it was asked for where that was later. A heartbeat counts it from when it was read, so a
  host that is slow to answer does not fail one.
* **Where the answer is older than the host's 1000 ms watchdog window,** the stop asks the host once
  more after it is sent, since a host nothing asked for a while, as while a close waits out a pause,
  is not a silent one. One that does not answer that either, within a fifth of a second, says
  `so this stop is not known to have reached it`. `stop` and every verb that ends on a stop answer
  that as such (`stop went out but is not known to have reached the body`), and the heartbeat fails
  at the same window.
* **What the host does then** is said only as far as it is known. Of an older one: `Its own watchdog
  stops the base and the lift once it has read no command for 1000 ms, if its loop still runs; the
  arms keep their last goal.` Of a newer one: `Its own watchdog stops the base and the lift, and
  holds the arms where they read, once it has taken no command for 1000 ms, if its loop still runs.`
  A host stuck in a cycle runs no watchdog.
* **The close** sends a stop of its own. One that did not land, or is not known to have, is said by
  the run after the close, beginning `at the close,` (`close_note`).

### The largest reply

Roboglot reads a reply of at most 38,373,376 bytes: the most cameras a host of upstream's has, an
`alohamini2edu`'s six, each a 1080p frame at its raw size, which a JPEG at the host's quality stays
under.

* **A reply past it** is refused before it is parsed, and nothing more is asked of the host after it.
  The heartbeat says so rather than that the host has stopped answering: `The host's observations are
  refused: it sent one larger than the 38,373,376 bytes Roboglot reads, and nothing more is read from
  its observation port. Make its cameras fewer or smaller on the robot, then connect again.`
* **A reply is parsed** in the thread that received it, never on the loop that runs the verbs and the
  heartbeat.
* **An `alohamini2edu`** has six cameras of its own, at 320 by 240, and Roboglot takes all six. A
  host that names more takes the first six, and says so in one warning.

## Units

- **`theta.vel` on the wire is degrees per second.** Roboglot's `wz` is rad/s and the adapter
  converts both ways.
- **Arm positions are normalised, not degrees**: `use_degrees` defaults to `False`, so a body
  joint is −100..100 and a gripper is 0..100. A host built with `use_degrees=True` would make
  every number mean something else. A host from 2026-09-11 on says which it is, for each motor, and
  Roboglot does not read it yet.
- **The lift is absolute millimetres**, 5 to 600. The floor is 5, not 0, because upstream
  refuses downward motion below it rather than clamping.

## Which robot it is

Four SKUs. `alohamini1` has six joints per arm. `alohamini2`, `alohamini2pro` and `alohamini2edu`
have seven, inserting `wrist_yaw`. Roboglot derives which from the observed key set, never from
config, because the host's config says `alohamini2`, its own `--robot_model` flag says `alohamini1`
and wins, upstream's own client says `alohamini1`, and nothing cross-checks them.

A `--no_follower` host runs the base and the lift alone. Roboglot detects that from the first
observation's key set and drops `move_joints`, `gripper` and `home_arms`. That leaves eight verbs
rather than eleven: `report_state`, `stop`, `move`, `lift`, `observe`, `go_to`, `search_scan` and
`approach_and`. The lift survives because it is not an arm.

## VERIFIED (read from upstream source on 2026-12-18, at `92b05d1`)

Read there, and at every commit to the same files back to `ab4462b`, the one Roboglot read first, on
2026-09-05. Where an older host does something else that Roboglot still reckons with, the row says so.

| Thing | Value | Used for |
|---|---|---|
| Command port | `5555` | the host binds PULL, Roboglot connects PUSH |
| Observation port | `5556` | the host binds ROUTER, Roboglot connects DEALER |
| Every address | `tcp://*:` | both sockets, and the camera stream's, with no option for another: Roboglot's host refuses that without `--allow-no-token`, and its `--bind 127.0.0.1` keeps them to the robot |
| Command conflation | `zmq.CONFLATE = 1` | newest command wins; Roboglot merges into one payload |
| Request window | `3` | SNDHWM and RCVHWM on the ROUTER |
| Request/reply | `recv_multipart / send_multipart` | a token out, `[token, state, name, jpeg, ...]` back, the request read before the motors |
| Which host it is | `"_safety"` | in the state since 2026-09-11 and not before: which stop to send |
| Who has control | `"control_owner": command_owner.owner` | nobody, a client by its name, or `legacy` for one that gives none |
| When it last wrote the arms | `"accepted_at_monotonic_s": self._arm_sent_at` | with each command it takes once it has arm goals, and as its current protection changes one, a hand's hold or, from `92b05d1` on, a joint's: a stop is not over while it is older than what stands |
| One client at a time | `if self.owner is not None and self.owner != client:` | another's command is dropped without a word |
| A client with no name | `metadata.get("client_id", "legacy")` | Roboglot, and so one Roboglot can stop what another started |
| Checked whole | `if key not in robot.action_features or not math.isfinite(numeric_value):` | one bad key loses the command; an older host takes what it knows |
| Reply shape | `build_observation_multipart` | state as JSON, then two frames per camera |
| Encoding | `"_image_encoding": "jpeg"` | Roboglot refuses any other value |
| Camera list | `"_images"` | what the host actually sent; upstream's client discards it |
| Frame quality | `cv2.IMWRITE_JPEG_QUALITY, 70` | Roboglot never sees a raw sensor frame |
| Watchdog | `1000` ms | from the last command taken, then `robot.stop_motion()` |
| Watchdog waits | `has_received_command` | for a first command; an older host's fires a second after it starts |
| Watchdog action | `robot.stop_motion()` | the base and the lift |
| Watchdog and the arms | `hold_action` | every arm joint is sent to where it reads, before that, since 2026-09-08; a host from before leaves the arms alone |
| Host lifetime | `6000` s | then it disconnects and exits |
| Host loop | `50` Hz | one thread, with the JPEGs on others |
| An older host's loop | `30` Hz | on main until 2026-09-09, and 50 Hz from then: a stop's words to an older host go a cycle of the slower apart |
| Client poll | `200` ms | must exceed one host cycle |
| Connect timeout | `5` s | there is no hello: a handshake is the first observation |
| State keys | `AlohaMini._state_ft` | both arms, three velocities, the lift height |
| Not a state key | `# "lift_axis.vel"` | commented out, so the host refuses it; an older one takes it, and there it is the stop |
| Arm key prefixes | `startswith("arm_left_")` | and `arm_right_`, both with a `.pos` suffix |
| Base keys | `action.get(key, 0.0)) for key in ("x.vel", "y.vel", "theta.vel")` | zero where left out; an older host discards the action |
| Base always written | `self.left_bus.sync_write("Goal_Velocity", base_wheel_goal_vel)` | every accepted action commands the wheels |
| The wheels' own speed | `self.left_bus.sync_read("Present_Velocity", self.base_motors)` | what an answer says of the base: a stop waits for it to be nothing |
| The arms' gains | `self.left_bus.write("I_Coefficient", name, 0)` | no integral term, so a loaded joint settles short: within 5 units is there |
| Joint sets | `ARM_PROFILE_JOINTS` | six per arm on the 5dof profile, seven on the others |
| SKU table | `ROBOT_SPECS` | lead screw, wheel radius and motors per model |
| Key format | `f"{prefix}_{joint}.pos"` | with prefixes `arm_left` and `arm_right` |
| Default disagreement | `robot_model: str = "alohamini2"` | the host config's; the host's `--robot_model` flag defaults to alohamini1 and wins, and the client's is alohamini1 |
| The lift's two keys | `LiftAxis.apply_action` | the height, else the velocity, and with neither no write; on an older host the velocity wins |
| The step is from where it is | `current_height_mm=self._feedback_lift_height_mm` | the height read in that cycle |
| The lift's own speed | `self._bus.read("Present_Velocity", self.cfg.name, normalize=False)` | beside the height in every answer: a stop tells a lift at rest from one that is passing by it |
| How upstream stops it | `re-latch to feedback` | its own client sends the height it last read |
| Homing leaves it running | `#self._bus.write("Goal_Velocity", name, 0)` | commented out |
| Lift stop | `LiftAxis.stop` | writes `Goal_Velocity` 0, for the watchdog and no command |
| The zero reaches the bus | `self._bus.write("Goal_Velocity", self.cfg.name, v * self.cfg.dir_sign)` | outside the try that wraps the height read, on an older host |
| Cast before the try | `v = int(action[key_v])` | so a bad type raises and the stop does nothing, on an older host |
| Lift limits | `soft_min_mm 0.0, soft_max_mm 600, descent_floor_mm 5.0` | the floor is a refusal |
| Lift gains | `kp_vel 300, v_max 1300, on_target_mm 1.0` | one step per command received, and zero within 1 mm |
| Lift mode is only set by homing | `# self.lift.configure()` | so an uncalibrated robot's lift means nothing |
| Stop is not retried | `num_retry=0` | Roboglot says its stop more than once: three times to an older host, a cycle of its loop apart, so it writes each |
| Stop skips the arms | `AlohaMini.stop_motion` | base plus lift, nothing else |
| Disconnect goes limp | `AlohaMini.disconnect` | Roboglot never sends it |
| Torque is never enabled | `# self.left_bus.enable_torque()` | and the right arm's, both commented out |
| Over-current kills the host | `sys.exit(1)` | after 0.65 s at twice a wheel's or the lift's rated current, or 0.08 s near its stall, and an arm's as well on a host from before `92b05d1`; on an older host after 20 reads of any motor running over 2000 mA |
| An arm's over-current | `if name.startswith("arm_"):` | from `92b05d1` on only warned of, once a second, and the host goes on |
| A joint that makes no headway | `self._joint_hold_goal[motor] = hold_goal` | from `92b05d1` on held where it reads, against something or under too heavy a load, until a goal comes for it back the other way or the host restarts; Roboglot does not read which joints are held |
| Current limits | `_MOTOR_CURRENT_RATINGS_MA` | rated and stall for each servo; a gripper goes no further at 500 mA; raw counts scale by 6.5 |
| Turn rate unit | `theta_cmd  : Rotational velocity (deg/s)` | Roboglot converts from rad/s |
| Sign convention | `velocity_vector = np.array([-x, -y, theta_rad])` | negated on both paths, so they agree with each other |
| Joint units | `use_degrees: bool = False` | normalised −100..100, not degrees |
| Speed tiers | `[{"xy": 0.15, "theta": 45}, {"xy": 0.2, "theta": 60}, {"xy": 0.25, "theta": 75}]` | the ceiling |
| Cameras | `alohamini_cameras_config` | five declared, two uncommented; an `alohamini2edu` has six of its own |

One more, kept out of the table because a pipe character cannot live in one: the arms have no
per-step clamp at all unless the owner sets one, because the config declares
`max_relative_target: float | dict[str, float] | None = None`. It never applies to the base or the
lift either, so Roboglot validates every goal against the manifest before it is sent. Since
2026-09-08 the servos themselves are told how fast an arm may go.

* **A joint goal** outside its normalised range, an infinity or a NaN is refused by `move_joints`,
  and again by the transport and the mock, in the same words:
  `shoulder_lift=250.0 is outside -100.0..100.0`.
* **A gripper goal** is held to 0..100 by the transport the same way, and taken only for the gripper
  of a side the intent names: `a gripper intent takes goals for arm_left_gripper only, not for
  arm_left_shoulder_lift`.
* **A lift height** is held by the transport and the mock to the 5 to 600 mm `lift` takes. A height
  that is no number loses the whole command, on either kind of host.

## UNVERIFIED, and what Roboglot does about it

| Name | The assumption | What Roboglot does |
|---|---|---|
| `BASE_SIGN_CONVENTION` | that a positive `x.vel` drives forward | no source read settles it; the bring-up step is to drive +x briefly and watch |
| `CAMERA_COLOUR_ORDER` | the bytes hold RGB in stored order | the chain swaps twice and most likely lands back on RGB, so Roboglot does not swap again. One photograph of a red object retires this |
| `LIFT_TRAVEL_SPEED` | nothing states mm/s | the verb is gated and generously timed rather than pretending to know, and a stop waits for the lift to read still |
| `USE_DEGREES_IS_NOT_CHECKED` | the host was built with normalised units | a host from 2026-09-11 on says which, and Roboglot does not read it; the manifest declares normalised and says so |
| `ARM_TORQUE_NEEDS_THE_ROBOGLOT_HOST` | the wrapper's own field means torque is on | Roboglot asserts it from a field it puts there itself, and the arm verbs are unavailable without it |
| `OBSERVATION_STALENESS` | an answer is as old as it is when it comes | Roboglot reads no stamp, not a newer host's either: it stamps on arrival and only surfaces a reading whose sequence advanced |
| `THREAD_SAFETY` | the sockets' thread safety is undocumented | every send and receive is serialised under one lock |
| `BATTERY` | nothing reports a battery | `battery_percent` is None and no battery sensor is declared |
| `ODOMETRY` | there is no pose | `go_to` closes on the camera alone |

## How to help

If you have built an AlohaMini, the useful thing is a first run. Work through
[adapters/alohamini/hardware-checklist.md](hardware-checklist.md) in order. It starts on upstream's
**stock** host rather than Roboglot's, because with the arms limp the base and the lift can be
exercised with no arm risk at all. Only then does it switch to the wrapper that turns torque on.

What most needs a real robot:

* how the lift comes to rest when a stop holds it at a height, and how far it goes first
* whether a closed hand lets go a second after the last command
* whether a joint that strains and makes no headway is held there, and goes again when sent back
* whether `+x` is physically forward
* the camera colour order
* how fast the lift actually travels
* whether the wrapper really does leave the arms holding
