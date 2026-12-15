# Microduck

A 25 cm biped from Pollen Robotics. A daemon of its own, `robotd`, walks it by a learned policy,
and Roboglot asks that daemon for a walk, a look, a skill or a sound. **Roboglot has never run on a
duck.** This page says what Roboglot asks of one and what it does with the answers, as read in the
robot's own source.

* **Install** it with `roboglot[microduck]`.
* **`microduck:mock`** is the core's scripted body under the duck's manifest, with grey frames and
  a scripted pose.
* **`microduck:jsonrpc`** is the real one, over `robotd`.
* **How far each has got** is in [adapters/status.md](../status.md). The order to try a real duck
  in is [adapters/microduck/hardware-checklist.md](hardware-checklist.md).

[How to get a picture off one](#getting-a-picture-off-a-real-microduck) and
[the protocol, row by row](#upstream-api), read at pinned commits, are further down.

## What this robot is, as numbers

Its datasheet, which the pilot is shown and told to judge a task against before anything moves ([reference/manifest-spec.md](../../reference/manifest-spec.md)):

| | |
|---|---|
| Mass | 0.8 kg (official: the Pollen Robotics README) |
| Height | 0.25 m (official: the Pollen Robotics README) |
| Actuated joints | 15 (official: the Pollen Robotics README; XL330 class servos, which is an estimate) |
| Not published | payload, reach, endurance |

And what it cannot do whatever the task says, which is the half a refusal usually turns on, in the words the pilot is shown:

- carry, hold or push anything: the beak scoops at the floor and nothing else
- climb or descend a step
- hold a heading for long without a landmark: the IMU has no magnetometer, so heading drifts

A figure nobody published is listed as not published, and the pilot is told to answer `uncertain` and name it, rather than guess, where a task turns on it. A `.glot` file can correct any of it for the build in front of you ([reference/glot-spec.md](../../reference/glot-spec.md)).

## What we do not touch

Roboglot never sends the duck these calls, and the same principle holds on every adapter.

* **`robot.init`**, which moves every joint.
* **`robot.relax`**, on which the robot collapses.
* **`system.*`, `net.*` and `update.*`.**
* **Anything to `padd`**, the duck's gamepad daemon. Neither a gamepad nor Roboglot
  [ranks above the other](#a-gamepad-beside-roboglot).

On the other robots:

* **An arm.** Roboglot never sends it `disable_torque` of its own accord. A LeRobot arm is let go
  of only at its rest pose, or as near it as its calibration lets the servos go, where upstream's
  own `disconnect()` does it, or when a person holding it asks
  ([adapters/lerobot/README.md](../lerobot/README.md#the-torque-rule)).
* **A base over rosbridge** gets a zero Twist, not silence.
* **An Open Duck** has a guarantee stronger than a promise. The bridge protocol has no word that
  reaches torque, so going limp is unreachable rather than merely forbidden.

## How Roboglot drives it

A walk is a twist, a speed forward, sideways and of turn, that Roboglot sends and robotd walks on.
robotd sends the duck's state back ten times a second, and Roboglot goes by that. None of it has
been run against a duck.

### When a walk goes out

`move`, `go_to` and `search_scan` walk the duck with `robot.move`, which they send again every 100
ms. None goes out:

* while the duck's posture is not `standing`
* while [a driver of the duck's own](#when-the-duck-drives-itself) has it, unless a `move` asks for
  motion past a laser dot, a ball or the follower
* once robotd's state has [not shown a twist](#how-roboglot-knows-a-walk-was-taken) it was sent.

When one of these comes about while a verb walks, `robot.move` is held back for every verb that has
walked, but for a `move` going past a dot, a ball or the follower, until each ends. Each of the
three verbs stops at its first twist held back, and fails saying why.

* **No stop lifts the hold.** It is each verb's own and lasts until that verb ends. A `stop` from
  another call does not lift it, the pilot's among them, and neither does the verb's own stop
  between two of `search_scan`'s turns.
* **Where it shows.** While it stands the state reads `unknown`, and `extras.move_hold` says why.
  `doctor` prints a `move_hold` row as well, which reads `none` on the connection it opens itself.

### What limits a twist

robotd clamps no twist. So the Microduck's speed caps are Roboglot's own, 0.3 m/s forward, 0.2 m/s
sideways and 1.0 rad/s of turn, the turn a gamepad asks for. They are the manifest's `limits`,
every verb that walks is held to them, and the datasheet calls them Roboglot's clamp.

* **What can limit a tick** is in `move.limited_by`, in `robot.state`: the deadman, a joint target
  past the actuator's travel, or one that is not finite, and nothing else.
* **What the walking policy is handed** is the twist `robot.move` last asked for, smoothed toward
  each new value, until the deadman zeroes a stale one or an emotion or a driver of the duck's own
  [puts its own in its place](#what-else-changes-the-twist). While a client holds the body-pose
  mode (`robot.pose` with `active` true) the controller zeroes it, in its own copy, so
  `move.requested` and `move.applied` never show that zero.
* **The smoothing** can be held to an acceleration too, from `daemon-v0.18.6`, by
  `[policy] accel_vx` and its two siblings. Only the roller's forward and back has one by default:
  "walking never asked for a limit".
* **The policy** "only follows commands inside the range it was trained on"
([that range](#the-walks-training-ranges)).
* **A gamepad's full stick**, `[pad_drive]`, is "what the *pad* asks for, not a limit on the
  robot": 0.4 m/s forward, 0.3 m/s back and sideways and 1.0 rad/s of turn. Upstream says these
  "still feel right on the robot" on the velstand it went back to. Back was 0.4 m/s too from
  `daemon-v0.16.2` to `daemon-v0.18.8`, and to `daemon-v0.16.1` it was 0.3 m/s forward and back and
  1.5 rad/s of turn.

### How Roboglot knows a walk was taken

robotd answers a `robot.move` with nothing, even one it could not parse. So Roboglot looks for its
twist in `move.requested`, the twist robotd says it was last asked for.

* **The window.** A twist the state has not shown three frames after it went out (0.3 s at the 10
  Hz Roboglot subscribes at) is judged.
* **The frames that count** are those read after robotd answered a call Roboglot made after the
  twist, since `robotd reads a connection's lines in order`
  ([its row](#verified-read-from-upstream-source)). They count only up to robotd's answer to the
  stop that ended the walk, since robotd zeroes its twist as it reads the stop. The first of them
  in each walk is left out, since it can have been built before the twist was stored.
* **The verdict.** Two more that still do not show the twist, in one walk or across the walks of
  the verbs still running, [hold `robot.move` back](#when-a-walk-goes-out). So a walk has three
  frames, and the turns of a `search_scan`, each a walk the scan's own stop ends, are judged
  together.
* **What you read.** The verb that sent it fails saying what the state showed instead, and
  `extras.move_echo` keeps the last verdict.

**The answer it waits for.** Roboglot asks robotd one `robot.health` as each walk starts, and
another when a twist has gone the window unshown with no answer yet.

* A link that holds Roboglot's lines back holds the answer back with them. So a stall delays the
  verdict rather than stopping a walk robotd then takes.
* A link that holds them past a call's timeout is said to have left robotd unable to answer.
* A stop robotd never answers leaves its walk unjudged, since nothing then says which frames came
  before the stop.

**A `search_scan`** counts the turns it says it made by the ones the state showed robotd took, and
says so when that was none. It stops on the verdict only at a turn it sends after it, which two
kinds of scan never do:

* one whose turns hold fewer frames than a verdict takes, a single short turn among them
* one whose verdict comes with its last turn.

On a robotd that took none of their turns they end not finding the target. They say the state
confirmed none of them, not that robotd has not taken robot.move.

### What else changes the twist

Roboglot is not the only one to change `move.requested`.

* **`robot.stop`** zeroes it, and robotd answers the stop at once. The deadman does not.
* **A gamepad** [sends its own](#a-gamepad-beside-roboglot).
* **Laser tracking**, from `daemon-v0.19.0`, later soccer, and the follower from `daemon-v0.23.2`,
  put a twist of their own there on every tick they have the legs, and the same frame says so.
  Roboglot reads that first, since their twist stands there in place of its own and used to read as
  another client's.
* **An emotion**, a head, body and beak timeline with a sound, which `robot.do` plays from
  `daemon-v0.18.8`. While it plays, robotd puts a zero twist in place of the one asked for on every
  tick, and `requested` reports that zero.

An emotion that plays while a verb walks, one a stock pad's Y or bumpers start among them, holds
`robot.move` back too. Nothing in the state says one is playing, so the verb says robotd has not
taken its twist.

On a robotd that names `daemon-v0.18.8` or later in its `hello`, a verb that quotes a zero twist,
the only one an emotion leaves, names an emotion as one cause, beside a twist robotd could not
parse and another client's. It says robotd logs `emotion started` as one begins. The API version
cannot say which robotd that is: `daemon-v0.18.6` and `daemon-v0.18.7` report API v50 too, and play
no emotion.

### A gamepad beside Roboglot

robotd keeps one twist and ranks no client above another: `robot.move` sets it whoever sent it, and
a continuous intent is "last-writer-wins". Roboglot sends nothing to `padd`, the daemon that drives
the duck from a gamepad, and does not try to out-rank it.

* **A connected pad whose sticks nobody touches** sends its stop every 100 ms, and Roboglot
  re-sends its twist as often. So the twist the duck walks on flips between the two. Once three
  state frames after robotd's answer show the pad's twist and not Roboglot's, Roboglot
  [holds the walk back](#when-a-walk-goes-out).
* **A stick that asks for motion** goes out more often than Roboglot's twist. So it takes the walk
  over, and Roboglot's verb fails the same way soon after.
* **A duck the pad's sit button has sat** is sent no walk, nor is one `padd` sat after the pad
  went.

What `padd` sends:

* **While a pad is connected,** `robot.move` on every tick its sticks ask for motion, fifty a
  second. It re-sends an unchanged stop every 100 ms while they do not, so robotd's twist never
  ages past its deadman while a pad sits idle.
* **For its buttons,** `robot.do` requests. A pad nobody has configured runs `sit_toggle` on A, the
  ground pick on B and the emotions `excited`, `yes` and `no` on Y and the two bumpers.
* **In its body-pose mode,** a zero twist with every pose, which `move.requested` does show, as it
  shows a pad's stops.
* **With the pad gone,** nothing, and 1 s later asks robotd to sit a duck that is not sitting
  already. It asks again every 100 ms for 5 s more while robotd refuses.

All of that is a duck whose autonomous mode is off. While it is on, "A pad that is merely connected
sends nothing". It drives from a touch until 30 s after the last one, and one that goes while it is
not driving sits nobody down.

### When the duck drives itself

robotd has four drivers of its own, which write the legs' twist and the head beside its clients.

* **Autonomous mode**, from `daemon-v0.21.0`: `autod`, a brain of the robot's own, has the duck
  while `robot.state.autonomous` is true.
* **Soccer**, from `daemon-v0.21.0`, while `soccer.autonomous` is true, the robot playing by
  itself. Soccer by hand refuses nothing.
* **A laser dot**, from `daemon-v0.19.0`, while `laser.walk` or `laser.head` is true, and not for
  as long as tracking is on. With no dot in sight it asks for nothing, and upstream means it to be
  left on "while driving".
* **The follower**, from `daemon-v0.23.2`, while `follow.walk` or `follow.head` is true, and not
  for as long as following is on. It walks the duck after a duck or a person.

Roboglot sends nothing that moves a duck in autonomous mode, and to one that a dot, a ball or the
follower has, nothing but a `move`, `sit`, `stand` and `stand_up`.

**In autonomous mode:**

* **Every verb that moves the duck is refused,** naming the mode and `robotctl autonomous off`.
  `robot.move`, `robot.look`, `robot.do`, `robot.enable` and `robot.pose` are refused to a caller
  that checked nothing.
* **A verb that was walking** ends at its next twist and stops.

**Past a dot, a ball or the follower.** robotd puts each of them after a client's walk. It puts a
client's twist that moves before the dot's, and walks no duck on its seat.

* **A `move` goes out.** It has the legs for as long as it lasts, is not ended by a dot that has
  only the head, and says once it is over that the dot has the duck again.
* **`sit`, which halts the duck, `stand` and `stand_up`** go out as on any duck.
* **Every other verb that moves the duck** looks first or goes by what it saw, and is refused. A
  walk of one of them ends at its next twist, as in autonomous mode
  (`roboglot_microduck/drivers.py`).
* **A dot that shows while `go_to` waits** with the duck stopped takes the legs, and `go_to` ends
  rather than walk on from where the dot took it.

**Whichever driver has it:**

* **A refusal names the driver** and what ends it.
* **A held gaze** is let go of.
* **`quack`, `say`, `observe` and `report_state` go on.**
* **`extras.own_driver`** says which driver has the duck, what it is and what ends it, and `doctor`
  prints an `own_driver` row under health.

**A `stop` goes out, and the duck walks on after it.** Laser tracking, soccer and the follower put
a twist of their own in place of the stop's zero on the same tick, and `autod` sends its next one
within a fiftieth of a second. Roboglot does not switch a driver off: whoever switched it on is the
one to.

So the stop's answer, read off the frames after it, is not `stopped`, but that the stop went out,
what has the duck and what ends that. In autonomous mode it answers that the duck may still be
driving itself.

A value Roboglot cannot read in any of the four may be a driver, so it is taken for one, and
quoted.

### A held gaze, and robotd's own glances

From `daemon-v0.16.1`, on API v41, robotd looks around by itself on a duck that stands still. So
Roboglot sends a held gaze again and again.

**When robotd glances**

* **It counts the duck still** once nothing asks it to move and nobody has steered its head for 2
  s. Once it has counted it still for 2 s more, it takes the head over. On a duck that stands
  still, that is about 4 s after the last `robot.look` or `robot.head`.
* **It eases the commanded head back to the middle** and glances around there, up to 0.6 rad of yaw
  and 0.2 rad of pitch. It leans the neck a little, now and then tilts the head, and after 45 s now
  and then yawns. The look-around fades in rather than jumping, reaching its full size 1.5 s later.
* **What ends the count** is a `robot.look` or `robot.head` from anyone, or a twist. The
  look-around then fades out over the same 1.5 s, handing the head back.
* **By default** it runs while the duck walks and not on the roller.

**How long Roboglot holds the head**

* **After a `robot.look`** the head it answered with goes out again every 1 s (`GAZE_HOLD_S`, half
  of robotd's 2 s wait). It goes out every 0.5 s (`SHARED_GAZE_HOLD_S`) to a robotd from API v52
  up, whose laser tracking, soccer and follower take the head from a client a second after its last
  word on it.
* **Until** a stop, the next look, a driver of the duck's own having it, a link that fails or the
  end of the connection. `extras.gaze_hold` says what is held.
* **It lets go of a head somebody else steers.** Once `robot.state.head` moves away from the held
  head or stays off it, another client is steering it, a gamepad posing the head among them, or an
  emotion is playing. The hold then lets go rather than pull the head back, and
  `extras.gaze_released` says `overridden`, as it does of a driver of the duck's own, which it
  names.

**While the duck reads as neither standing nor sitting** nothing goes out, and somebody may turn
the head meanwhile. Once the duck stands:

* **That head is let be** if robotd said that somebody held the duck, or that it was limp or in a
  skill, none of which robotd glances at. It is let be too if robotd's 2 s wait had not run out
  since the head last went out.
* **The held head goes out again** after longer in any other state, a fall among them, since a
  glance of robotd's own cannot then be told from another client's head.

**What `go_to`, `search_scan` and `observe` do about glances**

* **On a robotd from API v41 up**, `go_to` and `search_scan` wait 1.5 s after centring the head,
  sending nothing that moves the duck. A glance under way when the look arrived takes that long to
  fade out.
* **There `search_scan` also centres the head again** after each turn, since the stop that ends a
  turn ends the gaze hold too.
* **`daemon-v0.16.0`**, on API v39, has no look-around, and neither verb waits there.
* **An `observe` with no gaze held can still see a glancing head.** It can be the first of a run,
  on a duck that stood still before Roboglot connected. It can be any made once 3 to 4 s have
  passed since a stop, which ends the hold at most 1 s after the head last went out.

**Keep `after_s` at 2 s or more and `fade_s` at 1.5 s or less** on a robot Roboglot drives, or set
`enabled = false`. They are the 2 s and the 1.5 s above, `[idle] after_s` and `fade_s` in
`robotd.toml`, and no call reports them.

* **At the shipped values** a `robot.look` or `robot.head` clears every part of the look-around
  within the fade, so the hold and the wait do their work.
* **Retuned to glance sooner or fade longer,** a robot can make the hold let go, taking the glance
  for another client's head, and `go_to` and `search_scan` steer on a frame a glance is still
  fading out of. Roboglot cannot see that a robot was retuned.
* **Retuned the other way,** or with the look-around off, Roboglot only waits longer than it needs.

### A fall, and `stand_up`

**Nobody has seen a Microduck get off the floor under Roboglot,** on any release. There is no
stand-up call for a duck on the floor, so `stand_up` asks robotd's policy to drive (`robot.enable`)
and waits to see whether it stands.

**What robotd does about a fall.** `[safety] limp_fall` is "The only thing the daemon does about a
fall", and it is on by default at this pin, as it has been since `daemon-v0.16.2`. With it off, as
by default at `daemon-v0.16.1`, robotd does none of this.

1. **It catches the fall.** It takes the duck off its policy once fresh readings from a ready IMU
   predict a fall while the walking or standing network drives it, unless the duck is already down.
   It catches none during a skill, a ground pick, a sit or the rise from one, Roboglot's `kick` and
   `grab` among them.
2. **It lets the duck land limp,** labelled `limp_fall` with `safety.limp` true, until it has
   landed or 1.5 s have passed.
3. **It ramps the duck** to the standing pose over 0.6 s, labelled `limp_pose`, and hands it back
   to the policy. It holds the twist at zero until then. All of this is over within about 2.1 s,
   and to `daemon-v0.20.1` it is all robotd does.
4. **From `daemon-v0.21.0` it watches the stand-up.** Whenever the policy takes the duck, after a
   fall robotd caught or from a `robot.enable` on the floor, robotd gives it 3 s to have it up. If
   it is not, robotd ramps it to the standing pose again and hands it over again, three times by
   default.
5. **Out of tries it parks the duck,** stiff at the standing pose with no policy driving and every
   tick labelled `held`. It stays so "until it has been upright and still for
   `limp_fall_standup_resume_ms` (1 s), which is somebody standing it on its feet and letting go".

Roboglot sends no walk while the sequence runs. Both labels and `safety.limp` read as not standing,
as `safety.fallen` does, and a verb that was walking [stays held](#when-a-walk-goes-out) until it
ends.

**A duck on its front.** robotd's `safety.fallen` is a trunk more than 60 degrees over, and its own
answer to a fall can leave a duck on its front at 58, labelled `walk` and not fallen. From
`daemon-v0.21.0` robotd measures up itself, off `safety.gravity`, and Roboglot goes by that: a duck
labelled `walk` or `stand` reads `unknown` until every frame of 0.2 s has said it is up. Every verb
that needs the duck standing is refused it, and nothing goes out:

```text
cannot walk: posture is unknown (robotd measures the duck's trunk 58 degrees from upright, past the 26 it calls up, so it is not up: run stand_up), so Roboglot cannot tell it is standing
```

A duck that has just come up, or whose frames carried no gravity a moment ago, reads `unknown`
for those 0.2 s too, and says robotd has not measured it up for them yet. A walk already going is
held on the label and `safety.fallen` alone, as before. A robotd before `daemon-v0.21.0` gives no
such measure, so there the label and the 60 degrees of `safety.fallen` are all there is, and a duck
on its front still reads `standing`.

**When `stand_up` asks.** It reads the duck before it sends anything, and sends
`robot.enable {on: true}` only to:

* a fallen duck
* one whose posture is `unknown`, where no refusal below applies
* from `daemon-v0.21.0`, one whose gravity says that it lies though it is not `fallen`. So one
  lying on its front is asked for there, where it used to be called `already upright`.

The request only sets the flag again on a robot whose policy is enabled already, as it is when the
duck fell while the policy drove it, and on a parked duck. `stand_up` refuses, and sends nothing
to:

* a duck somebody holds, one nothing reports on, and one its own brain has
  (`robot.state.autonomous`)
* a robot that does not report `safety.picked_up` at all, since nothing there can say the duck is
  not in somebody's hands
* any duck while a walk is held back for a verb still running.

It sends nothing either to a duck already standing, which it says, or to one on its seat, which it
points at `stand`. A dot, a ball or the follower gets no duck up and keeps none down, so none of
them is asked about, before the request or in the wait.

**How long it waits.** It reads the duck every quarter second, with nothing more sent, for up to
ten seconds. On a robotd that names `daemon-v0.21.0` or later in its `hello`, the wait is as long
as all of that can take by its defaults, 16.5 s after the request: a fall it may be riding down,
four tries of 3 s, and a ramp after each. An older robotd, and one that names no release, gets the
ten seconds.

**What it says**

| The duck | What `stand_up` answers |
|---|---|
| posture reads `standing`, and from `daemon-v0.21.0` its gravity has said so by robotd's own measure in every frame of 0.2 s | upright, at once |
| somebody picks it up, its own brain takes it, or nothing reports on it | the wait ends at once |
| parked: every reading of a whole second calls it `held`, where robotd posed it before that, or where the `held` was there at the request and the request changed nothing of it | the wait ends there. Somebody has to stand it on its feet and let go, and asking again changes nothing |
| any other `held`, which nothing drives for another reason: a policy somebody switched off, or one that waits for the orientation filter, which `robot.health`'s `imu.ready` says | waited for like a duck still down |
| still being posed by robotd when the wait is over, as its policy label says | so, and to run `stand_up` again in a moment |
| still down when the wait is over | it may need a hand |

* **A duck still being posed after ten seconds,** on a robotd to `daemon-v0.20.1`, is one whose
  fall robotd caught during the wait. One it had when `stand_up` was asked is back with the policy
  well before then, and judged like any other.
* **No call reports robotd's settings.** So a robotd given more tries, or longer ones, can still be
  at it when the wait is over, and the duck is then said to be posed again or to be still down.
* **`stand_up` used to read the duck once,** three seconds after the request, and told a duck still
  down then that it may need a hand even while the policy was getting it up.

## Getting a picture off a real Microduck

`robotd`'s socket carries no picture, so Roboglot takes the camera from `--camera-url`. Without
one, `jsonrpc.get_frame()` returns `None` and the manifest drops `camera` and the four verbs that
need eyes, instead of advertising sight the robot has not got.

`mediad`, the duck's camera daemon, serves the camera two ways Roboglot reads. Its own snapshot
route, `/frame`, is the one to start with. Neither has been run against a Microduck.

| | `--camera-url http://127.0.0.1:8080/frame` | `--camera-url webrtc://127.0.0.1:8443` |
|---|---|---|
| What it is | `mediad`'s snapshot route: one upright PNG per request | `mediad`'s H.264 video track, which Roboglot turns upright |
| The tunnel | `ssh -L 8080:127.0.0.1:8080 microduck@<duck>` | `ssh -L 8443:127.0.0.1:8443 microduck@<duck>` |
| Needs | nothing | `roboglot[microduck-camera]` (aiortc, av, websockets) |
| How often | 2 frames a second | as fast as the track decodes |
| The lens | assumed from the first frame's shape | the focal length of `mediad`'s own calibration |
| Costs | a PNG of the whole picture, encoded on the duck for every frame | one media session, so it competes with the browser console |
| Since | `daemon-v0.13.0` | every release Roboglot serves |

### The tunnel

Neither route installs anything on the duck, and neither authenticates. Upstream's own note on its
WebRTC side is that a pairing PIN which is `000000` on every robot "authenticates nobody".

* **From `daemon-v0.19.0`** `mediad` answers both on the duck's own loopback alone, so the tunnel
  is the way in.
* **An older `mediad`** answers on every address, and there the tunnel is still the way to go,
  rather than a room's wifi.

### Any HTTP camera

An HTTP URL other than `/frame` is read as a snapshot server of its own, which has to answer with a
JPEG or a PNG. These rules are for every HTTP camera, `/frame` among them:

* **One fetch is bounded:** 3 s from the request to the last byte of the picture, and 8 MB.
* **A stream, `multipart/*`, or a redirect** is refused by name at the first fetch.
* **A camera that is neither one still nor fast enough** is no camera for the run, and says why,
  rather than one that hands out nothing.

### `/frame`, the one to start with

Roboglot pulls `/frame` on a timer and serves the newest frame from memory. So `observe` costs no
round trip, and a failed fetch is reported rather than raised.

* **How often.** Roboglot asks mediad for 2 frames a second, where any other HTTP camera is asked
  for 5. Every request has the duck encode a PNG of its whole picture, and nobody has measured what
  that costs a robot.
* **How old.** On `/frame` a frame older than 2 s is not handed out, counted from the moment
  Roboglot asked for it, since `mediad` takes the picture after the request arrives. So one slow
  PNG stops `go_to` rather than steer it on an old picture.
* **At connect** Roboglot waits up to 5 s for the first frame, through the `503` mediad answers
  while it cannot hand one out and through requests that run out of time. It gives up at once on
  anything else, such as a refused connection or the `404` of a robot too old for the route.
* **When it fails,** whatever came last is in `camera_health()`, which `roboglot doctor` prints
  under the camera's row, and a verb that finds no frame says it.

> [!NOTE]
> From `daemon-v0.17.3`, `mediad` counts every `GET /frame` it serves as a photo in the robot's
> vet book, the record its owner can share. Roboglot asks for two a second from the connect to the
> close, so ten minutes on `/frame` add about 1,200 photos to it, none of which anybody took. Bear
> that in mind before you share a vet book after runs on `/frame`.

**How `go_to` steers on it.** On a stream `go_to` holds the turn a frame calls for until a newer
frame comes, which on a camera this slow can carry the duck past what the frame measured. So on
`/frame` it measures, then moves:

1. It turns no further than each frame measured.
2. It walks on straight while the turn settles.
3. It steers again only on a frame taken after the turn settled, so it closes on a target more
   slowly than on a faster camera.

`go_to` and `search_scan` both act first on a frame taken after the head was centred and a glance
waited out, and after each turn `search_scan` looks only on a frame taken once the turn had
settled.

### The lens of a `/frame`

The PNG carries no lens, so Roboglot assumes one from the first frame's shape alone, which can be
wrong.

* **Taller than wide: an alpha's camera.** Its IMX219 sees 62° along its long side and is turned
  upright for the PNG. So across a 720 by 1280 frame, the default 720p turned upright, Roboglot
  measures through 37.3°. It is the module's design with the principal point at the centre, not a
  calibration.
* **16:9 and wider than tall: a beta's.** Its GC2093 sits upright, and at any size Roboglot
  measures through 85.2°, the field the focal length of upstream's own solve of the beta's lens
  gives across the frame's width.
* **Any other shape,** a square one or a wide one such as a 4:3 webcam's, gets no lens. Until
  upstream's solve was read, no wide frame got one.

**What happens with it.** Either lens goes in the manifest as `camera_fov_deg`, beside the
assumption it rests on, so a run and an MCP session measure through it. Their detections say they
are uncalibrated, the log says to pass `--fov-deg`, and every state lists the assumption in
`extras.assumptions`. `--fov-deg` overrides the lens on `roboglot run`. From then on the state
lists it no more, and `extras.camera` says the lens was given.

**A narrow lens.** Through a lens no wider than 45°, `search_scan` turns in steps smaller than its
usual 45°, so that each view overlaps the next.

**Where the shape misleads.** The assumed lens is wrong for each of these:

* **A 16:9 camera of your own served at `/frame`** is read as `mediad`'s and taken for a beta's.
* **An alpha whose `mediad` was started with `--rotate 0`,** or a board fitted with another camera
  through `[media] sensor`, can give a 16:9 picture wider than tall.
* **Upstream's `scripts/duck-sim`** renders its twin's camera rolled like an alpha's at MuJoCo's
  45° across the frame as sent, so a tall `/frame` from a twin is 45° wide. A twin with
  `--rotate 0` or a declared beta board is not turned, and is MuJoCo's 45° from top to bottom,
  72.7° across.

`mediad`'s own test pattern, which a beta board with no camera serves at 256 by 144, is 16:9 too
and is taken for a beta's.

**How far off a beta's bearing is.** Roboglot's detectors take a bearing from the frame's centre,
and the 85.2° is the solve's focal length alone.

* **The principal point** is about 12 pixels left of the centre of a 1280 by 720 frame. That alone
  puts a bearing about 1° left of the one from the camera's axis at the middle of the picture, and
  about half that at its edges.
* **The distortion** draws a thing in toward the middle the further out it is, and the detectors do
  not correct for it either.
* **With both, a bearing reads short of the solve's** by about 1° to 3° half way from the centre to
  an edge, 6° to 8° three quarters of the way and 12° to 14° near the edges, the more on the right,
  where the two add.

### WebRTC, the stream

Signalling is gst-plugins-rs `net/webrtc`, read from `mediad/webclient/index.html` at the pin: the
producer offers and Roboglot answers.

**On `daemon-v0.19.0` or later, start with `/frame`.** The tunnel carries the signalling and no
more, and the pictures come over the network between the two machines. Upstream says that "Direct
LAN WebRTC" no longer works with a `mediad` that listens on its own loopback. Whether the pictures
flow once a tunnel reaches its signalling nobody has tried.

* **It is turned upright.** On an alpha the track is sideways. `mediad` says by how much, as
  `media.video`'s `rotate`, and Roboglot turns every frame by it, the way upstream's own code does.
* **No frame is handed out before `mediad` has said.** A `mediad` that never says leaves the run
  with no camera, and the reason in `camera_health()`, rather than one that steers on a picture on
  its side.
* **The lens comes in the same answer.** Across an upright alpha frame it is 37.4° by the family's
  calibration. It goes in the manifest as `camera_fov_deg`, so a run and an MCP session measure
  bearings through it with no `--fov-deg`. `camera_health()` reports the turn, the lens and the
  intrinsics.
* **On an alpha every bearing is about 6° to the left.** The lens is the calibration's focal length
  alone, and the principal point is taken for the frame's centre
  ([the calibration's row](#verified-read-from-upstream-source)). On a tall `/frame` it is the
  same.

`mediad` opens a `control` datachannel at every peer whether it wants one or not. Roboglot asks it
once what the video is, reads `media.video` and `media.detections` off it, and writes nothing else.
Motion goes over `robotd`'s socket, where the allowlist, the confirm gates and the deadman feed
already are, and two ways to move one robot would mean two places to be sure about.

## `watch`: a head that keeps something in view

`watch(target="the apple", duration_s=15)` keeps something the pilot describes in view with the
head alone, for 2 to 30 seconds, the way OpenAI's launch video for its Decisions API has a
Microduck do it. It is Roboglot's own reflex, not upstream's. **Nothing of this has run on a duck
or against OpenAI.**

Each look takes a frame and asks a decision LLM that can see two closed questions about it: where
across the picture the thing is, and how high. `watch` turns the head by arithmetic of its own on
the answer. The decision LLM says where the thing is and never how far to turn. So what it says
moves the head one clamped step at most, and the next frame corrects a wrong one
([ADR-0054](../../adr/0054-a-reflex-may-look-through-a-decision-llm.md)).

### What it needs

**A decision LLM that can see.** `watch` is there only on a run with
`--decision-llm openai --decision-frames` and `OPENAI_API_KEY` set, which sends OpenAI each frame
`watch` looks at. With `--decision-mode off` beside them the run has `watch` and no stepper.
Without the flags it is withdrawn when the duck connects, and a task that requires it, as the
bundled `microduck-watch` does, is refused before anything connects:

```
$ roboglot run microduck-watch --llm fake --no-memory
✗ error: microduck-watch requires watch, and watch looks through a decision LLM that can see, and
         this run has none: run it with --decision-llm openai --decision-frames, and OPENAI_API_KEY
         set
```

**A camera that worked at connect,** as `observe` needs, and whose frames are two things:

* **Upright,** since it turns the head by where a thing is across the picture.
* **Known to be taken after the head settled,** since a frame from before would steer a look
  behind.

mediad's `/frame` is both, Roboglot stamping each frame with when it asked for it. A mock draws
each frame when it is asked for. mediad's WebRTC track is turned upright but hands out frames up to
2 s old with no time on them. So on it, as on any other `--camera-url`, `watch` is withdrawn when
the duck connects, and the note says to use `--camera-url http://127.0.0.1:8080/frame`.

**A duck that reads as standing or sitting.** The head is moved on no other, the allowlist
Roboglot's own gaze hold keeps. A seated duck may watch, as it may `gaze`. One held, partway
through a skill or on a label Roboglot has not read may not.

### How it looks and turns

| | |
|---|---|
| What it asks | `where`, one of `far_left`, `left`, `middle`, `right`, `far_right` and `out_of_view`, the fifths of the picture's width, and `height`, one of `top`, `middle`, `bottom` and `out_of_view`, its thirds. The target goes in the state as a description somebody wrote, and never in the instructions, which are fixed and ask for the thing nearest the middle where more than one fits |
| How it reads the answer | by the distribution, and never by OpenAI's `confidence`, which OpenAI do not define and which the record keeps: 0.5 or more on `out_of_view` is not seen, 0.6 or more on the fifths spread no wider than a quarter of the picture is seen at their mean weighted by probability, and anything else holds the head still |
| How far it turns | 0.6 of the angle the answer puts the thing at through the lens, nothing within 0.08 of the picture's middle, and at most 15° of yaw and 8° of pitch a look. The claim at the start is no look: a head something else turned past the envelope, as a `gaze` to 90° does, is brought back inside it in one move |
| Where the head may go | 45° either way, 14° up and 11.5° down: as far as `gaze`'s own `left`, `right` and `up` turn it, half the 90° its `bearing_deg` may ask for, and as far down as robotd's own idle glances tilt it, until a duck is measured |
| The lens | `--fov-deg`, else the camera's own, which on an alpha's `/frame` is the 37.3° and on a beta's the 85.2° assumed from the picture's shape, each named as assumed in the record and the result, else an assumed 40°, named too. A lens more than 1.5 times wider than the one the camera reports is warned about once, before the run starts |
| How often | one request out at a time, a look at most every 0.5 s on the robot's clock and a request at most every 0.5 s on the wall's, so a mock, whose clock runs only as fast as something sleeps on it, sends no more either, 60 looks a call, and each answer bounded at 1.5 s |

**It claims the head first.** robotd
[glances around on its own](#a-held-gaze-and-robotds-own-glances) once nobody has steered the head
for a while.

* **Before its first look** `watch` claims the head, and waits out the 1.5 s robotd takes to let go
  of a glance and a 0.4 s settle, 1.9 s in all.
* **While it waits** for a frame or an answer, it sends the head its target again at least every
  second, reading the duck before each.
* **After any gap** of more than 2 s since the duck last accepted a look, it claims the head again,
  with the same wait.

**Which frames it uses.** A frame is used only when the fetch that took it was asked for after the
head settled, and never twice. On `/frame` at 2 frames a second that is the newest fetch asked for
after the settle. A look waits up to a period and two and a half fetches for one before it counts
the camera as stale. How many looks a second that comes to on a duck is unmeasured.

### How a call ends

Every way a call ends is named as its `ended`. It is counted in the summary, on the row of the look
that ended it where a look did, and in the result the pilot reads, but for `abort`, `timeout` and
`cancel`, whose result is the executor's own. An exit found between two looks, a time up or a duck
picked up while the head was held, lands on no row.

| `ended` | When |
|---|---|
| `duration` | its time is up on the robot's clock, or 5 s later on the wall's. The call succeeds when it saw the thing at least once, and says which look last saw it and where |
| `lost` | 4 looks in a row did not see it, out of view or unsure. The pilot is pointed at `search_scan` or `gaze` |
| `edge` | 3 looks in a row wanted the head past its reach, or robotd answered a turn `clamped`. The pilot is told to turn the body, then watch again |
| `errors` | 3 looks in a row had no answer to use: a request that timed out or failed, or an answer nobody could read |
| `refused` | OpenAI declined to say where the thing is. The call is not asked again |
| `camera` | 2 looks in a row had no fresh frame, and the result names the camera's own error |
| `fallen`, `blind`, `held` | the duck fell, nothing reports whether it is upright, or it reads as neither standing nor sitting: somebody holds it, or robotd's own answer to a fall, a skill, a rise, a scoop or a label Roboglot has not read drives it. Read before every command the head is sent: the claim, every move and every hold |
| `look_refused` | the duck refused a look |
| `stopped` | a `stop` was asked for from beside the call |
| `budget` | the run's own minutes ran out |
| `error` | something raised that is no exit of the call's own, a link to the robot that dropped among them: the executor's result names it, and the row of the look it ended has its type |
| `abort`, `timeout`, `cancel` | the kill switch or a failed heartbeat, the verb's own 45 s, or a caller that went away. The executor ends the call, sends a stop of its own, and answers with its own message |

None of these sends the head anywhere on its way out. On a duck Roboglot's gaze hold keeps the head
where it was last sent, but for `stopped`, `abort`, `timeout` and `cancel`. There the stop that
ended the call, or that the executor sends after it, ends that hold, after which robotd's own idle
glances may turn the head.

### What the record keeps

The record keeps what was sent:

* **Each frame** is written beside the transcript as `sent/watch-NNNN.jpg`, and a `watch_frame`
  line naming it, its size and its sha256 is written through to the transcript. Both come before
  the request that carries the frame is handed to the client, so a process killed with a request
  out has still recorded it. A disk that refuses the copy leaves no partial file and records
  `kept: false`.
* **Each look** leaves a `watch_tick` row, written whatever ended the look. It has the
  distribution, OpenAI's `confidence`, the gate, the move and what robotd answered the look with,
  its time, its tokens and its cost.
* **The run** says in `run_start.watch` what the head was held to and through which lens. The
  summary's `decision` block gains `watch`, whose bill is in that block's totals
  ([architecture](../../concepts/architecture.md#transcript-format)).

### What is tested, and what is owed

The suite runs `watch` on a mock body, and through Roboglot's own client for OpenAI's Decisions API
on a fake of its SDK. Owed to the bench:

* how long a look takes over a tunnel, and what it costs
* the head's real reach and settle
* whether robotd takes a look while somebody holds the duck.

## Upstream API

What Roboglot read in the duck's own source, and what it uses each fact for.

Read: 2026-12-12, pinned at [`db5f4b2`](https://github.com/pollen-robotics/microduck/tree/db5f4b2ce7f9e383420119d63979983b07b3eb2b)
(`daemon-v0.24.2`, 2026-12-09). Upstream contract: `duck-ipc-proto` **API v75** (`API_VERSION`),
JSON-RPC 2.0, one object per line (NDJSON), one unix socket per service. The pin is a release,
because a robot runs one. Nothing on this page has been run against a duck: it says what was read.

**Which robotd Roboglot serves.** Upstream's own rule for the version number is that "A bump
promises nothing in either direction", and Roboglot follows it
([ADR-0051](../../adr/0051-a-microduck-newer-than-the-read-is-served.md)).

* **From API v23 up, it is served.** v23 is the oldest Roboglot has read end to end. One on any
  version but v75 is warned about, in the log, in `roboglot doctor` and in every state's
  `extras.robotd`.
* **One older than v23 is refused** at connect, and so is one whose `hello` names no version.
* **What refuses a call that changed shape is the call.** robotd answers a method it does not have
  with `METHOD_NOT_FOUND` and a member it does not know with `INVALID_PARAMS`, each by name. The
  verb that sent it fails naming the call and both versions.
* **A notification gets no answer,** so Roboglot checks every `robot.move`
  [against the robot's own state](#how-roboglot-knows-a-walk-was-taken) instead.

**What an older robotd lacks.** Everything Roboglot sends has the same shape at all five pins it
has read. So does everything it reads but for the fields added to `robot.state` and `robot.health`
after API v23, of which Roboglot reads six: `safety.picked_up`, whether somebody holds the duck,
`frames`, where the camera points, for `extras.head_yaw_deg` and `head_pitch_deg`, and
`autonomous`, `soccer`, `laser` and `follow`, which of the robot's own drivers has it.

Each has its row below. On a robotd at API v23, which reports none of them:

* nothing tells Roboglot that the duck is held
* the head's yaw comes off the head_yaw joint, with no pitch
* the duck has no driver of its own.

A seventh, `robot.health`'s `cpu_throttle`, reaches `extras.health` with the rest of that answer,
which Roboglot passes on as robotd sent it.

### What changed from v68 to v75

Between `daemon-v0.23.1` and this pin the protocol went through seven version notes, and nothing
Roboglot sends or reads is gone or renamed.

* **Two of them change what a duck can do with Roboglot beside it.** From `daemon-v0.23.2`, on API
  v72, robotd can follow a duck or a person, a fourth driver of its own, which shares the duck as
  laser tracking does (`robot.state.follow`, below). And a seated duck starts a skill made to start
  from the seat, which no skill is unless its manifest or `robotctl policy add` says so
  (`robot.state.policy`, below).
* **The rest change what Roboglot does not send or read:** the chorale's beacon, the laser's dot
  test, the owner's switch for OS updates, the drive mode from a phone and a hold on NFC tags.
* **`media.detections`** names the detector each box is from, a duck's or a person's.
* **From `daemon-v0.24.0` a subscription gets the rate it asks for.** A frame due a hair early used
  to be dropped, so Roboglot asked for ten a second and could get as few as 8.3.

### What changed from v50 to v68

Between `daemon-v0.18.8` and `daemon-v0.23.1` the protocol went through eighteen version notes, and
it only grew: no call, member, field, error code or socket it had is gone or renamed.

* **Most of the notes add calls Roboglot does not make,** for laser tracking, soccer, the robot's
  own brain, NFC tags, the map, photos and the speaker's volume.
* **What they add to what Roboglot sends and reads is optional,** and left out of the wire while it
  is empty:
  * who a client is, in `hello` and beside the twist it sent
  * a smoothing rate for one `robot.head`
  * an eighth sound
  * in `robot.state`, the three fields that say one of robotd's own drivers has the duck.
* **Roboglot reads them where they are there.** A robotd that sends none is an older one or one
  whose drivers are off, and is driven as it was.

### What each release does differently

robotd has changed what it does more than what it says.
[How Roboglot drives it](#how-roboglot-drives-it) and the rows below say what each change does to
Roboglot.

| From | What changed |
|---|---|
| `daemon-v0.16.2` | `limp_fall` is on by default, and [a gamepad's full stick](#what-limits-a-twist) asks for other speeds |
| `daemon-v0.17.3` | the idle look-around also leans the neck, opens the beak and yawns after 45 s, and its 2 s and 1.5 s timings are `[idle]` settings in `robotd.toml`. Every `GET /frame` mediad serves counts as a photo in the robot's vet book |
| `daemon-v0.17.9` | the look-around takes the head over rather than adding to it, easing the commanded head back to the middle as it fades in |
| `daemon-v0.18.8` | `robot.do` plays an emotion as well as a skill, during which robotd holds the twist at zero and reports it so |
| `daemon-v0.19.0` | robotd can walk the duck to a laser dot. The walk a robot is seeded with went back to an older network (`velstand.onnx`, below). `mediad`'s console port answers on the robot's own loopback alone, where the ssh forward this page uses still reaches it |
| `daemon-v0.21.0` | robotd can play soccer with the duck, or let `autod`, a brain of its own, have it. It tries a stand-up that stalls again, and then parks the duck. It measures up itself, which Roboglot goes by, so [a duck on its front](#a-fall-and-stand_up) reads `unknown` |
| `daemon-v0.23.2` | robotd can walk the duck after a duck or a person |

<details>
<summary>The four reads before this one, and what they pinned</summary>

| Read on | Pinned at | API |
|---|---|---|
| 2026-12-03 | `daemon-v0.23.1` (`93b26bb`) | v68 |
| 2026-11-08 | `daemon-v0.18.8` (`4a763dd`) | v50 |
| 2026-10-08 | `daemon-v0.16.1` (`d818af5`) | v41 |
| 2026-09-04 | `main` at `bc41fb5` | v23 |

After the read of 2026-09-04 Roboglot's handshake accepted v23 and no other, so it refused every
robotd release from `daemon-v0.12.0` (API v27) on.

</details>

Sources: [duck-ipc-proto/src/lib.rs](https://github.com/pollen-robotics/microduck/blob/db5f4b2ce7f9e383420119d63979983b07b3eb2b/duck-ipc-proto/src/lib.rs) ·
[robotd/src](https://github.com/pollen-robotics/microduck/tree/db5f4b2ce7f9e383420119d63979983b07b3eb2b/robotd/src) ·
[robotd-params/src/lib.rs](https://github.com/pollen-robotics/microduck/blob/db5f4b2ce7f9e383420119d63979983b07b3eb2b/robotd-params/src/lib.rs) ·
[mediad/src](https://github.com/pollen-robotics/microduck/tree/db5f4b2ce7f9e383420119d63979983b07b3eb2b/mediad/src) ·
[autod/src](https://github.com/pollen-robotics/microduck/tree/db5f4b2ce7f9e383420119d63979983b07b3eb2b/autod/src) ·
[pad-map/src](https://github.com/pollen-robotics/microduck/tree/db5f4b2ce7f9e383420119d63979983b07b3eb2b/pad-map/src) ·
[architecture.md](https://github.com/pollen-robotics/microduck/blob/db5f4b2ce7f9e383420119d63979983b07b3eb2b/docs/design/architecture.md) ·
[autonomous.md](https://github.com/pollen-robotics/microduck/blob/db5f4b2ce7f9e383420119d63979983b07b3eb2b/docs/design/autonomous.md) ·
[robotd-design.md](https://github.com/pollen-robotics/microduck/blob/db5f4b2ce7f9e383420119d63979983b07b3eb2b/docs/design/robotd-design.md) ·
[remote-webrtc.md](https://github.com/pollen-robotics/microduck/blob/db5f4b2ce7f9e383420119d63979983b07b3eb2b/docs/design/remote-webrtc.md) ·
[cheatsheet.md](https://github.com/pollen-robotics/microduck/blob/db5f4b2ce7f9e383420119d63979983b07b3eb2b/docs/robot/cheatsheet.md).

### VERIFIED (read from upstream source)

| Thing | Value | Used for |
|---|---|---|
| API version | `75` | `hello` handshake: the version Roboglot read, and the one it sends. `extras.robotd` names the release and the revision the robot answered with as well |
| API floor | `23`, the version note for v23 in `lib.rs` | the oldest `duck-ipc-proto` Roboglot has read end to end, the read of 2026-09-04's, on which `daemon-v0.11.0` was the first release. A robotd below it is refused at connect, naming both numbers, and so is a `hello` that names no integer version |
| `No daemon refuses a call because this number differs` | upstream's rule for two peers on different versions: "A bump promises nothing in either direction", robotd answers `hello` without comparing, and `robotctl` warns once and carries on, because "a call that cannot be served will name itself". The doc comment above the rule still says a peer on a different version "is refused rather than misparsed"; the rule and robotd's own `hello` say otherwise | why Roboglot serves a robotd it has not read. A `hello` that is `METHOD_NOT_FOUND` says the socket is not robotd's, as does a `robot.subscribe` that is (`updaterd answers hello too`, below). An `IntentResult` that carries no `accepted` Roboglot can read is refused by nothing upstream, and Roboglot reads it as a refusal that names what came back |
| Framing | `NDJSON: one JSON-RPC 2.0 object per line` | wire. No one line robotd writes ends the link: one Roboglot cannot read, an answer whose `id` it did not send, and one whose `error` is not an object are skipped or fail the call they answer, and only robotd closing the socket, or the socket failing, ends it, every call after saying so at once |
| `robotd reads a connection's lines in order` | one task per connection reads its lines one at a time: a notification such as `robot.move` is stored as it is read, before the next line, and a request is answered before the line after it is read. State frames reach the connection from a broadcast the control loop publishes into, decimated to the rate asked for, so one built just before a twist was stored can still go out after the answer to a later call. The same task writes the frames and the answers, a line at a time, and writes a request's answer straight after it handles the request, so every frame written before the answer to a `robot.stop` was built before the stop zeroed the twist | when robotd can have read a twist, and when it can no longer show one: [which frames count](#how-roboglot-knows-a-walk-was-taken) |
| `updaterd answers hello too` | `updaterd` shares robotd's protocol, answers `hello` with a version of its own, and refuses every `robot.*` call, `robot.subscribe` among them, with `METHOD_NOT_FOUND`, "robot.* is served by robotd, not updaterd" | a `robot.subscribe` refused that way, a call every robotd from v23 up has, is a socket that is not robotd's, and connect says so and names `/run/robotd.sock`, where it used to blame a robotd built from a protocol Roboglot had not read |
| Runtime dir | env `DUCK_RUNTIME_DIR` moves the directory each daemon publishes `/run/<service>/identity.json` under, for upstream's own tests and a daemon run by hand: "nothing on the board sets it". robotd's socket is a literal `--socket` default, which it does not move | not read. With no `--address`, Roboglot connects to `unix:///run/robotd.sock`, robotd's own default, and a robotd anywhere else, such as each duck upstream's `scripts/duck-sim` starts, is reached with `--address` |
| Sockets | `/run/robotd.sock`, `/run/configd.sock`, `/run/updaterd.sock`, `/run/padd/pad.sock` (pad.input only), `/run/tofd/tof.sock` (tof.stream only), `/run/mediad/media.sock` (media.frame only, and local). robotd's is `root:robot`, mode 0660, and robotd checks nothing else about who connects: "the group decides who may ask" | addresses, and why the account an ssh forward logs in as has to be in the `robot` group, unless it is root ([hardware checklist, step 1](hardware-checklist.md#1-reach-the-daemon-at-all)) |
| `hello` | params `{api_version, client?}` → `{api_version, daemon_version, revision}`, the last two always on the wire and possibly `null`. `client`, from API v60, is a name the caller gives itself, which robotd reports beside the twist it sent, and a robotd before v60 refuses a `hello` that carries it | connect. Roboglot sends `api_version` alone, so a twist of its own is one robotd names nobody for |
| `robot.move` | **notification** `{vx, vy, vyaw}` m/s, rad/s, trunk frame, x forward, y left, +vyaw left | `move`, `go_to`, `search_scan` (re-sent every 100 ms). [When none goes out, and when one is held back](#when-a-walk-goes-out) |
| `robot.state.move.requested` | the twist robotd was last asked for, as it was asked: `robot.move` stores it untouched and every state frame reports it beside `applied`, the twist the control loop hands its controller: the one asked for, or zero once the deadman finds it stale, smoothed toward each new value and held at zero through robotd's limp-fall sequence. robotd's own test holds `requested` to what was asked, "what the client asked for must survive to the stream", so the deadman does not zero it. `robot.stop`, an emotion and the duck's own drivers [do change it](#what-else-changes-the-twist). `move.source`, from API v60, is the name the client gave itself whose `robot.move` is in the slot, absent when it gave none | the only place Roboglot can see a `robot.move` was taken, and [what it does when one was not](#how-roboglot-knows-a-walk-was-taken) |
| `robot.stop` | request; zero velocity, *not* limp. robotd never refuses one. It zeroes the one twist robotd's clients share and does nothing else, so it ends nothing that one of the duck's own drivers is doing | `stop`, every run's final stop. It goes out whatever has the duck, and no hold and no refusal stands in its way. A duck one of its own drivers has [walks on after it, and the stop's answer says so](#when-the-duck-drives-itself) |
| `robot.head` | notification `{neck_pitch, head_pitch, head_yaw, head_roll, alpha?}`, in joint space. `alpha`, from API v60, is a smoothing rate for that one target, which Roboglot does not send. robotd keeps one head slot, which this and `robot.look` both write, from any client, and `robot.state.head` reports it smoothed toward each new value a little every control tick. While the idle look-around runs it takes the head over: the slot's head is scaled down as the look-around fades in, and its glances are added. An emotion has the head while it plays, and so has the laser's dot, the ball or the follower while one of them has it | holding a gaze after a `robot.look`: [how often, until when, and whose head it lets be](#a-held-gaze-and-robotds-own-glances) |
| `robot.look` | request `{x, y, z, neck_pitch}` → `{head, clamped}`. `head` is what went down the path `robot.head` feeds, and upstream's word on it is "resend these to hold the gaze" | `gaze`, and centring the head before `go_to` and `search_scan` steer. None goes out while one of the duck's own drivers has it. Its answer starts the gaze hold (`robot.head`, above). A `head` that is not exactly the four joints, each a number, starts none, since every re-send would zero or guess a joint |
| `robot.do` | request `{skill}` → `{accepted, reason?}`, answered on accept/refuse rather than on completion. `Skill` is now `String`, "a name, not an enumeration", and `ground_pick \| kick_left \| kick_right \| sit_toggle \| roulade` are the skills a *stock* robot answers to; a robot's skills are config, and an unknown one is refused with the list it does know. From `daemon-v0.18.8` it plays an emotion as well, a head, body and beak timeline with a sound, and a release ships thirteen: `angry`, `curious`, `defiant`, `devastated`, `excited`, `impatient`, `laugh`, `mmh`, `mock`, `no`, `sad`, `yes` and `yes_fast` | `kick`, `grab`, `sit`/`stand`. Roboglot sends no emotion |
| `robot.pose` | notification `{z, roll, pitch, active}` | `pose` intent (no verb yet) |
| `robot.enable` | request `{on, toggle?}` (`toggle` is `#[serde(default)]`, so `{on}` alone is valid). Policy execution, **not a flag**: upstream says it "can bring a limp robot up as a side effect of being asked to drive", so treat it as motion | `stand_up` |
| `robot.init` / `robot.relax` | power the joints + ramp to home pose (moves every joint) / torque **off** (collapse) | **never sent by Roboglot** |
| `robot.sound` | request `{tag, hold?}`; tags `alarm \| greet \| inquire \| peck \| chirp \| coo \| wheee`, and no TTS. API v63 adds an eighth, `bwep`, which an older robotd refuses | `quack` and `say` (text → tag), from the seven every robotd Roboglot serves has |
| `robot.subscribe` → `robot.state` | request `{hz?}`, then notifications `{t, move{requested,applied,source?,limited_by?}, head[4], policy, safety{fallen,limp,gravity,gain?,picked_up}, loop{hz,missed}, joints, targets, velocities?, currents_ma?, impact_guard?, odom, theremin?, laser?, soccer?, follow?, autonomous?, chorale?, t_ns, imu?, frames?, skeleton?, hearing?}`. `head` is robotd's head slot, smoothed, and taken over by the idle look-around while it runs | state |
| `robot.state.autonomous` | true while "The duck on its own is switched on", and absent while it is off, from API v60, first released in `daemon-v0.21.0`. It is off by default, and `robotctl autonomous on\|off`, an NFC tag and a phone switch it until the next boot. While it is on, `autod`, the robot's own brain, drives the duck as any client does: a `robot.move` and a `robot.head` fifty times a second, zeros included while it stands, `sit_toggle`, laser tracking and soccer, and the policy cut and given back to get the duck up after a fall. "There is no arbitration inside robotd: every intent slot is last-writer-wins", and `autod` stands aside for a gamepad in use and for a ball game somebody else started, and for nobody else | who has the duck. While it is true Roboglot [sends nothing that moves it](#when-the-duck-drives-itself), and a `stop` does not end it. Roboglot does not switch it off |
| `robot.state.soccer` | what soccer mode is doing, absent while it is off, from API v58, first released in `daemon-v0.21.0`. "Soccer mode itself moves nothing": by hand, it is the gamepad's. Its `autonomous` is true while the robot plays by itself, and then robotd's own control loop turns the duck until the camera finds a purple ball, walks it there, lines a foot up and kicks. `robotctl soccer on\|auto\|off`, an NFC tag, a phone and the pad switch it, and any button of the pad ends a game the robot plays by itself | as `robot.state.laser`, while `soccer.autonomous` is true. Soccer by hand refuses nothing |
| `robot.state.laser` | what laser tracking sees and does, absent while it is off, from API v52, first released in `daemon-v0.19.0`. It follows a red dot on the floor with the head and walks to it, and "It shares the robot with every other driver rather than taking it": on every tick the dot's twist takes the place of the clients' unless theirs is younger than the deadman and not zero, and the dot's head the place of theirs by the next row's rule. Its `head` and `walk` say which of the two it took on that tick, and `walk` is true of a duck parked on the dot as well. It is off by default, and `robotctl laser-track on\|off`, an NFC tag and a phone switch it | while `laser.walk` or `laser.head` is true, and not for as long as tracking is on. A `move`, `sit`, `stand` and `stand_up` go past it, and every other verb that moves the duck is [refused](#when-the-duck-drives-itself) |
| `robot.state.follow` | what the follower sees and does, absent while it is off, from API v71, first released in `daemon-v0.23.2`. It keeps the head on a duck or a person and walks the duck after it, stopping 20 cm from a duck and 30 cm from a person by default, and it shares the robot "exactly as the laser does", after the laser and soccer, on the same two tests. Its `head` and `walk` say which of the two it took on that tick, and with nothing in sight it asks for neither. It is off by default and has no command of its own: `[follow] enabled = true`, set with `sudo robotctl configure`, switches it on with no restart, and a drive-mode switch, which turns the laser, soccer and autonomous mode off, leaves it on | as `robot.state.laser`, while `follow.walk` or `follow.head` is true, and not for as long as following is on. A refusal names `[follow] enabled = false` as what ends it |
| `a client's head command outranks robotd's own drivers for a second` | laser tracking, soccer and the follower let a client's head stand while its last `robot.head` or `robot.look` is under a second old and not the middle, every joint of it within 0.001 rad, since "A client that set one a minute ago is not steering the head now, and the dot should have it" | why a held gaze goes out twice as often there (`robot.head`, above), so that one held up for as long again still lands inside the second, and the head stays on the gaze while somebody walks the duck past a dot. One that has the head straight ahead cannot be kept from a dot, and the hold lets go once the state says that the dot, the ball or the follower has it |
| `robot.state is not pushed until robot.subscribe` | the loop publishes into a bounded broadcast and never waits on a subscriber, so a slow client gets a gap rather than backpressure | why the transport subscribes inside `connect()` |
| `robot.state.odom` | `{position: [x, y, z], yaw}`: contact odometry, the trunk's pose in the frame the IMU chose at boot, "wherever the robot was when it came up", with no magnetometer and no absolute reference. A robotd from before the estimator sends no key | where the duck is. Roboglot reads it as a pose, `extras.where` and `where=odometry(...)` in the state's line, whose frame lasts one connection and begins again whenever the duck is picked up, falls or rides a fall down, or makes a step longer than its walking policy could in the time between two frames. `x`, `y` and `theta` stay empty. A robotd whose odometry stays at zero through a second of a walk its state showed it taking is read as reporting no odometry at all |
| `robot.state.t_ns` | CLOCK_MONOTONIC at the tick, in nanoseconds, the clock `tof.frame` is stamped on too; zero from a daemon predating it | what odometry is timed by, and `t`, the loop's own seconds, on a robotd that sends no `t_ns` |
| `robot.subscribe -> SubscribeResult.skills` | the answer carries `{accepted, walk?, stand?, unavailable?, sitstand?, ground_pick?, skills[]}`, what is constant for the process. From `daemon-v0.18.8` `skills` lists the robot's emotions after its skills: "The emotions in `[emotions] dir` come last", and robotd lists the release's own with them | posture: a label that is one of the robot's own skills reads as `unknown`, a skill named `walk` included. The verbs still send the names a stock robot answers to, `kick_left`, `kick_right`, `ground_pick` and `sit_toggle` |
| `robot.state.policy`: `walk, stand, ground_pick, sit, rise, <skill>, <skill>:unwind, skill` while a network drives, `held, homing, rest, limp_fall, limp_pose` while none does | read in robotd's `control.rs` and `main.rs`. The label names what drove the tick, not where the duck is, but which of the first five it is follows the controller's seat latch: `sit` while it holds the seat, `rise` on the way up, `walk` or `stand` once the duck is up. From API v69 a skill made to start from the seat runs in the seat's place and hands the seat back, so a skill's own name can be on a seated duck too, with `sit` again after it. `held` is also what a duck somebody holds reports, and from `daemon-v0.21.0` one robotd has parked after a stand-up that would not work, as `limp_pose` is also the pose between two tries at one (`robotd's stalled stand-up: tried again, then parked`, below). Every label but `rest`, the end of a shutdown, was there at `bc41fb5` too | `jsonrpc` reads `walk` and `stand` as standing and `sit`, matched exactly, as sitting. Every other label, a skill's own name, and a label Roboglot has never read are `unknown`, and so are a duck somebody holds (`safety.picked_up`, read before `safety.fallen`) and a limp one that has not fallen (`safety.limp`), with `extras.posture_reason` saying which. Every verb that walks refuses on `unknown`, `go_to`, `search_scan` and `approach_and` included. `sit`/`stand` read posture first and **refuse** when it is unknown, because upstream has one `sit_toggle` rather than a sit and a stand: firing it unaimed is a coin flip whose losing side sits a standing duck down |
| `safety.fallen gates nothing upstream` | "computed every tick … debounced 0.2 s", and "a report, not a rule". robotd's one answer to a fall is `limp_fall` (the next row), and the verdict gates nothing then either. With it off, "a fall changes nothing". The verdict is not the opposite of up. It is a trunk more than 60 degrees over, and a duck robotd's own sequence left on its front lies at about 58, "a hair short of fall_gravity_z, so not fallen", with the policy driving it and the label `walk` | refusing to walk a fallen duck is Roboglot's own rule, so Roboglot must read the frame. A duck on its front short of 60 degrees still reads as standing to the verbs that walk, as it always has, and `stand_up` goes by robotd's own measure of up where robotd has one (two rows below) |
| `robotd's limp-fall sequence` | `[safety] limp_fall`, on by default since `daemon-v0.16.2`. `daemon-v0.11.0` and `daemon-v0.12.0` had it on by default too, handing the duck back to the standing network, and it was off by default from `daemon-v0.13.0`, as velstand became the default walk, to `daemon-v0.16.1`. It lets a falling duck land limp, poses it and hands it back to the policy ([step by step](#a-fall-and-stand_up)), where "with nobody driving the standing network is what command magnitude selects — which is the stand-up". With no standing network loaded, as on a stock robot, "the hand-back is to velstand at zero command, which stands still", and whether velstand gets the duck up from there is upstream's word and nobody else's (`velstand.onnx`, below). It drops the sequence only when something else takes the robot: the policy disabled, the torque off or the joints ramping home, the shutdown sit, or the power off | Roboglot sends no walk while it runs, and `stand_up` [waits for it](#a-fall-and-stand_up). Whether the policy gets the duck up nobody has seen under Roboglot |
| `robotd's stalled stand-up: tried again, then parked` | new in `daemon-v0.21.0`, with `limp_fall` on: "From the back, the stand-up sometimes gets half-way and stays there: the policy holds a pose it never gets out of". robotd gives the policy three more tries by default, and then [parks the duck](#a-fall-and-stand_up). Up is a measure of its own and not `safety.fallen`: gravity's z in the trunk frame at -0.90 or below, about 26 degrees of tilt, for 0.2 s, "so a robot rocking through vertical on its way up is not called standing". The policy is still enabled on a parked duck, so `robot.enable {on: true}` changes nothing for it | [how long `stand_up` waits, and what ends it](#a-fall-and-stand_up) |
| `safety.picked_up` | somebody is holding the duck: the pick-up detector has paused the policy, which reads `held`, until the duck is put down. Absent from a robotd older than the detector, "which reads as never picked up". First released in `daemon-v0.15.2`, on the API v37 that `daemon-v0.15.0` and `daemon-v0.15.1` report without it | read before `safety.fallen`, since a duck held at an angle reads as fallen too. Nothing that moves the duck is sent while it is true, and a walk it interrupts stays stopped (`robot.move`, above). The version cannot say whether a robot has it, so `extras.pickup_detection` says, from the frame, and `doctor` warns when it does not: nothing then tells Roboglot that somebody is holding the duck. `extras.picked_up` is then `null`, not `false`, and `stand_up` refuses to ask the policy to drive a duck nobody can say is not held |
| `robot.health` | request → `{healthy, degraded?, reason?, battery{volts,percent}?, goal_pwm?, motors?, cpu_temp_c?, cpu_throttle?, control_loop?, bus, imu?}`. `degraded` is "Only meaningful when `healthy` is false", and from v48 a servo or the IMU board that goes quiet on a running robot is `degraded`, naming what went silent, where it was unhealthy | heartbeat every 500 ms; battery abort. `healthy` is false either way, so the heartbeat stops a verb on both, as it did |
| `robot.mode` / `robot.setMode` | `{mode, soccer?, autonomous?, laser?, theremin?, flashlight?}` / `{mode}`, the mode `walk` or `roller` and the rest the robot's switches, each absent while it is off. The follower is not among them. From `daemon-v0.24.2` a switch to the other mode turns laser tracking, soccer and autonomous mode off first, and leaves the follower on | not used: the state frames Roboglot reads say what the robot's own drivers are doing, and this would say only which are switched on |
| `robot.policies` | request → `{mode, enabled, slots, skills, homed?, sitting?}`: what each policy slot runs, whether the duck has reached its home pose, and whether it is "parked in its seat" | documented, not called: every state frame's label already says `sit` and `homing`, so asking would cost a request per state read for nothing new |
| `tof.stream` → `tof.frame` | 8×8 depth on tofd's socket | (not used yet) |
| `the head's ToF sees 45 degrees per axis` | "The sensor's square field of view, degrees per axis", 45 by 45 "per ST's datasheet for both generations", across an 8 by 8 grid of zones | how wide a stop's look is, which a walk to a place takes with `mapd`'s range (`MapdSource.view`): it does not look again where its last stop already looked the same way |
| `pad.input` | the raw input stream of the pad `padd` drives from, which `padd` answers itself on its own socket. It is there because "`padd` polls the last known stick value and keeps sending it at 50 Hz": a radio that stops delivering still looks like a live driver to robotd, and only this stream shows the gap. A tap: nothing on the driving path depends on it | documented, not used |
| `padd drives while a pad is connected` | [what `padd` sends](#a-gamepad-beside-roboglot), with a pad and once it has gone. What a pad asks for is worked out in `pad-map` since `daemon-v0.17.0`, a crate `netpadd` runs too, which drives robotd from a pad over UDP in `padd`'s place when `[netpad] enabled` says so | nothing: Roboglot sends `padd` nothing. [What a pad does to a walk of Roboglot's](#a-gamepad-beside-roboglot) |
| `robotd intent deadman` | "if intents stop arriving, the velocity goes to zero. Stop is not limp". robotd zeroes a twist older than `[safety] deadman_ms`, 500 ms by default | why `move` re-sends: every 100 ms while a verb walks, so the deadman does not fire during a Roboglot walk. It stops the legs once Roboglot's twists stop arriving, a tunnel pulled out or a process killed, and the [hardware checklist](hardware-checklist.md#8-pull-the-tunnel-out-mid-walk-with-the-pad-switched-off) tests it with no pad connected, since a pad's stops would halt the legs first |
| `robotd clamps no twist` | what limits a tick is the deadman, a joint target past the actuator's travel, or one that is not finite, and nothing else ([what the walking policy is handed, and what a pad asks for](#what-limits-a-twist)) | the Microduck's speed caps are Roboglot's own |
| `RobotState.frames` | where the camera and the ToF sensor are in the trunk frame at the measured head joints, the camera in OpenCV axes (+x right, +y down, +z along the optical axis). On the stream since API v24, first released in `daemon-v0.12.0` | the camera's optical axis is `extras.head_yaw_deg` and `head_pitch_deg`: where the camera points from the trunk, in degrees, positive left and up, with `extras.head_pose_from` saying `frames.camera`. Each `/frame` also carries the yaw the newest state showed when Roboglot asked for it, the head the picture was taken through. `extras.robotd.state_frames` records whether a robot reports it, since the floor serves robots that do not |
| `+head_yaw looks left (+y) on alpha` | upstream's own test of its head FK pins this sign, and that "+head_pitch looks DOWN (-z) on alpha", so that an update to the model cannot make the robot nod the wrong way | on a robotd that reports no `frames`, the measured head_yaw joint is `extras.head_yaw_deg`, and `head_pose_from` says `joints`. No pitch comes that way: the camera's pitch is the neck and head pitch joints through the FK together, and robotd's home pose holds both at 0.3491 rad |
| `robotd's idle look-around` | new in `daemon-v0.16.1`, the first release with it, on API v41: [when robotd glances, and what ends it](#a-held-gaze-and-robotds-own-glances) | Roboglot holds a gaze against it, and `go_to` and `search_scan` wait a glance out |
| `velstand.onnx` | the walk a stock robotd loads at this pin: one network that "walks on a twist and stands still at zero command", so no standing network is loaded by default, and after a fall "the hand-back is to velstand at zero command, which stands still". That is why `limp_fall`, whose stand-up hands the duck to the standing network, was off from `daemon-v0.13.0` to `daemon-v0.16.1`. Which velstand that is has gone back one. A robot is seeded with upstream's policy set `v10` from `daemon-v0.21.0`, `v9` from `daemon-v0.19.0` and `v8` from `daemon-v0.16.2` to `daemon-v0.18.8`, where `daemon-v0.16.1` seeded `v7`, and a board on an older official set is moved up on update. `v9` is `v7` again, since "v8's velstand turned out worse than v7's on the robot", and `v10` changes the roller alone. So what upstream said of `v8`'s velstand, that it gets up from a fall reliably and tracks the turn it is asked for, is said of none a robot is seeded with now. What it says of a stand-up is that "from the back the policy sometimes gets half-way and holds a pose it never gets out of", which is what robotd tries again for | what a real duck walks on. Nobody has seen any of them get a duck up under Roboglot |
| `GET :8080/frame` | `mediad`'s console port answers with one upright PNG per request, encoded from the whole picture on the robot with "No downscale", uncached and at most four at a time. When it cannot hand one out, four being encoded already or no frame from its capture within 3 s, it answers `503` "Camera snapshot unavailable; retry when capture is running." The port is 8080, with no authentication, and [on loopback alone](#the-tunnel) from `daemon-v0.19.0`. New since `bc41fb5`, where the port served the console page alone, and first released in `daemon-v0.13.0`. From `daemon-v0.17.3` `mediad` counts every PNG it serves as a photo taken, which it adds to the robot's vet book once a minute | [the camera to start with](#frame-the-one-to-start-with). `extras.robotd.mediad_frame` says whether the route has answered |
| `a frame asked for is taken after it is asked for` | `mediad` copies a frame out of its capture only for a reader that has asked for one, and "A reader waits for the next frame rather than taking the last one. The demand has to be answered by a capture that happens *after* it". `GET /frame` asks for its picture that way, through `media.frame`, once the request has reached it, so the PNG it answers with was taken after the request went out. The PNG carries no capture time | Roboglot stamps each `/frame` with the moment its request went out, which the picture is no older than, so one slow to come down the tunnel [is as old as it is](#frame-the-one-to-start-with). Each frame also carries the head's yaw from the newest state then (`RobotState.frames`, above). Any other HTTP camera may hand out a picture it took before it was asked, and a WebRTC frame arrives some while after it was taken: from `daemon-v0.23.2` the track says when, in a header Roboglot does not read. So on those the verbs act on the newest frame, as before |
| `media.frame` | one raw UYVY frame on `mediad`'s local socket: a JSON header `{width, height, format, bytes, captured_at_unix_us, rotate}`, then the bytes. "Deliberately not a `Call`", so it never reaches the WebRTC control datachannel | not called |
| `media.video` | `{width, height, rotate, mono_ns, real_ns, intrinsics?}`, which `mediad` answers itself on each WebRTC peer's control datachannel, as a call and as a push when the channel opens. The push can be lost, so upstream's own console asks, "because a question it asks when it is ready cannot arrive too early". `rotate` is "Degrees clockwise the camera is mounted from upright", and `intrinsics`, absent when the geometry is unknown, are for the frame as it is sent, which nothing turns. A consumer that turns the frame a quarter turn swaps `fx` with `fy`, and moves the principal point as it moves every pixel: clockwise, from (`cx`, `cy`) to (h-1-`cy`, `cx`) in a frame h tall as sent, where upstream's note says only that `cx` and `cy` swap | the WebRTC camera asks once, the one line it writes to the channel, and reads the answer or the push ([what it does with it](#webrtc-the-stream)). The lens of an upright frame comes from `intrinsics`, as twice the arctangent of half the upright width over the focal length across it |
| `an alpha's camera is mounted a quarter turn off upright, a beta's upright` | `rotate` is 90 on the Zero 3W, the alpha board, and 0 on the beta and on the beta's main board with its V1.0 face board. Nothing on the robot turns the pixels, so the WebRTC track off an alpha is sideways and its consumer turns it clockwise by `rotate`, as upstream's `uyvy` crate does for `mediad`'s PNGs and its duck detector: a quarter turn sends source (x, y) to upright (h-1-y, x) | Roboglot turns each WebRTC frame the same way. A `mediad` started with `--flip-in-pipeline` turns the pixels as well and still reports the mount and the size as the camera takes it, so a frame that comes in tall where `media.video` describes a wide one is one the pipeline turned, and Roboglot hands it out as it came rather than turn it onto its side again |
| `the alpha family's camera calibration` | one solve shared by every alpha unit, made on a 1280 by 720 frame as `mediad` sends it, unturned: `fx` 1061.8, `fy` 1062.2, `cx` 596.8, `cy` 474.5. `mediad` sends it, scaled to the stream, as `media.video`'s `intrinsics`, unless the robot carries a solve of its own | an upright alpha frame is as wide as the rows it was sent with, across `fy`, so its lens is 37.4°. Its principal point is not the frame's centre: turned upright it sits about 115 pixels left of it in a frame 720 wide, so every bearing Roboglot's detectors take from the centre, over WebRTC and from a tall `/frame` alike, is about 6° to the left of the bearing from the camera's axis, and they do not correct for it |
| `an IMX219 sees 62 degrees across its frame's long side` | the alpha's head camera behind its M12 lens: its field of view across a frame in the 1920 by 1080 mode `mediad` pins, the same at every size it streams at, since each is the sensor's whole field scaled. The beta's GC2093 had none at `daemon-v0.16.1`, "nobody has measured this lens yet", and from `daemon-v0.18.0` it has a solve of its own, "~85° across the 16:9 frame", which `mediad` sends as `media.video`'s `intrinsics`, and an `hfov_deg` of 85.2 | what the lens of a tall `/frame` is worked out from, and the 85.2° is the lens of a wide one (the UNVERIFIED rows below). The beta's solve itself reaches Roboglot's WebRTC camera through `media.video` |
| `rendezvous control lane` | what upstream sends a server-side agent over: JSON-RPC over HTTP/SSE through upstream's rendezvous service, which `mediad`'s relay bridges to the robot's own sockets. Upstream names two limits on it. "No pixels", since video "would be base64 inside JSON", so frames come from WebRTC or `media.stream`. And "What it is not is a teleop lane": "The rendezvous allows 1200 requests per 60 s per peer", and going over it takes the whole peer off the service, the robot's own lease included | not used. A walk under Roboglot re-sends its twist against robotd's deadman until it ends, a joystick's rate rather than a behaviour's, so Roboglot does not drive over it, and a robot elsewhere is reached over ssh with `microduck:jsonrpc` |
| `media.detections` | `mediad`'s neural detectors, `{source, width, height, took_ms, boxes[{x0,y0,x1,y1,score,label}]}`, pushed on each WebRTC peer's control datachannel and nowhere else. From API v71 there are two, a duck's and a person's, each box names the one that found it, and each detector sends under its own name as `source`, as what the follower acts on comes under `follow`. They find ducks and people, not balls. A detector's own boxes are off by default, and two looks a second when on, which upstream calls "a thermal number, not a taste" | the WebRTC camera keeps the newest one, whichever source sent it. Nothing steers on it |

### UNVERIFIED (designed, assumed, or missing upstream) — and what we do

| Thing | Status upstream | What Roboglot does |
|---|---|---|
| `stand_up asks robotd's policy to drive (robot.enable), which upstream does not promise gets a fallen duck up` | there is no stand-up call for a duck on the floor. `robot.enable` is policy execution, which "can bring a limp robot up as a side effect of being asked to drive", and `robot.init`, upstream's stand-up for a duck on its feet, moves every joint. robotd's own stand-up after a fall is the end of `limp_fall` (its rows are above). Whether velstand gets a duck off the floor has not been seen under Roboglot on any release | `stand_up` reads the duck first, and asks or [refuses by what it reads](#a-fall-and-stand_up). It judges only a duck that has not stood when the wait is over, ten seconds after the request, or 16.5 s on a robotd that tries a stand-up again by itself. Every state lists this in `extras.assumptions`, which the pilot is told not to take for the robot's own work |
| `a tall /frame is assumed to be an alpha's IMX219, 62 degrees from top to bottom` | Roboglot's own reading of a PNG that carries no lens. On a stock robot only an alpha's camera, mounted a quarter turn off and turned upright for the PNG, gives a picture taller than wide, and a beta's gives a 16:9 one wider than tall (the row below). It rests on the shape alone, and [is wrong for a `scripts/duck-sim` twin](#the-lens-of-a-frame) | the first frame of a working `/frame` camera, when taller than wide, sets the manifest's `camera_fov_deg` to 2·atan(tan 31° · w/h) and names this assumption beside it, and [detections, the log and every state say so](#the-lens-of-a-frame) |
| `a 16:9 /frame wider than tall is assumed to be a beta's GC2093, measured through its solve's focal length, 85.2 degrees across` | Roboglot's own reading of a PNG that carries no lens. On a stock robot only a beta's camera gives a picture wider than tall: its GC2093 sits upright, so every frame `mediad` hands the route carries a `rotate` of 0, and the PNG is that frame unturned and with "No downscale". The frame is the size `[media] quality` names, 1280 by 720 by default and 16:9 at every size, scaled by the ISP from the sensor's only mode, 1920 by 1080. Upstream solved the beta's lens "on the 1280×720 frame as `mediad` sends it: a scaled readout of the sensor's only 1920×1080 mode, so the same field at any size `mediad` streams": `fx` 695.6, `fy` 696.0, `cx` 627.5, `cy` 363.6. Its `hfov_deg`, 85.2, is 2·atan(640/`fx`) on that solve. It rests on the shape alone, and [there are pictures it is wrong for](#the-lens-of-a-frame) | the first frame of a working `/frame` camera, when 16:9 and wider than tall, sets the manifest's `camera_fov_deg` to 85.2° whatever its size and names this assumption beside it, as the row above does |

### `mapd`, the onboard map (UNVERIFIED: read on a branch, before a release had it)

`mapd` is the duck's own mapper. It builds an occupancy grid from robotd's state and tofd's depth
frames, keeping a keyframe each time the duck stands still. It says where the duck is in that grid,
or why it does not know.

* **What was read.** It was read on the `maploc-v2` branch, at `7e0be18` on 2026-10-26
  (`mapd_upstream_api.py`), when no robotd release had it. Releases have had it since
  `daemon-v0.21.0`, whose `map.*` is API v59. Its five calls and the members of their answers are
  the same at the pin above as on the branch. What its mapper does behind them has not been read
  again, so every row is still UNVERIFIED.
* **When it maps.** A released `mapd` maps while `[map] enabled` is set in `robotd.toml`. Otherwise
  it maps only while the duck is in autonomous mode, when Roboglot sends nothing that moves it. So
  a walk by its map takes the setting.
* **Where Roboglot finds it.** Roboglot speaks to it where it answers beside robotd, at
  `--map-address` or at its own socket beside robotd's, and walks by its map from then on. Where
  nothing answers, places are by contact odometry ([concepts/places.md](../../concepts/places.md)).

What Roboglot does with it, beside the rows:

* **Two links of its own.** One carries the stream and one is asked on, so nothing but the place
  verbs ever waits on `mapd`, and `robot.move` goes on robotd's link alone.
* **A pose that moves at robot.state's rate.** The reading a walk steers by is `mapd`'s newest pose
  carried on by the odometry robotd has sent since the robot state `mapd` computed it from.
* **A map known again by its first stops.** Nothing on the wire names a map. So a later session
  knows one by its first two stops after its origin that stand further apart than the correction
  `mapd` believes, each matched within it. Stops in one place, as a turn in place leaves, tell no
  map from another. No frame is named before those stops are read.
* **Another map** is one with fewer stops than it had, one wiped through Roboglot, or one whose
  first stops moved. Its frame is never known again, and its places say the map was wiped.
* **Lost, never odometry.** A stream silent past 1.25 s, a state with no clock, a word for not
  knowing, a clock ahead of robotd's or a link gone makes the duck lost, and a walk ends there. The
  link is tried again in the background. Once the map's stops are read and agree, its places are
  walked to again.
* **Checked by doctor.** `roboglot doctor --map-address` adds a `mapd` row, and fails when nothing
  answers at an address you named.

The real duck's body radius is published nowhere, so a walk by `mapd`'s map still goes straight,
capped as a blind one, until somebody cites one.

| Thing | What upstream says | What Roboglot takes from it |
|---|---|---|
| `/run/mapd/map.sock` | `mapd`'s own socket, beside robotd's and tofd's, for "every method in the map.* namespace" | the address Roboglot tries beside a robotd on its own socket, and that a laptop reaches through an `ssh -L` forward of its own, given as `--map-address` |
| `map.status` | `{state, unavailable?, loops, relocalizations, island_keyframes, path, saved_at?}`: "Where the robot is in its map, whether it knows, and how big the map is" | whether a `mapd` answers at all, and why it is not mapping when it says |
| `map.stream` | the status, then `map.state` "at a few hertz until the connection closes", every 250 ms at the pin | the pose a walk reads |
| `map.state` | `{t_ns, pose?: {x, y, yaw}, lost?, collecting, keyframes}`, the pose absent while the duck is lost. A map's frame is "wherever its first stop was, facing the way the robot faced then: a map has no north" | a reading of kind `map` on robotd's own clock |
| `map.grid` | `{res_m, origin, width, height, cells, keyframes, pose?}`, 0.05 m cells unless asked, clamped to 0.025 to 0.5 m | the map `map` draws and a walk plans on |
| `map.wipe` | "Forget the map and start a new one from where the robot stands" | sent only for a person at a terminal, never for a pilot |
| `mapd answers map.* and nothing else` | every other call, `hello` among them, is METHOD_NOT_FOUND | Roboglot checks for it with `map.stream` and sends no `hello` there |
| `map.grid cells ?, ., #` | "`?` unknown, `.` free, `#` occupied" | read into Roboglot's own three states |
| `boot, carried, bumped, sat, fell, contradiction` | why it does not know where it is; "A client should treat a word it does not know as lost: the list grows" | every word it does not know is read as lost, and quoted |
| `a keyframe after 0.4 s of stillness` | `settle_s` 0.4, still below 0.03 m/s and 0.08 rad/s of odometry. Pollen's post says half a second, the code says 0.4 | how long a walk stands at a stop for the map to take its view |
| `a correction within 10 cm and 3 degrees` | a match moving a stop further than that "from where odometry put it is not believed" | a correction inside it is believed and re-planned on, a jump beyond it ends a walk |
| `two stops agree within 25 cm and 4 degrees` | a relocalization is "Accepted only when two consecutive stops agree on the same correction" | a lost duck stops twice before it knows where it is again |
| `mapd places returns 0.08 to 2.0 m away` | `min_range_m` 0.08 and `max_range_m` 2.0, ranges taken as axial | the farthest a return marks a cell, which goes with the ToF's field as how far the map sees from a stop (`MapdSource.view`) |

## The walk's training ranges

`microduck_rl` is where Pollen Robotics trains the Microduck's walking policy. Roboglot reads one
fact there: the velocity commands the walking task trains with, 0.4 m/s forward and back, 0.3 m/s
sideways and 1.0 rad/s of turn.

* **The turn** is the Microduck's turning cap.
* **The forward and sideways ranges** are the fastest the contact odometry on `jsonrpc` takes the
  duck to walk, 0.40 and 0.30 m/s (`CMD_MAX_VX`, `CMD_MAX_VY`). A step longer than those speeds
  allow between two readings is no walk, and the odometry's frame begins again.

Roboglot never imports `microduck_rl`, which needs Python 3.12 exactly, torch, warp and mjlab, and
a CUDA GPU to train. What it reads there is in
[`adapters/microduck/src/roboglot_microduck/rl_upstream_api.py`](../../../adapters/microduck/src/roboglot_microduck/rl_upstream_api.py).

Read: 2026-12-12, pinned at
[`5cb94ac`](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf)
(`develop`, 2026-12-08). Source:
[src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py).

| Thing | Status | What Roboglot does with it |
|---|---|---|
| `vx ±0.4, vy ±0.3, wz ±1.0 (rehearsal keyboard: ±0.3, ±0.3, ±1.5)` | **VERIFIED** | the velocity command ranges the walking task trains with, and the rehearsal script's full-scale keys |
| `the policy a robotd walks on is asked for no faster twist than TRAINING_TWIST` | **UNVERIFIED** | these are the velocity task's ranges, and a robotd from `daemon-v0.13.0` walks on `velstand.onnx` from `pollen-robotics/microduck-policies`, which Roboglot has not traced to this config. Roboglot's own [caps](#what-limits-a-twist) stay inside them, and its contact odometry takes the duck's top speed from them |

## What another body of the family shares with it

Its verbs and its transport can also drive another robot that answers the same calls, as a body of
this family in a package of its own. No such package ships now.

* **What differs is one record,** a `Body` of `roboglot_microduck/body.py`
  ([ADR-0075](../../adr/0075-an-adapter-is-a-family-a-body-file-and-a-binding.md)). So a fix to the
  verbs or the transport is a fix to every body of the family.
* **A Microduck-only thing in them,** mediad's camera, odometry, the map, the head, stays behind
  that record.
* **Such a package reads the protocol's refs on this page** through an `upstream_api.py` of its
  own that imports them from the Microduck's by name, so a re-pin here moves it too.
