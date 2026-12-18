# Microduck: the first hardware run

Nobody has run Roboglot against a physical Microduck. If you have one, your own or somebody
else's for an afternoon, this page is the order to do it in. Every step that can go wrong has an
abort condition, and the duck's feet do not touch the ground until step 9.

**This is a robot you are probably borrowing.** Nothing here installs anything on it, stops any
of its services, or needs `sudo`, unless the account you log in with is not in the robot's
`robot` group. Step 1 says how to tell. Putting the account in the group is marked as the one
change to make only once whoever owns the duck has said yes.

## Before anything moves: know what stops the duck

**The gamepad does not out-rank Roboglot.** robotd, the duck's own daemon, walks on the newest
twist from any client and ranks none above another. Somebody should be holding the pad all the
same, and should know which of the things below they are reaching for.

What ends a Roboglot walk outright:

* **Roboglot's `stop`,** which Ctrl-C or `q` in the terminal running it sends. It is a request
  over a socket, and step 8 is where you find out what happens when that socket is not there.
* **The pad's sit button,** since Roboglot sends no walk to a duck that is not standing. It is A
  unless the robot's owner moved it, and `ssh microduck@<duck> robotctl pad bindings` says. On a
  duck in roller mode A runs nothing, and from `daemon-v0.25.0` robotd does not sit such a duck
  whatever asks.
* **Y and the two bumpers,** on robotd daemon-v0.18.8 or later, unless the owner moved them. Each
  plays an emotion, robotd holds the twist at zero while one plays, and the verb fails saying
  robotd has not taken its twist.

What does not:

* **Letting go of sticks you were not touching.** A pad whose sticks nobody touches sends a stop
  every 100 ms, and Roboglot re-sends its twist as often. So a walk goes on between the pad's
  stops.
* **Pushing a stick and letting go.** While you push, the pad sends on every tick, more often
  than Roboglot, so it takes the walk over at once. Roboglot stops sending a walk once robotd's
  state no longer shows it. Letting go after that stops the duck, but only until the pilot sends
  its next walk.

**A newer duck can also be driving itself, and no `stop` ends that.** From `daemon-v0.19.0`
robotd can have the duck follow a laser dot. From `daemon-v0.21.0` it can play soccer with it, or
let it go about as it likes, its autonomous mode. From `daemon-v0.23.2` it can follow a duck or a
person it sees. All four are off by default. Each walks the duck on after a `stop` of Roboglot's,
which zeroes only the twist robotd's clients share.

Roboglot sends nothing that moves a duck in autonomous mode, and ends a walk that mode takes
over. Past a dot, a ball or the follower, which robotd puts after a client's walk, it sends a
`move`, a `sit`, which halts the duck, and `stand` and `stand_up`, and refuses the rest. Each
refusal says which has the duck and what ends it, and so does a `stop` that did not end it. From
`daemon-v0.25.0` robotd does not sit a duck in roller mode, so on wheels nothing Roboglot sends
halts it.

**On such a robot, see that all four are off before anything moves.**
`ssh microduck@<duck> robotctl autonomous` says whether the duck is on its own. With its owner's
yes, `robotctl autonomous off`, `robotctl soccer off` and `robotctl laser-track off` switch three
of them off. The follower has no command: `[follow] enabled = false` in the robot's config, set
with `sudo robotctl configure` on the duck, switches it off with no restart.

## 0. Rehearse on the mock

```bash
uv pip install 'roboglot[microduck,anthropic]'   # the duck's package, and your provider
roboglot run microduck-lookout --robot microduck:mock --llm anthropic
```

`roboglot[microduck]` is `roboglot-microduck`, the duck's own package, so this one install also
puts `microduck:jsonrpc` on the laptop for every step below. A plain `uv pip install roboglot`
carries no robot at all and would get you to step 1 with nothing to connect with.

`microduck:mock` is the core's scripted body under the duck's manifest.

* **It rehearses** the pilot, your provider, each task's allowlist and reading a run's log while
  it happens.
* **It touches nothing below:** no socket, no `hello` handshake, no `robot.health`, no camera
  transport and no deadman. Its frames are grey and its pose is scripted, so it says nothing of
  how the duck walks or what its camera sees.

## 1. Reach the daemon at all

`robotd` listens on a unix socket, not a port, so from a laptop it is an ssh forward, as
`microduck`, the account upstream's own tools log in with:

```bash
ssh -L 9870:/run/robotd.sock microduck@<duck>
```

`<duck>` is the robot's address on your network, which upstream's `duckctl ip` prints off the
robot's Bluetooth advertisement. Windows cannot open a unix socket at all, so there the forward
is not optional. Roboglot says so and names this command if you try.

The socket is `root:robot`, mode 0660, and robotd checks nothing else about who connects. So the
forward works only for an account in the `robot` group, or for root. Check it before anything
else:

```bash
ssh microduck@<duck> id -nG
```

Upstream's group file creates the group with nobody in it, and its provisioning scripts add only
whoever ran them with `sudo`. A board provisioned as `microduck`, which is how upstream's own
example runs `scripts/provision-board.sh`, has it in the group. One set up any other way may not.

> Abort if ssh does not come up, or if `robot` is not among the groups it prints. Everything
> below is this tunnel, and without the group the socket refuses it. **Only with permission:**
> `sudo usermod -aG robot microduck` on the duck adds the account, from its next ssh login on.
> That is a change to somebody else's robot, so ask whoever owns it first.

## 2. What the robot says it is

```bash
roboglot doctor --robot microduck:jsonrpc --address tcp://127.0.0.1:9870
```

Read three things: that the handshake passed, what `robot.health` said, and the verb list. The
`robotd` row under health should name the release, the API version and the revision the robot
answered with.

> **Abort if the handshake is refused.** Roboglot refuses a robotd older than API v23, the oldest
> it has read end to end, and one whose `hello` names no version, and it prints why. A robot on
> any other version is served, and when that version is not the one in
> [`docs/adapters/microduck/README.md`](README.md), `doctor`'s advice says so.
>
> If it says the robot is newer than what Roboglot read, go through the robot's own
> `duck-ipc-proto` version notes, above `API_VERSION` in its `lib.rs`, for anything touching the
> calls Roboglot makes before going on. The field shapes matter more than the number, and a call
> whose shape moved fails the verb that sends it, naming the call.

> Read the `pickup_detection` row too. `False` means this robotd is older than its pick-up
> detector, so nothing tells Roboglot when somebody is holding the duck: stop it before you pick it
> up, every time. `stand_up` refuses to run on such a robot, so a duck that falls is yours to
> stand up.

> Abort if there is an `own_driver` row under health. One of the duck's own drivers has it right
> now, and the row says which and what ends it. No row means that none has it at this moment, and
> not that all four are switched off: a duck tracking a laser dot, or following a duck or a
> person, drives nowhere while it sees none, and sets off once it does.

> Abort if `healthy` is false, or if the battery is low. A duck that browns out mid-walk
> teaches you nothing.

**If the robot runs `mapd`,** the duck's onboard map, beside robotd, as one on `daemon-v0.21.0`
or later does, it has a socket of its own to forward. doctor asks it when told where. It maps
only while `[map] enabled` is set in the robot's `robotd.toml`, which is off by default, or while
the duck is in autonomous mode:

```bash
ssh -L 9870:/run/robotd.sock -L 9871:/run/mapd/map.sock microduck@<duck>
roboglot doctor --robot microduck:jsonrpc --address tcp://127.0.0.1:9870 --map-address tcp://127.0.0.1:9871
```

The `mapd` row says whether it answered, how many stops its map holds and whether it knows where
the duck is. Given an address nothing answers at, doctor exits 1. Everything Roboglot reads of
`mapd` is UNVERIFIED, and this is where it is first read off a robot.

## 3. Does Roboglot actually see the robot?

```bash
roboglot run microduck-lookout --robot microduck:jsonrpc --address tcp://127.0.0.1:9870 \
  --llm fake --dry-run --no-memory
```

Then read `report_state` in the transcript. **`posture` must not be `unknown`.** `unknown` means
Roboglot cannot vouch for the duck's posture, and it refuses to walk on purpose.
`extras.posture_reason` says why:

* **No frame to go by:** no `robot.state` frame has arrived, the newest one is old, or it carries
  no safety block. Everything that decides whether the duck may walk is then reading nothing.
  `fallen` is `false` because nobody is looking, not because the duck is upright.
* **A frame that says something else:** a policy label other than `walk`, `stand` or `sit`, a
  limp duck, or a duck somebody is holding. The reason names which.

> Abort if posture is `unknown`. Check that `robot.subscribe` was accepted. `report_state`
> carries its answer in `extras.subscribed`, including the robot's real skill list.

## 4. A dry run moves nothing

The command above already had `--dry-run`. Watch the duck while it runs: it should not twitch.

> Abort if anything moves. `--dry-run` is the promise the rest of this page rests on.

## 5. Sound, which moves no joints

```bash
roboglot run microduck-lookout --robot microduck:jsonrpc --address tcp://127.0.0.1:9870 \
  --llm fake --no-memory
```

`say` and `quack` map text to one of seven duck tones. Nothing here moves a leg.

> Abort if the robot does not make a sound and `robot.sound` was accepted — something is
> answering that is not the robot you think.

## 6. Video

Frames are the reason most people are doing this, and `robotd`'s socket carries none. `mediad`
serves them, and the camera to start with is its own snapshot route, `GET /frame` on its console
port, one upright PNG per request:

```bash
ssh -L 8080:127.0.0.1:8080 microduck@<duck>      # in another terminal
roboglot doctor --robot microduck:jsonrpc --address tcp://127.0.0.1:9870 \
  --camera-url http://127.0.0.1:8080/frame
```

`doctor` fetches a frame and prints its size. Expect:

* **On an alpha,** a picture taller than wide, 720 by 1280 at `mediad`'s default quality.
  Roboglot measures through the lens it assumes for an alpha's camera.
* **On a beta,** a wide one, 1280 by 720 at `mediad`'s default quality. Roboglot measures through
  the focal length of upstream's own solve of a beta's lens, 85.2° across the frame.

Roboglot takes either shape for that duck's camera, an assumption every state then lists in
`extras.assumptions` ([the Microduck page](README.md#getting-a-picture-off-a-real-microduck)).
The route needs no extra, takes no media session, and installs and stops nothing on the duck. It
arrived in `daemon-v0.13.0`.

> Abort if no frame arrives. Roboglot waits 5 s for the first one, through the `503` that `mediad`
> answers while it cannot hand a frame out, and `doctor` prints the last failure under the
> camera's row: `mediad`'s own reason when its `503` never cleared, a `404`, which is a robot
> older than the route, or a refused connection.

### WebRTC instead, for the stream

This is `mediad`'s H.264 track ([the Microduck page](README.md)). Roboglot turns it upright by
the mount `mediad` reports, and measures through the focal length of `mediad`'s own calibration.
It takes the principal point for the frame's centre, which on an alpha leaves every bearing about
6° to the left.

* **It needs `roboglot[microduck-camera]`,** the same duck package with its WebRTC camera
  (`uv pip install 'roboglot[microduck-camera]'`).
* **It takes the robot's one media session,** so the browser console cannot be open at the same
  time.

```bash
ssh -L 8443:127.0.0.1:8443 microduck@<duck>      # in another terminal
roboglot doctor --robot microduck:jsonrpc --address tcp://127.0.0.1:9870 \
  --camera-url webrtc://127.0.0.1:8443
```

> Abort if no frame arrives. Check `mediad` registered a producer. If its pipeline never reached
> PLAYING there is nothing to connect to, and Roboglot says so rather than hanging. A `mediad`
> that never says how its camera is mounted gets no frame handed out, and Roboglot says that too.
> ICE on a shared office network is the next thing to suspect.

## 7. The head, on a stand

Put the duck on a stand. `gaze` runs upstream's gaze IK through `robot.look`, and the answer says
whether it clamped.

> Abort if the head moves somewhere you did not ask for. The IK is upstream's, and a clamp is
> expected. An unexpected direction is not.

**Then watch whether the head stays.** A robot on `daemon-v0.16.1` or later glances around on its
own. It does so once nobody has steered its head for two seconds and it has then stood still for
two more, about four seconds after the last head command. Each spell fades in rather than
jumping.

* **After a `gaze`** Roboglot sends the head where the gaze put it again every second, and twice
  a second to a robotd from API v52 up. So the head should stay where it was pointed for as long
  as you watch.
* **`report_state`** should show what is held in `extras.gaze_hold`, and about the bearing you
  asked for in `extras.head_yaw_deg`.
* **A `stop` ends the hold,** at most a second after the head last went out. So from 3 to 4 s
  after the stop the head may start to look around, at its full size 1.5 s later. That is
  robotd's, not a fault.
* **Pose the head with the gamepad** while a gaze is held, and Roboglot should let go of it
  rather than pull it back, with `extras.gaze_released` saying `overridden`.

> Abort if the head wanders off a gaze while `extras.gaze_hold` says it is held, or if Roboglot
> keeps pulling the head back from the gamepad.

## 8. Pull the tunnel out, mid-walk, with the pad switched off

**Feet still off the ground, and no pad connected.** A connected pad sends robotd a stop every
100 ms while nobody touches it, and robotd keeps the newest twist. So with a pad on, its stop
halts the legs within 100 ms of Roboglot's last twist whether or not the deadman works, and this
step would prove nothing about the deadman.

1. **Switch the pad off,** and expect `padd`, the duck's gamepad daemon, to ask robotd to sit the
   duck 1 s later, as it does whenever a pad that was driving goes. From `daemon-v0.25.0` robotd
   refuses that sit for a duck in roller mode, which stays standing.
2. **In an ssh session of its own, not the tunnel,** check that `robotctl pad status` says `padd`
   is not driving. Stand the duck again if it sat with `robotctl robot do sit_toggle`, the
   request the pad's sit button sends.
3. **Leave `robotctl monitor` running there.** It shows what robotd was asked for beside what it
   applied and what limited it.
4. **Start a short walk,** and kill the ssh tunnel while it is moving. `--llm fake` answers a
   free-form goal with a fixed script that ignores it, so this walk needs a real LLM:

```bash
roboglot run --goal "walk in place with small steps, do not turn, then stop" \
    --robot microduck:jsonrpc --address tcp://127.0.0.1:9870 \
    --llm anthropic --max-steps 6
```

What should happen: `robot.move` notifications stop arriving, and 0.5 s after the last one
`robotd`'s deadman zeroes the velocity, which `robotctl monitor` should name as what limited it.
Roboglot's heartbeat fails, says it is sending a stop, and aborts the run. It tells you if that
stop could not be delivered, which is the honest outcome when the link is the thing that broke.

> **Abort the whole session if the legs keep driving.** The deadman is what stops a walk whose
> link dies while no pad is connected, which is every run over MCP and every run nobody holds a
> pad for. Nothing else Roboglot does matters if it is not there.

## 9. Feet down

Now, and only now, put the duck on the floor and run a short walk. Switch the pad back on and
keep it in your hand ([what it does to a walk](#what-the-pad-in-your-hand-does-to-a-walk)). To
end the run, press Ctrl-C or `q` in the terminal. To sit the duck where it stands, press the
pad's sit button, which on a duck in roller mode does nothing.

```bash
roboglot run find-and-kick --robot microduck:jsonrpc --address tcp://127.0.0.1:9870 \
  --camera-url http://127.0.0.1:8080/frame --llm anthropic --memory-dir ./duck-day
```

The camera is step 6's, through the same tunnel. Start with `--no-memory` for a clean first run,
then `--memory-dir` so the campaign's notes stay in a folder of their own.

> Abort and let the gamepad take it if the duck goes over. Nothing Roboglot sends is known to
> stand a fallen duck up: `stand_up` asks the policy to drive again with
> `robot.enable {on: true}`, only for a duck nobody holds, and calls it upright only if it then
> reads standing. Nobody has seen any of that on a duck under Roboglot, nor what robotd does by
> itself, below. So watch what the duck does and write it down (step 10).

What robotd itself does about a fall depends on its release:

* **`daemon-v0.16.1`** does nothing but report it, since `limp_fall` is off by default there, so
  the recovery is the owner's.
* **From `daemon-v0.16.2`** it goes limp as the duck falls while it walks or stands, though not
  during a kick, a grab or a sit. It poses the duck and hands it back to its walking policy,
  which upstream says gets it up, and Roboglot sends it no walk meanwhile.
* **From `daemon-v0.21.0`** it tries again where that stalls, three times, and then parks the
  duck, stiff and with `policy` reading `held`. Nothing Roboglot sends moves a parked duck. Stand
  it on its feet and let go, and a second later it is back with its policy, or press Start twice
  on the pad.
* **From `daemon-v0.25.0`** a duck in roller mode gets up with the walking gait rather than the
  roller network, which was never trained to get up, and robotd hands it back to the roller
  network once it has been up for a second.

### What the pad in your hand does to a walk

**Sticks untouched.** The twist the duck walks on flips between the stop `padd` sends robotd
every 100 ms and the twist Roboglot sends as often. Nobody knows yet how a duck walks on that.

Roboglot checks each walk against robotd's own `move.requested`, counting the frames robotd sends
after it has answered a call of Roboglot's. A `search_scan` counts its turns together, since the
scan's own stop ends each one.

* **A walk fails** once robotd's state has gone three frames in it without showing Roboglot's
  twist, or two past the first of each turn across a scan's turns. The `search_scan` or `walk_to`
  sending it then stops the duck at its next twist. It fails with
  `robotd has not taken robot.move`, robotd still saying it was asked for `[0, 0, 0]`.
* **How often** depends on how the pad's stops and Roboglot's twists fall between robotd's
  frames, so it may come on some walks and not others.
* **What a `search_scan` that stops says:** how many of its turns robotd's state showed it took,
  or that it showed none, rather than how many Roboglot sent.
* **A scan stops only at a turn it sends after the verdict.** One whose last turn brings the
  verdict, or whose turns are too short to, ends not finding what it looked for. It says how many
  of its turns robotd's state confirmed: a turn it did not confirm is a view the duck may never
  have turned to.

**A stick you push** takes the walk over, and Roboglot's verb soon fails the same way, saying
what the stick asked for. Let go, and the duck stops until the pilot sends its next walk.

## 10. Tell everyone

`microduck:jsonrpc` is 🧪 in [`docs/adapters/status.md`](../status.md) because nobody has done
this. What flips it is a `roboglot doctor` output and `runs/<timestamp>-<name>/terminal.txt`, in
an issue.

* **That file** is the whole session as plain text, opening with the command that started it and
  the version that ran it, so it usually answers what happened.
* **`transcript.jsonl`,** which step 3 has you open, goes beside it when the question is about
  one record rather than the session.
* **The memory file** is an index of what you tried, not evidence.

Read the first line of that session's plain text before you paste it. The values of `--api-key`
and `--token` are replaced there, and so is a password or a credential-named query parameter in
`--base-url`, `--address` and `--camera-url`. Nothing else on the screen is
([SECURITY.md](../../../SECURITY.md)).

What is most worth writing down, because it is what nobody can check without a duck:

**Posture and the link**

- whether `posture` tracked the real robot: whether `policy` said `sit` when it sat, `rise` on
  the way up, and `held` with `safety.picked_up` true while somebody held it, and whether a walk
  was refused then. Roboglot read those labels in robotd's source, and nobody has seen them on a
  robot
- whether the `microduck` account was in the `robot` group out of the box (step 1)
- what `robot.subscribe` listed in `skills`, which is where a robot's real skill set lives now

**The walk**

- what `extras.robotd` said the robot runs, and what `extras.move_echo` said of a walk: how long
  after a twist went out robotd's state showed it, which is the number the echo window (three
  state frames) was set without
- what step 8 showed: whether `robotctl monitor` named the deadman, and how long after the tunnel
  went the legs stopped
- what a pad nobody touched did to Roboglot's walks in step 9: whether the duck walked on, slowed
  or stuttered, and how often a verb failed with `robotd has not taken robot.move`
- on a duck whose owner lets you, on the stand, what happened when its autonomous mode was
  switched on in the middle of a Roboglot walk: whether the walk ended naming the driver, how
  long that took, and that the legs went on after Roboglot's stop, as robotd's source says they
  do. And when a laser dot was shown to it instead, or a person stood in front of a duck that
  follows: whether the walk went on to its end, the dot or the follower had the legs after it,
  and `sit` halted the duck

**A fall**

- whether a fallen duck got up, how long that took against the ten seconds `stand_up` waits for
  it to read as standing, or the sixteen and a half it waits on `daemon-v0.21.0` or later, 19.7 s
  from `daemon-v0.25.0`, and how much it moved doing it. `stand_up`'s `robot.enable` only sets a
  flag that is on already when the duck fell while its policy drove it, so what got the duck up,
  if anything did, was that policy
- on `daemon-v0.16.2` or later, what robotd's own answer to the fall did first: whether `policy`
  read `limp_fall` and then `limp_pose`, and whether the duck was up before `stand_up` was asked
- on `daemon-v0.21.0` or later, how many times it read `limp_pose` and whether robotd parked the
  duck, and if it did, whether `stand_up` said so and a duck stood on its feet walked again
- on `daemon-v0.25.0` or later, for a duck in roller mode that fell: whether `policy` read
  `stand` while it got up, and how long after `stand_up` called it upright a `move` rolled it
- whether `stand_up` called a duck lying on its front anything but down, and whether a walk was
  refused it, since `safety.fallen` can be false there and only robotd's own measure of up, read
  off `safety.gravity`, says otherwise

**The head and the camera**

- whether a `gaze` kept the head from a laser dot while somebody walked the duck with the pad,
  and let go of it once the dot had the legs
- whether the head held still after a `gaze`, whether `extras.head_yaw_deg` agreed with where the
  camera visibly pointed, and how long the gamepad had the head before Roboglot let go of it
- what pulling `/frame` cost the duck: how old `extras.camera` said the newest frame was, and the
  `cpu_temp_c` and `cpu_throttle` that `extras.health` carried while it ran. Nobody has measured
  either, and 2 frames a second is a guess at what a duck can afford
- whether a WebRTC frame came out upright beside a `/frame` one, and the `rotate` that `mediad`
  gave, which `extras.camera` carries
- whether `media.detections` arrived on the control datachannel, and under which `source`, on a
  robot whose duck or person detector was turned on, since both are off by default: upstream's
  source says it does, and nobody has seen one
