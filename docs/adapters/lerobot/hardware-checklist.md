# A LeRobot SO-101 arm: the order to try it in

This is the order to bring a real SO-101 arm up in, at the bench, with a hand on its power
switch. It is written so that each step can only fail in a way you can recover from. **Nothing
moves until step 10, and from there a hand stays on the power switch.**

Read [adapters/lerobot/README.md](README.md) first, or
[adapters/lerobot/first-run.md](first-run.md) if you have never run Roboglot or LeRobot at all.
That one is the same ground at walking pace, and it hands back to this file the moment anything
is about to move.

**What makes the order matter:**

* **LeRobot writes a torque and current cap on the gripper and on nothing else.** The five body
  joints run with whatever their firmware defaults to, so the elbow has no cap to save your
  finger or its own gears.
* **An arm sweeps a volume** rather than occupying a spot.
* **A gripper is a pinch hazard** at any torque.

<!-- generated: arm-history, by scripts/hardware_docs.py from ARM_BENCH in roboglot/adapters/catalogue.py. Change a row there and run the script, not this block. -->

An SO-101 has run Roboglot on 8 days on record: 2026-09-15 on 0.9.0, 2026-09-23 on 0.12.0,
2026-11-04 on 0.31.1, 2026-11-06 on 0.31.3, 2026-11-10 on 0.33.0 and 0.34.0, and 2026-11-11,
2026-11-13 and 2026-11-14 on 0.34.0. LeRobot was 0.6.1 under Roboglot 0.9.0 to 0.33.0 and 0.7.0
under Roboglot 0.34.0. The runs of 21 [examples](../../examples/lerobot/README.md) on those days
have a log.

<!-- end generated: arm-history -->

**So this is a robot Roboglot has worked on, not a robot Roboglot is tested on.**

* [adapters/status.md](../status.md) lists what the arm did on the first two of those days and
  what fell over, and [the arm's Status](README.md#status) which features the logs show.
* Four of [the questions at the foot of this page](#what-to-report) came back from the first
  afternoon still unanswered, and the second added more.
* Roboglot now installs LeRobot 0.7.0 or 0.7.1, whose motor bus is new from the port it opens to the
  words a failure raises. An arm has run 0.7.0 and none has run 0.7.1. The questions at the foot say
  what only an arm on it can answer.

## Before you power anything

These four steps energise nothing.

1. **Know which build you have, and give it the supply its own parts list names.** The wrong
   supply is either an arm that cannot hold itself up or an arm with more torque than you were
   expecting. Neither LeRobot nor Roboglot reads the voltage, so neither can warn you.
   * An SO-101 is sourced from a bill of materials rather than bought as one thing, and the
     motors come in more than one variant, with different stall torque and different supplies.
   * Upstream's assembly page sends you to
     [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) for that list, and
     it is the authority on which supply yours takes.
2. **Clear the whole sweep**, not the footprint. Take anything fragile out of the gripper and
   off the desk within arm's length, and keep hands out of the volume from here on. Clamp the
   base to the desk as well: an SO-101 is light for its reach, so a quick move can tip a base
   nothing is holding.
3. **Fit a switch you can reach.** There is no e-stop on an SO-101 and Roboglot cannot give it
   one. Cutting the servo supply is the only thing that stops this arm in every case, including
   the one where the controlling process has died with a goal still standing. Put an inline
   switch on that supply, on the side of the desk you will be standing on.
4. **Install the extra and check both halves are there.** It comes before the calibration below
   because `lerobot-calibrate` is one of the commands it installs.

   ```bash
   uv pip install 'roboglot[lerobot]'      # Python 3.12 or 3.13, and it pulls torch
   uv run roboglot doctor
   ```

   * **The extra is two packages.** `roboglot-lerobot` is the arm adapter, which installs on any
     Python Roboglot supports. Through its own `[sdk]` extra it brings LeRobot. A plain
     `uv pip install roboglot` brings neither, and no other robot's extra does either.
   * **Two rows matter:** `lerobot`, and `lerobot (feetech bus)`, which shows rustypot's
     version. That is the library that drives the motors since LeRobot 0.7.0. It lives in
     lerobot's own `[feetech]` extra rather than its base dependencies, so a lerobot installed
     without it imports perfectly and then cannot build a follower.
   * **If `lerobot` itself stays `not installed`** after a successful install, read what `doctor`
     says beside it. LeRobot has no build for Python 3.11, nor for 3.14 and newer, so there the
     install leaves you the adapter, `lerobot:mock` and no arm. `doctor` then names the Pythons
     that have one, 3.12 and 3.13.

## First power: the port, then the calibration

This is where the arm is energised for the first time. Before you start, the sweep from step 2
has to be clear, and the switch from step 3 fitted and within reach.

5. **Find the port, then calibrate with upstream's own tool**, which is interactive and which
   Roboglot never triggers. First the port:

   ```bash
   lerobot-find-port
   ```

   It lists the ports, asks you to unplug the arm, and names the one that disappeared. Do it
   even when you are sure, because it is the only answer that is not a guess.

   * **On Windows** the port is `COMx` and shows up by itself under Ports (COM & LPT). If
     nothing appears at all, suspect the cable or the power before you go looking for a driver.
   * **On Linux** it is `/dev/ttyACM0`. Upstream's own fix for permissions is
     `sudo chmod 666 /dev/ttyACM0`. Adding your user to that port's group is the version that
     survives a reboot.

   **Know five things before you calibrate:**

   * **The arm goes limp, and an arm that is up falls.** Fold it low, or have a hand on it,
     before you run the command. The tool takes torque off for a moment as it connects. It takes
     it off again, and leaves it off, as the calibration starts, which is when you have answered
     about an old file if there is one.
   * **The id has to be the one Roboglot will use.** That is the name step 6 registers the arm
     under with `roboglot robot add <name> lerobot:real`, `arm-01` on this page, which is also
     the id a bare `--robot lerobot:real` uses. A run needs that name, because only a registered
     name keeps a rest pose.
   * **Move an old file aside before you calibrate a different arm under its id.** Two arms
     sharing an id share a file, with nothing in it to say which arm it came from. The tool's
     first prompt offers to use it, and Enter writes the other arm's travel into this arm's
     servos, after which Roboglot reads the arm as calibrated. To calibrate the same arm again,
     type the letter c there before you press Enter, because Enter alone keeps the old travel.
   * **Take each joint all the way into the fold you will rest the arm in during the sweep.**
     Calibration writes the travel it records into each servo as two limits, and the servo is
     never driven past them afterwards. A fold outside them is a pose the arm can rest in and
     cannot be driven back to. That is what went wrong on 2026-09-23 (step 6): the arm this page
     was written for had never had its shoulder folded all the way back during calibration.
   * **`wrist_roll` is the one joint you do not sweep.** Upstream lists the joints to move
     through their range, one after the other, and that one is not on the list. It records a
     full encoder turn for it rather than anything you swept. That is not a mistake you can
     correct. It is why the out-of-range refusal you will test in step 12 works on the other
     joints and cannot work on that one.

   ```bash
   lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=arm-01
   ```

   It writes `<calibration dir>/robots/so_follower/<id>.json`, where the calibration directory
   is `$HF_LEROBOT_CALIBRATION`, else `$HF_LEROBOT_HOME/calibration`, else
   `$HF_HOME/lerobot/calibration`. Roboglot reads every joint's travel out of that file and
   refuses to drive an arm without one.

## The host, with the arm still

In steps 6 to 9 Roboglot connects to the arm, records where it rests and rehearses. It drives
nothing, as long as you leave the arm folded where step 6 records it.

6. **Connect and read the arm back. Support the arm while this command starts.** `configure()`
   runs with torque off, so connecting drops it for a moment, and an arm folded somewhere
   awkward falls at that moment.

   ```bash
   uv run roboglot doctor --robot lerobot:real --address /dev/ttyACM0
   ```

   This one connects, unlike `list-verbs`, which does not. Read four things off it:

   * that the calibration file it found is the one you just wrote
   * that each joint's range looks like the travel you swept during calibration
   * that torque is on
   * what the servos say their temperature is with the arm cold, which is the baseline for every
     later step

   **Before it prints them it asks whether to drop the arm into your hands.** With no rest pose
   recorded yet there is nothing to fold the arm to at the end. So `doctor` keeps it powered
   where it stands rather than let it fall, which 0.23 and before did. Hold it and press Enter,
   and it is limp for you to fold it by hand for the rest pose below. Leave it, and it stays
   powered until you cut its power.

   **Then give the arm a name.** A registered name carries the port, the camera and the rest
   pose, so from step 7 on this page writes `--robot arm-01` alone:

   ```bash
   uv run roboglot robot add arm-01 lerobot:real --address /dev/ttyACM0
   ```

   The name has to be the calibration id from step 5.
   `--robot lerobot:real --address /dev/ttyACM0` reaches the same arm for `doctor`, and nothing
   below takes it. A rest pose is recorded against a name, so the spec form has none, and a run
   of a real arm with none, a dry run included, is refused before it connects. At its end there
   would be nothing to fold the arm to, and it would be left holding itself up wherever it
   stopped.

   **Then check that a connect Roboglot refuses lets go of the arm.** This comes before the
   fold, because pressing on the arm moves it. **Hold the arm before you run `doctor` and until
   you have read what it printed:** the arm energises for a moment, and then torque comes off
   where it stands, before the refusal is printed. Register the same port once more, under a
   name nothing was calibrated as, point `doctor` at it, and remove the name again:

   ```bash
   uv run roboglot robot add arm-uncalibrated lerobot:real --address /dev/ttyACM0
   uv run roboglot doctor --robot arm-uncalibrated
   uv run roboglot robot remove arm-uncalibrated --yes
   ```

   * **What to see.** LeRobot has no calibration under that id, so its connect goes through and
     switches torque on, as every connect does. Roboglot then refuses the arm:
     `the arm is not calibrated`, and says what became of its torque. Once that is printed,
     press gently on the forearm, with a hand still under the arm. It should give, limp, as it
     did after the first `doctor` above if you pressed Enter there. Report which it did.
   * **If it still resists,** the refusal is keeping it energised, whatever it said: hold it and
     cut its power.
   * **Why it is worth a check.** A refusal of Roboglot's own lets go of the arm on its way out.
     Since 0.15.0 it has to ask for that, by writing the flag LeRobot's disconnect reads just
     before it disconnects, because the arm is otherwise built to keep torque on any disconnect
     Roboglot did not ask for.

   **Then fold it by hand and record where it rests.** Nothing is connected now, and the refusal
   let go of the arm, so it is limp. If you skipped that check and `doctor` kept it powered,
   hold it, cut its power and power it again first. Fold it into the shape you want it to end
   every run in: low, resting on its own stops or on the desk, a shape it holds with torque off
   and cannot topple out of. Then:

   ```bash
   uv run roboglot robot rest-pose arm-01
   ```

   It connects, reads every joint, prints them, and asks before it writes anything. Only a yes
   lets go of the arm, where it lies: a no keeps it powered in its fold. **It drives nothing.**
   That is why it belongs at step 6 rather than after step 10. The block below was captured
   against `lerobot:mock`, with `--yes`, the flag that skips the question. Those are the mock
   arm's joints, and yours are whatever you folded it to:

   ```
   $ roboglot robot rest-pose arm-01 --yes
   arm-01 (lerobot:mock) is at
   shoulder_pan   0.0
   shoulder_lift  -90.0
   elbow_flex     90.0
   wrist_flex     0.0
   wrist_roll     0.0
   gripper        100.0
   ✓ recorded arm-01's rest pose (6 joints)
     roboglot run <task> --robot arm-01 starts from it and returns to it before letting go
   ```

   * **A fold inside the travel,** which is what you have if you took every joint into it during
     step 5, is recorded with nothing more said.
   * **A fold outside it** gets a warning before the question, naming the joint, the angle you
     folded it to and the edge of its travel, and is recorded anyway. The fix is to calibrate
     again folded and record the pose again.
   * **After any new calibration, record the pose again.** Calibrating moves the zero of any
     joint whose travel it records differently, so the pose you record here is stale after it.

   **What a fold past the travel did** on 2026-09-23, before there was any warning: it lay about
   20 degrees past the floor of `shoulder_lift`'s travel, and the servo would not be driven
   there. Runs aborted before their first LLM call, every run that got to its end kept torque
   on, and a `stop` hauled the folded shoulder up out of its fold. Roboglot now
   ([adapters/lerobot/README.md](README.md#a-pose-past-the-travel)):

   * drives each joint clipped into its travel, and never writes a goal for a joint that reads
     past its travel
   * counts the edge of the travel as reaching a joint recorded past it, and lets go there
   * says once per run which joint is free to settle the rest of the way

   **The gripper is recorded, and the fold never drives it.** Only the five body joints move,
   for the same reason `stop` leaves the gripper alone: re-sending it would open a hand that is
   holding something. Two things close it, both once a fold has arrived:
   `roboglot robot release arm-01`, and a `--by-hand` run that opened it
   ([below](#handing-the-arm-over-and-taking-it-back)).

   What each command does with the pose from here on:

   | What you run | What it does about the pose |
   |---|---|
   | `roboglot run ... --robot arm-01` | drives the arm there once it has connected, and before the pilot gets its first turn. Away from the pose it first says it folds the arm in 3 seconds, as `doctor` does, and a press in them stops the run with nothing moved. A run that cannot get there aborts before the first LLM call. Returns it there between the final `stop` and the disconnect, on every exit: success, failure, infeasible, budget, abort, an error, Ctrl-C |
   | `roboglot doctor --robot arm-01` | probes the arm, says it folds it in 3 seconds, so that you take your hands away, returns it there, and says which in a `rest pose` row. Where the fold misses it asks nothing and keeps torque on |
   | `roboglot robot release arm-01` | connects, says it folds the arm in 3 seconds, as `doctor` does, folds the arm there from wherever it stands, closes its gripper, and lets go of it there. Where the fold misses it asks twice before anything drops, as a run at a terminal does (below) |
   | `roboglot robot list --probe` | reads the arm and never drives it. It connects with no warning, so hold an arm that is holding itself up first. It says `torque left on: not at its rest pose` when it had to keep the arm up, or `torque unknown: the arm did not answer the close` when the arm stopped answering before the probe could tell |
   | `roboglot serve-mcp --robot arm-01` | the same at both ends, and it refuses to start if it cannot get there |
   | `--dry-run` | nothing at all: a dry run never moves the arm |

   Torque is released only where the arm is known to be at that pose, or at the edge of its
   travel where the pose lies past it. The exceptions are a connect Roboglot refuses, and Enter
   at a question that says the arm will drop. Anywhere else Roboglot turns LeRobot's
   `disconnect()` flag off, leaves the arm holding itself up, and says so once:

   ```
   the arm is not at its rest pose (...), so torque was left on and it is holding its pose.
   Holding heats the servos, and a servo that reaches its cut-off goes slack without announcing
   it, so do not leave it holding. To put it down, clear whatever is in its way and run roboglot
   robot release arm-01, which folds it to its rest pose and lets go of it there: support the arm
   while that connects, because connecting takes torque off every motor for a moment. Or hold it
   and cut its power
   ```

   An arm that stopped answering before the close could read it gets a different line, because
   nothing can read whether its torque is on: `Roboglot cannot tell whether the arm is holding
   itself up (...), so it kept whatever torque the arm has: hold it, and cut its power`.
   `robot list --probe` shortens that one to `torque unknown`.

   > [!WARNING]
   > **Read this one twice: a probe or a dry run on an arm away from its recorded rest pose now
   > leaves torque on,** where it used to drop it. The arm holds its pose with torque on, which
   > heats its servos, and a servo that reaches its cut-off goes slack without announcing it. So
   > do not leave it so. It stays energised until one of these:
   >
   > * `roboglot robot release arm-01` folds it back to the pose and lets go of it there
   > * `doctor` or a run puts it back
   > * you cut its power
   >
   > **Support it for every one of those, not only the first.** A run, `doctor` and the release
   > all begin by connecting, and connecting takes torque off every motor for a moment. The
   > release then says it folds the arm in 3 seconds, so take your hands away then, and `doctor`
   > does the same before it folds.
   >
   > **Use the release or `doctor`, not a run.** A run counts 3 seconds for your hands too
   > before it folds an arm away from its pose, and then goes on into the task. Start a run with
   > the arm lying in its fold and your hands out of its way.
   >
   > **A run at a terminal whose rest move missed asks you first,** up to twice. Clear the arm's
   > way and press Enter for a second fold. Only if that one misses too does Enter take torque
   > off where the arm stands, which drops it, so hold it first. Step 14 tries both.
   >
   > **Nothing is asked over an arm whose torque reads off on some joints after a fold that
   > missed.** Those may already have dropped. The run names them: hold the arm, put it down,
   > and cut its power before it is powered again.

   The `rest pose` row in `doctor` says which of four things happened:

   | Row | What it means |
   |---|---|
   | `none recorded (roboglot robot rest-pose <name>)` | nothing is recorded, so there was nothing to fold to. A real arm kept its torque where it stood, unless you pressed Enter at `doctor`'s question |
   | `at it already` | the arm was there, and torque was released there |
   | `returned to it` | the probe drove it back and let go there |
   | `not reached: <reason>` | it could not get there, so torque is still on |

   For a pose past the travel, `at it already` and `returned to it` mean the edge of the travel,
   and the same sentence the run says comes out under the table as advice. The verdict stays
   green, because the arm reached the pose it can be driven to.

   `roboglot robot rest-pose arm-01 --clear` forgets the pose again and says what that costs: a
   run, a dry run or an MCP session of the arm is refused until a pose is recorded again.

   > [!IMPORTANT]
   > **From here to step 10, leave the arm folded,** or record the pose again wherever it now
   > stands. Recording read the arm and drove nothing. The arm is now **at** its rest pose, so
   > steps 7 to 9 find it there and drive nothing either. Move it by hand in between and the
   > first thing step 7 does is drive it back, which is motion before step 10.

7. **`lerobot-lookout`.** No verb in it moves a joint. The rest pose is the only thing in this
   run that can move the arm, and the run goes to it once it has connected. So start with
   the arm still lying in the fold where step 6 left it, and your hands out of its way.

   ```bash
   uv run roboglot run lerobot-lookout --robot arm-01
   ```

   It reads the arm and reports where the joints are, whether torque is on and whether anything
   is hot. This is the first thing to point at a real arm, and it is what the arm on the bench
   ran first on 2026-09-15.

   **What to see at each end of the run:**

   * `moving to the rest pose`, before it has read where the arm is
   * then `already at the rest pose` if it found the arm there and drove nothing, or
     `at the rest pose` once it has driven it back

   On an arm still folded, both ends say `already at the rest pose` and nothing moves. On an arm
   whose pose was recorded past its travel, the first end adds the one note from step 6 naming
   the joint.

8. **Add a camera, if you brought one.** The arm works without one, and `lerobot-lookout` never
   asks for it. No SO-101 has one built in: it is a USB webcam into the laptop, and the arm's
   own cable carries no video. Find which index it is, which is the part nobody can guess for
   you:

   ```bash
   lerobot-find-cameras opencv
   ```

   It lists every camera it can open and saves a frame from each under
   `outputs/captured_images/`. Open the pictures: on a laptop index 0 is usually the built-in
   webcam, so the one you plugged in is often 1 or 2. On the bench on 2026-09-15 it was
   `opencv://1`, and `opencv://2` after a replug, at 640x480, with no `?backend=` key needed.
   That is one laptop's answer and not a prediction about yours.

   **Ask Roboglot for a frame.** Quote the url: a bare `&` is a parse error in PowerShell and
   backgrounds the command in bash.

   ```bash
   uv run roboglot doctor --robot arm-01 --camera-url "opencv://1"
   ```

   * **When it opens,** `doctor` grows a `camera` row with the frame size in it, or `no frame`
     if it opened and then gave nothing.
   * **When it does not,** that is a refusal, and it happens before the arm is touched, so a
     wrong index costs you nothing but the message. Try another index, add `?backend=msmf` if
     the camera listed and would not open, or drop a size or a rate you pinned and let it keep
     its own mode, which is the default.

   **See what the pilot will see.** That means an MCP session carrying the same url, because a
   daemon started without it has no `observe` verb at all:

   ```bash
   uv run roboglot serve-mcp --robot arm-01 --camera-url "opencv://1"
   ```

   Then `robot_observe` from the client. What comes back is the frame and a line of detections,
   and on a real desk that line is usually nothing: the detector looks for the orange ball a
   mock draws, which [the adapter page](README.md#camera) explains.

   **Aim it at what you want watched, and check what it crops.** On the bench it framed the
   gripper and cut off the raised arm. So the LLM ended up verifying its own waves from the
   joint readings rather than from the picture, which is a thing it can do and not a thing you
   should count on.

   **More than one camera.** `--camera-url` repeats, and this arm is the only body that reads
   more than one. Every other body refuses a second one and names who takes several.

   ```bash
   uv run roboglot robot edit arm-01 \
       --camera-url "opencv://1?name=top" --camera-url "opencv://2?name=side"
   ```

   | Rule | Why |
   |---|---|
   | with several, every url carries `?name=` and the names are unique | the name is what the LLM, a pick policy's observation and `frames/NNNN-<name>.png` tell the views apart by |
   | an index may not repeat | two entries for one camera is a typo, not a setup |
   | the **first** url is the primary | it is the camera `--fov-deg` describes, the one the `camera:` detections line reports, and the only one the verbs that steer by sight read: they run at 10 Hz, and fetching every camera there would blow the deadman window |
   | a camera that stalls later costs its own picture and nothing else | `report_state` then says `CAMERA DOWN: <name>`, and `doctor` gives each one a `camera <name>` row |
   | if the **primary** is the one that died, the others still reach the LLM and the detections line reports nothing seen | a bearing read off a different lens would point somewhere else |
   | a second camera that will not open refuses before the arm is energised | and it lets go of the first, so a wrong index still costs you nothing but the message |

   Get the `?name=` wrong and you get the rule back, before anything is touched. The first part
   of it, the rest being the list of keys a camera url takes:

   ```
   ✗ error: lerobot:real at COM5: lerobot real: --camera-url 'opencv://1': it has no ?name= and 2
            cameras were given. With several, every url names its own camera, opencv://1?name=top
            --camera-url opencv://2?name=side, because the name is what the LLM, a pick policy and
            frames/NNNN-<name>.png tell them apart by.
   ```

   **It costs what it sounds like.** Every frame reaches the LLM each step, labelled with its
   camera name, on Claude, both OpenAI APIs, Gemini, and any OpenAI-compatible local server with
   `--vision` on.

   * The last two exchanges keep their images, so two cameras is four pictures in every request
     rather than two, on every step, for the length of the run. It is up to eighteen on the
     Claude LLMs that bind their thinking (Opus 5.5, Fable 5.2, Sonnet 5.5, Haiku 5.5 and Fable
     5.1), whose old frames are trimmed every eight exchanges rather than on every one.
   * A local server or an LLM that takes one image per message will refuse outright, and the
     answer there is a single `--camera-url`.

9. **Rehearse the whole thing with `--dry-run`, which sends the arm nothing.** This is the last
   step before anything moves, and it is the one that tells you whether the parts you cannot see
   are working. It costs an API call or three and is the cheapest rehearsal you will get. Give
   it the camera from step 8 if you have one (the last part of this step says why).

   ```bash
   uv run roboglot run --goal "roll the wrist ten degrees, then stop" \
       --robot arm-01 --llm anthropic --max-steps 3 --dry-run
   ```

   A dry run connects to the arm for real and holds the connection open. Read-only verbs
   actually run, so `report_state` reads the servos, and the heartbeat keeps its round trip
   going the whole time. Everything that would move a joint is printed and skipped:

   ```
   ⚠  gate    dry_run: skipped would run move_joints, sent nothing (positions={'wrist_roll': 10.0},
              duration_s=2)
   ✓  result  move_joints ok: [dry-run] move_joints not sent (0.0 s, 0 intents)
   ```

   Read two things off it:

   * **That the LLM reached for the verb you expected,** with arguments that look sane, rather
     than for something you had not thought about.
   * **That the arm answered every heartbeat for the length of the run.** An arm that drops out
     here would have dropped out mid-move in the next section.

   **It never moves the arm, and that includes the rest pose.** It neither drives the arm there
   at the start nor puts it back at the end. So an arm that was away from its rest pose when you
   started is still away from it when the dry run finishes, and Roboglot keeps torque on rather
   than dropping the arm there.

   **Two dry runs on the bench on 2026-09-15 ended early,** and both endings were the machinery
   working rather than failing.

   * One stopped with `the arm did not answer: TimeoutError` after a single heartbeat round trip
     failed, and nothing like it happened again all afternoon. That is the abort you want, at
     the cheapest moment to get it.
   * The other stopped before it began, because the pilot answered `uncertain` to the
     feasibility question and the human at the keyboard said no.

   **Watch for your run ending on a heartbeat.** One way that first failure could have happened
   was found afterwards and closed in 0.15.0, and nothing says it is the one that happened. A
   call to the arm spent its deadline on whatever the event loop's thread was doing, a pilot's
   SDK parsing its first response or a frame being encoded among it. So a heartbeat the arm had
   answered in time could stop the run. Now only time the bus is busy spends it.

   The camera is for this: the detector that reads its pictures still runs on that thread, as
   the pilot's SDK does.

   * **If a run does end on one,** the line names the call and its budget, as
     `a LeRobot call (...) has not come back within 1 s`, `came back after its 1 s were spent`
     or `waited 1 s for the bus and never went out`, and never ends at a bare `TimeoutError:`.
     Report that line word for word.
   * **Either way,** report the `bus_call` row of `final_state.extras.timing` in the run's
     `summary.json`, its `p99_ms` and `max_ms`. That row times each call from when it was asked
     for until the run saw it end. It counts the wait for the bus and time the loop's thread
     spent elsewhere, and is not how long the bus alone took.

## Moving, one joint at a time

From here the arm moves. There is no command that runs one verb, so either:

* **Drive the daemon from an MCP client.** Run `roboglot serve-mcp --robot arm-01`, then
  `robot_run_verb`, which is what these steps assume. The camera comes with the name if you
  stored it in step 8, and a session with no camera has no `observe` verb at all.
* **Give an LLM a goal narrow enough to reach one verb.** Run `roboglot run --goal "..." --robot
  arm-01 --llm anthropic --max-steps 3`. `--llm fake` will not do: it answers a free-form goal
  with a fixed script that ignores it.

**Both drive the arm to its rest pose once they have connected,** before you get a turn,
and back to it before they let go. Each counts 3 seconds for your hands first, only where the
arm is away from its pose: the MCP session says so in its log, and only a Ctrl-C where it runs
stops it.

So start each with the arm lying in its fold and your hands out of its way. An MCP session
refuses to start at all if it cannot get there, which is the same rule as the run's, moved to the moment the daemon
comes up.

[Part 2 of the first run](first-run.md#part-2-from-claude-over-mcp) is that MCP session at
walking pace: which client to configure and how, what each tool answers, what every refusal
means, and which moments move the arm without anybody asking for it.

> [!WARNING]
> **To put down an arm that is holding itself up,** which steps 13 and 14 leave you with, do one
> of these before the next step:
>
> * Clear its way, then support it while `roboglot robot release arm-01` connects. Once that has
>   printed where the arm is, it says it folds the arm in 3 seconds: take your hands away then.
>   It folds the arm to its rest pose, closes its gripper and lets go of it there.
> * Cut its power with your hand under it.

10. **`gripper` open, then closed on nothing, and watch which way it goes.** Roboglot assumes
    100 is open and 0 is closed, and that is an assumption about how your arm was assembled and
    calibrated, not a fact about the model. If yours runs the other way, **stop here** and say
    so in an issue: everything Roboglot believes about holding something rests on this, and it
    would be believing the opposite.

    The bench arm on 2026-09-15 ran the way Roboglot assumes. Commanded 100 it reported 98 and
    stood open, and commanded closed it reported 3 with the jaws nearly touching. That is one
    arm, built and calibrated by one person, which is why this step is still here.
11. **One joint, small, in the middle of its range.** `move_joints` with `{"wrist_roll": 10}`.
    It takes the `duration_s` it is given, five seconds when none is, and stops.
    * **The cap.** However short that time, the arm moves at most 5 degrees per action re-sent
      ten times a second, so 50 degrees a second. `ROBOGLOT_LEROBOT_MAX_STEP_DEG` lowers that if
      it looks fast in the room.
    * **Try it twice,** once with `"duration_s": 0.2`, which for ten degrees is the cap, and
      once with a few seconds, and check the second is visibly slower.
    * **For scale,** the free-form goals on the bench on 2026-09-15 came out as wrist-roll waves
      of about plus or minus 27 degrees, and as wider poses with `shoulder_lift` at -39 and
      `elbow_flex` between 24 and 30. Nobody wrote down whether 50 degrees a second looked right
      standing next to it, which is why that question is still at the foot of this page.
12. **Ask for something out of range.** A goal of 170 on a joint whose travel is about 100
    either way. It is refused with the range in the reason and nothing reaches the arm.
    * **Use any body joint except `wrist_roll`.** That one is recorded as a full turn at
      calibration, so its range is -180..180 and this refusal cannot fire on it.
    * **Why do it deliberately.** LeRobot does not clamp a degrees goal, and the servo is the
      only thing downstream of it.
13. **Pull the USB cable mid-move.** The run should end within about a second, saying the arm
    did not answer. The arm holds its last goal under torque: it must not sag and it must not
    carry on.
    * **Nothing folds it.** Roboglot cannot drive an arm it cannot reach, so the arm stays where
      it stopped, holding itself up, which is the safe half of the two ways this could end.
    * **The note the run closes with cannot say so.** It says Roboglot cannot tell whether the
      arm is holding itself up, and to hold it and cut its power. Nothing is asked, because the
      arm did not answer.
    * **Before you plug it back in, put a hand under the arm.** Every command that reconnects, a
      run, `doctor` or `roboglot robot release arm-01`, takes torque off every motor for a
      moment. Then put the arm down as the warning above says, or park it with
      `roboglot doctor --robot arm-01`, supporting it while it connects and taking your hands
      away when it says so. Do not use a run for it, which folds the arm as soon as it has
      connected.
    * **Report the line the run ended on word for word.** Since 0.15.0 a call that ran out of
      time names itself and its budget, as in step 9, and one that failed says what failed.

    **If a connect ever says `connect failed once the arm was energised`,** here or at any later
    one, ending `hold the arm, and cut its power`, keep your hand under the arm. Check that it
    is still holding once Roboglot has exited, and report the line and whether it held.

    * **What that is.** A connect can fail after LeRobot's own connect has switched torque on
      and before Roboglot has read the arm, when that first read is not answered. Such a connect
      used to be left to a later disconnect, which took torque off wherever the arm stood. Since
      0.15.0 it closes the port with torque kept and says so.
    * **You are not asked to cause it.** The window is the few reads between the two, too short
      to time a pull into by hand.
14. **Ctrl-C mid-move,** with your hand on the switch. Roboglot's kill switch sends `stop`,
    which re-sends the present position as the goal. The arm should freeze where it is rather
    than sag, and rather than finish the motion it was in the middle of.
    * **The freeze is not the end of it.** With a rest pose recorded in step 6, Roboglot then
      folds the arm back to that pose and lets go there, because that is the one place letting
      go is safe. Expect that motion, and keep the hand on the switch through it.
    * **One joint the freeze does not hold:** one the move was lifting out of a fold past its
      travel. Every goal past the travel is the edge to the servo, so that joint keeps rising to
      the edge whatever the stop does, and the switch is the only thing that stops it there.
    * **A run that ended by itself is different.** It folds too, and there your first Ctrl-C or
      `q` stops the fold and holds the arm where it is, with nothing released.

    **A second time, with a second press.** Put a hand under the arm and the other on the
    switch. Press Ctrl-C, then press a second Ctrl-C during the fold back to the rest pose. That
    press skips Roboglot's close, so nothing lets go on purpose. The arm should still hold where
    it stood once Roboglot has exited, rather than fall when the process lets go of it. Before
    0.15.0 that exit could take torque off and drop it, which is why the hand goes under it
    first. Then put the arm down, as the warning above step 10 says.

    **A third time, with one Ctrl-C and a fold that stalls.**

    * **Put firm foam in the fold's way, and no hand.** Before the Ctrl-C, put a block of it
      where the forearm comes down, and keep one hand on the switch. The body joints have no
      torque cap: in [E172](../../examples/lerobot/e172/README.md) the arm did not stop for a
      hand, and pushed on until its time ran out. Soft foam it squeezes, and that could not be
      pulled out while torque was on.
    * **Watch it miss.** The rest move should stop against the foam and hold the arm there. The
      next bullet's question comes as well where it pushes on until its time runs out.
    * **Let the question run out.** At a terminal the run then asks you to clear the arm's way
      and press Enter for a second fold, the first of the two questions in step 6. Let its 60 s
      run out, so torque stays on: the arm should stay where it stopped.
    * **Read the close's line.** It says the arm is not at its rest pose, and names the joint
      furthest from it with where it reads and its goal. It says that joint has stopped moving,
      or that the time ran out, and goes on `so torque was left on and it is holding its pose`.
      It is also the close reading back what it asked the disconnect to do, where it used to
      assume it.
    * **The joint and its angles** are said once, where until 0.15.0 they were said twice. Twice
      with two different angles is right as well: that is the close's own read finding the joint
      somewhere other than where the move stopped it.
    * **Once Roboglot has exited** the arm should still be holding. A line that says instead
      that Roboglot `could not keep torque on, so the arm was released where it stood` means the
      disconnect let go after all, which an arm Roboglot built should never do. Report it, and
      whether the arm dropped.
    * **Report** the line as it came, and whether the arm moved after it had stopped. Then put
      the arm down, as the warning above step 10 says.

    **Then twice more, for the two questions** a fold that missed asks at a terminal, each time
    with one Ctrl-C and the foam in the fold's way as above.

    * **The first time, answer the first question.** Take the foam out, keep both hands out of
      the arm's path, and press Enter. The arm should fold the rest of the way, the run should
      say `the arm reached its rest pose this time`, and the close should let go of it there.
    * **The second time, leave the foam where it is and press Enter,** so that the second fold
      misses too. Only then should the second question come, saying that Enter now takes torque
      off where the arm stands and that the arm will drop.
    * **Put a hand under the arm and take its weight before you press that Enter.** It should go
      limp into your hand, and the run should say
      `the arm is in your hands, so put it down before you let go of it`. Put it down.
    * **Report** whether each question came when it should have and at no other time, whether
      the second fold set off from where the first had stopped, and where the arm went when
      torque came off.

    **If there is time, once more** with Enter at the first question and a Ctrl-C while the
    second fold is moving. That press should not quit. It should stop the fold where it is, at
    most a step cap past where you pressed, keep torque on, and still end the run with its close
    and its summary, saying `the fold was stopped where it was, and nothing was released`. Then
    put the arm down, as the warning above step 10 says.

    **What has run on an arm:** the first question and the second fold in
    [E172](../../examples/lerobot/e172/README.md), the second question in
    [E173](../../examples/lerobot/e173/README.md) and a Ctrl-C during the first fold in
    [E175](../../examples/lerobot/e175/README.md). No log shows one during the second.

## Handing the arm over, and taking it back

A person can have Roboglot take torque off a robot in two ways. Both do it at the fold you
recorded in step 6, the one pose the arm is known to hold without any:

* **`--by-hand`** on a run, which the next two steps try.
* **`roboglot robot release`,** which folds the arm to that pose first.

**Wherever the arm stands,** it comes off only on Enter at a question that says the arm will
drop. The release and a run at a terminal put it after two folds missed. Over an arm with no
rest pose, the release puts it before it connects, and `doctor` once it has read the arm (step
6).

**Everything below rests on that pose being right,** which is why these two steps come after the
ones that drove the arm there and back rather than before them.

**What the flag wants** is the registered name from step 6 with a pose against it, and a
terminal, because somebody has to press Enter. Without the pose it is refused before anything is
touched, as every run of an arm with none is. There is no rehearsing this one with `--dry-run`,
because a dry run moves nothing and this takes torque off an arm:

```
✗ error: arm-bare (lerobot:real) has no rest pose recorded, so at the end of a run, a dry one
         included, there is nothing to fold it to, and it would be left holding itself up wherever
         it stopped
  roboglot robot rest-pose arm-bare
```

15. **Set the starting pose yourself with `--by-hand`.** Run the lookout for this one. No verb
    in it moves a joint, so the only things that move the arm in the whole step are your own
    hands and the rest move at each end, which is as small as this can be made.

    **Watch for the moment torque goes, with a hand under the arm.** The arm is driven to the
    rest pose first, exactly as in step 7, and then torque comes off it there. Start with it
    lying in its fold, where there is nothing to drive, so that your hand is not in the fold's
    way. The fold is the shape you chose in step 6 because the arm holds it limp, so it should
    settle and stay where it is.

    * **If it sags or drops further,** the recorded pose is not one it holds on its own. Fold it
      somewhere it does and record that instead.
    * **The one expected exception** is a joint the run named as recorded past its travel. It is
      let go at the edge of the travel rather than in the fold, and it is free to drop the rest
      of the way, so have your hand under that joint in particular.

    ```bash
    uv run roboglot run lerobot-lookout --robot arm-01 --by-hand
    ```

    This is the only moment the hand-off releases it, because that release is refused anywhere
    but that pose. Then it waits for you, and says what it is waiting for:

    ```
    the arm is yours: torque is off at its rest pose, so lift it, put whatever it needs in
    the gripper, close the gripper on that, hold it where you want the run to start, and
    press Enter
    ```

    **That prompt does not say one thing: every body joint has to read inside its calibrated
    travel when you press Enter.** Above all that means a joint the run named as recorded past
    its travel. It was let go at the edge and may have settled back into the fold, so lift it
    clear first.

    Press Enter with a joint still past its travel and Roboglot does not take hold. Torque stays
    off, the run stops, and it names the joint to lift inside its travel. If you had not lifted
    the arm at all, it says the arm is still limp at its rest pose.

    **Now take it.** Lift the arm, put something in the gripper, squeeze the jaws shut on it
    with your fingers, hold the arm where the work should start, and press Enter.

    * **How Roboglot takes hold.** It writes the pose you are holding as the goal **before** it
      switches torque back on, writes it again afterwards, and reads every joint back. Nothing
      upstream documents what a servo does with the goal it was last told when it is
      re-energised, and the goal this one was last told is the fold.
    * **Your cue** is the line with what it read back:

    ```
    holding the pose you set, you can let go. It is at elbow_flex 40, gripper 35,
    shoulder_lift -20, shoulder_pan 0, wrist_flex 15, wrist_roll 0
    ```

    **Let go, and watch the arm rather than the terminal.** Whether it stays where you put it is
    the first of the two questions the hand placed start adds at the foot of this page. Those
    angles came off `lerobot:mock`, which holds whatever it is told.

    * **A joint that moved more than five degrees** between the two reads is refused by name,
      and the run ends before the LLM gets a turn. So anything Roboglot accepted moved less than
      that, and the angles it printed are what to read against where you thought you left the
      arm.
    * **A joint you placed outside its calibrated travel** is refused before torque comes back
      on at all. The refusal names it, where it reads and its travel, the arm stays limp in your
      hands, and the run ends. Check on the arm that nothing after that line moves it or puts
      torque on it: not the stop, not the fold, and not moving the joint back inside while the
      teardown runs. The last line should say it is limp in your hands.
    * **If the refusal instead says Roboglot could not confirm whether the arm has torque,**
      hold the arm as though it may move or drop, and cut its power. Nothing folds it then
      either.

    The pilot's clock starts when you press Enter rather than at the rest move, so a minute
    spent finding a pencil is not a minute out of the task's `max_minutes`.

    **At the other end** the arm is holding whatever pose the run ended in, and you are asked
    before anything opens:

    ```
    the run is over and the arm is holding where it ended. Take hold of whatever is in the
    gripper and press Enter: the gripper opens all the way, and 3 s later the arm folds up
    and the gripper closes again, so take your hands away as soon as it is open. Leave it
    and the arm folds up with the gripper shut
    ```

    1. Take hold of what is in the jaws first.
    2. Press Enter once, with nothing typed on the line. The gripper opens all the way while you
       have it, a few seconds from shut at the default step cap.
    3. A line then says the arm folds in 3 seconds. Take your hands away in those seconds. A
       Ctrl-C or `q` in them or in the fold holds the arm where it is.
    4. Once the fold has arrived the gripper closes again, so keep your hands out of its jaws. A
       press stops it where it is.

    And where it goes another way:

    * **No press quits a `--by-hand` run,** however many there are.
    * **A gripper that cannot open** is said out loud, and the arm stays where it is, since you
      are being told to reach in.
    * **A second Enter,** or one within 2 seconds of the last one, answers nothing and says so.
      Take your finger off it, wait and press it once.
    * **No answer.** The question stands for two minutes and then answers itself by leaving the
      gripper shut. So an arm nobody came back to folds up holding what it was given rather than
      dropping it on the bench.

    **Once that has worked, do it again with a task that moves:** a pencil in the gripper, the
    arm set down on the paper, and a goal short enough to read in one line. That is the second
    of the two questions the hand placed start adds down there, and nobody has an answer to it
    either.

16. **Ctrl-C while the arm is still in your hands**, which is the one window Roboglot has where
    a robot is limp and the software is waiting. Do it on the lookout run again, with the arm
    lifted and held, and take whatever the jaws are closed on out before you press.

    > [!WARNING]
    > The arm energises under your fingers and then drives itself down. **Keep hold of it until
    > Roboglot says to take your hands away**, 3 seconds before that fold, and keep your other
    > hand on the switch. It is the one Ctrl-C on this page that starts with the arm in
    > somebody's grip.

    * **The stop takes hold first.** Every ending begins with a stop. On an arm somebody is
      holding, torque comes back on where your hand has it rather than where it was released,
      because a goal sent to a limp servo would be a stop that stopped nothing.
    * **Then the arm folds** to its rest pose and lets go there, the same motion step 14 ends
      with. Roboglot says it folds in 3 seconds, and another Ctrl-C or `q` in those seconds or
      in the fold holds the arm where it is.
    * **Only with every joint lifted inside its travel.** With one outside it, a fold recorded
      past the travel that you did not lift the arm out of included, the stop does not take
      hold. You are told so once, naming the joint and where it reads. Torque stays off, nothing
      folds, and the arm is yours to put down.
    * **Nothing asks you about the gripper** on this path, because the run never reached the
      pilot. The fold drives the five body joints and never the gripper, so whatever you left in
      the jaws folds up with the arm.
    * **The record** is an abort like any other. One `hand` line in its log says the arm was
      released, and nothing after it says anybody took it, or, where the stop's take-hold was
      refused, a second one says so.

## The gripper, and only then a policy

Last come a grip, and a learned policy that drives the arm itself.

17. **Close the gripper on something soft and forgiving.** A foam block, not a cup. It should
    stop short of shut, `report_state` should say it is holding, and `stop` should not drop it:
    a hold deliberately leaves the gripper's goal alone. Then `place` to let go.

    **Check the holding.** Since 0.15.0 it is judged on the reads the verbs make and on none of
    the heartbeat's, because where those land among a verb's is chance: the heartbeat reads the
    arm twice a second whether or not anything is moving.

    * **What to see.** The `gripper` verb should say `gripper closed on something`. Then call
      `report_state` straight away, and again after ten seconds with nothing sent.
    * **Report** what the verb said and what each read said about holding, with the gripper's
      value.
    * **A fault** is a grip that stopped between 8 and 90, the band at the foot of this page,
      and still ended the verb on `gripper did not close: gripper is at ... with a goal of 0,
      and it has stopped moving`, or a read after it said it was not holding. That is the verbs'
      own reads being too few to call the gripper settled, which is the one thing this change
      could have broken here: report it.
18. **Hand the arm to a learned policy, and only after every step above. Keep a hand on the
    switch.** `pick` and `manipulate` reach this arm through a policy server, a process of its
    own that no checkpoint ever leaves. Run `roboglot policy serve` in a second terminal, with
    `roboglot[lerobot-vla]` in a Python 3.12 or 3.13 environment, and give the run
    `--policy-url http://127.0.0.1:9875` ([guides/policies.md](../../guides/policies.md), and
    [section 16 of the first run](first-run.md#16-optional-hand-the-arm-to-a-learned-policy)).

    **Know what holds the arm while a policy drives it.** It is Roboglot's, not LeRobot's:

    * **Speed.** It moves no joint faster than a verb may, the verbs' 50 degrees a second at the
      default step, whatever the policy's rate.
    * **Travel.** A goal past the travel is clipped and counted rather than refused, and a joint
      reading outside its travel is left out of every goal.
    * **Stops.** It stops a `pick`'s policy the moment something is held. It holds the arm on a
      hot joint, torque off, a dead camera, a goal that is not a number, a goal held past the
      travel, a policy that stops answering or a stop from anywhere.
    * **A joint that reads past its travel is the exception** to the speed cap. The servo would
      take any goal for it as the end of the travel and drive there at its own speed, which is
      why a policy's goals leave it out. A rise a move had already started goes on whatever
      Roboglot sends.

    **Start with a scripted policy** that needs no torch and moves nothing,
    `roboglot policy serve --policy scripted:hold`, which holds the arm where it reads, and a
    pilot that asks no LLM:

    ```bash
    roboglot run --goal "hold the arm where it is" --robot arm-01 --policy-url http://127.0.0.1:9875 --controller vla
    ```

    It asks you three things:

    1. whether the arm should try at all, since its verdict is always `uncertain`
    2. whether to start the segment, since a goal asks about each one
    3. at the end, `Did the arm do it?`

    The segment should end on a stall within a second or two, with the arm where it was. The run
    still folds the arm at both ends, so start with it lying in its fold.

    **Then `scripted:sweep`,** which swings `wrist_flex` 5 degrees either side of where it
    started, one swing every 2 s. **Only then a checkpoint** you have checked with
    `roboglot policy check --bench`.

    **Then measure the one number only this bench can give:** how fast the policy's loop runs on
    the real bus while the same laptop infers. The `policy` block of the run's `summary.json`
    has it, `hz` beside `late_ticks`, `starved_ticks` and `round_trip_ms`, and the arm's state
    carries `extras.timing` for every bus call and every tick. Send those back with what
    `roboglot policy check --bench` said on the same laptop, and say which policy it was.

## What to report

A report that says it did not work is worth as much as one that says it did.

[Open a LeRobot hardware
report](https://github.com/rokbenko/roboglot/issues/new?template=lerobot-hardware-report.yml),
which asks for exactly the questions below, or a plain issue with these files:

* **`roboglot doctor` output.**
* **`runs/<timestamp>-<name>/terminal.txt`** from the run. It is the whole session as plain
  text, opening with the command that started it and the version that ran it, so it is usually
  the one that answers what happened.
* **`transcript.jsonl`** beside it, when the question is about one record rather than the
  session, such as what `report_state` read back off the joint that moved.

The steps you drove from an MCP client have neither file, because a session writes nothing run
shaped, and [M14 of the first run](first-run.md#m14-what-to-report) lists the four things that
stand in for it there.

**Read the run's text file before you paste it** ([SECURITY.md](../../../SECURITY.md)). The
command line at its top has the values of `--api-key`, `--token`, `--host-token`,
`--policy-token` and `--decision-key` replaced, and a password or a credential-named query
parameter taken out of
`--base-url`, `--address`, `--camera-url`, `--decision-url` and `--policy-url`. Nothing else on
the screen is.

### Four things the first afternoon did not answer

They still need a real arm:

- **Whether the holding band is anywhere near right.** Roboglot calls it holding when the
  gripper is told to close, settles, and settles between 8 and 90 of 100. The gripper on
  2026-09-15 closed on air, not on an object. The one object on record since is a thin pen,
  which left the jaws at 4, below that band ([E119](../../examples/lerobot/e119/README.md)).
- **What a joint reads in degrees Celsius**, cold and after ten minutes of work. Roboglot
  refuses to move at 60, below the servo's own 70 cut-off, and both numbers are Feetech's
  documentation rather than anything measured here. Nothing on the bench ran long enough to find
  out what the second number is. LeRobot 0.7.0 surfaces no overload or overheat alarm at all, so
  that read is the only heat guard Roboglot has.
- **Whether 5 degrees an action felt right.** The figure is Roboglot's own choice for a first
  run, not anything upstream recommends for this arm, and nobody has said whether it looked
  right standing next to the arm.
- **Whether a stall is caught.** Hold a joint gently against its goal and see whether the verb
  fails with where it stopped. It is called once the move's `duration_s` is up, so on a slow
  move the joint pushes that long first. Nobody has done this to a verb yet. The rest move's
  check has fired on an arm: on 2026-09-23, by accident, when it drove a folded shoulder into
  its servo's own limit, and in [E173](../../examples/lerobot/e173/README.md), on a fold a soft
  roll held back. So the question is answered for one and still open for the other.

### One the discrete stepper brought

Nobody has any answer to this either. `--decision-llm` is off unless you name one and postdates
that afternoon, so **leave it off for every step of this checklist**. A first run is about
proving the arm, and one more moving part between you and it is the opposite of what that wants.

Afterwards, `--decision-llm jev --decision-mode shadow` changes nothing about a run and records
what the decision LLM would have chosen on each turn beside what the pilot LLM actually chose.
Two numbers come out of it that exist nowhere yet, for
[`jev`](../../guides/decision-llms/jev.md) and for every other decision LLM Roboglot names
alike:

* how long one takes to answer a real arm's state
* how often it agrees with the pilot LLM on one

Each one's page asks for exactly those two under *How to help*. The task built for it is
`arm-grip-check`, which also happens to be the one that asks the holding-band question above
([guides/decision-llms/README.md](../../guides/decision-llms/README.md)).

### Two the hand placed start brought

`--by-hand` postdates that afternoon too, and first ran on an arm on record in
[E119](../../examples/lerobot/e119/README.md).

- **Whether the arm stays where you put it when torque comes back on.** What Roboglot writes and
  reads back, and why, is [above](#handing-the-arm-over-and-taking-it-back). Whether a real
  SO-101 holds, twitches or sags in that second is the thing only somebody standing over one can
  say. Roboglot did not refuse in [E119](../../examples/lerobot/e119/README.md) or
  [E171](../../examples/lerobot/e171/README.md). Name the joint that moved and how far, and say
  whether a loaded arm behaved differently from an empty one.
- **Whether a gripper you closed with your fingers keeps a pencil through a drawing move.** The
  squeeze your hand left is written back as the gripper's goal when torque returns, and a
  position is not a grip: nothing on this arm reports force. Roboglot says it is holding nothing
  on a hand placed start, because closing on an object is what makes this body say otherwise.
  Put a pencil in it, run something that draws, and say whether it was still there at the end.

### One the bench of 2026-09-23 brought

It applies only if a run named a joint as recorded past its travel:

- **Whether a joint let go at the edge of its travel settles onto its fold.** Roboglot parks it
  at the edge, releases torque there, and says it is free to settle the rest of the way. That
  says what Roboglot does and not what the joint will do. Whether it drops or eases down, and
  whether one folded past the *top* of its travel settles at all, is for the arm's weight and
  its servos to answer.

  Say which joint, how far the note said it had to go, and what it did. Then calibrate folded,
  record the pose again, and say whether the note went away.

### One the paced `move_joints` brought

It has run on an arm in [E118](../../examples/lerobot/e118/README.md), six moves of 12 s each,
whose log does not say how they looked:

- **Whether a slow move is smooth.** `move_joints` walks its goal out a tenth of a second at a
  time across the `duration_s` it is given. Say whether a move of several seconds looked like
  one motion or a staircase, and whether it arrived when the time was up.

### Two more that only an arm can answer

- **What the gripper reads on a real pen**, against the band that infers holding. A thin one
  read 4 in [E119](../../examples/lerobot/e119/README.md), below the band.
- **How fast a policy's loop runs on the real bus** with the server inferring on the same
  laptop, step 18's number.

### What LeRobot 0.7.0's bus does on an arm

An arm has run on it since 2026-11-10, and no log answers these in full:

- **Whether an arm calibrated on 0.6.1 still reads as calibrated**, with every joint's travel as
  it was and a reading at a fixed pose within a tick of 0.6.1's (step 6). The travel has one
  answer: [E118](../../examples/lerobot/e118/README.md), on 0.6.1, and
  [E171](../../examples/lerobot/e171/README.md), on 0.7.0, tell the pilot the same travel for
  every joint.
- **Whether a second program on the arm's port is refused as it opens it.** Keep a hand under
  the arm while it tries: a doctor that does get the port switches torque off every motor for a
  moment. Run `roboglot doctor --robot arm-01` in a second window while step 7's run holds the
  port, on Linux and macOS above all, where the old bus let the two talk over each other.
- **What the arm says with its servo supply off, and with one servo's cable out.** Fold it to
  its rest pose first.
  - With the supply off, run `roboglot doctor --robot arm-01`. Every motor should be missing,
    and the refusal should send you to the arm's cables and power. A run in
    [E211](../../examples/lerobot/e211/README.md) with the supply off found no motor on the port
    and said to check the arm's cables and power.
  - Then, with the supply still off, unplug the cable into the gripper's servo, switch the
    supply back on and run it again. The refusal should name `gripper`.
  - Report how long each took to be said, and the USB pull of step 13 the same way.
- **Whether a stalled gripper or forearm still stops the move.** LeRobot 0.7.0 raises nothing
  for an overload, so Roboglot's stall check and its 60 °C refusal are what is left. Try it on
  the forearm stopped by foam in step 14's third Ctrl-C, and on the gripper closed on foam in
  step 17.

### Two with one answer each, from one arm on one laptop

A second answer is what turns either of them from an anecdote into a fact:

- **Which end of the gripper's 0..100 range is open.** Roboglot assumes 100. That arm agreed
  (step 10), and which end yours opens at is still a question about how it was built and
  calibrated rather than about the model.
- **Which OpenCV index the camera turned out to be**, if you brought one, and whether it needed
  `?backend=msmf`. That laptop's answer is in step 8. Nobody can guess yours.

The `real` row in [adapters/status.md](../status.md) was flipped on 2026-09-15, and it says what
that arm did and what fell over afterwards. The next report either widens that row or
contradicts it, and the one that contradicts it is worth more.
