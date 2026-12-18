# AlohaMini: the order to try it in

Nothing in Roboglot has run on an AlohaMini. This is the order to find out in, written so that
each step can only fail in a way you can recover from.

This robot is unusual, and the unusual thing is what makes the order matter: **as upstream
ships it, the arms are limp.** `configure()` disables torque on both arm buses and both
`enable_torque()` calls are commented out. So a stock host is the safest thing to bring up
first, because the arms cannot hold, drop or pinch anything. Roboglot's own host wrapper is
what switches torque on, and that is when the arms become a thing to think about. Read
[adapters/alohamini/README.md](README.md) first.

## Before you power anything

1. **Clear the lift's whole travel**, top and bottom, and the arms' sweep. The lift is a
   600 mm motorised axis and nothing upstream states its speed in mm/s, so Roboglot's own
   duration estimate for `lift` is an assumption, not a measurement.
2. **Calibrate first.** The lift's velocity operating mode is set only inside `home()`, and
   `home()` runs only when the robot is calibrated. An uncalibrated robot is one where the
   lift will not behave as this page describes.
3. **Know that `home()` leaves the lift moving.** It drives down at full speed, and the write
   that would zero that register afterwards is commented out upstream. Something must send a
   zero. Roboglot sends `stop` as its very first command after connecting, for exactly this
   reason. But if you drive the host by hand before Roboglot connects, the lift is still
   travelling.

## On the stock host, arms limp

There is no command that runs one verb. Either:

* **Drive the daemon from an MCP client.** Run
  `roboglot serve-mcp --robot alohamini:zmq --address tcp://<host>:5555`, then
  `robot_run_verb`. These steps assume this.
* **Give an LLM a goal narrow enough to reach one verb.** Run `roboglot run --goal "..."
  --robot alohamini:zmq --address tcp://<host>:5555 --llm anthropic --max-steps 3`.
  `--llm fake` will not do: it answers a free-form goal with a fixed script that ignores it.

4. **Start upstream's own host**, from a checkout at `92b05d1`, the commit Roboglot read
   ([README.md](README.md) says what an older one does otherwise). Start nothing else that
   drives it: its host takes commands from one client at a time. Then
   `uv pip install 'roboglot[alohamini]'`, which installs the `roboglot-alohamini` package and
   pyzmq and nothing of upstream's, and

   ```bash
   uv run roboglot doctor --robot alohamini:zmq --address tcp://<host>:5555
   ```

   * **With no torque on the arms,** Roboglot refuses `move_joints`, `gripper` and `home_arms`
     and says why. The base, the lift and `stop` work. This is the state to learn the robot
     in.
   * **This host does not say whether the robot is calibrated,** so Roboglot's state shows
     `"calibrated": null`, unknown rather than true.
   * **Its own log shows an error as Roboglot connects,**
     `Invalid actuator target: lift_axis.vel`, once or a few times. That is the first stop, in
     an older host's words, which this one refuses. It is stopped again as it takes it right
     after.
5. `alohamini-lookout`. It moves no wheel, no arm and no lift.
6. **`lift` to a height you can watch**, then `stop` mid-travel, going up and going down, with
   nothing on the lift and nobody near it. Confirm it actually stops, and measure how.
   * **This host has no zero for the lift,** so the stop holds it at the height it was last
     read at, and says so again until it is still. As read from upstream's source, it goes on
     for a few millimetres, comes back for a few and rests.
   * **If it swings, runs on for a second, or `stop` answers that the lift may still be
     moving, stop here** and report what you saw.
   * **Then let a `lift` go all the way.** It ends on a stop of its own, so the lift should
     stand at the height the answer names and not go on from there.
7. **`move` at `vx` 0.1, then pull the network cable.** The base and the lift stop within a
   second of the last command the host took. It sends the arms to where they read then, which limp
   arms should not act on: watch whether they stiffen, and report it if they do. Nothing holds an
   arm with no torque, and the deadman's scope stays `base_and_lift_only`.

## On Roboglot's host, arms live

8. **Switch to `bridge/alohamini/roboglot_alohamini_host.py`.** From here the arms hold their
   last commanded position. Support anything heavy before you start it: an arm somewhere
   awkward will stay there rather than sag, which is usually what you want and occasionally a
   surprise. Start it with `--allow-no-token` to keep reaching it at `tcp://<host>:5555`, or with
   `--bind 127.0.0.1` and reach it through an ssh tunnel at `tcp://127.0.0.1:5555`. With neither
   it refuses to start, since upstream's host would listen on every address with no token.
9. **Know how this host ends.** Upstream's `disconnect()` disables torque again, so a loaded
   arm falls when the host exits. It exits by itself after about 6000 seconds, and also after
   an over-current on a wheel or the lift that lasts. An arm's over-current only goes in its
   log. A joint that strains and makes no headway, against something or under a load too heavy
   for it, is held where it reads, and stays held once what stopped it has gone, until it is
   sent back the other way or the host restarts.
10. `move_joints`, one arm, one joint, small. The values are a normalised −100..100 range,
    **not degrees**.
    * **Then half of that joint's travel with a `duration_s` of 3.** That is longer than the
      second after which the host stops an arm it hears nothing of: it should go all the way.
    * **Then the same way back in 0.2 s.** The verb gives an arm that comes nearer up to two
      seconds more. One that still falls short is held where it stands, with the joint and the
      place in its answer.
    * **Then `gripper`,** with nothing fragile in it.
11. **`gripper` closed on something soft and light, held over a table, and then nothing for five
    seconds.** A second after Roboglot's last command the host sends every joint to where it reads,
    the gripper too, so the hand is no longer told to squeeze. Whether what it holds stays there is
    what this step finds out. Give it nothing that matters until you know.

## What to report

* whether the arms really were limp on the stock host
* how the lift came to rest at step 6, and how far it went first
* what its travel speed actually is in mm/s
* whether the hand at step 11 let go
* whether the over-current trip of a wheel or the lift fired before anything you would have
  wanted it to catch
* whether a joint was ever held, which the host's log says in a line that starts
  `Joint stall suspected` and ends `until the command reverses`, what it was doing then, and
  whether it went again when sent back
* whether the host's log ever said `Arm overcurrent detected`, and what the arm was doing then
* the commit the host was at, which `git -C lerobot_alohamini rev-parse HEAD` says on the
  robot

Open an issue with `runs/<timestamp>-<name>/terminal.txt` from whichever `roboglot run` you
did. It is the whole session as plain text, opening with the command that started it and the
version that ran it, so it is usually the one file that answers what happened.

* **Send `transcript.jsonl` beside it** when the question is about one record rather than the
  session.
* **The steps you drove from an MCP client** have neither, because a session writes nothing
  run shaped, and there the record is the chat itself.

Read that first line before you paste it. The values of `--api-key` and `--token` are replaced
there, and so is a password or a credential-named query parameter in `--base-url`, `--address`
and `--camera-url`. Nothing else on the screen is ([SECURITY.md](../../../SECURITY.md)).
