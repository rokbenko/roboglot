# Roboglot's MOSS bridge

Run this on the rover, beside MOSS's own cockpit, with MOSS's own interpreter. It is the only
Roboglot code that publishes on the rover's bus or starts the arm.

Nothing here has been run on a rover. The order to try it in is
[docs/adapters/moss/hardware-checklist.md](../../docs/adapters/moss/hardware-checklist.md), and the
adapter's page, [docs/adapters/moss/README.md](../../docs/adapters/moss/README.md), has the rest.

## Why it exists

MOSS's cockpit (`tools/moss_cockpit.py`) is the rover's only network surface, and Roboglot speaks
it for everything it can: the state, the pose, the battery, a goal for MOSS's planner, the
explorer and the soft stop. What the cockpit has no command for is the reason this file exists:

- **A velocity command**, with a deadman of its own.
- **A frame that says when it was taken.**
- **The arm.** The maker's pick and drop cycle, and a cancel that leaves the arm holding.
- **The litter mission's stop.** The mission listens to no stop the cockpit sends. Its own
  `stop` RPC ends it, which the cockpit cannot call, and so does `tools/moss-fly.sh stop`, which
  ends the whole stack and the arm's run with it.
- **The base stack's own navigation,** which the cockpit cannot show while moss-arm, started
  after the base, is the newest run it reads.

So the bridge does those five things over HTTP, keeps a deadman for each Roboglot session, and
does nothing else.

## Install it on the rover

`bridge/` ships in Roboglot's sdist and in the repository, never in the wheel, so installing
Roboglot does not give you this file. Copy `roboglot_moss_bridge.py` and `roboglot-moss-bridge.service`
to the rover. Then, from the directory that holds them, as the user that runs MOSS's stack, with
MOSS checked out at `~/moss`:

```bash
sudo install -m 0755 -D roboglot_moss_bridge.py /opt/roboglot/roboglot_moss_bridge.py
openssl rand -hex 32 | sudo install -m 0640 -o root -g "$(id -gn)" -D /dev/stdin /etc/roboglot/moss-bridge.token
sudo test -s /etc/roboglot/moss-bridge.token || echo "no token was written: fix the line above first"
sed -e "s|MOSS_USER|$USER|g" -e "s|MOSS_DIR|$HOME/moss|g" roboglot-moss-bridge.service \
  | sudo tee /etc/systemd/system/roboglot-moss-bridge.service >/dev/null
sudo systemctl daemon-reload && sudo systemctl enable roboglot-moss-bridge && sudo systemctl restart roboglot-moss-bridge
```

* **Its interpreter.** The unit runs the bridge with the checkout's own `.venv/bin/python`, the
  interpreter MOSS's cockpit runs on, because that is where `moss_dimos`, `dimos` and `lcm` are
  installed. The bridge imports them only where it uses them, so a rover missing one still
  answers `/hello` and says which.
* **How it finds the stack.** It reads the stack the way the cockpit does, from dimOS's run
  registry and the stack's own environment, and it reads the stack's numbers again whenever a
  new run starts, so it may start at boot before any stack does.
* **A stack it cannot reach.** A stack whose bus is not LCM, or whose `LCM_DEFAULT_URL` is not
  the bridge's, refuses the twist and the arm until one it can reach starts, and `/hello` says
  why.

### Its flags

| Flag | Default | |
|---|---|---|
| `--bind` | `127.0.0.1` | loopback on purpose |
| `--port` | `9876` | the cockpit is 8904, and 9875 is Roboglot's LeRobot policy server |
| `--token` | `$ROBOGLOT_MOSS_TOKEN` | the token clients must send |
| `--token-file` | unset | read the token from a file, and refuse to start if it is unreadable or empty |
| `--moss` | where `moss_dimos` is installed from | the MOSS checkout, for `tools/moss_arm_play.py` |
| `--fake` | off | a fake bus, a fake arm and a fake mission, no rover |
| `--once` | off | print what `/hello` would say, as JSON, and exit |

### Try it with no rover

On any machine:

```bash
python roboglot_moss_bridge.py --fake --once
```

prints what `/hello` would say about a fake bus, a fake arm and a fake mission. Their track
width, turn ceiling, rest, ramp and arm joints are deliberately not MOSS's, and their timing, the
deadman, the pulse, the pump's rate, the still rule and the start tolerance, is MOSS's own.
Without `--fake` it reads the machine it runs on. On a machine with no MOSS installed that is a
`/hello` with nothing loaded, and this is part of what it printed on Windows:

```
  "publisher": {
    "loaded": false,
    "error": "moss_dimos is not importable here: ModuleNotFoundError: No module named 'moss_dimos'",
    "channel": null
  },
```

## The token and the tunnel

Every request needs the token when the bridge has one. It goes in the `X-Roboglot-Token` header
and is compared in constant time, and a token in a URL is never read, because URLs get logged.
A named token file that is missing or empty refuses to start, and the bridge exits 2:

```
roboglot-moss-bridge ERROR cannot read the token file moss-bridge.token: [Errno 2] No such file or directory: 'moss-bridge.token'. Refusing to start without it.
roboglot-moss-bridge ERROR the token file empty.token is empty. Refusing to start without a token.
```

The bridge binds `127.0.0.1` by default. MOSS's cockpit binds `0.0.0.0` with no authentication
at all, so anything that reaches port 8904 reads the rover and commands it. Reach both from the
laptop through one tunnel instead, and give Roboglot the token:

```bash
export ROBOGLOT_MOSS_TOKEN="$(ssh <rover> cat /etc/roboglot/moss-bridge.token)"
ssh -L 8904:127.0.0.1:8904 -L 9876:127.0.0.1:9876 <rover>
```

* Then `--robot moss:cockpit --address http://127.0.0.1:8904` reaches the cockpit, and the
  bridge on its default port 9876 beside it.
* A bridge on another port goes in the address as `?bridge=PORT`. The token never goes in the
  address.
* Bound anywhere but loopback with no token, the bridge warns and starts, and anyone who can
  reach the port can drive the tracks and the arm.

## What it does

| Path | Method | What it answers |
|---|---|---|
| `/hello` | GET | the protocol and its version, the stack it found, what loaded and why anything did not, the track width, the stop ramp, the shaping it applies and the cameras it has heard |
| `/twist` | POST | `{vx, wz}` published on the stack's pad channel, shaped as below |
| `/stop` | POST | idempotent, never raises, and says what it did and what failed. `{run, session}` scopes it to the base run its caller connected to |
| `/frame?cam=nose` or `?cam=wrist` | GET | the first JPEG that reached the bridge after the request, with the image's own stamp, and whether that stamp says it was taken after the request too |
| `/arm/cycle` | POST | `{pick_pose, from_phase, session}`: the maker's cycle, as a job of that session's |
| `/arm/cancel` | POST | `{id}`: that cycle of Roboglot's cancelled while it runs, and nothing else, which is what Roboglot's close sends |
| `/arm` | GET | the job and how it ended, the joints, the jaw gap, and whether the arm is in its drive pose |
| `/mission` | GET | the litter mission's own `mission_status` |
| `/nav` | GET | the base stack's own navigation, read off the bus: `exploring`, `explore_done`, `goal`, `goal_reached`, which the cockpit cannot show while moss-arm is the newest run |
| `/session/keepalive` | POST | `{session, keepalive_s, started, end}`: one session's keepalive, named by the id its client drew, with what that session started |

### The twist

* **Which channel.** On `moss-explore` it goes out on `/tele_cmd_vel`, and on `moss-nav` on
  `/cmd_vel`, which is the cockpit's own rule. It is sent again at the mission's own 10 Hz while
  it is fresh.
* **After 0.3 s.** After the firmware's 0.3 s with no new request it sends one zero and then
  nothing at all, because every message on that channel cancels MOSS's navigation, a zero as
  much as any.
* **An arc** is kept tight enough that the inner track never reverses, using the stack's own
  track width, because a reversed track is a full power pivot on this base.
* **A turn on the spot** is sent as the maker's own pulses, 0.1 s on and a rest of zeros. They
  are timed here on the rover by one scheduler that wakes on each pulse's own edges, so a pulse
  is on for exactly its 0.1 s whatever the resend rate.
* **Refused.** The twist is refused on `moss-litter`, where the mission owns the base, and while
  an arm cycle runs.

### The arm

* **What it runs.** `/arm/cycle` runs `tools/moss_arm_play.py` from the MOSS checkout as a
  subprocess, exactly as MOSS's own mission does, and reads its progress from the script's own
  lines and its exit code.
* **Its environment.** It runs in the moss-arm run's own environment, read from its `/proc`
  entry, so the script and the drive pose use that run's calibration (`MOSS_ARM_CALIB`). A cycle
  is refused while that environment cannot be read.
* **The cancel** is three steps in this order: stop the script, call `cancel_trajectory` on the
  arm's coordinator, then read the joints twice to see that they hold. Killing the script alone
  cancels nothing: the whole cycle is one trajectory that the coordinator plays to its end.
* **`from_phase: back_to_clear`** is the stow.
* **`/arm/cancel`** runs the same three steps for the one cycle its `id` names, the id
  `/arm/cycle` answered with. It does nothing for a cycle that has ended or that another id
  names, so Roboglot's close never cancels a trajectory it did not start. Every id carries a
  prefix the bridge's process draws, so a bridge restarted since never hands out an id a session
  from before the restart still holds.
* **A script that ends any other way** than done or refused, by an exception, an exit of its own
  or a signal, has the trajectory it sent cancelled and the arm read before its job ends.
  Nothing else would watch that trajectory for lag.
* **Its own session.** The script runs in a session of its own, so a Ctrl-C on the bridge's
  terminal never reaches it, and the bridge's own shutdown cancels a cycle still running.

### The stop

* **On `moss-litter`, the order.** The mission's own `stop` goes first, then at once a zero
  twist, so the base stops whatever the rest takes. Then the end of the mission's own pick and
  the arm's cancel, and only then the wait that confirms the mission's stop.
* **Why that order.** A cycle cancelled under a mission not yet told to stop makes the maker's
  script exit on its lag watch, the mission marks the pick failed, and its next tick sets the
  rover exploring again. A cancel that waited for the confirmation would leave the arm moving
  meanwhile.
* **Off `moss-litter`** the zero goes first and the arm's cancel after it, so a coordinator that
  hangs never holds back the zero.
* **Ending the pick.** The mission's stop leaves its own pick running, and a pick still starting
  sends its one trajectory after any cancel. So the bridge sends the maker's script SIGTERM,
  then SIGKILL if it outlives its grace, before it cancels.
  * The script is found among the stack's own descendants in `/proc`, by
    `tools/moss_arm_play.py` or the stack's `MOSS_PICK_CMD`, and is ended with every process
    under it, a shell's child among them. No other process is ever signalled.
  * A `MOSS_PICK_CMD` of one argument is refused, since a program alone is what the stack's own
    workers may run too. The hello and every stop on `moss-litter` say so, and only the maker's
    script is looked for.
* **The arm step.** Every stop does the same, whoever sends it: `cancel_trajectory`. When it
  finds nothing executing, with no cycle of Roboglot's and no pick of the mission's in play,
  that is all, with no reads and no watch.
  * After any other cancel the joints are read twice, and a hold is never claimed without that
    reading.
  * Two still reads are not a hold on their own, since a trajectory in one of its pauses reads
    still: a last cancel must find nothing executing.
* **A second cancel.** A cycle cancelled while it was still starting is cancelled once more half
  a second later, for a trajectory its script sent just before it was ended. On `moss-litter`,
  once the mission's stop has had its time, the stack's picks are looked for again and ended,
  for one the mission's last tick started after the first look. The arm is cancelled and read
  once more, no sooner than half a second after the first cancel.
* **Confirming the mission's stop.** It is sent without an answer, as dimOS sends every stop, so
  the bridge confirms it by the mission's RPC falling silent, and only for a mission it heard
  answer before.
  * A probe that still hears the mission sends the stop again, since one sent without an answer
    may never have arrived, the gap doubling from 0.2 s each time, so a few go out rather than
    one a probe.
  * The silence counts only when the arm's coordinator answers in the same breath, since with
    both silent the bus itself may be down.
* **When it cannot confirm.** A stop it cannot confirm within 4 s of sending it is reported as a
  failure, and the arm's cancel and the zero have gone out either way.
* **How long it takes.** With every RPC on the rover answering at its timeout a stop answers
  within `STOP_WORST_S`. Roboglot waits that long for it and two seconds more, and its stop
  verb's own timeout covers that wait.
* **The watch after.** After a stop whose cancel found a trajectory executing, or that ended a
  cycle of Roboglot's or a pick of the mission's, the bridge watches the joints for
  `ARM_GUARD_S`, 12 s from the stop's last cancel, the maker's script's startup bound and one
  RPC's timeout. A pick its looks did not find, or a trajectory sent before the stop, can still
  land. Joints that move inside the watch are cancelled again, the arm is called held only once
  it has passed, and meanwhile `/arm` says it watches and `/arm/cycle` is refused.
* **No watch** for a routine stop whose cancel finds nothing executing, a verb's own at its end
  among them.

### The run

* **Which run.** Roboglot's stop names the base run it connected to, and so does every
  keepalive. The bridge goes by whether that run is still alive among dimOS's runs, not by which
  is newest: a second run started beside it by hand changes nothing, and every keepalive answer
  says `run_alive`.
* **When that run has ended,** the owner having restarted the stack, the stop sends the new run
  nothing, no mission stop and no zero, cancels only an arm cycle the stopping session started,
  and says why. A session kept on a run that has gone halts nothing of the new one.
* **A stop that names no run** stops whatever runs.

### The sessions

* **Keepalives.** Every Roboglot transport draws a session id of its own and posts a keepalive
  every half second from its loop's own heartbeat, so a dead process, a dead link and a wedged
  loop all stop them. Each keepalive declares the bridge's own 1 s cap as its period, so the
  window is 3 s.
* **Each session's own word.** Each session keeps its own word of what it started and its own
  end, so a doctor or a second Roboglot never touches a run's session.
* **When one expires.** Three missed periods after a session's last keepalive the bridge halts
  what that session started and nothing else, each expired session in a thread of its own so one
  long halt never delays another. A goal or an exploration it started through the cockpit is
  ended with `stop_explore_cmd`, `stop_movement` and a zero, and an arm cycle it started is
  cancelled.
* **A session that started nothing** halts nothing, so a goal the owner clicked on the cockpit's
  page is left alone. On `moss-litter` the whole stop above runs only for a session that started
  the mission, and a session that only watched the owner's mission leaves it running.
* **What a halted session reads.** Every keepalive answer of a session that was halted says what
  its halt halted, an empty list for none, from the moment the halt starts. `done` is false
  until it has ended, so a session back while a long halt runs reads it at once. Only a halt
  that halted something is counted in `/hello`.
* **Shutdown.** The bridge's own shutdown halts what every live session started.

## The cockpit's idle stop

MOSS's cockpit stops an idle `moss-nav` or `moss-explore` stack after 300 s with
`tools/moss-fly.sh stop`, which ends every dimOS run, the arm's included, and the arm's adapter
turns its torque off as its run ends.

* **While Roboglot is connected,** it sends the cockpit's keepalive from its loop's own
  heartbeat, and none while a prompt holds the loop.
* **Once it disconnects** nothing does, and an arm left outside its drive pose drops when the
  idle stop fires. Roboglot's close note says so at the end of every run that moved the arm and
  leaves it out.
* **`MOSS_IDLE_STOP_S=0`** on the cockpit turns the idle stop off.
* **When it counts.** The cockpit counts idle time only while the newest dimOS run is `moss-nav`
  or `moss-explore`, so with moss-arm started after the base stack, as the launcher's first gate
  makes it, it counts none at all.

## Rules this file lives by

- **It never imports Roboglot**, and a test reads the file to prove it.
- **lcm, dimos_lcm, dimos and moss_dimos are imported where they are used**, so `--fake` runs
  the whole protocol with none of them, and CI runs it that way on every platform.
- **It never sends a go limp call.** Its own close halts what Roboglot started, then lets go of
  the bus. Roboglot never posts the cockpit's `/cmd/stack` either, whose stop drops the arm.
- **It ships in the sdist and never in the wheel.**
