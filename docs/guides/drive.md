# Driving a robot: `roboglot drive`

`roboglot drive` drives one robot, one command at a time. You type a verb of the body's own, a
preset walk, or a goal in your own words for the pilot. An empty Enter brakes at once, and a
command that moves the body ends whatever is still moving it.

To try it on the mock Microduck, with the scripted pilot:

```bash
roboglot drive --robot microduck:mock --llm fake
```

**At a terminal** it opens a prompt, `drive> `, and reads a line at a time without waiting for
the last one to finish, so you can type over a walk.

**With its input or its output piped or redirected,** it reads a line, waits for that command to
end and reads the next. This session was captured that way, on the same mock and pilot:

```
$ printf 'stand\nforward\nturn left\nkick left\nsay good morning\nmove(vx=0.1, duration_s=0.5)\nlook around and tell me what you see\nquit\n' | roboglot --no-color drive --robot microduck:mock --llm fake
drive    microduck: type a command, a goal, or help; Enter brakes
exact    stand (0.153 ms)
result   ok: already standing
exact    forward: move(duration_s=1, vx=0.15) (0.109 ms)
result   ok: walked vx=0.15 vy=0.00 wz=0.00 for 1.0s
exact    turn left: move(duration_s=1.571, vx=0, wz=0.5) (0.184 ms)
result   ok: walked vx=0.00 vy=0.00 wz=0.50 for 1.6s
exact    kick(leg=left) (0.1 ms)
result   ok: kicked with left leg
exact    say(text='good morning') (0.12 ms)
result   ok: said 'good morning' as [chirp]
exact    move(duration_s=0.5, vx=0.1) (0.183 ms)
result   ok: walked vx=0.10 vy=0.00 wz=0.00 for 0.5s
pilot    goal 1 (7.257 ms)
result   success: scripted pilot: nothing more to do
session  quit (0.137 ms)
result   ok: goodbye
record   runs\20261026-034255-drive
```

**Reading it.** A line that names a call is read without asking anybody, in under a millisecond
above. Each first line names the lane that took the line, what it came to, and the milliseconds
from the moment the line arrived to the moment that lane took it. Here that is Roboglot's own
time, since no line went to a decision LLM. A question put to you after it, `run it? [y/N]`, is
never counted in it, and the robot's link and the robot itself come after it.

**Places.** A robot that says where it is can name a spot with `mark_place NAME` and walk back
to it with `go_to_place NAME` ([guides/places.md](places.md)).

## What a line can be

Every line goes through five lanes in this order, and the first that takes it wins: the brake,
the session's own words, the exact lane, the fast lane, the pilot.

A dangerous verb is never run by drive, however it is named, and not inside another call either:
only a person answering at a terminal in `roboglot run` may clear one.

### The brake

An empty Enter brakes. So does a line with no letter or digit in it, and a line whose first word
is `stop`, `halt`, `brake` or `q`, read up to a hyphen.

* "stop now", "Stop." and "stop-now" brake. "quack" is a duck's word and never does. "don't
  stop" does not, since only the first word is read for it.
* **It errs on the side of braking.** "q-tip" brakes, because a false brake costs a line typed
  again and a missed one can cost a fall.
* **It is never taken for the answer to a question.** An empty Enter while `[y/N]` is showing
  brakes, and the question goes with the line that asked it.

The brake waits on nothing:

* It drops every line that has not started, whether still being worked out, asked about or
  waiting its turn.
* It ends every verb moving the body, and stops a goal the pilot is flying.
* It sends the stop to the body directly, ahead of the `stop` verb, which reads the body's state
  first and runs after it for the record.

### The session's own words

`help`, `status`, `quit` and `exit` are each a line on its own, answered at once. A lone `y`,
`yes`, `n` or `no` with no question waiting is told that none is, and runs nothing.

### The exact lane

It takes a line that names a call outright, in these forms:

* every call of the body's that is a choice rather than a value, labelled as Roboglot's decision
  stepper labels them, such as `kick(leg=left)`,
* the same call as its name followed by its values in any order, `kick left`,
* the bare name of a verb with nothing required, which runs it with its own defaults,
* each alias of those (`walk`, `walk_to`, `get_frame`),
* the [presets](#presets).

**A call written out,** as `move(vx=0.2, duration_s=2)` or the arm's
`move_joints(positions={"shoulder_pan": 20}, duration_s=2)`, is read as literals and never
evaluated. A name it calls, an operator or a starred argument is not a call this lane reads.

**A verb whose one required parameter is a string** takes the rest of the line, so
`say good morning` is a call.

**The numbers you write are yours,** and the executor validates and clamps them as it does
anybody's.

<details>
<summary>The verbs this lane leaves out: more than 72 lines</summary>

A verb whose calls, each said with its values in every order, would be more than 72 lines is
left out of this lane, written out too. A line naming it goes on to the fast lane or the pilot.
The session names such a verb once, in a `note` line, as it opens.

72 is the most a verb can need while every value it is said with is a choice, since the decision
stepper offers no verb more than twelve calls. So only parameters of a single value take one
past it. The widest verb Roboglot ships needs twelve.

</details>

### The fast lane

You have it only with a decision LLM named, by `--decision-llm` or `ROBOGLOT_DECISION_LLM`. A
line no verb names, "have a seat", is put to the decision LLM as one closed question: which of
the body's calls or presets does the person mean, is it something for the pilot, or is it
unclear?

* **A call it is sure enough of** runs. One it is less sure of is asked about first,
  `did you mean kick(leg=left)? [y/N]`.
* **`unclear`** asks you to say it another way.
* **A line it says is for the pilot** goes to the pilot, asked about first where it is less
  sure.
* **A question nobody could answer** hands the line to the pilot: one declined, unreadable,
  failed or out of its second.

At a pipe every such question is answered no. Nothing moves on a guess.

**What leaves this machine.** The line you typed goes wherever that LLM runs, a vendor's host
for a hosted one. With it go what the robot is doing, the line of a command still running among
it, and a line about the body.

**What bounds it** is what bounds a run's stepper: its own second, its own floors and the
`.glot`'s confirm gates.

### The pilot

The line is a goal, flown as a whole run of its own on the body the session holds. The pilot is
the one `--llm` names, or the robot's own where it is registered with one, or `ROBOGLOT_LLM`'s.
With `--controller vla` it is the scripted pilot of
[a VLA pilot](#a-vla-pilot-a-line-at-a-time).

A goal has its own executor, its own verdict and its own run directory under the session's
`goals/`, and runs inside the session's contract:

* **Its verbs** are the body's safe ones, as `roboglot run --goal` gives one, behind any confirm
  the session's `.glot` asks for them. With a policy server it also gets the arm's `manipulate`,
  behind a confirm of its own.
* **Its budgets** are no more than the session has left, and its steps count toward the
  session's.
* **Its abort rules** are the session's, and the session's heartbeat failing ends it.
* **A session started with `--dry-run`** sends nothing for a goal either.
* **Its questions come to you** ([below](#a-goals-questions-come-to-you)).
* **It flies with the flags `roboglot run` takes for a goal,** given once for the session
  ([A goal flies as a run does](#a-goal-flies-as-a-run-does)).

## Presets

A word like `forward` or `turn left` means something on every body that walks, and nothing in it
says how fast or how far. So each body's presets are derived from its own clamps, with no
number of their own:

- **How fast:** a preset moves at the share of each clamp that `move`'s own default speed is of
  the schema's bound on it, which is half.
- **How long a walk lasts:** `move`'s own default second.
- **How far a turn goes:** `search_scan`'s own default step, 45 degrees.

A body whose clamps are faster than the schema's bounds gets no walk `move` itself would
refuse.

The Microduck walks forward as fast as the schema allows, so its `forward` is `move()` exactly.
It turns at most 1 rad/s, so a turn at half that takes 1.571 seconds to cover 45 degrees:

| Preset | The call on a Microduck |
|---|---|
| `forward` | `move(duration_s=1, vx=0.15)` |
| `back` | `move(duration_s=1, vx=-0.15)` |
| `turn left` | `move(duration_s=1.571, vx=0, wz=0.5)` |
| `turn right` | `move(duration_s=1.571, vx=0, wz=-0.5)` |
| `step left` | `move(duration_s=1, vx=0, vy=0.1)` |
| `step right` | `move(duration_s=1, vx=0, vy=-0.1)` |

`forward` and `back` may also be said as `walk forward`, `go forward` or `move forward`. A body
gets `step left` and `step right` only where it can step sideways. A body that does not move
about, an arm among them, gets no presets at all. A verb of the body's own spelled like a
preset beats it.

## Your command is the verdict for its own call

Roboglot holds every pilot to a verdict: nothing that moves the body runs until the pilot has
said whether the body can do the task at all. A command you type in drive is that judgement made
by you, for that call and the verbs it runs. It runs without a verdict, and the record says so,
as `roboglot log` replays the session above:

```
⚠  gate    verdict: allowed a pipe named this call, which stands for the verdict for it alone
```

Nothing is kept for the calls after it, so a goal's pilot still judges its own task before it
moves anything.

**Who the record names.** Those lines came from a pipe, and a line typed at the keyboard says
`a person` there. Lines read from a pipe or a file clear the gate the same way, and are never
recorded as a person's. A call the fast lane took without asking you is recorded as the decision
LLM's reading of what you typed, and one you said yes to as yours.

### A verb that needs a yes

A verb of the `confirm` class, or one a `.glot` lists under `confirm`, still asks for a yes
before it runs:

- **At the keyboard,** you are asked, in the words the record quotes, once every check that
  would refuse the call has passed. Those are the executor's own, the budget, the body's state,
  its preconditions and the battery rule among them. A call one of them refuses ends `refused`
  in the executor's words, and nobody asks you about it.
- **What can change while you answer** is checked again in the call itself, and a refusal there
  says in the record that you had said yes.
- **`--yes`** answers yes, by its standing rule, but for a verb its backend has declared
  `no_standing_answer`, `move_joints` on `rosarm:ws`. That one is refused: a person answers it
  at the keyboard.
- **A pipe without `--yes`** is answered no. Drive reads a pipe's lines as commands and never as
  answers, where `roboglot run` takes a pipe's next line for one.

Your yes is to the call you were asked about. A verb that call runs inside itself, as
`approach_and` runs its `then`, is answered by `--yes` alone, since drive cannot stop the call
to ask.

### A body that cannot see a fall

On a body that cannot see a fall and cannot get up, an Open Duck on its bridge among them, drive
asks once whether you are watching it, as `roboglot run` asks, before the first thing that moves
it. A no refuses that command, and the next one asks again. `--yes` says you are watching, and a
pipe without it is refused.

### What `--yes` answers

All that `--yes` answers on `roboglot run` and `roboglot drive`, so nobody is asked: every confirm
gate, but for a `dangerous` verb and a verb its backend keeps for a person, both left for a person
at a terminal; the pilot's `Go ahead anyway?`, with go; the question whether somebody is watching
a body that cannot see its own fall; and the question put before a robot only the task file's
`robots:` line names connects.

## One mover at a time

A command that moves the body ends whatever is moving it, a verb or a goal. It waits for that to
stop before it sends anything, so the stop reaches the body before the new command's first
twist. It waits for a brake still on its way as well.

* **A command still waiting its turn** when a newer one comes is dropped, so only the newest
  runs.
* **A verb that moves nothing** runs alongside: `observe`, `report state`, `say` and `quack`.

### Ctrl-C, and how a session ends

Ctrl-C brakes and the session stays. A second Ctrl-C within 1.5 seconds of the first ends the
session, as `quit`, `exit` and the end of input do.

A session ends in order. Whatever is still moving the body is ended rather than waited out, and
then the robot is stopped, folded where it folds, and let go of. The record still ends with its
`run_end` and its `summary.json`, whose outcome is how the session ended, and a Ctrl-C then ends
the process as a Ctrl-C does. A session reading a pipe or a file ends its process once it has
closed, whether or not another line is on its way.

While the session connects, and once its prompt has closed, a Ctrl-C ends the session in the
same order. So does the page's Stop in a session the page drives:

* **Before the connect,** a Stop from the page ends the session before anything connects,
  refused, and says nothing of an arm.
* **During the connect** it ends the session the same way, and during the close as the session
  had ended.

### A press during an arm's fold

On an arm with a rest pose, which the session folds as it opens and as it closes, that press
also brakes what it lands on.

**Before the opening fold of an arm away from its pose,** the session counts 3 seconds for the
hands that held it through the connect, as a run does, and names the one press it has then. Behind
the page that is Stop in the page. At the keyboard, captured on `lerobot:mock` with its pose
recorded away from where it stands:

```
note     folding the arm to its rest pose in 3 s: take your hands away from it
         now. Ctrl-C stops it before it moves
```

A press in the count keeps the fold from starting, and nothing folds the arm in the close either.
A press while the arm is still connecting does the same, since the same hands may be holding it:

```
brake    the session was stopped before its first fold: the arm was not moved, and nothing was released
```

The session's record keeps the count's line, so `roboglot log` shows that it came.

**During either fold,** it stops that fold where the arm is. A stop holds the arm there, nothing
folds it again, and drive says:

```
brake    the fold was stopped where it was, and nothing was released: torque is as the fold left it
```

**A fold that has not ended when told to stop twice** is never said to have stopped. Drive says
`the fold was told to stop, twice, and did not end`, and that Roboglot cannot tell whether the
arm is still moving. The arm's close then says, as at the end of a run, whether torque was left
on, and names a stopped fold as `a fold to it was stopped partway`.

**A press the opening fold does not hear,** as one whose code takes the cancel and answers anyway
does not, still ends the session there, once that fold has gone on to its end:

```
brake    the fold the session opened with did not stop for the press and went on to its end, so the session ends here, and nothing folds the arm again
```

**A press on the close the session makes when its opening fold missed,** whether the fold
stalled or the rest move raised, says the refusal it was making,
`the arm did not reach its rest pose`. Then it says `the press came as the session was closing
the arm after that, and the close is made again here`.

**A press while the session is closing, before its fold has begun,** keeps the fold from
starting, at the keyboard, on the page and from a pipe alike:

```
brake    the arm was not folded and nothing was released: it is holding where it stopped
```

### A press on the robot's own close

It does not cut the close short, since the close is what lets go of torque or keeps it. The
close goes on to its end, and where it returned drive says `the press came as the robot's
transport was closing, and the close went on to its end`.

* **A close that raised, or was cut short anyway,** as asyncio cuts every task short after a
  second Ctrl-C, is said not to have finished. The words are
  `the robot's transport did not finish closing`, with Roboglot unable to tell what it did.
* **One still going as long after the press as the body says its close can take** is said to be
  the same, and is waited for no longer. The arm counts that time from each of its cameras, its
  read and its disconnect.
* **A later press while the stop that holds the arm is on its way** waits for that stop too, and
  drive says what became of it where it was not answered.

## The contract

**With `--glotfile`,** the session drives under that file's contract: its allowlist, read by
alias as the executor reads it, its confirm gates, its abort rules and its budgets. Its body is
not run. A file that leaves its budgets at their defaults, 40 steps and 5 minutes, refuses every
call but `stop` past either.

**Without `--robot`,** the file's `robots:` line names the robot. A mock connects as it says.
Any other backend connects only once you answer yes at the console to a question put before
anything connects, `Connect open_duck:bridge at tcp://open-duck.local:9871?` for a file naming
the Open Duck's bridge. `--yes` is that yes. With no console to ask on, a pipe or a file, the
session is refused.

**Without a file,** the session drives under a contract of its own:

- **Verbs:** every verb the body has that is not dangerous.
- **Battery:** the rule a goal is held to. Once the battery reads below 15%, every call after it
  is refused for the rest of the session but `stop`, which still goes out.
- **Budgets:** a task's highest, `max_steps: 1000` and `max_minutes: 180`, and an hour of an
  arm's policy segments, the most `policy.total_s` may be.

It leaves out the rule that ends a goal on the same verb failing three times in a row. A person
who kicks and misses three times has not asked for the session to end.

## A goal flies as a run does

A goal takes the flags `roboglot run` takes for one, given once on drive's command line for every
goal of the session:

| Flag | What it does in a session |
| --- | --- |
| `--base-url`, `--api-key`, `--vision`, `--extra-body`, `--effort`, `--price` | The pilot's LLM, as for a run, so `--llm local` can name its server. |
| `--max-steps` | Each goal's steps, within what the session has left of its own. |
| `--play` | A goal may give its pilot a part to play. |
| `--memory`, `--memory-dir` | Each goal recalls what earlier runs of the robot learned, keeps one fact for the next, and keeps the places it marks. Off unless given, where `roboglot run` keeps it on. |
| `--fov-deg` | The camera's field of view, told to the body once, as the session connects. |
| `--policy-url`, `--policy-token`, `--accept-other-frame`, `--async-chunks` | The arm's policy server, whose `manipulate` a goal may then hand a subtask to. |
| `--controller vla` | Each goal is one instruction to the arm's policy ([below](#a-vla-pilot-a-line-at-a-time)). |
| `--decision-mode`, `--decision-frames` | A goal's stepper, which asks the fast lane's own decision LLM. |

`--decision-llm` on its own is the fast lane and nothing more, as it always was: a goal gets a
stepper only with `--decision-mode` on the command line. drive reads neither
`ROBOGLOT_DECISION_MODE` nor `ROBOGLOT_DECISION_FRAMES`, so a `.env` written for `roboglot run` changes
no session.

Each goal reads the session's places, so a place you mark between two goals is there for the
second. What a goal marks or forgets is kept only under `--memory`. Without it a goal changes a
copy that lasts as long as the goal, as `roboglot run --no-memory` keeps its own places.

### A goal's questions come to you

A goal asks you what a run asks at its terminal, at the keyboard or with the page's buttons:

* whether to run a verb its contract gates,
* whether to go ahead when the pilot is not sure the body can do the task,
* after a VLA pilot's segment, whether the arm did it.

Here the `.glot` gated `move`, so the scripted patrol asked before each of its three walks, and
was answered y, n and n:

```
drive    microduck: type a command, a goal, or help; Enter brakes
ask      goal 1: run walk(vx=0.12, vy=0, wz=0, duration_s=2)? [y/N]
ask      goal 1: run walk(vx=0.12, vy=0, wz=0, duration_s=2)? [y/N]
ask      goal 1: run walk(vx=0.12, vy=0, wz=0, duration_s=2)? [y/N]
pilot    goal 1 (3.778 ms)
result   success: patrol lap complete
```

The goal waits for your answer, and the session goes on reading lines.

* **A `y` or an `n`** answers the one question on the screen, the last `ask` line.
* **A goal's question** is named after its goal and waits behind any question showing. One about
  a line you have just typed, a gated call's, is shown at once, since it is the one you are
  about to answer.
* **An empty Enter, or a newer line that moves the body,** takes the question back. The goal
  ends on the brake or the newer line, its record never saying that you said no. A line that
  only reads, `report state` say, runs beside the goal and leaves its question waiting.
* **`--yes`** answers yes to the gate and go to the doubt, as it does for a run.
* **A pipe** asks nobody: a gated verb is answered no, and the doubt is left to the pilot.

The goal's own record has each question and your answer, as `roboglot log` replays it:

```
·  asked   confirm: run walk(vx=0.12, vy=0, wz=0, duration_s=2)? -> yes
⚠  gate    confirm: allowed a human said yes
⚠  asked   confirm: run walk(vx=0.12, vy=0, wz=0, duration_s=2)? -> no
✗  gate    confirm: denied a human said no
```

### A VLA pilot, a line at a time

`--controller vla`, with `--policy-url`, flies each goal with the scripted pilot
`roboglot run --controller vla` flies a run with. The line you typed is its one instruction to
the arm's policy.

**What the line may be.** One line of plain text of at most 200 characters. Under a `.glot` that
lists what its policy may be told, it is one of those. Anything else is refused before the arm
moves. Every goal holds `manipulate` to that list, an LLM's as well, and a `.glot` that does not
allow `manipulate` at all is refused before the session starts.

**What you are asked.** Before the segment, whether the arm should try, and about the segment
itself. After it, whether the arm did it. Only your yes makes the goal a success.

**What it is refused with.** It needs somebody to ask and something real for them to judge. So
it is refused with `--yes`, with `--dry-run`, through a pipe, and beside a pilot LLM's flag,
`--play`, `--effort` or a goal's stepper, as a run refuses it. `--decision-llm` alone is let
through, as the fast lane.

```
$ printf 'pick up the red cube\nquit\n' | roboglot --no-color drive --robot lerobot:mock --controller vla --policy-url http://127.0.0.1:8080
✗ error: --controller vla asks a person whether the arm did the task, and there is no terminal to
         ask on
  run it from a terminal, not through a pipe or a script
```

**The seconds the policy drives the arm** are the session's. Each goal is held to what the
session has left, under its own total, the `.glot`'s or else two minutes.

## The record

Each session is a run directory of its own, `runs/<stamp>-drive[-name]/`. Its `transcript.jsonl`
opens with a `run_start` once the robot has connected and closes with a `run_end`, whose outcome
says how the session ended, so `roboglot log` replays it. Between them it holds these lines:

- `command` for each line typed or read as a command, and who sent it,
- `routed` for the lane that took it, with its milliseconds,
- `fast` for each question the fast lane put, with its confidence, its floor and its gate,
- `started` for each call as it goes to the executor, whose gates may still refuse it, and
  `ended` for each line once what it came to is over,
- `brake` for every brake,
- `note` for the line a Ctrl-C outside the prompt was answered with,
- `goal_start` and `goal_end` for each goal,
- `prompt` for a question about watching a body that cannot see a fall,
- the executor's own records of every verb, gate and intent.

An answer to a question is no `command`: it is in the row of the call it answered. A goal's
questions and your answers are in that goal's own record, with `channel: web` where the page
asked. An answer from the page is named as the page's channel's there, `the page's channel said
yes` where the keyboard's reads `a human said yes`, since a session cannot tell the page from
another program that starts it the same way. A session whose arm has a policy server names it in
`run_start`, as a run does.

**A goal's own run.** Each goal the pilot flew is under `goals/NN-what-you-typed/`, a whole run
`roboglot log` replays, and that record is where a goal's cost is.

**`summary.json`** adds up the pilot's calls and tokens over its goals in `llm_calls` and
`usage`, beside the `provider` that flew them, which `roboglot log` prints under the session. It
also has a `drive` block, this one from the session above:

```json
{
  "lanes": {"exact": 6, "pilot": 1, "session": 1},
  "outcomes": {"ok": 7, "success": 1},
  "to_start_ms": {
    "exact": {"n": 6, "p50": 0.2, "p90": 0.3, "max": 0.3},
    "pilot": {"n": 1, "p50": 7.3, "p90": 7.3, "max": 7.3}
  },
  "to_motion_ms": {"exact": {"n": 4, "p50": 0.5, "p90": 0.7, "max": 0.7}},
  "brake_ms": {"n": 0}
}
```

All figures are milliseconds:

- **`to_start_ms`** runs from a line to its call going to the executor, by lane.
- **`to_motion_ms`** runs to the first intent other than a stop that the body accepted for a
  call the session ran itself, by lane, since a goal's motion is in the goal's own record.
- **`brake_ms`** runs from a brake to the stop it sent, over every brake.

> [!WARNING]
> **One session on record has driven a real robot**, an SO-101 from PowerShell, in
> [E186](../examples/lerobot/e186/README.md). An Enter on an empty line stopped a move partway,
> its stop going out 20.4 ms after the press, and `gripper false` reached the arm 28.3 ms after it
> was typed. Beyond that, drive has run against the mock Microduck and the scripted pilot, and its
> keyboard against prompt_toolkit's own pipe input. A VLA pilot's
> segments have run on the LeRobot mock's scripted policy alone.

## Known limits

- **`roboglot log`** replays the verbs and their results and does not yet draw drive's own
  lines.
- **A question a goal puts from inside a composite,** a gated `kick` as `approach_and`'s `then`,
  waits inside the composite's own time, 90 seconds for `approach_and`. It is taken back when
  that runs out, recorded as unanswered.
- **A session whose link has failed** refuses every call but `stop`, as a run's executor does
  once its heartbeat has failed, and ends any goal it is flying. Quit, and start again once the
  robot answers.
- **The fast lane's floors** are the stepper's, and no decision LLM has been measured on this
  question.
