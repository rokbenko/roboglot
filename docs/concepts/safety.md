# Safety

A biped falls in 0.3 s and an LLM answers in 3 s, and everything here follows from that. This
page says what stands between a pilot and the robot's body, what stops the robot, and what
Roboglot does not protect against. Its heart is two tables: [the layers](#layers) and [the gates
every verb call passes](#the-executor-mirrors-upstreams-own-rules). Before a robot of yours
moves, read [On hardware](#on-hardware).

## Layers

Each of the four layers has an owner and a guarantee of its own.

| Layer | Owner | What it guarantees |
|---|---|---|
| Body | the robot's own controller | **Whatever that particular body actually offers, which is not the same everywhere.** The body is still the sole safety authority: clients send intents, never motor writes. |
| Judgement | the pilot, held to it by Roboglot `Executor` | Nothing that moves the body runs until the LLM has said, against the robot's datasheet, whether the task fits the body at all. |
| Conversation | Roboglot `Executor` | The LLM and MCP clients can only do what the `.glot` allows, as often as the budget allows, with a human in the loop where the contract says so. |
| Session | Roboglot `Heartbeat` + `KillSwitch` | A dead transport or a worried human ends in a `stop` intent. |

**Body.** Each manifest's `safety_authority` declares what that body offers (see
["On other bodies"](#on-other-bodies)), and `roboglot doctor` prints what the robot itself
reported.

* **The Microduck's `robotd`** gives a clamp that holds every joint target inside its actuator's
  travel, fall detection and a **deadman**: velocity goes to zero when `robot.move`
  notifications stop.
* **An Open Duck Mini v2** gives *none of those*. Its deadman is Roboglot's own daemon on the
  Pi, and the human watching is its only fall detector
  ([under "On hardware"](#an-open-duck-mini-v2)).

**Judgement.** The judgement is the LLM's own. What the executor guarantees is that it was made,
recorded, and made *before* the first leg moved.

* **In a team** a member is a whole pilot, asked exactly as a solo run is, about its own part of
  the task rather than all of it ([guides/team.md](../guides/team.md)).
* **In `roboglot drive`** a person's own command is that judgement, [for the one call it
  names](#a-persons-own-command-is-the-verdict-for-its-own-call).

**Session.** In a team one kill switch reaches every member's executor, so Ctrl-C stops every
body rather than the one in front. In `roboglot drive` the [brake](#the-brake-waits-on-nothing)
ends every verb moving the body.

> [!NOTE]
> **The optional discrete stepper changes none of this.** With `--decision-mode on`
> ([guides/decision-llms/README.md](../guides/decision-llms/README.md)) some turns are answered
> by a decision LLM instead of the pilot LLM, whichever one `--decision-llm` named and wherever
> it runs.
>
> * **Every one of those calls goes through the same `Executor.run_verb` as every other.** So
>   the allowlist, the budgets, the confirm gates, the preconditions and the body's own safety
>   authority bind it exactly as they bind the LLM.
> * **It can never author a number.** A verb with a free number in its schema is never offered
>   to it at all.
> * **It can never author a sentence.** So it cannot record a feasibility verdict, cannot
>   declare an outcome, and cannot end a run.
>
> The last two are structural rather than enforced, which is stronger. The judgement layer above
> is untouched: it is still the *LLM* that says whether the task fits the body.

## The executor (mirrors upstream's own rules)

Every verb call passes these gates in this order and stops at the first one that refuses it. The
agent loop, an MCP session and the discrete stepper all go through `Executor.run_verb`.

The **gate** column is the word the log and the transcript print, so a refusal tells you which
row you are on. A link in a row leads to the rest of that gate's rules.

| Gate | What it checks | What you change |
|---|---|---|
| `abort` | the run has been aborted. `stop` is exempt, so the brake still works. Read again after the body's state, so a verb admitted before a kill switch or a failed heartbeat never starts after it | nothing: the run is over |
| `allowlist` | the verb is in `verbs.allow`. `stop` is always allowed | the `.glot`'s `verbs.allow` |
| `unknown` | Roboglot has never heard of this verb | the spelling, or the robot (`roboglot list-verbs`) |
| `peer` | a verb a robot met over Robot Passport started, through the courtesy handler. A courtesy runs `stop`, which a granted pause begins with, and `say`, which an identify is. A peer reaches nothing else, whatever its tier | nothing: a robot met asks, and fixed code decides ([passport/talk.md](../passport/talk.md#what-roboglot-does-with-an-ask)) |
| `paused` | a pause this robot granted a robot it met still holds. Only `stop` and the verbs that move nothing run, whoever asks, the pilot included ([what waits](#what-a-pause-holds-back)) | wait it out: a granted pause is 10 s at most, and one a minute |
| `verdict` | the pilot has judged the task feasible against the datasheet. `stop` and the verbs a pilot looks and speaks with run before it ([which ones](#what-runs-before-the-verdict)) | nothing: the LLM calls `assess_task` |
| `params` | the arguments fit the verb's schema. A call refused here is a failed call of its verb, which `abort_when`'s failures in a row count unless a person or a pipe typed it in `roboglot drive`, and it uses no step. `stop` as Roboglot ships it is never refused here: it takes none, and whatever came with it is ignored and the record says so | the call. This is feedback to the LLM, not a crash |
| `stopped` | a `stop` overtook a call that would move the body, so the call never starts ([when that is](#what-a-stop-overtakes)) | nothing: the brake did its job |
| `segment` | one segment of a body's learned policy at a time. A `pick` or a `manipulate` sent while another one's segment runs is refused rather than queued. Over MCP every call is a task of its own, and without this two calls could each be checked against seconds not yet charged | wait for the segment to end, or send `stop` |
| `budget` | `max_steps` and `max_minutes`, and for a `pick` or a `manipulate` the seconds of policy segments the task allows ([what is charged](#how-the-budget-is-charged)) | the `.glot`'s `budgets` and `policy` section, or `--max-steps` |
| `preempted` | a newer command in `roboglot drive`, or its brake, ended this verb while it moved the body, and a `stop` went out after it. A verb admitted before that and still reading the body's state is refused before it sends anything | nothing: the newer command runs |
| `abort_when` | the battery threshold, and consecutive failures once the result is in. A battery read below the threshold ends every call after it, and never `stop`, which still goes out | the `.glot`'s `abort_when`, or the robot |
| `precondition` | what the manifest says this verb needs: not fallen, not sitting, torque on | the robot's state |
| `confirm` | `verbs.confirm`, or a `safety_class` of `confirm` or `dangerous`. y/N in the terminal. Over MCP it refuses unless `--yes` ([the three classes](#the-three-classes), [when the question is put](#when-the-confirm-question-is-put)) | answer y, or pass `--yes`. For a `dangerous` verb, or one its backend declares `no_standing_answer`, run it from a terminal without `--yes` and answer it yourself |
| `dry_run` | `--dry-run` is on, so nothing is sent. A verb flagged `read_only` still runs and reads, and each send it tries is refused, recorded here, and fails the verb ([Dry run](#dry-run)) | drop `--dry-run` |
| `cancelled` | the caller went away mid-verb: an MCP client dropped the request, or a second Ctrl-C | nothing: a `stop` went out |

Execution races a **timeout** against the abort, so a kill switch cancels the verb that is
running. A verb that times out or raises stops the robot and comes back as a failed result
rather than an abort.

The `cancelled` row is the one worth knowing about. That path used to return at once and leave
the legs moving with nothing to halt them, which is the failure this page exists to rule out.

### The three classes

A verb is `safe`, `confirm` or `dangerous`, and the manifest says which.

* **`safe`** runs once the gates above pass.
* **`confirm`** asks first, and `--yes` or a standing answer may answer for you, unless its
  backend has declared `no_standing_answer` for it, as `rosarm:ws` has for `move_joints`
  ([ADR-0078](../adr/0078-an-industrial-arm-is-moved-one-confirmed-goal-at-a-time.md)). Such a
  verb is refused before its question is put under `--yes`, a team's standing answer or the MCP
  server. A pipe on stdin still answers it.
* **`dangerous`** asks too, and only a person can answer it. Wherever nobody is asked, under
  `--yes`, a team's standing answer, the MCP server or a pipe on stdin, it is refused before its
  question is put, with a `confirm` gate whose reason says to run it from a terminal. A person
  who answers n stops it as before, and with no task file loaded it is not allowed at all. The
  first such verb Roboglot ships is `collect_litter`, which hands a MOSS rover to its own litter
  mission ([ADR-0056](../adr/0056-moss-through-its-cockpit-and-a-bridge.md)).

### When the confirm question is put

The question is put only once every gate above `confirm` has passed, so nobody is asked about a
call one of them would refuse.

1. **Before the question** the call reads the body's state for the two gates that need it. A
   read that fails there fails the call with nobody asked.
2. **After a yes** what can change while the question is open is read again: the segment and the
   budget, then, on a second reading of the body's state, a pause, a newer command, the abort,
   the verdict, a `stop`, the battery and the preconditions.

So a call that puts a question reads the body's state twice, and every other call once. A
refusal after the yes keeps its own reason. Its record adds `after_confirm`, the confirm gate's
reason, so it says the call was agreed to before it was refused.

### What a pause holds back

Besides `stop`, the verbs that move nothing run: `observe`, `report_state`, `say`, `quack`,
`introspect`, `map`, `mark_place` and `forget_place`.

* **`gaze`, `look`, `watch` and `express` wait as well,** since they turn a head or move
  antennas.
* **A verb already moving the body** when the pause is granted is ended there and then, as an
  abort ends one, and a stop is sent after it. It is not counted among `abort_when`'s failures
  in a row.
* **A verb let through a moment before the pause** is held once its state read returns.

### What runs before the verdict

A pilot has to look at a thing before judging whether it can lift it. So these run before the
verdict: `stop`, the eight verbs that run through a pause, `gaze`, `look`, `watch` and
`express`, and any verb its adapter declared `read_only`.

In `roboglot drive` a call a person or a pipe named clears this gate by itself, for that call
alone, and the record says whose word it was.

### What a stop overtakes

An overtaken call never starts. Nobody is asked to confirm it, and a kick or a scoop the brake
was pulled on is not sent. It is one of these:

* **A verb** that had not sent anything yet.
* **A composite's call,** which answers to the stops its composite answers to. A `stop`
  overtakes it when sent between two of the composite's calls, the composite's own `stop`
  included, or while the call waited on its gates or read the body's state.

A call that only looks or speaks still runs. An overtaken call is not counted among
`abort_when`'s failures in a row, and neither is an `approach_and` whose `then` it kept from
starting.

### How the budget is charged

`max_steps` and `max_minutes` cap an MCP session too, which has no loop of its own.

* **`max_llm_calls` is the loop's.** It is read where the loop is about to make a call, and
  never at this gate. So the verb the last allowed call chose runs, and the run ends when it
  would make one call more.
* **The stepper's turns charge no LLM call.** They go on after the last allowed call until its
  streak hands the turn back: eight in a row, or half of `max_steps`, whichever is less. Each is
  a decision LLM request and a verb. The run ends on `max_llm_calls` when the pilot would be
  asked again.
* **Policy segments have seconds of their own:** `policy.total_s`, 120 s unless a `glot: 3` file
  says. Each segment is charged the seconds it ran however it ended, so the last may overrun by
  its own length and no more.
* **`stop`** is charged while a step is left, and never refused for want of one.
* **A verb a robot met had run** through the courtesy handler costs the pilot no step.
* **A verb with a confirm** is checked here before its question and charged after the answer, so
  one somebody declines costs no step.

## Who the record says was asked

A run records the questions it really put to a person, and the answers. The `confirm` row above
records what the gate decided. The exchange itself is a `prompt` event: the question in the
words it was put in, the answer, and a `what`, which is `confirm`, `decide`, `acknowledge`,
`hand_off`, `release` or `judge`. Those six are:

| `what` | The question |
|---|---|
| `confirm` | the confirm gate |
| `decide` | the pilot's own question when it is unsure ([below](#when-the-pilot-is-unsure)) |
| `acknowledge` | the acknowledgement that somebody is watching a fall-blind robot |
| `hand_off` | each half of a `--by-hand` handover |
| `release` | the two questions put over an arm whose rest move missed ([below](#the-two-questions-after-a-missed-fold)) |
| `judge` | the question a `--controller vla` run ends on, whether the arm did the task ([below](#a-pilot-that-cannot-judge---controller-vla)) |

What an answer *caused* was always written down by whoever acted on it: in `gate.answer` for
this gate, in `assess.human` for a verdict, and in the `hand_off` and `release` stages for an
arm. What was asked, and what somebody said back, was not.

### Where nobody was asked

**A `prompt` event is written only where a person was really asked.** These answer without
asking anybody, and none of them leaves one:

* **`--yes`** and **a team's standing answer**.
* **The MCP server,** which has no terminal to ask on. It refuses a gated verb unless it was
  started with `--yes`, and clears it standing if it was, but for a
  [`no_standing_answer`](#the-three-classes) verb, which it refuses either way.
* **A run with no terminal under it.** `yes | roboglot run` and `roboglot run < answers.txt`
  open the gate exactly as they always have. A pipe is read as happily as a person, a line for
  each question in order, and opening the gate is what it asked for.

A question on a quiet pipe waits as one at a terminal waits, with no deadline, while the run
goes on beside it: its heartbeat beats, and a Ctrl-C or a failing heartbeat takes the question
back.

What is withheld is the testimony. The gate's own reason reads `the confirm gate was allowed`
where a run somebody stood through reads `a human said yes`.

**This is a safety property and not a nicety.** A run directory is what somebody reaches for
after a robot did something it should not have, to ask who cleared the verb that did it. A
record that invents a witness is worse than no record. It sends that reader after a person who
was never there, at the one gate whose whole job is to put a human in front of a verb.

So the record fails the other way on purpose. An asker that reaches a person and is not marked
as one writes nothing, and the record under-claims rather than inventing somebody.

### Who answered a verdict

The same rule holds for the verdict's own record.

* **`assess.human`** is the answer the run was given, `go` or `no_go`, whoever gave it. It is
  what the gate reads.
* **`assess.answered_by`** says who gave it. It is `a person` only where a `prompt` event would
  say so too. Otherwise it is `--yes`, `a team's standing answer`, `a pipe`, or
  `a standing answer` for anything else that answers without asking.

The line the terminal and `roboglot log` draw from it names the same, `(--yes said go)` where a
run was started with `--yes`. A run recorded before `answered_by` existed is drawn as
`(answered go, and the record does not say by whom)`. A pilot whose doubt was answered no ends
the run with the same name in its reason.

**A prompt that raised answered nothing,** whether on the end of its input or with click's
`Abort`. The gate reads it as no. The event records what it raised as `raised` in place of an
`answered_by`, drawn as `(the question went unanswered: the prompt raised EOFError)`, and no
`prompt` event says anybody answered.

### What the question shows

**The question shows what runs.** The confirm question names the verb and every argument it will
run with, whole: a long instruction or a whole set of joint goals is never cut. A number is
written so that it reads back as the value that runs (`duration_s=5`, and `duration_s=11.25`
rather than three figures). The `prompt` event quotes the same words.

**The pilot's text cannot act on the terminal.** In its arguments and its reason for doubting a
task, every character that could is written out as its escape (`\x1b`). The page shows the same
as plain text, never as Markdown.

**Beside a question that text stays on the lines Roboglot gives it,** so a line break in it is
shown as the escape too. A reason of `the bowl is out of frame.` and `It may be on the shelf` on
two lines prints as `The pilot is not sure this robot can do the task: the bowl is out of
frame.\nIt may be on the shelf`.

**Read a question at the width it was asked at.** Roboglot folds it so that no row of its
arguments can read as a question of its own, and that holds at the width the question was drawn
at. A terminal whose window is made narrower afterwards folds the rows it already shows again,
the rest of each at the first column, and no program that prints lines can stop it.

<details>
<summary>The same rules for everything an LLM, a robot or a server wrote: escapes, folded lines and blanks</summary>

* **Where they hold.** Everything else Roboglot prints that an LLM, a robot or a server wrote
  has its escapes written out the same way: a reply and its thinking, the live status line
  naming the call the LLM chose, a verb's result, a refusal, a detection, the reason the run
  ended on, a server's error.
* **Line breaks** of its own are kept in that text: a step's under the step's label, and an
  error's or a verdict's indented under its first line.
* **A line too long for the console** is folded by Roboglot at the console's width, as it is
  shown, its escapes counted. It is never left to the terminal, whose fold begins at the first
  column. The count of cells is one no terminal exceeds: a vowel sign of Hindi, which Rich
  counts as none and the Windows console as one, counts one.
* **The rows after a line's first** start under its words, so that none can begin where
  Roboglot's own lines begin: a step's under the label column, and the reason above a question
  two columns in.
* **The confirm question's rows after the first** begin with Roboglot's mark, `¦` (`|` on a
  stream that has only ASCII).
* **A run of what draws as a blank** (spaces, a braille blank and the like, and what draws
  nothing among them) is drawn as one space inside a line the pilot, a robot or a server wrote,
  so padding cannot set words of theirs along a row either. The confirm question keeps its
  spaces, since it shows what runs.
* **Written out as an escape:** the control characters but the tab, the line and paragraph
  separators, the bidirectional embeddings, overrides and isolates, a lone surrogate (half of a
  character that no stream can encode), and the four Hangul fillers, which draw nothing and
  which the console counts as wider than Rich does.
* **Drawn as given:** the joiners Persian, Hindi and emoji need, a flag's tags, the soft hyphen,
  the direction marks and Korean itself.
* **`terminal.txt`** leaves out every character the screen writes out, and keeps the line
  breaks.

</details>

### The words that were typed

The questions and the answers are in `terminal.txt` too. The record keeps a yes or a no, and
that file is the only place the answer survives in the words it was typed in.

Neither half of the exchange goes through the view that keeps the file: the question is written
out raw, and what you type is echoed straight to the terminal. So both are put there
deliberately rather than picked up off the screen.

## Heartbeat

Roboglot checks every 500 ms that the robot still answers. A task of its own pings
`transport.heartbeat()`, which is `robot.health` on a Microduck, each backend's own health call
elsewhere, and a scripted one on a mock.

One failure → `stop` intent → abort flag → the loop ends with `outcome: aborted`. Upstream's own
rationale: "LLMs stall mid-inference".

### A terminal cannot hold it up

The heartbeat shares the run's loop with every verb's timeout and with the stop a press or the
page sets, and no terminal holds that loop up. While a run is on, what it prints is written by a
thread of its own, and so are Python's warnings and a log line no handler took. So a terminal
that holds its writes holds only that thread: a Windows console with a selection up, or a
terminal paused with Ctrl-S.

* **A terminal that falls behind** by more than 1000 of the lines the loop prints has the newest
  dropped. Once it takes a write again it is told how many, in the place they would have been:
  `log: 3 line(s) were not shown while the terminal took no writes; transcript.jsonl has every
  event`.
* **Never dropped:** what a person is asked, the verdict, and what the end of the run says it
  left the body doing.
* **A question** is put only once every line before it has reached the terminal. What ends its
  wait for an answer, a press, the run's stop or its deadline, ends its wait for those lines
  too. A question still behind them then is never written, so it is never on the screen above
  the next one, whose answer may move an arm.
* **The end of a run waits for its last lines** as long as the terminal goes on taking them.
  Past a minute, once the terminal holds a write, the process leaves without them, and
  `terminal.txt` says where the terminal stopped.

## A detector on another machine

With `--host`, the detections can come from YOLO on a Jetson rather than from this process
([guides/jetson.md](../guides/jetson.md)), and a board can stop answering in the middle of a
run.

* **That is never a reason to change detector.** A call that fails gives that frame no
  detections, and the run keeps the detector it started with. The colour detector does not label
  the same things on a real camera. So a quiet switch would change what `go_to` steers at with
  nothing in the record saying so, and the header would name a detector the run had stopped
  using.
* **A frame the board could not read is not taken for an empty room.** `go_to` and `search_scan`
  stop the body on the first one and fail with the board's reason. So neither turns the body
  blind, and the pilot is told the detector failed rather than that the target is gone.
  `observe` reports nothing seen with the board's reason beside it.
* **A `roboglot run` writes a `note` to its log** when the board's detector stops answering and
  another when it answers again.
* **A board that answers slowly stops the body too.** While `go_to` waits for a frame it
  re-sends its last twist for 0.3 s and then sends a zero one, so a body with no deadman of its
  own does not drive on in the meantime. A rosbridge base has none, and a ToddlerBot's is fed by
  its adapter's keepalive for as long as Roboglot is connected.
* **The board's camera never takes over a body's own view.** Its frame is the primary view only
  for a body with no camera of its own. A body's bearings are calibrated for its own lens, and a
  board on a bench says nothing about which way the robot faces. A snapshot that fails or goes
  stale costs that picture and never the run.

## Kill switch

Press Ctrl-C, or `q` at a terminal, and the run stops the robot and ends.

* **Both set the same abort flag.** At a console `q` does it as it is pressed, with no Enter
  behind it.
* **With stdin a pipe or a file no key is read,** so Ctrl-C is the one way in, and the line
  under the run panel says so: `Ctrl-C stops the robot. Ctrl-C twice quits at once.`
* **It works on Windows** (signal handler, not `loop.add_signal_handler`).

The loop's `finally` then always sends `stop`, puts a body that has a recorded rest pose back
into it, and closes the transport. A LeRobot arm that reached its rest pose is let go of there
by that close. The kill switch itself never takes torque off anything.

### The first press

**During a run it does not wait on an LLM.** A pilot's call, or a decision LLM's, still out when
the press lands is given up on the spot, and its answer, whenever it comes, is thrown away. So
the run ends `aborted`, and the robot is put down without waiting a minute for an LLM to finish
thinking.

**During the fold at a run's end it stops the arm where it is.** A run that ended by itself, a
success, a failure or a spent budget, still folds the arm at its end. A first press during that
fold holds the arm there with torque on, and the close keeps it. The run says so (`the fold was
stopped where it was, and nothing was released: torque is as the fold left it`).

Only a press does that. A team stopping its members, or a heartbeat that fails, ends a run with
the fold still to come, and the fold goes ahead.

**A fold told to stop ends at its next call to the arm, and is waited for until it has.** The
wait is 2 s. If the fold is still going it is told again and has 2 s more. Presses made
meanwhile, a Ctrl-C held down among them, never shorten that wait, so a fold that takes a moment
to end is said to have stopped. One still going when the wait is over gets the line that begins
`the fold was told to stop, twice, and did not end`.

### The two questions after a missed fold

Where the rest move misses, the arm is left holding itself up where it stopped. A run with you
at its terminal then asks two questions before it closes, the same two `roboglot robot release`
asks ([under "On hardware" below](#roboglot-robot-release)).

1. **Clear whatever is in the arm's way and press Enter.** The arm folds once more, and if it
   gets there, the close lets go of it at the pose.
2. **Only if that fold misses too,** the second says that Enter now takes torque off where the
   arm stands and that the arm will drop, so you hold it first.

Anything but Enter at either question leaves torque on, as a close away from the rest pose
always does. Both have been asked over a real arm: the first in
[E172](../examples/lerobot/e172/README.md), where the second fold arrived, and both in
[E173](../examples/lerobot/e173/README.md), by a run's own close.

### A second press

A second Ctrl-C raises straight through that teardown. If it lands during the first rest move,
which is not shielded from a `KeyboardInterrupt`, the close is skipped. Torque is never
disabled, and a LeRobot arm is left holding wherever the move had got to rather than sagging. A
crash that skips the close ends the same way.

**That is the safe direction and it is not a clean exit.** The port closes with the arm still
energised, and what to do then is [under "A LeRobot arm" below](#letting-go-of-the-arm).

LeRobot can still disconnect the arm as the process lets go of it. Roboglot builds the arm
asking that disconnect to keep torque, and asks for the release itself only where it may let go.
In 0.14 and before the arm was built asking that disconnect for the release, so it could fall
instead.

### Where no press quits

In two places somebody is at the arm, so a second press does not quit.

**A `--by-hand` run.** No press quits it at all, from its start to its close, and its panel says
so. A fresh press does this instead:

* **During any fold the run makes** it stops the fold and holds the arm where it is. That
  includes the fold it starts with and the one after a press at the placement wait. A press
  before the first fold keeps it from starting.
* **At the question the run ends on,** whether to open the gripper before the arm folds up, it
  means "skip the question" and not "abandon the arm energised with no record written". The
  gripper is left exactly as the run left it, and the arm is still folded to its recorded rest
  pose. The transport is still closed, and the record still ends with a `run_end` and a summary.
* **In the 3 seconds that follow that question,** however it ended, or in the fold after them,
  it holds the arm where it is with nothing released. That is so on a run a press ended too,
  because somebody may be at the jaws. A run that ended while you were placing the arm takes it
  from your hand and gives you the same 3 seconds before it folds, with the same press to hold
  it.

**The two questions over a missed fold.**

* **At either question, or during the fold the first one asked for,** a press keeps torque on.
  It stops that fold at most a step cap past where you pressed (5 degrees by default).
* **On the release that Enter at the second one sends** it stops the release if its torque write
  has not gone out, and says which it was.

Either way the teardown still closes the transport and writes `run_end` and the summary. From
the first of those questions to the close no press quits, however many come. Whatever moves the
arm there ends on a press, and what talks to it has a deadline of its own.

`roboglot robot release` holds to the same once it has connected the arm, and `roboglot doctor`
from where it would fold it. `Ctrl-\` where there is one, or closing the window, is what is left
for somebody who has to kill it.

**Anywhere else,** the first rest move of a run with no hand-back included, a second press quits
at once, [as above](#a-second-press).

### A press after the close

Once a run has closed, a press changes nothing to the end of the process, so the verdict prints
however many come, and whether or not it was a press that stopped the run. It is still somebody
saying stop. So a success comes out as exit 130, and `roboglot run a && roboglot run b` does not
go on to move an arm.

What it can still end is a process still there 5 s after its close, which is stuck on something:
that press ends it, and says so.

### SIGTERM is not a kill switch

Roboglot installs a handler for SIGINT and for nothing else. So a bare `kill` and a systemd
unit's default stop both end a run without the `finally` above ever running, and the process
dies where it is. Neither sends the robot a `stop`, so anything you wrap `roboglot run` in
should send SIGINT instead.

The Open Duck Mini's bridge and the ToddlerBot daemon are the other way round and settle on
both, which is what a daemon has to do. One is started by a unit this repository ships. The
other is started by hand and stopped by somebody typing `kill`.

## A person driving: `roboglot drive`

`roboglot drive` ([guides/drive.md](../guides/drive.md)) puts a person in front of the executor,
and every call still passes `Executor.run_verb` with every gate in the table above. Five things
are its own.

### The brake waits on nothing

The brake is an empty Enter, a line with no letter or digit in it, a line whose first word is
`stop`, `halt`, `brake` or `q`, or Ctrl-C. Each of them:

* drops every line that has not started
* ends every verb moving the body
* stops a goal
* sends the stop to the body directly, before the `stop` verb runs for the record.

A brake is never taken for the answer to a question. Drive installs no kill switch, whose `q`
would end a session at "quack". A second Ctrl-C soon after the first ends the session, which
ends what is still moving the body before it folds and lets go of it.

### A newer command ends the verb it finds moving

The gate is `preempted`. The newer command waits for that verb to stop, and for a brake still on
its way, before it sends anything
([ADR-0067](../adr/0067-a-stop-ends-the-verb-beside-it-and-a-newer-command-ends-the-one-it-finds-moving.md)).

* **A stop asked for from beside a verb ends it before its next twist,** and so does an MCP
  session's `stop`. These read it as Roboglot ships them: `move`, `go_to`, `search_scan`,
  `approach_and`, the arm's `move_joints`, `gripper` and `place`, and what the other bodies
  bring that moves an arm, a head or a lift.
* **A skill the robot plays out,** a `kick` or a `grab`, is stopped from starting. Once it has
  gone out, the verb stops waiting on it and says the robot plays it out, since nothing on those
  robots ends one.

### A person's own command is the verdict for its own call

It is recorded as a person's from the keyboard, as a pipe's from a pipe or a file, and as a
decision LLM's reading where the fast lane took it unasked
([ADR-0066](../adr/0066-a-persons-command-is-the-verdict-for-its-own-call.md)). Nothing is kept
for any other call, and a goal's pilot judges its own task.

**A confirm still asks.** A person at the keyboard is asked, `--yes` answers by its standing
rule, and a pipe without `--yes` is answered no. The answer is the asked call's alone, so a verb
that call runs inside itself is answered by `--yes` alone. A `dangerous` verb never runs in
drive, nested or not.

### Watching a body that cannot see a fall

Such a body is driven only with somebody watching it. Before the first thing that moves it,
drive asks whether the person is watching, as `roboglot run` asks. A team asks the same about
each such member before any of its bodies moves ([guides/team.md](../guides/team.md)). `--yes`
says they are, and a pipe without it is refused.

### A session is held to a contract

The contract is a `--glotfile`'s, or one of the session's own: every verb that is not dangerous,
the battery rule, and the schema's ceilings for its budgets.

A goal runs inside it: the body's safe verbs behind the session's confirm gates, no more budget
than the session has left and its steps charged to it, the session's abort rules and
`--dry-run`, and an end when the session's heartbeat fails.

## When the LLM's API fails

A turn the LLM's API could not answer for now is asked again, with the robot holding still in
between ([ADR-0059](../adr/0059-a-turn-the-api-could-not-answer-is-asked-again.md)).

### What is asked again, and when

These are each asked again, after 5, 15, 30 and 60 seconds, or after as long as the API asked in
a `retry-after` where that is longer:

* a rate limit (429)
* an overloaded or failing server (529, or any 5xx)
* a request the server timed out (408)
* a call that timed out or lost its connection once the API has answered in this run, with a
  turn or with a status.

Up to a quarter of each scheduled wait is taken off at random, so the members of a team on one
key do not all ask again at once.

**A connection that failed before the API had answered at all** is tried twice more, half a
second and then a second later, and then ends the run, because that is as often a wrong address
or a server that is not running as a dropped connection.

**Everything else ends the run as it always did:** a key that does not work, a request the API
refused, an LLM that does not exist, a request Roboglot built wrong, and an answer Roboglot
could not read as a turn.

**What decides** is the SDK's own exception, its status and its class, and never its message. A
server that answers `x-should-retry: true` is asked again whatever its status, and one that
answers `false` is not.

<details>
<summary>The SDKs retry nothing of their own, and what they did until 0.24</summary>

Roboglot builds every anthropic and openai client with `max_retries=0`, and google-genai retries
nothing by default. A call has timed out after ten minutes without a word from the API,
whichever vendor it went to.

Until 0.24 the first two made two tries of their own inside the call, about half a second and a
second apart unless the API asked for longer. Both honoured that, openai up to 120 seconds and
anthropic at any length. A first Ctrl-C did not reach into those waits. So a call an API asked
to be left for minutes could hold a run that long before Roboglot heard of it.

The two quick tries above are what they gave a connection that never answered. So every try is
now one of Roboglot's, in the record and under the stop.

</details>

### While the loop waits

Nothing moves the robot then, the same stillness an LLM taking a minute to think leaves it in,
and the heartbeat goes on watching it.

* **Ctrl-C or `q`, a heartbeat that fails, or a team that stops its members** ends the wait at
  once. The run ends `aborted`, and the robot is put down as at any end. A stop pressed while
  the call is still out ends it there, [as above](#the-first-press), and nothing is asked again.
* **A turn asked again is the same turn,** sent byte for byte, so it is not charged to
  `max_llm_calls`.

Captured against the stand-in server in `tests/fake_openrouter.py`, started with
`--port 8766 --fail 1:529` so that its first chat request is answered 529, and this run pointed
at it:

```bash
roboglot --no-color run hello-world --llm openrouter --base-url http://127.0.0.1:8766/api/v1 --robot microduck:mock
```

```
   llm>    step 0: 1 messages (1 with image) to openrouter openai/gpt-6-sol
⚠  llm<    ERROR ProviderError: openrouter: InternalServerError: Error code: 529 - the stand-in is busy, by request after 0.1 s, asking again in 4.7 s
·  note    the LLM's API could not answer this turn (overloaded (529)), so Roboglot waits and asks it the same turn again, up to 4 times. Nothing moves the robot while it waits, the heartbeat goes on watching it, and Ctrl-C or q ends the run instead
   llm>    step 0: 1 messages (1 with image) to openrouter openai/gpt-6-sol (try 2)
   think   turn 1: calling assess_task
```

With stdin a pipe or a file the kill switch reads no key, and the note ends
`and Ctrl-C ends the run instead`. The note is said once a run, and each try after it is the
log's own line.

The counters under the verdict say how many times a turn was asked again and how long the waits
took, apart from the LLM's own seconds. The call that failed is in the LLM's seconds and in none
of the spread beside them:

```
steps 3 · LLM calls 5 (+1 asked again) · tokens 5015+100 · time 5.1 s (LLM 0.2 s, waits 4.7 s) · LLM calls p50 0.0 s, p90 0.0 s, max 0.0 s · first motion at 5.0 s, after 3 LLM calls · cost $0.0097
```

### When the run gives up

Each of these ends the run `error`, saying in how many tries, with the same counters under its
line:

* a fifth failure, after the fourth wait
* an API that asks to be left longer than 120 seconds
* a wait that would run past what the task's `max_minutes` has left.

Those minutes are the budget's clock, the wall's on a real robot. A mock's own clock does not
move while the loop waits, so there only the schedule bounds the waits.

The decision LLM is left as it was, since a turn it could not decide already goes to the pilot.

**None of this has met a real 429 or 529.** It has run against stand-ins of the SDKs'
exceptions, and against the real openai SDK talking to the stand-in server above.

### A call that never answers

It is bounded by the same minutes: the call is raced against the task's `max_minutes`, as it is
against the stop. Once they are spent it is cancelled, its `llm` record says it failed on the
budget, and it is not asked again. The run ends on its budget, with the robot put down as at any
end. A stop pressed in the same moment wins.

On a mock, whose clock stands still while an LLM thinks, a call is never cut off this way. No
single call has a ceiling of its own, which would cut long thinking short and bill the retry
twice.

An LLM's answer used to be checked against `max_minutes` only once it came. So a call that hung
held the robot past the task's whole budget for as long as the vendor's own clock allowed, ten
minutes on both SDKs.

## When the pilot is unsure

A pilot that cannot judge whether the task fits the body says so, and a person decides. That is
the third answer of `assess_task`, `uncertain`. It means the verdict itself turns on a figure
the pilot cannot judge from where it is:

* the mass or size of a thing that decides a limit
* a limit the maker never published.

**Not having found the target is not by itself one of those,** because finding the thing is the
task. It becomes one when a limit turns on that unseen thing's mass or size. That is why the
verbs that look run before the verdict: the pilot can take a frame from where it stands.

What it cannot do is go to the thing first. `search_scan`, `go_to` and `move` all wait for the
verdict. So when the deciding figure is on something out of frame, `uncertain` is the honest
answer and the person is the way past it.

**Until a verdict is recorded, a `roboglot run` pilot is told this at the moment it decides.**
When a detector looks at the frame and finds nothing, the observation ends with a line that says
nothing detected yet is not by itself a reason for `uncertain`, which is for a limit that turns
on that unseen thing's mass or size, or on a figure the datasheet does not publish.

The description says it once, at the top of a run. On the one LLM measured that was not enough:
most of its doubts were still about where the ball was
([guides/local-llms.md](../guides/local-llms.md#honest-notes)).

### The question a person answers

At a terminal `uncertain` is a y/N question with no as the default. One a person really answered
is in the record as a `decide` prompt ([above](#who-the-record-says-was-asked)).

* **A no** ends the run `aborted` and exits 1, not `infeasible` and 3. A person stopping a robot
  is the kill switch's kind of act rather than a statement about the body.
* **A go** is told to the pilot as a go: its doubt is recorded, a person read it and said go,
  and the verbs that move the body now run. It is told it should not assess again on the same
  doubt, only on something new it sees.
* **Over MCP** there is no terminal, nobody sets that answer and nothing clears the doubt. The
  verdict stays pending, and the LLM is told to ask the person it is chatting with. It asks you
  in the chat and records its own verdict again ([guides/mcp.md](../guides/mcp.md)).

<details>
<summary>Why the pilot is told a person said go: the 2026-09-23 bench</summary>

Up to 0.13.0 the pilot heard only that motion now ran. That reads the same as its own
`feasible`, and the prompt invites a pilot to assess again when it changes its mind. On the
2026-09-23 bench a pilot a person had just cleared assessed the same doubt again, as
`infeasible`, and the run ended on a question somebody had already answered.

</details>

### What `--yes` answers

**`--yes` answers that question with go**, the same way it answers a confirm gate. So a `--yes`
in a script no longer only skips confirmations: it also clears the pilot's own doubt about
whether the task suits the body.

All that `--yes` answers on `roboglot run` and `roboglot drive`, so nobody is asked: every
confirm gate, but for a verb its backend keeps for a person; the pilot's `Go ahead anyway?`,
with go; the question whether somebody is watching a body that cannot see its own fall; and the
question put before a robot only the task file's `robots:` line names connects.

**Its pilot, like one cleared by a team's standing answer or a pipe, is not told a person read
the doubt,** because nobody did. It hears that the run was started to go ahead without asking
anybody, and, as after a person's go, that the verbs that move the body now run and it should
not assess the same doubt again.

## A pilot that cannot judge: `--controller vla`

`roboglot run --controller vla` flies a LeRobot arm with a scripted pilot that hands its learned
policy one instruction at a time
([adapters/lerobot/README.md](../adapters/lerobot/README.md#a-scripted-pilot-that-a-person-judges---controller-vla)).
Neither the script nor the policy can tell whether the task was done, so a person is its whole
verdict, twice.

1. **Before anything moves.** Its answer to `assess_task` is always `uncertain`, so
   [the question above](#the-question-a-person-answers) is put.
2. **After the last segment** it asks whether the arm did it. The run is a success only on a yes
   from a person really asked: a `judge` prompt in the record. A no, a pipe on stdin, or nobody
   there is a failure.

The loop holds any pilot that says it cannot judge to that rule, whatever the pilot declares. A
budget that ends the list early still asks about the segments that ran, and the run ends on its
budget either way.

**So a vla run is refused, before anything connects, wherever nobody could answer:** with
`--yes`, with no terminal under it, and over MCP, where `serve-mcp` refuses `--controller` in
words. It is refused with `--dry-run` too, which moves nothing for anybody to judge.

**The seconds you take to answer are yours and not the run's.** They come off `max_minutes`, the
way a `--by-hand` handover's do, so a long look at the arm never turns your yes into a spent
budget.

**A prompt that ends without an answer** is nobody answering and not a no, whether at the end of
its input or with click's `Abort`. The run fails, no `judge` row is written, and the reason says
what the prompt raised.

**While it waits, the run's heartbeat does not beat.** The same holds while the confirm gate and
the verdict's question wait, since all three are asked on the thread the heartbeat runs on.
Nothing is driving the arm then: its last segment has ended, and the arm holds where that
segment left it, as a servo holds the last goal it was sent.

## When a feasible verdict contradicts itself

A verdict says two things, and they can disagree: whether the body can do the task, and, in
`needs`, what the task would require of a body.

A pilot on a Microduck answered `feasible` to a 45 minute patrol and wrote `endurance_min: 45`
in the same record. Nobody has ever published that body's endurance, and the duck walked until
its step budget ran out.

So a `feasible` is now held to the body's own datasheet before it is recorded, by the same
function that says which other body could do a task. A need the sheet does not meet, or does not
publish, is refused and named. The pilot is told the three ways on:

* `infeasible` if that need decides the task
* `uncertain` if a person could know the figure
* a corrected need if it asked for more than the task turns on.

An `uncertain` and an `infeasible` are left alone, because one asks a person and the other ends
the run anyway.

### What the check lets through

There are four exceptions, each of which would otherwise refuse an honest answer, because the
check and the words the pilot reads have to agree:

- **A zero asks for nothing**, for every number, `work_height_m` included. The tool tells the
  pilot to fill `needs` in even for a feasible verdict, and to give `0` for what the task does
  not turn on.
- **`none` asks for nothing**, for `mobility` and `manipulator`. It is how a pilot on an arm
  bolted to a table says the task goes nowhere. `any` still means some kind, so the arm fails
  `mobility: any`.
- **An unpublished terrain meets `indoor_flat`** on a body that moves, because that is what the
  prompt tells such a body to assume about itself.
- **A body that does not move meets `indoor_flat`**, and anything above it is refused as
  `(it does not move)`, which is the sentence its prompt carries instead of a terrain.

**A body with no datasheet at all gets neither floor.** Its prompt tells it to treat every
physical limit as not published.

**One reading is kinder to a pilot's own sheet than to a stranger's.** A `work_height_m` against
a sheet with no working height band is not held against the pilot's own verdict, because the
prompt never lists a working height as missing. The list of bodies that could do the task still
refuses it.

<details>
<summary>What the check was up to 0.13.0, and what it did to an SO-101</summary>

Up to 0.13.0 there were two exceptions, the zero stopped short of `work_height_m`, and the only
floor was the one for a body that moves. On the 2026-09-23 bench the pilot of an SO-101 filled
every field in as it was told. Its own sheet refused it for needs of exactly that kind on nearly
every run. Each refusal became an `uncertain` and then the y/N question at the terminal.

</details>

### What the check costs and cannot do

On the one LLM measured so far it turns a silent `feasible` into an `uncertain`, which is then
[the question above](#the-question-a-person-answers). So under `--yes` the check costs one LLM
call and leaves the contradiction in the transcript rather than stopping the run.

* **It cannot catch silence**, because it reads what the pilot declared. A pilot that never
  mentions the figure its plan hinges on passes exactly as it did before.
* **It asks more of a pilot that answers fully**, which is the same fact from the other side. A
  duck asked to nudge a 60 g ball has no published payload to compare against. So a pilot that
  honestly writes `payload_kg: 0.06` is refused where one that writes nothing is not.

That is refuse by default doing what [ADR-0032](../adr/0032-datasheets-and-the-verdict.md) says
it should. The way to answer it once rather than every run is a `glot: 2` `datasheet:` block in
the task file. A figure given there replaces the adapter's and is rendered as coming from you,
so the pilot is comparing against a number somebody stands behind.

## Dry run

`--dry-run` sends nothing, and the log names every verb an LLM *would* have run, with the
parameters it chose. Use it the first time you point a new `.glot` at hardware.

```
⚠  gate    dry_run: skipped would run walk_to, sent nothing (target='ball', stop_distance=0.22, timeout_s=20)
```

A parameter the LLM left unset shows as `null` rather than being dropped, because on a dry run
the omission is the thing you are checking.

### What a dry run does not do

* **It does not get you past the verdict,** because that gate runs before this one. A task the
  pilot judges infeasible ends with nothing logged rather than with the list of verbs it would
  have sent. That is the one case where `--dry-run` tells you less than you asked for.
* **It does not move the arm into its rest pose,** because it moves nothing. On a LeRobot arm
  with a pose recorded that is a change of behaviour worth knowing before you press Ctrl-C and
  walk away. The arm ends the dry run holding itself up, with a line saying so, instead of going
  limp.
* **It holds back only what goes through the transport a verb is handed.** An adapter whose verb
  reaches its body some other way is outside it: an SDK handle, a socket, or the adapter itself
  held from before the call. Such a verb sends on a dry run as it does on any run. The adapters
  Roboglot ships reach their bodies through the transport. The rule for one you write is in
  [adapters/writing-an-adapter.md](../adapters/writing-an-adapter.md#everything-a-verb-does-to-the-body-goes-through-its-transport).

### What still runs

* **The verbs whose adapter declared them `read_only`:** `observe` (alias `get_frame`),
  `report_state`, the rosbridge base's `introspect`, and whatever a body Roboglot never shipped
  flags for itself. Such a verb reads for real, and nothing else it does reaches the body.
* **The stops Roboglot sends of its own accord:** the executor's, after a verb it ended because
  it timed out, raised, or was aborted or cancelled, and the run's last stop as it ends. Each
  asks the body to hold still and nothing more. A dry run keeps them rather than trust that a
  verb it had to end sent nothing.

**A `stop` the pilot calls on a dry run sends nothing,** and is answered
`[dry-run] stop not sent`, as every verb that is not a read is. A dry run still ends as any run
does, on the kill switch, a budget or its own end. None of those waits on a verb's stop, since
nothing a verb sent reached the body.

<details>
<summary>What a verb that reads may reach, and what is refused on its way to the body</summary>

The transport such a verb is handed lets through two things:

* **its reads:** `get_state`, `get_frame`, `get_frames`, `introspect`, `now` and `sleep`
  (`DRY_RUN_READS` in `roboglot/safety.py`)
* **plain data,** a camera's error or its names: a number, a string, a boolean, bytes, None, an
  enum member, and a tuple, a list, a set, a dict or a dataclass of nothing else. One that can
  change is handed over as a copy. The class of an enum member or a dataclass counts with it,
  and may hold functions and plain data and nothing more.

Anything else is refused on its way there:

* an intent, a stop intent or a stop
* any other method of the transport, the arm's own `go_to_rest`, `let_go` and `take_hold` among
  them
* any other value, the adapter's own backend behind its public `transport` among them.

Each is recorded as a `dry_run` gate `refused` with the reason
`<verb> sent <what>, and a dry run sends nothing`. The verb fails with `[dry-run] <verb> tried
to send <what>, and a dry run sends nothing to the body`, whatever it says of itself.

The flag is the verb's own word. A verb that carried it and sent an intent, called one of those
methods, or went one attribute further, to the backend, used to move the body in a run that
promised to send nothing.

</details>

## On hardware

One of the ten bodies has run on hardware.

### What has run

<!-- generated: arm-history, by scripts/hardware_docs.py from ARM_BENCH in roboglot/adapters/catalogue.py. Change a row there and run the script, not this block. -->

An SO-101 has run Roboglot on 8 days on record: 2026-09-15 on 0.9.0, 2026-09-23 on 0.12.0,
2026-11-04 on 0.31.1, 2026-11-06 on 0.31.3, 2026-11-10 on 0.33.0 and 0.34.0, and 2026-11-11,
2026-11-13 and 2026-11-14 on 0.34.0. LeRobot was 0.6.1 under Roboglot 0.9.0 to 0.33.0 and 0.7.0
under Roboglot 0.34.0. The runs of 21 [examples](../examples/lerobot/README.md) on those days have
a log.

<!-- end generated: arm-history -->

**The first day, 2026-09-15.** A LeRobot SO-101 follower arm ran `lerobot-lookout` and then a
series of free-form `--goal` runs, piloted by OpenAI gpt-6-astra on Windows 11 with lerobot
0.6.1. It waved the wrist about 27 degrees either way, waved again from a raised pose, and
opened and closed the gripper. **It also fell at the end of every one of those runs**, because
LeRobot's `disconnect()` drops torque, which is the whole reason [the rest pose](#the-rest-pose)
exists.

**2026-09-23.** The same arm ran 26 runs on Roboglot 0.12.0, under a registered name with a rest
pose recorded. That afternoon is where the parking, release and verdict changes on this page
come from.

What has run on an arm since is in [the arm's Status](../adapters/lerobot/README.md#status).

[adapters/lerobot/first-run.md](../adapters/lerobot/first-run.md) is the account, including what
the first day did not measure. Most of what this page would want to know is on that list:
whether the holding band is right, what a joint reads after ten minutes of work, and whether a
stall is caught on purpose rather than by luck.

**The other nine bodies have not been on hardware at all.**

### Before your robot moves

1. **Run the contract on the body's mock first,** `--robot microduck:mock` or
   `--robot lerobot:mock`. It shows the allowlist, the gates and the budgets working, and
   nothing about how the robot will move.
2. **When you do reach the robot, start with `--dry-run` every time.**
3. **Then run a `.glot` whose `allow` list is the smallest thing that could work,** and then
   widen it.

**You are responsible for your robot.**

The arm's mock is its real backend over an arm in memory. So the connect, the travel read off a
calibration, the refusals past it and the rest move are the code that will drive the arm.

**A task file can name the robot, and you are asked first.** Its `robots:` line names a mock on
its own word and any other backend only on your yes. The question is put at the console before
anything connects, and names the backend and the address it connects to. `--robot`, a registered
name or `--yes` skips it. With nobody to ask (a pipe, a file, the page, `serve-mcp`) the command
is refused.

### Where Roboglot takes torque off a robot

**There are two places where Roboglot takes torque off a robot, and only a person can ask for
either.**

#### `roboglot run --by-hand`

This releases a LeRobot arm at the start of a run, so you can lift it, put whatever the task
needs into the gripper, and set the pose the run begins from. Its limits:

* **Only that arm.** The flag is refused on the other nine bodies by name.
* **Only at the pose recorded with `roboglot robot rest-pose`.** An arm held up by torque alone
  falls the instant torque goes. So the arm refuses to be let go of anywhere else, and a run on
  an arm with no pose recorded is refused before it starts.
* **Only when a person typed the flag at a terminal,** which is also checked before anything
  moves.
* **Never by anything else.** Releasing is not a verb, it is in no `allow` list, and it is
  deliberately not on the `RobotAdapter` protocol, so there is nothing for an LLM or an MCP
  client to call.

When you press Enter, Roboglot writes the pose you left the arm in as the goal *before* it
re-enables torque, writes it again, and reads it back. It ends the run rather than starting it
if a joint moved more than five degrees while your hand was still on it.

#### `roboglot robot release`

`roboglot robot release NAME` is for an arm left holding itself up. It puts the arm down before
it lets go of it, because an SO-101 has no brake and an arm let go of where it stands drops
([ADR-0058](../adr/0058-letting-go-of-the-arm-means-putting-it-down-first.md)).

1. **It says what comes, asks, and only then connects.** Connecting takes torque off every motor
   for a moment, so support the arm while it does, and take your hands away when it says so.
2. **It waits 3 seconds for your hands** before the fold. A Ctrl-C or `q` in those seconds stops
   it with nothing moved.
3. **It folds the arm to its rest pose,** closes its gripper and lets go of it there. Then it
   reads torque back off every motor and says what it read.

**Where that fold misses,** it puts the two questions a run puts
([under "Kill switch" above](#the-two-questions-after-a-missed-fold)). Enter at the second, put
only if a second fold misses too, takes torque off where the arm stands and drops it into your
hands. Anything but Enter at either, a wait that runs out after 60 seconds, a Ctrl-C, a `q` or a
terminal with nothing to read leaves torque on, as it always did.

**An arm with no rest pose recorded** has nothing to fold to. Its one question, which says the
arm will drop, is asked before anything connects.

The limits are otherwise those of `--by-hand`:

* **Only the arm.**
* **Only when a person asks.** `--yes` skips the question before the connect and nothing else,
  so those about a missed fold are still put wherever a terminal can ask them, each needing its
  own Enter.
* **With no terminal** a fold that misses keeps torque on and nothing more is tried. An arm with
  no rest pose is refused, `--yes` or not, and without `--yes` the command refuses before it
  connects.
* **The questions are never put** on a dry run, over MCP, in a team, over an arm that stopped
  answering, or over one whose torque reads off on some joints after the fold. Those may already
  have dropped, so the run names them and says to hold the arm and cut its power.
* **Never a verb or a tool.**

On an arm, the release has folded it and let go in [E171](../examples/lerobot/e171/README.md).
On 2026-09-23 the power switch was the only other way to put down an arm a run had left
energised, and every run that got to its end that afternoon finished there
([adapters/lerobot/README.md](../adapters/lerobot/README.md#the-torque-rule)).

### An arm still limp in your hands

**If a run ends while the arm is still limp in your hands and no take-hold has been refused,
Roboglot picks it up before it folds it.** That state takes a Ctrl-C during the placement wait
or a heartbeat that died there.

The way out of it is the `stop` every teardown opens with. On an arm that is in somebody's hand
that stop takes hold first, at wherever your hand has it. You are told to take your hands away,
and 3 seconds later the rest move puts it down from there. Sending a goal to a limp servo would
have been a stop that stopped nothing.

**It never takes hold while a joint reads outside its calibrated travel.** A goal written where
that joint is lies past the travel and is pulled to the end of it, and none leaves the servo the
last goal it had. So torque stays off. You are told at once, as the take-hold at Enter tells
you, which joint and where it reads, and it goes on the record.

**Once a take-hold has been refused, Roboglot leaves the arm alone for the rest of the run,**
whether that was at the end of the placement wait or in that stop. There is no second take-hold,
even after you move the joint back inside, no goal and no fold, because the arm is in your
hands.

#### What you are told

It is what a read found. Where the take-hold switched nothing on, the close says so in the one
line that is worth reading:

```
the arm is limp and in your hands (...): put it down before you let go of it, because nothing is holding it up
```

The other cases have words of their own:

* **An arm still lying at its rest pose with every motor off,** because you pressed Enter
  without lifting it out of a fold recorded past its travel. It is said to be still limp at its
  rest pose, with the joint to lift inside its travel before Roboglot takes hold.
* **A take-hold whose read found some motors on.** It names the joints that hold and says the
  rest is limp, and to keep hold of the arm and cut its power.
* **A take-hold that asked for torque with nothing read back** may have left the arm energised.
  So you are told Roboglot cannot confirm whether it has torque, to hold it as though it may
  move or drop, and to cut its power to be sure. The close says the same.
* **A release that left some motors energised.** "nothing is holding it up" would be the wrong
  line there too, so that close names the joints that still read torque on and ends on cutting
  the power.
* **A release nothing read back at all,** one that raised or that a Ctrl-C landed on. The close
  says exactly that, since the motors LeRobot could not confirm, or every motor of a call that
  never came back, may keep their torque. Hold the arm as though nothing holds it, put it down,
  and cut its power to be sure.

**That line and the "torque was left on" one**
[under "A LeRobot arm" below](#letting-go-of-the-arm) are opposites on purpose, and Roboglot has
to pick the right one. Whoever reads this one is holding the arm, and being told instead that it
is holding itself up is the sentence that gets an arm dropped.

**A read speaks for the arm only when the bus carried it after the last torque write,** release
or take-hold. The run's heartbeat reads the arm on its own clock, and a read that got the bus
just before a write says nothing about what that write did.

### An XLeRobot (a 12 kg dual-arm cart)

- **The watchdog stops the wheels and nothing else.** Upstream's 500 ms deadman calls
  `stop_base()`, so the 14 arm and head servos keep holding their last goal under torque.
  `deadman_scope` says `base_only`, and that is the robot's entire safety authority.
- **Nothing reports a battery**, so a battery abort can never fire. The power station's switch
  is the only e-stop and it is not on the network.
- **The host exits by itself after an hour** with no supervisor anywhere upstream, so a long
  session ends as a heartbeat failure rather than an error.
- **Put blocks under the wheels until you have checked the turn direction.** Roboglot converts
  rad/s to the deg/s the wire wants, and a wrong conversion is a 57x error.
- **Work through**
  [adapters/xlerobot/hardware-checklist.md](../adapters/xlerobot/hardware-checklist.md).

### An AlohaMini (two arms on a 600 mm motorised lift)

- **As upstream ships it the arms are limp**, so the safest bring-up is on the stock host, where
  the base and the lift can be exercised with no arm risk. Roboglot's own host wrapper is what
  turns torque on. Upstream's `disconnect()` turns it off again, so a loaded arm falls when that
  host exits.
- **The watchdog covers the base and the lift** (`base_and_lift_only`), a second after the last
  command the host took. Upstream's host since 2026-09-08 also sends every arm joint to where it
  reads then, which holds nothing on an arm with no torque, and leaves a hand that was closed on
  something with no order to squeeze.
- **So `move_joints` and `home_arms` say their goal for as long as they wait**, and end on what
  the joints read: an arm that has met something, or cannot get there, is held where it stands
  and said. Nothing said later names a goal the host has replaced.
- **`lift` ends on a stop**, once the lift stands at its height: the last step it was sent would
  go on for a second.
- **`home()` leaves the lift travelling** at full speed, because the write that would zero that
  register is commented out upstream. Roboglot sends `stop` as its first command after
  connecting for exactly this reason, and once more when the first answer says it is a host from
  2026-09-11 on, which takes another one.
- **How the lift stops depends on the host.** An older one has a zero for it. A newer one has only
  a height, so a stop holds the lift where it was last measured and says so again until it is
  still: as read from upstream's source it goes on for a few millimetres and comes back. If it
  cannot be shown still within a second, `stop` says that the lift may still be moving. No lift
  has been stopped either way.
- **A host from 2026-09-11 on takes commands from one client at a time.** While upstream's own
  client has the robot, Roboglot's verbs are refused and its stop is not taken, and each says so.
  Stop the robot from the client that has it.
- **Clear the lift's whole travel before powering it.** How fast it moves in mm/s is not stated
  anywhere upstream, so Roboglot's duration estimate for `lift` is an assumption.
- **Work through**
  [adapters/alohamini/hardware-checklist.md](../adapters/alohamini/hardware-checklist.md).

### A ToddlerBot (a 56 cm, 3.4 kg humanoid)

- **It cannot get up.** There is no get-up policy for this body at the pinned commit, so a fall
  ends the run and needs a human. Every moving verb refuses once it is down.
- **Work through
  [adapters/toddlerbot/hardware-checklist.md](../adapters/toddlerbot/hardware-checklist.md) in
  order.** It keeps the feet off the ground until step 14, and steps 11 and 12 (pull the network
  cable mid-move, then send `SIGTERM`) are the two that matter most.
- **An exit code of 3 after `SIGTERM`** means the daemon could not reach the safe pose and left
  the robot torqued and holding: support it before you power it off.
- **The deadman is a slew, not a stop.** There is no velocity at this hardware boundary: the
  command is an absolute pose. On silence the daemon Roboglot ships slews to the safe pose at
  upstream's own rate, waist first, and holds. It never goes limp, because on this body torque
  off is a fall.
- **Roboglot owns the control loop here**, which is true of no other body. Upstream's own
  `step()` is a no-op, so nothing times out and nothing re-arms without the daemon.
- **A good first contract** is the shipped `toddlerbot-lookout`: it moves no leg, no arm and no
  waist.

**An LLM server or a detector on the same board competes with that loop.** This robot carries a
Jetson. Roboglot stays on your laptop, but the board can hold an LLM server and Roboglot's host
daemon beside Roboglot's ToddlerBot daemon ([guides/jetson.md](../guides/jetson.md)). An LLM
server or a YOLO detector saturating the CPU and the memory bus is the load that starves a fifty
hertz loop, and here a starved loop is a fall.

**Nobody has measured that contention on any board.** Keep the robot on a stand the first time,
watch `tegrastats` while an LLM answers and the detector runs, and consider pinning the LLM
server off the cores the loop runs on. The host daemon's unit already yields, at `Nice=10`,
under `MemoryMax=2G` and first in line for the OOM killer.

### A Microduck (a 25 cm biped)

- **Run on the floor, not a table.** A 25 cm biped and a table edge do not mix.
- **Keep pets and kids clear of `kick`** (and `grab`, and `roulade`).
- **Roboglot never sends `robot.relax`** (torque off, and the robot collapses) or `robot.init`
  (moves every joint). Use `robotctl` for those, with the robot on its stand.
- **A good first contract:** `allow: [quack, gaze, stop]`, then add walking.

**A gamepad does not out-rank Roboglot.** robotd keeps one twist, the newest from any client,
and ranks no client above another (`padd drives while a pad is connected` on the
[Microduck page](../adapters/microduck/README.md)). Nobody has tried any of this on a duck.

* **A connected pad whose sticks nobody touches** sends a stop every 100 ms, and Roboglot
  re-sends its twist every 100 ms while a verb walks. So the twist the duck walks on flips
  between the two, and letting go of sticks nobody was touching changes nothing.
* **A stick that asks for motion** goes out on every tick of the pad, more often than Roboglot's
  twist, so robotd holds the pad's most of the time. Once robotd's state has gone three frames
  without showing Roboglot's twist, Roboglot holds the walk back and the verb fails with
  `robotd has not taken robot.move`. Letting go of the stick after that leaves the pad's stop as
  the newest twist until the pilot sends its next walk.
* **What ends a Roboglot walk outright** is Roboglot's own `stop`, from Ctrl-C or `q` at the
  terminal, or the pad button that sits the duck, since Roboglot sends no walk to a duck that is
  not standing. That button is `sit_toggle`, on A unless the robot's owner moved it.
* **On robotd daemon-v0.18.8 or later** a stock pad's Y and two bumpers end one too. Each plays
  an emotion, robotd holds the twist at zero while one plays, and the verb fails with
  `robotd has not taken robot.move`.

**robotd's deadman does not fire while Roboglot walks the duck.** It zeroes a twist older than
0.5 s, and Roboglot re-sends its twist every 100 ms for as long as a verb walks. So the deadman
stops the legs only once Roboglot's twists stop arriving: a tunnel pulled out, a laptop asleep,
a process killed.

A pad that drops out mid-walk is none of those. The walk goes on, and `padd` asks robotd to sit
the duck 1 s after the pad went, after which Roboglot sends no walk to a duck that is not
standing.

**A duck that drives itself walks on after a `stop`.** From `daemon-v0.19.0` robotd can have the
duck follow a laser dot. From `daemon-v0.21.0` it can play soccer with it, or let it go about as
it likes, its autonomous mode. From `daemon-v0.23.2` it can have the duck follow a duck or a
person it sees. `robot.stop` zeroes the twist robotd's clients share, and ends none of the four.

* **Roboglot refuses every verb that moves a duck in autonomous mode,** and ends a walk that mode
  takes over. A dot, a ball or the follower gives way to a client's walk and walks no duck on its
  seat, so past any of them a `move` goes through and `sit` halts the duck, and what looks first or
  goes by what it saw is refused. A `stop` goes out all the same, and answers that the duck may
  still be driving itself.
* **What ends it** is in the refusal: `robotctl autonomous off`, `robotctl soccer off` or
  `robotctl laser-track off`, run on the robot, or for the follower, which has no command,
  `[follow] enabled = false`, set on the robot with `sudo robotctl configure`.
* **This was read in robotd's source,** and nobody has seen it on a duck.

### A LeRobot arm (an SO-101 class arm on a desk)

The order to bring one up in, nothing moving until step 10, is
[adapters/lerobot/hardware-checklist.md](../adapters/lerobot/hardware-checklist.md). A good
first contract is the shipped `lerobot-lookout`, which moves no joint.

#### Around the arm

- **An arm sweeps a volume.** Clear it before `move_joints`, and keep hands out of the path. A
  gripper is a pinch hazard even at the 50 % torque cap LeRobot writes at `configure()`.
- **That cap is on the gripper and on nothing else**, so the five body joints have no protection
  but their own firmware and Roboglot's heat gate: a joint at or above 60 °C refuses to move.
- **There is no e-stop and Roboglot cannot give it one.** Cutting the servo supply is the only
  thing that stops this arm in every case, the one where Roboglot itself has died included.

**A slow move is a long one.** Keep the hand near the switch for the whole of a slow move, not
only its start ([adapters/lerobot/README.md](../adapters/lerobot/README.md#the-manifest)).

* **`move_joints` takes the `duration_s` it is given,** up to 12 seconds, a nudge of a few
  degrees included. Only a goal the joint is already within a tenth of a degree of goes out at
  once.
* **A joint that meets something partway** is called stalled only when that time is up, pushing
  against a goal one step ahead of it until then.
* **A goal outside the travel the pilot was shown** is refused before anything moves.
* **Nothing moves faster than the step cap,** 50 degrees a second, whatever the time asked for.
  A joint that reads past its travel first rises to the edge of it at the servo's own speed,
  before any pacing starts.

#### A learned policy on the arm

**`pick` and `manipulate` hand the whole arm to a learned policy** for one segment, `pick` for
up to a minute and `manipulate` for 10 s unless a task file says otherwise, up to 60. Watch
every segment, and keep `stop` within reach: a stop from anywhere, the heartbeat's included,
ends a segment before it holds the arm.

* **Both are confirm-gated for that reason,** a `--goal` run's `manipulate` included, so a
  person at a terminal is asked before each segment.
* **Under `--yes`, and with a pipe or a file on stdin, nobody is asked.** A segment the pilot
  calls goes ahead on the pilot's word and a yes nobody said, and the record says the gate was
  allowed without naming anybody ([above](#where-nobody-was-asked)).
* **Over MCP both verbs need `serve-mcp --yes`,** so Roboglot asks nobody before any segment
  there.
* **`--controller vla` refuses `--yes`,** and a run with no terminal to ask on, since its
  verdict is a person's.

**A policy moves no joint faster than a verb may.** Its step cap is the verbs' speed, 50 degrees
a second at the default step, divided by the policy's rate. So a policy at 30 Hz takes steps of
about 1.7 degrees, and never more than one verb step. The cap is on the follower for the length
of a segment and put back to the verbs' step however the segment ends.

**A goal past the travel is clipped to it and counted.** These end the segment, each with the
arm held:

* such a goal held there for a second
* a hot joint, or torque off
* a camera that gave no frame, or a read the arm did not answer
* an action that is not a finite number, or three failed sends in a row
* a policy that stops answering.

**The stretch past the travel is the one a policy's cap does not cover.** A joint that reads
past its travel is left out of every goal a policy sends, as a stop leaves it out, and a segment
will not start with one more than 2 degrees outside. That keeps a policy from starting a rise
out of a fold. It cannot halt one a move had already started, which the servo finishes at its
own speed, so [the power switch is still the only stop](#what-stop-does-on-the-arm) for that
stretch.

**The policy runs in a server of its own**, `roboglot policy serve`. No Roboglot command loads a
checkpoint in the process that holds the serial bus, because a checkpoint's processors can name
code to import ([guides/policies.md](../guides/policies.md), [SECURITY.md](../../SECURITY.md)).

* **Its answers move the arm,** so it wants a token on every request and binds loopback unless a
  TLS proxy stands in front of it.
* **At connect, before any torque,** the arm checks that the policy fits its motors, cameras and
  calibrated travel, and that the latency the server declares is one its chunks can carry.
* **A server that stops answering** ends the segment with the arm held. It ends starved on the
  arm once what was queued has played out, after 1 s, or 5 s between chunks with
  `--no-async-chunks`. Where a queue outlasts the client's own deadline, it ends on that
  deadline.
* **What no bench has measured yet** is how fast its loop runs on the real bus while the same
  laptop infers.

**`--accept-other-frame` changes what drives the arm, never where it may go.** Given beside
`--policy-url`, it lets a policy connect whose learned readings lie outside this arm's
calibrated travel, one trained on an arm calibrated another way. The connect otherwise refuses
it.

* **Give it only when you know the two frames match.** The run's record says it was given.
* **The limits above all hold:** the clip to this arm's travel and the count, the end after a
  second held there, and the step cap. So the arm goes nowhere it could not go without the flag.
* **What changes** is that a policy whose frame may not be this arm's chooses the goals inside
  the travel, so it may pin a joint at the edge of it.

#### What `stop` does on the arm

`stop` holds position and never releases. It leaves the gripper's goal alone, so a failed verb
never drops what is held.

It also writes no goal for a joint that reads past its calibrated travel, because the servo
would clamp "stay here" to its limit and drive the joint there at full speed. Its summary names
each joint it left alone.

**That skip cannot halt a rise already under way.** It avoids starting a rise out of a fold. But
any goal Roboglot writes to a joint while it reads past its travel is the limit to the servo, so
a joint a move had begun lifting keeps rising to that limit whatever the stop does. The power
switch is the only stop for that stretch.

#### The rest pose

**A run needs a recorded rest pose, because nowhere else may the arm be let go of when it
ends.** LeRobot's own `disconnect()` disables torque by its default. Up to 0.23 Roboglot asked
for that at the end of every clean session over an arm with no rest pose recorded, and the arm
dropped where it stood. Since 0.24 such an arm keeps its torque.

Fold the arm by hand while nothing is connected, and record where it sits with
`roboglot robot rest-pose <name>`. Roboglot then drives the arm there twice:

* **At the end,** between the `stop` and the close, on every exit path there is: success,
  failure, infeasible, a spent budget, an abort, an error and Ctrl-C.
* **At the start,** before the pilot gets control. A run that cannot reach it aborts before the
  first LLM call.

The fold drives the five body joints only. The gripper is recorded and the fold leaves it alone,
as `stop` does and for the same reason. `roboglot robot release` and the end of a `--by-hand`
run close it once the fold has arrived.

**With no pose recorded,** which is also where `roboglot robot rest-pose <name> --clear` leaves
an arm, a run, a dry run, an MCP session and a team refuse a real arm before anything connects.
A probe, `doctor` or `robot list --probe`, keeps its torque on where it stands and says so, so
the arm is powered and holding itself up after the command has ended. Up to 0.23 a probe let go
of it there. At a terminal `doctor` asks first whether to drop it into your hands
([ADR-0058](../adr/0058-letting-go-of-the-arm-means-putting-it-down-first.md)).

**An MCP session parks the arm at both ends too.** It refuses to open at all if it cannot get
there, because a client is about to drive a body nobody has established the pose of
([guides/mcp.md](../guides/mcp.md)).

**A rest pose past the calibrated travel is parked at the edge of it.** A servo on this arm is
never driven outside the travel its calibration recorded: LeRobot writes that travel into it as
two limits, and it clamps every goal to them. A folded arm can still sit past them, because a
reading is not clamped. So:

* The rest move drives each joint clipped into its travel.
* A joint recorded past it is at rest at the edge, or anywhere beyond it on the fold's side.
* Torque is released there, and the run says once which joint is free to settle the rest of the
  way.

**Watch the first one with a hand near it.** Whether a joint let go at the edge settles onto its
fold gently has not been watched on an arm yet.

Calibrate with every joint taken all the way into the fold, then record the pose, and the fold
is inside the travel to begin with. A new calibration moves the zero of any joint whose travel
it records differently, so record the pose again after one
([adapters/lerobot/README.md](../adapters/lerobot/README.md#a-pose-past-the-travel),
[ADR-0045](../adr/0045-a-rest-pose-the-calibration-cannot-reach.md)).

<details>
<summary>The fold of 2026-09-23 that the rest move could not reach</summary>

On 2026-09-23 a recorded fold sat about 20 degrees past the floor of `shoulder_lift`'s travel.
The rest move could not get there, runs aborted before the first LLM call, and every run that
got to its end kept torque on. The `stop` at the end of a run hauled the folded shoulder up out
of its fold.

</details>

#### Letting go of the arm

At the end of a session LeRobot's `disconnect()` takes torque off only where Roboglot's close
asks it to. With a rest pose recorded, that is once the arm has been driven back to it, or to
the edge of its travel where the pose lies past it.

**An arm that did not reach that pose keeps torque instead of letting go.** Roboglot turns
LeRobot's flag off for that one case, leaves the arm holding itself up, and prints one line:

```
the arm is not at its rest pose (...), so torque was left on and it is holding its pose. Holding heats the servos, and a servo that reaches its cut-off goes slack without announcing it, so do not leave it holding. To put it down, clear whatever is in its way and run roboglot robot release NAME, which folds it to its rest pose and lets go of it there: support the arm while that connects, because connecting takes torque off every motor for a moment. Or hold it and cut its power
```

**Put it down now.** The arm is energised, the run is over, and nothing is going to put it down
on its own. Nothing reads its servos either, so do not leave it holding.

1. **Clear the way first,** because a fold that runs into whatever stopped the last one stops
   again.
2. **Run `roboglot robot release`,** and support the arm while it connects, because connecting
   takes torque off every motor for a moment. It then folds the arm to its rest pose from
   wherever it now is and lets go of it there.
3. **Or hold the arm and cut its power,** which works when the command cannot reach the arm.

The line says the arm is holding its pose, which is true of it as it stands and of nothing that
connects to it.

* **The brackets** name the joint furthest from where it was asked to be, what it reads, and why
  nothing put it there. That is a joint stopped short *inside* its travel: one parked at the
  edge of its travel, or folded past it, has reached the pose.
* **`NAME`** is the name the arm was registered under wherever Roboglot knows it. It stays
  `NAME` where it does not, which is a bare spec such as `doctor --robot lerobot:real`.

**A run at a terminal puts its two questions before the line**
([under "Kill switch" above](#the-two-questions-after-a-missed-fold)), and only over an arm that
answered. An arm that went quiet, which is what cutting its supply looks like, gets a line that
says Roboglot cannot tell whether it is holding itself up, and to hold it and cut its power.

**On a run with no `--by-hand`, a second Ctrl-C during the end-of-run rest move skips the close
entirely,** and the process exits with the arm [still energised](#a-second-press). Clear its way
and run `roboglot robot release <name>`, supporting the arm while it connects, or hold it and
cut its power.

**A probe and a dry run now leave torque on where they used to drop it.** Neither ever moves the
arm, so away from its recorded rest pose both end with torque on:

* **A dry run** prints the line above.
* **`roboglot robot list --probe`** says `ok, torque left on: not at its rest pose` in its
  `reachable` column. Its connect still takes torque off every motor for a moment, with no
  warning printed first, so hold an arm that is holding itself up before you probe it.

`roboglot doctor` is the other way round. It drives a probed arm back to the pose and says which
it got in a `rest pose` row, because a doctor probe disconnects like anything else, and that is
one of the ways the arm fell.

### A wheeled base over rosbridge

- **No deadman was verified anywhere in that stack.** If Roboglot dies mid-verb the base keeps
  its last Twist until its own driver times out, if it does at all. Test on blocks with the
  wheels off the ground before testing on the floor.
- **Roboglot's own stop is the entire stop authority.** It re-sends the Twist at 10 Hz while a
  verb runs, and publishes a zero Twist on `stop`, on close, and when the heartbeat fails.
- **The speed limits are Roboglot's caution** (`limits.max_vx`, `max_wz` in the manifest), not
  the base's capability. Lower them before the first real drive.
- **A good first contract:** `allow: [observe, report_state, introspect, stop]`. Nothing there
  publishes a Twist, so you can read what the bridge says the robot is before you drive it.

### An Open Duck Mini v2

- **If it falls, Roboglot cannot pick it up, and on hardware it cannot tell that it has.** There
  is no get-up policy, so `stand_up` does not exist for it, and nothing on the bridge backend
  detects a fall. No verb refuses because the duck is down, and every observation says
  `fall-blind`. You are the fall detector: keep it on a stand until you trust the link.
- **The only e-stop is the power switch.**
- **The deadman is Roboglot's own, and it runs on the robot.** Roboglot's bridge daemon zeroes
  the velocity after 300 ms of silence, inside the call the control loop makes every tick. So a
  server thread that is starved, wedged or dead still stops the duck. Test it by pulling your
  laptop's Wi-Fi mid-walk before you rely on it.
- **Going limp is unreachable rather than forbidden.** The only channel from the network to the
  body is seven floats and a few buttons, so no message reaches a torque register.
- **Head control is off** unless you start the daemon with it on, and then it is clamped to 80
  percent of the runtime's own range and rate limited. Upstream warns that head control can
  break the head. The four head values are offsets added to wherever the walk policy is holding
  the head, not absolute angles, so that clamp bounds an offset rather than a joint.
- **The Feetech serial bus has exactly one owner.** The bridge *is* the walk loop, so do not run
  it and upstream's script at the same time.
- **The bridge binds loopback and wants a token,** because a port that walks a robot on a shared
  network is a hazard. Prefer `ssh -L 9871:127.0.0.1:9871 your-pi`.
- **The camera has no authentication at all.** It is a second process (`roboglot_duck_camd.py`)
  serving one JPEG over HTTP. It binds loopback and refuses to start on any other address unless
  told that is on purpose, because it shows whatever the robot can see. Tunnel it rather than
  exposing it.
- **A good first contract** is the shipped `open-duck-lookout`: it looks and speaks, and moves
  no leg.
- **The order to bring one up in,** feet off the ground until step 10, with an abort condition
  at every step:
  [adapters/open_duck/hardware-checklist.md](../adapters/open_duck/hardware-checklist.md).

## On other bodies

Roboglot drives more than the duck, and the honest answer to "what stops it when Roboglot goes
quiet" differs per body. Each manifest says so (`safety_authority: {native, deadman}`), and
`stop` always means stop, never collapse.

| Body | Native authority | What `stop` does | Never sent |
|---|---|---|---|
| Microduck (`microduck:*`) | `robotd_deadman`: velocity zeroes when intents stop | `robot.stop` | `robot.relax`, `robot.init` |
| Huebot (`huebot:*`) | `none` claimed on `huebot:jsonrpc`, with no deadman, until a Huebot has passed step 3 of [its checklist](../adapters/huebot/hardware-checklist.md), which tests it on a stand before anything walks. Roboglot relies all the same on the deadman the shim its maker is writing is asked to keep, robotd's: velocity zeroes when intents stop. Nobody has seen it | `robot.stop` | `robot.relax`, `robot.init`, and `robot.look` and `robot.head`, which the shim does not answer yet |
| LeRobot arm (`lerobot:*`) | `torque_limit`: the gripper's torque and current caps and nothing on the five body joints (`extras.torque_limit_scope` is `gripper_only`), plus a capped step per action that Roboglot sets. No deadman: a position-controlled arm holds its goal | holds: it re-sends the present position as the goal for each of the five body joints that reads inside its travel, writes none for one that reads past it, and leaves the gripper's goal alone. The rest move that follows a run's last `stop` is the only thing that puts the arm down | `disable_torque`, of Roboglot's own accord: only [a person asks for it](#where-roboglot-takes-torque-off-a-robot). LeRobot's `disconnect()` still does it at [the end of a session](#letting-go-of-the-arm), but only where Roboglot's close asks it to |
| rosbridge base (`rosbridge:*`) | `none`: neither rosbridge nor the driver has a deadman we verified | publishes a zero Twist | silence: the Twist is re-sent at 10 Hz while a verb runs |
| Open Duck Mini v2 (`open_duck:*`) | `none` in the robot, but Roboglot's own bridge daemon runs on it and zeroes the velocity after 300 ms of silence, inside the 50 Hz loop | zero velocity, head held, torque still on | anything that reaches torque, the head-control mode button, any direct servo or IMU read |
| XLeRobot (`xlerobot:*`) | `none`: the host's own 500 ms watchdog is real, zeroes the three wheels and does [**nothing else**](#an-xlerobot-a-12-kg-dual-arm-cart) | zeroes the three velocity keys, then holds each arm joint sent a goal no stop has held since where it reads, by a reading taken after the stop began. Without one in time the joint goes on to its goal, and the stop says so. A joint's goal asked for after the stop began is left out of its words, which hold the joint where a stop under way has held it, and the stop names it as one that may go on. A gripper is never held, and a joint is held once for each goal, so an arm carrying something does not sink a stop at a time | `disconnect()`, which is upstream's torque-off, and any `enable(on=False)` |
| AlohaMini (`alohamini:*`) | `none`: the host's 1 s watchdog calls `stop_motion()`, which is the base and the lift. Since 2026-09-08 it also sends the arms to where they read, which holds nothing without torque, so `deadman_scope` says `base_and_lift_only` | all three velocity zeros **and** what stops the lift on that host: a lift velocity zero on an older one, and since 2026-09-11, when upstream began to refuse that, the height the lift was last measured at, said again until it is still. A stop that names neither leaves the lift travelling. Then the arms are held as on the XLeRobot, by readings the host gave after the stop began | anything that disables arm torque. As shipped the arms are already limp, which is why the arm verbs need Roboglot's own host wrapper and refuse without it |
| MOSS (`moss:*`) | `none` in the rover for what Roboglot starts. With Roboglot's bridge on the rover the manifest claims `deadman: true`, and `deadman_scope` says what it covers ([more](#moss)) | the bridge's `/stop` and the cockpit's soft stop at once, then steps that depend on whether it is `moss-litter` ([more](#moss)) | the cockpit's `/cmd/stack` and `tools/moss-fly.sh stop`, either of which ends the arm's run and with it the arm's torque, and any torque off of Roboglot's own |
| Industrial arm on ROS 2 (`rosarm:*`) | `estop`, with no deadman: the pendant's stop and the controller's own safety system, which are the integrator's and not Roboglot's. When Roboglot goes quiet the arm finishes the move it was given, at most 12 s long, and holds there, as read and not yet seen on an arm ([more](#an-industrial-arm-on-ros-2)) | cancels the running goal and waits up to 2 s for the controller to say it is cancelled, which every one of these controllers ends by holding where the arm is. With no goal running it sends nothing | anything that powers, enables, un-brakes or un-stops an arm, and no rest pose ([more](#an-industrial-arm-on-ros-2)) |
| A described body (`described:*`) | `none`, and nothing to claim: Roboglot drives no part of it, so nothing of Roboglot's moves it and nothing of Roboglot's stops it. Whatever stops the real robot is its own, and its file says what its maker publishes about that | answers that there is nothing to stop and sends nothing, because nothing here reaches a robot. The run or the session goes on until its pilot ends it | everything: no intent of any kind leaves Roboglot for a described body |
| ToddlerBot (`toddlerbot:*`) | `none` in the robot, and nothing upstream has a watchdog, timeout or e-stop at all. Roboglot's own daemon runs on it and after 500 ms of silence slews to the safe pose at upstream's own 0.3 rad/s, waist first, and **holds** | holds the last verified-good measured pose, since it cannot mean zero velocity on a body that takes poses | torque off, ever: here it means fall, and silence means hold forever |

### MOSS

The firmware's own 0.3 s command timeout and dimOS's 0.2 s velocity watchdog end a twist, and
nothing on the rover halts a goal or an exploration.

**What Roboglot's bridge covers,** as `deadman_scope` says:

* a twist, zeroed 0.3 s after its last request
* the arm cycle, the goal, the exploration or the litter mission a session started, three missed
  keepalives after that session goes quiet.

**What `stop` does after the bridge's `/stop` and the cockpit's soft stop:**

* **Off `moss-litter`** a zero on the pad's channel first, then the arm's cancel and two reads
  of its joints.
* **On `moss-litter`** the mission's own stop, the end of its pick script, the cancel and the
  zero, then the mission's stop confirmed.

### An industrial arm on ROS 2

**Nothing between Roboglot and the arm ends a goal on its client's silence.** rosbridge cancels
nothing for a client that has gone, the JointTrajectoryController's own timeout is off by
default, and MotoROS2 is read to watch only its own agent.

Roboglot's heartbeat cancels what it can reach when the socket drops, when the readings stop and
when the driver stops the arm itself
([ADR-0078](../adr/0078-an-industrial-arm-is-moved-one-confirmed-goal-at-a-time.md)).

**Never sent:** UR's dashboard, KUKA's `robot_manager`, MotoROS2's `start_traj_mode`, and a
service that clears an alarm or plays a program. And no rest pose: Roboglot parks none of these
arms, since a move nobody asked for at the end of a run is the hazard here.

### What a body can do

The verbs a body lacks are not gated, they do not exist. An arm cannot `move`, a base cannot
`say`, and `validate --robot` says so before a run starts.

What each body can carry, reach and survive is its **datasheet**
([reference/manifest-spec.md](../reference/manifest-spec.md)). Every number comes with how sure
Roboglot is of it and who says so, and a figure the maker never published is listed as not
published rather than guessed at. The pilot is shown it and told to judge the task against it
before anything moves, which is what `assess_task` is for. A `.glot` file can correct it for the
build in front of you ([ADR-0032](../adr/0032-datasheets-and-the-verdict.md)).

## What Roboglot does not protect against

**An LLM that is *allowed* to `walk` can walk into a wall, or down your stairs.** The allowlist
is your tool: a `.glot` for a new space should start small.

**The feasibility verdict can be wrong.** It is the LLM's own guess about the world, weighed
against numbers that carry confidence labels of their own, and neither is a measurement.

* **A wrong `feasible`** buys nothing past the gates below it: the allowlist, the budgets, the
  confirm gates and the body's own safety authority all still apply. That is why the verdict is
  a layer above them and not a replacement for any.
* **A wrong `infeasible`** costs one run.
* **A robot that reports a URDF that does not match the robot** is believed, and that assumption
  is recorded as one.

**A task can give the pilot a part to play** ([guides/play.md](../guides/play.md)). A part
unlocks nothing: a played run has exactly the verbs, limits, budgets and gates the same run has
without play. What changes is what the pilot chooses to do with them, so a played run moves
where a plain one might have stopped. Its rules about people, mimes and the record are prose
that no gate reads.

A played run's ending and any note it keeps go into the robot's memory like any other run's, so
`--no-memory` on `roboglot run` keeps a session of parts out of what the robot remembers.

**A robot's memory can persuade a later run.** That memory
([guides/memory.md](../guides/memory.md)) is text an LLM wrote, kept on disk, and handed to the
*next* LLM as part of its system prompt.

* **The executor never reads it,** so a note cannot widen an allowlist, lift a budget or open a
  confirm gate. None of the guarantees above depend on it being true.
* **The later run may be of a different task** on the same body. An LLM that concludes something
  wrong ("the sofa is safe to walk under") will keep telling itself so until somebody deletes
  the line. That is the whole point of the feature and also its whole risk.
* **The file is plain text you can read,** for that reason. `roboglot memory show` prints
  exactly what the pilot was told, `roboglot memory clear` forgets it, and `--no-memory` runs as
  if it were never there.

Report anything that lets an LLM bypass the executor: see [`SECURITY.md`](../../SECURITY.md).
