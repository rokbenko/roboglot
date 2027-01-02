# RoboLab-120 in Roboglot

[RoboLab-120](https://github.com/NVLabs/RoboLab) is NVIDIA's benchmark of 120 tasks that a simulated
arm does at a table, in Isaac Sim. `roboglot-robolab` makes that arm a Roboglot robot, `robolab`, so
that Claude Code can fly it by tool calls through Roboglot's MCP server, one move or a chain of them
in each, with no program and no learned policy in between. The package also holds the runner that
flies the benchmark's episodes.

> [!NOTE]
> Nothing here has run on RoboLab's simulator, and there is no score. What this page says of RoboLab
> was read in its source at `364f1b88`, version 0.3.3, and every speed and tolerance in the package
> waits for a first run there.

## What it is, and what it is not

- **A benchmark's robot, and none of the robots Roboglot publishes.** It is found by its entry
  point, as a third party's adapter is, wherever the package is installed, and `roboglot[robots]`
  leaves it out.
- **No simulator.** RoboLab is installed apart, in a Python of its own, and no command of
  `roboglot` starts it. Why this brings back none of the simulators Roboglot removed is in
  [ADR-0085](../../adr/0085-a-benchmarks-simulated-arm-joins-outside-the-catalogue.md).
- **Not CaaP.** [CaaP in Roboglot](../caap/README.md) runs a program somebody wrote, with no LLM in
  the loop. Here the LLM is the whole loop.

## The chain

One episode is one session of Claude Code, which has Roboglot's MCP tools and no others:

```text
Claude Code                          one session an episode
  | MCP over stdio                   four of Roboglot's ten robot_* tools
roboglot serve-mcp                   the executor: allow-list, budgets, brake, record
  | roboglot_robolab.transport       Python 3.12 or newer
  | TCP on the loopback
farend/server.py                     inside the simulator's process, Python 3.11
  |
RoboLab                              15 control steps a second, while a move plays
```

- **Time passes only while a move plays.** The simulator stands still while the LLM thinks, and the
  seconds a pilot has left are the simulator's.
- **What crosses the wire** is the instruction, the pictures with their depth, where each camera
  stands and what lens it has, the arm's own reading and the time left.
- **The simulator's ground truth and the task's name never cross it.** No verdict, score or progress
  is sent. RoboLab ends an episode the moment its success check passes, or when the time is up. The
  pilot is told then that it is over, and not why. The prompt does not say what ends an episode. It
  says that nobody tells the pilot whether the job counts as done, so that it has to judge that
  itself, from the pictures.
- **The wire has no password,** so both of its ends keep to one computer: the far end listens on the
  loopback and nowhere else, and Roboglot connects to nothing but that
  ([SECURITY.md](../../../SECURITY.md#robolabs-far-end)).

## What the pilot can do

The pilot calls the arm's verbs through the MCP server's `robot_run_verb`, or
[several in one call](../mcp.md#several-verbs-in-one-call) through `robot_run_verbs`, and `observe`
through `robot_observe`, which brings the pictures:

| Verb | What it does | Moves the arm |
|---|---|---|
| `observe` | a picture from every camera, or a sentence where nothing has moved since the last, and the simulated seconds left | no |
| `locate` | turns pixels of a camera into points in the robot's frame, from that camera's depth | no |
| `zoom` | sets a close-up that the next `observe` brings, that one alone | no |
| `report_state` | where the gripper's tip is and how it is turned, and what the gripper reads | no |
| `measure` | says how large the thing under one pixel is, where its middle is and which way it lies, from depth alone, what of it no camera sees, and how far off level its flat top or rim is. Looks from several sides add up until something is touched. It names up to three grips with room for the whole hand, each by a number that `take` goes by, good, fair or poor by how such grips have held. What lies on its side and would stand on an end gets one more for each end that may come up, by which `stand_up` stands it up, also where it is too wide for the hand and only that end is narrower. Something flat that leans gets them over its edges, with the hand along its slope. Else it says what stands in the way, or which call brings something closed and too wide up on its side. Narrow pieces side by side in one plane, with grooves between them, it takes for one thing | no |
| `room` | says where a thing goes on the surface under one pixel, or inside what that shows: what the hand holds, what was measured last, or a size. It numbers up to eight places, for `carry` and `set_down`, those first where the hand has room, and with the thing in the hand one over which `carry` gets it. It says what hangs over each, to which side that is open, and how far a hand must lean there, and where no known grip gets in it finds one. Without room it names what is missing. It ends in the calls that bring it there, or in a look at what no picture shows | no |
| `move_tool` | one move of the tip, in a straight line, to a pose the pilot chose. Where the pictures show something in the way of an empty hand it goes over that instead: straight up, level across, straight down. Where that is not free either, or the hand would stand in something at the end, it does not move: it says what stands there and gives a call that goes, if it finds one. The pilot can have it go there all the same | yes |
| `move_tool_path` | up to six such poses in turn, opening or closing the gripper on arrival. It goes as it was told, or not at all where the pictures show something in the way | yes |
| `gripper` | opens or closes it, and reads it once it has settled. If something still hangs on the open hand it says how heavy that is, with the call that may free the hand of it | yes |
| `wait` | lets the scene settle for a time the pilot gives | no, but time passes |
| `look_at` | puts the hand where the camera on it looks at a point, from the side, the height and the distance the pilot names, and says where the point falls in the next picture and which way up that is. It gets there as `move_tool` does | yes |
| `travel` | brings the empty hand to a pose by a way round everything the pictures have shown since something was last touched, and stops at the first touch. The hand keeps off all that by as much as the pilot says, and the arm behind it may come closer. Where the hand turns in a bend it can tell no touch of under 20 N, and says on which part of the way that was. It says which way it went, how near the hand came to what, and how much of the way no picture has shown. Where no way goes it does not move and says what is in the way. The task file of RoboLab's episodes leaves it out, since it has a path planner in it, and the leaderboard counts an entry with one as another kind of entry | yes |
| `feel` | goes straight towards a point and stops at the first touch, and says where that was and how hard | yes |
| `take` | goes to a grip that `measure` has numbered, over what the pictures show in between, or begins where the hand is. It goes straight in, closes, lifts a little, no higher than what hangs over it, and says how wide and heavy what it has is, and how far off level. Under what weighs over 0.65 kg the hand leans as it lifts, if the grip bears that. If not, that stays where it stood, in the closed hand, and the answer says what fits it. Where nothing hangs free after the lift it has failed. Then it says why, by the pictures, opens, draws back, and says where the thing is now | yes |
| `carry` | takes what the hand holds over a place that `room` has numbered, turned as it goes there and over all that the pictures show in between, or level in under something, and out again. Or straight up and then level to a point, turning if asked to. It stops at a touch, and says where that was, how hard, and which way it was pushed. Where the pictures show something on its way it does not set out, and says from which height on the hand goes over it. It ends with how far off level the thing hangs | yes |
| `set_down` | goes straight down until what the hand holds stands on something: quickly to 2 cm over its height there, then slowly. That height is given, or a numbered place has it, or the pictures show on what the thing will stand. It levels a hand that leans, opens, draws back, level where something hangs over it, and says whether something still hangs on the hand. What something stops over 5 cm above that height it does not let go. It says what the thing stands on, with the call that goes on from there | yes |
| `lay_down` | lays down something long that hangs from the hand with an end down: goes down until that end touches, then round it, the thing turning between the fingers, until it lies, draws it back over its place, lets go and draws back. What comes no lower and is still over 5 cm above the height that is given it does not let go: the answer says so, with the call that lets go of it there. Where the pictures show that place not to be level it says where, and does not move unless told to all the same | yes |
| `stand_up` | stands up what lies, by the number of a grip that `measure` has named for that: goes there, closes, goes round the lower edge of its other end, which stays where it is, turning with the thing until it is upright, then sets it down, lets go and draws back. Without a number it turns what already hangs in the hand upright, by a look at how that hangs, and sets it down under there. Either way it looks at the thing before it lets go, and holds on to what still leans by that. Where the wrist runs out on its way the hand turns aside too, and the answer says by how much | yes |
| `hop` | sets something over that is too heavy to carry, from where the hand is round it, in one quick, low hop: it closes, goes a few centimetres up, across and down until the thing stands, and opens round it. One hop goes 8 cm at the most, where the pilot names no other length. Asked for more it does not move, and gives the hops that lead there, ready to send in one `robot_run_verbs`. A hop after which the thing does not stand as it did has failed, so that a chain ends there | yes |
| `give` | holds what is in the hand out to somebody, still, until they take hold of it, and only then opens. It feels that by a push on the hand that was not there before and that stays. Where nobody takes it within the time the pilot names, the hand stays shut. The task file of RoboLab's episodes leaves it out, since nobody stands at that table | yes |
| `swing` | goes round a line in space, the hand turning with it or not, and presses towards the line as hard as the pilot says: to tip something up, lay it down, pour or open a lid | yes |
| `tip_over` | tips over what stands, or up on its side what lies, by a push at one side. The pilot names the lower edge of the other side, and which way it goes over if the hand is to come behind it by itself. It pushes until the thing slides, then goes round that edge with a share of that. Where the arm would have little hold to the side it folds its elbow out on its way there. Where the pictures show a wrong number, a thing too flat or no room to fall it does not move, unless told to all the same, and names the right call. Look what became of it | yes |
| `push` | goes straight on until it touches something and pushes it from there by a distance the pilot names, however heavy it is, and says how hard that was and what stands ahead of the thing. Where the pictures show that the thing would come over the end of the table by half, that the fingertips would pass over it, or that nothing stands on the way, it says so, and does not move unless told to all the same. It has failed where it felt no touch, and where nothing pushed back any more: there it ends | yes |
| `press` | goes straight and slowly until it touches something, presses on it with the newtons and for the seconds the pilot names, and draws back: for a button or a switch, or to find out whether something is firm. It says how hard it really pressed, by how much that gave way, and whether something pushed the hand to a side, as an edge does or a knob between its fingers | yes |
| `wipe` | with the hand shut and empty, goes along the fingers until they touch, and then along that surface to a place, pressing on it as hard as the pilot says and following it up and down, as to find its edge. It ends where the touch is lost or something stands in the way, and says where. What the hand holds slides up in it, so a thing to wipe with is laid down and pushed along | yes |
| `pull` | pulls or pushes what the hand holds and lets it lead: straight on, or round a hinge that nobody named, as far as the pilot says. If the pilot names no way it draws what is caught, or too heavy to lift, out along its own length, as the pictures show it, and something flat that is held over its edge up over what it leans in. It says what way that was, so that `swing` can come back on it, and where nothing came along it says that | yes |
| `twist` | closes on a knob, a tap or a cap and turns it by as many degrees as the pilot says, round the line on which the fingers point. Where the wrist runs out it lets go, turns back and grips again. It ends where it gets harder to turn, as at a stop, and says how far the hand turned. The task file of RoboLab's episodes leaves it out, since it grips again by a rule of its own | yes |
| `stop` | ends the move under way, and the arm stands still | no |

Each does one thing the pilot asked for, or refuses it and says why. A move that is refused is
answered with one that goes. None that has failed starts again by itself, and none corrects an aim
or picks a grasp. A move that is blocked ends there, and the arm holds where it stands. A path ends
there too, and at a waypoint where a grip closes on nothing or what the hand held is gone. One move
may go on a curve: back to the pose the arm started in, where no straight line leads there.

What has stopped a move the answer names by what the pictures show there. Where none shows the place
it says so, and gives a look at it.

Some follow a rule of ours beyond the call's own words, and the leaderboard's form is told of each.
The three that go furthest: `twist` may close the hand several times in one call. `take` lets what
weighs over 0.65 kg down again, and lifts it from there with the hand leaning or stays closed on it
there. And `carry` leans the hand under that, or does not set out. In both the pilot may say how far
the hand is to lean, and then that is what it does.

The four that take a thing and bring it somewhere have some rules more:

- **A lean.** `take` leans the hand over one finger as it lifts, so that nothing heavy slides out,
  to the side where the pictures show room. It does so if asked to, and by itself with more than
  0.65 kg where the grip bears that by the pictures: near where the thing balances, with enough of
  the pads on it. A leaning hand goes on leaning as it carries, and `carry` leans one by the same
  rule. With what is as heavy and gripped otherwise neither goes, unless a lean is named, 0 too,
  and the answer says what does.
- **What `take` meets.** Where a finger would stand in something by the pictures it does not go in,
  unless the pilot says so. Where something stops it 1 cm or more before its point it does not
  close, draws back by 1 cm, and says where that was and what the pictures show there. It is not for
  what is fixed, such as a handle.
- **What `take` weighs.** It weighs what it has taken on its way up. What is heavy it sets back at
  once, also where that shows only later on. Something light whose far end still stands on the
  ground comes free on the way straight up in most tries, and the answer gives that move.
- **What leans in something.** Something flat that sticks out of something open, and leans on its
  edge, is taken over its own edge. `take` lifts it only a little, since its low end still stands in
  there, and the answer gives the `pull` that draws it out: up along its slope and turning with it,
  so that it goes on leaning on the same point, and straight up at the end. From then on it is
  carried and set down aslant, as it hangs. It tips over there, so `room` finds it a place as long
  as it is.
- **What `set_down` lets go.** At a numbered place also what is too light to be felt, since the
  height was measured, and what has no room there, wherever something stops it. Nothing in a hand
  that something keeps from levelling. A hand that it finds empty it opens over the place all the
  same, and where the arm gets no farther back it draws back less.
- **How `hop` goes.** What hangs in the hand it lowers first, until it stands. Where the pictures
  show something on that low way it does not set out, unless the pilot says so. Over a wall there is
  often no room for the open hand to go down, so where the pilot says so it lets go up there. In the
  air it feels nothing.
- **What does not end a chain.** `take` opens a hand that is shut on nothing. It turns the hand half
  round, which is the same grip, where the arm gets there only so, and leaves out a lean on top of
  one. `carry` to a height under the hand's goes across first and then down. A lift outside 3 to 20
  cm, a `carry` faster than 0.5 m/s and a way down of over 40 cm are taken for the nearest that
  goes. The answer says each of these.

For what an answer says of the thing, `take` and `carry` look by themselves at the end. That takes
none of the episode's time, and the pilot is not shown those pictures.

### The movements

`feel` is the first of a library of small general movements, `roboglot_robolab/movements/`. The
verbs above it in the table take the tip to a place. A movement is a small policy: it runs its own
loop at the control rate, fifteen times a second, and goes by what it feels. The joints are springs,
so how far each is from where it is due by now says how hard something pushes on the hand.

There is a ring about the base, a few centimetres wide, in which RoboLab's arm is weak to the side:
told to stop there, it runs on, for 10 cm and more. `sideways.py` has the reason and the law, from
public recordings of that arm. By it the transport sends joints 1 and 3 farther ahead there, and the
arm keeps to its line.

That is known of RoboLab's own arm from the first step on. Another engine's arm has to run on there
first, and one with hold is sent what it was. No push from the side is felt in the ring, and an
answer says so.

In the middle of it nothing stops a hand that comes from the side. So a move that would come to rest
there from the side comes to rest up to 14 mm beside that, nearer to the base or farther out, where
the arm has hold, and the answer to `move_tool` says by how much. On our practice engine 23 of 90
such moves came to rest before, and all 90 since. A move straight up, down, in or out ends right
where it was told.

A job is then a chain of movements that the LLM puts together, and no program is written for a job.
What is asked of each of them:

- **The LLM decides and the movement carries out.** Where, which way, how far and how hard come from
  the call, or are a default that stands in the call as the LLM reads it. A movement picks no target
  and never starts again by itself. It changes a number it was given only where that one does not go
  and the nearest does, and its answer says so. It may go slower than it was asked to. It may stop
  early, and then says where and why.
- **It is general.** Nothing in it is about one job, one thing or one scene.
- **It chains.** It starts from wherever the arm is, ends at rest, and its answer has what the next
  call needs. Where one certain call can go next, the answer gives it ready to send. In our practice
  flights the small LLM sent such a one in 28 of 30 cases, and another movement that an answer only
  named in 2 of 64.
- **It has earned its place.** It does what the plain verbs cannot, or beats the best chain of them
  by count, over the same scenes.

[ADR-0086](../../adr/0086-system-0-grows-as-small-movements-that-the-llm-chains.md) has the reasons.

To write one, start from a copy of `feel.py`, the shortest. In `robolab/src/roboglot_robolab/`:

| Step | Where | What it is |
|---|---|---|
| 1. The file | `movements/NAME.py` | `Params`, the numbers that the LLM gives, each with its bounds, and with a default where it can be left out |
| 2. The card | `CARD`, in that file | All that the LLM is told of it, in 450 characters: what it does, what each number means, what ends it, and what its answer does not prove |
| 3. The loop | `async def run(body, p)`, in that file, and `NAME = movement(run)` below it | `body` is the arm (`Body`, in `movements/body.py`). Its `line` goes straight to a point and asks `until` after every step whether to end there, by what `body.felt` or `body.against` says of a push, and `seek` goes until something is touched. `run` returns what it has done as a sentence, or raises `Short` with why it ended early, which makes it a step that failed |
| 4. The line | `MOVEMENTS` in `movements/__init__.py` | It is a verb with that, and its card is in the prompt. The LLM may use it once `allow` in `tasks/tabletop.glot` has its name, too |
| 5. The tests | `tests/test_robolab_movements.py` | A part of its own: something in the way, nothing in the way, a hand that holds something, one that loses it, and a place out of reach. The tests that are there ask for the rest: a row in the table above and in [the log](protocol.md#the-log), a card that says what ends it, and no word of the benchmark's |

Nothing in the prompt, the verbs or the task file was written for one of RoboLab's tasks. But counts
over what other entries published of the same 120 tasks have shaped the prompt's advice on gripping
and some defaults of the verbs ([What cannot be claimed](protocol.md#what-cannot-be-claimed)).

### What each has earned

Counted in our own programs and in recordings that others published of RoboLab's own arm, never in
RoboLab's simulator. "Without it" is the best chain of plain moves that we could write for the same
scenes, or of other movements where they are named. [The log](protocol.md#the-log) has each count,
with what was tried and left out.

| Movement | With it | Without it |
|---|---|---|
| `room` | a free place named at 125 of 133 pixels that had one, 2 of 304 places wrong | 69 of 133, 15 of 87 wrong |
| `take`, `carry` and `set_down`, leaning | 16 of 20 things of 0.6 to 1.2 kg stood at their place, 15 where the lean was named only once `take` had weighed them | 7 of 20 by the same three, the hand leaning on the way alone |
| `hop`, which still made all the hops of a way in one call then | begun from 24 places where a pilot's grip on something of 0.5 to 1.5 kg had failed, 18 stood within 10 cm of a place 25 cm on. Of 60 made things 41 stood within 4 cm of theirs. Up onto something 15 cm high in one hop 6 of 10 real things that are flat, and none of 16 that are tall or round. Over a wall of 19 cm, from 7 cm beside it, a box of 1 kg got into its bin in 22 of 24, standing or on its side | 1 of 26, and 28 of 60, by `take`, `carry` and `set_down`, the hand leaning. Over that wall 0 of 12 standing, and 11 of 12 on its side, held where it balances |
| `take`, `carry` and `hop`, each called as the answer before it had named it | 10 of 20 things of 0.6 to 1.1 kg stood within 4 cm of a place 30 to 60 cm on, and 17 within 10 cm | 3 of 20 by `take` and `carry` with lean 0 and `set_down`, as pilots did in our practice flights |
| `tip_over`, then `take` leaning, `carry` and `set_down` | a box of 1 kg that stands 18 cm high among other things, brought over the 19 cm wall of its bin in 8 of 12 tries by a script that was told which way is free. By one that was told nothing and began each time with the same way 7 of 12, and 4 of 12 with nothing asked of the looks. With four other boxes, in 12 places where mostly no way was free, 3 of 12 either way | 1 of 12 by `hop`. 6 of 12 with `feel` and `swing` for the push, which have to be told the line, which way round it and how far |
| `carry`, leaning | 3 of 15 things of 0.6 to 1.5 kg lost on the way, for one number | 11 of 15 with the hand straight down, 3 with three angles that the pilot reckons |
| `lay_down` | 8 of 9 long things that hung with an end down laid, 5 of them within 4 cm of their place and 3 at 4 to 9 cm | 2 of 9 within 5 cm, by `set_down`, in a practice engine whose fingers held things better |
| `stand_up` | 19 of 19 things that lay, held near one end by a script that knew where. By the calls that `measure` and its own answers name 34 of 42, half of them within 7.4 s. Of what is too wide for the hand, by its narrower end, 34 of 36 | 7 of 12 by `take`, `carry` and `set_down`, 8 of 14 by a push with `swing`. Against the second count 45 of 70, by `take` and then `stand_up` |
| `pull` | 21 of 24 drawers and doors opened, no hinge named | 17 of 24, with the hinge named to 3 cm |
| `press` | the push held for its second on 10 of 10 tables | 2 of 10 |
| `wipe` | in touch all of the way on 9 of 10 tables, near its push on 80% of it | 6 of 10, 36% |
| `twist` | 25 of 30 caps, knobs and taps, one call each, and it names the stop | 23 of 30, up to 17 calls, no stop named |
| `give` | let go in 63 of 63 scenes as somebody took it, in none of 147 with nobody there | 42 of 42, and 21 of 147 |
| `travel` | there in 53 of 60 tries and nothing touched in any, in one call and with no heights to read off | 57 of 60 by a path back, up, across and down that was told the true heights, 10 by a straight move |

`feel`, `take`, `set_down`, `push` and `swing` do what no plain move does: that goes on until the arm
gets no further, and does not say how hard it pushed. `measure` names the right grip first at 308
of 424 pixels in the practice scenes.

A script without an LLM put them together too, from one pixel on a thing and one on its place. The
movements brought 48 of 77 things of the practice scenes there, in 6 calls each, and 53 a day later
by one rule that does what their answers say. `measure` with plain moves brought 50, in 11 calls
each, and plain moves without it 11. So there the gain is in `measure`, and the others save calls.
The hop was not among them yet, and a script goes by little of what an answer says.

## What runs where

| Part | Where | What it needs |
|---|---|---|
| RoboLab, with `bridge/robolab/` and `farend/` in its process | an environment of RoboLab's own: Python 3.11, Isaac Sim 5.0 and Isaac Lab 2.2.0 | Linux and an NVIDIA RTX card. RoboLab recommends 48 GB of its memory or more |
| `roboglot serve-mcp` and the runner | Roboglot's environment, on the same computer | Python 3.12 or newer and `roboglot[robolab]` |
| The pilot | Claude Code, on the same computer. For [an open LLM](#an-open-llm-as-the-pilot) a loop of the runner's own | signed in. For an open LLM a key of Nebius Token Factory |
| `robolab:mock` | Roboglot's environment alone, on Linux, macOS or Windows | no card and no simulator |

## Try it with no simulator

`robolab:mock` is the same verbs, the same wire and the same far end, over a small tabletop of the
package's own that it starts as a child process. It shows that the connection and the verbs work,
on any computer.

> [!IMPORTANT]
> The mock's tasks are its own and none of them is RoboLab's, and it has no physics engine. No
> score on it means anything for RoboLab-120.

`uv sync` in a checkout installs the package beside the others, and `uv run --no-sync` runs a
command of that checkout. `list-verbs` prints each verb as the pilot reads it, and
`list-adapters` ends with the arm's row:

```bash
uv run --no-sync roboglot list-verbs --robot robolab:mock
uv run --no-sync roboglot list-adapters
```

```text
│ robolab    │ mock · sim                │ ✅ rehearsed: mock        │ roboglot[robolab]          │
│            │                           │ 🧪 bound: sim (RoboLab's  │ installed                  │
│            │                           │ simulator, which it has   │                            │
│            │                           │ never run on)             │                            │
```

To fly it from Claude Code, add the server and ask for something the pictures can answer:

```bash
claude mcp add robolab -- uv run --no-sync roboglot serve-mcp --robot robolab:mock
```

*"Look at the table, tell me what is on it, then move the gripper above the nearest thing."*

[Pilot your robots from Claude](../mcp.md) has the rest of the server: its ten tools, the verdict
it waits for before anything moves, and what a session leaves behind.

### What a session looks like

The server an episode has is stricter. It is held to the package's one task file, `tabletop.glot`,
which gives the verbs and the budgets and names no task. It keeps no memory of any other episode,
and none of its answers carries a log of what happened:

```bash
uv run --no-sync roboglot serve-mcp --robot robolab:mock \
  --glotfile robolab/src/roboglot_robolab/tasks/tabletop.glot --lock-glotfile \
  --yes --no-memory --no-log
```

Its tools are those of every Roboglot server: `robot_list`, `robot_list_verbs`,
`robot_assess_task`, `robot_run_verb`, `robot_run_verbs`, `robot_observe`, `robot_say`,
`robot_load_glotfile`, `robot_recall` and `robot_remember`. The runner gives its pilot the four
that it flies by, `robot_assess_task`, `robot_observe`, `robot_run_verb` and `robot_run_verbs`, since
the others repeat the prompt or have no use there. These are six calls and the words each was
answered with. A picture from every camera comes with the first:

```text
robot_observe()
droid-01 cameras over_shoulder_left_camera, wrist_cam (over_shoulder_left_camera is the primary, the
detections are its): Tool point (0.360, 0.000, 0.342), pitch 90, yaw 0, gripper open at 85 mm, 60.0
of 60 s left. over_shoulder_left_camera: tool point at [834, 279], +x runs up-left, +y down-left.
wrist_cam: tool point at [799, 519], +x runs down, +y right.

robot_assess_task(verdict="feasible", reason="one arm, and a table within its reach")
feasible: one arm, and a table within its reach

robot_run_verb(verb="locate", params={"camera": "wrist_cam", "points": [[640, 360]]})
[640, 360]: (0.436, -0.034, 0.006), depth 0.48. 60.0 of 60 s left.

robot_run_verb(verb="move_tool", params={"z": 0.3})
Reached, took 0.3 s. Tool point (0.360, 0.000, 0.304), pitch 90, yaw 0, gripper open at 85 mm, 59.7
of 60 s left.

robot_run_verb(verb="gripper", params={"action": "close"})
Closed to 2 mm, on nothing, took 0.9 s, or on something thinner than the reading can tell. Tool
point (0.360, 0.000, 0.286), pitch 90, yaw 0, gripper closed at 2 mm, 58.8 of 60 s left.

robot_run_verb(verb="move_tool", params={"x": 0.8})
Not moved. The point is 0.03 m past the arm's reach. It goes with pitch 75, or with x 0.75. Tool
point (0.360, 0.000, 0.286), pitch 90, yaw 0, gripper closed at 2 mm, 58.8 of 60 s left.
```

Looking cost none of the episode's seconds, and each move cost what it took. The last point is 3 cm
past the arm's reach, so nothing moved, and the answer names two ways to ask for a move that goes.

## Fly RoboLab itself

[bridge/robolab/README.md](../../../bridge/robolab/README.md) says what a machine needs, and takes a
rented one from its first login to an episode of RoboLab. Nobody has run it on such a machine yet.

`bridge/robolab/run.py` is RoboLab's own evaluation with the far end in its process. The Python of
RoboLab's environment runs it, from a checkout of this repository on that computer:

```bash
PYTHON-OF-ROBOLAB bridge/robolab/run.py --task TASK --num-runs 1 --output-dir out \
  --init-pose-noise 0.1 --port 8795
```

`--init-pose-noise` is RoboLab's own flag, and here it means practice: it moves what stands on the
table, because [no LLM sees a scored layout before the scored run](protocol.md). The far end listens
once the simulator is up, and whoever connects waits there for the episode to begin. With
`--dry-run-config` the program prints what it would run, RoboLab's commit included, and starts
nothing. The top of its file lists everything that differs from a default run of RoboLab.

The arm is sent joint angles, `--action-space joint`, which is RoboLab's own default for it.
Roboglot's inverse kinematics finds them for the pose the pilot asked for. `abs_ik` sends the pose
instead, and the simulator's solver finds the joints. `joint` is the default here, in the runner
and in the mock's world, and
[ADR-0085](../../adr/0085-a-benchmarks-simulated-arm-joins-outside-the-catalogue.md) says why.

The pilot sees through the two cameras RoboLab has by default, the left one over the shoulder and
the wrist's. `--views wrist,left,right` adds RoboLab's right one. The simulator renders every
camera at each control step, so a third one costs time, and whether it is worth that waits for a
first run there.

`robolab:sim` connects to that far end. `--address` names its port, and `127.0.0.1:8795` is taken
where none is given. `127.0.0.1:8795/3` is that far end's third episode and no other, which is how
the runner below gives each session its own. Where nothing has moved yet in an episode, the arm is
held still for half a second first, since things still fall into their place then. For a RoboLab on
another computer, open a tunnel first and leave it open:

```bash
ssh -L 8795:127.0.0.1:8795 THAT-MACHINE
```

Then, in another terminal, the server for Claude Code:

```bash
uv run --no-sync roboglot serve-mcp --robot robolab:sim --address 127.0.0.1:8795
```

**Measure before anything flies.** Every speed, delay and distance in the package was taken from
reading. This program holds them against the simulator that is running. There is no LLM in it: it
moves the arm through one episode by itself, along a seeded path above the table, and prints what
it measured beside what was expected:

```bash
uv run --no-sync python -m roboglot_robolab.gate0 --address 127.0.0.1:8795 --out gate0
```

Its last line is one word: `GOOD`, or `LOOK` under what was not as expected. With no `--address` it
measures the mock, which shows that the program works and says nothing about RoboLab. There the word
is `LOOK`, by one line: the mock's arm has its hold to the side where RoboLab's is weak. With
`--engine` it starts the simulator itself and ends it, which is the first thing to do on a new
machine: [the bridge's page](../../../bridge/robolab/README.md#gate-0-what-to-measure-first) has
that line.

### The runner

The benchmark itself is flown by `roboglot-robolab`, the package's own command, on the computer
RoboLab is on. An experiment is a folder. Everything the runner knows of it is in there, so a run
that was stopped goes on from there.

| Command | What it does |
|---|---|
| `roboglot-robolab run` | flies the episodes that are left. Each is one session of Claude Code, with the robot's tools and no others, and all that it said is kept |
| `roboglot-robolab status` | says at any time, in its first line, whether all is well, how much is done, when the rest will be and what to do if it is not. Below that: what is running and left, and how many episodes succeeded |
| `roboglot-robolab timing` | works out the two times the leaderboard's form asks for: how long the LLM takes to answer, and how long the arm waits for it |
| `roboglot-robolab compare` | holds two rounds of the same tasks against each other, episode by episode. It says what was not the same between them, which of them won what, and what each episode took. A difference is called real only where the number of tasks carries it |
| `roboglot-robolab join` | makes one run of the parts that `run --part` flew on several computers. It takes only folders that were begun as parts of the same run and are flown to their end. Where two differ in what the experiment froze, or an episode is missing, it says so and writes nothing. The parts stay as they are |
| `roboglot-robolab pack` | holds the rows RoboLab wrote against the runner's own ledger, and writes the folder that is submitted, or says why there is none. `form.md` in it answers the leaderboard's form, and marks what only a person can say. Practice can be packed too, to look at, and what is written then is marked `PRACTICE, not for the form`. What was flown in the small world needs `--rehearsal` besides |
| `roboglot-robolab probe` | starts one session that calls nothing, and shows what it opens with |

This rehearses one episode in the mock's small world, which `--engine world` puts in RoboLab's
place. That world's tasks are small ones of our own, and a score on them says nothing about
RoboLab-120. With `--dry-run` the command shows the settings and the session's whole command, and
starts nothing. Without it, one session of Claude Code flies on your own sign-in:

```bash
uv run --no-sync roboglot-robolab run rehearsal --llm claude-opus-5-6 --effort high \
  --engine world --tasks one-in-the-tray --episodes 1 --init-pose-noise 0.1 --practice \
  --own-sign-in --max-sessions 1 --dry-run
```

Practice on RoboLab flies 40 of its tasks, which a seed drew before the first flight, on layouts
that are not scored. [Practice and the scored run, kept apart](protocol.md) has the draw and the
rules. This is one episode of each:

```bash
uv run --no-sync roboglot-robolab run practice --llm claude-opus-5-6 --effort high \
  --engine "PYTHON-OF-ROBOLAB bridge/robolab/run.py" --robolab CHECKOUT-OF-ROBOLAB \
  --tasks-file tasks.txt --task-shuffle-seed 20261222 --task-draw 40 --episodes 1 \
  --init-pose-noise 0.1 --practice --air ../air --max-sessions 40
```

Where all 120 tasks are flown, `status` tells the success of that page's three groups apart if it is
asked to, and `pack` does without being asked:

```bash
uv run --no-sync roboglot-robolab status scored --groups 20261222:40,24,56
```

- **`--engine` names the program above,** RoboLab's Python and `bridge/robolab/run.py`, as one
  quoted command. The runner starts it, once for each task, and again where it died. The page linked
  above has the whole line for a machine that its script set up.
- **`--tasks` and `--tasks-file` take RoboLab's own names** for its tasks. `tasks.txt` above holds
  what that program prints with `--list-tasks`: all 120, one a line. That starts nothing.
- **What could make two episodes differ is frozen** by the first `run` in a folder: the LLM by its
  full name, its effort, the prompt, the task file, the tasks, the layouts, how the arm is
  commanded, the code that flies and the version of every package under it. A later `run` takes
  them from the folder, and is refused where it disagrees.
- **No episode is flown twice.** Once its session could act it counts, however that session ends,
  and only one that never could is begun again. A session that an outage or a crash of Claude Code
  breaks off is resumed where it was, in the same episode.
- **A pilot that stops has stopped.** Nobody tells it that the episode still runs, since that would
  tell it that RoboLab's success check has not passed. The arm stands still until the time is up.
  For practice, `--send-on` tells the same session one thing, the same for every task: "The episode
  is still running, N s are left. Look and go on until a tool says that it is over." After three
  times in a row without a move or a wait it ends. In our practice flights 3 of the 97 that were
  sent on won.
- **Practice and score are told apart.** `--init-pose-noise` moves the layouts, for practice, and
  `--default-layouts` are the ones that are scored. The first `run` in a folder is refused where it
  is given neither. It is refused too where its settings could be no entry for the leaderboard, such
  as fewer tasks than 120, and says why. `--practice` lets it through, and practice it then stays.
- **The pilot reads the path of its session's folder,** because Claude Code names the file beside
  each picture. Those folders are made inside the experiment's, whose name is then in the path.
  `--air` makes them in another place: give it one whose name tells the LLM nothing. A later `run`
  takes it from the folder.
- **Every start says how many sessions it may begin,** with `--max-sessions`, so nobody starts a
  thousand by mistake. Ctrl-C finishes what is in the air and begins nothing more. On Linux a run
  flies on where its terminal goes away, as when the connection to the machine is lost.
- **A run may be flown on two computers at once.** `run` with `--part 1/2` flies every second
  one of the tasks, and with `--part 2/2` the others, each in a folder of its own. Which tasks
  go where is frozen before the first episode, so it cannot be chosen by a result. Whether the
  run can be an entry is asked of all of its tasks. With both folders on one computer, `join`
  makes one run of them. A part whose computer died goes on from the last copy of its folder.
- **An episode that a fault cost is counted, and the fault is named.** It counts as its row says,
  and the folder's `ledger.jsonl` has the fault: `engine_died` is a simulator that died, and
  `no_picture` one that had no picture to give any more.
- **A fault that repeats stops the task, or the run.** `--slots` runs engines side by side, one by
  default. Where one slot loses two in a row of one task, that task is set aside and the slot flies
  the next. Where they are of two tasks, or where three in a row are lost over all slots, the run
  stops. Either way it ends with exit code 4. `roboglot-robolab --help` says what each code means.
- **A usage limit stops it too.** No session begins once nine tenths of one of the account's limits
  are used, or once the account pays beyond its plan. `--stop-at-utilization` takes another share,
  and with `--when-limited wait` the run waits for the reset and goes on. An episode that meets a
  limit in the air waits for the reset either way, up to six hours, while the simulator stands
  still.
- **Who pays is said too.** A session signs in with the token in `CLAUDE_CODE_OAUTH_TOKEN`, or with
  the key in `ANTHROPIC_API_KEY` under `--billing api`. `--own-sign-in` takes the sign-in that
  Claude Code has on this computer, for trying things out. With `--billing nebius` the key is in
  `NEBIUS_API_KEY`, and [an open LLM flies](#an-open-llm-as-the-pilot).
- **RoboLab judges each episode,** in its own process, and the runner reads the verdict from the row
  RoboLab writes. None is sent to the pilot, which sees only [that an episode is over](#the-chain).

### An open LLM as the pilot

An open LLM can fly in Claude's place, hosted by Nebius Token Factory. `--llm` picks it. The verbs,
the robot and the runner are the same for each, and so is the prompt, but for a paragraph on pixels
that Nemotron is told. All that differs from one to the next is written down in one place,
`evalrun/llms.py`, for two of them so far:

| `--llm` | What it is | It points in | Pictures in one request | A million tokens |
|---|---|---|---|---|
| `nvidia/Nemotron-3.5-Super-VL` | Nemotron 3.5 Super VL, by NVIDIA | thousandths | 8 at most | $0.30 read, $0.06 read from the cache and $0.90 written |
| `moonshotai/Kimi-K3.1-Pro` | Kimi K3.1 Pro, by Moonshot AI | pixels | 96 at most, at JPEG quality 60 | $2.00 read, $0.20 read from the cache and $10.00 written |

The first practice flights of both were made on 29 December 2026, over small engines of our own and
none in RoboLab. All before them had Claude as their pilot.

It signs in with a key, which is made on the page for API keys of
[Nebius's console](https://tokenfactory.nebius.com). It goes into this shell's environment as
`NEBIUS_API_KEY` and never on a command line. In bash the first line takes it unseen. The second
tries it, with one session that calls nothing:

```bash
read -rs NEBIUS_API_KEY && export NEBIUS_API_KEY
uv run --no-sync roboglot-robolab probe --billing nebius --llm moonshotai/Kimi-K3.1-Pro \
  --effort high
```

`run` takes the same three flags. This is the rehearsal from above, and Kimi flies it once
`--dry-run` is left out:

```bash
uv run --no-sync roboglot-robolab run kimi --billing nebius \
  --llm moonshotai/Kimi-K3.1-Pro --effort high --engine world --tasks one-in-the-tray \
  --episodes 1 --init-pose-noise 0.1 --practice --max-sessions 1 --dry-run
```

- **Claude Code has no part in it.** A loop of the runner's own asks the LLM, by OpenAI's Chat
  Completions API. The pilot has the same prompt and the same four tools, and what it says is kept
  in the same way. `--claude` and `--own-sign-in` are refused, and `--api` names another address.
- **Each LLM counts a pixel in its own way,** and one that is asked in another's goes beside
  everything without a single error. Kimi points in pixels, 7 off in the middle. Nemotron, asked for
  pixels, was 201 off, since it means thousandths of the picture's width and height. So its prompt
  says that every pixel is in thousandths, and the loop turns them into pixels for the robot, and
  back in what the robot says. Asked so, it was 10 off.
- **Any other LLM of the service that sees pictures can fly.** `run` refuses it until `--points-in`
  says `pixels` or `thousandths`, and `probe` finds out which. It shows the LLM a picture with four
  marks and asks three times where they are. Whoever gives no answer, or one that is more than 40
  pixels off, does not pass. An LLM that sees no picture in a tool's answer may see it with
  `--pictures-in message`. `--temperature` and `--top-p` take what its maker recommends,
  `--pictures` how many one request may hold, and `--picture-quality` makes them smaller JPEGs.
- **It is paid by the token, and no subscription's limit stops it.** The prices are those of
  Nebius's list, read on 28 and 29 December 2026. The account needs a bank card, which is charged
  automatically once the credits are used up. No flag stops a run at a sum of money.
- **A pilot that goes round in circles costs the most,** since each answer is asked for with the
  whole conversation before it. What bounds that is `--max-sessions`, and that no session gets more
  than 300 answers. One practice flight of Nemotron's had them all and cost $8.45, where its others
  cost $0.03 to $1.24. The longest of 91 that Opus 5.6 flew in our practice had 83.
- **Nebius has limits of its own, by the minute.** The account's stand in the console, and the
  example on Nebius's page begins at 60 requests and 400,000 tokens. A session that meets one waits
  and goes on, so more than one or two `--slots` may bring nothing.
- **Nebius may be busy too.** It then turns requests down with HTTP 529, "System is overloaded",
  and the sooner, the more bytes of pictures they have that are not in its cache. On the afternoon
  of 29 December 2026, by day in America, two of Kimi's practice flights had no answer to their
  first look for 45 minutes.
- **So Kimi's pictures are saved again** at JPEG quality 60, which is a quarter of their bytes, and
  as wide and as high as they were. In 6 rounds of tries the two of a look came through every time
  so, and never as they had been.
- **What is turned down even so is asked again,** every minute after the first few tries, for as
  long as `--max-wait-hours` allows. The simulator stands still meanwhile, and the session stays as
  it is. After two minutes `status` says that it waits, and for what.
- **After five refusals every other try has the pictures of the last look alone,** since a long
  flight may have too many that are not in the cache. Where that look was a close-up alone, the last
  one at the whole goes along. Once Nebius takes such a request the pilot flies on without the older
  ones, and `form.md` says in how many sessions that happened.
- **A key, an account or an LLM that Nebius no longer knows is waited for in the same way,** if it
  has answered in this run before. `status` then says that something is wrong. Put money on the
  account, for instance, and every flight in the air goes on where it was. Before the first answer
  such a refusal stops the run at once, and costs no episode.
- **A request that hangs is given up:** after 20 seconds where it does not get through to Nebius, and
  after four minutes without an answer. It is sent again at once.

## What is built, and what has not been run

| Part | State |
|---|---|
| The wire, the far end and the arm's verbs | built, and tested against the package's own tabletop |
| The runner, `roboglot-robolab` | built, and tested with a scripted stand-in for Claude Code, over the same tabletop too. Real sessions have flown through it there, the first on 22 December 2026, and none in RoboLab |
| [An open LLM as the pilot](#an-open-llm-as-the-pilot), through the runner's own loop | built, for Nemotron 3.5 Super VL and Kimi K3.1 Pro by name. Their first practice flights were made on 29 December 2026, and none in RoboLab |
| The far end on the simulator's Python | its tests run on Python 3.11 with numpy alone, in CI |
| RoboLab's side, `bridge/robolab/run.py` and its client | written against RoboLab's source, tested against stand-ins for it, and never run inside RoboLab |
| `bridge/robolab/setup_box.sh`, which sets a rented machine up for it | written. The parts that need no card have run on GitHub's Ubuntu 22.04 and 24.04, and none of it on a machine with an NVIDIA card |
| The program that measures the simulator, `python -m roboglot_robolab.gate0` | built, tested against the same tabletop, and never run on the simulator |
| How close the arm comes to a pose, in either of RoboLab's two action spaces | not measured |
| Whether a point `locate` gives is where the simulator has it | not measured |
| Speeds, tolerances and settling times | taken from reading, not measured |
| An episode of RoboLab-120, or a score | none |
