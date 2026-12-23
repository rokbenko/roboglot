# Practice and the scored run, kept apart

A pilot that was tuned on the tasks it is scored on has a better score than it deserves. This page
says what is practised on, what is not, and what is told either way. It was written on 22 December
2026, before the first practice flight on RoboLab's simulator, and the history of this file shows
what changed in it since.

## What cannot be claimed

- **The practice tasks are among the 120 that are scored.** RoboLab has no second set of tasks to
  practise on.
- **The authors have read the public files of all 120 tasks,** for the test that keeps their words
  out of the prompt and the tools
  ([`tests/test_robolab_task_words.py`](../../../tests/test_robolab_task_words.py)). So a task that
  is "held out" below is one that no pilot of ours has flown, and not one that nobody has seen.
- **The authors have read what other entries published,** the records of their episodes over the
  whole benchmark among it, for how the simulated hand behaves when it closes, holds and lets go,
  and for what made their pilots fail. So counts over the same 120 tasks have shaped the prompt's
  advice on gripping and some of the tools' defaults. Only what holds for any object was taken from
  there, and the log below names each change that came of it.

## Three groups, drawn by a seed

The runner puts the names that `bridge/robolab/run.py --list-tasks` prints, at RoboLab `364f1b88`, in
an order that the seed 20261222 alone decides, and takes them from the front:

| Group | Tasks | Flags | What it is for | SHA-256 of its names, one a line |
|---|---|---|---|---|
| Practice | 40 | `--task-shuffle-seed 20261222 --task-draw 40` | finding out what goes wrong and curing it | `310f4bbdf6e392661507cf7bd8598f685d07971f8101660275ea9e958a8d4035` |
| Check | 24 | `--task-shuffle-seed 20261222 --task-draw 24 --task-draw-skip 40` | one look at the finished system, to decide whether to fly the scored run at all | `8bc847464f9daa4a1ae35a90da04d4cb5ef796e5e18b9373510f21c3349dd116` |
| Rest | 56 | `--task-shuffle-seed 20261222 --task-draw 56 --task-draw-skip 64` | nothing before the scored run | `958fecfb61c261a912900389bbaced49522141e0153105f3fba49f6c8786633d` |

## Before there was a machine

RoboLab's simulator needs a GPU that was not there at first. Until it was, the practice tasks were
flown in a program of our own: RoboLab's scenes, things and success checks at the commit above, with
MuJoCo on the CPU for the physics and the pictures. The rules below hold there as well: the 40
practice tasks and no other, moved layouts only, and a row in the log for every change that came of
it. How a pilot did there is not a result on RoboLab, and is given as none.

## The rules

1. **Practice and the check fly moved layouts only,** with RoboLab's own `--init-pose-noise 0.1`: up
   to 10 cm along the table, and by RoboLab's default for that size up to 60 degrees round. RoboLab
   leaves some objects where they were even so, so a practice layout can look much like the scored
   one.
2. **No LLM sees a layout that is scored before the scored run.** The program that measures the arm
   and the script that measures the simulator's speed have no LLM in them.
3. **Every change after the first practice flight gets a row in the log below:** what went wrong, in
   terms of the arm, the hand or the pictures, and what was changed. A change that would only help
   with one task, one object or one scene is not made.
4. **The check comes after the last change.** If anything is changed after it, its 24 tasks count as
   practice from then on, and the report says so.
5. **There is one scored run, declared here before it starts,** with the tag, the LLM, the effort
   and the way of paying. It flies all 120 tasks, ten episodes each, on the default layouts with the
   default instructions. No episode is dropped and none is flown twice. If it is broken off, that is
   told, with the episodes it had.
6. **Success is given for all 120 tasks and for the three groups apart,** so that everybody can see
   what practice was worth.

## The log

| Date | What went wrong | What was changed | Commit |
|---|---|---|---|
| 22 December 2026 | Read in others' episodes: with RoboLab's own hand, a third of the closes that looked finished were shut on nothing once the arm had moved | The gripper's answer says where the fingers stopped and not why, and that a short lift tells. It waits for four still readings and not for two | `693851dc` |
| 22 December 2026 | Read in others' episodes: grips held in 94% of the closes that were deep, centred and square across a side that fits, and in 58% of the others | The prompt gives numbers for how wide, how centred and how deep to grip. The height over a table is from some 250 closes in a small world of our own on MuJoCo | `693851dc` |
| 22 December 2026 | Read in others' episodes: a grip tried again a centimetre or two from where it missed held in one case of four | The prompt says to find the cause first, and to change a grip that failed by centimetres | `693851dc` |
| 22 December 2026 | Read in others' episodes: grips that had held were lost in 12 of 357 moves at 0.2 to 0.3 m/s and in 7 of 59 at 0.3 to 0.4 | A move that is given no speed goes at 0.3 m/s with something in the hand, and at 0.5 without | `942f708a` |
| 22 December 2026 | Read in others' episodes: a hand that looked closed on something was empty once the arm had moved, and the rest of the plan was flown with it | A path of several waypoints ends at the first one where what the hand held is gone, and says so | `942f708a` |
| 22 December 2026 | Read in others' episodes: in 29 of 181 failures the pilot had stopped by itself, half of them before 36% of the time was used | A session whose LLM ends its turn while the episode still runs is told so, in one message that is the same for every task, and goes on | `daeca686` |
| 22 December 2026 | In our own program, on a flight by hand-written calls: a thing with straight sides, gripped 2.8 cm below its top, was wedged between the links behind the pads. Read in others' episodes then: grips 1 to 3 cm below the top held in 327 of 335 closes, deeper ones in 119 of 137 | The prompt asks for 2 cm below the top and not for 2 to 3, and says how a thing that is held too deep reads. The card of `move_tool` gives the room behind the tool point | `af1bf525` |
| 22 December 2026 | In our own program, in 55 flights of practice tasks: in 142 of the 326 moves that arrived with something in the hand, its weight had bent the arm by more than 5 mm, by a median of 7 mm down, and with 2.3 kg in the hand moves ended 22 to 33 mm too low and counted as not reached | The arm is commanded higher by as much as the weight bends it, up to 3 kg, as a real one is that is told its load. The weight is found from the arm's own measured pose, and the answer says about how much it is | `9643ad94` |
| 22 December 2026 | In our own program, in 2 of 65 flights of practice tasks: everything stood where the pilot had meant it to, near a rim, and the episode ran on. The pilot saw that, and waited until the time was up or pushed at what was right | The prompt says that the simulator ends an episode when the job is done, so that while it runs something is not yet as it was meant, and what to try then. It asks for a thing to be set down near the middle of its place | `8eb23483` |
| 22 December 2026 | In our own program, in one flight: the arm behind the hand struck a board above the place it was sent to. The pilot thought that it had gone too fast, and went the same way again. In another, a long thing held near one end turned between the pads and swept another off its place | The prompt names the arm behind the hand among what stops a move, asks for a long thing to be held over its middle, and for a heavy one to be carried slowly | `8eb23483` |
| 22 December 2026 | In our own program, in 12 of 67 flights: a call that was written behind a move was played although that move had failed, 24 times, with harm in three flights | The prompt says so, and asks for a grip and the way out after it to be one path, which ends where something is not reached | `8eb23483` |
| 22 December 2026 | In our own program, in the next flight of the same task: told that something was not yet as it was meant, the pilot changed one thing after another and left the tall one standing at the rim | The prompt says which change is the surer one: further in, lying down, or upright where the words ask for that | `88bbdf7e` |
| 22 December 2026 | Read in others' episodes: with RoboLab's own hand, what weighs over 0.3 kg slides out of the pads for as long as the hand moves, at any speed, and not while it rests: some 5 mm a second at half a kilogram and 15 at one. Over 0.6 kg 17% of 63 carries came to their end. Ten in which the hand leaned over one of its fingers by more than 17 degrees slid by less than 1 mm a second. The prompt had asked for heavy things to be carried slowly, which is worse | The answer that says what a thing weighs says how fast it slides. The prompt asks for the short way and for the hand to be leaned over one finger, and says by which angles | `158e43e7` |
| 22 December 2026 | In our own program, over 2,254 pixels that `locate` called an edge in 70 flights: the clear pixel it gave lay 4 to 5 pixels inside the outline, so that things read 7 mm too narrow by the wrist camera and 15 mm by the others | It gives the last pixel of the nearer side, which makes that 3 and 5 mm | `158e43e7` |
| 22 December 2026 | In our own program, in 30 of 76 flights: moves were refused, 12 of the 76 for lying past the arm's reach and 27 with the hand nearly level | The card of `move_tool` says how far the arm reaches, and that a nearly level hand has to face 40 to 90 degrees off the line from the base | `158e43e7` |
| 22 December 2026 | In our own program, three times: the hand was told to close, stood as wide as open and was called empty, and held something as wide as itself | The answer names that among what may keep the fingers open, and asks for a look after a lift of 2 cm | `158e43e7` |
| 22 December 2026 | In our own program: 118 of 1,889 pictures were the same again with nothing moved in between, 112 of 280 calls of `zoom` only ended a close-up, and a path that began with a grip on the spot was refused in 4 of 63 flights | A look with nothing moved since the last answers in words, a close-up comes with one look, and a waypoint may hold a grip alone | `70218d34` |
| 22 December 2026 | In our own program: 11 of 142 moves that ended short were stopped by the arm behind the hand, and in 7 of the 11 the forearm hung lower than the point the pilot steers by, which no picture shows it | The card of `move_tool` says how low the forearm can hang behind a level hand, and from which pitch on it does not | `fbb9dfc5` |
| 22 December 2026 | In our own program, in the one practice task that no flight had won: a thing 10 cm wide every way, without a rim or a handle. A script held such things there over the upper edge with the hand 45 degrees down, in 16 of 18 tries, and in none of 198 from above beside its middle or level at its side. Read in others' episodes then: with RoboLab's own hand this grip was tried 32 times on solid things over 8 cm wide, and held none of them | The prompt told of the grip in one commit and does not any more. No flight was flown with it. Our program is kinder there than RoboLab's simulator, so nothing is concluded from it about such things | `699a2af9`, taken back in the commit of this row |
| 22 December 2026 | Reckoned, in a second look at the prompt: its angles for leaning the hand were right for a grip with roll 0 and turned the hand upside down from roll 180, and for a level hand it gave none, though 33 of 124 answers that named 0.4 kg and more came from one | The prompt gives the angles for each of them | `699a2af9` |
| 22 December 2026 | Read in others' episodes, with RoboLab's own hand: in 151 of 1,200 a thing stayed on the hand once it had opened, or the open hand took one along, 205 times in all. 51 of them lasted over 10 s, 36 of these in the 181 episodes that were lost. The gap read fully open in 199. Moving the hand in the air took it off in 18 of 385 tries, in or on a container in 36 of 210, standing on the table in 49 of 88. Of the grips that had closed on 80 mm and more, 46 of 104 did not come off when the hand opened, of those on 5 to 75 mm 20 of 975 | A move that does not go down says how much hangs on a hand that grips nothing, by how far the arm gives way, and costs one step for it. The prompt says that a thing jammed in the open hand is not gripped, that what is still at the fingertips hangs there, and how it comes off | `95bf5fcd` |
| 22 December 2026 | Read in the same episodes: with the pads up to 5 degrees off a thing's side 88% of 467 grips held for a second, with 10 to 20 degrees 71% of 14, with 20 to 30 degrees 47% of 19 and with more 1 of 8 | The prompt asks for both pads to lie flat on the side, and for the hand to lean as the thing leans. Counted again by weight, that holds for heavy things alone: beyond 20 degrees 23 of 27 held up to 0.4 kg, 6 of 17 from there to 0.6 kg and 0 of 6 over it, and up to 20 degrees 413 of 414, 97 of 115 and 20 of 75. The prompt says so since `032446fb` | `95bf5fcd` |
| 22 December 2026 | Reckoned, in a second look at the cards: a hand nearer to level than 30 degrees goes along the line from the base in 1 of 14 poses at 0.1 to 0.2 m, and in 12 of 14 over 0.3 m. The card had advised against it at every height, and so against the straight way into a thing that opens towards the robot | The card says it of places under 0.3 m alone | `95bf5fcd` |
| 22 December 2026 | In our own program, in one flight: half a kilogram was kept as 0.8 after a fast move, since the arm had swung a little past its place when it was weighed | A weight that is known is changed by two quiet readings in a row and not by one | `95bf5fcd` |
| 22 December 2026 | In our own program, in 1 of 445 moves that ended with something in the hand: 0.9 kg still swung a few millimetres beside its place, came no nearer for two steps, and the move ended as not reached, with nothing in its way | An arm counts as stopped only once it stands still, and not once it comes no nearer | `ebb222bf` |
| 22 December 2026 | Read in others' episodes, with RoboLab's own hand: things of up to 0.6 kg that touched nothing on the way across were lost at 0.6% a second (8 in 1,405 s), those whose lowest point was up to 5 cm under the top of what they touched at 7% (28 in 384 s), and deeper ones at 21% (86 in 415 s). In our own program, over both hands: 15 of 35 carries that touched something, and 2 of 100 that did not | The prompt asks for the way straight up until the lowest point of the thing is 4 cm over everything near it, the walls it came out of too, and only then across | `ffb11849` |
| 22 December 2026 | Read in the same episodes: after a grip that had brought nothing up, the same again held in 6 of 114 cases, a higher one in 14 of 122, one beside it in 26 of 189, a deeper one in 59 of 230 and one across another pair of sides in 60 of 183 | The prompt says which of them to try | `ffb11849` |
| 22 December 2026 | Read in the same episodes: out of a container or a heap, a grip within 3 cm of a thing's middle held in 328 of 391 cases, farther off in 358 of 1,146, with the hand 10 degrees and more off straight down in 37 of 184, and with five and more things against it in 139 of 543. Of 242 grips that slipped at once, the thing had turned over 15 degrees between the pads in 215 | The prompt says what to begin with, and asks for the hand to point straight down where the thing does not lean | `ffb11849` |
| 22 December 2026 | Read in the same episodes: a side of 84 to 92 mm, as wide as the open hand, went between the pads and came up in 54 of 58 closings straight over its middle. In our own program such a side does not go in, and in 3 flights a round thing of that width was taken 16 to 45 mm beside its middle instead, as the prompt could be read, and squeezed out in 13 of 13 closings | The prompt says how to take such a side, and that a round thing is no narrower beside its middle | `ffb11849` |
| 22 December 2026 | Read in the same episodes: things over 0.6 kg whose first 5 cm up went slower than 0.12 m/s were kept in 12 of 14 cases, faster ones in 51 of 95; from 0.25 to 0.6 kg in 51 of 58 and 880 of 1,111 | The prompt asks for the first 2 cm up at 0.1 m/s | `ffb11849` |
| 22 December 2026 | Counted again in the same episodes: half a kilogram that touches nothing slides by 5 mm a second only in its first half second, and then by 1.4. One kilogram slides by 15 all the way | The answer that says how fast a weight slides out goes by both, and says so from half a kilogram on | `ffb11849` |
| 22 December 2026 | In our own program: 56 paths ended before the hand had opened, and 8 times the next call carried the thing off as if it had been let go of | The answer says that the hand did not open, or did not close, and the prompt asks for a release and the way out after it to be one path | `ffb11849` |
| 22 December 2026 | Reckoned, in a second look at the tools: a thing torn out of the hand by what stopped the arm was still said to hang on it, with the weight it had before | A weight that was known is forgotten once the hand is empty | `ffb11849` |
| 22 December 2026 | Read in the same episodes, over 255 grips across the handles of tools with one heavy end: held within 2 cm of where they balance 19 of 29 stayed for a second, within 2 cm of the middle of their length 13 of 30, and behind that 25 of 174 | The prompt asks for a thing to be held where it balances, which is its middle unless one end is heavier. Before, it had asked for tall and heavy things to be held near their heavy part, and for one commit for the middle of all of them | `032446fb` |
| 22 December 2026 | A slip of ours: while one of our agents counted over the recordings of all 120 tasks, its screen showed the names of four tasks that are neither practised nor checked, and of a few things in them | Nothing. Only counts over all of them were used, and the scripts print no names any more | `032446fb` |
| 23 December 2026 | Read in the same episodes, 1,200 of them: 181 were lost, 54 with no grip at all, 36 on the way, 32 in the first second after the grip, 21 put down wrong and 17 with the thing hung on the open hand | A library of small general movements that the LLM chains, each run by one call with the LLM's own numbers and ended by its own rule: `feel`, `take`, `carry`, `set_down`, `push`, `swing`, and `measure` and `look_at` to see with | `8052f6c0` to `cefd0fb2` |
| 23 December 2026 | Read in the same episodes: a touch told by the push alone was none in 60 of 1,042 ways of the open hand through free air, and in 14 of 76 with something held | A touch is judged against the middle one of the three steps before it: 7 of 1,042 and 1 of 76, and 250 of 250 real ones were found within two steps from 6 cm/s on | `faa8e403`, `43376990` |
| 23 December 2026 | In our own program: a hand that was to press with 25 N at most pressed on a table with about 100, since rubbing tips give way less than the arm alone | The limit goes by the whole push on the hand | `aa40a802` |
| 23 December 2026 | In our own program: the fingers swing 14 mm forward as they close, so over a table their tips stood on it before they had reached what is narrow. 89 of 97 closings held | The hand draws back as they swing: 94 of the same 97 held | `6e104979` |
| 23 December 2026 | In our own program: a path noticed only at the end of a stretch that the hand was empty, and a single move at its own end | Both end in the step in which what was held is gone, and say where | `bdc07862` |
| 23 December 2026 | Read in the same episodes: of 1,268 releases, 60 of 70 things that stood within 5 mm of their place and leaned less than 5 degrees stayed as they were let go of, and 23 of 119 that a moving hand let go of | `set_down` stands still before it opens, and its card asks for the thing to be levelled first | `43376990` |
| 23 December 2026 | Read in the same episodes, over 4,393 closings on a thing: of 301 that came after a push of 5 N and more with over 6 mm still to go 158 held, and no harder push parted good ones from bad. `take` had stopped at such a push, still open | It goes on to its point or until the arm is stopped, closes there, and says how far short it was | `d915c90f` |
| 23 December 2026 | In our own program: `take` said that something hung in the hand when its fingers had slid up on a fixed rim, on a block too heavy for them and on a bar whose far end was caught | It goes a centimetre down again after the lift, and what pushes up then does not hang free | `d915c90f` |
| 23 December 2026 | Read in the same episodes: a turn of the open hand by 45 degrees and more on the spot went with coming free where a finger stood in the thing or through it, 25 of 45 against 26 of 172, and never with what is as wide as the hand | `set_down`'s card and the prompt say so. Before, the card named the turn for whatever hangs on the open hand | `d915c90f` |
| 23 December 2026 | Read in the same episodes: a thing held by a side of 70 to 78 mm came free of the opened hand in 60 of 61 cases, by a wider one in 62 of 108 | The prompt asks for a side of at most 78 mm. Before, it said 80 | `d915c90f` |
| 23 December 2026 | Counted offline on 216 pixels of level surfaces in the scenes of the practice tasks: with the middle and the corners of the outline located by hand and up to three places tried, a place was found for 69 of the 133 pixels that had one, and 15 of 87 places taken were wrong | `room` names up to three places near a pixel where a thing of a given size can be put down. It found one for 125 of the 133, and 302 of 304 were free | `071e344c` |
| 23 December 2026 | In our own program, with first directions up to 15 degrees off and hinges named 1 to 3 cm beside the truth: straight moves opened 8 of 20 drawers and 12 of 20 sliding doors by what was asked, paths laid out round the named hinge 16 of 24 doors, and none of the 40 moves said that it was done | `pull` lets what the hand holds lead it, and nobody names a hinge: 16 of the 20 drawers, 19 of the 20 sliding doors and 21 of the 24 doors, and 38 of the 40 said so | `25760546` |
| 23 December 2026 | In our own program: pilots wanted the hand turned otherwise at the place than at the grip, which `carry` could not do, and went there with a plain move that does not stop at a touch. In 13 scenes with something in the way such a path arrived with the thing 7 times and pushed what it met by over 1 cm 7 times | `carry` turns the hand evenly on the way across: it arrived 10 times and pushed something by over 1 cm once. With nothing in the way both arrived 10 times of 10 | `8e22c2de` |
| 23 December 2026 | In our own program: `carry` said that it had felt no touch in 9 of 9 tries where something low stood 2 to 8 mm before the end of the way, and in 10 of 12 where the thing could swing between the pads | It asks at the end what still pushes level on the hand, which was 0.5 N at most at 15 free ends and 2 N and more at 15 such walls. For the rest no cure is known: the card says what gives way unfelt, and asks for a look | `8e22c2de` |
| 23 December 2026 | In our own program: 11 of 15 things of 0.6 to 1.5 kg were lost from a hand that pointed straight down, on 30 to 60 cm of way. That a hand which leans over one finger keeps them is that program's own rule, from ten carries in others' episodes, and the prompt had the pilot reckon the three angles for it | `carry` takes the lean as one number and finds the finger that the arm can lean over. It lost 3 of the 15, as the prompt's path did | `8e22c2de` |
| 23 December 2026 | In our own program, in 2 of these 30 carries: the thing slid out as the arm came to a stand, and the answer said that a kilogram hung on the hand | `carry` looks once more, after the standstill, whether the hand still holds it | `a5237742` |

No practice flight has been flown on RoboLab's simulator yet.

## The scored run

Not declared yet.
