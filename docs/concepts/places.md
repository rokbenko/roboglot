# Places

A place is a name for a spot a robot stood on, and only a robot that says where it is can have
one. Its pilot can find it in a list again and walk to it. Roboglot makes no map. It reads where
a robot is from what the robot offers, keeps the names a pilot or a person gave, and says how far
each one is and which way. How much a position can be trusted differs from one body to the next,
and every reading says which kind it is.

## Where a robot says where it is

A body's transport carries a reading, its `spatial` source, for the life of one connection
(`roboglot.space.source`). Today that is:

| Body | Reading | Its frame |
|---|---|---|
| Microduck over `robotd` (`jsonrpc`), with `mapd` beside it | the duck's own map, `mapd`: its newest pose carried on by robotd's odometry since (UNVERIFIED: `mapd` was read on a branch, and not since `daemon-v0.21.0` first released it) | the map's own, known again in a later session by its first stops after its origin, until a wipe or a map with fewer stops |
| Microduck over `robotd` (`jsonrpc`) | contact odometry, `robot.state.odom`, which every robotd Roboglot serves has sent since before the release Roboglot reads | one connection, and it can [begin again](#how-far-to-trust-odometry) within it |
| Microduck `mock` | the mock's scripted pose | the mock's own, for as long as it runs |
| MOSS (`cockpit`, `mock`) | the cockpit's pose, the stack's odometry, dated on the rover's clock | the stack's run, `odom:moss:<run_id>`, over every connection to it, and begun again by nothing else; its own `go_to_place` drives by the planner |
| rosbridge (`ws`, `mock`) | `/odom`, dated by its header stamp, or by its arrival when the stack stamps nothing | one connection |

Every other body says nothing of where it is yet, and the place verbs are not offered on it. A
robotd from before the estimator sends no `odom`. One whose odometry stays at zero through a walk
its own state showed it taking (`robotd --fake`, which has no servos to read) gives no reading
either.

### How far to trust odometry

Odometry is the robot's own sense of how far it has gone, with nothing to correct it. It drifts a
little with every metre walked. That is why its frame is kept short, and why a pilot is told how
far the duck has walked in it.

Pollen measured the Microduck's odometry at about 2.4 % of the distance walked and about 2
degrees of heading, over 47.5 m of walks on their own floor ([Pollen's odometry
post](https://pollen-robotics.com/microduck/blog/microduck-odometry/), 23 October 2026). Roboglot
has not measured them.

Within one connection, a Microduck's odometry begins again when:

- the duck is picked up, falls or rides a fall down,
- robotd's clock goes back,
- a step is longer than its walking policy could make in the time between two frames.

## What the pilot sees

- **The state line** says where the robot is and how it knows, as
  `where=odometry(x, y, yaw rad, walked N m)` or `where=lost(why)`. Beside it is `extras.where`,
  the same reading as data: `{kind, frame, x, y, yaw, walked_m}`. A Microduck's `x`, `y` and
  `theta` stay empty: where it is goes in `extras.where`, with the frame it was read in.
- **Every observation** lists the nearest places as
  `places: kitchen 1.2 m +38°, door 0.6 m -95°`. Each has how far it is and which way, in degrees
  from where the robot faces, positive to its left. The one it stands on reads `door here`. Then
  come the names of the places it cannot reach now and why. The line is absent on a body with no
  places, so a run without them reads as it always did.
- **The system prompt** gains a `## Places` section when a place verb is allowed, which says how
  far to trust each kind of reading.

## The verbs

| Verb | What it does | Class |
|---|---|---|
| `map` | where the robot is and by what, and every place with how far and which way, or why it cannot be walked to now; the map itself, when the robot keeps one | safe, reads only |
| `mark_place` | names the spot the robot stands on now; marking a name it has moves that place here | safe |
| `forget_place` | drops a name | safe |
| `go_to_place` | walks to a place and turns to face the way it faced there ([below](#walking-to-a-place)) | safe, moves the body |

The first three move nothing, so they run before the pilot's verdict and while a pause a robot
met was granted holds.

- **`mark_place` takes no coordinates.** It is where the robot stood, read off the robot, never a
  spot a pilot named. It is refused while the robot does not know where it is.
- **A map that looks only when the robot stops** says when it has not looked from the stop the
  robot stands at yet. `map` and `mark_place` wait for that look, up to the map's own settle
  time, so what they read is what the stop saw.

## A place belongs to the frame it was marked in

A position means something only in the frame it was read in. A place marked in a frame the robot
is no longer in is **orphaned**: kept and listed, with the reason, and never walked to. Each
place reads as one of:

- `here`: in the frame the robot is in now, with how far and which way;
- waiting: the robot does not know where it is at the moment (it is held up, or its stream went
  quiet);
- orphaned: "it was marked on odometry that has started again since", or "its map was wiped".

Roboglot never converts a position from one frame into another. Two frames share no origin and no
heading to convert by, and a guess would send a robot somewhere nobody chose.

## Where places are kept

In `<memory dir>/<robot slug>.places.jsonl`, beside the robot's memory file and keyed as it is
([guides/memory.md](../guides/memory.md)). One JSON record a line holds the places, and the
frames they were marked in.

| What | Rule |
|---|---|
| How many | at most 100 places a robot |
| A name | 1 to 32 letters, digits, spaces, hyphens or apostrophes, and the same in any case |
| A note | up to 200 characters on one line. One with a line break or another control character is refused |
| With `--no-memory` | places last as long as the run or the session and nothing is written |
| In a dry run | read and never changed, as it runs no `mark_place` or `forget_place` |
| In `roboglot drive` | kept as in a run |

**Frames.** One is kept while a place was marked in it, while it is a map, which outlives a
connection and can be known again, or when its map was wiped. Any other frame, such as the
odometry of a connection where nothing was marked, is dropped when the file is next written.

**Writes.** Like memory, every write goes to a temporary file of its own renamed over the old
one, and nothing is locked. Of two writes at once the later wins, and the file it leaves is
whole.

**On Windows** a file another program holds open cannot be replaced, so a write is tried three
times. An observation's write still refused is said once in the log and made by a later one.
`mark_place` or `forget_place` fails, saying the file is held open by another program.

## Walking to a place

`go_to_place NAME` walks there on the robot's reading of where it is, never on its camera, which
is what `go_to` steers by.

It says how close it got and by what, `0.07 m from 'far' by its map`, and on odometry that the
reading drifts. It never says the robot is at a place.

### Refused before anything moves

- an orphaned place,
- a robot that does not know where it is,
- no way there,
- a way longer than its time,
- a map that cannot be read.

For a place its map now has something solid at, or too near for the body, it walks to the nearest
floor the body fits on, a body's width away at most, and says so. With none that near, it
refuses.

### The way

- **With a map the robot keeps and a size its body is known by,** it plans round what the map has
  seen to be solid. It keeps the body's width off floor nobody has seen wherever a way over seen
  floor does, and crosses unseen floor only where none does.
- **With neither,** it walks a straight line.
- **Over floor nothing has seen,** it walks no further than one `move` could, ten seconds at the
  forward clamp. Then it stops and says how far is left.

### Its stops

It stops and waits for the map to look:

- where its front, once it has come to rest, would be on floor its map has not seen, unless it
  has just looked from there that way,
- at least once a leg of the length its map can follow, about 1.9 m for `mapd`.

A stop that shows more, or corrects where the robot is, plans the way again.

### Its numbers

None is a number of its own.

- **Speed.** It walks at the share of the forward clamp `move` walks at by default, raised to the
  gait floor a body publishes. It turns at `search_scan`'s rate.
- **How closely it follows its way:** the distance it covers between two readings and a tick, at
  the share of what it asks for that the body says it achieves. The planner keeps that much room
  beside the body, and the robot turns in place rather than walk an arc that would bulge further.
- **When a place is reached:** within the body's footprint, or that distance when it is more.

### Facing the way

At the place it turns to the way it faced there. A reading taken turning sways with the gait, so
the reading after its last look judges that too.

A body at the place that turns no nearer on another try is there. It says how far off the way it
faces, and how near a try before came when one came nearer.

### What ends it

Each stops the body and says which it was:

- **Arrived,** by the reading after its last look.
- **A stop or a pause** from beside it.
- **A twist the body refuses.**
- **The battery rule,** which it reads at every stop and which ends the run in the rule's own
  words.
- **Lost.**
- **The frame changing under it:** a map wiped or odometry begun again.
- **A reading that stops moving on,** which holds the body still and then ends the walk.
- **A reading that jumps** further than any walk could between two.
- **No headway,** walking or turning in place toward its way. It is judged over twice the time
  the headway should take and the stale window more, since a gait that stood takes a moment to
  start and no body says how long.
- **Another try at the place** that came less than half its tolerance nearer than the tries
  before.
- **Its own `timeout_s`,** two minutes at most.

It walks on no reading that has not moved on since it began or since a stop. The time it waits
for one is not counted against its headway.

## Memory that knows where

A note a pilot saves with `remember` keeps where the robot stood, read off the robot, when it
knew. When it is recalled, the note says how far that was from the nearest place and from where
the robot stands now, "saved 0.3 m from sofa, 2.1 m from here", or that its frame has ended
since. A note saved before places, or where the robot did not know, reads as it always did.

## What Roboglot does not do

- **Make a map.** That is the robot's own work: a Microduck's `mapd`, on a robot whose release
  carries it, `daemon-v0.21.0` or later, and whose `[map] enabled` is set.
- **Share a frame between robots.** Two robots that have just met share no frame of reference
  ([ADR-0020](../adr/0020-heterogeneous-teams.md)), so their places stay their own.

Why it is built this way: [ADR-0068](../adr/0068-a-place-belongs-to-the-frame-it-was-marked-in-and-roboglot-reads-a-map-rather-than-making-one.md).
