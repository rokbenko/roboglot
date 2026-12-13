# Team mode

Several robots work on one task, with one LLM pilot per robot. Team mode is labelled
experimental, and no team has run on hardware. The demo is a duck and an arm that say hello:

```bash
# a duck and an arm say hello
uvx --from "roboglot[microduck,lerobot]" roboglot run team-hello --llm fake
```

Every body is its own package, so the install names each robot the run will open.
`roboglot[lerobot]` pulls torch on Python 3.12 because the arm's SDK does, and the demo never
leaves the two mocks, `microduck:mock` and `lerobot:mock`.

Which robots are in a team is the task file's to say, or the registry's:

- **A `team:` block,** which needs `glot: 1` or later, names the members in `team.members`, or
  counts them, 2 to 8. That is the one key a team reads: `team.allocation.method` is `pilots`,
  its default and its only value.
- **`--team NAME`**, a stored team ([guides/registry.md](registry.md)), supplies the members from
  the registry. A task file with no `team:` block, run that way, is a team too.
- **A number** after `--team` is refused.

<br>

# The pilot team

The pilots fly all at once, on wall-clock time, on any backend. Nobody referees. The members
divide the task between them by saying what they are going to do
([ADR-0034](../adr/0034-registered-robots-and-pilot-teams.md)).

```bash
uvx --from "roboglot[microduck,lerobot]" roboglot run team-hello --llm fake
```

That bundled demo needs no registry and no API key.

## Its own robots

For anything beyond the demo, register the bodies and name the group
([guides/registry.md](registry.md)):

```bash
roboglot robot add duck microduck:mock
roboglot robot add arm lerobot:mock
roboglot robot add cart rosbridge:mock
roboglot team create trio --robot duck --robot arm --robot cart
roboglot run team-hello --team trio --llm fake
```

```
┌─ 💬 team-hello ─────────────────────────────────────────────────────────────────────────────────┐
│ provider   fake (scripted:team-hello)                                                           │
│ team       duck  microduck:mock                                                                 │
│            arm   lerobot:mock                                                                   │
│            cart  rosbridge:mock                                                                 │
│ stored as  trio                                                                                 │
│ status     EXPERIMENTAL                                                                         │
│ memory     0 notes across 3 robots  --no-memory to run fresh                                    │
└─ Ctrl-C stops every robot. Ctrl-C twice quits at once. ─────────────────────────────────────────┘
```

A task file's own `team.members` plus `robots:` or `--robots` works too, with no registry in
sight, which is what `team-hello` does. What a stored team adds is the address, token,
camera and pilot of each body, and a name for the group.

### Refused, or asked about first

**A robot given for a name that is no member** is refused before anything connects, whether it
was given in the task file's `robots:`, in `--robots` or as a registered robot with `--robot`.

**A `--robot` that names a body and no member** is refused too, alone or beside `--robots`. The
run used to pass it over for the task's own robots or for the `--robots`. The refusal is `--robot
lerobot:mock names no member of this team, whose members are duck, arm`, and the line under it
says how to give it to one, `--robots duck=lerobot:mock`.

**A member whose body only the task file's `robots:` names,** on a backend that is not a mock,
connects only on your yes. One question is put at the console before any member connects, and it
lists every such member, `Connect duck (open_duck:bridge at tcp://open-duck.local:9871) and arm
(toddlerbot:bridge at tcp://toddlerbot.local:9873)?`. A member `--robots` names, a stored team
and `--yes` are not asked. With stdin a pipe the team is refused before anything connects.

## What each pilot is

Each member is a whole `AgentLoop`, the same one `roboglot run` uses for a single robot. It has
its own provider, executor, allowlist, budgets, heartbeat and memory, and its own feasibility
verdict before it moves. No member is a special case, so what a pilot team can do is bounded by
what one pilot can do, times the number of bodies.

**Each member is handed the part of the contract its own body can answer for.** The task file
allows what the team as a whole needs. `team-hello` allows `say`, which only the duck has,
and `move_joints`, which only the arm has, and each pilot's prompt lists only its own:

```
duck     tools   report_state, observe, stop, say, assess_task, declare_success, declare_failure, tell, remember
cart     tools   report_state, observe, stop, assess_task, declare_success, declare_failure, tell, remember
arm      tools   report_state, observe, stop, move_joints, assess_task, declare_success, declare_failure, tell, remember
```

What the task *requires* is checked against the union of every body before anything connects,
so a task nobody in the team can do is refused with nothing written to disk.

### A body that cannot see its own fall

Where a member's part of the task can make it walk and its body cannot see a fall, the Open Duck
on its bridge among them, the team asks you once about it before any body moves. It is the
question `roboglot run` asks on a solo run, with the member's name on the warning and in the
question:

```
duck: nothing on this robot detects a fall, and it has no way to get up.
  Roboglot will not know it is down, no verb will refuse because it is, and
  this task can make it walk. Keep it on a stand with a hand near the power
  switch, and watch it.
Are you watching duck right now? [y/N]:
```

* **When it is asked.** Every member waits for each member whose part can make it walk to connect
  and read its body first, since only that reading says whether it can see a fall.
* **Until every answer is yes,** no member moves, the ones that can see a fall included. The
  questions come one at a time.
* **A no, or a question nobody answered,** ends the team before any body moved, and no other
  question is put. The member asked ends `aborted` with your answer in its transcript, as a solo
  run on its body does. Every other member ends on `stopped by the team: duck ended aborted:
  nobody confirmed they were watching a robot that cannot see a fall`.
* **While a question is up,** `q` goes into its answer as at any question, and with its Enter it
  is a no. Ctrl-C ends the team.
* **An answer typed too soon is passed by.** At a console, one typed within half a second of a
  question being put was typed before anybody could have read it. That includes the next member's
  question, following one you have just answered. The question is put again. The first time it
  says `that answer came too soon after the question to have been meant for it: read the
  question, then answer it`.
* **A question the team's stop takes back,** with stdin a pipe, says `duck: that question was
  taken back: the team stopped before you answered`.
* **`--yes` answers every member's question at once,** as it answers a solo run's. Nobody is
  asked, and each such member's transcript keeps the warning.

## Talking

Pilots talk with `tell`, a tool beside `assess_task`, `declare_success` and `remember`. It moves
nothing and costs no step, one LLM call, and reaches the addressee in its next observation:

```
duck  ◆  talk    duck -> all: duck here and ready; say hello back
arm              Messages from your team (newest last):
arm              - duck -> all: duck here and ready; say hello back
arm              - cart -> all: cart here and ready; say hello back
arm   ◆  talk    arm -> all: arm here and ready; say hello back
```

A pilot never hears its own words back. `to` is a member name or `all`. Every message is a
`TALK` on the team's bus, the only kind it carries, so every one of them is in `team.jsonl`:

```jsonc
{"t": 3.561, "kind": "bus", "msg": {"src": "duck", "kind": "TALK", "to": null, "text": "duck here and ready; say hello back"}}
```

The runner speaks too, under the name `team`, when a member's loop ends. Without that, a
pilot waiting on somebody who has already stopped would wait until its budget ran out:

```
team  ◆  talk    team -> all: duck declared success: said hello and heard back from cart
```

## What each pilot is told about the others

Every pilot's system prompt gains a `## Your team` section naming each peer and giving its
datasheet in **the same paragraph form its own body is described in**. A pilot deciding who
fetches and who holds is reading data rather than guessing:

```
## Your team
You are `duck`, one of 3 pilots on this task file. Each of you is in a different body
and all of you are working at the same time. Nobody is in charge and nothing assigns the work:
you divide it between you by saying what you will do.

The others:
- `arm` (lerobot:mock): lerobot-so101: height 0.53 m (estimate: ...), actuated joints 6 (...), ...
```

The same section says that `assess_task` judges **your part** of the task rather than all of it.
A body with no part in it should say so, and then declare success once the others report done.
Without that, the arm in a kicking team would answer `infeasible` and end its own run for
nothing.

## The outcome

Every pilot declares for itself. The team succeeds only when all of them declared success:

```
┌─ ✓ SUCCESS ─────────────────────────────────────────────────────────────────────────────────────┐
│ every member declared success: duck, arm, cart                                                  │
│ members 3/3 succeeded · talk 3 · steps 0 · LLM calls 9 · tokens 20430+144 · time 1.2 s · cost   │
│ $0                                                                                              │
│ run dir  runs\20261212-191255-team-hello                                                        │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

**When it did not succeed,** the worst outcome wins, in the order `error`, `aborted`,
`infeasible`, `budget`, `failure`. The reason names every member that did not succeed, worst
first. `roboglot run` exits 1 when the team did not succeed, and 3 when the outcome was
`infeasible`.

* **Why `error` beats `aborted`.** That pair usually means that one member raised and the rest
  were stopped **because it did**, so the error is the cause and the aborts are its consequence.
* **Of members that ended alike,** the one whose own end stopped the team comes first. After a no
  to [the question above](#a-body-that-cannot-see-its-own-fall) every member is `aborted`, and
  the reason opens on the member you said no about, whatever the roster's order.

**Stopping it.** Ctrl-C or `q` stops every body through one kill switch fanned out to every
executor. A pilot mid-verb is cancelled and sent a stop. A pilot waiting on its LLM notices at
its next turn, exactly as a solo run does. The first exception any member raises stops the others
with a reason that names it.

**The token count** in that panel is from a first run, with nothing remembered yet, and not the
same on every run. The mock arm's calls to its follower run on threads of their own, as an arm's
do, so how long its connect takes varies. The others' first messages then reach its pilot before
its first turn on some runs and after it on others. Of ten such runs, eight said `20428+144`, one
`20444+144` and one `20458+144`.

With memory on it climbs by whatever each robot has remembered, because every note and every past
outcome goes into that pilot's next prompt. The cost is the team's, summed over its members. It
reads `$0` rather than `unpriced` here because the scripted pilot is priced at nothing rather
than left without a rate.

## Reading a pilot run

```
runs/<timestamp>-team-hello/
  team.jsonl          # team_start, every TALK, member_end per robot, team_end
  summary.json         # outcome, reason, run_name, per_member rollup, messages, usage,
                       # cost_usd, wall_elapsed_s
  terminal.txt         # everything that was on the terminal, as plain text, opening with
                       # the command that started it and the version that ran it
  robots/duck/          # a full solo-style transcript.jsonl and frames/ per robot
  robots/arm/
  robots/cart/
```

* **There is no per-robot `summary.json`.** The rollup is the team's, and a member's directory
  must not read as a solo run.
* **`terminal.txt` is at the root** for the same reason: every member narrated to one terminal,
  so there is one file of what was on it.
* **Times in `team.jsonl`** are stamped `t`, in wall seconds since the run started.
* **`--run-name`** works here exactly as it does on a solo run. The slug goes in the directory
  name after the task (`runs/20260921-160600-team-hello-demo-2/`), and the text as you typed it
  is kept as `run_name` in the summary.

`roboglot log <run>` replays each member's transcript in turn.

### What a team costs

Money rolls up as usage does. Each member's block in `per_member` carries its own `cost_usd`
beside its `usage`, along with the `wall_s` and `llm_latency_s` that member spent. The team's own
`cost_usd` is the sum of them.

That total is `null` the moment one member could not be priced: a team bill short one duck is
worse than no team bill.

The rate is each member's own, from the catalogue entry for the LLM that pilot ran. `--price` is
carried into a team and applies to every member at that one rate, because it is a rate for the
run rather than one per robot. `ROBOGLOT_PRICE` does the same thing per shell. Either is how you
price a team whose LLMs Roboglot has no published rate for.

## Watching a pilot run

Each robot gets its own view with its name and colour on every line, and the runner's own notices
print under `team`. `--no-log` or `ROBOGLOT_LOG=0` removes the views, and every member writes its
own log either way.

## What this is not

- **N mock members are N separate bodies.** Two `microduck:mock` pilots cannot see each other,
  and there is no ground truth to check a claimed success against.
- **A pilot team costs N budgets and N times the tokens**, since every member is a whole pilot.
- **No team has run on hardware.** The mixed-body case is exercised on `mock` backends,
  and `tell` has been exercised by the scripted pilot and by no real LLM.
- **Nothing makes it reproducible**, because there is no shared clock to fix.
- **There is no `--bus` flag**, so nothing has carried a pilot team between two machines.

## Status and future work

There is one demo, `team-hello`, on `mock` bodies with the scripted pilot. Mixed adapters work
and are tested. [adapters/status.md](../adapters/status.md) has the wider honesty table.

An MQTT bus implementing the same `Bus` protocol exists ([guides/lan.md](lan.md)), library only
and tested on a fake broker. It carries `TALK`, the one kind of message there is. A pilot team
needs no clock across machines and has never been tried across two.
