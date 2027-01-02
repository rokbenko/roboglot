#!/usr/bin/env bash
# What a rented machine does by itself, from its set-up to its share of the scored run. It sets itself up, asks
# the LLM for one word, lets the arm move without it, has it fly one practice task once, and packs that. Then it
# flies what the PC has asked for: the tasks of same-tasks.txt, parts of the check, parts of the scored run. Which
# LLM flies stands in names.sh.
#
#   bash full-run-box.sh start [--accept-isaac-licence] [--same | --no-same]
#                            begins, or goes on where it stopped. It works on its own from then on, also after the
#                            machine has started anew. With --same it flies the tasks of same-tasks.txt as well,
#                            also where a later start does not say so, and until one says --no-same
#   bash full-run-box.sh follow N         what it says, from byte N on, until it is over
#   bash full-run-box.sh state            one line: none, running, ready, or stopped and at what
#   bash full-run-box.sh tell             all that the PC goes by, a line for each thing
#   bash full-run-box.sh again            puts the first flight aside, so that `start` flies it once more
#   bash full-run-box.sh enough           no more flights are begun, and those in the air are finished
#   bash full-run-box.sh queue            takes what comes in as the parts to fly, one a line, such as: scored 4 6
#   bash full-run-box.sh give NAME        gives back a part that has not begun here, and says `given`
#   bash full-run-box.sh take NAME        a part that began on another machine comes in, as a tar.gz
#   bash full-run-box.sh leave NAME...    leaves parts to another machine for good, once nothing flies here
#   bash full-run-box.sh allow USD        what the scored run's parts on this machine may have cost, all together
#   bash full-run-box.sh settings STAGE K N         with what that part would be flown. It flies nothing
#   bash full-run-box.sh small NAME SINCE | big NAME | files | sums NAME        what the PC copies by
#
# full-run.sh on the PC sends this file here and calls it, so nobody has to type any of this. What went well is not
# done a second time, and no episode of the check or of the scored run is flown a second time.
set -uo pipefail

BOX=$HOME/robolab-run
OUT=$BOX/output
TEST=$BOX/full-run
LOG=$TEST/log.txt
DONE=$TEST/done
SETUP=$HOME/setup_box.sh
SELF=$(realpath "${BASH_SOURCE[0]}")
TASK=BananaOnPlateTask         # a practice task. The benchmark's own first one is kept for the scored run
GATE_TASK=StackYellowOnRedTask # and the one on which the arm moves by itself
WORLD_TASK=one-in-the-tray     # and one of our own small world, without the simulator
QUIET_S=240                    # after so long without a word it says that it is still at work
WAIT_S=60                      # and so long it waits before it tries something once more
HANGS_MIN=30                   # after so many minutes in which nothing moved it says that something may hang
PATIENCE=(--max-wait-hours 1)  # so long the first flight waits for a busy or silent service, since somebody waits for it
LONGER=(--max-wait-hours 200)  # and so long all others do. No limit of a week lasts longer, and no credits are out for so long
BUSY_TRIES=2 BUSY_S=120        # so often it asks a busy service for the one word in the set-up, and so long it waits between two
ASK_S=300                      # and so long before a part begins, where the LLM does not answer
NOT_YET="it has not answered yet"  # what the PC is told of the first such question, once that takes longer than a minute
SEED=7700                      # the starts that were flown in Claude's own simulator. The first flight has its own there too
MOST_AT_ONCE=3                 # flights, where the card, the memory and the processors carry them
CORES_EACH=4                   # processors for each of them
MOST_HOURS=30                  # after so many hours it begins no more of the 35 tasks, whatever they have come to
LOOK_S=60                      # so often it looks whether one has landed, and what all of them have cost
MOST_IDLE=6                    # and after so many tries in a row with which none of the 35 landed it gives up
WELL=10                        # so many flights that landed well show that a part is past what had stopped it
REHEARSAL=/etc/roboglot-rehearsal.env  # a rehearsal without a card names other tasks and another engine in it
LICENCE=()

clock() { date +%H:%M; }
say() { printf '%s\n' "$*"; }
title() { printf '\n######## %s  %s\n' "$(clock)" "$*"; }

# names: what flies, and the words first, same, check, scored, probe, status and packed. It changes the shell that
# calls it, so it is called in a subshell alone.
names() {
  set +u
  # shellcheck disable=SC1091  # it comes from the PC
  . "$BOX/names.sh" > /dev/null 2>&1
  GATE=(--engine "$ENGINE" --task "$GATE_TASK") MORE=() PACK=()
  rehearsal
}
rehearsal() {
  # shellcheck disable=SC1090
  [ ! -s "$REHEARSAL" ] || . "$REHEARSAL"
}
# who NAME: one of the names in names.sh, as it is with what was named for this rehearsal
who() { (names && printf '%s\n' "${!1}") 2> /dev/null; }
flies() { who LLM; }
place() { if [ "$(who PILOT)" = claude ]; then echo Claude; else echo "the LLM at Nebius"; fi; }

running() {
  local pid
  pid=$(cat "$TEST/pid" 2> /dev/null) || return 1
  [ -n "$pid" ] && grep -qa full-run-box "/proc/$pid/cmdline" 2> /dev/null
}

# over WORD...: how it ended, for the PC to read.
over() {
  printf '%s\n' "$*" > "$TEST/over"
  exit 0
}

# part NAME TITLE COMMAND...: does it, unless it went well before. Where it does not go well, all stops.
part() {
  local name=$1 what=$2
  shift 2
  if [ -e "$DONE/$name" ]; then
    say "$(clock)  done before: $what"
    return
  fi
  title "$what"
  if "$@"; then
    touch "$DONE/$name"
  else
    title "IT STOPPED HERE: $what"
    explain "$name"
    over stopped "$name"
  fi
}

explain() {
  case $1 in
    machine) say "This machine cannot do it, and the lines marked NO above say why. Destroy it and rent another one. What
it has cost so far is a few cents." ;;
    key) say "The LLM did not answer, and the lines above say why.
  HTTP 401 or 403: the key or the token is wrong. Make a new one, for Nebius at https://tokenfactory.nebius.com, put it
    where the old one stood, and type the same command on your PC once more. It goes on from here.
  HTTP 402 or 429, or a word on billing: look at the account's balance there.
  Anything else: copy the lines to Claude." ;;
    flight) say "Do the lines above name HTTP 529, or the word overloaded? Then the service was too busy for more than an hour, and
nothing is wrong here. Type the same command on your PC once more, best in the morning. For anything else copy what
stands above, from the last line with ######## on, to Claude, and leave the machine on until Claude has answered. The
same command goes on from here, and does nothing twice that went well." ;;
    code | card | simulator) say "This part is mostly downloads, and one of them may have broken off. Type the same command on your PC once more. It
goes on from here, and does nothing twice that went well. If it stops here again, copy what stands above, from the last
line with ######## on, to Claude, and leave the machine on until Claude has answered." ;;
    same) say "The ${SAME:-35} tasks are not all flown$(sed 's/^/, since /' "$TEST/same-ends" 2> /dev/null). What has landed is in the table all the same.
Tell Claude. The same command on your PC flies the rest, and nothing twice that has landed." ;;
    *) say "Copy what stands above, from the last line with ######## on, to Claude, and leave the machine on until Claude has
answered. The same command on your PC goes on from here, and does nothing twice that went well." ;;
  esac
}

# tries N COMMAND...: once more after a minute, for what a broken download can spoil.
tries() {
  local left=$1
  shift
  while ! "$@"; do
    left=$((left - 1))
    [ "$left" -gt 0 ] || return 1
    say "$(clock)  That did not go through. Once more in a minute, and $left more at most"
    sleep "$WAIT_S"
  done
}

# Says every few minutes that it is still at work, where nothing else is said: the downloads are silent.
# It says as well when neither the disk nor the logs have moved for long, as where a download hangs. Once parts fly
# the PC says how far they are, and nothing is said here that could name a task.
beat() {
  local newest last used disk=-99 logs='' moved=$SECONDS now quiet=$QUIET_S hangs=$HANGS_MIN
  while sleep 20; do
    [ ! -e "$TEST/in-parts" ] || continue
    # the 35 tasks say something whenever a flight lands, and may wait for a busy service for hours
    [ ! -e "$TEST/same-began" ] || quiet=$((5 * QUIET_S)) hangs=$((8 * HANGS_MIN))
    newest=$(find "$BOX/logs" -maxdepth 1 -name '*.log' -printf '%T@ %p\n' 2> /dev/null \
      | sort -n | tail -n 1 | cut -d' ' -f2-)
    now=$([ -z "$newest" ] || stat -c '%n %s' "$newest")
    used=$(df -BM --output=used "$HOME" | tail -n 1 | tr -dc 0-9)
    if [ "$now" != "$logs" ] || [ $((used - disk)) -ge 5 ] || [ $((disk - used)) -ge 5 ]; then
      logs=$now disk=$used moved=$SECONDS
    fi
    [ $(($(date +%s) - $(stat -c %Y "$LOG"))) -ge "$quiet" ] || continue
    last=$([ -z "$newest" ] || tail -c 400 "$newest" | tr '\r' '\n' | grep -a . | tail -n 1 | cut -c1-90)
    say "$(clock)  still at work, with $((used / 1024)) GB on its disk.${last:+ The newest line of its logs: $last}"
    [ $((SECONDS - moved)) -lt $((hangs * 60)) ] || say "       NOTHING HAS MOVED FOR $(((SECONDS - moved) / 60)) MINUTES," \
      "neither on its disk nor in its logs. It may hang: tell Claude"
  done
}

# setup WORD...: a step of setup_box.sh, without the long lists of its installers. All of it is in its own logs.
setup() {
  bash "$SETUP" "$@" 2>&1 | grep --line-buffered -a -v -E "$LISTS"
  return "${PIPESTATUS[0]}"
}
LISTS='^ [+~-] |^ *(Downloading|Downloaded|Building|Built|Prepared|Installed|Resolved) |^(Get|Hit|Ign|Fetched|Need to get|After this)[: ]'
LISTS+='|^(Reading|Building|Selecting|Preparing|Preconfiguring|Unpacking|Setting up|Processing|Updating|Running hooks|NEEDRESTART|rehash)'
LISTS+='|^\(Reading|^The following|^Suggested|^  [a-z0-9.+-]+ [a-z0-9.+-]+ |^[0-9]+ (upgraded|added)|^done\.$|^Created symlink|^Could not execute'

# The drivers from 590 on have not been tried with this simulator, and one of them fails only after an hour of
# downloads. So it is said before them, and stops nothing.
machine() {
  local driver
  setup check || return 1
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2> /dev/null | head -n 1)
  [ "${driver%%.*}" -lt 590 ] 2> /dev/null || say "  note  driver $driver is newer than any that this was tried with. If part 6 or 7 stops, rent another machine"
}

code() {
  if ! command -v git > /dev/null || ! command -v curl > /dev/null; then
    sudo apt-get -o DPkg::Lock::Timeout=600 update -qq
    sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a \
      apt-get -o DPkg::Lock::Timeout=600 install -y -qq git curl ca-certificates > /dev/null || return 1
  fi
  tries 3 setup roboglot --commit "$COMMIT" --movements "$MOVEMENTS"
}

# Where Nebius is busy it says so with HTTP 529. That passes, and has taken 45 minutes here before. The
# set-up does not wait for it, since it takes an hour or more: the word is asked for again before the flight.
key() {
  local n
  BUSY=''
  [ "$(who PILOT)" != claude ] || tries 3 setup claude || return 1  # its word is asked for through Claude Code
  for n in $(seq "$BUSY_TRIES"); do
    [ "$n" = 1 ] || sleep "$BUSY_S"
    (names && right && probe "${MORE[@]}") 2>&1 | tee "$TEST/key.txt"
    [ "${PIPESTATUS[0]}" != 0 ] || return 0
    grep -qE 'overloaded|rate_limit|usage limit' "$TEST/key.txt" || return 1
    say "$(clock)  The service is busy just now, and nothing is wrong here"
  done
  BUSY=yes
  say "$(clock)  I go on without its word. It is asked again before the flight, and that waits for it for up to an hour"
}
# asked: the word of the LLM that flies, unless it has given it before.
asked() {
  [ "$(cat "$DONE/key" 2> /dev/null)" = "$(flies)" ] || rm -f "$DONE/key"  # another LLM is asked anew
  part key "3 of 9: $(place), asked for one word. A minute, or ten while it is busy" key
  if [ -n "${BUSY-}" ]; then rm -f "$DONE/key"; else flies > "$DONE/key"; fi
}

card() { tries 2 setup driver && tries 3 setup docker; }

simulator() { tries 3 setup robolab "${LICENCE[@]}" && tries 3 setup claude; }

smoke() { tries 2 setup smoke; }

# The LLM's first flight, in our own small world, while the simulator is still being downloaded. It costs
# some cents, and shows within minutes whether pictures and tools go through. Nothing waits for it.
small_world() {
  [ ! -e "$OUT/world" ] || return 0
  (
    names
    by_pilot run "$OUT/world" --engine world --tasks "$WORLD_TASK" --episodes 1 --init-pose-noise "$NOISE" \
      --practice --slots 1 --max-sessions 1 --keep-pictures --air /tmp/w "${PATIENCE[@]}" "${MORE[@]}" \
      > "$TEST/world.txt" 2>&1
    code=$?
    if well world; then
      title "Beside all this, the LLM has flown in our small world. $(result world)"
    else
      title "Beside all this, the LLM's flight in our small world was broken off, with $code"
      tail -n 15 "$TEST/world.txt"
      say "TELL CLAUDE NOW: what broke it will most likely break part 8 too. The set-up goes on all the same."
    fi
  ) < /dev/null &
}

# meter: the most that the card and the memory have held while the first flight was in the air, in MiB. How
# many flights there are at once goes by it.
meter() {
  local card ram most_card=0 most_ram=0
  while sleep 5 && kill -0 $$ 2> /dev/null; do
    card=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -n 1 | tr -dc 0-9)
    ram=$(free -m | awk '/^Mem:/ { print $2 - $7 }')
    [ "${card:-0}" -le "$most_card" ] || most_card=$card
    [ "${ram:-0}" -le "$most_ram" ] || most_ram=$ram
    echo "$most_card $most_ram" > "$TEST/most.txt"
  done
}

# What it says is kept, and stops nothing: this flight is for finding out.
gate() {
  local n=1
  while [ -e "$OUT/ten-$n" ]; do n=$((n + 1)); done
  (names && python -m roboglot_robolab.gate0 "${GATE[@]}" --out "$OUT/ten-$n") 2>&1 | tee "$TEST/gate.txt"
  case $(tail -n 1 "$TEST/gate.txt") in
    GOOD) say "The simulator is as our code takes it to be." ;;
    LOOK) say "Something is not as our code takes it to be. Claude has to read the lines above. The flight goes on all the
same, since it shows whether everything holds together." ;;
    *) say "That broke off. Claude has to read the lines above. The flight is tried all the same." ;;
  esac
}

# well NAME: whether that flight came to its end, with no fault on the way that was not the LLM's. An
# episode that the service or the simulator has ended is counted too, so its row alone does not say so.
well() {
  local last zero='"code":0[,}]'
  last=$(grep -a '"event":"runner_end"' "$OUT/$1/ledger.jsonl" 2> /dev/null | tail -n 1)
  [[ $last =~ $zero ]]
}

# result NAME: success or not, its steps, its minutes and its cost, in one line.
result() {
  py - "$OUT/$1" << 'EOF'
import json, pathlib, subprocess, sys

folder = pathlib.Path(sys.argv[1])
rows = [json.loads(one) for one in (folder / "ledger.jsonl").read_text("utf-8").splitlines() if one.strip()]
began = {(e["task"], e["run"]): e["time"] for e in rows if e["event"] == "begin"}
closed = [e for e in rows if e["event"] == "closed"][-1]
said = [
    f"{closed['task']}: the task was {'done' if closed['success'] else 'not done'}",
    f"{closed['steps']} control steps",
    f"{(closed['time'] - began[closed['task'], closed['run']]) / 60:.0f} minutes",
]
runner = pathlib.Path(sys.executable).with_name("roboglot-robolab")
told = subprocess.run([str(runner), "status", str(folder), "--json"], capture_output=True, text=True)
cost = json.loads(told.stdout).get("cost_usd") if told.returncode == 0 else None
if cost is not None:
    said.append(f"${cost:.2f} by the list prices")
print(", ".join(said))
EOF
}

aside() {
  local n=1
  while [ -e "$OUT/$1-$n" ]; do n=$((n + 1)); done
  mv "$OUT/$1" "$OUT/$1-$n" && say "$(clock)  put aside as ~/robolab-run/output/$1-$n"
  [ ! -e "$OUT/$1-packed" ] || mv "$OUT/$1-packed" "$OUT/$1-$n-packed"
}

# One flight. Where a fault that is not the pilot's ended it, once more: the first start of a simulator
# on a new machine is the slowest that there will ever be.
flight() {
  local try code metering
  for try in 1 2; do
    if ! well first; then
      [ ! -e "$OUT/first" ] || aside first
      meter &
      metering=$!
      (names && FIRST=$TASK first --seed "$SEED" "${PATIENCE[@]}" "${MORE[@]}")
      code=$?
      kill "$metering" 2> /dev/null
    fi
    ! well first || return 0
    say "$(clock)  It ended with $code and not with 0, so by a fault that was not the LLM's."
    [ "$try" = 2 ] || say "$(clock)  Once more"
  done
  return 1
}

# As an entry is packed. Where that is refused, as with files of RoboLab's that were changed, the log has
# the reason, and it is packed as a rehearsal: this flight is never sent.
packing() {
  local n
  (names && status first)
  for n in 1 2 3; do
    [ "$n" = 1 ] || sleep 10
    ! pack_it || return 0
  done
  say "TELL CLAUDE LATER: as an entry it cannot be packed, for the reason above. As a rehearsal it can, which is enough here"
  pack_it --rehearsal
}
pack_it() {
  rm -rf "$OUT/first-packed" "$OUT/first-packed.building"  # half of one, from a try before
  (names && packed first "${PACK[@]}" "$@") && [ -s "$OUT/first-packed/form.md" ]
}

py() { "$BOX/roboglot/.venv/bin/python" "$@"; }

# ── the tasks that were flown before, in Claude's own simulator and in Isaac Sim ──────────────────────────────

# table FOLDER...: now beside before, and one line of it for the log.
table() { py "$BOX/gate-1.py" --mine "$BOX/mine-35.json" --last "$BOX/last-35.json" --out "$OUT/gate-1.md" "$@"; }

# facts NAME: where everything stood, and what came of each grip, out of RoboLab's own recordings of that flight.
facts() {
  bash "$SETUP" python "$OUT/facts.py" --out "$OUT/$1/facts.json" "$OUT/$1" < /dev/null 2>&1 | tail -n 5
  [ -s "$OUT/$1/facts.json" ]
}

# How the first flight's start compares, before others are flown: the same task has flown from it before.
held_against() {
  if facts first; then
    py "$BOX/gate-1.py" --mine "$BOX/mine-35.json" --last "$BOX/last-35.json" --out "$TEST/first-vs-before.md" --start "$OUT/first"
  else
    say "TELL CLAUDE LATER: RoboLab's recording of this flight could not be counted. The flight itself is as good as before"
  fi
}

# standing: how many of the tasks are settled, what all of them have cost, how many are left, and the folder
# that they go into: the newest one while it has flights left, and else a new one for what a fault has ended.
# The tasks that are left stand in same-left.txt then. Only these practice tasks are ever flown again for a fault.
standing() {
  py - "$BOX" "$OUT" "$TEST/same-left.txt" << 'EOF'
import os, pathlib, sys
from roboglot_robolab.evalrun.ledger import CLOSED, fold, read

box, out, left = map(pathlib.Path, sys.argv[1:])
tasks = (box / "same-tasks.txt").read_text("utf-8").split()
settled, spent, number = set(), 0.0, 1
while (out / f"same-{number}" / "ledger.jsonl").exists():
    flights = fold(read(out / f"same-{number}" / "ledger.jsonl"))
    asked = (box / f"same-{number}.txt").read_text("utf-8").split()
    closed = {task for (task, _run), one in flights.items() if one.state == CLOSED}
    settled |= {task for (task, _run), one in flights.items() if one.state == CLOSED and not one.fault}
    spent += sum(one.told.get("cost_usd") or 0 for one in flights.values())
    if set(asked) - closed:
        break
    number += 1
open_ = [task for task in tasks if task not in settled]
new = left.with_name(f"same-left.{os.getpid()}")  # whole or not at all, since two may ask at once
new.write_text("".join(f"{task}\n" for task in open_), "utf-8")
new.replace(left)
print(len(tasks) - len(open_), f"{spent:.2f}", len(open_), f"same-{number}")
EOF
}

# at_once: how many flights this machine carries at once, by what the first one took of it.
at_once() {
  local card ram most_card most_ram n=$MOST_AT_ONCE one
  read -r most_card most_ram 2> /dev/null < "$TEST/most.txt" || { echo 1; return; }
  card=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc 0-9)
  ram=$(free -m | awk '/^Mem:/ { print $2 }')
  for one in $(((card - 1500) * 4 / (5 * most_card + 1))) $(((ram - 3000) / (most_ram + 1))) $(($(nproc) / CORES_EACH)); do
    [ "$one" -ge "$n" ] || n=$one
  done
  echo $((n > 1 ? n : 1))
}

hours_since() { echo $((($(date +%s) - $(stat -c %Y "$1")) / 3600)); }

# paid: whether what flies is paid by the token, so that a sum of dollars can be the most that it may cost.
paid() { [ "$(who PILOT)" != claude ]; }

# reckon: while the 35 tasks fly, a line for the log whenever one has landed, the table anew, and an end where the
# sum or the hours are used up. What is in the air is finished even then.
reckon() {
  local was=0 settled spent left name why most
  most=$(who MOST_USD)
  while sleep "$LOOK_S" && kill -0 $$ 2> /dev/null; do
    read -r settled spent left name <<< "$(standing)"
    [ -n "$name" ] && [ -e "$OUT/$name" ] || continue
    why=''
    [ ! -e "$TEST/enough" ] || why="you said that it is enough"
    [ "$(hours_since "$TEST/same-began")" -lt "$MOST_HOURS" ] || why="it has flown for $MOST_HOURS hours"
    ! paid || ! awk "BEGIN { exit !(${spent:-0} >= ${most:-60}) }" \
      || why="it has cost \$$spent at Nebius, and \$$most is the most that it may"
    if [ -n "$why" ] && [ "$left" -gt 0 ] && [ ! -e "$OUT/$name/stop" ]; then
      touch "$OUT/$name/stop"
      echo "$why" > "$TEST/same-ends"
      say "$(clock)  No more flights are begun, since $why. What is in the air is finished"
    fi
    [ "$settled" != "$was" ] || continue
    was=$settled
    say "$(clock)  $(table "$OUT"/same-[0-9]*/)"
  done
}

# Whether more flights may be begun, and ten waits in which somebody may still say that it is enough.
goes_on() { [ ! -e "$TEST/enough" ] && [ ! -e "$TEST/same-ends" ]; }
a_while() {
  for _ in $(seq 10); do
    goes_on || return 0
    sleep "$WAIT_S"
  done
}

the_same() {
  local settled spent left name slots code reckoning was idle=0 card=0 ram=0
  slots=$(at_once)
  if [ -s "$TEST/most.txt" ]; then
    read -r card ram < "$TEST/most.txt"
    say "$(clock)  $slots at once: with the first flight in the air up to $((card / 1024 + 1)) GB of the card and $((ram / 1024 + 1)) GB of the memory were in use"
  else
    say "$(clock)  One at a time, since it was not measured what the first flight took of the machine"
  fi
  [ -e "$TEST/same-began" ] || touch "$TEST/same-began"
  rm -f "$OUT"/same-[0-9]*/stop "$TEST/same-ends"
  reckon &
  reckoning=$!
  read -r settled spent left name <<< "$(standing)"
  while [ -n "$name" ] && [ "$left" -gt 0 ] && goes_on; do
    [ -s "$BOX/$name.txt" ] && [ -e "$OUT/$name" ] || cp "$TEST/same-left.txt" "$BOX/$name.txt"
    (names && SLOTS=$slots && same "$name" --keep-pictures --when-limited wait "${LONGER[@]}" "${MORE[@]}")
    code=$?
    was=$settled
    read -r settled spent left name <<< "$(standing)"
    # with 2 it would not start, and says why. Else a fault has ended some, and those go into the air again
    [ "$code" != 2 ] && [ "${left:-0}" -gt 0 ] && goes_on || break
    slots=$((slots > 1 ? slots - 1 : 1))  # it may have been one too many for the machine
    if [ "$settled" -gt "$was" ]; then
      idle=0
      say "$(clock)  $left of the tasks are left, and I go on with them, $slots at once"
      continue
    fi
    idle=$((idle + 1))
    if [ "$idle" -ge "$MOST_IDLE" ]; then
      say "$(clock)  With $idle tries in a row nothing has landed, so I leave it at that"
      break
    fi
    say "$(clock)  Nothing has landed with that. The service or the machine may need a while, so once more after ten waits of ${WAIT_S} s"
    a_while
  done
  kill "$reckoning" 2> /dev/null
  [ ! -e "$TEST/enough" ] || [ -e "$TEST/same-ends" ] || echo "you said that it is enough" > "$TEST/same-ends"
  for name in "$OUT"/same-[0-9]*/; do
    facts "$(basename "$name")" || say "TELL CLAUDE LATER: the recordings in $(basename "$name") could not be counted"
  done
  say "$(clock)  $(table "$OUT"/same-[0-9]*/)"
  read -r settled spent left name <<< "$(standing)"
  [ "${left:-1}" = 0 ]
}

# ── the check and the scored run, in parts ────────────────────────────────────────────────────────────────────
#
# A part is every Nth task of the run and a folder of its own, such as scored-4 for `scored 4 6`. queue.txt has those
# that this machine flies, one after another. What the runner says of them names tasks that nobody is to know before
# the scored run is over, so it goes to quiet/NAME.txt, and log.txt has numbers alone.

called() { if [ "$1" = check ]; then echo "the check"; else echo "the scored run"; fi; }

# one at a time: what changes the queue, and the moment in which a part begins.
locked() {
  (
    flock -w 30 9 || exit 1
    "$@"
  ) 9> "$TEST/queue.lock"
}

# count NAME: how many episodes that part has, how many have landed, how many of these without a fault, and how many
# are left. -1 are left where nothing of it is here yet.
count() {
  py - "$OUT/$1" << 'EOF'
import pathlib, sys
from roboglot_robolab.evalrun.experiment import Experiment
from roboglot_robolab.evalrun.ledger import CLOSED, fold, read

root = pathlib.Path(sys.argv[1])
if (root / "ledger.jsonl").exists():
    keys, flights = Experiment.load(root).keys, fold(read(root / "ledger.jsonl"))
    closed = [flights[key] for key in keys if key in flights and flights[key].state == CLOSED]
    print(len(keys), len(closed), sum(not one.fault for one in closed), len(keys) - len(closed))
else:
    print(0, 0, 0, -1)
EOF
}

# spent STAGE: what its parts on this machine have cost, with what those had cost that began on another one.
spent() {
  py - "$OUT" "$1" << 'EOF'
import pathlib, re, sys
from roboglot_robolab.evalrun.ledger import fold, read

its = [one for one in pathlib.Path(sys.argv[1]).glob(f"{sys.argv[2]}-*/ledger.jsonl") if re.fullmatch(r"[a-z]+-\d+", one.parent.name)]
print(f"{sum(flight.told.get('cost_usd') or 0 for one in its for flight in fold(read(one)).values()):.2f}")
EOF
}

# no_more STAGE: why no more flights of it are to be begun, or nothing and 1 where they are.
no_more() {
  local has may
  if [ -e "$TEST/enough" ]; then
    echo "you said that it is enough"
    return
  fi
  paid || return 1
  if [ "$1" = scored ]; then may=$(cat "$TEST/allow" 2> /dev/null || echo 0); else may=$(who MOST_USD); fi
  has=$(spent "$1")
  awk "BEGIN { exit !(${has:-0} >= ${may:-0}) }" || return 1
  echo "$(called "$1") has cost \$${has:-0} on this machine, and \$$may is the most that it may"
}

# watch STAGE NAME: while that part flies, has the runner begin no more once there is a reason.
watch() {
  local why
  while sleep "$LOOK_S" && kill -0 $$ 2> /dev/null; do
    [ ! -e "$OUT/$2/stop" ] && [ -e "$OUT/$2/ledger.jsonl" ] && why=$(no_more "$1") || continue
    touch "$OUT/$2/stop"
    say "$(clock)  No more flights are begun, since $why. What is in the air is finished"
  done
}

# awake STAGE: comes back once the LLM has answered a question that is no flight. Before a part begins nothing is in
# the air, so while the key is refused, the credits are used up or the service is busy, nothing can be lost.
awake() {
  local n=0 why='' was=- pause
  echo "$NOT_YET" > "$TEST/waits"  # where the service is busy, that question alone takes minutes
  until (names && probe "${MORE[@]}") > "$TEST/probe.txt" 2>&1; do
    n=$((n + 1))
    why=$(sed -n 's/^.*ended after [0-9.]* s: //p' "$TEST/probe.txt" | tail -n 1 | cut -c1-200)
    [ -n "$why" ] || why=$(grep -aE 'HTTP|roboglot-robolab:|limit' "$TEST/probe.txt" | tail -n 1 | cut -c1-200)
    echo "${why:-it says nothing that I know}" > "$TEST/waits"
    [ "$why" = "$was" ] || say "$(clock)  No flight is begun just now, since $(place) does not answer as it should: ${why:-$(tail -n 1 "$TEST/probe.txt" | cut -c1-200)}
       Nothing is in the air, and nothing is lost. I go on asking"
    was=$why
    # a busy service passes, and else somebody has to do something
    pause=$ASK_S
    [[ ! $why =~ 529|overloaded|rate_limit ]] || pause=$((ASK_S / 5))
    for _ in $(seq $((pause / 5 + 1))); do
      ! no_more "$1" > /dev/null || { rm -f "$TEST/waits"; return 1; }
      sleep 5
    done
  done
  rm -f "$TEST/waits"
  [ "$n" = 0 ] || say "$(clock)  It answers again"
}

# last_why NAME: the runner's last word on why it stopped, with no task's name in it.
last_why() {
  py - "$OUT/$1" "$TEST/quiet/$1.txt" << 'EOF'
import json, pathlib, sys
from roboglot_robolab.evalrun.ledger import read

root, said = map(pathlib.Path, sys.argv[1:])
lines = read(root / "ledger.jsonl") if (root / "ledger.jsonl").exists() else []
runs = [one for one in lines if one["event"] in ("runner", "runner_end")]
last = [one for one in said.read_text("utf-8", "replace").splitlines() if one.strip()] if said.exists() else []
if runs and runs[-1]["event"] == "runner_end":
    why = runs[-1].get("why") or "it gave no reason"
elif runs:
    why = "the runner ended without a word, as where the memory is used up"
else:
    why = last[-1] if last else "it said nothing"
frozen = root / "experiment.json"
tasks = json.loads(frozen.read_text("utf-8"))["frozen"] if frozen.exists() else {}
names = {*tasks.get("tasks", []), *(tasks.get("part") or {}).get("whole", [])}
for name in sorted(names, key=len, reverse=True):
    why = why.replace(name, "a task")
print(" ".join(why.split())[:400])
EOF
}

# fly_part STAGE K N: flies that part until it is whole. 3 is that no more was to be begun, and 4 that it stopped
# twice with hardly a good flight between, so that somebody has to look. Whatever was flown until then counts as it
# landed, and nothing of it is flown again.
fly_part() {
  local stage=$1 k=$2 n=$3 name=$1-$2 slots code asked flown good left marked why watching brakes=0
  slots=$(at_once)
  read -r asked flown good left <<< "$(count "$name")"
  marked=$good
  if [ "$left" = 0 ]; then return 0; fi
  title "$(called "$stage"), part $k of $n, $slots flights at once$([ "$flown" = 0 ] || echo ". $flown of its $asked episodes have landed before")"
  while :; do
    if why=$(no_more "$stage"); then
      say "$(clock)  Part $k begins no flight, since $why"
      return 3
    fi
    awake "$stage" || return 3
    rm -f "$OUT/$name/stop"
    watch "$stage" "$name" &
    watching=$!
    (names && SLOTS=$slots && "$stage" "$k" "$n" "${LONGER[@]}" "${MORE[@]}") >> "$TEST/quiet/$name.txt" 2>&1
    code=$?
    kill "$watching" 2> /dev/null
    wait "$watching" 2> /dev/null
    read -r asked flown good left <<< "$(count "$name")"
    if [ "$left" = 0 ]; then
      say "$(clock)  Part $k of $n is flown: $asked episodes$([ "$good" = "$asked" ] || echo ", $((asked - good)) of them ended by a fault that was not the LLM's. They count as they landed")"
      return 0
    fi
    ! no_more "$stage" > /dev/null || return 3
    why=$(last_why "$name")
    [ $((good - marked)) -lt "$WELL" ] || brakes=0
    marked=$good
    brakes=$((brakes + 1))
    if [ "$brakes" -gt 1 ]; then
      echo "$why" > "$TEST/stuck/$name"
      say "$(clock)  PART $k OF $n NEEDS SOMEBODY. It has $flown of its ${asked/#0/?} episodes, and stopped twice with code $code: $why"
      return 4
    fi
    slots=$((slots > 1 ? slots - 1 : 1))
    say "$(clock)  Part $k of $n stopped with code $code: $why. Once more by myself, $slots at once"
    sleep "$WAIT_S"
  done
}

# next: the first part in the queue that is neither flown nor stuck. From then on no other machine gets it.
next() {
  local stage k n
  while read -r stage k n; do
    [ ! -e "$TEST/flown/$stage-$k" ] && [ ! -e "$TEST/stuck/$stage-$k" ] || continue
    touch "$TEST/begun/$stage-$k"
    echo "$stage $k $n"
    return
  done < "$TEST/queue.txt"
}

# the_list: the names of RoboLab's tasks, as it tells them. The package has a sum of them, and no name.
the_list() {
  local tasks robolab
  tasks=$(who TASKS) robolab=$(who ROBOLAB)
  [ ! -s "$tasks" ] || return 0
  (cd "$BOX/roboglot" && py bridge/robolab/run.py --list-tasks --robolab "$robolab") > "$tasks.new" 2> "$TEST/list.txt" \
    && mv "$tasks.new" "$tasks" || return 1
  py - "$tasks" << 'EOF'
import sys
from roboglot_robolab.evalrun.pack import TASKS, TASKS_SHA256, names_hash

names = open(sys.argv[1], encoding="utf-8").read().split()
right = len(names) == TASKS and names_hash(sorted(names)) == TASKS_SHA256
print(f"  {'ok  ' if right else 'NO  '}  RoboLab lists {len(names)} tasks, and they are{'' if right else ' not'} the benchmark's {TASKS}")
sys.exit(not right)
EOF
}

# parts: flies what the queue has, one after another, and what it gets meanwhile. Comes back with how that ended.
parts() {
  local stage k n
  touch "$TEST/in-parts"
  while read -r stage k n <<< "$(locked next)" && [ -n "$stage" ]; do
    part list "The list of RoboLab's tasks. Seconds" the_list
    fly_part "$stage" "$k" "$n"
    case $? in
      0) touch "$TEST/flown/$stage-$k" ;;
      3) if [ -e "$TEST/enough" ]; then over enough; else over money; fi ;;
      *) ;;  # it stands in stuck/, and the next one is flown
    esac
  done
  [ -z "$(ls "$TEST/stuck")" ] || over stuck
}

work() {
  echo $$ > "$TEST/pid"
  mkdir -p "$DONE" "$OUT" "$BOX/logs" "$TEST"/{quiet,flown,stuck,begun}
  touch "$TEST/queue.txt"
  rm -f "$TEST/in-parts" "$TEST/waits"
  # shellcheck disable=SC1090
  . <(grep -E '^(COMMIT|MOVEMENTS)=' "$BOX/names.sh")
  rehearsal
  beat &
  BEATING=$!
  trap 'kill "$BEATING" 2> /dev/null' EXIT
  say "$(date '+%d %B, %H:%M') on $(uname -n), Roboglot ${COMMIT:0:8}"
  say "$( (names && pilot) 2>&1)"

  # another version than the one that is here, as after something was mended: then that part is done anew
  [ "$(cat "$DONE/code" 2> /dev/null)" = "$COMMIT" ] || rm -f "$DONE/code"
  part machine "1 of 9: is this machine good enough? Seconds" machine
  part code "2 of 9: our code. 2 to 5 minutes" code
  echo "$COMMIT" > "$DONE/code"
  asked
  [ -e "$DONE/simulator" ] || small_world
  part card "4 of 9: the card, seen from inside a container. 2 to 6 minutes" card
  [ -e "$DONE/smoke" ] || title "YOUR PART IS DONE. The rest needs nobody and takes one and a half to three hours.
You may close this window and switch off the PC. The machine goes on, and the same command brings you back."
  part simulator "5 of 9: the simulator is downloaded and put together. 30 to 90 minutes, mostly in silence" simulator
  part smoke "6 of 9: RoboLab's own smallest episode. 5 to 30 minutes" smoke
  part gate "7 of 9: the arm moves by itself, without an LLM. 8 to 15 minutes" gate
  [ -e "$DONE/key" ] || asked
  part flight "8 of 9: the LLM flies $TASK once. 10 to 25 minutes, and longer while the service is busy" flight
  part pack "9 of 9: the result is packed as for the leaderboard. A minute" packing
  for _ in $(seq 60); do  # the flight in the small world may not still run when this ends
    pgrep -f "$OUT/world" > /dev/null || break
    sleep 10
  done
  part start "What the first flight's recording says" held_against
  [ -e "$TEST/told-ready" ] || title "THE SET-UP IS DONE, and the first task was flown. $(result first)"
  touch "$TEST/told-ready"
  if [ -e "$TEST/same" ]; then
    SAME=$(wc -l < "$BOX/same-tasks.txt")
    part same "The $SAME tasks that were flown before, in Isaac Sim and in my own simulator. 4 to 8 hours, and nobody has to watch" the_same
  fi
  parts
  over ready
}

# What a restart of the machine ends goes on by itself with this, also while the PC is off.
after_restarts() {
  local unit=/etc/systemd/system/full-run.service
  [ ! -s "$unit" ] && command -v systemctl > /dev/null || return 0
  sudo tee "$unit" > /dev/null << EOF
[Unit]
Description=goes on with the flights after the machine has started anew
After=network-online.target docker.service
Wants=network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
KillMode=process
User=$(id -un)
ExecStart=/bin/bash $SELF start --after-restart

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload && sudo systemctl enable --quiet full-run.service 2> /dev/null
}

is_part() { [[ ${1-} =~ ^(check|scored)-[1-9][0-9]?$ ]]; }
one_to_give() {
  if [ -e "$TEST/begun/$1" ] || [ -e "$OUT/$1" ]; then
    echo begun
  else
    grep -v "^${1%-*} ${1##*-} " "$TEST/queue.txt" > "$TEST/queue.new"
    mv "$TEST/queue.new" "$TEST/queue.txt" && echo given
  fi
}
more_parts() {
  local stage k n
  while read -r stage k n; do
    [[ "$stage $k $n" =~ ^(check|scored)\ [1-9][0-9]?\ [1-9][0-9]?$ ]] || continue
    grep -qx "$stage $k $n" "$TEST/queue.txt" || echo "$stage $k $n" >> "$TEST/queue.txt"
  done
  cat "$TEST/queue.txt"
}
# What is in a folder of a flight's own but its videos and recordings, or all of that alone.
VIDEOS=(-name '*.mp4' -o -name '*.hdf5' -o -size +20M)
BESIDE=(! -name '*.lock' ! -name '*.tmp' ! -name stop)
# folder NAME: where that is, as the PC asks for it: an experiment, or the papers of this machine itself.
in_output() { [[ ${1-} =~ ^(first|same|check|scored)(-[0-9]+)?$ ]] && [ -d "$OUT/$1" ]; }

COMMAND=${1:-help}
[ $# -eq 0 ] || shift
case $COMMAND in
  start)
    mkdir -p "$TEST"
    [[ " $* " != *" --same "* ]] || touch "$TEST/same"
    [[ " $* " != *" --no-same "* ]] || rm -f "$TEST/same"
    if running; then
      echo "it is at work already"
      exit
    fi
    if [[ " $* " == *" --after-restart "* ]]; then
      # only what was at work goes on by itself
      [ -s "$TEST/pid" ] && [ ! -s "$TEST/over" ] || exit 0
      printf '\n%s  The machine has started anew, and I go on by myself\n' "$(clock)" >> "$LOG"
    else
      [[ " $* " != *" --accept-isaac-licence "* ]] || touch "$TEST/licence"
      rm -f "$TEST/enough" "$TEST"/stuck/*
      after_restarts
    fi
    rm -f "$TEST/pid" "$TEST/over"
    setsid nohup bash "$SELF" work >> "$LOG" 2>&1 < /dev/null &
    for _ in $(seq 50); do
      [ ! -s "$TEST/pid" ] || break
      sleep 0.2
    done
    [ -s "$TEST/pid" ] && echo "it is at work"
    ;;
  work)
    [ ! -e "$TEST/licence" ] || LICENCE=(--accept-isaac-licence)
    work
    ;;
  follow)
    if running; then tail -c "+$((${1:-0} + 1))" -s 2 -f --pid="$(cat "$TEST/pid")" "$LOG"
    else tail -c "+$((${1:-0} + 1))" "$LOG" 2> /dev/null; fi
    ;;
  log) tail -c "+$((${1:-0} + 1))" "$LOG" 2> /dev/null ;;
  state)
    if running; then echo running
    elif [ -s "$TEST/over" ]; then cat "$TEST/over"
    elif [ -s "$LOG" ]; then echo "stopped by itself"
    else echo none; fi
    ;;
  tell)
    echo "state $(bash "$SELF" state)"
    echo "commit $(sed -n 's/^COMMIT=\([0-9a-f]*\).*/\1/p' "$BOX/names.sh" 2> /dev/null)"
    echo "has $(cat "$DONE/code" 2> /dev/null)"
    echo "flies $(flies)"
    echo "allow $(cat "$TEST/allow" 2> /dev/null || echo 0)"
    echo "disk $(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)"
    echo "log $(stat -c %s "$LOG" 2> /dev/null || echo 0)"
    echo "time $(date +%s)"
    [ ! -e "$TEST/told-ready" ] || echo "set-up done"
    [ ! -e "$TEST/enough" ] || echo "enough asked"
    if [ -e "$DONE/same" ]; then echo "same in"; elif [ -e "$TEST/same" ]; then echo "same asked"; fi
    if [ -s "$TEST/waits" ]; then
      [ "$(cat "$TEST/waits")" = "$NOT_YET" ] && [ $(($(date +%s) - $(stat -c %Y "$TEST/waits"))) -lt 60 ] \
        || echo "waits $(head -n 1 "$TEST/waits")"
    fi
    sed 's/^/queue /' "$TEST/queue.txt" 2> /dev/null
    for one in flown stuck begun; do
      for name in "$TEST/$one"/*; do [ ! -e "$name" ] || echo "$one $(basename "$name") $(head -n 1 "$name")"; done
    done
    for name in "$OUT"/*/ledger.jsonl; do
      name=$(basename "$(dirname "$name")")
      ! in_output "$name" || echo "folder $name $(stat -c %s "$OUT/$name/ledger.jsonl")"
    done
    ;;
  again)
    if running; then
      echo "it is at work. Wait until it is over"
      exit 1
    fi
    [ ! -e "$OUT/first" ] || aside first
    rm -f "$DONE/flight" "$DONE/pack" "$DONE/start" "$TEST/over" "$TEST/told-ready"
    echo "the flight before is put aside, and the next start flies once more"
    ;;
  enough)
    touch "$TEST/enough"
    echo "no more flights are begun, and what is in the air is finished"
    ;;
  queue)
    mkdir -p "$TEST"
    touch "$TEST/queue.txt"
    locked more_parts
    ;;
  give)
    is_part "${1-}" || exit 1
    locked one_to_give "$1"
    ;;
  take)
    is_part "${1-}" || exit 1
    if [ -e "$OUT/$1" ]; then
      echo "it is here already"
      exit
    fi
    rm -rf "$TEST/coming" && mkdir -p "$TEST/coming" "$OUT"
    cat > "$TEST/coming.tar.gz" && gzip -t "$TEST/coming.tar.gz" && tar -xzf "$TEST/coming.tar.gz" -C "$TEST/coming" \
      && [ -s "$TEST/coming/$1/ledger.jsonl" ] && [ -s "$TEST/coming/$1/experiment.json" ] \
      && mv "$TEST/coming/$1" "$OUT/$1" && echo "it is here"
    ;;
  leave)
    if running; then
      echo "it is at work"
      exit 1
    fi
    for name in "$@"; do
      is_part "$name" || continue
      [ ! -e "$OUT/$name" ] || mv "$OUT/$name" "$OUT/$name-left-to-another"
      rm -f "$TEST"/{flown,stuck,begun}/"$name"
      locked one_to_give "$name"
    done
    ;;
  allow)
    [[ ${1-} =~ ^[0-9]+(\.[0-9]+)?$ ]] || exit 1
    echo "$1" > "$TEST/allow.new" && mv "$TEST/allow.new" "$TEST/allow" && cat "$TEST/allow"
    ;;
  settings)
    [[ "${1-} ${2-} ${3-}" =~ ^(check|scored)\ [1-9][0-9]?\ [1-9][0-9]?$ ]] || exit 1
    mkdir -p "$TEST/asked"
    the_list >&2 || exit 1
    # into a folder that is not there, so it is asked as for a new one
    (names && OUT=$TEST/asked && "$1" "$2" "$3" --dry-run "${MORE[@]}")
    ;;
  small)
    # all of a flight that is not its videos, as it is at one moment: the ledger is read first, and if it has grown
    # before the rest was read, all is read again. So no line of it speaks of what is not in here
    [[ ${2-} =~ ^[0-9]+$ ]] || exit 1
    made=$TEST/small.$$
    trap 'rm -f "$made"' EXIT
    if [ "${1-}" = papers ]; then
      now=$(date +%s)
      cd "$BOX" && find logs full-run output/gate-1.md names.sh same-tasks.txt -type f ! -name 'small.*' ! -name 'coming*' \
        -size -20M -newermt "@$2" -print0 2> /dev/null | tar --null --ignore-failed-read --no-recursion -T - -czf "$made" 2> /dev/null
      [ -s "$made" ] && echo "$now 0" && cat "$made"
      exit
    fi
    in_output "${1-}" && cd "$OUT" || exit 1
    for _ in 1 2 3 4 5 6; do
      now=$(date +%s) size=$(stat -c %s "$1/ledger.jsonl") || exit 1
      {
        printf '%s\0' "$1/ledger.jsonl" "$1/experiment.json"  # these two first: the PC counts by them
        find "$1" -type f \( -name pilot.md -o -name contract.glot -o -name episode_results.jsonl \) -print0
        find "$1" -type f ! \( "${VIDEOS[@]}" \) "${BESIDE[@]}" ! -name ledger.jsonl ! -name experiment.json ! -name pilot.md \
          ! -name contract.glot ! -name episode_results.jsonl -newermt "@$2" -print0
      } | tar --null --ignore-failed-read --no-recursion -T - -czf "$made" 2> /dev/null
      [ "$(stat -c %s "$1/ledger.jsonl")" != "$size" ] || break
      size=''
      sleep 1
    done
    [ -n "$size" ] && [ -s "$made" ] && echo "$now $size" && cat "$made"
    ;;
  big)
    # its videos and recordings, each with its size. What was written to within the last minute may not be whole yet
    in_output "${1-}" && cd "$OUT" && find "$1" -type f \( "${VIDEOS[@]}" \) "${BESIDE[@]}" ! -newermt '-60 seconds' \
      -printf '%T@ %s %p\n' | sort -n | cut -d' ' -f2-
    ;;
  files) cd "$OUT" && tar --no-recursion --verbatim-files-from --ignore-failed-read -T - -cf - 2> /dev/null ;;
  sums)
    # its last line says how many there are, so that a list which breaks off on its way is no whole one
    in_output "${1-}" && cd "$OUT" && find "$1" -type f "${BESIDE[@]}" -print0 | sort -z | xargs -0 -r sha256sum \
      | awk '{ print } END { print "all " NR }'
    ;;
  *) sed -n '2,/^set -/ { /^#/ s/^# \{0,1\}//p }' "$SELF" ;;
esac
