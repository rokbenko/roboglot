#!/usr/bin/env bash
# What the rented machine does by itself in the first test: it sets itself up, asks the LLM for one
# word, lets the arm move without it, has it fly one practice task once, and packs the result. Which
# LLM that is stands in names.sh. Asked for the comparison, it then flies the tasks of same-tasks.txt,
# which the same LLM has flown in Claude's own simulator from the same starts.
#
#   bash first-test-box.sh start [--accept-isaac-licence] [--compare]
#                            begins, or goes on where it stopped. It works on its own from then on.
#                            What was asked for once is flown, also where a later start does not say it
#   bash first-test-box.sh follow N    what it says, from byte N on, until it is over
#   bash first-test-box.sh state       one line: none, running, worked, compared, or stopped and at which part
#   bash first-test-box.sh again       puts the flight aside, so that `start` flies once more
#   bash first-test-box.sh enough      the comparison ends once the flights in the air are over
#   bash first-test-box.sh small       the comparison's table and its small records, as a tar.gz
#
# first-test.sh on the PC sends this file here and calls it, so nobody has to type any of this. What
# went well is not done a second time.
set -uo pipefail

BOX=$HOME/robolab-run
OUT=$BOX/output
TEST=$BOX/first-test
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
PATIENCE=(--max-wait-hours 1)  # so long a flight waits for a busy or silent Nebius, and not the six hours of a scored run
BUSY_TRIES=2 BUSY_S=120        # so often it asks a busy Nebius for the one word, and so long it waits between two
SEED=7700                      # the starts that were flown in Claude's own simulator. The first flight has its own there too
MOST_AT_ONCE=3                 # flights of the comparison, where the card, the memory and the processors carry them
CORES_EACH=4                   # processors for each of them
MOST_HOURS=30                  # and after so many hours it begins no more of them, whatever they have come to
LOOK_S=60                      # so often it looks whether one has landed, and what all of them have cost
LONGER=(--max-wait-hours 3)    # nobody waits beside the comparison, so a busy Nebius is waited for longer
MOST_IDLE=6                    # and after so many tries in a row with which nothing landed it gives up
REHEARSAL=/etc/roboglot-rehearsal.env  # a rehearsal without a card names other tasks and another engine in it
LICENCE=()

clock() { date +%H:%M; }
say() { printf '%s\n' "$*"; }
title() { printf '\n######## %s  %s\n' "$(clock)" "$*"; }

# names: what flies, and the words first, probe, status and packed. It changes the shell that calls it,
# so it is called in a subshell alone.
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

running() {
  local pid
  pid=$(cat "$TEST/pid" 2> /dev/null) || return 1
  [ -n "$pid" ] && grep -qa first-test-box "/proc/$pid/cmdline" 2> /dev/null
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
    key) say "The LLM did not answer at Nebius, and the lines above say why.
  HTTP 401 or 403: the key is wrong. Make a new one at https://tokenfactory.nebius.com, put it where the old one
    stood, and type the same command on your PC once more. It goes on from here.
  HTTP 402 or 429, or a word on billing: look at the account's balance there.
  Anything else: copy the lines to Claude." ;;
    flight) say "Do the lines above name HTTP 529, or the word overloaded? Then Nebius was too busy for more than an hour, and nothing
is wrong here. Type the same command on your PC once more, best in the morning, or with the other LLM. For anything
else copy what stands above, from the last line with ######## on, to Claude, and leave the machine on until Claude has
answered. The same command goes on from here, and does nothing twice that went well." ;;
    code | card | simulator) say "This part is mostly downloads, and one of them may have broken off. Type the same command on your PC once more. It
goes on from here, and does nothing twice that went well. If it stops here again, copy what stands above, from the last
line with ######## on, to Claude, and leave the machine on until Claude has answered." ;;
    same) say "The comparison is not whole$(sed 's/^/, since /' "$TEST/same-ends" 2> /dev/null). What has landed is in the table all the same.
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
# It says as well when neither the disk nor the logs have moved for long, as where a download hangs.
beat() {
  local newest last used disk=-99 logs='' moved=$SECONDS now quiet=$QUIET_S hangs=$HANGS_MIN
  while sleep 20; do
    # the comparison says something whenever a flight lands, and may wait for a busy Nebius for hours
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

machine() { setup check; }

code() {
  if ! command -v git > /dev/null || ! command -v curl > /dev/null; then
    sudo apt-get -o DPkg::Lock::Timeout=600 update -qq
    sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a \
      apt-get -o DPkg::Lock::Timeout=600 install -y -qq git curl ca-certificates > /dev/null || return 1
  fi
  tries 3 setup roboglot --commit "$COMMIT" --movements "$MOVEMENTS"
}

# Where Nebius is busy it says so with HTTP 529. That passes, and has taken 17 minutes here before. The
# set-up does not wait for it, since it takes an hour or more: the word is asked for again before the flight.
key() {
  local n
  BUSY=''
  for n in $(seq "$BUSY_TRIES"); do
    [ "$n" = 1 ] || sleep "$BUSY_S"
    (names && right && probe "${MORE[@]}") 2>&1 | tee "$TEST/key.txt"
    [ "${PIPESTATUS[0]}" != 0 ] || return 0
    grep -q overloaded "$TEST/key.txt" || return 1
    say "$(clock)  Nebius is busy just now, and nothing is wrong here"
  done
  BUSY=yes
  say "$(clock)  I go on without its word. It is asked again before the flight, and that waits for it for up to an hour"
}
# asked: the word of the LLM that flies, unless it has given it before.
asked() {
  [ "$(cat "$DONE/key" 2> /dev/null)" = "$(flies)" ] || rm -f "$DONE/key"  # another LLM is asked anew
  part key "3 of 9: the LLM at Nebius, asked for one word. A minute, or ten while Nebius is busy" key
  if [ -n "${BUSY-}" ]; then rm -f "$DONE/key"; else flies > "$DONE/key"; fi
}
flies() { (names && echo "$LLM"); }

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
# many flights the comparison has at once goes by it.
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

# What it says is kept, and stops nothing: this test is for finding out.
gate() {
  local n=1
  while [ -e "$OUT/ten-$n" ]; do n=$((n + 1)); done
  (names && python -m roboglot_robolab.gate0 "${GATE[@]}" --out "$OUT/ten-$n") 2>&1 | tee "$TEST/gate.txt"
  case $(tail -n 1 "$TEST/gate.txt") in
    GOOD) say "The simulator is as our code takes it to be." ;;
    LOOK) say "Something is not as our code takes it to be. Claude has to read the lines above. The flight goes on all the
same, since this test asks whether everything holds together." ;;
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
  "$BOX/roboglot/.venv/bin/python" - "$OUT/$1" << 'EOF'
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
    said.append(f"${cost:.2f} by Nebius's list prices")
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

# ── the comparison with Claude's own simulator ────────────────────────────────────────────────────────────

py() { "$BOX/roboglot/.venv/bin/python" "$@"; }

# table FOLDER...: both simulators side by side, and one line of it for the log.
table() { py "$BOX/isaac-vs-mine.py" --mine "$BOX/mine-35.json" --out "$OUT/isaac-vs-mine.md" "$@"; }

# facts NAME: where everything stood, and what came of each grip, out of RoboLab's own recordings of that flight.
facts() {
  bash "$SETUP" python "$OUT/facts.py" --out "$OUT/$1/facts.json" "$OUT/$1" < /dev/null 2>&1 | tail -n 5
  [ -s "$OUT/$1/facts.json" ]
}

# How the first flight's start compares, before 35 of them are flown: the same task has flown from it over there.
held_against() {
  [ -s "$BOX/isaac-vs-mine.py" ] || return 0
  if facts first; then
    py "$BOX/isaac-vs-mine.py" --mine "$BOX/mine-35.json" --out "$TEST/first-vs-mine.md" --start "$OUT/first"
  else
    say "TELL CLAUDE LATER: RoboLab's recording of this flight could not be counted. The flight itself is as good as before"
  fi
}

# standing: how many of the tasks are settled, what all of them have cost, how many are left, and the folder
# that they go into: the newest one while it has flights left, and else a new one for what a fault has ended.
# The tasks that are left stand in same-left.txt then.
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

# reckon: while they fly, a line for the log whenever one has landed, the table anew, and an end where the sum or
# the hours are used up. What is in the air is finished even then.
reckon() {
  local was=0 settled spent left name why most
  most=$( (names && echo "${MOST_USD:-60}") 2> /dev/null)
  while sleep "$LOOK_S" && kill -0 $$ 2> /dev/null; do
    read -r settled spent left name <<< "$(standing)"
    [ -n "$name" ] && [ -e "$OUT/$name" ] || continue
    why=''
    [ ! -e "$TEST/enough" ] || why="you said that it is enough"
    [ "$(hours_since "$TEST/same-began")" -lt "$MOST_HOURS" ] || why="it has flown for $MOST_HOURS hours"
    ! awk "BEGIN { exit !(${spent:-0} >= $most) }" || why="it has cost \$$spent at Nebius, and \$$most is the most that it may"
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

comparison() {
  local settled spent left name slots code reckoning was idle=0 card=0 ram=0
  if ! grep -q "\"llm\":\"$(flies)\"" "$BOX/mine-35.json"; then
    say "Only the LLM that has flown in Claude's own simulator can be compared, and that is not $(flies)"
    return 1
  fi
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
    (names && SLOTS=$slots && same "$name" --keep-pictures "${LONGER[@]}" "${MORE[@]}")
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
    say "$(clock)  Nothing has landed with that. Nebius or the machine may need a while, so once more after ten waits of ${WAIT_S} s"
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

work() {
  echo $$ > "$TEST/pid"
  mkdir -p "$DONE" "$OUT" "$BOX/logs"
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
  part flight "8 of 9: the LLM flies $TASK once. 10 to 25 minutes, and longer while Nebius is busy" flight
  part pack "9 of 9: the result is packed as for the leaderboard. A minute" packing
  for _ in $(seq 60); do  # the flight in the small world may not still run when this ends
    pgrep -f "$OUT/world" > /dev/null || break
    sleep 10
  done
  part start "What the first flight's recording says" held_against
  if [ -e "$TEST/compare" ]; then
    say "$(clock)  THE TEST WORKED. $(result first)"
    part same "The comparison: the $(wc -l < "$BOX/same-tasks.txt") tasks that were flown in Claude's own simulator. 5 to 16 hours, and nobody has to watch" comparison
    title "THE COMPARISON IS IN"
    say "$(table "$OUT"/same-[0-9]*/)"
    over compared
  fi
  title "THE TEST WORKED"
  say "The LLM has flown one task on this machine, from the simulator down to the packed result."
  say "  $(result first)"
  say "One flight does not say how good it is. A task that was not done and got packed is a test that worked."
  over worked
}

COMMAND=${1:-help}
[ $# -eq 0 ] || shift
case $COMMAND in
  start)
    mkdir -p "$TEST"
    if [[ " $* " == *" --compare "* ]]; then
      touch "$TEST/compare"
      rm -f "$TEST/enough"
    fi
    if running; then
      echo "it is at work already"
      exit
    fi
    rm -f "$TEST/pid" "$TEST/over"
    setsid nohup bash "$SELF" work "$@" >> "$LOG" 2>&1 < /dev/null &
    for _ in $(seq 50); do
      [ ! -s "$TEST/pid" ] || break
      sleep 0.2
    done
    [ -s "$TEST/pid" ] && echo "it is at work"
    ;;
  work)
    [[ " $* " != *" --accept-isaac-licence "* ]] || LICENCE=(--accept-isaac-licence)
    work
    ;;
  follow)
    if running; then tail -c "+$((${1:-0} + 1))" -s 2 -f --pid="$(cat "$TEST/pid")" "$LOG"
    else tail -c "+$((${1:-0} + 1))" "$LOG" 2> /dev/null; fi
    ;;
  state)
    if running; then echo running
    elif [ -s "$TEST/over" ]; then cat "$TEST/over"
    elif [ -s "$LOG" ]; then echo "stopped by itself"
    else echo none; fi
    ;;
  again)
    if running; then
      echo "it is at work. Wait until it is over"
      exit 1
    fi
    [ ! -e "$OUT/first" ] || aside first
    rm -f "$DONE/flight" "$DONE/pack" "$DONE/start" "$TEST/over"
    echo "the flight before is put aside, and the next start flies once more"
    ;;
  enough)
    touch "$TEST/enough"
    echo "no more flights of the comparison are begun, and what is in the air is finished"
    ;;
  small)
    cd "$BOX" && find output/isaac-vs-mine.md output/same-[0-9]* same-tasks.txt first-test \
      \( -name 'isaac-vs-mine.md' -o -name '*.jsonl' -o -name '*.json' -o -name '*.txt' \) \
      -type f -size -20M 2> /dev/null | tar -czf - --ignore-failed-read -T - 2> /dev/null
    ;;
  *) sed -n '2,/^set -/ { /^#/ s/^# \{0,1\}//p }' "$SELF" ;;
esac
