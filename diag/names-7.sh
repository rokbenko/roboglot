
COMMIT=f6dfcadbedfa12f8136161f428c650ac981e6147
MOVEMENTS=19

[ ! -t 0 ] || stty -ixon

PATH=$HOME/robolab-run/roboglot/.venv/bin:$HOME/.local/bin:$PATH
OUT=$HOME/robolab-run/output
TASKS=$HOME/robolab-run/tasks.txt
ROBOLAB=$HOME/robolab-run/RoboLab
ENGINE="bash $HOME/setup_box.sh python /workspace/roboglot/bridge/robolab/run.py"
AIR=/tmp/a

S=20261222
NOISE=0.1
SPACE=joint
SLOTS=2
MOST_USD=60

PILOT=${PILOT:-kimi}
LLM=
EFFORT=high

own() {
  case ${1-} in
    kimi) echo moonshotai/Kimi-K3.1-Pro ;;
    nemotron) echo nvidia/Nemotron-3.5-Super-VL ;;
    claude) echo claude-opus-5-6 ;;
    *) echo "PILOT is kimi, nemotron or claude, and '${1-}' is none of them" >&2; return 1 ;;
  esac
}

sign_in() {
  local file=claude
  [ "$PILOT" = claude ] || file=nebius
  set -a
  [ ! -s ~/.config/robolab-run/$file.env ] || . ~/.config/robolab-run/$file.env
  set +a
}

pilot() {
  if [ "$PILOT" = claude ]; then
    echo "Claude flies: $LLM at effort $EFFORT, in Claude Code, by the subscription." \
      "$([ -n "${CLAUDE_CODE_OAUTH_TOKEN-}" ] && echo "Its token is here" \
        || echo "Its token is NOT here yet: bash ~/setup_box.sh token")" >&2
  else
    echo "$LLM flies at effort $EFFORT, on Nebius Token Factory, paid by the token." \
      "$([ -n "${NEBIUS_API_KEY-}" ] && echo "Its key is here" \
        || echo "Its key is NOT here yet: bash ~/setup_box.sh key")" >&2
  fi
}

: "${LLM:=$(own "$PILOT")}"
PILOT_HERE=$PILOT LLM_HERE=$LLM
[ -z "$LLM" ] || { sign_in; pilot; }

by_pilot() {
  local its LLM=$LLM pays=()
  local -x NEBIUS_API_KEY=${NEBIUS_API_KEY-} CLAUDE_CODE_OAUTH_TOKEN=${CLAUDE_CODE_OAUTH_TOKEN-}
  its=$(own "$PILOT") || return 1
  [ "$PILOT" = "$PILOT_HERE" ] || [ "$LLM" != "$LLM_HERE" ] || LLM=$its
  if [ "$PILOT" = claude ]; then NEBIUS_API_KEY=''
  else CLAUDE_CODE_OAUTH_TOKEN='' pays=(--billing nebius); fi
  sign_in
  pilot
  roboglot-robolab "$1" --llm "$LLM" --effort "$EFFORT" "${pays[@]}" "${@:2}"
}

right() {
  if [ -z "$COMMIT" ] || [ -z "$MOVEMENTS" ]; then
    echo "names.sh does not say what flies: Claude fills in COMMIT and MOVEMENTS" >&2
    return 1
  fi
  bash ~/setup_box.sh version --commit "$COMMIT" --movements "$MOVEMENTS" "$@" >&2
}

bring() {
  bash ~/setup_box.sh roboglot --commit "${1:?all 40 digits of the commit}" \
    --movements "${2:?how many movements}" || return 1
  sed -i -e "s/^COMMIT=[0-9a-f]*/COMMIT=$1/" -e "s/^MOVEMENTS=[0-9]*/MOVEMENTS=$2/" \
    ~/robolab-run/names.sh
  . ~/robolab-run/names.sh
}

now() {
  if ! grep -q "^$1=" ~/robolab-run/names.sh || [[ ! ${2-} =~ ^[A-Za-z0-9_./-]+$ ]]; then
    echo "say one of the names in names.sh and what it is from now on, such as: now SLOTS 3" >&2
    return 1
  fi
  if [ "$1" = PILOT ]; then
    own "$2" > /dev/null || return 1
    sed -i "s|^LLM=[^ ]*|LLM=|" ~/robolab-run/names.sh
  fi
  sed -i "s|^$1=[^ ]*|$1=$2|" ~/robolab-run/names.sh
  . ~/robolab-run/names.sh
  echo "$1 is ${!1} from now on"
}

fly() {
  if [[ " ${*:2} " == *" --practice "* ]]; then right || return 1
  else right --scored || return 1; fi
  by_pilot run "$OUT/$1" --engine "$ENGINE" \
    --robolab "$ROBOLAB" --tasks-file "$TASKS" --action-space "$SPACE" --slots "$SLOTS" \
    --air "$AIR" "${@:2}"
  local code=$?
  echo "exit $code" >&2
  return "$code"
}

first() {
  echo "$FIRST" > ~/robolab-run/first.txt
  TASKS=~/robolab-run/first.txt fly first --practice --slots 1 --max-sessions 1 --keep-pictures \
    --episodes 1 --init-pose-noise "$NOISE" "$@"
}
practice() {
  fly "${1:?which name}" --practice --max-sessions 45 --task-shuffle-seed "$S" --task-draw 40 \
    --episodes 1 --init-pose-noise "$NOISE" "${@:2}"
}
same() {
  TASKS=$HOME/robolab-run/${1:?which name}.txt fly "$1" --practice --seed 7700 --max-sessions 45 --episodes 1 \
    --init-pose-noise "$NOISE" "${@:2}"
}
check() {
  fly "check-${1:?which part}" --part "$1/${2:?of how many parts}" --practice --max-sessions 9999 \
    --when-limited wait --task-shuffle-seed "$S" --task-draw 24 --task-draw-skip 40 --episodes 1 \
    --init-pose-noise "$NOISE" "${@:3}"
}
scored() {
  fly "scored-${1:?which part}" --part "$1/${2:?of how many parts}" --when-limited wait --episodes 10 \
    --default-layouts --max-sessions 9999 "${@:3}"
}

probe() { by_pilot probe "$@"; }

status() { roboglot-robolab status "$OUT/$1" "${@:2}"; }

packed() {
  local card
  card=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits \
    | awk -F', *' 'NR == 1 { sub(/^NVIDIA /, "", $1); printf "1x %s %.0f GB", $1, $2 / 1024 }')
  roboglot-robolab pack "$OUT/${1:?which flight}" "$OUT/$1-packed" --sim-gpu "$card" \
    --isaac-version "IsaacLab 2.2 / IsaacSim 5.0" "${@:2}"
}

PORT=8795
FIRST=FoodPacking2BoxesTask

engine() {
  right || return 1
  mkdir -p "$OUT/$1"
  bash ~/setup_box.sh python /workspace/roboglot/bridge/robolab/run.py --port "$PORT" \
    --task "$FIRST" --num-runs 2 --init-pose-noise "$NOISE" --action-space "$SPACE" \
    --output-dir "$OUT/$1" --farend-log "$OUT/$1/farend.jsonl" 2>&1 \
    | tee "$HOME/robolab-run/logs/$1.log"
}

gate0() {
  python -m roboglot_robolab.gate0 --address "127.0.0.1:$PORT" \
    --out "$HOME/robolab-run/gate0/$1" "${@:2}"
}

slides() { bash ~/setup_box.sh python "$OUT/slide.py" "$OUT/$1"; }

look() {
  mkdir -p ~/robolab-run/gate0
  python -c '
import asyncio, sys
from PIL import Image
import roboglot_robolab
async def main(address, to):
    robot = roboglot_robolab.make("sim", address=address)
    await robot.connect()
    try:
        for name, camera in (await robot.look()).cameras.items():
            Image.fromarray(camera.rgb).save(f"{to}-{name}.png")
            near, far = camera.depth.min(), camera.depth.max()
            print(f"{to}-{name}.png, from {near:.2f} to {far:.2f} m away")
    finally:
        await robot.close()
asyncio.run(main(*sys.argv[1:]))
' "127.0.0.1:$PORT" "$HOME/robolab-run/gate0/$1"
}

finish() {
  python -c '
import sys
from roboglot_robolab.evalrun.far import say_end
print("given up" if say_end(int(sys.argv[1]), int(sys.argv[2]), "by hand") else "it was over already")
' "$PORT" "$1"
}

drawn() {
  python -c '
import sys
from roboglot_robolab.evalrun.experiment import draw
print(*draw(open(sys.argv[1]).read().split(), *map(int, sys.argv[2:])), sep="\n")
' "$TASKS" "$S" "$1" "$2"
}

failures() {
  python -c '
import pathlib, sys
from roboglot_robolab.evalrun.ledger import read
how = {}
for line in read(pathlib.Path(sys.argv[1])):
    key = line.get("task"), line.get("run")
    if line["event"] == "ended":
        how[key] = line["how"]
    if line["event"] == "closed" and not line["success"]:
        print(*key, line["steps"], "steps", how.get(key, ""))
' "$OUT/$1/ledger.jsonl"
}

against() {
  python -c '
import pathlib, sys
from roboglot_robolab.evalrun.ledger import read
def won(name):
    lines = read(pathlib.Path(sys.argv[1], name, "ledger.jsonl"))
    return {(e["task"], e["run"]): bool(e["success"]) for e in lines if e["event"] == "closed"}
one, other = map(won, sys.argv[2:])
both = sorted(one.keys() & other.keys())
print(len(both), "episodes flown by both,", sum(one[k] and other[k] for k in both), "won by both")
for name, mine, theirs in (sys.argv[2], one, other), (sys.argv[3], other, one):
    alone = [k for k in both if mine[k] and not theirs[k]]
    print(f"won by {name} alone: {len(alone)}", *(f"{task}/{run}" for task, run in alone))
' "$OUT" "$1" "$2"
}

weight() {
  roboglot-robolab status "$OUT/$1" --json | python -c '
import json, sys
said = json.load(sys.stdin)
sessions = said["tokens"]["episodes"]
if not sessions:
    sys.exit("no session has told its cost yet")
each = said["cost_usd"] / sessions
if "/" in said["llm"]:
    if not each:
        sys.exit("no price of " + said["llm"] + " is known here")
    print(f"${each:.3f} an episode by the list prices of Nebius, over {sessions} sessions")
    print(f"1,200 such episodes: ${1200 * each:,.0f} of the credits there")
    sys.exit()
print(f"${each:.2f} an episode at the API prices, over {sessions} sessions")
print(f"1,200 such episodes: ${1200 * each:,.0f}, which is {1200 * each / 48:.0f} points of a weekly limit")
'
}

hours() {
  [ $# != 2 ] || [ "$PILOT" = claude ] \
    || echo "By the thinking of Opus 5.6: nobody has timed $LLM yet. Better: hours NAME" >&2
  python -c '
import datetime as dt, pathlib, sys
slots, given = int(sys.argv[1]), sys.argv[3:]
def tell(what, h, more=1.0):
    send = dt.datetime(2027, 1, 3, 20, tzinfo=dt.timezone(dt.timedelta(hours=1)))
    start = send - dt.timedelta(hours=36 + more * h)
    longer = f", and {more * h:.0f} if every episode is {100 * more - 100:.0f}% longer" if more > 1 else ""
    print(f"{what}: {h:.0f} hours{longer}. Start it by {start:%A %d %B, %H:%M} CET")
def all_of(start_s, between_s, episode_s):
    return (120 * start_s + 1200 * (between_s + episode_s)) / slots / 3600
if len(given) == 2:
    alone, together = map(float, given)
    for won, minutes, steps in ("85 of 100 episodes won", 3.0, 600), ("half of them won", 4.1, 963):
        step_s = 1 / alone
        for _ in range(50):
            busy = steps * step_s / (60 * minutes + 25 + steps * step_s)
            step_s = max(1 / alone, slots * busy / together)
        tell(f"{won}, {slots} at once", all_of(150, 25, 60 * minutes + steps * step_s))
else:
    from roboglot_robolab.evalrun.ledger import read
    last, starts, between, flown = {}, [], [], []
    for e in read(pathlib.Path(sys.argv[2], given[0], "ledger.jsonl")):
        kind, task = e["event"], e.get("task")
        if kind == "engine":
            last[task] = "engine", e["time"]
        elif kind == "begin" and task in last:
            what, since = last[task]
            (starts if what == "engine" else between).append(e["time"] - since)
            last[task] = kind, e["time"]
        elif kind == "closed" and last.get(task, ("",))[0] == "begin":
            flown.append(e["time"] - last[task][1])
            last[task] = kind, e["time"]
    if not flown:
        sys.exit("that flight has no episode that ended")
    mean = lambda some, other: sum(some) / len(some) if some else other
    start, gap, episode = mean(starts, 150), mean(between, 25), mean(flown, 0)
    print(f"{len(flown)} episodes: {episode / 60:.1f} min each, {start:.0f} s for a start, {gap:.0f} s between two")
    tell(f"1,200 like these, {slots} at once", all_of(start, gap, episode), 1.3)
' "$SLOTS" "$OUT" "$@"
}

differs() {
  python -c '
import json, sys
flown = json.load(open(sys.argv[1]))["frozen"]
text = open(sys.argv[2]).read()
asked, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
print(*sorted(name for name in {*asked, *flown} if asked.get(name) != flown.get(name)))
' "$OUT/$1/experiment.json" "$2"
}
