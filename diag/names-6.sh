
COMMIT=               # all 40 digits. One whose runner knows --billing nebius: a14f0354 does not yet
MOVEMENTS=19            # how many movements the package has at that commit

[ ! -t 0 ] || stty -ixon

PATH=$HOME/robolab-run/roboglot/.venv/bin:$HOME/.local/bin:$PATH
OUT=$HOME/robolab-run/output
TASKS=$HOME/robolab-run/tasks.txt
ROBOLAB=$HOME/robolab-run/RoboLab
ENGINE="bash $HOME/setup_box.sh python /workspace/roboglot/bridge/robolab/run.py"
AIR=/tmp/a            # where the sessions fly from. Claude is told this path beside every picture

S=20261222            # the draw's seed, by docs/guides/robolab/protocol.md
NOISE=0.1             # how far the objects of a practice layout are moved, by the same page
SPACE=joint           # the first hour says whether it holds
SLOTS=2               # how many episodes at once. The first hour decides, in its step 8
MOST_USD=60

PILOT=${PILOT:-kimi}
LLM=                  # empty is the pilot's own, as `own` has it. For Claude stage 10 decides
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
PILOT_HERE=$PILOT LLM_HERE=$LLM   # what this file says, so that by_pilot sees what was named for one word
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
    sed -i "s|^LLM=[^ ]*|LLM=|" ~/robolab-run/names.sh  # an LLM that was named was the other pilot's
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
  fly check --practice --max-sessions 30 --task-shuffle-seed "$S" --task-draw 24 \
    --task-draw-skip 40 --episodes 1 --init-pose-noise "$NOISE" "$@"
}
scored() {
  fly scored --when-limited wait --episodes 10 --default-layouts --max-sessions "${1:?how many}" "${@:2}"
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
