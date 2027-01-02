#!/usr/bin/env bash
# The way to the leaderboard, from this PC. Rented machines set themselves up, fly the 35 practice tasks, then the
# check of 24 tasks that nobody has practised, then the scored run of 1,200 episodes, and the packed entry lies here.
# Kimi K3.1 Pro at Nebius flies, or Claude by the subscription where PILOT=claude stands in front of the command.
#
#   bash full-run.sh offers      what one, two and three machines cost at this moment, for the whole way
#   bash full-run.sh 'ssh -p 50983 root@1.2.3.4'
#                                sets up the machine that Vast shows by this line, and it flies its first task. The
#                                first machine then flies the 35 practice tasks, and their table is GATE 1
#   bash full-run.sh check       the 24 tasks that nobody has practised, on every machine that is ready: GATE 2
#   bash full-run.sh scored      the 1,200 episodes, on every machine that is ready, also on one that comes later
#   bash full-run.sh join        puts the parts together, checks them and packs the entry
#
#   bash full-run.sh             goes on with what was under way
#   bash full-run.sh status      how all of it stands
#   bash full-run.sh enough      no more flights are begun, and those in the air are finished. The word from before goes on
#   bash full-run.sh lost 2      machine 2 is gone or is to go, and the others take over what it has not flown
#   bash full-run.sh shell 2     a window on machine 2
#
# The scored run begins no more flights once it has cost $750 at Nebius. MOST_USD=900 in front of the command changes that.
# For the 35 tasks and for the check it is $60 each.
#
# It asks for the key of Nebius where .env has none, or for the token of the Claude subscription, whether you agree to
# NVIDIA's licence, and for go or no go. The rest it does itself. The machines work on their own: this window, or the
# PC, may be closed, and the same word brings you back.
set -uo pipefail

ENV_FILE=${ENV_FILE:-/d/Development/roboglot/.env}
KEY=${KEY:-$HOME/.ssh/robolab_box}
REPOSITORY=${REPOSITORY:-https://github.com/rokbenko/roboglot}
GITHUB=https://raw.githubusercontent.com/rokbenko/roboglot
LICENCE_URL=https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/NVIDIA_Omniverse_License_Agreement.html
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ME="bash $HERE/$(basename "${BASH_SOURCE[0]}")"
RESULTS=${RESULTS:-$HERE/runs}  # each run has a folder of its own there, and nothing is written over it
# How the two runs are cut, for good: one machine flies all parts of them, two or three share them, and one that comes
# later takes parts that nobody has begun. A rehearsal has fewer of everything.
CHECK_PARTS=${CHECK_PARTS:-3} SCORED_PARTS=${SCORED_PARTS:-6}
CHECK_ALL=${CHECK_ALL:-24} SCORED_ALL=${SCORED_ALL:-1200}
GO_FROM=${GO_FROM:-10} NO_UNTIL=${NO_UNTIL:-5}  # of the check, by rule 4 of protocol.md
KEEP_S=${KEEP_S:-60}     # so often what is new on a machine comes here
SAY_S=${SAY_S:-300}      # and so often it says how the flights stand
GONE_S=${GONE_S:-600}    # after so long without a word from a machine it says so
BATCH=${BATCH:-50000000}  # bytes of videos that come in one go

# say LINE...: each on a line of its own
say() { printf '%s\n' "$@"; }
die() {
  printf '\n%s\n' "$*"
  exit 1
}
clock() { date +%H:%M; }
# shown PATH: as Windows writes it, where this is Windows.
shown() { cygpath -w "$1" 2> /dev/null || echo "$1"; }
for PYTHON in python python3 ''; do "$PYTHON" -c 1 2> /dev/null && break; done

# beside NAME: the file that came with this one, also under the name it has in Downloads.
beside() {
  local one
  for one in "$HERE/$1" "$HERE/roboglot_robolab_${1//-/_}"; do
    if [ -s "$one" ]; then
      echo "$one"
      return
    fi
  done
  return 1
}

# ── what machines cost ────────────────────────────────────────────────────────────────────────────────────────

# What a machine that will do costs at this moment, at Vast and at Shadeform, and the whole way with one, two and
# three of them. Both lists are public and need no account.
offers() {
  local vast shadeform
  [ -n "$PYTHON" ] || die "there is no Python here"
  vast=$(curl -sS -m 60 -G https://console.vast.ai/api/v0/bundles/ --data-urlencode 'q={"rentable":{"eq":true},
    "rented":{"eq":false},"num_gpus":{"eq":1},"vms_enabled":{"eq":true},"gpu_ram":{"gte":23000},
    "disk_space":{"gte":200},"cpu_ram":{"gte":45000},"cpu_cores_effective":{"gte":8},"inet_down":{"gte":500},
    "reliability2":{"gte":0.97},"cuda_max_good":{"gte":13.0},"duration":{"gte":172800},
    "verified":{"eq":true},"type":"on-demand","order":[["dph_total","asc"]],"allocated_storage":200,
    "limit":1000}')
  shadeform=$(curl -sS -m 60 'https://api.shadeform.ai/v1/instances/types?available=true&num_gpus=1')
  printf '%s\n=====\n%s\n' "$vast" "$shadeform" | "$PYTHON" -c '
import json, re, sys

gigabytes = 60  # of downloads on every machine
each_hour = 3.4  # flights an hour that one of them at a time brings, as measured on 30 December 2026
least_cuda = 13  # as asked of Vast above: an older driver has not been tried
providers = {"massedcompute": "Massed Compute", "excesssupply": "Excess Supply", "lambdalabs": "Lambda Labs"}
drawing = "A4500", "A5000", "A5500", "A6000", "A40", "L40", "L40S"  # cards for drawing, beside all named RTX


def draws(card):
    return any(word.startswith("RTX") or word in drawing for word in card.replace("_", " ").split())


def at_once(ram, memory, cores):
    """How many flights such a machine carries: one took 9 GB of the card, 5 GB of the memory and 4 processors."""
    return max(1, int(min(3, (ram - 1.5) / 10.5, (memory - 3) / 6, cores / 4)))


def at_vast(said):
    for one in said["offers"]:
        price, traffic = one["dph_total"], one.get("internet_down_cost_per_tb") or 0
        sizes = one["gpu_ram"] / 1024, one["cpu_ram"] / 1024, one["cpu_cores_effective"]
        days = (one.get("duration") or 0) / 86400
        if draws(one["gpu_name"]):
            yield price, "Vast", one["gpu_name"], *sizes, days, gigabytes / 1000 * traffic, str(one["geolocation"])


def at_shadeform(said):
    for one in said["instance_types"]:
        has, price = one["configuration"], one["hourly_price"] / 100
        where = [at["display_name"].split(", ", 1)[-1] for at in one["availability"] if at["available"]]
        cuda = [re.match(r"ubuntu2[24]\.04.*cuda(\d+)", name) for name in has["os_options"]]
        ubuntu = any(found and int(found[1]) >= least_cuda for found in cuda)
        provider = providers.get(one["cloud"], one["cloud"])
        sizes = has["vram_per_gpu_in_gb"], has["memory_in_gb"], has["vcpus"]
        fits = sizes[0] >= 23 and sizes[1] >= 45 and sizes[2] >= 8 and has["storage_in_gb"] >= 200
        machine = one.get("deployment_type", "vm") != "container"  # Docker does not run in one of those
        card = has["gpu_type"]
        if where and ubuntu and machine and fits and draws(card):
            card = "RTX " + card if card in ("A4500", "A5000", "A5500", "A6000") else card
            yield price, "Shadeform", card.replace("RTX6000Ada", "RTX 6000 Ada"), *sizes, 99, 0, f"{provider}, {where[0]}"


def whole(those):
    """The hours and the dollars of the whole way with these machines: the first flies the 35 tasks alone, and the
    others come after gate 1, for an hour of set-up. At the end of each part not all of a machine is busy, which
    takes a twentieth more."""
    speeds = [each_hour * at_once(*one[3:6]) for one in those]
    first, together = 1.5 + 35 / speeds[0], 24 / sum(speeds) + 1 + 1.05 * 1200 / sum(speeds) + 1
    rent = those[0][0] * first + sum(one[0] * (together + (i > 0)) + one[7] for i, one in enumerate(those))
    return first + (len(those) > 1) + together, rent


found = []
for place, rows, text in zip(("Vast", "Shadeform"), (at_vast, at_shadeform), sys.stdin.read().split("\n=====\n")):
    try:
        found += list(rows(json.loads(text)))
    except (KeyError, TypeError, ValueError):
        print(f"The list of {place} did not come just now. Ask again in a minute.\n")
if not found:
    sys.exit("No machine that will do is free at this moment.")
found.sort(key=lambda one: (-at_once(*one[3:6]), one[0]))
print("Machines that will do at this moment, those first that carry most flights at once, and of these the cheapest.\n")
print("  an hour  at once  at         card              with    RAM     cores  free for  where")
for price, at, card, ram, memory, cores, days, _, where in found[:12]:
    free = "-" if days >= 99 else f"{days:.0f} days"
    row = f"  ${price:>6.3f}  {at_once(ram, memory, cores):>7}  {at:<9}  {card:<16}  {ram:>2.0f} GB  {memory:>3.0f} GB"
    print(f"{row}  {cores:>5.0f}  {free:>8}  {where}")
print("\nThe whole way with the first of them at Vast: set-up, 35 tasks, the check, 1,200 episodes and the copy.\n")
print("  machines   hours  days   rent")
for count in 1, 2, 3:
    # one alone has to be free for longer than each of three
    those = [one for one in found if one[1] == "Vast" and one[6] * 24 >= 1.2 * whole([one] * count)[0]][:count]
    if len(those) == count:
        hours, rent = whole(those)
        print(f"  {count:>8}  {hours:>6.0f}  {hours / 24:>4.1f}  ${rent:>5.0f}")
    else:
        print(f"  {count:>8}  there are not so many at Vast now that are free for long enough")
print("\nKimi at Nebius comes to it: about $16 to $20 for the 35 tasks, $11 for the check, and $550 for the 1,200 episodes.")
print("With Claude it is the subscription. The machines are then rented for as long as its limits make them wait.")
'
}

# ── the folder of this run, and the machines in it ────────────────────────────────────────────────────────────

# RUN is the newest one: machines/N has what is machine N's alone, and parts/ the parts of the check and of the scored
# run, whichever machine flies them.
RUN=$(ls -d "$RESULTS"/*-full-run/ 2> /dev/null | tail -n 1)
RUN=${RUN%/}

machines() {
  local one
  for one in "$RUN"/machines/*/; do
    [ ! -s "$one/machine.txt" ] || [ -e "$one/gone.txt" ] || basename "$one"
  done | sort -n
}

# at N: LOGIN, SSH and the rest are machine N's from here on. LOOSE does not mind a machine that has changed its own
# key, as a new one may while it starts, so nothing secret goes that way.
at() {
  local base one
  N=$1 DIR=$RUN/machines/$1
  read -r one PORT < "$DIR/machine.txt"
  WHO=${one%@*} HOST=${one#*@}
  LOGIN=$WHO@$HOST CHOOSE=''
  case $WHO in
    root)
      PLACE=https://cloud.vast.ai/instances/ KEYS=https://cloud.vast.ai/manage-keys/
      GOES="At Vast the trash can is Destroy. The square is only Stop, and that goes on costing."
      NO_KEY="Vast puts keys on a machine only when it is made, so
this one was rented before the key was in your account, or there is another one."
      ;;
    shadeform)
      PLACE=https://platform.shadeform.ai KEYS=https://platform.shadeform.ai/settings/ssh-keys
      CHOOSE=", and choose that key on the page where you launch the machine"
      GOES="Open it there under Instances, click Delete Instance, and type its name."
      NO_KEY="Shadeform puts the key on it that was chosen
on the page where you launched it, and that was another one."
      ;;
    *)
      PLACE="where you rented it" KEYS="its page for SSH keys"
      GOES="A machine that is only stopped may go on costing." NO_KEY="It may have been rented with another key."
      ;;
  esac
  [ ! -s "$DIR/login.txt" ] || LOGIN=$(cat "$DIR/login.txt")
  base=(ssh -p "$PORT" -i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15
    -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o LogLevel=ERROR)
  SSH=("${base[@]}" -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$DIR/known-machine.txt")
  LOOSE=("${base[@]}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)
}

# on COMMAND [FILE]: on the machine, with FILE as what comes in. A connection that breaks is tried again, and one that
# crawls is broken off after LIMIT_S: at Vast about one in 50 did, and a new one was quick.
on() {
  local n code=255
  for n in 1 2 3 4 5 6; do
    [ "$n" = 1 ] || sleep 10
    timeout --foreground "$((${LIMIT_S:-300} * n))" "${SSH[@]}" "$LOGIN" "$1" < "${2:-/dev/null}"
    code=$?
    [ "$code" = 255 ] || [ "$code" = 124 ] || break
  done
  return "$code"
}
# ask WORDS [FILE]: full-run-box.sh there, once. A machine that does not answer is asked again by whoever asked.
ask() {
  timeout --foreground "${LIMIT_S:-60}" "${SSH[@]}" "$LOGIN" "bash full-run-box.sh $1" < "${2:-/dev/null}" 2> /dev/null
}
# longer NAME S: how long that may take now: S seconds, and twice as long after each time that it did not get through.
declare -A FAILS=()
longer() { LIMIT_S=$(($2 * 2 ** (${FAILS[$1]:-0} > 5 ? 5 : ${FAILS[$1]:-0}))); }

# put FILE PATH: a file there, whole or not at all: a script that runs just now keeps its old one.
put() { on "cat > $2.new && mv $2.new $2" "$1"; }

# tell: how the machine stands, in its tell.txt, with the time of this PC in seen.txt.
tell() {
  local LIMIT_S=60
  ask tell > "$DIR/tell.new.$BASHPID" && grep -q '^time ' "$DIR/tell.new.$BASHPID" && mv "$DIR/tell.new.$BASHPID" "$DIR/tell.txt" \
    && date +%s > "$DIR/seen.txt"
}
told() { sed -n "s/^$1 //p" "$DIR/tell.txt" 2> /dev/null; }
silent_s() {
  local seen
  read -r seen 2> /dev/null < "$DIR/seen.txt" || { [ -e "$DIR/seen.txt" ] && sleep 0.3 && read -r seen < "$DIR/seen.txt"; }
  echo $(($(date +%s) - ${seen:-0}))
}

# hold FOLDER: this window has that from now on, unless another one that is open has it. A window is known by its
# number and by when it began, since the PC gives the same number again after a start.
born() { awk -v pid="$1" '{ print pid, $22 }' "/proc/$1/stat" 2> /dev/null; }
MYSELF=$(born $$)
hold() {
  local by
  if ! mkdir "$1" 2> /dev/null; then
    by=$(cat "$1/pid" 2> /dev/null)
    [ "$by" != "$MYSELF" ] || return 0
    [ -n "$by" ] || { sleep 1 && by=$(cat "$1/pid" 2> /dev/null); }  # it was made just now
    [ -z "$by" ] || [ "$(born "${by%% *}")" != "$by" ] || return 1
  fi
  echo "$MYSELF" > "$1/pid"
  sleep 0.2
  [ "$(cat "$1/pid" 2> /dev/null)" = "$MYSELF" ]
}

# ── the licence, and the key or the token ─────────────────────────────────────────────────────────────────────

# Only the whole word counts, and only the one who sits here can say it.
licence() {
  local answer=''
  [ ! -s "$RUN/licence-yes.txt" ] || return 0
  # Where the owner has said it elsewhere, as in the chat with Claude, their own words come in by this.
  if [ -n "${LICENCE_WORDS-}" ]; then
    echo "$(date '+%Y-%m-%d %H:%M') yes to $LICENCE_URL, in the owner's own words: $LICENCE_WORDS" > "$RUN/licence-yes.txt"
    return
  fi
  say "
NVIDIA's LICENCE. Its simulator, Isaac Sim, may be downloaded only by somebody who agrees to this:
  $LICENCE_URL
One clause to know: nobody may publish how fast NVIDIA's software runs without NVIDIA's permission."
  while :; do
    read -r -p "Do you agree to it? Type yes, or no to stop here: " answer || answer=no
    answer=${answer//[[:space:]]/}
    case ${answer,,} in
      yes) break ;;
      no) die "Nothing of NVIDIA's was downloaded, and nothing was started. If a machine is rented already, destroy it." ;;
      *) say "Only one of the two whole words counts here." ;;
    esac
  done
  echo "$(date '+%Y-%m-%d %H:%M') yes, typed on this PC, to $LICENCE_URL" > "$RUN/licence-yes.txt"
}

# What the LLM is paid by stands in .env, or is typed here unseen. It goes to the machine through the connection
# and never into a command line, a log or a file on this PC. SECRET has it, for as long as this window is open.
SECRET=''
secret() {
  local whole='^[A-Za-z0-9._~+/=-]{40,}$' name=NEBIUS_API_KEY line typed
  [ "$FLIES" != claude ] || name=CLAUDE_CODE_OAUTH_TOKEN
  [ -z "$SECRET" ] || return 0
  SECRET=$(sed -n "s/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}$name[[:space:]]*=[[:space:]]*//p" \
    "$ENV_FILE" 2> /dev/null | tail -n 1 | tr -d "\"' \r")
  if [[ $SECRET =~ $whole ]]; then
    say "$([ "$FLIES" = claude ] && echo "The token of the Claude subscription" || echo "The key of Nebius"): taken from $(shown "$ENV_FILE")."
    return
  fi
  [ -z "$SECRET" ] || say "What stands behind $name= in $(shown "$ENV_FILE") is not whole."
  SECRET=''  # it must not take the place of the one that was typed before
  [ ! -e "$DIR/has-$FLIES" ] || return 0
  if [ "$FLIES" = claude ]; then
    say "
THE TOKEN OF THE CLAUDE SUBSCRIPTION. In another window on this PC type:  claude setup-token
It opens the browser, and then prints a long token. Copy all of it, also where it goes on in a second line."
  else
    say "
THE KEY OF NEBIUS. Make one at https://tokenfactory.nebius.com, on its page for API keys, and copy all of it."
  fi
  while :; do
    typed=''
    printf 'Paste it here and press Enter twice. Nothing shows while you do: '
    while IFS= read -rs line; do
      [ -n "$line" ] || break
      typed+=${line//[[:space:]]/}
    done
    say ""
    [ -n "$typed" ] || [ -t 0 ] || die "Nothing came, so nothing was started."
    if [[ $typed =~ $whole ]]; then
      SECRET=$typed
      return
    fi
    say "That was not all of it. Copy it once more and try again."
  done
}

send_secret() {
  local n name=NEBIUS_API_KEY file=nebius
  [ "$FLIES" != claude ] || name=CLAUDE_CODE_OAUTH_TOKEN file=claude
  [ -n "$SECRET" ] || { [ -e "$DIR/has-$FLIES" ] && return; }
  for n in 1 2 3 4 5 6; do
    [ "$n" = 1 ] || sleep 10
    if printf '%s=%s\n' "$name" "$SECRET" | "${SSH[@]}" "$LOGIN" \
      "umask 077 && mkdir -p ~/.config/robolab-run && cat > ~/.config/robolab-run/$file.env"; then
      touch "$DIR/has-$FLIES"
      return
    fi
  done
  return 1
}

# ── a machine is set up ───────────────────────────────────────────────────────────────────────────────────────

# Until the machine lets us in. A new one needs some minutes, and its first ones without our key.
reach() {
  local began=$SECONDS shut='' said='' out
  say "
$(clock)  Looking for machine $N: $LOGIN, port $PORT"
  while :; do
    out=$("${LOOSE[@]}" "$LOGIN" 'echo we are in' 2>&1 < /dev/null | tr -d '\r')
    if [[ $out == *"we are in"* ]]; then
      say "$(clock)  It is there."
      return
    fi
    if [[ $out == *"Permission denied"* ]]; then
      : "${shut:=$SECONDS}"
      [ $((SECONDS - shut)) -lt "${SHUT_S:-600}" ] || die "The machine answers, and for ten minutes it has not taken our key. $NO_KEY
  1. Destroy the machine: $PLACE
  2. Put this line where that place keeps its SSH keys: $KEYS
       $(ssh-keygen -y -f "$KEY" | cut -d' ' -f1,2) robolab-box
  3. Rent again$CHOOSE."
    fi
    [ $((SECONDS - began)) -lt "${REACH_S:-2700}" ] || die "It has not answered for 45 minutes. The last word was: ${out##*$'\n'}
Look whether it says that it runs: $PLACE
If not, destroy it and take the next machine of the list. If it does, compare the address."
    if [ -z "$said" ] || [ $((SECONDS - said)) -ge 60 ]; then
      said=$SECONDS
      say "$(clock)  not yet (${out##*$'\n'}). A new machine needs 5 to 30 minutes. I go on trying"
    fi
    sleep "${KNOCK_S:-15}"
  done
}

# What has to be done once as root: no upgrades by themselves, and where the machine lets only root in,
# a user of our own who may use sudo and Docker, since RoboLab's set-up does not run as root.
as_root() {
  cat << 'EOF'
set -eu
timeout 900 cloud-init status --wait > /dev/null 2>&1 || true
# Ubuntu upgrades itself soon after its first start, and a new driver in the middle ends every simulator
systemctl disable --now apt-daily.timer apt-daily-upgrade.timer > /dev/null 2>&1 || true
upgrading() { systemctl show -p ActiveState --value apt-daily.service apt-daily-upgrade.service | grep -q activating; }
for n in $(seq 120); do
  upgrading || break
  [ "$n" != 1 ] || echo "    Ubuntu is just upgrading itself. That ends first, within 20 minutes" >&2
  sleep 10
done
if [ -n "$OURS" ]; then
  id robolab > /dev/null 2>&1 || useradd --create-home --shell /bin/bash robolab
  ! getent group docker > /dev/null || usermod -aG docker robolab
  echo 'robolab ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/robolab
  chmod 440 /etc/sudoers.d/robolab
  install -d -m 700 -o robolab -g robolab /home/robolab/.ssh
  printf '%s\n' "$OURS" > /home/robolab/.ssh/authorized_keys
  chown robolab:robolab /home/robolab/.ssh/authorized_keys
  chmod 600 /home/robolab/.ssh/authorized_keys
fi
# where it has done so already, the new driver is taken in. If that does not work, the machine starts anew
mismatch() { nvidia-smi 2>&1 | grep -qi mismatch; }
if mismatch; then
  systemctl stop nvidia-persistenced > /dev/null 2>&1 || true
  rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia > /dev/null 2>&1 || true
  modprobe nvidia > /dev/null 2>&1 || true
  ! mismatch || echo RESTART
fi
EOF
}

this_start() { "${LOOSE[@]}" "$LOGIN" 'cat /proc/sys/kernel/random/boot_id' < /dev/null 2> /dev/null; }

prepare() {
  local said n start now ours='' as='sudo -n'
  [ ! -s "$DIR/login.txt" ] || return 0
  if [ "$WHO" = root ]; then
    say "$(clock)  Making a user of our own on it, since the simulator's set-up does not run as root"
    ours=$(ssh-keygen -y -f "$KEY") as=''
  else
    say "$(clock)  Getting it ready, so that it does not upgrade itself in the middle"
  fi
  { printf 'OURS=%q\n' "$ours" && as_root; } > "$DIR/as-root.sh"
  for n in 1 2 3 4 5 6; do
    [ "$n" = 1 ] || sleep 10
    said=$("${LOOSE[@]}" "$LOGIN" "$as bash -s" < "$DIR/as-root.sh") && break
    [ "$n" != 6 ] || die "That did not go through. Copy this to Claude: $said"
  done
  if [[ $said == *RESTART* ]]; then
    say "$(clock)  Its driver was upgraded under way, so it starts again. That takes some minutes"
    start=$(this_start)
    "${LOOSE[@]}" "$LOGIN" "nohup $as sh -c 'sleep 2; reboot' > /dev/null 2>&1 &" < /dev/null
    for n in $(seq 60); do
      sleep 10
      now=$(this_start)
      [ -z "$now" ] || [ "$now" = "$start" ] || break
    done
    say "$(clock)  It is back"
  fi
  [ "$WHO" != root ] || LOGIN=robolab@$HOST
  # from here on it has to be the same machine every time
  on 'sudo -n true' || die "$LOGIN does not get in, or may not use sudo. Copy this to Claude."
  echo "$LOGIN" > "$DIR/login.txt"
}

# settled: the names that fly now, in this run's own copy: names-7.sh with the pilot, and with the most that the 35
# tasks and the check may cost. Once the check or the scored run has begun, its copy never changes.
settled() {
  local file=$RUN/names.sh
  [ ! -s "$RUN/stage.txt" ] || file=$RUN/names-$(cat "$RUN/stage.txt").sh
  if ! { [ "$file" != "$RUN/names.sh" ] && begun "$(cat "$RUN/stage.txt")"; }; then
    sed -e "s/^PILOT=.*/PILOT=\${PILOT:-$FLIES}/" \
      -e "$([ -z "${MOST_USD-}" ] || [ "$STAGE" = scored ] || echo "s/^MOST_USD=[0-9]*/MOST_USD=$MOST_USD/")" \
      "$NAMES" > "$file.new" && mv "$file.new" "$file"
  fi
  SETTLED=$file
  COMMIT=$(sed -n 's/^COMMIT=\([0-9a-f]\{40\}\).*/\1/p' "$file")
  [ -n "$COMMIT" ] || die "$NAMES does not say yet which version flies. That is Claude's to put right."
  grep -q "^COMMIT=$COMMIT" "$NAMES" \
    || say "(names-7.sh names another version by now. What was begun goes on with the one it began with, ${COMMIT:0:8}.)"
}
# on_github: the machines fetch the version that flies from there, so it has to have come there.
on_github() {
  [ "$(curl -s -o /dev/null -w '%{http_code}' -m 60 "$GITHUB/$COMMIT/bridge/robolab/setup_box.sh")" != 404 ] \
    || die "THE VERSION THAT FLIES IS NOT ON GITHUB, so nothing was begun. names-7.sh names ${COMMIT:0:8}. Tell Claude: it is
still to be pushed. Then type the same command again."
}
# begun STAGE: whether any of its parts was given to a machine.
begun() { compgen -G "$RUN/parts/$1-*.owner" > /dev/null; }

send() {
  say "$(clock)  Sending machine $N what it needs"
  on 'mkdir -p ~/robolab-run/output' && put "$SETTLED" robolab-run/names.sh && put "$BOX_SH" full-run-box.sh \
    && on "command -v curl > /dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq curl; } > /dev/null
      curl -fsSL --retry 5 -o setup_box.new $GITHUB/$COMMIT/bridge/robolab/setup_box.sh && mv setup_box.new setup_box.sh" \
    && put "$SAME" robolab-run/same-tasks.txt && put "$MINE" robolab-run/mine-35.json && put "$LAST" robolab-run/last-35.json \
    && put "$TABLE_PY" robolab-run/gate-1.py && put "$FACTS" robolab-run/output/facts.py && send_secret
}

# ── what a machine has comes here ─────────────────────────────────────────────────────────────────────────────

# home_of NAME: the folder that a flight's folder lies in here. A part is the run's, and all else the machine's.
home_of() { if [[ $1 == check-* || $1 == scored-* ]]; then echo "$RUN/parts"; else echo "$DIR"; fi; }
owner() { cat "$RUN/parts/$1.owner" 2> /dev/null; }
# ours NAME: a part that another machine has by now takes nothing from this one.
ours() { [[ $1 != check-* && $1 != scored-* ]] || [ "$(owner "$1")" = "$N" ]; }

# small NAME: all of it but its videos, as it was there at one moment. NAME.small.tar.gz is the newest one that came
# whole, and the counting goes by that. What had come before is not sent again.
small() {
  local name=$1 to=$2 now size since new=$2/$1.coming.$BASHPID
  local LIMIT_S
  since=$(cat "$to/$name.since" 2> /dev/null || echo 5)
  longer "$name" 90
  ask "small $name $((since - 5))" > "$new"
  read -r now size 2> /dev/null < "$new"
  if [[ ! "${now-} ${size-}" =~ ^[0-9]+\ [0-9]+$ ]] || ! tail -c +$((${#now} + ${#size} + 3)) "$new" > "$new.tar.gz" \
    || ! gzip -t "$new.tar.gz" 2> /dev/null; then
    rm -f "$new" "$new.tar.gz"
    FAILS[$name]=$((${FAILS[$name]:-0} + 1))
    return 1
  fi
  rm -f "$new"
  FAILS[$name]=0
  # a program that just counts may have the last one open for a moment
  mv "$new.tar.gz" "$to/$name.small.tar.gz" 2> /dev/null || { sleep 1 && mv "$new.tar.gz" "$to/$name.small.tar.gz"; } || return 1
  tar -xzf "$to/$name.small.tar.gz" -C "$to" 2>> "$DIR/copy.txt" && echo "$now" > "$to/$name.since"
}

# videos NAME: the next ones that are not here yet, at most BATCH bytes of them, each held to its size. 2 says that
# there are more, and 1 that it did not go through.
videos() {
  local name=$1 to=$2 list=$2/$1.list coming=$2/$1.videos size path more sum=0 fails=${FAILS[$1 videos]:-0} LIMIT_S
  [ "$BATCH" != 0 ] || return 1
  touch "$to/$name.have"
  ask "big $name" > "$list" || return 1
  grep -vxFf "$to/$name.have" "$list" > "$list.new" || return 0
  awk -v most="$BATCH" 'NR == 1 || sum + $1 <= most { sum += $1; print; next } { exit }' "$list.new" > "$list.next"
  more=$(($(wc -l < "$list.new") - $(wc -l < "$list.next")))
  mkdir -p "$coming"
  cut -d' ' -f2- "$list.next" > "$list.names"
  longer "$name videos" 180
  ask files "$list.names" | tar -xf - -C "$coming" 2>> "$DIR/copy.txt"
  while read -r size path; do
    [ "$(stat -c %s "$coming/$path" 2> /dev/null)" = "$size" ] || { more=-1 && continue; }
    mkdir -p "$to/${path%/*}" && mv -f "$coming/$path" "$to/$path" && echo "$size $path" >> "$to/$name.have" && sum=$((sum + size))
  done < "$list.next"
  echo "$(date +%s) $sum" >> "$to/$name.came"
  if [ "$more" = -1 ]; then
    FAILS[$name videos]=$((fails + 1))
    return 1
  fi
  # where the network is slow the time that was enough is kept, more or less, and not found anew for each batch
  FAILS[$name videos]=$((fails > 0 ? fails - 1 : 0))
  [ "$more" = 0 ] || return 2
}

# whole NAME SIZE: nothing of it changes any more, and its videos are here. So every file here is held to the sum that
# it has there, and one that differs comes again.
whole() {
  local name=$1 to=$3 sums=$3/$1.sums LIMIT_S=1200
  ask "sums $name" > "$sums.new" && [ "$(tail -n 1 "$sums.new")" = "all $(($(wc -l < "$sums.new") - 1))" ] || return 1
  sed '$d' "$sums.new" > "$sums" && rm -f "$sums.new"
  if (cd "$to" && sha256sum --check --quiet "$name.sums") > "$to/$name.wrong" 2>&1; then
    echo "$2" > "$to/$name.whole"
    return
  fi
  sed -n 's/: FAILED.*//p' "$to/$name.wrong" > "$to/$name.again"
  awk 'NR == FNR { again[$0]; next } { path = $0; sub(/^[0-9]+ /, "", path) } !(path in again)' \
    "$to/$name.again" "$to/$name.have" > "$to/$name.have.new" && mv "$to/$name.have.new" "$to/$name.have"
  rm -f "$to/$name.since"
  return 1
}

# the_rest NAME SIZE FOLDER: its videos, for as long as a round may last. Where the runner has left it for good, and the
# newest copy of it is here, it is checked as a whole. SIZE is that of its ledger there.
the_rest() {
  local name=$1 size=$2 to=$3 began=$SECONDS rest
  while :; do
    videos "$name" "$to"
    rest=$?
    [ "$rest" = 2 ] && [ $((SECONDS - began)) -lt "$KEEP_S" ] && kill -0 $$ 2> /dev/null || break
  done
  [ "$rest" = 0 ] || return 0
  [ "$(told state)" != running ] || told flown | grep -qx "$name *" || return 0
  [ "$(stat -c %s "$to/$name/ledger.jsonl" 2> /dev/null)" != "$size" ] || whole "$name" "$size" "$to"
}

# bring_home: one round with machine N: how it stands, what it said, and what is new in its folders. With BATCH=0 it
# leaves out the videos.
bring_home() {
  local name size to
  tell || return 1
  touch "$DIR/log.txt"
  ask "log $(stat -c %s "$DIR/log.txt")" >> "$DIR/log.txt"
  small papers "$DIR"
  while read -r name size; do
    ours "$name" || continue
    to=$(home_of "$name")
    [ "$(cat "$to/$name.whole" 2> /dev/null)" != "$size" ] || continue
    small "$name" "$to" || continue
    [[ $name != same-* ]] || gate_1 > /dev/null 2>&1
    [ "$BATCH" = 0 ] || the_rest "$name" "$size" "$to"
  done <<< "$(told folder)"
}

# all_home: whether everything of this machine is here, each file held to its sum.
all_home() {
  local name size
  while read -r name size; do
    [ -z "$name" ] || ! ours "$name" || [ "$(cat "$(home_of "$name")/$name.whole" 2> /dev/null)" = "$size" ] || return 1
  done <<< "$(told folder)"
}

# tend N: brings home what is new there, again and again, for as long as this window is open. One window does it.
# tend_videos N: the same for its videos, beside that. On a slow network a batch of them takes many minutes, and neither
# the results nor the word of the machine may wait for it.
tend() {
  local began rest
  at "$1"
  while kill -0 $$ 2> /dev/null && [ ! -e "$DIR/gone.txt" ]; do
    began=$SECONDS
    ! hold "$DIR/tending" || BATCH=0 bring_home
    rest=$((KEEP_S - (SECONDS - began)))
    sleep $((rest > 1 ? rest : 1))
  done
}
tend_videos() {
  local began rest name size
  at "$1"
  while sleep 3 && kill -0 $$ 2> /dev/null && [ ! -e "$DIR/gone.txt" ]; do
    began=$SECONDS
    hold "$DIR/tending" && [ "$(silent_s)" -lt $((GONE_S / 2)) ] || continue
    while read -r name size; do
      [ -n "$name" ] && ours "$name" && [ "$(cat "$(home_of "$name")/$name.whole" 2> /dev/null)" != "$size" ] || continue
      the_rest "$name" "$size" "$(home_of "$name")"
    done <<< "$(told folder)"
    rest=$((KEEP_S / 2 - (SECONDS - began)))
    sleep $((rest > 1 ? rest : 1))
  done
}
# tend_it N: both of them for machine N, and each anew where it has ended.
declare -A LOOP=()
tend_it() {
  local what
  for what in tend tend_videos; do
    [ -z "${LOOP[$what $1]-}" ] || ! kill -0 "${LOOP[$what $1]}" 2> /dev/null || continue
    "$what" "$1" &
    LOOP[$what $1]=$!
  done
}
tend_all() {
  local one
  for one in $(machines); do [ ! -s "$RUN/machines/$one/login.txt" ] || tend_it "$one"; done
}
leave_off() {
  [ "${#LOOP[@]}" = 0 ] || kill "${LOOP[@]}" 2> /dev/null
  LOOP=()
}

# Windows may not fall asleep while a window of this brings results home: a machine that dies meanwhile takes what has
# not come with it. No setting is changed, and the screen may go dark.
stay_awake() {
  local window
  [ "$(uname -o 2> /dev/null)" = Msys ] && window=$(cat /proc/$$/winpid 2> /dev/null) || return 0
  "$PYTHON" -c '
import ctypes, sys
windows = ctypes.windll.kernel32
windows.SetThreadExecutionState(0x80000001)
window = windows.OpenProcess(0x100000, False, int(sys.argv[1]))
windows.WaitForSingleObject(window, 0xFFFFFFFF)  # until this window ends' "$window" > /dev/null 2>&1 < /dev/null &
}

# ── numbers ───────────────────────────────────────────────────────────────────────────────────────────────────

# reckon WHAT STAGE: everything that is counted, out of the newest whole copies here. It names no task.
#   sum     flown, of how many, won, dollars, in the air, left
#   words   how the stage stands, for a person
#   plan    what is to be done now: which machine flies which part, what it may cost there, who has to be started
#   machines, parts    how each of them stands
#   left    the parts one by one: what is left of it, and whether it was begun
#   videos  how many of them are still on the machines, and how long they take
#   cards   the cards that the stage was flown on
#   apart A B [check]   in which settings two dry runs differ
#   engine N            what the simulator of machine N is made of, by its first flight, a line for each
reckon() {
  local parts=$SCORED_PARTS all=$SCORED_ALL
  [ "${2-}" != check ] || parts=$CHECK_PARTS all=$CHECK_ALL
  GONE_S=$GONE_S ME=$ME "$PYTHON" -X utf8 - "$(cygpath -m "$RUN" 2> /dev/null || echo "$RUN")" "$parts" "$all" \
    "$(most_usd)" "${FLIES:-kimi}" "$@" << 'EOF'
import collections, datetime, io, json, os, re, sys, tarfile, time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", newline="\n")
run, parts, every, most, pilot = Path(sys.argv[1]), *map(int, sys.argv[2:4]), float(sys.argv[4]), sys.argv[5]
what, stage, rest = sys.argv[6], sys.argv[7] if len(sys.argv) > 7 else "", sys.argv[8:]
now, gone_s = time.time(), float(os.environ["GONE_S"])
FAULTS = {"session_failed", "outage", "refused", "stopped", "engine_died", "no_picture", "runner_died"}
CALLED = {"check": "the check", "scored": "the scored run"}


def text(path):
    try:
        return Path(path).read_text("utf-8", "replace").strip()
    except OSError:
        return ""


def clock(when):
    at = datetime.datetime.fromtimestamp(when)
    return f"{at:%H:%M}" if at.date() == datetime.date.today() else f"{at:%A, %H:%M}"


def several(count, what):
    return f"{count:,} {what}{'' if count == 1 else 's'}"


class Machine:
    def __init__(self, number):
        self.number, self.folder = number, run / "machines" / str(number)
        self.told = collections.defaultdict(list)
        for line in text(self.folder / "tell.txt").splitlines():
            name, _, value = line.partition(" ")
            self.told[name].append(value.strip())
        seen = text(self.folder / "seen.txt")
        if not seen and (self.folder / "seen.txt").exists():  # it is written just now
            time.sleep(0.3)
            seen = text(self.folder / "seen.txt")
        self.seen = float(seen or 0)
        self.allow = float(text(self.folder / "allow.txt") or 0)
        self.fit = bool(text(self.folder / f"fit-{stage}.txt"))
        self.leaves = (self.folder / "leaves.txt").exists()

    def says(self, name):
        return (self.told[name] or [""])[0]

    @property
    def answers(self):
        return now - self.seen < gone_s / 2

    @property
    def state(self):
        return self.says("state")

    @property
    def well(self):
        """Whether it flies, or would if it was told to."""
        stopped = self.state.startswith("stopped ") and self.state not in ("stopped by itself", "stopped same")
        return self.fit and self.answers and not self.leaves and not stopped


class Part:
    """One part of the stage, by the newest whole copy of its ledger that is here."""

    def __init__(self, number):
        self.number, self.name = number, f"{stage}-{number}"
        self.asked, self.events, self.flights = every // parts, [], {}
        self.owner = int(text(run / "parts" / f"{self.name}.owner") or 0)
        for _ in range(40):
            try:
                kept = io.BytesIO((run / "parts" / f"{self.name}.small.tar.gz").read_bytes())
                break
            except FileNotFoundError:
                return
            except OSError:  # the next copy takes its place just now
                time.sleep(0.25)
        else:
            sys.exit(f"{self.name} cannot be read")
        with tarfile.open(fileobj=kept, mode="r|gz") as tar:  # its first two files are these
            for member in tar:
                said = tar.extractfile(member).read().decode("utf-8", "replace") if member.isfile() else ""
                if member.name.endswith("/ledger.jsonl"):
                    for line in said.splitlines():
                        try:
                            self.events.append(json.loads(line))
                        except ValueError:
                            pass  # the last one, cut short
                elif member.name.endswith("/experiment.json"):
                    frozen = json.loads(said)["frozen"]
                    self.asked = len(frozen["tasks"]) * frozen["episodes"]
                if self.events and member.name.endswith("/experiment.json"):
                    break
        for e in self.events:
            kind, key = e.get("event"), (e.get("task"), e.get("run"))
            if kind == "begin":
                self.flights[key] = {"began": e["time"]}
            elif kind == "grounded":
                self.flights.pop(key, None)
            elif key in self.flights:
                one = self.flights[key]
                if kind == "ended":
                    one.update(how=e.get("how"), usd=(e.get("told") or {}).get("cost_usd") or 0)
                elif kind == "row_lost":
                    one["how"] = "engine_died"
                elif kind == "closed":
                    one.update(closed=e["time"], won=bool(e.get("success")))
                elif kind == "wait":
                    one["wait"] = str(e.get("why") or ""), float(e.get("for_s") or 0) + e["time"]
                elif kind == "resume":
                    one.pop("wait", None)

    @property
    def done(self):
        return [one for one in self.flights.values() if "closed" in one]

    @property
    def air(self):
        return {key: one for key, one in self.flights.items() if "closed" not in one}

    @property
    def left(self):
        return self.asked - len(self.done)

    @property
    def usd(self):
        return sum(one.get("usd", 0) for one in self.flights.values())


def machines(all_=False):
    found = (one.name for one in (run / "machines").glob("*") if (one / "machine.txt").exists())
    return [Machine(n) for n in sorted(map(int, found)) if all_ or not (run / "machines" / str(n) / "gone.txt").exists()]


def part_list():
    return [Part(number) for number in range(1, parts + 1)]


def its(machine, those):
    return [one for one in those if one.owner == machine.number]


def on_its_way(machine, those):
    """Whether it has flown all that it had, by its own word, and the last of that is still to come here."""
    flown = set(machine.told["flown"])
    behind = [one.name for one in its(machine, those) if one.left]
    return bool(behind) and flown.issuperset(behind)


def pace(machine, those):
    """Flights an hour over the last six hours on this machine, or nothing while there are too few of them."""
    since = now - 6 * 3600
    began = [e["time"] for one in its(machine, those) for e in one.events if e.get("event") == "begin"]
    closed = [f["closed"] for one in its(machine, those) for f in one.done if f["closed"] > since]
    if len(closed) < 3:
        return None
    return len(closed) / max(0.01, (now - max(since, min(began))) / 3600)


def in_the_stream(part, key):
    """What a flight in the air waits for just now, by the last lines of its own record: the HTTP answer that it got."""
    record = run / "parts" / part.name / "episodes" / str(key[0]) / str(key[1]) / "stream.jsonl"
    try:
        with open(record, "rb") as f:
            f.seek(max(0, record.stat().st_size - 200_000))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            said = json.loads(line)
        except ValueError:
            continue
        kind, sub = said.get("type"), said.get("subtype")
        if kind in ("assistant", "user", "result", "stream_event") or sub == "init":
            return None
        if sub == "api_retry":
            usage = said.get("usage_limit")
            return said.get("error_status"), str(said.get("error") or ""), str(said.get("words") or ""), usage
    return None


def reason(status, words, until=0.0, air=True):
    """Which of the few things it is that a flight waits for, in the air or before it, and what is to be done about it,
    in capitals where somebody has to do something."""
    told = re.search(r"HTTP (\d{3})", words)
    status = status or (told and told[1])
    low = f"{status or ''} {words}".lower()
    when = f" It goes on by itself at {clock(until)}" if until > now + 60 else " It goes on by itself"
    if pilot == "claude" and re.search(r"limit|429", low):
        return "a usage limit of the Claude subscription is used up." + when
    if re.search(r"\b402\b|billing|credit|payment", low):
        where = "https://tokenfactory.nebius.com" if pilot != "claude" else "https://claude.ai/settings/billing"
        return f"THE CREDITS ARE USED UP. Fill them up at {where}, and it goes on by itself. It waits for 200 hours"
    if re.search(r"\b40[13]\b|authentic|api key|oauth|permission", low):
        what_ = "THE KEY OF NEBIUS" if pilot != "claude" else "THE TOKEN OF THE CLAUDE SUBSCRIPTION"
        if not air:
            other = "Put another one into .env" if pilot != "claude" else "Make another one with: claude setup-token"
            return f"{what_} IS REFUSED. {other}. Then close this window and type the same command again, and it goes there"
        return f"{what_} IS REFUSED. Tell Claude. Do not delete it: what is in the air has no other one, and waits for 200 hours"
    return "the service of the LLM is busy or silent" + (f" (HTTP {status})" if status else "") + "." + when


def waits(those):
    """What flights wait for, each reason once, with how many of them do."""
    found = collections.Counter()
    for part in those:
        for key, one in part.air.items():
            if "wait" in one:
                found[reason(None, *one["wait"])] += 1
            elif said := in_the_stream(part, key):
                status, error, words, usage = said
                until = float((usage or {}).get("resets_at") or 0) if isinstance(usage, dict) else 0.0
                found[reason(status, f"{error} {words}" + (" usage limit" if usage else ""), until)] += 1
    return found


def held_back(part):
    """Why no flight of this part is begun just now: a limit of the Claude subscription is nearly used up."""
    last = next((e for e in reversed(part.events) if e.get("event") in ("begin", "waiting", "runner", "runner_end")), {})
    if last.get("event") != "waiting":
        return None
    why = str(last.get("why") or "")
    used, ends = re.match(r"(\d+)% of the (\w+) limit", why), re.search(r"resets at (\S+Z)", why)
    if not used:
        return why
    when = datetime.datetime.fromisoformat(ends[1].replace("Z", "+00:00")).timestamp() if ends else 0
    span = "five hours" if used[2].startswith("five") else "a week"
    goes = f" It goes on by itself at {clock(when)}" if when > now + 60 else " It goes on by itself"
    return f"{used[1]} % of what the Claude subscription allows in {span} is used up." + goes


def videos(least=0.0):
    """How many GB of them are still on the machines, by the newest lists of those, and how long they take at the pace
    of the last hour. Nothing, where it is no more than the least."""
    behind = came = 0
    for name in (str(run / "parts" / f"{stage}-{number}") for number in range(1, parts + 1)):
        have = set(text(f"{name}.have").splitlines())
        behind += sum(int(line.split(" ")[0]) for line in text(f"{name}.list").splitlines() if line not in have)
        came += sum(int(size) for when, size in map(str.split, text(f"{name}.came").splitlines()) if int(when) > now - 3600)
    if behind > least * 1e9:
        takes = f", so it takes {still(behind / came).replace(' is left', '').replace(' are left', '').lower()} more" if came else ""
        print(f"       {behind / 1e9:.1f} GB of videos are still on the machines. {came / 1e9:.1f} GB came here in the last hour{takes}")


def still(hours):
    """How long that is, in words."""
    count = round(hours)
    return "Less than an hour is left" if hours < 1 else f"About {several(count, 'hour')} {'is' if count == 1 else 'are'} left"


def words():
    those, all_ = part_list(), machines()
    done = [f for one in those for f in one.done]
    asked, won, usd = sum(one.asked for one in those), sum(f["won"] for f in done), sum(one.usd for one in those)
    left, air = asked - len(done), sum(len(one.air) for one in those)
    flying = [m for m in all_ if m.state == "running" and m.fit and any(one.left for one in its(m, those))]
    said = f"{clock(now)}  {CALLED[stage].capitalize()}: {len(done):,} of {asked:,} flown, {won:,} won"
    if done:
        said += f", which is {100 * won / len(done):.1f} %"
    lost = sum(f.get("how") in FAULTS for f in done)
    print(said + f". {air} in the air on {several(len(flying), 'machine')}")
    if left and flying:
        paces = {m.number: pace(m, those) for m in flying}
        known = [one for one in paces.values() if one]
        usual = sum(known) / len(known) if known else 10.0
        hour = sum(one or usual for one in paces.values())
        # the one that has most to do lands last
        hours = max(sum(one.left for one in its(m, those)) / (paces[m.number] or usual) for m in flying)
        by = f"{hour:.0f} flights an hour" if known else "By the pace of the 35 tasks"
        print(f"       {by}. {still(hours)}, until {clock(now + 3600 * hours)}")
    if pilot != "claude" and done:
        end = usd / len(done) * asked
        limit = f". The most that it may cost is ${most:,.0f}" if stage == "scored" else ""
        so_far = f"so far, and about ${end:,.0f} in the end{limit}" if left else "for all of it"
        print(f"       ${usd:,.2f} at Nebius {so_far}")
        if stage == "scored" and left and (end > most or any(m.state == "money" for m in all_)):
            what_ = "THE MONEY IS USED UP, and no more flights are begun" if not flying else f"THAT IS MORE THAN IT MAY. It will stop at ${most:,.0f}"
            print(f"       {what_}. To let it go on, type:  MOST_USD={int(end * 1.1 / 10 + 1) * 10} {os.environ['ME']} scored")
    if lost:
        print(f"       {lost} of them were ended by a fault that was not the LLM's, and count as they landed")
    if stage == "scored" and left and not any(one.left and not one.events for one in those):
        for m in all_:  # the others have nothing that it could take over, so it would only cost
            where, its_own = text(m.folder / "machine.txt").split(), its(m, those)
            if m.fit and m.answers and m.state != "running" and its_own and not any(one.left for one in its_own) \
                    and all(text(run / "parts" / f"{one.name}.whole") for one in its_own):
                print(f"       Machine {m.number} has nothing more to fly, and all of it is here. You can destroy it: {where[0].split('@')[-1]}, port {where[1]}")
    videos(2)
    if left and not all_:
        print("       THERE IS NO MACHINE ANY MORE. Rent another one, and type this script with its line in a second window")
    for why, count in waits([one for one in those if one.owner]).items():
        print(f"       {several(count, 'flight')} {'waits' if count == 1 else 'wait'}: {why}")
    for one in those:
        if one.owner and (why := held_back(one)):
            print(f"       Machine {one.owner} begins no flight just now: {why}")
    for m in all_:
        if m.says("waits") and m.answers:
            print(f"       Machine {m.number} begins no flight just now: {reason(None, m.says('waits'), air=False)}")
        for stuck in m.told["stuck"]:
            name, _, why = stuck.partition(" ")
            if name.startswith(stage + "-"):
                print(f"       PART {name.partition('-')[2]} ON MACHINE {m.number} NEEDS SOMEBODY: {why}. Tell Claude")
        if m.fit and m.answers and m.state != "running" and on_its_way(m, those):
            print(f"       Machine {m.number} has flown all that it had. The last of it is on its way here")
        if m.fit and not m.answers and any(one.left for one in its(m, those)):
            print(f"       Machine {m.number} has not answered since {clock(m.seen)}. It may fly on all the same: look whether it runs")
        if m.says("disk").isdigit() and int(m.says("disk")) < 15:
            print(f"       MACHINE {m.number} HAS ONLY {m.says('disk')} GB OF ITS DISK LEFT. Tell Claude")


def plan():
    """Lines for the shell. First what makes a sum smaller, so that all sums together never are more than the most."""
    those, all_ = part_list(), machines()
    well = [m for m in all_ if m.well]
    has = {m.number: [one for one in its(m, those) if one.left] for m in all_}
    here = {m.number for m in all_}
    moves, begun = [], {name for m in all_ for name in m.told["begun"]}
    free = [one for one in those if one.left and one.owner not in here]
    for one in free:  # those of a machine that is gone, and at first all
        if well:
            to = min(well, key=lambda m: (sum(o.left for o in has[m.number]), m.number))
            moves.append(("assign", one.name, to.number))
            one.owner = to.number
            has[to.number].append(one)
    able = {m.number for m in well}
    while well:
        # a machine that cannot fly gives all that it has not begun, and one that can gives until all have alike
        givers = [m for m in all_ if m.answers and any(not o.events and o.name not in begun and o not in free for o in has[m.number])]
        to = min(well, key=lambda m: (len(has[m.number]), m.number))
        giver = max(givers, key=lambda m: (m.number not in able, len(has[m.number])), default=None)
        if giver is None or giver is to or (giver.number in able and len(has[giver.number]) - len(has[to.number]) < 2):
            break
        one = [o for o in has[giver.number] if not o.events and o.name not in begun and o not in free][-1]
        moves.append(("move", one.name, giver.number, to.number))
        has[giver.number].remove(one)
        has[to.number].append(one)
        one.owner = to.number
    less, more = [], []
    if stage == "scored" and pilot != "claude":
        # one that does not answer may use up what it was allowed, so nobody else gets it
        cost = {m.number: sum(one.usd for one in those if one.owner == m.number) for m in all_}
        bound = sum(max(m.allow, cost[m.number]) for m in all_ if not m.answers)
        answer = [m for m in all_ if m.answers and m.fit]
        pool = max(0.0, most - bound - sum(cost[m.number] for m in answer) - sum(one.usd for one in those if one.owner not in here))
        flights = sum(one.left for m in answer for one in has[m.number])
        for m in answer if flights else []:
            may = round(cost[m.number] + pool * sum(one.left for one in has[m.number]) / max(1, flights), 2)
            if may < m.allow - 0.005:
                less.append(("allow", m.number, f"{may:.2f}"))
            elif may > m.allow + max(0.5, most / 200):
                more.append(("allow", m.number, f"{may:.2f}"))
    for line in less + moves + more:
        print(*line)
    for m in well:
        if has[m.number] and m.state != "running" and not on_its_way(m, those):
            print("start", m.number, m.state.replace(" ", "-"))
    flying = sum(m.fit and bool(has[m.number]) and (m.state == "running" or on_its_way(m, those)) for m in all_)
    print("end", sum(one.left for one in those), flying)


def how_machines():
    for m in machines(all_=True):
        where = text(m.folder / "machine.txt").split()
        name = f"  machine {m.number}  {where[0].split('@')[-1] if where else '?'}"
        if (m.folder / "gone.txt").exists():
            print(f"{name}  {text(m.folder / 'gone.txt')}")
            continue
        state = m.state
        flies = [x for x in m.told["begun"] if x.strip() not in {f.strip() for f in m.told["flown"]}]
        stuck = {x.partition(" ")[0] for x in m.told["stuck"]}
        flies = [x.strip() for x in flies if x.strip() not in stuck]
        if not m.seen:
            said = "has not answered yet"
        elif state == "running" and not m.says("set-up"):
            said = "is being set up"
        elif state == "running" and flies:
            kind, _, number = flies[-1].partition("-")
            said = f"flies {CALLED[kind]}, part {number}"
        elif state == "running":
            said = "flies the 35 practice tasks" if m.says("same") == "asked" else "is at work"
        else:
            said = {"ready": "has nothing to do now", "enough": "was told that it is enough", "money": "has used up what it may cost",
                    "stuck": "NEEDS SOMEBODY", "none": "was not started yet"}.get(state, state)
        disk = f", {m.says('disk')} GB of its disk are free" if m.says("disk") else ""
        print(f"{name}  {said}. Last word at {clock(m.seen)}{disk}" if m.seen else f"{name}  {said}")


def how_parts():
    for one in part_list():
        if one.owner or one.events:
            at = f"machine {one.owner}" if one.owner else "no machine"
            state = "flown" if not one.left else "begun" if one.events else "waits for its turn"
            print(f"    part {one.number} on {at}: {state}, {len(one.done)} of {one.asked}, {sum(f['won'] for f in one.done)} won")


def sums():
    those = part_list()
    done = [f for one in those for f in one.done]
    asked = sum(one.asked for one in those)
    print(len(done), asked, sum(f["won"] for f in done), f"{sum(one.usd for one in those):.2f}", sum(len(one.air) for one in those), asked - len(done))


def left():
    for one in part_list():
        print(one.name, one.left, int(bool(one.events)))


def cards():
    found = []
    for one in part_list():
        for e in one.events:
            for card in e.get("cards") or [] if e.get("event") == "runner" else []:
                name, memory = [*card.split(","), ""][:2]
                size = re.sub(r"\D", "", memory)
                said = f"1x {name.removeprefix('NVIDIA ').strip()}" + (f" {int(size) / 1024:.0f} GB" if size else "")
                if said not in found:
                    found.append(said)
    print(" and ".join(found))


def settings(path):
    said = text(path)
    return json.JSONDecoder().raw_decode(said[said.index("{"):])[0]


def differ(one, other, under=""):
    for name in sorted({*one, *other}):
        a, b = one.get(name), other.get(name)
        if isinstance(a, dict) and isinstance(b, dict):
            yield from differ(a, b, f"{under}{name}.")
        elif a != b:
            yield f"{under}{name}"


def apart():
    """What differs, a line each. Between the check and the scored run some things have to, and the commit may where
    the code that flies is the same."""
    may = {"draw", "episodes", "init_pose_noise", "practice", "tasks", "roboglot.commit", "roboglot.version"} if rest[2:] else set()
    for name in differ(settings(rest[0]), settings(rest[1])):
        if name not in may and not (rest[2:] and name.startswith("part.")):
            print(name)


def engine():
    for line in text(run / "machines" / stage / "first" / "ledger.jsonl").splitlines():
        if '"engine_ready"' in line:
            said = json.loads(line)
            # which Roboglot it was does not matter here: that may have changed since, and is asked for by itself
            for name, value in sorted({"engine": said["engine"], **said["versions"]}.items()):
                if name != "roboglot":
                    print(name, value)
            return


{"sum": sums, "words": words, "plan": plan, "machines": how_machines, "parts": how_parts, "left": left, "cards": cards,
 "apart": apart, "engine": engine, "videos": videos}[what]()
EOF
}
most_usd() { if [ "${STAGE-}" = scored ] || [ -z "${STAGE-}" ]; then cat "$RUN/most-usd.txt" 2> /dev/null || echo 750; else echo 60; fi; }

# gate_1: the table of the 35 tasks, beside this script, and its one line.
gate_1() {
  local one folders=()
  for one in "$RUN/machines/$(cat "$RUN/same.txt" 2> /dev/null || echo none)"/same-[0-9]*/; do
    [ ! -s "$one/ledger.jsonl" ] || folders+=("$one")
  done
  [ "${#folders[@]}" -gt 0 ] || return 1
  "$PYTHON" -X utf8 "$TABLE_PY" --mine "$MINE" --last "$LAST" --out "$TABLE" "${folders[@]}" | tr -d '\r'
}

LINE=$(printf '=%.0s' {1..97})
box() { printf '\n\n%s\n%s\n%s\n' "$LINE" "$*" "$LINE"; }

# ── the window of one machine ─────────────────────────────────────────────────────────────────────────────────

# Shows what the machine says, also after the connection was gone, and until it is over.
follow() {
  local gone='' told=0
  touch "$DIR/shown.txt"
  while :; do
    show_new
    look
    case $STATE in
      running) gone='' told=0 ;;
      '')
        : "${gone:=$SECONDS}"
        if [ "$told" = 0 ]; then
          told=1
          say "$(clock)  (No connection just now. The machine works on by itself, and I go on trying.)"
        elif [ "$told" = 1 ] && [ $((SECONDS - gone)) -ge "$GONE_S" ]; then
          told=2
          say "$(clock)  (No connection for ten minutes. Look whether the machine still runs: $PLACE
       If it does, leave this window open. If it does not, its credit is used up or its owner took it away.
       Then destroy it, and type:  $ME lost $N)"
        fi
        sleep 15
        ;;
      *)
        show_new  # what came between the two
        return
        ;;
    esac
    # once it flies parts, its log has hardly a word, and the window of the check or of the scored run tells more
    if [ -e "$RUN/stage.txt" ] && [ "$STATE" = running ] && grep -q '^queue' "$DIR/tell.txt" 2> /dev/null; then return; fi
  done
}
show_new() {
  "${SSH[@]}" "$LOGIN" "bash full-run-box.sh follow $(stat -c %s "$DIR/shown.txt")" < /dev/null 2> /dev/null \
    | tee -a "$DIR/shown.txt"
}
look() { STATE=$(ask state); }

# begin: sends the machine what it needs and starts its work, which goes on where it stopped before.
begin() {
  local flags=''
  [ "$STATE" != "stopped key" ] || { rm -f "$DIR/has-$FLIES" && SECRET=''; }
  secret
  # A rehearsal in which nothing of NVIDIA's is downloaded says so here. Then the question is not asked
  # and no yes is passed on, and without one the set-up itself refuses to download.
  if [ "${NVIDIA-}" != none ]; then
    licence
    flags=--accept-isaac-licence
  fi
  # the first machine flies the 35 tasks, as long as the check has not begun. Of two windows one writes this file
  if the_35_are_ours; then flags+=" --same"; else flags+=" --no-same"; fi
  rm -f "$DIR/leaves.txt"
  on_github
  if [ ! -s "$DIR/login.txt" ]; then
    say "
That was all I need to know. Look in again in ten minutes, whether it says that your part is done."
    reach
    prepare
  fi
  send || die "Not everything got there. Type the same command again in a minute."
  on "bash full-run-box.sh start $flags" || die "It did not start. Copy this to Claude."
}

the_35_are_ours() {
  [ ! -e "$RUN/stage.txt" ] || return 1
  (set -C && echo "$N" > "$RUN/same.txt") 2> /dev/null || [ "$(cat "$RUN/same.txt" 2> /dev/null)" = "$N" ]
}

# one_machine: the window of machine N, from its first minute until it is ready.
one_machine() {
  local began n elsewhere=''
  hold "$DIR/watching" || die "Another window shows machine $N already."
  STATE=''
  if [ -s "$DIR/login.txt" ]; then
    reach
    look
  fi
  # one that is ready begins once more only for the 35 tasks, where the machine that had them is gone
  if [ "$STATE" != running ] && { [ "$STATE" != ready ] || { the_35_are_ours && ! gate_1 > /dev/null; }; }; then begin; fi
  trap 'printf "\n\nThis window stops looking. The machine works on by itself, and costs money. To come back:\n  %s\n" "$ME"; exit 130' INT
  tend_it "$N"
  follow
  for n in 1 2 3; do
    [ "$STATE" = "stopped by itself" ] || break
    say "
$(clock)  Its work was ended from outside. I let it go on where it was"
    begin
    follow
  done
  leave_off
  # the last files, for half an hour at most: the next window brings what is still missing then
  began=$SECONDS
  say "
$(clock)  Its last files come here, to $(shown "$DIR")"
  while [ $((SECONDS - began)) -lt "${LAST_S:-1800}" ]; do
    if hold "$DIR/tending"; then
      ! bring_home || ! all_home || break
    elif [ -e "$RUN/stage.txt" ]; then
      elsewhere=1
      break
    fi
    sleep "${AGAIN_S:-15}"
  done
  words_of_one
}

words_of_one() {
  local here="Everything that it wrote is here, each file held to its sum." stage
  stage=$(cat "$RUN/stage.txt" 2> /dev/null)
  if [ -n "${elsewhere-}" ]; then
    here="Its files come here in the window of $(called "$stage")."
  elif ! all_home; then
    here="SOME OF ITS FILES ARE STILL ON THE MACHINE. Do not destroy it. Type $ME once more, and they come."
  fi
  if [ "$STATE" = ready ] && [ "$(cat "$RUN/same.txt" 2> /dev/null)" = "$N" ] && [ ! -e "$RUN/stage.txt" ]; then
    box "GATE 1. $(gate_1)
  the table            $(shown "$TABLE")
  every flight         $(shown "$DIR")
$here

YOUR PART: go or no go. Tell Claude that the 35 tasks are in, and look at the table.
  Go:     Claude says when the last change, the declaration and the tag are in place. Meanwhile you may rent a second
          and a third machine, and type this script with the line of each, in a window of its own. Then type:
            $ME check
  No go:  destroy the machine: $PLACE
          $GOES
The machine costs money until you destroy it, also while it waits."
  elif [ "$STATE" = ready ]; then
    box "MACHINE $N IS READY. It has flown its first task. $here
$(if [ -z "$stage" ]; then echo "It flies nothing until you type, in any window:  $ME check"
    else echo "The window of $(called "$stage") takes it in by itself. If that is closed, type:  $ME $stage"; fi)"
  elif [ "$STATE" = "stopped same" ]; then
    box "THE 35 TASKS ARE NOT ALL FLOWN. $(gate_1)
  the table            $(shown "$TABLE")
  every flight         $(shown "$DIR")
$here

YOUR PART: tell Claude so, and look at the table. Then one of these:
  the rest is flown, and nothing twice that has landed:             $ME
  what has landed is enough for you, and you say go at gate 1:      $ME check
  no go:  destroy the machine: $PLACE
The machine costs money until you destroy it, also while it waits."
  elif [ "$STATE" = "stopped by itself" ]; then
    box "IT IS NOT THROUGH. The work on machine $N was ended from outside, several times. Tell Claude.
  what was said        $(shown "$DIR/log.txt")"
  elif [ "$STATE" = running ]; then
    box "MACHINE $N FLIES ITS SHARE. To see how it goes:  $ME $stage"
  else
    box "IT IS NOT THROUGH: $STATE. The last lines above say what to do.
  what was said        $(shown "$DIR/log.txt")
Tell Claude so. Claude reads it from there. The same command goes on where it stopped.

The machine costs money until you destroy it: $PLACE
$GOES
If nobody can put it right within the hour, destroy it."
  fi
  [ "$STATE" = ready ] && { [ -n "${elsewhere-}" ] || all_home; }
}

# ── the check and the scored run ──────────────────────────────────────────────────────────────────────────────

called() { if [ "$1" = check ]; then echo "the check"; else echo "the scored run"; fi; }

# What has to be there before the first scored episode, and is Claude's to do: the declaration in protocol.md, at the
# very commit that flies. That the commit is published is asked of each machine.
declared() {
  local page name='Kimi K3.1 Pro' url=${PROTOCOL:-$GITHUB/$COMMIT/docs/guides/robolab/protocol.md}
  [ "$FLIES" != claude ] || name='Claude Opus 5.6'
  page=$(curl -fsS -m 60 --retry 3 "$url" | tr -d '\r' | awk '/^## The scored run/ { on = 1; next } /^## / { on = 0 } on')
  [ -n "$page" ] || die "GitHub does not show protocol.md at ${COMMIT:0:8} just now, so I cannot see whether the scored run is declared.
Type the same command again in a few minutes. If it says so again, tell Claude: the commit may not be on GitHub."
  if [[ $page == *"Not declared yet"* ]]; then
    die "THE SCORED RUN IS NOT DECLARED YET, so nothing flies. By rule 5 of docs/guides/robolab/protocol.md that comes first.
Tell Claude: the declaration has to go into protocol.md, that commit has to be merged or tagged, and names-7.sh has to
name it. It names ${COMMIT:0:8} now. Then type the same command again."
  fi
  [[ $page == *"$name"* || $page == *"$(own_llm)"* ]] || die "THE DECLARATION NAMES ANOTHER PILOT. $name would fly, and protocol.md at ${COMMIT:0:8} does not have
that name under \"The scored run\". Tell Claude. Nothing has flown."
  printf '%s\n' "$page" > "$RUN/declaration.md"
}

gate_2() {
  local flown asked won answer=''
  read -r flown asked won _ <<< "$(reckon sum check)"
  [ "${flown:-0}" = "${asked:-1}" ] || die "GATE 2 COMES FIRST. Of the check ${flown:-0} of ${asked:-24} are flown. Type: $ME check"
  say "
Gate 2: $won of $asked were won in the check."
  if [ "$won" -le "$NO_UNTIL" ]; then
    die "By rule 4 of protocol.md $NO_UNTIL or fewer is NO GO, so the scored run does not begin. Tell Claude."
  elif [ "$won" -lt "$GO_FROM" ] && [ ! -s "$RUN/gate-2.txt" ]; then
    say "By rule 4 of protocol.md $GO_FROM or more is go, $NO_UNTIL or fewer is no go, and between them you decide."
    while [[ ! $answer =~ ^(go|no)$ ]]; do read -r -p "Type go, or no to stop here: " answer || answer=no; done
    [ "$answer" = go ] || die "Nothing was begun. The machines cost money until you destroy them."
    echo "$(date '+%Y-%m-%d %H:%M') go, typed on this PC, with $won of $asked" > "$RUN/gate-2.txt"
  fi
}

# fit N: whether that machine would fly this stage with the very same settings as all others. It gets the version that
# flies first, where it has another one. 1 is not yet, and a file unfit.txt says why it is never.
fit() {
  local said want engine
  at "$1"
  want="$COMMIT $(own_llm)"
  [ "$(cat "$DIR/fit-$STAGE.txt" 2> /dev/null)" != "$want" ] || return 0
  rm -f "$DIR/fit-$STAGE.txt"
  [ "$(silent_s)" -lt "$GONE_S" ] && [ "$(told set-up)" = done ] && [ ! -e "$DIR/leaves.txt" ] || return 1
  if [ "$(told commit) $(told flies)" != "$want" ] || [ "$(told has)" != "$COMMIT" ] || ! [ -e "$DIR/has-$FLIES" ]; then
    [ "$(told state)" != running ] || return 1
    [ "$(cat "$DIR/sent-$STAGE.txt" 2> /dev/null)" != "$want" ] || { unfit "it was given the version that flies, and ended with: $(told state)"; return 1; }
    say "$(clock)  Machine $N gets the version that flies, ${COMMIT:0:8}"
    secret && send && on "bash full-run-box.sh start --no-same" > /dev/null && echo "$want" > "$DIR/sent-$STAGE.txt"
    sleep 5
    tell
    return 1
  fi
  engine=$(reckon engine "$N")
  [ -n "$engine" ] || return 1  # its first flight is not here yet
  say "$(clock)  Machine $N is asked with what it would fly $(called "$STAGE")"
  "${SSH[@]}" "$LOGIN" "bash full-run-box.sh settings $STAGE 1 $STAGE_PARTS" < /dev/null > "$DIR/settings-$STAGE.txt" 2> "$DIR/settings-said.txt"
  if ! grep -q '^settings' "$DIR/settings-$STAGE.txt"; then
    if grep -q "on main or at a tag" "$DIR/settings-said.txt"; then
      die "THE VERSION THAT FLIES IS NOT PUBLISHED, so nothing flies. ${COMMIT:0:8} is neither on main nor at a tag, and the entry
links to it. Tell Claude: the merge and the tag are still to be done. Then type the same command again."
    fi
    [ "$(silent_s)" -ge 120 ] || unfit "$(grep -a . "$DIR/settings-said.txt" | tail -n 1 | cut -c1-200)"
    return 1
  fi
  if [ "$STAGE" = scored ]; then
    said=$(reckon apart scored "$(win "$RUN/settings-check.txt")" "$(win "$DIR/settings-scored.txt")" check)
    [ -z "$said" ] || die "THE SCORED RUN WOULD NOT FLY WHAT THE CHECK HAS FLOWN. It differs in: ${said//$'\n'/, }
By rule 4 of protocol.md the check comes after the last change. Tell Claude. Nothing has flown."
  fi
  if [ -s "$RUN/settings-$STAGE.txt" ]; then
    said=$(reckon apart "$STAGE" "$(win "$RUN/settings-$STAGE.txt")" "$(win "$DIR/settings-$STAGE.txt")")
    [ -z "$said" ] || { unfit "it would fly with other settings than the first one: ${said//$'\n'/, }"; return 1; }
  else
    cp "$DIR/settings-$STAGE.txt" "$RUN/settings-$STAGE.txt"
  fi
  # the parts go together only where every simulator is made of the same versions, and that is known before they fly
  [ -s "$RUN/engine-$STAGE.txt" ] || echo "$engine" > "$RUN/engine-$STAGE.txt"
  said=$(grep -vxFf "$RUN/engine-$STAGE.txt" <<< "$engine")
  [ -z "$said" ] || { unfit "its simulator is made of another version than the first one's: ${said//$'\n'/, }"; return 1; }
  rm -f "$DIR/unfit.txt"
  echo "$want" > "$DIR/fit-$STAGE.txt"
}
unfit() {
  [ "$(cat "$DIR/unfit.txt" 2> /dev/null)" = "$*" ] || say "
$(clock)  MACHINE $N CANNOT FLY WITH THE OTHERS: $*. Tell Claude. The others go on without it."
  echo "$*" > "$DIR/unfit.txt"
}
own_llm() { if [ "$FLIES" = claude ]; then echo claude-opus-5-6; else echo moonshotai/Kimi-K3.1-Pro; fi; }
win() { cygpath -m "$1" 2> /dev/null || echo "$1"; }

# hand NAME: the machine whose part this is gets it. Who that is was written down before, so that no other one gets it
# as well where this window is closed in the middle. If it began on another machine, what is here of it goes there
# first, all but the videos, and it goes on behind the last episode that landed.
hand() {
  local name=$1 line="${1%-*} ${1##*-} $STAGE_PARTS" LIMIT_S=900
  at "$(owner "$name")"
  if [ -s "$RUN/parts/$name.small.tar.gz" ] && ! told folder | grep "^$name " > /dev/null; then
    say "$(clock)  Part ${name##*-} goes on on machine $N, behind what has landed of it"
    tar -xzf "$RUN/parts/$name.small.tar.gz" -C "$RUN/parts" || return 1  # where a window was closed while it did that
    tar -czf "$RUN/parts/$name.goes.tar.gz" -C "$RUN/parts" --exclude='*.mp4' --exclude='*.hdf5' --exclude='*.lock' "$name" \
      && on "bash full-run-box.sh take $name" "$RUN/parts/$name.goes.tar.gz" | grep -q 'it is here' || return 1
    rm -f "$RUN/parts/$name".{goes.tar.gz,since,whole}
  fi
  echo "$line" > "$DIR/queue.txt"
  on "bash full-run-box.sh queue" "$DIR/queue.txt" | grep -x "$line" > /dev/null
}

# act: does what the plan says. Where one line does not go through, those that count on it wait for the next round.
act() {
  local what a b c kept=1 name handed=' '
  LEFT=1 FLYING=1
  while read -r what a b c <&7; do
    case $what in
      allow)
        [ "$kept" = 1 ] && at "$a" && [ "$(ask "allow $b")" = "$b" ] && echo "$b" > "$DIR/allow.txt" || kept=0
        ;;
      assign) echo "$b" > "$RUN/parts/$a.owner" && hand "$a" && handed+="$a " || kept=0 ;;
      move)
        at "$b"
        if [ "$(ask "give $a")" = given ]; then
          echo "$c" > "$RUN/parts/$a.owner"
          say "$(clock)  Part ${a##*-} goes from machine $b to machine $c. Nobody had begun it"
          hand "$a" && handed+="$a " || kept=0
        else kept=0; fi
        ;;
      start) starts "$a" "$b" ;;
      end) LEFT=$a FLYING=$b ;;
    esac
  done 7<<< "$(reckon plan "$STAGE")"
  # a part whose machine has not heard of it, as where the connection broke just then
  for name in $(compgen -G "$RUN/parts/$STAGE-*.owner"); do
    name=$(basename "$name" .owner)
    [[ $handed != *" $name "* ]] || continue
    at "$(owner "$name")"
    [ ! -e "$DIR/gone.txt" ] && [ ! -e "$DIR/leaves.txt" ] && [ "$(silent_s)" -le $((GONE_S / 2)) ] || continue
    told queue | grep "^${name%-*} ${name##*-} " > /dev/null || hand "$name"
  done
}
# starts N STATE: has it go on with what it still has to fly. One that waits for somebody is not started by itself: the
# first time in this window it is, since somebody has just typed the word. One that had used up its money goes on once it
# may cost more, and one whose work was ended from outside does so five times.
declare -A STARTED=() TIMES=()
starts() {
  at "$1"
  [ $((SECONDS - ${STARTED[$1]:--999})) -ge 60 ] || return 0
  case $2 in
    enough) [ -z "${STARTED[$1]-}" ] && [ ! -e "$RUN/enough.txt" ] || return 0 ;;
    stuck) [ -z "${STARTED[$1]-}" ] || return 0 ;;
    money) [ "$(cat "$DIR/allow.txt" 2> /dev/null)" != "$(cat "$DIR/stopped-at.txt" 2> /dev/null)" ] || return 0 ;;
    stopped-by-itself)
      TIMES[$1]=$((${TIMES[$1]:-0} + 1))
      [ "${TIMES[$1]}" -le 5 ] || return 0
      say "$(clock)  The work on machine $1 was ended from outside. I let it go on where it was"
      ;;
  esac
  cp "$DIR/allow.txt" "$DIR/stopped-at.txt" 2> /dev/null
  STARTED[$1]=$SECONDS
  on 'bash full-run-box.sh start --no-same' > /dev/null && say "$(clock)  Machine $1 flies" && sleep 2 && tell
}

# news: what the machines have said since, each line with the number of its machine.
declare -A SHOWN=()
news() {
  local one size
  for one in $(machines); do
    [ -s "$RUN/machines/$one/fit-$STAGE.txt" ] && [ -e "$RUN/machines/$one/log.txt" ] || continue
    size=$(stat -c %s "$RUN/machines/$one/log.txt")
    if [ -n "${SHOWN[$one]-}" ] && [ "$size" -gt "${SHOWN[$one]}" ]; then
      tail -c "+$((SHOWN[$one] + 1))" "$RUN/machines/$one/log.txt" | head -c $((size - SHOWN[$one])) | grep -a . \
        | grep -av ' done before: ' | sed "s/^/machine $one: /"
    fi
    SHOWN[$one]=$size
  done
}

# fly STAGE: the check or the scored run, from its first part to the last file that is here.
fly() {
  local one said=-9999 acted=-9999 idle='' quiet=0 ready still=''
  STAGE=$1 STAGE_PARTS=$SCORED_PARTS
  [ "$STAGE" = scored ] || STAGE_PARTS=$CHECK_PARTS
  [ -n "$RUN" ] && [ -n "$(machines)" ] || die "There is no machine yet. $LOOKS"
  hold "$RUN/window" || die "Another window does that already. Look at it, or close it and type this again. This only looks:  $ME status"
  [ "$STAGE" = check ] || gate_2
  [ "$STAGE" = scored ] || ! begun scored || die "The scored run has begun, so the check is over. Type: $ME scored"
  one=$(cat "$RUN/same.txt" 2> /dev/null)
  if [ ! -e "$RUN/stage.txt" ] && [ -n "$one" ] && [ ! -e "$RUN/machines/$one/gone.txt" ]; then
    at "$one"
    [ ! -s "$DIR/login.txt" ] || tell
    [ "$(told state)" != running ] || [ "$(told same)" != asked ] || die "GATE 1 COMES FIRST. Machine $one is not through with the 35 practice tasks, and their table is that gate.
Wait for it:  $ME
Or type this, and it finishes what is in the air and begins no more of them:  $ME enough"
  fi
  echo "$STAGE" > "$RUN/stage.txt"
  settled
  on_github
  # what was asked of the machines before is asked anew, as long as nothing of this has flown
  begun "$STAGE" || rm -f "$RUN/settings-$STAGE.txt" "$RUN/engine-$STAGE.txt" "$RUN"/machines/*/"fit-$STAGE.txt"
  rm -f "$RUN/enough.txt" "$RUN"/machines/*/{"sent-$STAGE",unfit}.txt
  if [ "$STAGE" = check ]; then
    say "
GO at gate 1. The check: $CHECK_ALL tasks that nobody has practised, once each. No name is shown, and nobody looks up which
ones were lost before the scored run is over."
  else
    declared
    [ -z "${MOST_USD-}" ] || echo "$MOST_USD" > "$RUN/most-usd.txt"
    say "
THE SCORED RUN: $SCORED_ALL episodes in $SCORED_PARTS parts. What is flown counts as it lands, and nothing is flown twice."
  fi
  trap 'printf "\n\nThis window stops looking, and brings nothing home any more. The machines work on by themselves. To come back:\n  %s\n" "$ME '"$STAGE"'"; exit 130' INT
  for one in $(machines); do
    at "$one"
    [ -s "$DIR/login.txt" ] && tell || continue
    # its key was refused while nothing was in the air, and the same word was typed once more: so another one goes there
    if told waits | grep -qiE '(^|[^0-9])40[13]([^0-9]|$)|authentic|oauth|api key'; then
      rm -f "$DIR/has-$FLIES"
      secret
      send_secret || say "Machine $one did not take it. Type the same once more."
    fi
  done
  if begun "$STAGE"; then  # what is here may be of last night, and a number of then would be taken for one of now
    say "
$(clock)  What the machines have flown meanwhile comes here first. That takes a minute or two"
    said=$((SECONDS - SAY_S + 60))
  fi
  while :; do
    hold "$RUN/window" || die "Another window does this now, so this one stops."
    tend_all
    ready=0
    for one in $(machines); do ! fit "$one" || ready=$((ready + 1)); done
    news
    if [ $((SECONDS - acted)) -ge "${ACT_S:-45}" ]; then
      acted=$SECONDS
      act
      if [ $((SECONDS - said)) -ge "$SAY_S" ] && begun "$STAGE"; then
        said=$SECONDS
        say "" "$(reckon words "$STAGE")"
      elif ! begun "$STAGE" && [ "$still" != "$ready" ]; then
        still=$ready
        say "$(clock)  No machine is ready yet. I wait for the first one"
      fi
      if [ "$LEFT" = 0 ]; then break; fi
      # nobody flies, and nobody is about to
      if [ "$FLYING" = 0 ] && begun "$STAGE" && [ "$ready" -gt 0 ]; then
        : "${idle:=$SECONDS}"
        quiet=$((quiet + 1))  # on a PC that is busy itself a round takes minutes, so it is not by the time alone
        if [ $((SECONDS - idle)) -ge "${IDLE_S:-180}" ] && [ "$quiet" -ge 4 ]; then
          news
          not_through
          return 1
        fi
      else
        idle='' quiet=0
      fi
    fi
    sleep "${TICK_S:-15}"
  done
  news
  say "" "$(reckon words "$STAGE")" "
$(clock)  All is flown. The last files come here, each is held to its sum"
  said=$SECONDS
  while ! parts_home; do
    tend_all
    sleep "${AGAIN_S:-15}"
    [ $((SECONDS - said)) -ge "$SAY_S" ] || continue
    said=$SECONDS
    still_there
  done
  leave_off
  stage_words
}
# parts_home: whether every part of the stage is here whole.
parts_home() {
  local k
  for ((k = 1; k <= STAGE_PARTS; k++)); do [ -s "$RUN/parts/$STAGE-$k.whole" ] || return 1; done
}

# still_there: which files are still to come, and what to do about a machine that does not answer.
still_there() {
  local k name
  reckon videos "$STAGE"
  for ((k = 1; k <= STAGE_PARTS; k++)); do
    name=$STAGE-$k
    [ ! -s "$RUN/parts/$name.whole" ] || continue
    at "$(owner "$name")"
    if [ "$(silent_s)" -lt "$GONE_S" ]; then
      say "$(clock)  Still coming from machine $N: $(grep -vcxFf "$RUN/parts/$name.have" "$RUN/parts/$name.list" 2> /dev/null || true) videos of part $k, and the check of all its files"
    else
      say "$(clock)  MACHINE $N HAS NOT ANSWERED for $(($(silent_s) / 60)) minutes, and some videos of part $k are still on it. All its episodes are here.
       Look whether it runs: $PLACE  If it does, wait. If it is gone for good, type in another window:  $ME lost $N"
    fi
  done
}

not_through() {
  leave_off
  box "NOTHING FLIES, AND $(called "$STAGE" | tr a-z A-Z) IS NOT THROUGH.
$(reckon words "$STAGE")
$(reckon machines "$STAGE")

What has landed is safe, and none of it is flown again. To go on:  $ME $STAGE
If it stops here again, or a line above says so, tell Claude. The machines cost money meanwhile."
}

stage_words() {
  local flown asked won usd
  read -r flown asked won usd _ <<< "$(reckon sum "$STAGE")"
  if [ "$STAGE" = check ]; then
    box "GATE 2. $won of $asked were won in the check$([ "$FLIES" = claude ] || echo ", for \$$usd at Nebius").
By rule 4 of protocol.md $GO_FROM or more is go, $NO_UNTIL or fewer is no go, and between them you decide.
  $(if [ "$won" -ge "$GO_FROM" ]; then echo "So it is GO. Type:  $ME scored"
      elif [ "$won" -le "$NO_UNTIL" ]; then echo "So it is NO GO. Tell Claude. Destroy the machines, they cost money until then"
      else echo "So you decide. Go is:  $ME scored"; fi)"
  else
    box "THE SCORED RUN IS FLOWN: $won of $asked won, $(awk "BEGIN { printf \"%.1f\", 100 * $won / $asked }") %$([ "$FLIES" = claude ] || echo ", for \$$usd at Nebius").
All parts are here, each file held to its sum: $(shown "$RUN/parts")

NOW DESTROY THE MACHINES. They cost money until then: https://cloud.vast.ai/instances/
At Vast the trash can is Destroy. The square is only Stop, and that goes on costing.
Then type:  $ME join"
  fi
}

# ── a machine that is gone ────────────────────────────────────────────────────────────────────────────────────

lost() {
  local answer='' name names=() last left events begun=0
  [ -n "$RUN" ] && [ -s "$RUN/machines/${1:-none}/machine.txt" ] || die "Which one? Type:  $ME status"
  at "$1"
  [ ! -e "$DIR/gone.txt" ] || die "Machine $1 was given up before: it $(cat "$DIR/gone.txt")"
  for name in $(compgen -G "$RUN/parts/*.owner"); do
    name=$(basename "$name" .owner)
    [ "$(owner "$name")" != "$N" ] || names+=("$name")
  done
  if [ -s "$DIR/login.txt" ] && tell; then
    touch "$DIR/leaves.txt"  # so that the window of the run gives it nothing more, and does not start it again
    for name in "${names[@]}"; do [ "$(ask "give $name")" = given ] || begun=1; done
    if [ "$begun" = 1 ] || [ -n "$(told folder)" ]; then
      say "
Machine $N answers, so nothing of it has to be lost. I let it finish what is in the air, which takes up to an hour and a
half, and bring all of it here. Then the others take over. Leave this window open, or type the same later."
      on 'bash full-run-box.sh enough' > /dev/null
      until [ "$(told state)" != running ] && all_home; do
        # the window of the run may be bringing it home already
        if hold "$DIR/tending"; then bring_home; fi
        sleep "${AGAIN_S:-15}"
      done
      [ "${#names[@]}" = 0 ] || on "bash full-run-box.sh leave ${names[*]}" > /dev/null || die "It did not go through. Type it once more."
    fi
    echo "was let go on $(date '+%d %B at %H:%M'), and all of it is here" > "$DIR/gone.txt"
  else
    last=$(cat "$DIR/seen.txt" 2> /dev/null || echo 0)
    say "
Machine $N does not answer. Its last word came on $(date -d "@$last" '+%d %B at %H:%M'), and what it had flown until then is here.
If it still runs, it flies on by itself, and another machine would fly the same episodes a second time. So look:
  $PLACE
Is it not there any more, or have you destroyed it just now? Then type destroyed. If it is there and runs, type no, and
wait until it answers again."
    while [[ ! $answer =~ ^(destroyed|no)$ ]]; do read -r -p "destroyed or no: " answer || answer=no; done
    [ "$answer" = destroyed ] || die "Nothing was changed."
    for STAGE in check scored; do
      while read -r name left events; do
        [ "$(owner "$name")" = "$N" ] && [ "$events" = 1 ] && [ ! -s "$RUN/parts/$name.whole" ] || continue
        if [ "$left" = 0 ]; then
          # all of it was flown, and some of its videos are gone for good: nobody waits for them any more
          echo "as far as it came" > "$RUN/parts/$name.whole"
          echo "* Machine $N was lost when all episodes of part ${name#*-} of $(called "$STAGE") had landed, and before all videos of them
  were copied. Those are gone." >> "$RUN/for-the-notes.txt"
        else
          echo "* Machine $N was lost while part ${name#*-} of $(called "$STAGE") was on it. The last copy of that is of
  $(date -d "@$last" '+%d %B %Y, %H:%M'), and $left of its episodes were left then. Those that were in the air count as failures.
  What it may have flown after that nobody knows, and another machine has flown it." >> "$RUN/for-the-notes.txt"
        fi
      done <<< "$(reckon left "$STAGE")"
    done
    echo "was lost. Its last word came on $(date -d "@$last" '+%d %B at %H:%M')" > "$DIR/gone.txt"
  fi
  # the next machine that is set up flies the 35 tasks anew, if this one had not flown them all
  [ "$(cat "$RUN/same.txt" 2> /dev/null)" != "$N" ] || [ "$(told same)" = in ] || rm -f "$RUN/same.txt"
  say "
Machine $N is given up. $(if [ -s "$RUN/stage.txt" ]; then echo "The others take over what it has not flown, in the window of $(called "$(cat "$RUN/stage.txt")"). If that is
closed, type:  $ME $(cat "$RUN/stage.txt")"; fi)
If it is still rented, destroy it: $PLACE"
}

# ── the entry ─────────────────────────────────────────────────────────────────────────────────────────────────

# join: the same version of our code that has flown is fetched once more, for this PC, and does the rest.
join() {
  local k missing=() paths=() code=$RUN/code bin cards flown asked
  STAGE=scored STAGE_PARTS=$SCORED_PARTS
  [ -n "$RUN" ] && begun scored || die "The scored run has not begun yet."
  settled
  read -r flown asked _ <<< "$(reckon sum scored)"
  [ "$flown" = "$asked" ] || die "THE SCORED RUN IS NOT THROUGH: $flown of $asked are flown. Type: $ME scored"
  for ((k = 1; k <= SCORED_PARTS; k++)); do [ -s "$RUN/parts/scored-$k.whole" ] || missing+=("$k"); done
  [ "${#missing[@]}" = 0 ] || die "Not all files of these parts are here yet: ${missing[*]}. Do not destroy their machines. Type: $ME scored"
  command -v uv > /dev/null || die "uv is not in this window's path. Tell Claude."
  # in a folder of its own: nothing of what is installed here is used, and nothing of it is changed
  export UV_LINK_MODE=copy PYTHONUTF8=1 ROBOGLOT_MEMORY_DIR=$RUN/none ROBOGLOT_REGISTRY_DIR=$RUN/none
  # git looks for a repository no higher than here: this folder may lie inside of another one
  GIT_CEILING_DIRECTORIES=$(win "$RUN")
  export GIT_CEILING_DIRECTORIES
  if [ "$(git -C "$code" rev-parse HEAD 2> /dev/null)" != "$COMMIT" ]; then
    say "$(clock)  Our code at ${COMMIT:0:8} comes here, as it has flown. 100 MB"
    [ -d "$code/.git" ] || git init --quiet "$code" || die "That did not go through. Type the same again."
    git -C "$code" config core.longpaths true && git -C "$code" config core.autocrlf false
    git -C "$code" fetch --quiet --depth 1 "$REPOSITORY" "$COMMIT" && git -C "$code" checkout --quiet --detach "$COMMIT" \
      || die "GitHub did not give ${COMMIT:0:8}. Type the same again."
  fi
  say "$(clock)  What it needs is put beside it"
  (cd "$code" && uv sync --locked --quiet) || die "That did not go through. Type the same again. If it stops here again, tell Claude."
  bin=$code/.venv/bin
  [ -d "$bin" ] || bin=$code/.venv/Scripts
  if [ ! -d "$RUN/scored" ]; then
    say "$(clock)  The $SCORED_PARTS parts are put together and checked"
    rm -rf "$RUN/scored.building"
    for ((k = 1; k <= SCORED_PARTS; k++)); do paths+=("$(win "$RUN/parts/scored-$k")"); done
    "$bin/roboglot-robolab" join "$(win "$RUN/scored")" "${paths[@]}" > "$RUN/join.txt" 2>&1 || die "THE PARTS DO NOT GO TOGETHER. Nothing of them was changed. Tell Claude. It says why in $(shown "$RUN/join.txt"):
$(head -n 12 "$RUN/join.txt" | cut -c1-200)"
  fi
  cards=$(reckon cards scored)
  say "$(clock)  The entry is packed"
  rm -rf "$RUN/entry.building"
  [ ! -e "$RUN/entry" ] || mv "$RUN/entry" "$RUN/entry-before-$(date +%Y%m%d-%H%M%S)"
  "$bin/roboglot-robolab" pack "$(win "$RUN/scored")" "$(win "$RUN/entry")" --sim-gpu "$cards" \
    --isaac-version "IsaacLab 2.2 / IsaacSim 5.0" ${PACK_MORE-} > "$RUN/pack.txt" 2>&1 \
    || die "THE ENTRY IS NOT PACKED. Tell Claude. It says why in $(shown "$RUN/pack.txt"):
$(head -n 12 "$RUN/pack.txt" | cut -c1-200)"
  box "THE ENTRY IS PACKED: $(shown "$RUN/entry")
$(head -n 20 "$RUN/pack.txt" | cut -c1-300)
$(if [ -s "$RUN/for-the-notes.txt" ]; then echo "
This has to stand in its notes:" && cat "$RUN/for-the-notes.txt"; fi)
Read form.md there first. What stands in it in brackets is still to be filled in. Nothing was sent to anybody.
Tell Claude that the entry is packed."
}

# ── how all of it stands ──────────────────────────────────────────────────────────────────────────────────────

status() {
  local one open=0 behind=0 stage
  [ -n "$RUN" ] || die "Nothing was begun yet. $LOOKS"
  [ -z "$(machines)" ] || say "$(clock)  I ask the machines. One that does not answer takes up to a minute"
  for one in $(machines); do
    at "$one"
    [ -s "$DIR/login.txt" ] || continue
    # where no window brings things home, this does it once, without the videos
    if hold "$DIR/tending"; then BATCH=0 KEEP_S=0 bring_home; rm -rf "$DIR/tending"; else open=1; fi
    all_home || behind=1
  done
  say "$(clock)  In $(shown "$RUN")" "$(reckon machines scored)"
  ! one=$(gate_1 2> /dev/null) || say "" "The practice tasks: $one"
  for stage in check scored; do
    STAGE=$stage
    ! begun "$stage" || say "" "$(reckon words "$stage")" "$(reckon parts "$stage")"
  done
  [ "$open" = 1 ] || [ "$behind" = 0 ] \
    || say "" "NO WINDOW BRINGS THE RESULTS HERE JUST NOW. Videos stay on the machines until one does:  $ME"
}

# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

WORD=${1-} STATE='' STAGE=''
LOOKS="It looks like this for a machine at Vast, with the quotes:
  $ME 'ssh -p 50983 root@1.2.3.4'"
case $WORD in
  offers)
    offers
    exit
    ;;
  help | -h | --help)
    sed -n '2,/^set -/ { /^#/ s/^# \{0,1\}//p }' "${BASH_SOURCE[0]}"
    exit
    ;;
esac

[ -n "$PYTHON" ] || die "There is no Python here. Tell Claude."
[ -s "$KEY" ] || die "The key for the machines is not at $KEY. Tell Claude."
NAMES=$(beside names-7.sh) && BOX_SH=$(beside full-run-box.sh) && SAME=$(beside same-35.txt) && MINE=$(beside mine-35.json) \
  && LAST=$(beside last-35.json) && TABLE_PY=$(beside gate-1.py) && FACTS=$(beside facts.py) \
  || die "A file is missing beside this one, in $HERE: names-7.sh, full-run-box.sh, same-35.txt, mine-35.json, last-35.json,
gate-1.py or facts.py. Tell Claude."
TABLE=$HERE/gate-1.md
[[ ${PILOT-} =~ ^(|kimi|claude)$ ]] || die "PILOT is kimi or claude here, and '$PILOT' is neither."
[[ ${MOST_USD-} =~ ^([1-9][0-9]{0,3})?$ ]] || die "MOST_USD is whole dollars, such as 900, and not '$MOST_USD'."
mkdir -p "$RESULTS" || die "This folder cannot be made: $RESULTS"
# who flies: what was said the last time, until the check has begun
FLIES=${PILOT:-$(cat "$RUN/pilot.txt" 2> /dev/null || echo kimi)}
if [ -n "$RUN" ] && { begun check || begun scored; } && [ "$FLIES" != "$(cat "$RUN/pilot.txt" 2> /dev/null)" ]; then
  die "The check was begun by the pilot '$(cat "$RUN/pilot.txt")', so '$FLIES' cannot go on with it. Another pilot needs a check of its own.
Type the same without PILOT=, or tell Claude."
fi
[ -z "$RUN" ] || echo "$FLIES" > "$RUN/pilot.txt"

new_machine() {
  local n
  n=$(($(ls "$RUN/machines" 2> /dev/null | sort -n | tail -n 1) + 1))
  until mkdir "$RUN/machines/$n" 2> /dev/null; do n=$((n + 1)); done
  echo "$WHO@$HOST $PORT" > "$RUN/machines/$n/machine.txt"
  at "$n"
}

# All of this is read before any of it runs, so this file may be replaced while a window of it is open.
{
case $WORD in
  check | scored)
    stay_awake
    fly "$WORD"
    ;;
  join) join ;;
  status) status ;;
  lost) lost "${2-}" ;;
  enough)
    [ -n "$RUN" ] || die "Nothing flies."
    touch "$RUN/enough.txt"
    for one in $(machines); do
      at "$one"
      [ -s "$DIR/login.txt" ] || continue
      ask enough > /dev/null && say "Machine $one begins no more flights. What is in the air is finished, which takes up to an hour and a half." \
        || say "MACHINE $one DID NOT ANSWER. Type it once more in a minute."
    done
    ;;
  shell)
    one=${2:-$(machines | tail -n 1)}
    [ -s "$RUN/machines/$one/machine.txt" ] || die "There is no machine '$one'."
    at "$one"
    exec "${SSH[@]}" -t "$LOGIN"
    ;;
  '')
    [ -n "$RUN" ] && [ -n "$(machines)" ] || die "Which machine? $LOOKS"
    stay_awake
    if [ -s "$RUN/stage.txt" ]; then
      fly "$(cat "$RUN/stage.txt")"
    else
      at "$(machines | tail -n 1)"
      settled
      one_machine
    fi
    ;;
  *)
    [[ "$*" =~ ([A-Za-z0-9_][A-Za-z0-9_.-]*)@([A-Za-z0-9][A-Za-z0-9.-]*) ]] || die "I find no address in: $*
$LOOKS"
    WHO=${BASH_REMATCH[1]} HOST=${BASH_REMATCH[2]} PORT=22
    [[ ! "$*" =~ -p[[:space:]]*([0-9]+) ]] || PORT=${BASH_REMATCH[1]}
    # a run whose entry is packed is over, and NEW=yes in front of the line leaves any other one
    if [ -z "$RUN" ] || [ -e "$RUN/entry" ] || [ -n "${NEW-}" ]; then
      RUN=$RESULTS/$(date +%Y-%m-%d-%H%M)-full-run
      mkdir -p "$RUN"/{machines,parts}
      echo "In here, and in quiet/ of each machine, stand the names of tasks that nobody has practised, and what came of them.
Nobody opens that before the scored run is over, and Claude does not either. Numbers are shown by: $ME status" \
        > "$RUN/parts/NOT-BEFORE-THE-SCORED-RUN-IS-OVER.txt"
      FLIES=${PILOT:-kimi}
      echo "$FLIES" > "$RUN/pilot.txt"
    fi
    settled
    # the same machine as before has its folder already
    one=''
    for n in $(machines); do ! grep -qxF "$WHO@$HOST $PORT" "$RUN/machines/$n/machine.txt" || one=$n; done
    if [ -n "$one" ]; then at "$one"; else new_machine; fi
    if [ -s "$DIR/login.txt" ] && [[ $("${SSH[@]}" "$LOGIN" true 2>&1 < /dev/null) == *"ost key"* ]]; then
      say "This is another machine at the address of machine $N, so it begins anew. If machine $N flew a share:  $ME lost $N"
      new_machine
    fi
    stay_awake
    one_machine
    ;;
esac
exit
}
