#!/usr/bin/env bash
# The first test, from this PC: an open LLM flies one practice task once on a rented machine, in NVIDIA's
# real simulator, and the packed result comes back here. The LLM is Kimi K3.1 Pro, or NVIDIA's Nemotron 3.5
# Super VL where PILOT=nemotron stands in front of the command.
#
#   bash first-test.sh offers     what a machine that will do costs at this moment, at Vast and at Shadeform
#   bash first-test.sh 'ssh -p 50983 root@1.2.3.4'   on the machine that Vast shows by this line
#   bash first-test.sh shadeform@1.2.3.4             or on Shadeform's, by its address
#   bash first-test.sh            goes on with the machine of the last time, or shows how it stands
#   bash first-test.sh again      the same machine flies once more, without setting it up again
#   bash first-test.sh compare    after the test the same machine flies the 35 tasks that Kimi has flown in
#                                 Claude's own simulator, and a table holds the two against each other. With the
#                                 machine's line behind it: the test and the comparison in one go
#   bash first-test.sh enough     the comparison ends once the flights in the air are over
#   bash first-test.sh shell      a window on the machine
#
# The comparison begins no more flights once it has cost $60 at Nebius. MOST_USD=90 in front of the command changes that.
#
# It asks two things: the key of Nebius, where .env has none, and whether you agree to NVIDIA's licence.
# The rest it does itself. The machine works on its own: this window, or the PC, may be closed.
set -uo pipefail

RESULTS=${RESULTS:-/d/robolab-results}
ENV_FILE=${ENV_FILE:-/d/Development/roboglot/.env}
KEY=${KEY:-$HOME/.ssh/robolab_box}
GITHUB=https://raw.githubusercontent.com/rokbenko/roboglot
LICENCE_URL=https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/NVIDIA_Omniverse_License_Agreement.html
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ME="bash $HERE/$(basename "${BASH_SOURCE[0]}")"

say() { printf '%s\n' "$*"; }
die() {
  printf '\n%s\n' "$*"
  exit 1
}
clock() { date +%H:%M; }
# shown PATH: as Windows writes it, where this is Windows.
shown() { cygpath -w "$1" 2> /dev/null || echo "$1"; }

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

# What a machine that fits costs at this moment, at Vast and at Shadeform, the cheapest for the test and the
# comparison together first. Both lists are public and need no account.
offers() {
  local python vast shadeform
  for python in python python3 ''; do "$python" -c 1 2> /dev/null && break; done
  [ -n "$python" ] || die "there is no Python here"
  vast=$(curl -sS -m 60 -G https://console.vast.ai/api/v0/bundles/ --data-urlencode 'q={"rentable":{"eq":true},
    "rented":{"eq":false},"num_gpus":{"eq":1},"vms_enabled":{"eq":true},"gpu_ram":{"gte":23000},
    "disk_space":{"gte":200},"cpu_ram":{"gte":45000},"cpu_cores_effective":{"gte":8},"inet_down":{"gte":500},
    "reliability2":{"gte":0.97},"cuda_max_good":{"gte":13.0},"duration":{"gte":172800},
    "verified":{"eq":true},"type":"on-demand","order":[["dph_total","asc"]],"allocated_storage":200,
    "limit":1000}')
  shadeform=$(curl -sS -m 60 'https://api.shadeform.ai/v1/instances/types?available=true&num_gpus=1')
  printf '%s\n=====\n%s\n' "$vast" "$shadeform" | "$python" -c '
import json, re, sys

hours, gigabytes = 4, 60  # what the test is reckoned with
least_cuda = 13  # as asked of Vast above: an older driver has not been tried
providers = {"massedcompute": "Massed Compute", "excesssupply": "Excess Supply", "lambdalabs": "Lambda Labs"}
drawing = "A4500", "A5000", "A5500", "A6000", "A40", "L40", "L40S"  # cards for drawing, beside all named RTX


def more(sizes):
    """The hours of the comparison, by a guess of how many flights such a machine carries at once."""
    return 6 if sizes[0] >= 45 and sizes[2] >= 12 else 12


def draws(card):
    return any(word.startswith("RTX") or word in drawing for word in card.replace("_", " ").split())


def at_vast(said):
    for one in said["offers"]:
        price, traffic = one["dph_total"], one.get("internet_down_cost_per_tb") or 0
        sizes = one["gpu_ram"] / 1024, one["cpu_ram"] / 1024, one["cpu_cores_effective"]
        if draws(one["gpu_name"]):
            loads = gigabytes / 1000 * traffic
            yield (hours + more(sizes)) * price + loads, hours * price + loads, price, "Vast", one["gpu_name"], *sizes, money(traffic), str(one["geolocation"])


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
            card = card.replace("RTX6000Ada", "RTX 6000 Ada")  # as its page writes it
            yield (hours + more(sizes)) * price, hours * price, price, "Shadeform", card, *sizes, "none", f"{provider}, {where[0]}"


def money(what, places=2):
    return f"${what:.{places}f}"


found = []
for place, rows, most, text in zip(
    ("Vast", "Shadeform"), (at_vast, at_shadeform), (9, 3), sys.stdin.read().split("\n=====\n")
):
    try:
        found += sorted(rows(json.loads(text)))[:most]
    except (KeyError, TypeError, ValueError):
        print(f"The list of {place} did not come just now. Ask again in a minute.\n")
if not found:
    sys.exit("No machine that will do is free at this moment.")
found.sort()
print("What a machine that will do costs at this moment, the cheapest for the test and the comparison first.")
print(f"The test is reckoned with {hours} hours and {gigabytes} GB of downloads. The 35 tasks after it are reckoned with 12 hours")
print("more, or with 6 where the card has 48 GB, since it most likely carries more flights at once.\n")
print("  the test  and the 35  hours  an hour  at         card              with    RAM     cores  a TB of traffic  where")
for both, test, price, at, card, its, ram, cores, traffic, where in found:
    long = hours + more((its, ram, cores))
    row = f"  {money(test):>8}  {money(both):>10}  {long:>5}  {money(price, 3):>7}  {at:<9}  {card:<16}  {its:>2.0f} GB  {ram:>3.0f} GB"
    print(f"{row}  {cores:>5.0f}  {traffic:>15}  {where}")
both, test, price, at, card = found[0][:5]
way = "A" if at == "Vast" else "B"
print(f"\nThe cheapest for both is the {card} at {at}, with about {money(both)}, of it {money(test)} for the test: way {way} on the page.")
'
}

# Only the whole word counts, and only the one who sits here can say it.
licence() {
  local answer=''
  [ ! -s "$DIR/licence-yes.txt" ] || return 0
  # Where the owner has said it elsewhere, as in the chat with Claude, their own words come in by this.
  if [ -n "${LICENCE_WORDS-}" ]; then
    echo "$(date '+%Y-%m-%d %H:%M') yes to $LICENCE_URL, in the owner's own words: $LICENCE_WORDS" > "$DIR/licence-yes.txt"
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
  echo "$(date '+%Y-%m-%d %H:%M') yes, typed on this PC, to $LICENCE_URL" > "$DIR/licence-yes.txt"
}

# The key of Nebius stands in .env, or is typed here unseen. It goes to the machine through the connection
# and never into a command line, a log or a file on this PC.
nebius_key() {
  local whole='^[A-Za-z0-9._~+/=-]{40,}$'
  NEBIUS=$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}NEBIUS_API_KEY[[:space:]]*=[[:space:]]*//p' \
    "$ENV_FILE" 2> /dev/null | tail -n 1 | tr -d "\"' \r")
  if [[ $NEBIUS =~ $whole ]]; then
    say "The key of Nebius: taken from $(shown "$ENV_FILE")."
    return
  fi
  [ -z "$NEBIUS" ] || say "What stands behind NEBIUS_API_KEY= in $(shown "$ENV_FILE") is no whole key."
  NEBIUS=''  # it must not take the place of the one that was typed before
  [ ! -e "$DIR/key-is-there" ] || return 0
  say "
THE KEY OF NEBIUS. Make one at https://tokenfactory.nebius.com, on its page for API keys, and copy all of it."
  while :; do
    read -rs -p "Paste it here and press Enter. Nothing shows while you do: " NEBIUS \
      || die "No key came, so nothing was started."
    say ""
    NEBIUS=${NEBIUS//[[:space:]]/}
    [[ ! $NEBIUS =~ $whole ]] || return 0
    say "That was no whole key. Copy all of it and try again."
  done
}

# on COMMAND [FILE]: on the machine, with FILE as what comes in. A connection that breaks is tried again.
on() {
  local n code=255
  for n in 1 2 3 4 5 6; do
    [ "$n" = 1 ] || sleep 10
    "${SSH[@]}" "$LOGIN" "$1" < "${2:-/dev/null}"
    code=$?
    [ "$code" = 255 ] || break
  done
  return "$code"
}

# put FILE PATH: a file there, whole or not at all: a script that runs just now keeps its old one.
put() { on "cat > $2.new && mv $2.new $2" "$1"; }

# Until the machine lets us in. A new one needs some minutes, and its first ones without our key.
reach() {
  local began=$SECONDS shut='' said='' out
  say "
$(clock)  Looking for the machine: $LOGIN, port $PORT"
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

send_key() {
  local n
  [ -n "$NEBIUS" ] || return 0
  for n in 1 2 3 4 5 6; do
    [ "$n" = 1 ] || sleep 10
    if printf 'NEBIUS_API_KEY=%s\n' "$NEBIUS" | "${SSH[@]}" "$LOGIN" \
      'umask 077 && mkdir -p ~/.config/robolab-run && cat > ~/.config/robolab-run/nebius.env'; then
      touch "$DIR/key-is-there"
      return
    fi
  done
  return 1
}

send() {
  say "$(clock)  Sending what it needs"
  on 'mkdir -p ~/robolab-run/first-test' && put "$NAMES" robolab-run/names.sh && put "$BOX_SH" first-test-box.sh \
    && on "command -v curl > /dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq curl; } > /dev/null
      curl -fsSL --retry 5 -o setup_box.new $GITHUB/$COMMIT/bridge/robolab/setup_box.sh && mv setup_box.new setup_box.sh" \
    && { [ -z "${PILOT-}" ] || on "sed -i 's/^PILOT=.*/PILOT=\${PILOT:-$PILOT}/' robolab-run/names.sh"; } \
    && { [ -z "${MOST_USD-}" ] || on "sed -i 's/^MOST_USD=[0-9]*/MOST_USD=$MOST_USD/' robolab-run/names.sh"; } \
    && put "$SAME" robolab-run/same-tasks.txt && put "$MINE" robolab-run/mine-35.json \
    && put "$VERSUS" robolab-run/isaac-vs-mine.py && on 'mkdir -p ~/robolab-run/output' && put "$FACTS" robolab-run/output/facts.py \
    && send_key || die "Not everything got there. Type the same command again in a minute: $ME"
}

# While the comparison flies, its table and its small records come here every few minutes. So a machine that dies
# takes the videos with it and no result, and the table lies beside this script all the time.
keep() {
  local new=$DIR/so-far.new
  while kill -0 $$ 2> /dev/null; do
    if "${SSH[@]}" "$LOGIN" 'bash first-test-box.sh small' < /dev/null 2> /dev/null > "$new" \
      && tar -tzf "$new" 2> /dev/null | grep -q ledger.jsonl; then
      mv "$new" "$DIR/so-far.tar.gz"
      show_table "$DIR/so-far.tar.gz"
    fi
    sleep "${KEEP_S:-300}"
  done
}
# show_table TAR: puts the table that is in it beside this script, where it is easy to open.
show_table() {
  tar -xzOf "$1" output/isaac-vs-mine.md 2> /dev/null > "$TABLE.new" && [ -s "$TABLE.new" ] && mv "$TABLE.new" "$TABLE"
  rm -f "$TABLE.new"
}

# Shows what the machine says, also after the connection was gone, and until it is over.
follow() {
  local keeping
  keep &
  keeping=$!
  follow_it
  kill "$keeping" 2> /dev/null
}
follow_it() {
  local gone='' told=0
  touch "$DIR/log.txt"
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
        elif [ "$told" = 1 ] && [ $((SECONDS - gone)) -ge "${GONE_S:-600}" ]; then
          told=2
          say "$(clock)  (No connection for ten minutes. Look whether the machine still runs: $PLACE
       If it does, leave this window open. If it does not, its credit is used up or its owner took it away. Then destroy it.)"
        fi
        sleep 15
        ;;
      *)
        show_new  # what came between the two
        return
        ;;
    esac
  done
}
show_new() {
  "${SSH[@]}" "$LOGIN" "bash first-test-box.sh follow $(stat -c %s "$DIR/log.txt")" < /dev/null 2> /dev/null \
    | tee -a "$DIR/log.txt"
}
look() { STATE=$("${SSH[@]}" "$LOGIN" 'bash first-test-box.sh state' < /dev/null 2> /dev/null); }

# Everything that the machine wrote. It is packed into one file there and comes in pieces, so where the
# connection breaks, nothing that has come is lost. BROUGHT is 1 only once all of it is here and whole.
bring() {
  local said made sum size piece part have now silent=0 one before
  said=$(stat -c %s "$DIR/log.txt")
  if [ -s "$DIR/all.tar.gz" ] && [ "$(cat "$DIR/brought.txt" 2> /dev/null)" = "$said" ]; then
    BROUGHT=1  # nothing has been said since
    return
  fi
  say "
$(clock)  The machine packs all that it wrote, for this PC"
  # the one that it made before will do, where nothing was written since that one was begun
  made=$(on 'cd robolab-run || exit 1
    sum=$(ls all-*.tar.gz 2> /dev/null | tail -n 1)
    sum=${sum#all-}
    sum=${sum%.tar.gz}
    if [ -z "$sum" ] || [ -n "$(find output logs first-test -newer "all-$sum.tar.gz" | head -n 1)" ]; then
      rm -f all.* all-*.tar.gz
      touch all.$$.began
      tar --ignore-failed-read -czf all.$$ output logs first-test 2> /dev/null
      [ $? -le 1 ] || exit 1
      sum=$(sha256sum < all.$$ | cut -c1-64)
      touch -r all.$$.began all.$$ && mv all.$$ "all-$sum.tar.gz" || exit 1
    fi
    echo "$sum $(stat -c %s "all-$sum.tar.gz")"')
  read -r sum size <<< "$made"
  if [[ ! "$sum $size" =~ ^[0-9a-f]{64}\ [0-9]+$ ]]; then
    say "$(clock)  That did not go through"
    return
  fi
  piece=${PIECE:-$((size / 20 > 25000000 ? size / 20 : 25000000))}
  part=$DIR/all-${sum:0:16}.part
  touch "$part"
  say "$(clock)  It comes here, $((size / 1000000 + 1)) MB, to $(shown "$DIR")"
  while have=$(stat -c %s "$part") && [ "$have" -lt "$size" ]; do
    "${SSH[@]}" "$LOGIN" "tail -c +$((have + 1)) robolab-run/all-$sum.tar.gz | head -c $piece" \
      < /dev/null 2> /dev/null >> "$part"
    now=$(stat -c %s "$part")
    if [ "$now" -gt "$have" ]; then
      silent=0
      [ "$now" -ge "$size" ] || say "$(clock)  $((now / 1000000)) of $((size / 1000000)) MB are here"
    elif [ $((silent += 1)) -ge 10 ]; then
      say "$(clock)  Nothing comes any more"
      return
    else
      sleep "${AGAIN_S:-15}"
    fi
  done
  if [ "$(sha256sum < "$part" | cut -c1-64)" != "$sum" ]; then
    rm -f "$part"
    say "$(clock)  What came is not what the machine sent"
    return
  fi
  mv "$part" "$DIR/all.tar.gz"
  rm -f "$DIR"/all-*.part
  before=$DIR/before-$(date +%Y%m%d-%H%M%S)
  for one in output logs first-test; do
    [ ! -e "$DIR/$one" ] || { mkdir -p "$before" && mv "$DIR/$one" "$before/"; }
  done
  tar -xzf "$DIR/all.tar.gz" -C "$DIR" || say "Some of it could not be unpacked here. All of it is in all.tar.gz in that folder."
  echo "$said" > "$DIR/brought.txt"
  BROUGHT=1
}

last_words() {
  local line
  line=$(printf '=%.0s' {1..97})
  say "" "" && say "$line"
  if [ "$STATE" = compared ] && [ "$BROUGHT" = 1 ]; then
    say "THE COMPARISON IS IN. On this PC:
  both simulators      $(shown "$TABLE")
  every flight         $(shown "$DIR/output")
  what was said        $(shown "$DIR/log.txt")

NOW DESTROY THE MACHINE. It costs money until then: $PLACE
$GOES
Then tell Claude that the comparison is in."
  elif [ "$STATE" = worked ] && [ "$BROUGHT" = 1 ]; then
    say "THE TEST WORKED. On this PC:
  the packed result    $(shown "$DIR/output/first-packed")
                       form.md first, then the two videos under output
  the whole flight     $(shown "$DIR/output/first")
  what was said        $(shown "$DIR/log.txt")

NEXT, ON THE SAME MACHINE: the 35 tasks that Kimi has flown in Claude's own simulator. About \$30, 5 to 16 hours, and
nobody has to watch. First tell Claude that the test worked, so that Claude looks at this flight. Then type:
  $ME compare

OR DESTROY THE MACHINE, if you do not go on today. It costs money until then: $PLACE
$GOES"
  elif [ "$STATE" = worked ] || [ "$STATE" = compared ]; then
    say "THE RESULTS ARE STILL ON THE MACHINE. DO NOT DESTROY IT. All went well there, and the copy to this PC did not.
Type this once more, and the copy goes on where it broke off:
  $ME
If that does not help, tell Claude."
  else
    if [ "$STATE" = "stopped by itself" ]; then
      say "IT IS NOT THROUGH. The machine was started anew, or its work was ended from outside. Type this once more, and it goes on
where it was:
  $ME"
    else
      say "IT IS NOT THROUGH: $STATE. The last lines above say what to do.
  what was said        $(shown "$DIR/log.txt")
Tell Claude so. Claude reads it from there."
    fi
    [ "$BROUGHT" = 1 ] || say "What the machine wrote besides is still there and not here."
    say "
The machine costs money until you destroy it: $PLACE
$GOES
If nobody can put it right within the hour, destroy it. All that it said is on this PC."
  fi
  say "$line"
}

# ---------------------------------------------------------------------------------------------------

AGAIN=0 SHELL_ONLY=0 COMPARE=0 ENOUGH=0 STATE='' BROUGHT=0 NEBIUS=''
case ${1-} in
  offers)
    offers
    exit
    ;;
  again) AGAIN=1 && shift ;;
  compare) COMPARE=1 && shift ;;
  enough) ENOUGH=1 && shift ;;
  shell) SHELL_ONLY=1 && shift ;;
  help | -h | --help)
    sed -n '2,/^set -/ { /^#/ s/^# \{0,1\}//p }' "${BASH_SOURCE[0]}"
    exit
    ;;
esac

[ -s "$KEY" ] || die "The key for the machine is not at $KEY. Tell Claude."
NAMES=$(beside names-6.sh) && BOX_SH=$(beside first-test-box.sh) && SAME=$(beside same-35.txt) \
  && MINE=$(beside mine-35.json) && VERSUS=$(beside isaac-vs-mine.py) && FACTS=$(beside facts.py) \
  || die "A file is missing beside this one, in $HERE: names-6.sh, first-test-box.sh, same-35.txt, mine-35.json,
isaac-vs-mine.py or facts.py. Tell Claude."
TABLE=$HERE/isaac-vs-mine.md
[[ ${PILOT-} =~ ^(|kimi|nemotron)$ ]] || die "PILOT is kimi or nemotron here, and '$PILOT' is neither."
[ "$COMPARE" = 0 ] || [ "${PILOT:-kimi}" = kimi ] || die "The comparison is Kimi's alone, so without PILOT=$PILOT, please."
[[ ${MOST_USD-} =~ ^([1-9][0-9]{0,3})?$ ]] || die "MOST_USD is whole dollars, such as 90, and not '$MOST_USD'."
COMMIT=$(sed -n 's/^COMMIT=\([0-9a-f]\{40\}\).*/\1/p' "$NAMES")
[ -n "$COMMIT" ] || die "$NAMES does not say yet which version flies. That is Claude's to put right."
mkdir -p "$RESULTS" || die "This folder cannot be made: $RESULTS"

# machine: how it is reached. LOOSE does not mind a machine that has changed its own key, as a new one may
# while it starts, so nothing secret goes that way.
machine() {
  local base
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
    robolab)  # the name that the page has him enter at Nebius
      PLACE=https://console.nebius.com KEYS="the page where you make the machine, at Username and SSH key"
      GOES="There: Compute, Virtual machines, the machine itself, Settings, Delete virtual machine. Its disk goes with it."
      NO_KEY="Nebius puts the key on it that was
entered as the machine was made, and that was another one."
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
new_folder() {
  DIR=$RESULTS/first-test-$(date +%Y%m%d-%H%M%S)
  mkdir -p "$DIR" && echo "$WHO@$HOST $PORT" > "$DIR/machine.txt"
}

WORDS="$*"
LOOKS="It looks like this for a machine at Vast, with the quotes:
  $ME 'ssh -p 50983 root@1.2.3.4'
And like this for one at Shadeform:
  $ME 'shadeform@1.2.3.4'"
if [[ $WORDS =~ ([A-Za-z0-9_][A-Za-z0-9_.-]*)@([A-Za-z0-9][A-Za-z0-9.-]*) ]]; then
  WHO=${BASH_REMATCH[1]} HOST=${BASH_REMATCH[2]} PORT=22
  [[ ! $WORDS =~ -p[[:space:]]*([0-9]+) ]] || PORT=${BASH_REMATCH[1]}
  # the same machine as before has its folder already
  DIR=$(grep -lxsF "$WHO@$HOST $PORT" "$RESULTS"/first-test-*/machine.txt | tail -n 1)
  DIR=${DIR%/machine.txt}
  [ -n "$DIR" ] || new_folder
  machine
  if [ -s "$DIR/login.txt" ] && [[ $("${SSH[@]}" "$LOGIN" true 2>&1 < /dev/null) == *"ost key"* ]]; then
    say "This is another machine at the address of an earlier one, so it begins anew."
    sleep 1
    new_folder
    machine
  fi
elif [ -n "$WORDS" ]; then
  die "I find no address in: $WORDS
$LOOKS"
else
  DIR=$(ls -d "$RESULTS"/first-test-*/ 2> /dev/null | tail -n 1)
  DIR=${DIR%/}
  [ -n "$DIR" ] || die "Which machine? $LOOKS"
  read -r ONE PORT < "$DIR/machine.txt"
  WHO=${ONE%@*} HOST=${ONE#*@}
  machine
fi

if [ "$SHELL_ONLY" = 1 ]; then
  exec "${SSH[@]}" -t "$LOGIN"
fi
if [ -s "$DIR/login.txt" ]; then
  reach
  look
fi
if [ "$AGAIN" = 1 ]; then
  on 'bash first-test-box.sh again' || die "It cannot fly once more just now."
  STATE='to fly once more'
fi
if [ "$ENOUGH" = 1 ]; then
  [ "$STATE" = running ] || die "Nothing flies there just now."
  on 'bash first-test-box.sh enough' || die "That did not get there. Type it once more."
fi
# begin: sends the machine what it needs and starts its work, which goes on where it stopped before.
begin() {
  local flag=''
  [ "$STATE" != "stopped key" ] || rm -f "$DIR/key-is-there"
  nebius_key
  # A rehearsal in which nothing of NVIDIA's is downloaded says so here. Then the question is not asked
  # and no yes is passed on, and without one the set-up itself refuses to download.
  if [ "${NVIDIA-}" != none ]; then
    licence
    flag=--accept-isaac-licence
  fi
  [ "$COMPARE" = 0 ] || flag+=" --compare"
  if [ ! -s "$DIR/login.txt" ]; then
    say "
That was all I need to know. Look in again in ten minutes, whether it says that your part is done."
    reach
    prepare
  fi
  send
  on "bash first-test-box.sh start $flag" || die "It did not start. Copy this to Claude."
}

if [ "$COMPARE" = 1 ] && [ "$STATE" != compared ]; then begin
elif [ "$STATE" != running ] && [ "$STATE" != worked ] && [ "$STATE" != compared ]; then begin; fi
trap 'printf "\n\nThis window stops looking. The machine works on by itself, and costs money. To come back:\n  %s\n" "$ME"; exit 130' INT
follow
if [ "$STATE" = "stopped by itself" ]; then
  say "
$(clock)  The machine was started anew, or its work was ended from outside. I let it go on where it was"
  begin
  follow
fi
bring
[ "$BROUGHT" = 0 ] || [ ! -s "$DIR/output/isaac-vs-mine.md" ] || cp "$DIR/output/isaac-vs-mine.md" "$TABLE"
last_words
{ [ "$STATE" = worked ] || [ "$STATE" = compared ]; } && [ "$BROUGHT" = 1 ]
