# What the rehearsal's scripts have in common. "The PC" is GitHub's computer itself, and the rented machines are virtual
# ones on it, started from the image that Vast.ai starts its own from.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export RESULTS=/tmp/results ENV_FILE=/tmp/env NVIDIA=none KNOCK_S=5 KEEP_S=10 SAY_S=30 ACT_S=5 IDLE_S=45 AGAIN_S=3 LAST_S=300 GONE_S=60
export CHECK_PARTS=3 SCORED_PARTS=4 CHECK_ALL=3 SCORED_ALL=40 GO_FROM=3 NO_UNTIL=-1
BAD=()
ROOT=(-i ~/.ssh/robolab_box -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10
  -o ServerAliveInterval=5 -o ServerAliveCountMax=3)

title() { printf '\n\n================ %s  %s\n\n' "$(date +%T)" "$*"; }
as_root() { ssh -p $((50982 + $1)) "${ROOT[@]}" root@127.0.0.1 "${@:2}" < /dev/null; }
pc() { bash diag/full-run.sh "$@"; }
# want WHAT COMMAND...: says whether that is so, and goes on
want() {
  if "${@:2}" > /dev/null 2>&1; then echo "  GOOD  $1"; else echo "  BAD   $1" && BAD+=("$1"); fi
}
isnt() { ! "$@"; }
verdict() {
  title "the verdict"
  if [ "${#BAD[@]}" = 0 ]; then echo "ALL GOOD"; else printf 'BAD: %s\n' "${BAD[@]}"; exit 1; fi
}

key() { echo "NEBIUS_API_KEY=\"stand-in-key-$1-0123456789-0123456789-0123456789\"" > /tmp/env; }
declared() { printf '# A page\n\n## The scored run\n\nDeclared on %s. The pilot is %s. Nothing of this is real.\n\n## Something else\n' "$(date +%F)" "$1" > /tmp/protocol.md; }

# version COMMIT: names-7.sh names that one from now on, as after the last change that is made behind gate 1
OLD=1d218d06876f7897c33cbc366aa865d6e06d787b
NEW=$(sed -n 's/^COMMIT=\([0-9a-f]*\).*/\1/p' diag/names-7.sh)
version() { sed -i "s/^COMMIT=[0-9a-f]*/COMMIT=$1/" diag/names-7.sh; echo "[names-7.sh names ${1:0:8} from now on]"; }
# with_it COMMIT FOLDER...: each of those was flown with that version
with_it() { local one; for one in "${@:2}"; do grep -q "$1" "$one/experiment.json" || return 1; done; }

# boot N: machine N is rented. power N: it is switched on. pull N: its plug is pulled
boot() {
  qemu-img create -q -f qcow2 -b /mnt/vm/ubuntu.img -F qcow2 "/mnt/vm/disk-$1.qcow2" 200G
  printf 'instance-id: rented-%s\nlocal-hostname: rented-%s\n' "$1" "$1" > "/tmp/meta-$1"
  cloud-localds "/mnt/vm/seed-$1.iso" /tmp/user-data "/tmp/meta-$1"
  power "$1"
}
power() {
  qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 34G -device virtio-balloon-pci,free-page-reporting=on \
    -drive "file=/mnt/vm/disk-$1.qcow2,if=virtio,discard=unmap" -drive "file=/mnt/vm/seed-$1.iso,if=virtio,format=raw,readonly=on" \
    -netdev "user,id=n,hostfwd=tcp:127.0.0.1:$((50982 + $1))-:22" -device "virtio-net-pci,netdev=n,mac=52:54:00:12:34:0$1" \
    -display none -serial "file:/tmp/serial-$1.txt" -pidfile "/tmp/vm-$1.pid" -daemonize && echo "[machine $1 is on]"
}
pull() { kill -9 "$(cat "/tmp/vm-$1.pid")" && echo "[machine $1 is gone]"; }

# crawls N RATE: from now on machine N sends no more than that, as to a PC whose network is slow
crawls() {
  as_root "$1" "modprobe sch_tbf; dev=\$(ip -o route get 1.1.1.1 | sed 's/.* dev \([^ ]*\).*/\1/')
    tc qdisc replace dev \$dev root tbf rate $2 burst 32kbit latency 400ms && echo '[machine $1 sends $2 from now on]'" \
    || echo "[machine $1 stays as quick as before]"
}

# window NAME WORDS...: a window on the PC that is left open. shut NAME: it is closed as with the mouse
declare -A PID=()
window() {
  bash diag/full-run.sh "${@:2}" > "/tmp/w-$1.txt" 2>&1 < /dev/null &
  PID[$1]=$!
  echo "[window $1: full-run.sh ${*:2}]"
}
shut() { kill -9 "${PID[$1]}" && wait "${PID[$1]}" 2> /dev/null; echo "[window $1 is closed]"; }
# said NAME PATTERN SECONDS: until that window has said it
said() {
  local until=$((SECONDS + $3))
  until grep -qE "$2" "/tmp/w-$1.txt"; do
    if [ "$SECONDS" -ge "$until" ]; then echo "  (window $1 has not said in $3 s: $2)" && BAD+=("window $1 never said: $2") && return 1; fi
    sleep 1
  done
  grep -E "$2" "/tmp/w-$1.txt" | head -n 1 | sed "s/^/  [window $1] /" | cut -c1-240
}
# ends NAME SECONDS CODE: until that window is over, with that exit code
ends() {
  local until=$((SECONDS + $2)) code
  while kill -0 "${PID[$1]}" 2> /dev/null; do
    if [ "$SECONDS" -ge "$until" ]; then echo "  (window $1 is still open after $2 s)" && BAD+=("window $1 did not end") && break; fi
    sleep 1
  done
  if ! kill -0 "${PID[$1]}" 2> /dev/null; then
    wait "${PID[$1]}"
    code=$?
    want "window $1 ended with $3 (it was $code)" test "$code" = "$3"
  fi
  echo "---- all that window $1 said" && cut -c1-260 "/tmp/w-$1.txt"
}
# no_secret PATTERN: nothing of it is in what came here, nor in what is packed there
no_secret() {
  local one
  ! grep -rlqE "$1" "$(run_folder)" || return 1
  for one in "$(run_folder)"machines/*/*.tar.gz "$(run_folder)"parts/*.tar.gz; do
    [ ! -s "$one" ] || ! tar -xOzf "$one" | grep -qaE "$1" || return 1
  done
}
run_folder() { ls -d /tmp/results/*-full-run/ | tail -n 1; }
# flown PART: how many episodes of it have landed by the PC's own copy
flown() { grep -c '"event":"closed"' "$(run_folder)parts/$1/ledger.jsonl" 2> /dev/null || true; }
# until_flown PART COUNT SECONDS
until_flown() {
  local until=$((SECONDS + $3)) now
  while now=$(flown "$1") && [ "${now:-0}" -lt "$2" ]; do
    if [ "$SECONDS" -ge "$until" ]; then echo "  ($1 has ${now:-0} after $3 s)" && BAD+=("$1 never had $2 episodes") && return 1; fi
    sleep 1
  done
  echo "  $1 has $now episodes here"
}
# back N SECONDS: until machine N lets somebody in again
back() {
  local until=$((SECONDS + $2))
  until as_root "$1" true 2> /dev/null; do
    if [ "$SECONDS" -ge "$until" ]; then echo "  (machine $1 is not back after $2 s)" && BAD+=("machine $1 never came back") && return 1; fi
    sleep 3
  done
}
on_all() { local n; for n in $MACHINES; do as_root "$n" "$1"; done; }
