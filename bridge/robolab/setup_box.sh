#!/usr/bin/env bash
# Takes a rented Ubuntu machine with an NVIDIA RTX card from its first login to a RoboLab episode.
#
#   bash setup_box.sh all --commit HASH --movements N --accept-isaac-licence
#                 everything, in this order:
#     check       card, driver, disk and memory. Refuses a machine that cannot do it.
#     driver      the driver's graphics libraries where the image has none, and no upgrades
#     docker      Docker and NVIDIA's container toolkit, and whether a container can draw
#     robolab     RoboLab's code, its 7 GB of assets and its image
#     roboglot    uv, this repository at the commit HASH, its Python 3.12
#     claude      Claude Code at the pinned version, with its updates off
#     smoke       RoboLab's own smallest episode, then a list of what is ready
#   bash setup_box.sh version      which Roboglot flies here: its commit, how many movements it has
#                                  and where it is published. Refuses any but the one that was
#                                  named. With --scored it has to be on main or at a tag as well.
#   bash setup_box.sh token        the owner of the Claude subscription saves its token, unseen
#   bash setup_box.sh key          and the owner of an account at Nebius Token Factory its API key,
#                                  for a flight with an open LLM. One of the two is enough.
#   bash setup_box.sh measure N    N simulator processes at once: card memory, RAM and speed.
#                                  Also --steps M, --views wrist,left,right, --colour-only and
#                                  --stock-rate-limit.
#   bash setup_box.sh python F     a Python file in RoboLab's container, which ends with whoever
#                                  started it. The benchmark's runner starts its simulators so.
#
# Each word of the list is a subcommand too. What is done already is skipped, so after a failure
# the same line goes on where it stopped. README.md says which machine and image to rent.
#
# Which Roboglot flies is named by all 40 digits of its commit and by the number of its movements,
# and never by a branch: that moves, and stood 145 commits behind once. Both are kept on the
# machine, so a later line may leave them out, and the machine counts the movements itself.
#
# What has been run, on 25 December 2026. On GitHub's Ubuntu 22.04 and 24.04: check, which refused
# them, claude, roboglot and version with the commit that main was at, docker up to where a card is
# needed, and python with a small image in the place of RoboLab's. On 28 December 2026 token and key
# ran in the Ubuntu 24.04 of a Windows PC, with made-up ones, and check, which says whether they are
# there. On 29 December 2026 the whole order ran in the image that Vast.ai boots its virtual
# machines from, Ubuntu 22.04, with stand-ins for the card, for RoboLab's code and for NVIDIA's
# image. Nothing here has met a card, a driver, NVIDIA's image or an episode yet.
#
# Why RoboLab's own Docker image, and not Isaac Sim installed with pip: it is what RoboLab ships for
# the stack both top entries on its board ran (Isaac Lab 2.2.0 with Isaac Sim 5.0), and one image id
# names all of it. Neither road pins its packages.
set -euo pipefail

ROBOLAB_URL=https://github.com/NVlabs/RoboLab.git
ROBOLAB_COMMIT=364f1b8888b6e15f45a87bc918f815cc5ac845ab
ROBOLAB_IMAGE=robolab:${ROBOLAB_COMMIT:0:8}
ISAAC_IMAGE=nvcr.io/nvidia/isaac-lab:2.2.0
# What that tag pointed to on 21 December 2026.
ISAAC_DIGEST=sha256:b4d8e96cbfb9a6c40067bec6cc5ee180e36d4c0164b25f7215c5f47e31897b94
SIM_PYTHON=/workspace/isaaclab/_isaac_sim/python.sh
ISAAC_LICENCE=https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/NVIDIA_Omniverse_License_Agreement.html
ROBOGLOT_URL=https://github.com/rokbenko/roboglot.git
# The uv release this repository's CI runs, and the Claude Code the pilot was written against.
UV_URL=https://github.com/astral-sh/uv/releases/download/0.13.15/uv-x86_64-unknown-linux-gnu.tar.gz
UV_SHA256=0bfe1e1319fcf977189b2cae1e39de6525f9412714a580b5c6d209d03e7dceab
CLAUDE_VERSION=2.1.354
CLAUDE_SHA256=90de4f327e39b750d9592f5c5254b398f43b5dbc6faa91dc688b7006966ed7e5

# The least NVIDIA's image runs on. The board's second entry reports 580.159.03.
DRIVER_LEAST=535.129.03
# Isaac Sim draws with ray tracing cores. These cards have none, and NVIDIA does not support them.
NO_RT_CORES='A100|A100X|A800|A30|H20|H100|H200|H800|B100|B200|B300|GB200|GB300|GH200|V100|P100|P40'
# RoboLab puts its image at 42 GB. Docker keeps the packed layers too, and the assets are 7 GB in
# each of three places: git LFS's store, the checkout and the image build.
DISK_GB=120

SELF=$(realpath "${BASH_SOURCE[0]}")
ORIGINAL=("$@")
BOX=$HOME/robolab-run
ROBOLAB=$BOX/RoboLab
ROBOGLOT=$BOX/roboglot
LOGS=$BOX/logs
NAMED=$BOX/roboglot-named.txt
CLAUDE_ENV=$HOME/.config/robolab-run/claude.env
NEBIUS_ENV=$HOME/.config/robolab-run/nebius.env
PROGRAMS=$HOME/.local/bin
OS_RELEASE=${OS_RELEASE:-/etc/os-release}
STAMP=$(date +%Y%m%d-%H%M%S)
CURRENT='' REFUSED=0 CONTAINERS=()

say() { printf '%s\n' "$*"; }
ok() { say "  ok    $*"; }
warn() { say "  note  $*"; }
refuse() { say "  NO    $*" && REFUSED=1; }
die() {
  printf '\nstopped: %s\n' "$*" >&2
  exit 1
}
have() { command -v "$1" > /dev/null 2>&1; }
image_is_here() { docker image inspect "$1" > /dev/null 2>&1; }
version_at_least() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | sed -n 1p)" = "$2" ]; }
# shellcheck disable=SC1090  # the system's own file, read in a subshell
release() { (. "$OS_RELEASE" && printf '%s' "${!1}"); }
apt_get() {
  sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a \
    apt-get -o DPkg::Lock::Timeout=600 -y "$@"
}

on_exit() {
  local status=$? pid
  for pid in $(jobs -p); do pkill -P "$pid" || kill "$pid" || true; done 2> /dev/null
  [ "${#CONTAINERS[@]}" -eq 0 ] || docker rm -f "${CONTAINERS[@]}" > /dev/null 2>&1 || true
  [ -z "$CURRENT" ] || [ "$status" -eq 0 ] \
    || say "==> FAILED: $CURRENT. Put right what it says above and run the same line again."
  exit "$status"
}
trap on_exit EXIT

# step LABEL COMMAND...: says what starts, and how long it took.
step() {
  local began=$SECONDS
  CURRENT=$1
  say "" && say "==> $1"
  "${@:2}"
  say "    took $((SECONDS - began)) s: $1"
  CURRENT=''
}

# beside FUNCTION...: runs them at the same time, each with a log of its own, and waits for all, so
# that one failure does not throw away what the others have downloaded.
beside() {
  local name failed='' began=$SECONDS log=$LOGS/$STAMP pids=()
  for name in "$@"; do
    say "    $name is running, its log: $log-$name.log"
    # Two commands, not `a && b`: inside that, bash would run on past an error in a.
    ("$name"; say "done after $((SECONDS - began)) s") > "$log-$name.log" 2>&1 < /dev/null &
    pids+=("$!")
  done
  for name in "$@"; do
    wait "${pids[0]}" || failed+=" $name"
    pids=("${pids[@]:1}")
    say "    $name: $(tail -n 1 "$log-$name.log")"
  done
  [ -z "$failed" ] || die "failed:$failed. The end of each log above says why."
}

# fetch URL SHA256 TARGET: a file under the sum written above, and never another.
fetch() {
  mkdir -p "$(dirname "$3")"
  if ! echo "$2  $3" | sha256sum --check --status 2> /dev/null; then
    curl -fsSL --retry 5 -o "$3" "$1"
    echo "$2  $3" | sha256sum --check --status || die "$1 is not the file this was written with."
  fi
}

# Whether a pilot can sign in from here. Claude flies by the token and an open LLM by the key, so
# one of them is enough. Nor is it an error to have none: the machine is set up before they come.
# sign_in FILE WHAT WHO SUBCOMMAND
sign_in() {
  if [ -s "$1" ]; then ok "$2 is in its place"
  else warn "$2 is not here yet. To fly with $3 its owner runs: bash setup_box.sh $4"; fi
}
say_sign_ins() {
  sign_in "$CLAUDE_ENV" "Claude Code's token" Claude token
  sign_in "$NEBIUS_ENV" "the Nebius key" "an open LLM" key
}

do_check() {
  local cards name memory driver disk ram system
  system="$(release ID) $(release VERSION_ID) $(uname -m)"
  if [[ $system =~ ^ubuntu\ (22|24)\.04\ x86_64$ ]]; then ok "$system"
  else refuse "this is $system, not Ubuntu 22.04 or 24.04 on x86_64"; fi
  [ "$(id -u)" -ne 0 ] || refuse "run this as a normal user who may use sudo, not as root"

  if cards=$(nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader,nounits 2> /dev/null); then
    while IFS=, read -r name memory driver; do
      if [[ " ${name//[^A-Za-z0-9]/ } " =~ \ ($NO_RT_CORES)\  ]]; then
        refuse "$name has no ray tracing cores, and NVIDIA does not support Isaac Sim on it"
      else
        ok "$name with$memory MiB, driver$driver"
      fi
      [ "$memory" -ge 45000 ] || warn "RoboLab recommends a card with 48 GB or more"
      version_at_least "${driver# }" "$DRIVER_LEAST" \
        || refuse "driver$driver is older than $DRIVER_LEAST, the least NVIDIA's image runs on"
    done <<< "$cards"
  else
    refuse "no NVIDIA driver answers. Try sudo reboot, or rent an image that has one: README.md"
  fi

  disk=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
  if [ "$disk" -ge "$DISK_GB" ] || image_is_here "$ROBOLAB_IMAGE"; then ok "$disk GB of disk free"
  else refuse "$disk GB of disk free, and the image and the assets need $DISK_GB GB"; fi
  ram=$(awk '/^MemTotal:/ { print int($2 / 1048576) }' /proc/meminfo)
  if [ "$ram" -ge 30 ]; then ok "$ram GB of RAM, $(nproc) processors"
  else refuse "$ram GB of RAM, and Isaac Sim 5.0 wants 32 GB"; fi
  say_sign_ins
  [ "$REFUSED" = 0 ] || die "this machine cannot do it, for the lines marked NO."
}

# Drawing needs files of the driver that computing does not, and an image made for computing may
# come without them. Ubuntu and NVIDIA both pack them as libnvidia-gl. Only the package of exactly
# the driver's version works with it.
graphics_missing() {
  local known name
  known=$(ldconfig -p)
  for name in libGLX_nvidia.so.0 "libnvidia-glvkspirv.so.$1" "libnvidia-rtcore.so.$1"; do
    [[ $known == *"$name"* ]] || printf '%s ' "$name"
  done
}
graphics_package() {
  { apt-cache madison "libnvidia-gl-${1%%.*}-server" "libnvidia-gl-${1%%.*}" || true; } \
    | awk -v version="$1-" '{ gsub(/[ |]+/, " ") }
        index($2, version) == 1 { found = $1 "=" $2 } END { print found }'
}

do_driver() {
  local version wanted repository=https://developer.download.nvidia.com/compute/cuda/repos
  local key=/usr/share/keyrings/robolab-run-nvidia.gpg
  local list=/etc/apt/sources.list.d/robolab-run-nvidia.list
  # Ubuntu upgrades itself by night, and a new driver or Docker ends every episode that is running.
  sudo systemctl disable --now apt-daily-upgrade.timer 2> /dev/null || true
  version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n 1p)
  if [ -n "$(graphics_missing "$version")" ]; then
    say "    driver $version came without $(graphics_missing "$version")"
    apt_get update
    wanted=$(graphics_package "$version")
    if [ -z "$wanted" ]; then
      # Ubuntu's archive keeps only its newest driver, and NVIDIA's keeps them all.
      repository+=/ubuntu$(release VERSION_ID | tr -d .)/x86_64/
      curl -fsSL "${repository}3bf863cc.pub" | sudo gpg --dearmor --yes -o "$key"
      echo "deb [signed-by=$key] $repository /" | sudo tee "$list" > /dev/null
      apt_get update
      wanted=$(graphics_package "$version")
    fi
    # --no-remove: never at the price of the driver that is here. And NVIDIA's archive comes off
    # the list again, because it would offer a newer driver to the next upgrade.
    [ -z "$wanted" ] || apt_get install --no-install-recommends --no-remove "$wanted" || true
    sudo rm -f "$list"
    apt_get update
  fi
  [ -z "$(graphics_missing "$version")" ] || die "no package has the graphics libraries of driver
  $version, and Isaac Sim draws nothing without them. Take Ubuntu's own driver, which has them:
    sudo apt-get install nvidia-driver-580-server-open && sudo reboot
  Sign in again after a minute and run the same line as before."
  ok "driver $version has its graphics libraries"
}

# This shell may be older than its user's place in Docker's group. `sg` starts one that is not.
need_docker() {
  docker info > /dev/null 2>&1 && return
  if [ -n "${SETUP_BOX_SG:-}" ] || [[ " $(id -nG "$(id -un)") " != *" docker "* ]]; then
    die "Docker does not answer this user. Run: bash setup_box.sh docker"
  fi
  export SETUP_BOX_SG=1
  say "    starting again as a member of Docker's group"
  exec sg docker -c "$(printf '%q ' bash "$SELF" "${ORIGINAL[@]}")"
}

# What a container gets of the card, asked of a small image (30 MB) before the large one is
# downloaded.
in_container() {
  docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all ubuntu:24.04 \
    sh -c 'nvidia-smi -L && ldconfig -p'
}

do_docker() {
  local seen key=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  local toolkit=https://nvidia.github.io/libnvidia-container
  if ! have docker || ! have git-lfs || ! have curl || ! have gpg; then
    apt_get update
    apt_get install ca-certificates curl git git-lfs gnupg
    have docker || apt_get install docker.io docker-buildx
  fi
  if ! have nvidia-ctk; then
    curl -fsSL "$toolkit/gpgkey" | sudo gpg --dearmor --yes -o "$key"
    curl -fsSL "$toolkit/stable/deb/nvidia-container-toolkit.list" \
      | sed "s#deb https://#deb [signed-by=$key] https://#g" \
      | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null
    apt_get update
    apt_get install nvidia-container-toolkit
  fi
  if [[ $(sudo docker info --format '{{json .Runtimes}}') != *nvidia* ]]; then
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
  fi
  # The toolkit keeps a list of the driver's files, and `driver` may just have added some.
  sudo systemctl restart nvidia-cdi-refresh.service 2> /dev/null || true
  sudo usermod -aG docker "$(id -un)"
  need_docker
  # Docker looks for the toolkit when it starts, and never again. Vast.ai's image names it in the
  # settings of Docker and comes without it, so nothing above has started Docker again there.
  seen=$(in_container) || {
    say "    no container gets the card, so Docker starts again, now that the toolkit is here"
    sudo systemctl restart docker
    seen=$(in_container)
  }
  [[ $seen == *libGLX_nvidia.so.0* && $seen == *libnvidia-rtcore.so* ]] \
    || die "a container sees the card but not the driver's graphics libraries."
  ok "a container can draw on ${seen%%$'\n'*}"
}

# RoboLab's Dockerfile says yes to NVIDIA's licence for whoever builds it, and NVIDIA's page says
# that downloading is agreeing. So the question comes before the first download, and is a person's.
need_licence() {
  local record=$BOX/isaac-licence.txt
  if [ "$ACCEPTED" = 1 ] && [ ! -s "$record" ]; then
    say "$(date -u +%FT%TZ) $(id -un) gave --accept-isaac-licence for $ISAAC_LICENCE" > "$record"
  fi
  [ -s "$record" ] || die "NVIDIA's licence for Isaac Sim needs this machine's owner to say yes.
  Nothing of NVIDIA's has been downloaded. Read:
    $ISAAC_LICENCE
  If you agree, run the same line again with --accept-isaac-licence at its end. Only the owner can
  say yes. An assistant cannot say it for them."
}

pull_isaac() { docker pull "$ISAAC_IMAGE"; }

get_robolab() {
  if [ ! -d "$ROBOLAB/.git" ]; then
    git init --quiet "$ROBOLAB"
    git -C "$ROBOLAB" remote add origin "$ROBOLAB_URL"
  fi
  git -C "$ROBOLAB" lfs install --local --skip-smudge
  if [ "$(git -C "$ROBOLAB" rev-parse --verify --quiet HEAD || true)" != "$ROBOLAB_COMMIT" ]; then
    git -C "$ROBOLAB" fetch --depth 1 origin "$ROBOLAB_COMMIT"
    git -C "$ROBOLAB" checkout --quiet --detach "$ROBOLAB_COMMIT"
  fi
  git -C "$ROBOLAB" lfs pull
  # A file that did not come is a small text in the place of a scene, and is listed with a "-".
  [ -z "$(git -C "$ROBOLAB" lfs ls-files | awk '$2 == "-"')" ] \
    || die "some of RoboLab's assets did not come: git -C $ROBOLAB lfs ls-files"
}

build_robolab() {
  if ! image_is_here "$ROBOLAB_IMAGE"; then
    [[ $(docker image inspect --format '{{.RepoDigests}}' "$ISAAC_IMAGE") == *"$ISAAC_DIGEST"* ]] \
      || warn "$ISAAC_IMAGE is no longer the one of 21 December 2026. A submission says so."
    env -u ROBOLAB_REGISTRY bash "$ROBOLAB/docker/build_docker.sh" "${ROBOLAB_IMAGE#*:}"
  fi
  ok "$ROBOLAB_IMAGE, $(docker image inspect --format '{{.Id}}' "$ROBOLAB_IMAGE")"
}

# Which Roboglot is to fly: as this line names it, or as an earlier one did.
need_named() {
  if [ -z "$COMMIT$MOVEMENTS" ] && [ -s "$NAMED" ]; then
    read -r COMMIT MOVEMENTS < "$NAMED"
  fi
  [[ $COMMIT =~ ^[0-9a-f]{40}$ && $MOVEMENTS =~ ^[1-9][0-9]*$ ]] || die "say which Roboglot flies:
  --commit and all 40 digits of its commit, and --movements and how many movements it has. The
  runbook names both. A branch is not taken, since it moves."
}

get_roboglot() {
  need_named
  fetch "$UV_URL" "$UV_SHA256" "$BOX/uv.tar.gz"
  mkdir -p "$PROGRAMS"
  tar -xzf "$BOX/uv.tar.gz" -C "$PROGRAMS" --strip-components 1
  [ -d "$ROBOGLOT" ] || git clone "$ROBOGLOT_URL" "$ROBOGLOT"
  # A tag that somebody moved is refused by the fetch.
  git -C "$ROBOGLOT" fetch --tags origin
  git -C "$ROBOGLOT" cat-file -e "$COMMIT^{commit}" 2> /dev/null \
    || die "GitHub has no commit $COMMIT. Was it pushed, and are these all of its digits?"
  # Where somebody has worked on the machine itself, git refuses here and nothing is lost.
  git -C "$ROBOGLOT" checkout --quiet --detach "$COMMIT"
  (cd "$ROBOGLOT" && "$PROGRAMS/uv" sync --locked)
  do_version
  echo "$COMMIT $MOVEMENTS" > "$NAMED"
}

# How many movements the package has, and the names of those that the task contract leaves out.
COUNTS='
import pathlib, re, roboglot_robolab
from roboglot_robolab.movements import MOVEMENTS
contract = pathlib.Path(roboglot_robolab.__file__).parent / "tasks" / "tabletop.glot"
allowed = re.search(r"^  allow: \[(.*)\]$", contract.read_text("utf-8"), re.M)[1].split(", ")
print(len(MOVEMENTS), *[one.name for one in MOVEMENTS if one.name not in allowed])
'

# Which Roboglot flies here. It is read off the checkout and counted in the package itself, and
# held against what was named: a wrong version flies as well as the right one, and nothing else
# would tell before the results do.
do_version() {
  local here count without tag
  need_named
  [ -x "$ROBOGLOT/.venv/bin/python" ] || die "Roboglot is not here: bash setup_box.sh roboglot"
  here=$(git -C "$ROBOGLOT" rev-parse HEAD)
  [ "$here" = "$COMMIT" ] || die "Roboglot is at $here here, and $COMMIT was named. This brings it:
    bash setup_box.sh roboglot --commit $COMMIT --movements $MOVEMENTS"
  count=$("$ROBOGLOT/.venv/bin/python" -c "$COUNTS")
  read -r count without <<< "$count"
  ok "$("$ROBOGLOT/.venv/bin/roboglot" --version) at $here, with $count movements"
  ok "of these the LLM does not get: ${without:-none, it gets them all}"
  [ "$count" = "$MOVEMENTS" ] || die "$MOVEMENTS movements were named, and that commit has $count.
  One of the two is of another version: look into the runbook again before anything flies."
  [ -z "$(git -C "$ROBOGLOT" status --porcelain)" ] \
    || die "files here are not as that commit has them: git -C $ROBOGLOT status"
  cmp -s "$SELF" "$ROBOGLOT/bridge/robolab/setup_box.sh" \
    || warn "this script is not the one of that commit. This makes it so:
          ln -sf $ROBOGLOT/bridge/robolab/setup_box.sh ~/setup_box.sh"
  if [ "$SCORED" = 1 ]; then
    # A scored run that was stopped asks this again, and does not wait for a GitHub that is silent.
    if timeout 60 git -C "$ROBOGLOT" ls-remote --quiet origin HEAD > /dev/null; then
      git -C "$ROBOGLOT" fetch --quiet --tags origin
    else warn "GitHub does not answer, so this goes by what it said the last time"; fi
  fi
  tag=$(git -C "$ROBOGLOT" tag --points-at HEAD | sed -n 1p)
  if [ -n "$tag" ]; then ok "published, as the tag $tag"
  elif git -C "$ROBOGLOT" merge-base --is-ancestor HEAD origin/main; then ok "published, on main"
  elif [ "$SCORED" = 0 ]; then
    warn "it is neither on main nor at a tag: good for practice, and not for the scored run"
  else
    die "the scored run flies a commit that is on main or at a tag, and this one is at neither. The
  form links to it, and a branch can be moved or deleted under that link."
  fi
  say_sign_ins
}

get_claude() {
  local settings=$HOME/.claude/settings.json
  local binary=$HOME/.local/share/claude/versions/$CLAUDE_VERSION
  # Where Anthropic's installer puts it. The installer itself would fetch the newest release first.
  fetch "https://downloads.claude.ai/claude-code-releases/$CLAUDE_VERSION/linux-x64/claude" \
    "$CLAUDE_SHA256" "$binary"
  chmod +x "$binary"
  mkdir -p "$PROGRAMS" "$HOME/.claude"
  ln -sfn "$binary" "$PROGRAMS/claude"
  # A session with a config folder of its own does not read this: its starter sets the variable.
  [ -e "$settings" ] || echo '{"env": {"DISABLE_UPDATES": "1"}}' > "$settings"
}

# The one place a secret passes: typed by its owner, into a file only they can read. It is not
# shown and not logged, and stands in no command line, so in no history either.
# save_unseen WHAT NAME FILE: asks for it, and writes NAME=... into the file.
save_unseen() {
  { set +x; } 2> /dev/null
  local secret='' line
  printf 'Paste it here, where nothing will show, and press Enter twice: '
  while IFS= read -rs line && [ -n "$line" ]; do secret+=${line//[[:space:]]/}; done
  say ""
  [[ $secret =~ ^[A-Za-z0-9._~+/=-]{40,}$ ]] || die "that is not a whole $1. Nothing was saved."
  umask 077
  mkdir -p "$(dirname "$3")"
  rm -f "$3"
  printf '%s=%s\n' "$2" "$secret" > "$3"
  say "Saved in $3, which only you can read."
}

do_token() {
  [ -t 0 ] || die "the owner of the subscription types this into a terminal."
  say "On your own computer run: claude setup-token"
  say "It opens the browser and then prints a long token. Copy all of it, also where it wraps."
  save_unseen token CLAUDE_CODE_OAUTH_TOKEN "$CLAUDE_ENV"
}

do_key() {
  [ -t 0 ] || die "the owner of the account at Nebius types this into a terminal."
  say "In your browser open https://tokenfactory.nebius.com and its page for API keys."
  say "Make a key there and copy all of it."
  save_unseen key NEBIUS_API_KEY "$NEBIUS_ENV"
}

# Fills CONTAINER with what every container of RoboLab's image starts with: RoboLab's own documented
# line, the driver's graphics as `docker` asked for them, and both commits: the image has no git
# history of RoboLab, and the record of what flew must not hang on git reading ours in there. The
# output has its outside path as well, so that a runner's paths hold inside. The caches are those
# of Isaac Sim's container page: shaders compile once.
need_robolab() {
  need_licence
  need_docker
  image_is_here "$ROBOLAB_IMAGE" || die "RoboLab's image is not here: bash setup_box.sh robolab"
  CONTAINER=(--gpus all --network host -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all
    -e PYTHONUNBUFFERED=1 -e "ROBOLAB_COMMIT=$ROBOLAB_COMMIT" -w /workspace/robolab
    -v "$BOX/output:/workspace/robolab/output"
    -v "$BOX/output:$BOX/output"
    -v "$BOX/cache/kit:/isaac-sim/kit/cache"
    -v "$BOX/cache/ov:/root/.cache/ov"
    -v "$BOX/cache/gl:/root/.cache/nvidia/GLCache"
    -v "$BOX/cache/compute:/root/.nv/ComputeCache"
    -v "$BOX/cache/data:/root/.local/share/ov/data")
  mkdir -p "$BOX/output" "$BOX"/cache/{kit,ov,gl,compute,data}
  [ ! -d "$ROBOGLOT" ] || CONTAINER+=(-v "$ROBOGLOT:/workspace/roboglot:ro"
    -e "ROBOGLOT_COMMIT=$(git -C "$ROBOGLOT" rev-parse --verify --quiet HEAD || true)")
}

do_smoke() {
  local log=$LOGS/$STAMP-episode.log
  need_named
  need_robolab
  CONTAINERS=(robolab-smoke)
  docker rm -f robolab-smoke > /dev/null 2>&1 || true
  say "    RoboLab's install check and its empty episode. The first start compiles shaders."
  # Kit may end the process before pytest has summed up, and may crash or hang on its way out. So it
  # is the episode's own line that counts, and there is a time limit. It kills, because Docker's
  # client hands any other signal on to a container that ignores it.
  timeout --foreground --signal=KILL 3600 docker run --rm --name robolab-smoke "${CONTAINER[@]}" \
    --entrypoint "$SIM_PYTHON" "$ROBOLAB_IMAGE" \
    -m pytest tests/test_isaaclab.py tests/test_run_empty.py -v | tee "$log" \
    || warn "the container did not end well. The episode's own line decides."
  sed -n '/::test_run_empty_episode/,$p' "$log" | grep PASSED > /dev/null \
    || die "the episode did not pass: $log"
  ok "RoboLab played its empty episode"
  do_version
  [[ $("$PROGRAMS/claude" --version) == "$CLAUDE_VERSION "* ]] || die "claude is another version."
  ok "Claude Code $CLAUDE_VERSION"
}

# What each process of `measure` runs in the container. It writes no video, which an episode does.
measure_py() {
  cat << 'EOF'
"""One simulator process: a task by its place in the sorted list, with the arm held still."""

import argparse
import os
import pathlib
import sys
import time
import traceback

import cv2  # noqa: F401  RoboLab's scripts import it before Isaac Lab and say to leave it there
from isaaclab.app import AppLauncher

# The same words and RoboLab's same presets as in run.py, and the same default.
VIEWS = {"wrist,left": "WRIST_LEFT", "wrist,left,right": "WRIST_LEFT_RIGHT"}

parser = argparse.ArgumentParser()
parser.add_argument("--slot", type=int, required=True)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--views", choices=tuple(VIEWS), default="wrist,left")
parser.add_argument("--colour-only", action="store_true")
parser.add_argument("--stock-rate-limit", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.kit_args = "--/app/hangDetector/enabled=false"  # a process waits long for the others to start
sys.argv = sys.argv[:1]  # Kit reads the command line as well
here = pathlib.Path(__file__).parent
RATE_LIMITER = "/app/runLoops/main/rateLimitEnabled"


def measure():
    import carb.settings
    import torch
    from robolab.constants import TASK_DIR, set_output_dir
    from robolab.core.environments.factory import get_envs
    from robolab.core.environments.runtime import create_env
    from robolab.registrations.droid import camera_presets
    from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs
    from robolab.robots import droid
    from robolab.variations.camera import with_depth

    cameras = list(getattr(camera_presets, VIEWS[args.views]))
    if not args.colour_only:
        # with_depth() does not reach the wrist camera, which belongs to the robot's own config.
        droid._WRIST_CAM.data_types = ["rgb", "depth"]
        cameras = [c if c is droid.WristCameraCfg else with_depth(c) for c in cameras]
    tasks = sorted(f for f in pathlib.Path(TASK_DIR, "benchmark").rglob("*.py") if f.name[0] != "_")
    task = str(tasks[args.slot % len(tasks)])
    auto_register_droid_envs(task=task, cameras=cameras, lazy_sensor_update=args.colour_only)
    set_output_dir(str(here / f"slot{args.slot}"))
    env, _ = create_env(get_envs()[0], device=args.device, num_envs=1, use_fabric=True)
    env.reset()
    settings = carb.settings.get_settings()
    if not args.stock_rate_limit:  # off, as the board's first entry had it and disclosed it
        settings.set_bool(RATE_LIMITER, False)  # here, as making the environment switches it on
    hold = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    hold[:, :7] = env.scene["robot"].data.joint_pos[:, :7]
    for _ in range(10):  # the first steps compile shaders
        env.step(hold)
    (here / f"ready.{args.slot}").touch()
    while not (here / "go").exists():
        time.sleep(0.1)

    began = time.perf_counter()
    for _ in range(args.steps):
        observation, *_ = env.step(hold)
        for picture in observation["image_obs"].values():
            picture.cpu()  # a pilot's pictures leave the card
    speed = args.steps / (time.perf_counter() - began)
    sensors = env.scene.sensors.items()
    drew = {name: s.cfg.data_types for name, s in sensors if hasattr(s.cfg, "data_types")}
    part = here / f"part.{args.slot}"
    limited = settings.get(RATE_LIMITER)
    part.write_text(f"{speed:.2f} steps/s, rate limiter {limited}, drawing {drew}\n")
    part.rename(here / f"result.{args.slot}")


app = AppLauncher(args).app
try:
    measure()
except BaseException:
    traceback.print_exc()
    os._exit(1)
os._exit(0)  # Kit can hang on its way out, and nothing is left to save
EOF
}

# await FILE CONTAINER: until a simulator process has written the file, or has ended without it. For
# half an hour at most, because with too many of them on the card Isaac Sim may hang and not end.
await() {
  local limit=$((SECONDS + 1800))
  while [ ! -e "$1" ]; do
    if [ "$SECONDS" -gt "$limit" ] \
      || [ "$(docker inspect --format '{{.State.Running}}' "$2")" != true ] && [ ! -e "$1" ]; then
      docker logs --tail 40 "$2"
      die "$2 ended early, or was silent for half an hour. The end of what it wrote is above."
    fi
    sleep 1
  done
}

card_in_use() { nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; }

do_measure() {
  local count=${1:-0} run slot name began
  [[ $count =~ ^[1-9][0-9]?$ ]] || die "say how many processes: measure 4"
  need_robolab
  run=$BOX/gate0/$STAMP-$count
  mkdir -p "$run"
  measure_py > "$run/measure.py"
  say "    the card before any (memory, work): $(card_in_use)"
  # One after another, as the board's second entry starts its own: a start is the hungriest moment.
  for ((slot = 0; slot < count; slot++)); do
    name=robolab-measure-$slot began=$SECONDS
    docker rm -f "$name" > /dev/null 2>&1 || true
    CONTAINERS+=("$name")
    docker run -d --name "$name" "${CONTAINER[@]}" -v "$run:/measure" \
      --entrypoint "$SIM_PYTHON" "$ROBOLAB_IMAGE" \
      /measure/measure.py --headless --slot "$slot" "${@:2}" > /dev/null
    await "$run/ready.$slot" "$name"
    say "    process $((slot + 1)) was ready after $((SECONDS - began)) s: $(card_in_use)"
  done
  touch "$run/go"
  sleep 3
  say "    the card while all of them step: $(card_in_use)"
  docker stats --no-stream --format '    {{.Name}}: RAM {{.MemUsage}}, processor {{.CPUPerc}}' \
    "${CONTAINERS[@]}"
  for ((slot = 0; slot < count; slot++)); do await "$run/result.$slot" "robolab-measure-$slot"; done
  # RoboLab takes 15 steps for each second of an episode.
  awk '{ print "    " $0; sum += $1 }
    END { printf "    together %.2f steps/s: %.2f s of episode a second\n", sum, sum / 15 }' \
    "$run"/result.*
}

# A runner holds the standard input of what it starts, and ends it with a kill. That reaches
# Docker's client and never the container, which would keep its part of the card. But Docker closes
# the container's input when its client goes, so the container watches that and ends. By hand, in a
# terminal, Ctrl-C ends it.
# What the container writes belongs to root. The runner is another user, and has to shorten a file
# whose last row a dead engine left half written. So everybody on the machine may write to them.
do_python() {
  local word inside='umask 0; trap "exit 143" INT TERM; '
  [ $# -gt 0 ] || die "say which file: python /workspace/roboglot/bridge/robolab/run.py --help"
  need_robolab
  for word in "$@"; do
    [[ $word != /* || $word == /workspace/* || $word == "$BOX/output/"* ]] \
      || die "the container does not see $word. What a run reads and writes lies in $BOX/output"
  done
  if [ -p /dev/stdin ]; then
    CONTAINER+=(-i)
    inside+='exec 3<&0; { cat <&3 > /dev/null; echo "ended: its input closed" >&2; kill $$; } & '
  fi
  trap - EXIT
  exec docker run --rm "${CONTAINER[@]}" --entrypoint /bin/bash "$ROBOLAB_IMAGE" \
    -c "$inside$SIM_PYTHON"' "$@" & wait $!' python "$@"
}

COMMAND=${1:-help}
[ $# -eq 0 ] || shift
ACCEPTED=0 COMMIT='' MOVEMENTS='' SCORED=0 REST=()
while [ $# -gt 0 ]; do
  case "$1" in
    --accept-isaac-licence | --accept-isaac-license) ACCEPTED=1 ;;
    --commit) COMMIT=${2:?--commit wants the 40 digits of a commit} && shift ;;
    --movements) MOVEMENTS=${2:?--movements wants a number} && shift ;;
    --scored) SCORED=1 ;;
    --branch) die "a branch moves, so none is taken: name what flies by --commit and --movements" ;;
    *) REST+=("$1") ;;
  esac
  shift
done
[[ ${#REST[@]} -eq 0 || $COMMAND == measure || $COMMAND == python ]] \
  || die "$COMMAND does not know ${REST[*]}. See: bash setup_box.sh help"

if [[ $COMMAND =~ ^(check|driver|docker|robolab|roboglot|claude|smoke|version|all|measure)$ ]]; then
  mkdir -p "$LOGS"
  if [ -z "${SETUP_BOX_LOG:-}" ]; then
    # What it says is kept as well. -i: Ctrl-C does not cut the log short.
    export SETUP_BOX_LOG=$LOGS/$STAMP-$COMMAND.log
    exec > >(tee -ia "$SETUP_BOX_LOG") 2>&1
  fi
fi

case "$COMMAND" in
  check | driver | docker | smoke | version) step "$COMMAND" "do_$COMMAND" ;;
  roboglot | claude) step "$COMMAND" "get_$COMMAND" ;;
  robolab)
    need_licence
    need_docker
    step "downloads" beside pull_isaac get_robolab
    step "RoboLab's image, by RoboLab's own script" build_robolab
    ;;
  all)
    need_named
    need_licence
    for part in check driver docker; do step "$part" "do_$part"; done
    step "downloads" beside pull_isaac get_robolab get_roboglot get_claude
    step "RoboLab's image, by RoboLab's own script" build_robolab
    step "smoke" do_smoke
    ;;
  token | key) "do_$COMMAND" ;;
  measure) step "measure" do_measure "${REST[@]}" ;;
  python) do_python "${REST[@]}" ;;
  help | -h | --help) sed -n '2,/^set -/ { /^#/ s/^# \{0,1\}//p }' "$SELF" ;;
  *) die "there is no subcommand $COMMAND. See: bash setup_box.sh help" ;;
esac
