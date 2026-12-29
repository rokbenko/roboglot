"""Which Roboglot a rented machine flies, by `bridge/robolab/setup_box.sh` (`roboglot`, `version`),
and how its pilot's sign-in gets there (`token`, `key`).

The script itself runs here, against a small repository in the place of GitHub's. What it downloads,
unpacks and installs besides is left to stand-ins, so all that is held here are two rules. What
flies is named by its whole commit and by the number of its movements, the machine says both, and it
refuses any other. And a sign-in is typed unseen by its owner, and stands in one file that nobody
else can read. The rest of the script needs a machine with a card, but for one turn of `docker` that
an image of Vast.ai's asked for.
"""

from __future__ import annotations

import os
import re
import select
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from roboglot_robolab.movements import MOVEMENTS
from tests.support import HANG_S

SCRIPT = Path(__file__).resolve().parents[1] / "bridge" / "robolab" / "setup_box.sh"
GITHUB = "https://github.com/rokbenko/roboglot.git"
MAIN, SIDE, TAGGED = 19, 20, 21
"""How many movements the commit on main has, the one that is on a branch alone, and the one that a
tag names."""

SIGN_INS = {
    "token": ("CLAUDE_CODE_OAUTH_TOKEN", "claude.env", "Claude Code's token"),
    "key": ("NEBIUS_API_KEY", "nebius.env", "the Nebius key"),
}
"""The two, by the subcommand that saves each: its variable, its file, and what the machine calls
it. Claude flies by the first and an open LLM by the second."""
one_of_the_two = pytest.mark.parametrize("command", SIGN_INS)

STAND_INS = {
    # Every sum is right. It reads what it is given, as the real one does: an `echo` into a pipe
    # that nobody reads any more fails, and to the script that is a wrong sum.
    "sha256sum": "cat > /dev/null",
    # so nothing is downloaded
    "curl": 'echo "no download was due: $*" && exit 9',
    # tar -xzf FILE -C DIR --strip-components 1
    "tar": 'cp "$(dirname "$0")/uv" "$4/uv"',
    # an environment whose Python can count one thing alone, and names one that is left out
    "uv": """[ "$*" = "sync --locked" ] || exit 9
mkdir -p .venv/bin
printf '#!/bin/sh\\necho $(wc -l < "$(dirname "$0")/../../movements") give\\n' > .venv/bin/python
printf '#!/bin/sh\\necho roboglot 9.9.9\\n' > .venv/bin/roboglot
chmod +x .venv/bin/*""",
    # has every image, and says what it would run
    "docker": '[ "$1" != run ] || printf "%s\\n" "$@"',
}


def _bash() -> str | None:
    """Git's own on Windows, where `bash` alone may be another system's."""
    if sys.platform != "win32":
        return shutil.which("bash")
    git = shutil.which("git")
    there = [] if git is None else [up / "bin" / "bash.exe" for up in Path(git).parents]
    return next((str(path) for path in there if path.is_file()), None)


BASH = _bash()
pytestmark = [
    pytest.mark.skipif(BASH is None, reason="no bash here"),
    pytest.mark.skipif(sys.platform == "darwin", reason="the script is Ubuntu's, by its bash"),
]


class Machine:
    """A home folder with nothing in it, and a GitHub that has three commits."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.home, self.github = folder, folder / "home", folder / "github"
        self.programs = folder / "programs"
        for made in (self.home, self.github, self.programs):
            made.mkdir()
        for name, does in STAND_INS.items():
            self.stand_in(name, does)
        self.git("init", "--quiet", "--initial-branch", "main")
        (self.github / ".gitignore").write_text(".venv/\n", encoding="utf-8", newline="\n")
        (self.github / "bridge" / "robolab").mkdir(parents=True)
        shutil.copy(SCRIPT, self.github / "bridge" / "robolab" / SCRIPT.name)
        self.main = self.commit(MAIN)
        self.git("checkout", "--quiet", "-b", "side")
        self.side = self.commit(SIDE)
        self.git("checkout", "--quiet", "--detach")
        self.tagged = self.commit(TAGGED)
        self.git("tag", "flown-1")
        self.git("checkout", "--quiet", "main")

    def stand_in(self, name: str, does: str) -> None:
        path = self.programs / name
        path.write_text(f"#!/bin/sh\n{does}\n", encoding="utf-8", newline="\n")
        path.chmod(0o755)

    @property
    def checkout(self) -> Path:
        return self.home / "robolab-run" / "roboglot"

    @property
    def environment(self) -> Mapping[str, str]:
        """Nobody's own settings of git, and the small repository wherever GitHub's is asked for."""
        return {
            **os.environ,
            "HOME": str(self.home),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{self.github.as_uri()}.insteadOf",
            "GIT_CONFIG_VALUE_0": GITHUB,
        }

    def git(self, *words: str) -> str:
        who = ("-c", "user.name=nobody", "-c", "user.email=nobody@example.com")
        done = subprocess.run(
            ["git", *who, *words],
            cwd=self.github,
            env=self.environment,
            capture_output=True,
            text=True,
            check=True,
            timeout=HANG_S,
        )
        return done.stdout.strip()

    def commit(self, movements: int) -> str:
        (self.github / "movements").write_text("one\n" * movements, "utf-8", newline="\n")
        self.git("add", "--all")
        self.git("commit", "--quiet", "--message", f"{movements} movements")
        return self.git("rev-parse", "HEAD")

    def run(self, *words: str, script: Path = SCRIPT) -> tuple[int, str]:
        """The script with these words: its exit code, and all that it says."""
        assert BASH is not None
        # its own folder goes first, by the name that this bash has for it
        first = 'cd "$1" && PATH=$PWD:$PATH && cd / && shift && exec bash "$@"'
        done = subprocess.run(
            [BASH, "-c", first, "bash", str(self.programs), script.as_posix(), *words],
            env=self.environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=HANG_S,
        )
        return done.returncode, done.stdout.decode("utf-8", "replace")

    def typed(self, command: str, keys: str) -> tuple[int, str]:
        """The script in a terminal, with every step of it traced, and somebody who types these
        keys once nothing shows any more: its exit code, and all that the terminal showed."""
        import pty
        import termios

        assert BASH is not None
        ours, its = pty.openpty()
        shown, until, waits = b"", time.monotonic() + HANG_S, True
        with subprocess.Popen(
            [BASH, "-x", str(SCRIPT), command],
            env=self.environment,
            stdin=its,
            stdout=its,
            stderr=its,
        ) as process:
            try:
                over = False
                while not over:
                    over = process.poll() is not None
                    while select.select([ours], [], [], 0.01)[0]:
                        shown += os.read(ours, 65_536)
                    if waits and not termios.tcgetattr(its)[3] & termios.ECHO:
                        os.write(ours, keys.encode())
                        waits = False
                    assert time.monotonic() < until, shown.decode("utf-8", "replace")
            finally:
                process.kill()
                os.close(ours)
                os.close(its)
        return process.returncode, shown.decode("utf-8", "replace")

    def sign_in(self, command: str) -> Path:
        """The file that the subcommand saves."""
        return self.home / ".config" / "robolab-run" / SIGN_INS[command][1]


@pytest.fixture
def machine(tmp_path: Path) -> Machine:
    return Machine(tmp_path)


def named(commit: str, movements: int) -> tuple[str, ...]:
    return "--commit", commit, "--movements", str(movements)


def test_a_machine_says_which_roboglot_it_flies_and_refuses_another(machine: Machine) -> None:
    code, said = machine.run("roboglot", *named(machine.main, MAIN))
    assert code == 0, said
    assert f"roboglot 9.9.9 at {machine.main}, with {MAIN} movements" in said
    assert "of these the LLM does not get: give\n" in said
    assert "published, on main" in said and "this script is not the one" not in said
    # it stands at the commit and on no branch, so nothing brings it anywhere else
    head = (machine.checkout / ".git" / "HEAD").read_text("utf-8").strip()
    assert head == machine.main
    # what was named is kept, so a later line need not name it again
    code, said = machine.run("version", "--scored")
    assert code == 0 and f"with {MAIN} movements" in said, said
    # another commit, or another number, is another version
    code, said = machine.run("version", *named(machine.side, SIDE))
    assert code == 1 and f"is at {machine.main} here, and {machine.side} was named" in said, said
    code, said = machine.run("version", *named(machine.main, SIDE))
    assert code == 1 and f"{SIDE} movements were named, and that commit has {MAIN}." in said, said
    # neither was kept
    assert machine.run("version")[0] == 0
    # and a file that somebody changed on the machine is no commit's
    (machine.checkout / "movements").write_text("one\n" * (MAIN + 1), "utf-8", newline="\n")
    code, said = machine.run("version", *named(machine.main, MAIN + 1))
    assert code == 1 and "files here are not as that commit has them" in said, said


def test_the_machine_counts_the_movements_that_this_package_has() -> None:
    """The one line of Python in it, run here on the package itself: a stand-in answers above."""
    [counts] = re.findall(r"^COUNTS='\n(.*?)'$", SCRIPT.read_text("utf-8"), re.M | re.S)
    done = subprocess.run(
        [sys.executable, "-c", counts], capture_output=True, text=True, check=True, timeout=HANG_S
    )
    count, *without = done.stdout.split()
    assert int(count) == len(MOVEMENTS) and set(without) < {one.name for one in MOVEMENTS}
    assert "give" in without


def test_the_scored_run_takes_a_commit_that_stays_published(machine: Machine) -> None:
    code, said = machine.run("roboglot", *named(machine.side, SIDE))
    assert code == 0 and "good for practice, and not for the scored run" in said, said
    code, said = machine.run("version", "--scored")
    assert code == 1 and "a commit that is on main or at a tag" in said, said
    code, said = machine.run("roboglot", *named(machine.tagged, TAGGED))
    assert code == 0 and "published, as the tag flown-1" in said, said
    code, said = machine.run("version", "--scored")
    assert code == 0 and "GitHub does not answer" not in said, said
    # a run that goes on after a stop does not wait for a GitHub that is silent
    machine.github.rename(machine.folder / "away")
    code, said = machine.run("version", "--scored")
    assert code == 0 and "GitHub does not answer" in said and "as the tag flown-1" in said, said
    # the copy that Rok brought may be older than the one that flies
    old = machine.folder / "older.sh"
    old.write_text(SCRIPT.read_text("utf-8") + "# older\n", "utf-8", newline="\n")
    code, said = machine.run("version", script=old)
    assert code == 0 and "this script is not the one of that commit" in said, said


def test_the_simulators_container_is_told_the_commit_of_both(machine: Machine) -> None:
    """The record of what flew names both, also where git in there cannot read what is mounted."""
    code, said = machine.run("roboglot", *named(machine.main, MAIN))
    assert code == 0, said
    (machine.checkout.parent / "isaac-licence.txt").write_text("said yes\n", encoding="utf-8")
    code, said = machine.run("python", "/workspace/roboglot/bridge/robolab/run.py", "--help")
    assert code == 0, said
    told = {name: value for name, _, value in (line.partition("=") for line in said.splitlines())}
    assert told["ROBOGLOT_COMMIT"] == machine.main and len(told["ROBOLAB_COMMIT"]) == 40, said


def test_nothing_is_fetched_before_a_version_is_named_in_full(machine: Machine) -> None:
    for command, words in (
        ("roboglot", ()),
        ("all", ()),
        ("version", ("--commit", machine.main)),
        ("smoke", ("--movements", str(MAIN))),
        ("roboglot", named(machine.main[:8], MAIN)),
        ("roboglot", named("main", MAIN)),
    ):
        code, said = machine.run(command, *words)
        assert code == 1 and "say which Roboglot flies:" in said, (command, words, said)
    code, said = machine.run("roboglot", "--branch", "side")
    assert code == 1 and "a branch moves, so none is taken" in said, said
    assert not machine.checkout.exists()
    code, said = machine.run("roboglot", *named("0" * 40, MAIN))
    assert code == 1 and f"GitHub has no commit {'0' * 40}" in said, said


def test_a_docker_that_is_older_than_nvidias_toolkit_is_started_again(machine: Machine) -> None:
    """It looks for the toolkit when it starts. Where an image has named the toolkit in Docker's
    settings already, nothing else starts Docker again once the toolkit has come."""
    machine.stand_in("sudo", 'exec "$@"')
    machine.stand_in("systemctl", '[ "$*" != "restart docker" ] || echo again >> "$HOME/starts"')
    for name in ("git-lfs", "gpg", "nvidia-ctk", "usermod"):
        machine.stand_in(name, ":")
    refused = 'could not select device driver "" with capabilities: [[gpu]]'
    machine.stand_in(
        "docker",
        f"""case "$1" in
info) echo '{{"nvidia":{{"path":"nvidia-container-runtime"}}}}' ;;
run) [ -e "$HOME/starts" ] || {{ echo '{refused}' >&2; exit 125; }}
  printf '%s\\n' 'GPU 0: a card' libGLX_nvidia.so.0 libnvidia-rtcore.so.580 ;;
esac""",
    )
    code, said = machine.run("docker")
    assert code == 0 and refused in said and "so Docker starts again" in said, said
    assert "a container can draw on GPU 0: a card" in said, said
    # once is enough: what flies in a container would end with it
    code, said = machine.run("docker")
    assert code == 0 and "starts again" not in said, said
    assert (machine.home / "starts").read_text("utf-8").split() == ["again"]


def test_the_machine_says_which_sign_in_it_has_and_one_is_enough(machine: Machine) -> None:
    code, said = machine.run("roboglot", *named(machine.main, MAIN))
    assert code == 0, said
    here = "  ok    {} is in its place\n"
    missing = "  note  {} is not here yet. To fly with {} its owner runs: bash setup_box.sh {}\n"
    claude, nebius = (what for _name, _file, what in SIGN_INS.values())
    lines = [
        missing.format(claude, "Claude", "token"),
        missing.format(nebius, "an open LLM", "key"),
    ]
    code, said = machine.run("version")
    assert code == 0 and "".join(lines) in said, said
    for number, (command, what) in enumerate((("key", nebius), ("token", claude)), 1):
        machine.sign_in(command).parent.mkdir(parents=True, exist_ok=True)
        machine.sign_in(command).write_text("SAVED=made-up\n", encoding="utf-8")
        lines[-number] = here.format(what)
        code, said = machine.run("version")
        assert code == 0 and "".join(lines) in said and "made-up" not in said, said
    # and so does the first look at a machine, whatever else it finds wrong with it
    machine.sign_in("token").unlink()
    _code, said = machine.run("check")
    assert missing.format(claude, "Claude", "token") + here.format(nebius) in said, said


@one_of_the_two
def test_a_sign_in_is_asked_of_somebody_at_a_terminal(machine: Machine, command: str) -> None:
    """Whatever is piped in stood on a command line or in a file before."""
    code, said = machine.run(command)
    assert code == 1 and "types this into a terminal" in said, said
    assert not machine.sign_in(command).exists()


@pytest.mark.skipif(sys.platform == "win32", reason="no pty on Windows")
@one_of_the_two
def test_a_sign_in_is_typed_unseen_and_only_its_owner_can_read_it(
    machine: Machine, command: str
) -> None:
    name, _file, _what = SIGN_INS[command]
    kept = machine.sign_in(command)
    secret = "made-up." + "Ab1_-" * 30
    # copied out of a window in which it wrapped, and with a space at its end
    code, shown = machine.typed(command, f"{secret[:80]}\n{secret[80:]} \n\n")
    assert code == 0 and f"Saved in {kept}, which only you can read." in shown, shown
    assert "made-up" not in shown and "Ab1_-" not in shown, shown
    assert kept.read_text("utf-8") == f"{name}={secret}\n"
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    assert stat.S_IMODE(kept.parent.stat().st_mode) == 0o700
    everything = [path for path in machine.home.rglob("*") if path.is_file()]
    assert [path for path in everything if secret.encode() in path.read_bytes()] == [kept]
    # a part of one takes the place of nothing
    code, shown = machine.typed(command, f"{secret[:30]}\n\n")
    assert code == 1 and f"that is not a whole {command}. Nothing was saved." in shown, shown
    assert kept.read_text("utf-8") == f"{name}={secret}\n"
