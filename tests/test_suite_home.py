"""Every road from the suite to a home folder ends in the suite's own scratch folder.

Roboglot and the libraries it drives keep files under the home of whoever runs them: memory,
the registry, a robot's onboard keys, the sim radio's air, the policy server's token, Hugging
Face's token and caches. A test that reaches one of those writes, or reads, the contributor's
own. The conftest moves the home of every test (`_home_in_tmp`) and of what a whole module
shares (`_home_for_the_session`).

Each row below is one road, as a survey of the code's roads to the home found them, resolved
the way the code resolves it, at the time a test would call it.

Two roads are not rows. git reads `~/.gitconfig` and the files it ignores everywhere, so the
tests that ask it what is tracked hand it the real home (`support.git_ls_files`), which it only
reads. `APPDATA`, `LOCALAPPDATA`, `platformdirs` and `click.get_app_dir` are read by nothing
here.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from tests import conftest, support

REPO = Path(__file__).resolve().parents[1]


def _memory() -> Path:
    from roboglot.memory import memory_dir

    return memory_dir()


def _registry() -> Path:
    from roboglot.registry import registry_dir

    return registry_dir()


def _onboard() -> Path:
    from roboglot.onboard.store import onboard_dir

    return onboard_dir()


def _hugging_face_token() -> Path:
    from roboglot_lerobot.policy.endpoint import token_path

    return token_path()


def _lerobot_calibration() -> Path:
    return Path(os.environ["HF_LEROBOT_CALIBRATION"])


def _sim_air() -> Path:
    from roboglot.radio.sim import default_air_dir

    return default_air_dir()


def _policy_token() -> Path:
    """The file `policy serve` writes a token into and the client reads one from, given neither
    a token nor a file: both expand `DEFAULT_TOKEN_FILE` when they are called."""
    from roboglot_lerobot.policy import protocol

    return Path(os.path.expanduser(protocol.DEFAULT_TOKEN_FILE))


def _ui_token_folder() -> Path:
    """Where `roboglot ui` keeps its token when the registry folder came from a `.env`: the
    registry's default, under the home, on purpose."""
    from roboglot.registry import DEFAULT_DIR

    return Path(DEFAULT_DIR).expanduser()


def _home() -> Path:
    """The home itself, as `Path.home()` gives it: what `roboglot`'s `_home_relative` measures a
    printed path against, and what Streamlit's settings (the ui job) are kept under."""
    return Path.home()


def _expanded_home() -> Path:
    """The home as `~` expands: where matplotlib's and torch's caches go (the policy job) unless
    their own variables say otherwise, which the suite does not set."""
    return Path(os.path.expanduser("~"))


def _moss_runs() -> Path:
    bridge = support.load_script(
        REPO / "bridge" / "moss" / "roboglot_moss_bridge.py", "moss_bridge_home"
    )
    return Path(bridge.runs_dir())


def _duck_config() -> Path:
    """The body's own config file, read by the Open Duck bridge and camera daemon: their
    `--duck-config` default, expanded as they expand it."""
    return Path(os.path.expanduser("~/duck_config.json"))


ROADS: dict[str, Callable[[], Path]] = {
    "memory": _memory,
    "registry": _registry,
    "onboard": _onboard,
    "hugging-face-token": _hugging_face_token,
    "lerobot-calibration": _lerobot_calibration,
    "sim-air": _sim_air,
    "policy-token": _policy_token,
    "ui-token-folder": _ui_token_folder,
    "moss-runs": _moss_runs,
    "duck-config": _duck_config,
    "home": _home,
    "expanded-home": _expanded_home,
}
"""Each road, and how the code resolves it."""


@pytest.mark.parametrize("road", list(ROADS))
def test_the_road_ends_in_the_suites_scratch_folder(
    road: str, tmp_path_factory: pytest.TempPathFactory
) -> None:
    base = tmp_path_factory.getbasetemp().resolve()
    where = ROADS[road]().resolve()
    assert where.is_relative_to(base), f"{where} is outside the suite's scratch folder {base}"


@pytest.fixture(scope="module")
def home_a_module_shares() -> Path:
    return Path.home()


def test_what_a_whole_module_shares_is_made_in_a_scratch_home_too(
    home_a_module_shares: Path, _home_in_tmp: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """A fixture with a wider scope than a test's is made before the test's home is, so it needs
    the session's, or it would be the one place left that finds the real one."""
    base = tmp_path_factory.getbasetemp().resolve()
    assert home_a_module_shares.resolve().is_relative_to(base)
    assert home_a_module_shares != _home_in_tmp == Path.home(), "each test has one of its own"


def test_the_home_the_session_is_checked_against_is_the_real_one(_home_in_tmp: Path) -> None:
    """The check at the end of a session compares the real `~/.roboglot` with itself, so the path
    has to have been read before any fixture moved the home."""
    assert conftest.REAL_ROBOGLOT == support.REAL_HOME / ".roboglot"
    assert support.REAL_HOME not in (_home_in_tmp, Path.home())


def test_a_file_written_changed_or_removed_in_the_real_home_is_seen(tmp_path: Path) -> None:
    """What the check at the end of a session goes by: a key made, a registry written over with as
    many bytes, and a note deleted each read as a difference, and a folder nobody touched as
    none. A home with no Roboglot in it, as on CI, reads as empty rather than as a failure."""
    folder = tmp_path / ".roboglot"
    assert conftest.files_under(folder) == {}
    (folder / "onboard").mkdir(parents=True)
    robots = folder / "robots.json"
    robots.write_text("{}", encoding="utf-8")
    os.utime(robots, ns=(1, 1))
    first = conftest.files_under(folder)
    assert set(first) == {"onboard", "robots.json"}
    assert conftest.files_under(folder) == first
    robots.write_text("[]", encoding="utf-8")
    (folder / "onboard" / "key").write_text("k", encoding="utf-8")
    second = conftest.files_under(folder)
    assert second["robots.json"] != first["robots.json"] and "onboard/key" in second
    robots.unlink()
    assert "robots.json" not in conftest.files_under(folder)
