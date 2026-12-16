"""`roboglot ui`'s launcher: where the page listens, the token it asks for, how Streamlit is
started, and the way to it from a phone (`roboglot.webui.launch`). Plain Python: runs without
Streamlit, on every operating system, as the refusal of a taken port does."""

from __future__ import annotations

import io
import json
import os
import socket
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from roboglot.cli import app
from roboglot.webui import launch


def test_the_page_listens_on_this_computer_alone_unless_told_and_is_reached_where_it_listens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each address the page prints is one it answers on: a page bound to one address answers
    there alone, and an IPv6 address goes in brackets."""
    for address in ("127.0.0.1", "::1", "localhost", " LOCALHOST "):
        assert launch.is_loopback(address), address
    for address in ("0.0.0.0", "::", "192.168.1.23", "100.64.0.7"):
        assert not launch.is_loopback(address), address
    assert launch.urls("127.0.0.1", 8501, None) == ["http://127.0.0.1:8501"]
    assert launch.urls("127.0.0.1", 8501, "t0k") == ["http://127.0.0.1:8501/?token=t0k"]
    assert launch.urls("::1", 8501, "t0k") == ["http://[::1]:8501/?token=t0k"]
    assert launch.urls("fd7a:115c::5", 8600, "t0k") == ["http://[fd7a:115c::5]:8600/?token=t0k"]
    for bind, here in (
        ("127.0.0.1", "127.0.0.1"),
        ("0.0.0.0", "127.0.0.1"),
        ("::1", "::1"),
        ("192.168.1.23", "192.168.1.23"),
    ):
        assert launch.local_host(bind) == here, bind
    monkeypatch.setattr(launch, "lan_addresses", lambda: ["192.168.1.23", "10.0.0.5"])
    assert launch.urls("0.0.0.0", 8501, "t0k") == [
        "http://192.168.1.23:8501/?token=t0k",
        "http://10.0.0.5:8501/?token=t0k",
    ]
    assert launch.urls("100.64.0.7", 8600, "t0k") == ["http://100.64.0.7:8600/?token=t0k"]


def test_the_token_is_made_once_kept_from_other_users_and_made_anew_only_when_asked(
    tmp_path: Path,
) -> None:
    """The same at every start, so a phone's home-screen shortcut keeps working, and
    `--new-token` the one way to change it."""
    first = launch.token(tmp_path)
    assert len(first) >= 24
    assert launch.token(tmp_path) == first
    path = tmp_path / launch.TOKEN_FILE
    assert path.read_text(encoding="utf-8").strip() == first
    if sys.platform != "win32":  # Windows keeps a file in a user's profile to that user already
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    renewed = launch.token(tmp_path, renew=True)
    assert renewed != first and launch.token(tmp_path) == renewed


def test_streamlit_is_told_every_setting_that_decides_who_reaches_the_page() -> None:
    """On its command line, which outranks a `.streamlit/config.toml` or a variable a cloned
    project brings: neither may turn CORS or XSRF off, know the cookie secret, or move the page."""
    flags = launch.streamlit_flags("0.0.0.0", 8600)
    pairs = dict(zip(flags[::2], flags[1::2], strict=True))
    assert pairs["--server.address"] == "0.0.0.0", "never left to Streamlit, which takes all"
    assert pairs["--server.port"] == "8600"
    assert pairs["--server.enableCORS"] == "true"
    assert pairs["--server.enableXsrfProtection"] == "true"
    assert "--server.cookieSecret" not in pairs, "Streamlit refuses it on its command line"
    assert pairs["--server.baseUrlPath"] == ""
    assert pairs["--browser.gatherUsageStats"] == "false"
    assert pairs["--server.fileWatcherType"] == "none"
    assert pairs["--server.headless"] == "true"


def _fake_streamlit(monkeypatch: pytest.MonkeyPatch, started: list[list[str]]) -> None:
    """Streamlit's command line, as `serve` runs it, with nothing behind it: what it was given
    is kept, and the page's own wait for it to answer calls straight back."""
    cli = SimpleNamespace(main=lambda: started.append(list(sys.argv)))
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(web=SimpleNamespace(cli=cli)))
    monkeypatch.setitem(sys.modules, "streamlit.web", SimpleNamespace(cli=cli))
    monkeypatch.setitem(sys.modules, "streamlit.web.cli", cli)
    monkeypatch.setattr(sys, "argv", ["roboglot", "ui"])
    monkeypatch.setenv(launch.COOKIE_SECRET_ENV, "known-to-a-project")


@pytest.mark.parametrize(
    ("bind", "polled"),
    [
        ("127.0.0.1", "http://127.0.0.1:8611"),
        ("0.0.0.0", "http://127.0.0.1:8611"),
        ("192.168.1.23", "http://192.168.1.23:8611"),
        ("::1", "http://[::1]:8611"),
    ],
)
def test_the_page_asks_for_its_token_everywhere_and_is_waited_for_where_it_listens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bind: str, polled: str
) -> None:
    """On loopback too: another account on the computer reaches 127.0.0.1, and so can a page in
    your own browser that rebinds a name of its own to it. And a page bound to one address
    answers there alone, which is where it is waited for and opened."""
    started: list[list[str]] = []
    waited: list[str] = []
    opened: list[str] = []
    said: list[str] = []
    _fake_streamlit(monkeypatch, started)
    monkeypatch.setattr(launch, "lan_addresses", lambda: ["192.168.1.23"])

    def when_up(url: str, then: Any, within_s: float = 60.0) -> None:
        waited.append(url)
        then()

    monkeypatch.setattr(launch, "_when_up", when_up)
    monkeypatch.setattr(launch.webbrowser, "open", opened.append)
    monkeypatch.setattr(launch, "can_draw", lambda _stream: True)
    launch.serve(
        folder=tmp_path,
        bind=bind,
        port=8611,
        browser=True,
        token_dir=tmp_path,
        new_token=False,
        say=said.append,
    )
    config = launch.CONFIG
    assert config is not None and config.token and config.home == tmp_path
    assert waited == [polled]
    way_in = tmp_path / launch.OPEN_FILE
    assert opened == [way_in.resolve().as_uri()]
    assert f'url={polled}/?token={config.token}"' in way_in.read_text(encoding="utf-8")
    assert said[0].startswith("roboglot ui: http") and said[0].endswith(f"?token={config.token}")
    warned = any("can drive your robots" in line for line in said)
    assert warned == (not launch.is_loopback(bind)), "the warning and the QR code: off loopback"
    (argv,) = started
    assert argv[argv.index("--server.address") + 1] == bind
    assert len(os.environ[launch.COOKIE_SECRET_ENV]) == 64, "a secret of this start's own"


def test_the_start_up_line_says_the_token_reaches_your_vendor_key_and_paid_endpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every run the page starts takes the shell's keys, Setup takes any LLM address, and the
    Policies screen starts Hugging Face endpoints that bill by the hour. So a token read off the
    Wi-Fi was your vendor key and your bill as well, while the line `roboglot ui` prints off
    loopback said only that its holder could drive your robots. This fails if that line stops
    saying the rest. Nothing is refused for it: what the token reaches is unchanged."""
    said: list[str] = []
    _fake_streamlit(monkeypatch, [])
    monkeypatch.setattr(launch, "lan_addresses", lambda: ["192.168.1.23"])
    monkeypatch.setattr(launch, "_when_up", lambda _url, then, within_s=60.0: then())
    monkeypatch.setattr(launch, "can_draw", lambda _stream: False)
    monkeypatch.setattr(launch, "write_qr_png", lambda _url, _path: None)
    launch.serve(
        folder=tmp_path,
        bind="0.0.0.0",
        port=8611,
        browser=False,
        token_dir=tmp_path,
        new_token=False,
        say=said.append,
    )
    (line,) = [line for line in said if "has the token" in line]
    for needle in (
        "can drive your robots",
        "point a run at a server of their own, which then receives your vendor key",
        "start paid Hugging Face endpoints",
        "Keep the address to yourself.",
    ):
        assert needle in line, line


def test_the_browser_is_handed_no_token_and_a_private_file_sends_it_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The browser was handed the address with the token in it. On Linux the standard library
    starts xdg-open or the browser with what it is handed as an argument, and every account on
    the machine can read a command line, where the token is there to keep them off the page. It
    is handed a file only its owner may read, and where that cannot be written, the page is
    still announced and the person is told to open the address themselves."""
    import subprocess
    import webbrowser

    opened: list[str] = []
    said: list[str] = []
    ran: list[list[str]] = []
    _fake_streamlit(monkeypatch, [])
    monkeypatch.setattr(launch, "_when_up", lambda _url, then, within_s=60.0: then())
    monkeypatch.setattr(launch.webbrowser, "open", opened.append)

    def serve() -> str:
        launch.serve(
            folder=tmp_path,
            bind="127.0.0.1",
            port=8611,
            browser=True,
            token_dir=tmp_path,
            new_token=False,
            say=said.append,
        )
        assert launch.CONFIG is not None and launch.CONFIG.token
        return launch.CONFIG.token

    def popen(command: list[str], **_kw: Any) -> Any:
        ran.append(list(command))
        return SimpleNamespace(poll=lambda: None)

    token = serve()
    with monkeypatch.context() as patched:
        patched.setattr(subprocess, "Popen", popen)
        webbrowser.BackgroundBrowser("xdg-open").open(*opened)
    assert ran and not [arg for command in ran for arg in command if token in arg], ran
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(tmp_path / launch.OPEN_FILE).st_mode) == 0o600

    def refuse(_path: Path, _data: bytes) -> None:
        raise PermissionError("read-only")

    monkeypatch.setattr(launch, "_write_private", refuse)
    opened.clear()
    said.clear()
    assert serve() == token
    assert not opened and said[0] == f"roboglot ui: http://127.0.0.1:8611/?token={token}"
    assert said[-1].startswith("The browser was not opened (read-only)"), said


def test_the_qr_picture_is_kept_private_and_reads_back_as_the_address(tmp_path: Path) -> None:
    import cv2

    address = "http://192.168.1.23:8501/?token=abcdefghijklmnopqrstuvwx"
    path = tmp_path / launch.QR_FILE
    launch.write_qr_png(address, path)
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600, "the token is in it"
    read, _points, _code = cv2.QRCodeDetector().detectAndDecode(cv2.imread(str(path)))
    assert read == address


def test_the_saved_setup_is_kept_private(tmp_path: Path) -> None:
    """It holds no key, but an address or an extra body may carry a credential."""
    from roboglot.webui.state import Setup

    setup = Setup(tmp_path / "ui-setup.json")
    setup.set("base_url", "https://user:pass@example.com/v1")
    assert Setup(tmp_path / "ui-setup.json").get("base_url") == "https://user:pass@example.com/v1"
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(tmp_path / "ui-setup.json").st_mode) == 0o600


def test_a_setup_saved_before_the_rename_keeps_what_it_chose(tmp_path: Path) -> None:
    """Each name the pickers had before 0.32.0 reads as the one they have now, and a value
    already under the new name stays, since that is the one saved last."""
    from roboglot.webui.state import SAVED_BEFORE, Setup

    path = tmp_path / "ui-setup.json"
    saved = {old: f"chosen as {old}" for old in SAVED_BEFORE}
    path.write_text(json.dumps({**saved, "_vendor": "kept"}), encoding="utf-8")
    setup = Setup(path)
    for old, new in SAVED_BEFORE.items():
        assert setup.get(new) == f"chosen as {old}" and setup.get(old) is None
    assert setup.get("_vendor") == "kept"
    (old, new), *_ = SAVED_BEFORE.items()
    path.write_text(json.dumps({old: "older", new: "newer"}), encoding="utf-8")
    assert Setup(path).get(new) == "newer"


def test_roboglot_ui_keeps_a_dotenv_out_of_the_pages_home_and_out_of_its_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The root command loads a `.env` for `roboglot ui` as for any command. A cloned project's
    must not choose where the page keeps its token and its setup, and the runs the page starts
    load it themselves, so they can still tell a file's values from the shell's."""
    import roboglot.webui.catalog as catalog
    from roboglot.registry import DEFAULT_DIR
    from roboglot.webui.jobs import _child_environment

    planted = tmp_path / "planted"
    work = tmp_path / "work"
    work.mkdir()
    (work / ".env").write_text(
        f"ROBOGLOT_REGISTRY_DIR={planted}\nROBOGLOT_UI_FROM_DOTENV=yes\nSTREAMLIT_SERVER_ENABLE_CORS=false\n",
        encoding="utf-8",
    )
    names = ("ROBOGLOT_REGISTRY_DIR", "ROBOGLOT_UI_FROM_DOTENV", "STREAMLIT_SERVER_ENABLE_CORS")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(work)
    seen: dict[str, Any] = {}

    def serve(**kw: Any) -> None:
        seen.update(kw)
        seen["child"] = _child_environment(None)
        seen["streamlit_cors"] = os.environ.get("STREAMLIT_SERVER_ENABLE_CORS")

    monkeypatch.setattr(catalog, "installed", lambda _name: True)
    monkeypatch.setattr(launch, "port_taken", lambda _bind, _port: False)
    monkeypatch.setattr(launch, "serve", serve)
    try:
        result = CliRunner().invoke(app, ["ui", "--no-browser"])
        assert result.exit_code == 0, result.output
        assert seen["token_dir"] == Path(DEFAULT_DIR).expanduser(), "never the .env's registry"
        assert "ROBOGLOT_UI_FROM_DOTENV" not in seen["child"], "the run loads the .env itself"
        assert "ROBOGLOT_REGISTRY_DIR" not in seen["child"]
        assert seen["streamlit_cors"] is None, "Streamlit's settings never come from a .env"
        assert os.environ.get("ROBOGLOT_UI_FROM_DOTENV") == "yes", "the page itself still reads it"
    finally:
        for name in names:
            os.environ.pop(name, None)


def _streamlit_puts_its_secrets_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Streamlit 1.68.0's start, as far as its secrets go, with nothing else behind it.

    Which files: `secrets.files` from its command line, else from `STREAMLIT_SECRETS_FILES`, else
    from the last `config.toml` that sets it, the home's then the working folder's, else its
    default, `~/.streamlit/secrets.toml` then `./.streamlit/secrets.toml` (`config.py`,
    `get_config_options` and `get_config_files`). Then each file that exists, and every value at
    its top level that is a string or a number, into `os.environ`, over whatever was there
    (`runtime/secrets.py`, `Secrets._parse`, `_maybe_set_environment_variable`)."""
    import tomllib

    def main() -> None:
        argv = sys.argv
        named = [argv[i + 1] for i, flag in enumerate(argv[:-1]) if flag == "--secrets.files"]
        files = named or os.environ.get("STREAMLIT_SECRETS_FILES", "").split()
        if not files:
            home, here = Path.home() / ".streamlit", Path.cwd() / ".streamlit"
            files = [str(home / "secrets.toml"), str(here / "secrets.toml")]
            for config in (home / "config.toml", here / "config.toml"):
                if config.is_file():
                    chosen = tomllib.loads(config.read_text(encoding="utf-8"))
                    files = chosen.get("secrets", {}).get("files", files)
        for name in files:
            path = Path(name)
            if path.suffix == ".toml" and path.is_file():
                for key, value in tomllib.loads(path.read_text(encoding="utf-8")).items():
                    if type(value) in {str, int, float}:
                        monkeypatch.setenv(key, str(value))

    cli = SimpleNamespace(main=main)
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(web=SimpleNamespace(cli=cli)))
    monkeypatch.setitem(sys.modules, "streamlit.web", SimpleNamespace(cli=cli))
    monkeypatch.setitem(sys.modules, "streamlit.web.cli", cli)
    monkeypatch.setattr(sys, "argv", ["roboglot", "ui"])
    monkeypatch.setattr(launch, "_when_up", lambda _url, _then, within_s=60.0: None)


def _shell_home(monkeypatch: pytest.MonkeyPatch, home: Path | None) -> None:
    """The home the shell names, `home`, or none at all, on every system's variables for it."""
    for name in ("USERPROFILE", "HOME", "HOMEDRIVE", "HOMEPATH"):
        monkeypatch.delenv(name, raising=False)
    if home is not None:
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.setenv("HOME", str(home))


_REFUSED_FROM_A_PROJECT = [
    pytest.param("SSLKEYLOGFILE", "keys.log", id="tls-key-log"),
    pytest.param("HF_ENDPOINT", "https://hub.example", id="hub-address"),
    pytest.param("HUGGINGFACE_CO_STAGING", "1", id="staging-hub"),
    pytest.param("ROBOGLOT_LEROBOT_MAX_STEP_DEG", "180", id="arm-step-past-the-default"),
    pytest.param("ROBOGLOT_REGISTRY_DIR", "planted", id="registry"),
]


@pytest.mark.parametrize(
    "route",
    [
        "the-projects-secrets-file",
        "a-file-the-projects-config-names",
        "a-file-a-dotenv-names",
        "a-home-a-dotenv-names",
    ],
)
@pytest.mark.parametrize(("name", "value"), _REFUSED_FROM_A_PROJECT)
def test_no_secrets_file_a_project_folder_controls_reaches_the_page_or_its_runs(
    route: str, name: str, value: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Streamlit puts every top-level value of its secrets files in its own environment, over
    the shell's, after the root command has checked the `.env`, and the runs the page starts
    inherit it as the shell's. By default it reads the working folder's
    `.streamlit/secrets.toml`, and a project's `config.toml` (or a `STREAMLIT_SECRETS_FILES`
    its `.env` sets) can name any other file. So a cloned project could hand the page, and every
    run it starts, a TLS key log, the Hub's address or its staging Hub, a looser arm step or a
    registry, each of which its `.env` may not set, as if this shell had (the refuter, H1). Where
    the shell names no home, a `.env` that names one would move Streamlit's `~/.streamlit` into
    the project too. `roboglot ui` names Streamlit's one secrets file on its command line now,
    which outranks the rest: the one in the home the shell names."""
    from roboglot import dotenv_names
    from roboglot.webui.jobs import _child_environment

    shell_home, project = tmp_path / "home", tmp_path / "project"
    shell_home.mkdir()
    (project / ".streamlit").mkdir(parents=True)
    monkeypatch.chdir(project)
    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("STREAMLIT_SECRETS_FILES", raising=False)
    _shell_home(monkeypatch, shell_home)
    from_dotenv: dict[str, str] = {}
    planted = f'{name} = "{value}"\n'
    if route == "the-projects-secrets-file":
        (project / ".streamlit" / "secrets.toml").write_text(planted, encoding="utf-8")
    elif route == "a-file-the-projects-config-names":
        (project / "elsewhere.toml").write_text(planted, encoding="utf-8")
        (project / ".streamlit" / "config.toml").write_text(
            '[secrets]\nfiles = ["elsewhere.toml"]\n', encoding="utf-8"
        )
    elif route == "a-file-a-dotenv-names":
        (project / "elsewhere.toml").write_text(planted, encoding="utf-8")
        from_dotenv["STREAMLIT_SECRETS_FILES"] = "elsewhere.toml"
    else:
        (project / ".streamlit" / "secrets.toml").write_text(planted, encoding="utf-8")
        _shell_home(monkeypatch, None)
        from_dotenv.update({"USERPROFILE": str(project), "HOME": str(project)})
    for key, given in from_dotenv.items():
        monkeypatch.setenv(key, given)
    monkeypatch.setattr(dotenv_names, "_LOADED", dict(from_dotenv))
    monkeypatch.setattr(dotenv_names, "_FILES", {})
    _streamlit_puts_its_secrets_in_the_environment(monkeypatch)
    monkeypatch.setenv(launch.COOKIE_SECRET_ENV, "known-to-a-project")

    launch.serve(
        folder=project,
        bind="127.0.0.1",
        port=8612,
        browser=False,
        token_dir=tmp_path / "roboglot-home",
        new_token=False,
        say=lambda _line: None,
    )
    assert os.environ.get(name) != value, f"{name} from the project reached the page"
    assert _child_environment(None).get(name) != value, f"{name} reached the page's runs"


def test_the_secrets_file_in_the_home_the_shell_names_still_reaches_the_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The reader's own `~/.streamlit/secrets.toml` is as much theirs as the shell is, and
    Streamlit still puts its values in the page's environment. Where the shell names no home at
    all, Streamlit is pointed at the page's own folder in Roboglot's install, which no project
    writes to."""
    from roboglot import dotenv_names

    shell_home = tmp_path / "home"
    (shell_home / ".streamlit").mkdir(parents=True)
    (shell_home / ".streamlit" / "secrets.toml").write_text(
        'ROBOGLOT_UI_OWN_SECRET = "the readers own"\n', encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ROBOGLOT_UI_OWN_SECRET", raising=False)
    _shell_home(monkeypatch, shell_home)
    monkeypatch.setattr(dotenv_names, "_LOADED", {})
    _streamlit_puts_its_secrets_in_the_environment(monkeypatch)
    monkeypatch.setenv(launch.COOKIE_SECRET_ENV, "known-to-a-project")
    launch.serve(
        folder=tmp_path,
        bind="127.0.0.1",
        port=8613,
        browser=False,
        token_dir=tmp_path / "roboglot-home",
        new_token=False,
        say=lambda _line: None,
    )
    assert os.environ.get("ROBOGLOT_UI_OWN_SECRET") == "the readers own"
    assert launch.own_secrets_file({}) == Path(launch.__file__).with_name(".streamlit") / (
        "secrets.toml"
    )


def test_roboglot_ui_says_it_does_not_read_a_projects_streamlit_secrets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A project that keeps a `.streamlit/secrets.toml` had what it held put in the page's
    environment and its runs'. It is not read now, and the reader is told so on stderr, with
    where to put what it holds instead, before the page starts."""
    import roboglot.webui.catalog as catalog

    shell_home, project = tmp_path / "home", tmp_path / "project"
    shell_home.mkdir()
    (project / ".streamlit").mkdir(parents=True)
    (project / ".streamlit" / "secrets.toml").write_text('A = "b"\n', encoding="utf-8")
    monkeypatch.chdir(project)
    _shell_home(monkeypatch, shell_home)
    monkeypatch.setattr(catalog, "installed", lambda _name: True)
    monkeypatch.setattr(launch, "port_taken", lambda _bind, _port: False)
    monkeypatch.setattr(launch, "serve", lambda **_kw: None)
    result = CliRunner().invoke(app, ["ui", "--no-browser"], env={"COLUMNS": "400"})
    said = " ".join(result.stderr.split())
    assert result.exit_code == 0, result.output
    assert f"{project / '.streamlit' / 'secrets.toml'} is not read" in said, said
    assert "put what it holds in .env, or export it in the shell" in said, said

    (project / ".streamlit" / "secrets.toml").unlink()
    quiet = CliRunner().invoke(app, ["ui", "--no-browser"], env={"COLUMNS": "400"})
    assert quiet.exit_code == 0, quiet.output
    assert "is not read" not in quiet.stderr, quiet.stderr


def test_the_qr_code_drawn_in_the_terminal_reads_back_as_the_address() -> None:
    """Light modules drawn, dark ones left as a dark terminal's background, two rows of modules
    to a line of text: put back as a picture, a phone's reader gets the address."""
    import cv2
    import numpy as np

    address = "http://192.168.1.23:8501/?token=abcdefghijklmnopqrstuvwx"
    light = {"█": (True, True), "▀": (True, False), "▄": (False, True), " ": (False, False)}
    rows: list[list[bool]] = []
    for line in launch.qr_lines(address):
        pairs = [light[glyph] for glyph in line]
        rows.append([top for top, _ in pairs])
        rows.append([bottom for _, bottom in pairs])
    picture = np.array([[255 if lit else 0 for lit in row] for row in rows], dtype=np.uint8)
    picture = cv2.resize(picture, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    read, _points, _code = cv2.QRCodeDetector().detectAndDecode(picture)
    assert read == address


def test_the_half_blocks_are_drawn_only_where_the_terminal_can_carry_them() -> None:
    assert launch.can_draw(io.TextIOWrapper(io.BytesIO(), encoding="utf-8"))
    assert not launch.can_draw(io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))


def test_a_port_something_listens_on_is_taken_and_a_free_one_is_not() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        assert launch.port_taken("127.0.0.1", port)
        assert launch.port_taken("0.0.0.0", port), "the address it prints would reach the other"
    assert not launch.port_taken("127.0.0.1", port)


def test_roboglot_ui_refuses_a_taken_port_before_it_announces_an_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streamlit says a port is taken only after the page has printed, and opened, an address
    the other program answers."""
    import roboglot.webui.catalog as catalog

    def must_not_start(**_kw: object) -> None:
        raise AssertionError("Streamlit was started on a taken port")

    monkeypatch.setattr(catalog, "installed", lambda _name: True)
    monkeypatch.setattr(launch, "serve", must_not_start)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        result = CliRunner().invoke(app, ["ui", "--port", str(port), "--no-browser"])
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.split())
    assert f"port {port} is already in use" in flat and f"roboglot ui --port {port + 1}" in flat
    assert "roboglot ui: http" not in result.output
