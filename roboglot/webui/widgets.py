"""Streamlit pieces every screen of the page uses: widgets bound to the shared setup, a job's live
view, its questions, and the floating Stop button.

Imported by the page alone, which `roboglot ui` starts with Streamlit installed.
"""

from __future__ import annotations

import base64
import re
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import streamlit as st

from roboglot.webui import jobs as jobs_mod
from roboglot.webui.options import Option
from roboglot.webui.state import setup

STOP_KEY = "roboglot-stop"

LOOK_EVERY_S = 1.0
"""How often a screen looks for a run going anywhere on the page: the floating Stop's own beat,
which the guide promises within a second of a run starting from any tab."""

CSS = f"""
<style>
.st-key-{STOP_KEY} {{
  position: fixed; right: 1rem; bottom: 7rem; z-index: 999990;
  width: auto !important; max-width: 16rem; padding: 0.4rem;
  background: var(--background-color, transparent); border-radius: 0.6rem;
}}
.st-key-{STOP_KEY} button {{ min-height: 3.2rem; font-size: 1.1rem; font-weight: 600; }}
div[class*="st-key-roboglot-ask"] button {{ min-height: 3rem; font-size: 1.05rem; }}
</style>
"""

EITHER = {"default": None, "on": True, "off": False}
"""How a three-way option reads in the page: left to the task file or the environment, on, off."""


def style() -> None:
    st.html(CSS)


# ── the setup, bound ──


def write(name: str, value: Any) -> None:
    """Change the shared setup from this tab, and note that this tab did, so `sync` never pushes
    the value back over something typed since."""
    setup().set(name, value)
    st.session_state.setdefault("_setup_seen", {})[name] = value


def forget(name: str) -> None:
    """Take `name` out of the shared setup from this tab, as `write` puts one in."""
    setup().drop(name)
    st.session_state.setdefault("_setup_seen", {}).pop(name, None)


def sync() -> None:
    """Bring this tab's widgets up to the shared setup, before any widget is drawn: another tab,
    a phone say, may have changed it since this one last ran."""
    # whether the page asked for this drawing itself, as something a screen waited on ended
    # (`until`), rather than the person: a press's answer stays until the person moves on
    st.session_state["_page_drew"] = st.session_state.pop("_page_asked", False)
    # how often this tab has been drawn, by which a screen knows it is opened anew (`reread`)
    st.session_state["_draws"] = st.session_state.get("_draws", 0) + 1
    # Against what this tab saw when it last ran, not against a version number: this tab's own
    # writes change the setup too, and a value it wrote a moment ago must not be pushed back over
    # what the person has typed since, which is the widget's newer value arriving with this run.
    now = setup().snapshot()
    seen = st.session_state.get("_setup_seen")
    changed = now if seen is None else {k: v for k, v in now.items() if seen.get(k) != v}
    if changed:
        _know_the_kinds()
        for name, value in changed.items():
            st.session_state[f"opt:{name}"] = _shown(name, value)
    st.session_state["_setup_seen"] = now


def _shown(name: str, value: Any) -> Any:
    """A stored value as its widget holds it: a three-way option as a word, a list as lines."""
    if name in _EITHERS:
        return next((word for word, v in EITHER.items() if v == value), "default")
    if name in _LISTS:
        return "\n".join(value or [])
    if name in _NUMBERS:
        return "" if value is None else str(value)
    return value


_EITHERS: set[str] = set()
_LISTS: set[str] = set()
_NUMBERS: dict[str, str] = {}


def _know_the_kinds() -> None:
    """Which options are three-way, lists or numbers, from both commands, before any is drawn."""
    if _EITHERS or _LISTS or _NUMBERS:
        return
    from roboglot.webui.options import COMMANDS, options

    for command in COMMANDS:
        for option in options(command):
            if option.kind == "either":
                _EITHERS.add(option.name)
            elif option.kind == "list":
                _LISTS.add(option.name)
            elif option.kind in ("integer", "number"):
                _NUMBERS[option.name] = option.kind


def _stored(option: Option, shown: Any) -> Any:
    if option.kind == "either":
        return EITHER.get(str(shown))
    if option.kind == "list":
        return [line.strip() for line in str(shown or "").splitlines() if line.strip()]
    if option.kind in ("integer", "number"):
        text = str(shown or "").strip()
        if not text:
            return None
        try:
            return int(text) if option.kind == "integer" else float(text)
        except ValueError:
            return text  # kept as typed: Roboglot refuses it in its own words when the run starts
    if option.kind == "switch":
        return bool(shown)
    return shown if shown not in ("",) else None


def option_widget(option: Option, *, note: str = "") -> None:
    """One option as the widget its kind needs, bound to the shared setup."""
    if option.kind == "either":
        _EITHERS.add(option.name)
    elif option.kind == "list":
        _LISTS.add(option.name)
    elif option.kind in ("integer", "number"):
        _NUMBERS[option.name] = option.kind
    key = f"opt:{option.name}"
    if key not in st.session_state:
        st.session_state[key] = _shown(option.name, setup().get(option.name, option.default))
    label = f"{option.flag or option.name}{f'  ({note})' if note else ''}"

    def changed() -> None:
        write(option.name, _stored(option, st.session_state.get(key)))

    kw: dict[str, Any] = {"key": key, "help": option.help or None, "on_change": changed}
    if option.kind == "switch":
        st.toggle(label, **kw)
    elif option.kind == "either":
        if st.session_state.get(key) not in EITHER:
            st.session_state[key] = "default"
        st.segmented_control(label, list(EITHER), required=True, **kw)
    elif option.choices:
        choices = ["", *option.choices]
        if st.session_state.get(key) not in choices:
            st.session_state[key] = ""
        st.selectbox(label, choices, format_func=lambda v: v or "default", **kw)
    elif option.kind == "list":
        st.text_area(f"{label}, one per line", **kw)
    else:
        if st.session_state.get(key) is None:
            st.session_state[key] = ""
        st.text_input(label, **kw)


def pick(
    name: str,
    label: str,
    choices: list[Any],
    *,
    default: Any = None,
    shown: Any = None,
    help: str | None = None,
    segmented: bool = False,
) -> Any:
    """A choice from `choices`, kept in the shared setup under `name`, and returned."""
    key = f"opt:{name}"
    shared = setup()
    current = st.session_state.get(key, shared.get(name, default))
    if current not in choices:
        current = default if default in choices else (choices[0] if choices else None)
    st.session_state[key] = current
    if shared.get(name) != current:
        write(name, current)

    def changed() -> None:
        write(name, st.session_state.get(key))

    kw: dict[str, Any] = {"key": key, "help": help, "on_change": changed}
    if shown is not None:
        kw["format_func"] = shown
    if segmented:
        st.segmented_control(label, choices, required=True, **kw)
    else:
        st.selectbox(label, choices, **kw)
    return st.session_state.get(key)


def text(name: str, label: str, *, help: str | None = None, placeholder: str = "") -> str:
    """A line of text kept in the shared setup under `name`, and returned."""
    key = f"opt:{name}"
    shared = setup()
    if key not in st.session_state:
        st.session_state[key] = shared.get(name) or ""

    def changed() -> None:
        write(name, (st.session_state.get(key) or "").strip() or None)

    st.text_input(label, key=key, help=help, placeholder=placeholder, on_change=changed)
    return str(st.session_state.get(key) or "").strip()


def key_field(env: str, label: str) -> None:
    """A key typed into the page for this session: kept in the page's memory, never shown again,
    never written down, and handed to a run through its environment under `env`."""
    typed = st.text_input(
        label,
        type="password",
        key=f"key:{env}",
        help=f"Kept in this page's memory until it stops, and given to each run as {env}. "
        "Never written to a file or put on a command line.",
    )
    if typed and typed.strip() != setup().keys.get(env):
        setup().set_key(env, typed)


# ── a job, live ──


def run_folder(view: dict[str, Any]) -> Path | None:
    """The job's run folder, from its `run_dir` line, under the page's working folder where the
    child named it relative to that."""
    from roboglot.webui import launch

    given = view.get("run_dir")
    if not given:
        return None
    path = Path(str(given))
    if not path.is_absolute() and launch.CONFIG is not None:
        path = launch.CONFIG.folder / path
    return path


def last_saved_frame(folder: Path) -> Path | None:
    """The newest picture a run saved, `frames/NNNN.png` or `frames/NNNN-<camera>.png`."""
    saved = sorted((folder / "frames").glob("*.png")) if (folder / "frames").is_dir() else []
    return saved[-1] if saved else None


def frame(view: dict[str, Any]) -> None:
    """The newest frame: as it streams in while the run goes, and once the run has ended, the
    last one it saved, which the stream may have dropped to keep its pace.

    Drawn straight under a question's box, and its caption names the last call the LLM made as
    the LLM wrote it, so the caption is plain text under the image: an image's own caption is
    Markdown, which could dress up or hide what is shown beside the Yes."""
    from roboglot.ui import printable

    folder = run_folder(view) if view.get("end") else None
    saved = last_saved_frame(folder) if folder is not None else None
    if saved is not None:
        st.image(str(saved))
        st.text(printable(saved.stem))
        return
    shot = view.get("frame")
    if shot and shot.get("jpeg"):
        st.image(base64.b64decode(shot["jpeg"]))
        if shot.get("caption"):
            st.text(printable(str(shot["caption"])))


def status(view: dict[str, Any]) -> None:
    """The run's status, drawn straight above its question: plain text, since while a confirm
    waits it names the call in the pilot's own words (`the LLM chose ...`), and as a caption,
    which is Markdown, what the pilot put in an argument could hide or dress up the question."""
    from roboglot.ui import printable

    if view.get("end"):
        return
    said = view.get("status") or {}
    text = said.get("text")
    if text:
        step = said.get("step")
        st.text(printable(f"{step} · {text}" if step else str(text)))
    elif view.get("running"):
        st.caption("starting")


def questions(job: Any, view: dict[str, Any]) -> None:
    """The run's questions, each with its own two buttons: an answer names the question it
    answers, so a second tap answers nothing.

    The detail is the pilot's doubt in its own words, and a confirm question quotes the pilot's
    arguments, so both are drawn as plain text: as Markdown a strike-through or a hidden formula
    could hide part of them or dress them up above the Yes. `printable` writes out a bidi
    override and every other character that could act on the text around it."""
    from roboglot.ui import printable

    for asked in view.get("asks") or ():
        with st.container(border=True, key=f"roboglot-ask-{job.id}-{asked['id']}"):
            if asked.get("detail"):
                st.text(printable(str(asked["detail"])))
            st.text(printable(str(asked["question"])))
            yes, no = st.columns(2)
            if yes.button(
                "Yes", key=f"yes-{job.id}-{asked['id']}", type="primary", width="stretch"
            ):
                job.answer(asked["id"], True)
                st.rerun()
            if no.button("No", key=f"no-{job.id}-{asked['id']}", width="stretch"):
                job.answer(asked["id"], False)
                st.rerun()


def others(kind: str, shown: Any) -> None:
    """The status line and the question of every other `kind` going, each named. A tab that did
    not start a run (a refresh, a phone whose session lapsed, a second device) draws the newest
    one in full, and an older one's question must be on a screen too, or it is taken back
    unanswered after five minutes. Looked for again as often as the floating Stop looks for a
    run, so one started from elsewhere is drawn as soon as it goes."""

    @st.fragment(run_every=LOOK_EVERY_S)
    def watch() -> None:
        for job in jobs_mod.table().running():
            if job.kind != kind or job is shown:
                continue
            view = job.snapshot()
            with st.container(border=True):
                st.caption(f"{kind} `{job.id}`" + (f" on `{job.robot}`" if job.robot else ""))
                status(view)
                questions(job, view)

    watch()


class _Lines:
    """One job's records as lines, for one view of it and for every tab: the terminal's own
    renderer, the lines it has made, and the next record to read."""

    def __init__(self) -> None:
        from roboglot.log import LineLog

        self.made: list[str] = []
        self.next = 0
        self.renderer = LineLog(lambda text, _style: self.made.append(text), prompt=False)
        self.lock = threading.Lock()


_RENDERED: dict[tuple[str, int | None], _Lines] = {}
"""By job and view. One for every tab, since a job keeps only its newest records
(`jobs.EVENTS_KEPT`) and a tab opened later draws the older steps from here."""
_RENDERED_LOCK = threading.Lock()


def lines(job: Any, *, goal: int | None = None) -> list[str]:
    """The job's records as a terminal narrates them (`log.LineLog`), each fed once, whichever
    tab's drawing gets to it first. A burst of intents is folded into one line as at a terminal,
    and flushed when the job has ended. The system prompt is left out, as `--no-log-prompt`
    leaves it out at a terminal: it would push the steps out of view, and it is in the run's
    transcript and in its terminal below. A job the table has let go of (`jobs.ENDED_KEPT`) has
    its lines let go of too."""
    from roboglot.log import LogEvent

    with _RENDERED_LOCK:
        for gone in [key for key in _RENDERED if not jobs_mod.kept(key[0])]:
            del _RENDERED[gone]
        held = _RENDERED.setdefault((str(job.id), goal), _Lines())
    found = job.since(held.next)
    with held.lock:
        for line in found:
            if line["i"] < held.next:
                continue  # another tab, drawing at the same moment, has fed it
            held.next = line["i"] + 1
            if line.get("ev") != "event" or (goal is not None and line.get("goal") != goal):
                continue
            event = LogEvent(
                kind=str(line.get("kind")), t=float(line.get("t") or 0), data=line.get("data") or {}
            )
            held.renderer(event)
        if not job.running:
            held.renderer.flush()
    return held.made


def narration(job: Any, *, goal: int | None = None, tail: int = 300) -> None:
    """The run's steps, beside its question: an LLM's, a robot's and a server's words among
    them, written out as the terminal writes them (`ui.printable_lines`), so a bidi override
    cannot reorder what is shown next to the Yes."""
    from roboglot.ui import printable_lines

    text = "\n".join(printable_lines(line) for line in lines(job, goal=goal)[-tail:])
    if text:
        st.code(text, language=None, wrap_lines=True)


def outcome(view: dict[str, Any]) -> None:
    """How the run ended, in its box, and the reason under it: the reason is the pilot's, a
    robot's or a server's words as often as Roboglot's, so it is plain text, never the box's
    Markdown. So are the notices, which can quote what a robot or the page sent."""
    from roboglot.ui import printable, printable_lines

    end = view.get("end")
    if end:
        word = printable(str(end.get("outcome")))
        reason = printable_lines(f"{end.get('reason') or ''}")
        if end.get("outcome") == "success":
            st.success(word)
        elif end.get("outcome") in ("refused", "error"):
            st.error(word)
        else:
            st.warning(word)
        if reason:
            st.text(reason)
        if end.get("hint"):
            st.text(printable_lines(str(end["hint"])))
    for notice in view.get("notices") or ():
        st.text(printable_lines(str(notice)))


def terminal(view: dict[str, Any]) -> None:
    from roboglot.ui import printable_lines

    said = view.get("stderr") or []
    if said:
        with st.expander("What a terminal would show"):
            st.code("\n".join(printable_lines(str(line)) for line in said), language=None)


# ── what a screen waits on, off its script thread ──

WATCH_EVERY_S = 0.5
"""How often a fragment looks again at what it waits on, as the Goal and Chat screens look at a
run."""


def until(ended: Callable[[], bool], doing: str) -> bool:
    """Whether there is still something to wait on: False once `ended()`.

    Streamlit runs a tab's script, its fragments and its buttons' callbacks on one thread, and
    acts on a press only between two of the script's own calls, so nothing a screen waits on
    may hold that thread: the floating Stop over it would wait too. Meanwhile `doing` is said by
    a fragment of its own, which looks again every `WATCH_EVERY_S`, and the screen is drawn again
    once it has ended."""
    if ended():
        return False

    @st.fragment(run_every=WATCH_EVERY_S)
    def wait() -> None:
        if ended():
            st.session_state["_page_asked"] = True
            st.rerun()
        st.caption(doing)

    wait()
    return True


def pressed(
    key: str,
    start: Sequence[str] | None,
    doing: str,
    show: Callable[[Any], None],
    **kw: Any,
) -> None:
    """A command a press starts, `roboglot <start>` (None where nothing was pressed), run off this
    tab's script thread (`jobs.Command`), and `show(command)` once it has ended, in place. Its
    answer stays until the person next does anything, as one the press drew did (`sync`)."""
    if start is not None:
        st.session_state[key] = {"command": jobs_mod.Command(start, **kw), "shown": False}
    held = st.session_state.get(key)
    if held is None:
        return
    command = held["command"]
    if until(command.done.is_set, doing):
        return
    if held["shown"] and not st.session_state.get("_page_drew"):
        del st.session_state[key]  # drawn already, and the person has moved on since
        return
    held["shown"] = True
    show(command)


def reread(key: str, argv: Sequence[str], doing: str, as_of: Any, **kw: Any) -> Any:
    """What `roboglot <argv>` says, asked off this tab's script thread: the newest asking that has
    ended, or None before the first has. Asked again when the screen is opened, when `as_of`, what
    the answer may have changed with, is not what it was as the last was asked, and when the
    person does anything after one that failed, never merely because the screen is drawn."""
    held = st.session_state.get(key)
    draw = st.session_state.get("_draws", 0)
    if held is None or held["command"].argv != list(argv):
        held = {"command": jobs_mod.Command(argv, **kw), "last": None, "as_of": as_of}
    elif held["command"].done.is_set() and (
        held["as_of"] != as_of
        or held["draw"] != draw - 1  # another screen has been drawn since
        or not (held["command"].ok or st.session_state.get("_page_drew"))
    ):
        last = held["command"]
        held = {"command": jobs_mod.Command(argv, **kw), "last": last, "as_of": as_of}
    held["draw"] = draw
    st.session_state[key] = held
    if until(held["command"].done.is_set, doing):
        return held["last"]
    return held["command"]


def told(done: str) -> Callable[[Any], None]:
    """A box that says whether a command a press started went well, `done` where it did, and
    under it what it printed: a note's, a robot's or a file's words as often as Roboglot's, so
    plain text, never the box's Markdown (`outcome`)."""

    def show(command: Any) -> None:
        (st.success if command.ok else st.error)(done if command.ok else "It was refused or failed")
        said(command)

    return show


def said(command: Any) -> None:
    """What a command printed, or what stopped it, as plain text."""
    from roboglot.ui import printable_lines

    if command.said:
        st.text(printable_lines(command.said))


LABEL_MARKS = re.compile(r"[\\`*_~\[\]<>!$:&]")
"""What can begin Markdown in a button's label: emphasis, code, a link, an image, HTML, a formula
and Streamlit's own `:red[...]` and `:material/...:`."""


def in_label(name: str) -> str:
    """`name`, from outside Roboglot, as a button's label shows it: a label is always Markdown, so
    every mark in it is escaped, and the label reads as the name's own characters."""
    from roboglot.ui import printable

    return LABEL_MARKS.sub(r"\\\g<0>", printable(name))


# ── the way here from a phone ──


def phone() -> None:
    """The address `roboglot ui` printed, with its token, and its QR code, so a session begun at a
    desk can be picked up on a phone. On loopback no phone can reach the page, and it says how."""
    from roboglot.webui import launch

    config = launch.CONFIG
    if config is None:
        return
    with st.expander("Open on your phone"):
        if launch.is_loopback(config.bind) or not config.token or not config.urls:
            st.caption(
                "This page listens on this computer alone. To reach it from a phone on the same "
                "Wi-Fi, start it with roboglot ui --bind 0.0.0.0."
            )
            return
        st.image(launch.qr_image(config.urls[0]), width=220)
        st.code(config.urls[0], language=None, wrap_lines=True)
        st.caption("Anyone who has this address can drive your robots.")


# ── the Stop button ──


def floating_stop() -> None:
    """Stop, over every screen and at every width, whenever a run or a chat is going: on a phone
    the sidebar folds away, and the button must not go with it.

    Drawn by a fragment of its own, again every second, so a tab left idle on another screen
    shows it the moment a run starts from somewhere else, and a press acts in its callback, before
    anything else is drawn again. In a run the first Stop is the kill switch's first press and
    Quit at once its second; in a chat every Stop brakes, and the session goes on."""

    @st.fragment(run_every=LOOK_EVERY_S)
    def stop_button() -> None:
        moving = [job for job in jobs_mod.table().running() if job.kind in ("goal", "chat")]
        if not moving:
            return
        stopping = [job for job in moving if job.kind == "goal" and job.stop_sent]
        with st.container(key=STOP_KEY):
            if len(stopping) < len(moving):  # a run not yet stopped, or a chat to brake
                st.button(
                    "Stop",
                    type="primary",
                    width="stretch",
                    icon=":material/stop_circle:",
                    key="roboglot-stop-press",
                    on_click=_stop_everything,
                )
            if stopping:
                st.caption("Stopping: the robot is being stopped and folded")
                st.button(
                    "Quit at once",
                    width="stretch",
                    key="roboglot-quit-press",
                    help="Ends the run without waiting for its fold, as a second Ctrl-C does.",
                    on_click=_quit_at_once,
                )
            st.caption("Not an emergency stop")

    stop_button()


def _stop_everything() -> None:
    """Every run's Stop and every chat's brake, on every robot the page drives."""
    for job in jobs_mod.table().running():
        if job.kind in ("goal", "chat"):
            job.stop()


def _quit_at_once() -> None:
    for job in jobs_mod.table().running():
        if job.kind == "goal" and job.stop_sent:
            job.stop(now=True)
