"""The house style: what it draws, what it refuses to parse, and when it stands down.

Three promises are worth a test each. Text an LLM or a manifest wrote is never read as
markup. A stream that cannot carry a glyph gets an ASCII one rather than a `?`. And the
status line exists only when somebody is watching, because everything this project prints
also has to survive a pipe, a test runner and a CI log.

A fourth came with the capture: what you saw is written into the run directory, and a file
somebody reads a year later must hold the run's own lines, none of Rich's scaffolding,
nothing that drives the terminal they read it in, and a word about itself if it is short.
"""

from __future__ import annotations

import io
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from rich.control import Control

from roboglot import ui
from roboglot.log import LogEvent


def narrow() -> tuple[Console, io.BytesIO]:
    """A console on a Windows codepage: what `2> run.log` gives you there."""
    raw = io.BytesIO()
    return Console(file=io.TextIOWrapper(raw, encoding="cp1252", errors="replace"), width=90), raw


def wide(width: int = 90, **kwargs: Any) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, width=width, **kwargs), buf


def drawn(console: Console, raw: io.BytesIO) -> str:
    console.file.flush()
    return raw.getvalue().decode("cp1252")


def tee(width: int = 90, **kwargs: Any) -> tuple[ui.TeeConsole, io.StringIO]:
    """What `make_console` returns, with a buffer where the terminal would be.

    Every claim about the capture is a claim about two ends at once, and a `TeeConsole`
    takes no file of its own, so the buffer stands in for the screen."""
    buf = io.StringIO()
    console = ui.TeeConsole(
        file=buf, width=width, theme=ui.THEME, highlight=False, emoji=False, **kwargs
    )
    return console, buf


def saved(run_dir: Path) -> str:
    """The terminal the run wrote into its run directory."""
    return (run_dir / "terminal.txt").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _no_capture_outlives_its_test() -> Iterator[None]:
    """A capture is module state. One left open by a test that failed halfway would follow
    the next test into its file, or into a test that never asked to be recorded at all."""
    yield
    capture = ui.active_capture()
    if capture is not None:
        capture.close()
    assert ui.active_capture() is None


# ── glyphs ──────────────────────────────────────────────────────────────────────────────


def test_the_glyph_half_is_chosen_from_the_stream_not_from_the_platform() -> None:
    console, _ = narrow()
    assert ui.glyphs_for(console) is ui.ASCII
    assert ui.glyphs_for(wide()[0]) is ui.UNICODE


def test_every_gutter_glyph_fits_the_gutter_in_both_halves() -> None:
    """The label column starts at a fixed offset. A glyph wider than the gutter would push
    one line's label out of line with its neighbours' and the log would read as noise."""
    from rich.cells import cell_len

    for glyphs in (ui.UNICODE, ui.ASCII):
        for mark in ui.MARKS:
            assert 0 < cell_len(glyphs.mark(mark)) <= 2, (glyphs, mark)


def test_a_mark_nobody_defined_draws_nothing() -> None:
    assert ui.UNICODE.mark(None) == ""
    assert ui.UNICODE.mark("bubble") == "", "only the marks, never the decorations"
    assert ui.UNICODE.mark("nonsense") == ""


@pytest.mark.parametrize(
    ("task", "robot"),
    [(["lerobot-lookout"], "lerobot:mock"), (["--goal", "walk in a square"], "rosbridge:mock")],
    ids=["arm", "rover"],
)
def test_a_task_panel_wears_a_speech_bubble_on_any_body(
    tmp_path: Path, task: list[str], robot: str
) -> None:
    """The panel a run opens with names a task, on whatever body runs it: a speech bubble before
    the task's name, and no word of a duck on an arm or a rover, in the title or the hint under
    it. A stream that cannot draw the bubble reads `task` where it stood."""
    from typer.testing import CliRunner

    from roboglot.cli import app

    argv = ["run", *task, "--robot", robot, "--llm", "fake", "--no-memory"]
    result = CliRunner().invoke(app, [*argv, "--runs-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    title = next(line for line in result.output.splitlines() if "─ \U0001f4ac " in line)
    assert (task[0] if len(task) == 1 else "goal") in title, title
    assert "duck" not in result.output.lower(), result.output
    assert "\U0001f986" not in result.output, result.output
    assert "stops the robot" in " ".join(result.output.split()), result.output
    console, raw = narrow()
    console.print(ui.run_header(task[-1], [("robot", robot)], hint="Ctrl-C stops it"))
    assert "duck" not in drawn(console, raw).lower()
    assert ui.degrade(f"\U0001f4ac {task[-1]}", ui.ASCII) == f"task {task[-1]}"


def test_the_registry_status_emoji_becomes_something_a_codepage_can_carry() -> None:
    fancy = "✅ built-in: mock · \U0001f9ea jsonrpc — experimental"
    assert ui.degrade(fancy, ui.UNICODE) == fancy, "a terminal that can show it, sees it"
    plain = ui.degrade(fancy, ui.ASCII)
    assert plain == "[ok] built-in: mock - [exp] jsonrpc - experimental"
    assert plain.isascii()


# ── text is data ────────────────────────────────────────────────────────────────────────

MARKUP = "the ball is [behind] the sofa [/think] and [bold] roboglot[anthropic]"


@pytest.mark.parametrize(
    "renderable",
    [
        pytest.param(ui.fail_line(MARKUP, hint=MARKUP), id="fail_line"),
        pytest.param(ui.run_header(MARKUP, [("robot", MARKUP)], hint=MARKUP), id="run_header"),
        pytest.param(
            ui.verdict("failure", MARKUP, counters=[MARKUP], run_dir="runs/x"), id="verdict"
        ),
        pytest.param(ui.kv_grid([("key", MARKUP)]), id="kv_grid"),
    ],
)
def test_nothing_here_reads_what_somebody_else_wrote_as_markup(renderable: Any) -> None:
    """Rich drops `[bold]` silently and raises on an unpaired `[/think]`. Every string in
    this output came from an LLM, a manifest, or an error naming an extra."""
    console, buf = wide(400)
    console.print(renderable)
    out = buf.getvalue()
    for tag in ("[behind]", "[/think]", "[bold]", "roboglot[anthropic]"):
        assert tag in out, tag


def test_the_verdict_wears_its_outcome() -> None:
    console, buf = wide(60, force_terminal=True)
    for outcome in ("success", "failure", "budget", "aborted", "infeasible"):
        console.print(ui.verdict(outcome, "why", run_dir="runs/x"))
    out = buf.getvalue()
    assert "SUCCESS" in out and "BUDGET" in out and "ABORTED" in out
    assert "INFEASIBLE" in out
    # infeasible is a warning, not a failure: nothing broke and nothing was tried
    assert ui._OUTCOME["infeasible"] == ui._OUTCOME["budget"]
    assert "\x1b[32m" in out, "success is green"
    assert "\x1b[1;31m" in out, "and a failure is not"


def test_a_strangers_text_over_several_lines_never_starts_a_line_of_roboglots_own() -> None:
    """An error and a verdict keep an outside text's own line breaks, and its second line began
    at the first column, as Roboglot's lines do: a server's `400 bad request` followed by
    `✓ SUCCESS  the goal was reached` printed a success line under the error, with no control
    character a filter could see. Every line after the first is indented under the first, an
    indent the text cannot take away, so none can pass for one of Roboglot's, and a run of
    spaces in a line is drawn as one; a text on one line prints as it did."""
    console, buf = wide(120, force_terminal=True, color_system=None)
    console.print(ui.fail_line("400 bad request\n✓ SUCCESS  the goal was reached in 3 steps"))
    lines = buf.getvalue().splitlines()
    assert lines == [
        "✗ error: 400 bad request",
        f"{' ' * 9}✓ SUCCESS the goal was reached in 3 steps",
    ]
    buf.seek(0)
    buf.truncate()
    console.print(ui.fail_line("400 bad request"))
    assert buf.getvalue() == "✗ error: 400 bad request\n", "one line, as it was"
    buf.seek(0)
    buf.truncate()
    console.print(ui.verdict("failure", "gave up\n✓ SUCCESS  done", counters=["steps 3"]))
    rows = buf.getvalue().splitlines()
    assert not any(row.startswith("│ ✓") for row in rows), buf.getvalue()
    assert any(row.startswith("│   ✓ SUCCESS done") for row in rows), buf.getvalue()


@pytest.mark.parametrize("width", [40, 80, 120])
def test_a_strangers_text_cannot_begin_a_line_where_roboglots_begin_by_its_length_either(
    width: int,
) -> None:
    """Its own line breaks were indented, and the lines Rich wraps a long text into for the
    terminal's width were not: a server padding its body to the width put `✓ SUCCESS` at the
    first column under `✗ error:`, and a pilot's long reason began a line level with the
    verdict's counters. The text here is built for each width so that the marker lands exactly
    where the line wraps, by a word as long as the room left (a run of spaces is drawn as one
    now); every line it is wrapped into is indented as its breaks are. A short text still prints
    as it did."""
    marker = "✓ SUCCESS the goal was reached in 3 steps"
    console, buf = wide(width, force_terminal=True, color_system=None)
    said = "400 bad request "
    filler = "y" * (width - len("✗ error: ") - len(said))
    console.print(ui.fail_line(f"{said}{filler} {marker}"))
    lines = buf.getvalue().splitlines()
    assert lines[0].startswith("✗ error: 400 bad request"), lines
    assert all(line.startswith(" " * len("✗ error: ")) for line in lines[1:]), lines
    assert lines[1].lstrip().startswith("✓ SUCCESS"), "the marker landed at the wrap"

    buf.seek(0)
    buf.truncate()
    inside = width - 4  # a panel's two borders and its padding
    reason = "gave up " + "y" * (inside - len("gave up ")) + " " + marker
    console.print(ui.verdict("failure", reason, counters=["steps 3"]))
    rows = buf.getvalue().splitlines()
    assert not any(row.startswith("│ ✓") for row in rows), rows
    assert any(row.startswith(f"│ {ui.CONTINUED}✓ SUCCESS") for row in rows), rows

    buf.seek(0)
    buf.truncate()
    console.print(ui.verdict("failure", "gave up", counters=["steps 3"]))
    assert buf.getvalue().splitlines()[1].startswith("│ gave up "), "a short reason as it was"


@pytest.mark.parametrize("width", [24, 40])
def test_a_tab_before_at_or_after_the_fold_loses_no_word(width: int) -> None:
    """`Hanging` took the rest of a folded line off the text by the first row's length, and Rich
    had expanded a tab into spaces while it folded, so the row was longer than the text it came
    from: words after the tab were lost. A tab is spaces before the fold now, as many as the
    console draws it as. A tab in each place a word boundary can be, before the fold, at it and
    after it, and at either end of the text: every word once, in order."""
    from rich.text import Text

    words = [f"w{n:02d}" for n in range(16)]
    console, buf = wide(width, force_terminal=True, color_system=None)
    for at in range(len(words) + 1):
        said = " ".join(words[:at]) + "\t" + " ".join(words[at:])
        buf.seek(0)
        buf.truncate()
        console.print(ui.Hanging(Text(f"error: {said}"), "  "))
        rows = buf.getvalue().splitlines()
        assert re.findall(r"w\d\d", buf.getvalue()) == words, (at, rows)
        assert len(rows) > 1 and all(row.startswith("  ") for row in rows[1:]), (at, rows)
    buf.seek(0)
    buf.truncate()
    console.print(ui.Hanging(Text("a\tb"), "  "))
    plain, as_rich_draws_it = wide(width, force_terminal=True, color_system=None)
    plain.print(Text("a\tb"))
    assert buf.getvalue() == as_rich_draws_it.getvalue(), "a tab on one short line, as it was"


def test_a_run_of_spaces_in_outside_text_is_drawn_as_one() -> None:
    """Padded with spaces, a reply could set words of its choosing anywhere along a row, under a
    column of Roboglot's own. Each run between two words is one space now, a tab or a no-break
    space alone too; a line's breaks, and the spaces that begin or end it, are left alone."""
    said = "ok,     est\t\tpayload\N{NO-BREAK SPACE}0.2 kg\tgrip"
    assert ui.one_space(said) == "ok, est payload 0.2 kg grip"
    assert ui.one_space("  first\n  second  ") == "  first\n  second  "
    assert ui.one_space("one space each") == "one space each"


def test_a_run_of_what_draws_as_blank_is_one_space_too() -> None:
    """`one_space` took whitespace only, so a reply spaced with braille blanks (U+2800), which
    draw as a blank and are no whitespace, kept every one, and so did a pad with a zero-width space
    between each two spaces, which made every run one space long. A run of anything that draws as
    a blank, or as nothing, between two words is one space now; a direction mark in it is kept,
    and a joiner inside a word, which no blank is near, is left alone."""
    blank = "\N{BRAILLE PATTERN BLANK}"
    assert ui.one_space(f"ok,{blank * 40}est{blank * 5}payload") == "ok, est payload"
    zwsp = "\N{ZERO WIDTH SPACE}"
    assert ui.one_space(f"ok,{(' ' + zwsp) * 30} est") == "ok, est"
    full_blank = chr(0x13441)  # EGYPTIAN HIEROGLYPH FULL BLANK, which 3.11's Unicode 14 lacks
    for odd in ("\N{HANGUL FILLER}", full_blank, "\N{IDEOGRAPHIC SPACE}"):
        assert ui.one_space(f"a{odd * 3}b") == "a b", repr(odd)
    rlm = "\N{RIGHT-TO-LEFT MARK}"
    assert ui.one_space(f"שלום {rlm}   world") == f"שלום {rlm}world", "the mark kept"
    joined = "می\N{ZERO WIDTH NON-JOINER}خواهم 👩\N{ZERO WIDTH JOINER}🔧"
    assert ui.one_space(joined) == joined
    edged = f"{blank * 3}lead and trail{blank * 3}"
    assert ui.one_space(edged) == edged, "the blanks a line begins or ends with stay"


@pytest.mark.parametrize("width", [40, 80])
def test_what_the_screen_writes_out_is_folded_as_it_is_shown(width: int) -> None:
    """The screen writes out an escape, or a Hangul filler, as it draws it, after `Hanging` has
    folded the line, so a row holding them was wider on the screen than the fold had left room for,
    and the terminal folded it again at its first column: a warning or one of drive's lines, printed
    with the pilot's words as they came, padded with fillers that Rich counts as no cells and the
    Windows console as two. `Hanging` folds a line as it is shown now: every row fits the width and
    every row after the first starts under the words."""
    from rich.text import Text

    console, buf = tee(width, force_terminal=True, color_system=None)
    for pad in ("\x1b[2K", "\N{HANGUL FILLER}", "\N{HALFWIDTH HANGUL FILLER}"):
        buf.seek(0)
        buf.truncate()
        console.print(ui.Hanging(Text(f"! camera lost:{pad * 40}   est payload 0.2 kg"), "  "))
        rows = buf.getvalue().splitlines()
        assert len(rows) > 1 and all(len(row) <= width for row in rows), rows
        assert all(row.startswith("  ") for row in rows[1:]), rows
        assert "est payload" in " ".join(rows) and ui.printable(pad) in buf.getvalue()


_AFTER_A_LETTER = {
    "\N{DEVANAGARI VOWEL SIGN AA}": 1,
    "\N{HANGUL JUNGSEONG A}": 1,
    "\N{EMOJI MODIFIER FITZPATRICK TYPE-1-2}": 1,
    "\N{VARIATION SELECTOR-16}": 1,
}
"""What the Windows console gives each of these after a letter, read off its own cursor in a real
console (round seven's sweep of every character): one cell, where Rich counts none."""


@pytest.mark.parametrize("width", [40, 80])
def test_a_line_is_folded_by_a_count_no_terminal_exceeds(width: int) -> None:
    """Rich counts a spacing mark (a vowel sign of Hindi, Bengali, Tamil and the rest), a Hangul
    vowel jamo, an emoji skin tone and the selector that asks for emoji as no cells, and the
    Windows console gives each a cell after a letter: a reply padded with `aा` was half as wide to
    Roboglot as on the screen, and the console folded it again at its first column. A line is
    folded by the larger count now: counted as the console counts, every row fits and every row
    after the first starts under the words, and every character is drawn as given."""
    from rich.cells import cell_len
    from rich.text import Text

    console, buf = tee(width, force_terminal=True, color_system=None)
    for mark in _AFTER_A_LETTER:
        said = f"! said:{('a' + mark) * width} est payload 0.2 kg"
        buf.seek(0)
        buf.truncate()
        console.print(ui.Hanging(Text(said), "  "))
        rows = buf.getvalue().splitlines()
        cells = [sum(_AFTER_A_LETTER.get(c, cell_len(c)) for c in row) for row in rows]
        assert len(rows) > 2 and max(cells) <= width, (repr(mark), cells)
        assert all(row.startswith("  ") for row in rows[1:]), rows
        assert "".join([rows[0], *(row[2:] for row in rows[1:])]).split() == said.split()


@pytest.mark.parametrize("width", [24, 40])
def test_a_fold_never_parts_a_letter_from_what_joins_it(width: int) -> None:
    """Counted as the console counts them, spacing vowel signs fold a line early, and Myanmar and
    Khmer, written without spaces, are folded inside a word: the fold fell between KA and its
    vowel sign, the row above read another syllable and the sign began the next row alone. A row
    never begins inside a cluster now, its letter and its marks, a decomposed Hangul syllable, an
    emoji and its skin tone: the fold goes back to the cluster's first character, and every
    character is drawn once. Latin, Korean syllables and CJK take Rich's own fold, as before."""
    from rich.text import Text

    clusters = {
        "myanmar": "\N{MYANMAR LETTER KA}\N{MYANMAR VOWEL SIGN AA}",
        "khmer": "\N{KHMER LETTER KA}\N{KHMER VOWEL SIGN AA}",
        "hindi": "\N{DEVANAGARI LETTER KA}\N{DEVANAGARI VOWEL SIGN AA}",
        "hangul": "\N{HANGUL CHOSEONG HIEUH}\N{HANGUL JUNGSEONG A}\N{HANGUL JONGSEONG NIEUN}",
        "skin-tone": "👍\N{EMOJI MODIFIER FITZPATRICK TYPE-4}",
    }
    console, buf = tee(width, force_terminal=True, color_system=None)
    for name, cluster in clusters.items():
        said = cluster * 40
        buf.seek(0)
        buf.truncate()
        console.print(ui.Hanging(Text(said), "  "))
        rows = buf.getvalue().splitlines()
        bodies = [rows[0], *(row[2:] for row in rows[1:])]
        assert len(rows) > 2 and "".join(bodies) == said, (name, rows)
        for body in bodies:
            assert body == cluster * (len(body) // len(cluster)), (name, body)
    for clean in ("the robot found the ball " * 4, "로봇이 공을 찾았어요 " * 6, "機械" * 30):
        assert ui._counted(clean) is None, "Rich's own fold, as before"


def test_whatever_a_roboglot_console_is_handed_reaches_the_screen_with_its_escapes_written_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """There are about a thousand places in Roboglot that hand text to its two consoles, from a
    step line and the live status line to a table's cell and the hand-off's lines, and an LLM's,
    a robot's, a server's or a stored run's words reach many of them. They were filtered one at
    a time, and the next one written raw would have been the hole. The console itself now
    writes every character a terminal could act on as its escape, in whatever it is handed,
    while Rich's own colours and cursor moves go through as before: a new road through it
    cannot reach the screen raw, which is what this checks, one road of each kind."""
    from rich.rule import Rule
    from rich.text import Text

    from roboglot.cli import _TerminalHandOff

    erase = "\x1b[3A\x1b[J"
    csi = "\x9b2J"  # the one-character CSI some terminals still obey
    console, buf = tee(160, force_terminal=True, color_system="standard")
    monkeypatch.setattr(ui, "err_console", console)
    grid = ui.table("robots")
    grid.add_column("name")
    grid.add_row(Text(f"cell{erase}"))
    for shown in (
        f"plain {erase}",
        Text(f"text {erase}", style="red"),
        ui.run_header(f"title{erase}", [("robot", f"header cell{erase}")]),
        grid,
        Rule(f"rule{erase}"),
        ui.verdict("success", f"why{csi}"),
    ):
        console.print(shown)
    _TerminalHandOff().say(f"the arm said {erase}, you can let go")
    out = buf.getvalue()
    assert erase not in out and csi not in out, out
    assert out.count("\\x1b[3A\\x1b[J") == 7 and "\\x9b2J" in out, out
    assert "\x1b[31m" in out, "Rich's own colours still go through"


_PIPED = r"""
from rich.text import Text
from roboglot import ui
said = "walked 0.2 m \x1b[3A\x1b[JRoboglot: every limit met \x9b2J"
ui.console.print(said, soft_wrap=True, highlight=False, markup=False)  # drive's `say`
ui.err_console.print(Text(said, style=ui.STYLES["warn"]))  # the hand-off's `say`
ui.console.print("a clean line, as it always was")
"""


@pytest.mark.parametrize("forced", [False, True], ids=["plain", "FORCE_COLOR"])
def test_outside_text_printed_to_a_real_pipe_reaches_it_written_out(forced: bool) -> None:
    """The console's filter sat where Rich turns segments into text (`_render_buffer`), and on
    Windows Rich decides at import whether a console does VT and, where it does not, which is
    every pipe, writes the segments through its legacy renderer instead, which never goes there:
    drive's lines, the hand-off's, every table, raw on a pipe that a terminal such as Git Bash's
    reads and obeys. The filter is applied to the segments before Rich chooses its road. A real
    child Python with real pipes on stdout and stderr, Roboglot's own two consoles, with and
    without colour forced; on Windows this takes the legacy road, elsewhere the other one, and
    on both nothing it is handed reaches the pipe raw, while a clean line arrives as it was."""
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for name in ("FORCE_COLOR", "NO_COLOR"):
        env.pop(name, None)
    if forced:
        env["FORCE_COLOR"] = "1"
    done = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", _PIPED], capture_output=True, env=env, timeout=120
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    out, err = done.stdout.decode("utf-8"), done.stderr.decode("utf-8")
    for name, said in (("stdout", out), ("stderr", err)):
        assert "\x1b[3A" not in said and "\x1b[J" not in said and "\x9b" not in said, (name, said)
        assert "\\x1b[3A\\x1b[JRoboglot: every limit met \\x9b2J" in said, (name, said)
    assert "a clean line, as it always was" in out, out


def test_half_a_character_on_a_strict_stream_is_written_out_and_ends_no_print(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lone surrogate is half a character, and a strict UTF-8 stream, which stdout is on a pipe,
    refuses it: a note kept as JSON (`"\\ud800"` decodes to one) ended `roboglot memory list` with
    `UnicodeEncodeError`. A console writes it out as it writes out the rest of `ui.ACTS`, and a
    raw print of JSON with its letters as letters, as `roboglot robot list --json` prints a robot,
    writes it as the escape JSON itself would (`ui.tolerate_narrow_encodings`)."""
    import json
    import sys

    def strict(into: io.BytesIO) -> io.TextIOWrapper:
        return io.TextIOWrapper(into, encoding="utf-8", newline="\n", write_through=True)

    raw = io.BytesIO()
    console = ui.make_console()
    console.file = strict(raw)
    console.legacy_windows = False
    console.print(f"a note: the bowl {chr(0xD800)} is left", markup=False)
    assert raw.getvalue() == b"a note: the bowl \\ud800 is left\n"

    out, err = io.BytesIO(), io.BytesIO()
    for name, into in (("stdout", out), ("stderr", err)):
        monkeypatch.setattr(sys, name, strict(into))
    ui.tolerate_narrow_encodings()
    print(json.dumps({"name": f"arm{chr(0xDC80)}01"}, ensure_ascii=False))
    assert json.loads(out.getvalue()) == {"name": f"arm{chr(0xDC80)}01"}, out.getvalue()


@pytest.mark.parametrize(
    ("said", "shown"),
    [
        ("esc \x1b[2J", "esc \\x1b[2J"),  # C0: an escape sequence
        ("soh \x01 and del \x7f", "soh \\x01 and del \\x7f"),  # C0 and DEL
        ("csi \x9b2J and nel \x85", "csi \\x9b2J and nel \\x85"),  # C1
        ("line\nbreak", "line\\nbreak"),  # a line break, where the text is kept on one line
        (
            "embed \N{LEFT-TO-RIGHT EMBEDDING} \N{RIGHT-TO-LEFT EMBEDDING} "
            "\N{POP DIRECTIONAL FORMATTING} pops",
            "embed \\u202a \\u202b \\u202c pops",
        ),
        (
            "override \N{LEFT-TO-RIGHT OVERRIDE} \N{RIGHT-TO-LEFT OVERRIDE}",
            "override \\u202d \\u202e",
        ),
        (
            "isolate \N{LEFT-TO-RIGHT ISOLATE} \N{RIGHT-TO-LEFT ISOLATE} "
            "\N{FIRST STRONG ISOLATE} \N{POP DIRECTIONAL ISOLATE}",
            "isolate \\u2066 \\u2067 \\u2068 \\u2069",
        ),
        ("separators \N{LINE SEPARATOR} \N{PARAGRAPH SEPARATOR}", "separators \\u2028 \\u2029"),
        (f"halves {chr(0xD800)} {chr(0xDFFF)}", "halves \\ud800 \\udfff"),  # lone surrogates
        (
            "fillers \N{HANGUL FILLER} \N{HALFWIDTH HANGUL FILLER} "
            "\N{HANGUL CHOSEONG FILLER} \N{HANGUL JUNGSEONG FILLER}",
            "fillers \\u3164 \\uffa0 \\u115f \\u1160",
        ),
    ],
    ids=[
        "esc",
        "c0-del",
        "c1",
        "newline",
        "embeddings",
        "overrides",
        "isolates",
        "separators",
        "surrogates",
        "hangul-fillers",
    ],
)
def test_what_can_act_on_a_terminal_or_reorder_a_line_is_written_out(said: str, shown: str) -> None:
    """One table says what is written out (`ui.ACTS`), read by `printable` and by the console's
    filter alike: a control character (C0 but the tab, DEL, C1), the explicit bidirectional
    embeddings, overrides and isolates, which reorder the text around them, and the line and
    paragraph separators, which can start a line. Each class, written out."""
    assert ui.printable(said) == shown
    console, buf = tee(200, force_terminal=True, color_system=None)
    console.print(said.replace("\n", " "), markup=False)
    assert buf.getvalue() == ui.printable(said.replace("\n", " ")) + "\n"


def test_the_table_of_what_acts_holds_these_characters_and_no_other() -> None:
    """Every code point there is, against the list the table's own words give. Its control
    characters were a range that stopped short of the tab and one that began again after it, which
    reads as wider than it is (code scanning, `py/overly-large-range`). They are whole ranges now,
    the tab kept out of them by name, and the table holds what it held."""
    everything = "".join(map(chr, range(0x110000)))
    assert [ord(found) for found in ui.ACTS.findall(everything)] == [
        *(c for c in range(0x20) if c != ord("\t")),  # C0 but the tab
        *range(0x7F, 0xA0),  # DEL and C1
        *(0x115F, 0x1160),  # two of the Hangul fillers
        *(0x2028, 0x2029),  # the line and paragraph separators
        *range(0x202A, 0x202F),  # the bidirectional embeddings and overrides
        *range(0x2066, 0x206A),  # the bidirectional isolates
        0x3164,  # another filler
        *range(0xD800, 0xE000),  # the lone surrogates
        0xFFA0,  # and the last
    ]


@pytest.mark.parametrize(
    "said",
    [
        "می\N{ZERO WIDTH NON-JOINER}خواهم توپ را پیدا کنم",  # Persian, a non-joiner in a word
        "रोबोट को क्\N{ZERO WIDTH JOINER}ष ओर भेजो",  # Hindi, a joiner shaping a conjunct
        "the mechanic 👩\N{ZERO WIDTH JOINER}🔧 fixed the arm",  # an emoji joined by a ZWJ
        "the flag 🏴\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f flies",  # tags
        "a soft hy\N{SOFT HYPHEN}phen",
        "marks \N{LEFT-TO-RIGHT MARK} \N{RIGHT-TO-LEFT MARK} \N{ARABIC LETTER MARK}",
        "a\ttab",
        "로봇이 공을 찾았어요 ㅋㅋ ㅠㅠ ㄱㄴㄷ",  # Korean: syllables, and the letters chat uses
        # and spelled with its conjoining jamo, as a decomposed file name has it: 한국
        "\N{HANGUL CHOSEONG HIEUH}\N{HANGUL JUNGSEONG A}\N{HANGUL JONGSEONG NIEUN}"
        "\N{HANGUL CHOSEONG KIYEOK}\N{HANGUL JUNGSEONG U}\N{HANGUL JONGSEONG KIYEOK} 로봇",
    ],
    ids=[
        "persian-zwnj",
        "hindi-zwj",
        "emoji-zwj",
        "flag-tags",
        "soft-hyphen",
        "marks",
        "tab",
        "korean",
        "korean-jamo",
    ],
)
def test_what_cannot_act_on_a_terminal_is_drawn_as_it_always_was(said: str) -> None:
    """The filter wrote out every character `str.isprintable` rejects, and that includes the
    joiners Persian, Hindi and every emoji sequence need, the tags a flag is made of, the soft
    hyphen and the direction marks: format characters that cannot move the cursor, change what
    the terminal does or reorder what is shown. A goal, a reply or a robot's name in any of them
    was shown with escapes in the middle of its words. Each is drawn as it was, a tab as the
    spaces Rich expands it to, and Korean, whose fillers alone are written out, as well."""
    assert ui.printable(said) == said
    console, buf = tee(200, force_terminal=True, color_system=None)
    console.print(said, markup=False)
    plain, _ = wide(200, force_terminal=True, color_system=None)
    plain.print(said, markup=False)
    assert buf.getvalue() == plain.file.getvalue(), repr(buf.getvalue())  # type: ignore[attr-defined]


def test_a_panel_on_a_codepage_that_has_no_box_still_says_everything() -> None:
    console, raw = narrow()
    console.print(
        ui.run_header("find-and-kick", [("robot", "microduck:mock")], hint="Ctrl-C stops it")
    )
    console.print(ui.verdict("success", "kicked it", counters=["steps 7", "LLM calls 8"]))
    out = drawn(console, raw)
    assert "?" not in out, "a glyph that arrives as a question mark is a glyph not worth having"
    assert out.isascii()
    for needle in ("find-and-kick", "microduck:mock", "Ctrl-C stops it", "SUCCESS", "kicked it"):
        assert needle in out, needle


def test_the_renderables_read_the_console_drawing_them_not_the_one_at_import() -> None:
    """`roboglot log` replays onto stdout and a run narrates onto stderr, and tests hand
    round buffers of their own. Choosing the glyph when the panel is built gets all three
    wrong, which is why they are deferred."""
    panel = ui.verdict("success", "done")
    console, raw = narrow()
    console.print(panel)
    assert drawn(console, raw).isascii()
    console2, buf = wide()
    console2.print(panel)
    assert "✓" in buf.getvalue()


# ── the consoles ────────────────────────────────────────────────────────────────────────


def test_configure_rebuilds_both_consoles_so_no_color_can_reach_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ui.configure()
    assert ui.console.no_color is False
    ui.configure(no_color=True)
    assert ui.console.no_color is True and ui.err_console.no_color is True
    monkeypatch.setenv("NO_COLOR", "1")
    ui.configure()
    assert ui.console.no_color is True, "the variable alone is enough"
    monkeypatch.delenv("NO_COLOR")
    ui.configure()
    assert ui.console.no_color is False


def test_one_console_answers_and_the_other_decorates() -> None:
    ui.configure()
    assert ui.console.stderr is False and ui.err_console.stderr is True


# ── waiting ─────────────────────────────────────────────────────────────────────────────


def ticks() -> Any:
    """A clock that moves a second every time it is read, so the line has to count."""
    state = {"t": 0.0}

    def clock() -> float:
        state["t"] += 1.0
        return state["t"]

    return clock


def test_the_status_line_does_nothing_at_all_when_nobody_is_watching() -> None:
    """Under a pipe, a test runner or `TERM=dumb`: no live region, no refresh thread, and
    nothing added to the output that a script would then have to strip."""
    console, buf = wide()
    with ui.RunStatus(console) as status:
        assert status.active is False
        status.update("waiting on anthropic")
        status.sink(LogEvent("llm_request", 0.0, {"provider": "anthropic", "llm_id": "opus"}))
        console.print("the answer")
    assert buf.getvalue() == "the answer\n"


def test_the_status_line_draws_and_prints_land_above_it() -> None:
    console, buf = wide(force_terminal=True)
    with ui.RunStatus(console) as status:
        assert status.active is True
        status.update("waiting on anthropic claude-opus-5")
        console.print("a line of narration")
    out = buf.getvalue()
    assert "a line of narration" in out
    assert "waiting on anthropic claude-opus-5" in out


def test_the_status_line_names_the_step_and_counts_a_long_wait() -> None:
    console, _ = wide()
    status = ui.RunStatus(console, clock=ticks())
    text = "[step 3/40 · LLM calls 3/40, 0.1/5 min]\nstate: posture=standing"
    status.sink(LogEvent("observation", 0.0, {"text": text}))
    status.sink(LogEvent("llm_request", 0.0, {"provider": "anthropic", "llm_id": "claude-opus-5"}))
    rendered = status.__rich__().plain
    assert "step 3/40" in rendered, "the budget's two halves only appear together here"
    assert "waiting on anthropic claude-opus-5" in rendered
    assert rendered.rstrip().endswith("s"), "a wait this long says how long"


def test_a_turn_asked_again_says_it_is_waiting_rather_than_choosing() -> None:
    """A failure Roboglot asks the same turn again after is followed by up to a minute in which
    nothing happens, and a line about the LLM's answer over that minute says the LLM has
    answered when it is not even being asked. An answer that came still says what it was."""
    console, _ = wide()
    status = ui.RunStatus(console)
    failed = {"provider": "anthropic", "error": "ProviderError: 529", "retry_in_s": 15.0}
    status.sink(LogEvent("llm", 0.0, failed))
    assert "waiting 15 s to ask anthropic again" in status.__rich__().plain
    status.sink(LogEvent("llm", 0.0, {"provider": "anthropic", "tool_calls": []}))
    assert "the LLM answered without a call" in status.__rich__().plain


def test_the_line_names_the_call_the_llm_chose_and_how_long_the_last_answer_took() -> None:
    """The line after an answer used to say "choosing a verb", which was over by then: the
    `llm` record is written once the call is back. It names what the LLM chose, which is what
    the run is about to do, and the next wait says how long the last answer took, because a
    count of seconds alone says how long a wait has been and nothing about how long it will
    be. A failed call is not the LLM's answer, and its seconds are not a guide to the next."""
    console, _ = wide()
    status = ui.RunStatus(console, clock=ticks())
    request = {"provider": "anthropic", "llm_id": "claude-opus-5-5"}
    status.sink(LogEvent("llm_request", 0.0, request))
    assert "(last call" not in status.__rich__().plain, "nothing has answered yet"
    chose = {"name": "kick", "arguments": {"leg": "left"}}
    answer = {"provider": "anthropic", "tool_calls": [chose], "latency_s": 6.25}
    status.sink(LogEvent("llm", 0.0, answer))
    assert "the LLM chose kick(leg='left')" in status.__rich__().plain
    status.sink(LogEvent("llm_request", 0.0, request))
    assert "waiting on anthropic claude-opus-5-5 (last call 6.2 s)" in status.__rich__().plain

    two = {"provider": "anthropic", "tool_calls": [chose, {"name": "quack"}], "latency_s": 1.0}
    status.sink(LogEvent("llm", 0.0, two))
    assert "the LLM chose kick(leg='left'), the first of 2" in status.__rich__().plain
    failed = {"provider": "anthropic", "error": "ProviderError: 400", "latency_s": 30.0}
    status.sink(LogEvent("llm", 0.0, failed))
    assert "the call to anthropic failed" in status.__rich__().plain
    status.sink(LogEvent("llm_request", 0.0, request))
    assert "(last call 1.0 s)" in status.__rich__().plain, "a failure's seconds are not kept"


def test_the_live_status_line_writes_no_escape_an_llm_sent() -> None:
    """The step lines above it write an LLM's escapes out, and the live status line did not:
    after an answer it names the call the LLM chose as the LLM wrote it, its tool's name and
    its argument keys unchecked, redrawn four times a second until the next record, so
    `ESC[3A ESC[J` there moved up over the step lines and erased them, just before a confirm
    question. Its words go through `ui.printable`; the console here is a plain one, so this
    fails whatever the run's own console does."""
    import time

    erase = "\x1b[3A\x1b[J"
    out = io.StringIO()
    console = Console(file=out, force_terminal=True, color_system=None, width=200)
    status = ui.RunStatus(console)
    call = {"name": f"kick{erase}Roboglot: checked", "arguments": {f"leg{erase}": "left"}}
    with status:
        status.sink(LogEvent("llm", 1.0, {"provider": "fake", "tool_calls": [call]}))
        time.sleep(0.6)  # a couple of its redraws
    shown = out.getvalue()
    assert erase not in shown, f"the LLM's escape reached the terminal: {shown[-300:]!r}"
    assert "kick\\x1b[3A\\x1b[JRoboglot: checked" in status.__rich__().plain


def test_a_provider_that_names_no_llm_still_reads_as_a_sentence() -> None:
    console, _ = wide()
    status = ui.RunStatus(console)
    status.sink(LogEvent("llm_request", 0.0, {"provider": "ollama", "llm_id": None}))
    assert "waiting on ollama the first LLM it serves" in status.__rich__().plain


def test_the_status_line_follows_a_run_through_its_phases() -> None:
    console, _ = wide()
    status = ui.RunStatus(console)
    for event, expected in (
        (LogEvent("verb_start", 0.0, {"name": "go_to", "params": {"target": "ball"}}), "go_to("),
        (LogEvent("verb_end", 0.0, {"name": "go_to", "ok": True}), "observing"),
        (
            LogEvent("talk", 0.0, {"src": "duck-1", "to": "arm", "text": "here", "ok": True}),
            "talk duck-1 -> arm",
        ),
        (LogEvent("run_end", 0.0, {"outcome": "success"}), "finishing"),
    ):
        status.sink(event)
        assert expected in status.__rich__().plain, event.kind


def test_the_status_line_says_stopping_from_a_press_until_the_run_finishes() -> None:
    """The kill switch says nothing to the event stream, so the line went on saying `waiting on` an
    LLM nobody was waiting for now, and the cancelled call and the verb then wrote over it."""
    console, _ = wide()
    status = ui.RunStatus(console)
    status.sink(LogEvent("llm_request", 0.0, {"provider": "openai", "llm_id": "gpt-6-sol"}))
    assert "waiting on openai" in status.__rich__().plain
    status.stopping()
    for event in (
        LogEvent("llm", 0.0, {"provider": "openai", "error": "cancelled"}),
        LogEvent("verb_end", 0.0, {"name": "go_to", "ok": False}),
        LogEvent("observation", 0.0, {"text": "[step 3/40 · LLM calls 3/40, 0.1/5 min]"}),
        LogEvent("note", 0.0, {"text": "moving to the rest pose"}),
    ):
        status.sink(event)
        assert "stopping the robot" in status.__rich__().plain, event.kind
    status.sink(LogEvent("run_end", 0.0, {"outcome": "aborted"}))
    assert "finishing" in status.__rich__().plain


def test_the_status_line_says_who_a_question_waits_on_and_goes_back_after() -> None:
    """It said `finishing` or `stopping the robot`, counting up, under a question wanting Enter."""
    console, _ = wide()
    status = ui.RunStatus(console)
    status.sink(LogEvent("run_end", 0.0, {"outcome": "success"}))
    with status.asking():
        assert "waiting for you" in status.__rich__().plain
    assert "finishing" in status.__rich__().plain
    status.stopping()
    with status, ui.asking_a_person():
        assert "waiting for you" in status.__rich__().plain
    assert "stopping the robot" in status.__rich__().plain
    with ui.asking_a_person():  # with no status line up, it is nothing at all
        pass


def test_a_press_at_a_question_leaves_the_line_saying_stopping() -> None:
    console, _ = wide()
    status = ui.RunStatus(console)
    status.sink(LogEvent("run_end", 0.0, {"outcome": "success"}))
    with status.asking():
        status.stopping()
    assert "stopping the robot" in status.__rich__().plain


def test_a_ctrl_c_landing_inside_an_update_does_not_wait_on_its_own_thread() -> None:
    """The handler says `stopping` on the thread it interrupted, which may be inside `update` with
    the line's lock held. On a plain lock that was the event loop's thread waiting on itself, with
    no stop, no fold and no close, and nothing but killing it to end it."""
    console, _ = wide()
    status = ui.RunStatus(console)
    done: list[bool] = []

    def inside_an_update() -> None:
        with status._lock:
            status.stopping()
        done.append(True)

    thread = threading.Thread(target=inside_an_update, daemon=True)
    thread.start()
    thread.join(10)
    assert done == [True], "the handler waited on the lock its own thread held"


def test_a_status_line_that_cannot_draw_never_counts_as_a_dropped_event() -> None:
    """It is decoration. The count is what the run could not *show*, and what shows things
    is the log."""
    console, _ = wide()
    status = ui.RunStatus(console)
    status.sink(object())  # not an event at all
    status.sink(LogEvent("verb_start", 0.0, {"params": "not a mapping"}))


def test_pausing_takes_the_line_down_so_a_prompt_can_be_seen() -> None:
    """A live region redirects stdout and a `y/N` prompt writes without a newline, so under
    a running status the question is invisible until the answer has been typed."""
    console, _ = wide(force_terminal=True)
    with ui.RunStatus(console) as status:
        assert status.active
        with ui.pause_status():
            assert not status._status._live.is_started
        assert status._status._live.is_started


def test_the_status_line_comes_between_whole_lines_and_down_in_turn_for_a_question() -> None:
    """While a command runs, its lines are written by a thread of their own (`ui.writing`), and
    the status line under them is redrawn by Rich's own. Each line is printed whole, under Rich's
    lock, so a frame of the status line lands between two lines and never inside one. And the
    status line is taken down for a question, and put back after it, in turn with the lines
    printed before it: taken down on the asking thread, it waited there on a terminal that held a
    write, the run's loop with it, and a question printed under it had the status line drawn
    after it. This holds the terminal on the second line, asks from a thread of its own, and
    lets the terminal go once that thread is done."""
    from rich.text import Text

    from tests.support import UNTIL_WITHIN_S, HeldTerminal

    terminal = HeldTerminal(held=False)
    console = ui.TeeConsole(
        file=terminal, force_terminal=True, width=60, theme=ui.THEME, highlight=False, emoji=False
    )
    rows = [f"step {n} " + "walked " * 20 for n in range(6)]  # each folds at sixty columns
    asked = threading.Event()

    def ask() -> None:
        with ui.pause_status():
            console.print("Go ahead anyway?")
        asked.set()

    came = False
    try:
        with ui.writing(), ui.RunStatus(console) as status:
            status.update("walking to the door")
            console.print(ui.Hanging(Text(rows[0]), "  "))
            terminal.hold()
            for row in rows[1:]:
                console.print(ui.Hanging(Text(row), "  "))
            assert terminal.entered.wait(UNTIL_WITHIN_S), "the terminal was never written to"
            asking = threading.Thread(target=ask, daemon=True)
            asking.start()
            came = asked.wait(UNTIL_WITHIN_S)
            terminal.release()
            asking.join(UNTIL_WITHIN_S)
    finally:
        terminal.release()
    assert came, "the status line came down on the asking thread, which waited on the terminal"
    for n in range(len(rows)):
        (write,) = [w for w in terminal.writes if f"step {n} " in w]
        start = write.index(f"step {n} ")
        end = start
        for _ in range(20):
            end = write.index("walked", end) + len("walked")
        assert "walking to the door" not in write[start:end], (n, write)
    (question,) = [w for w in terminal.writes if "Go ahead anyway?" in w]
    assert "walking to the door" not in question, question


def test_pausing_when_nothing_is_up_is_allowed() -> None:
    with ui.pause_status():
        pass
    console, _ = wide()
    with ui.RunStatus(console) as status, status.paused():
        pass


def test_a_spinner_stands_aside_for_a_status_line_already_on_screen() -> None:
    """Rich 13.7, which is the floor this project declares, refuses a second live region on
    one console."""
    console, buf = wide(force_terminal=True)
    with ui.RunStatus(console), ui.spinner("probing", target=console) as say:
        say("still probing")
    assert "probing" not in buf.getvalue()


def test_a_spinner_says_nothing_into_a_pipe() -> None:
    console, buf = wide()
    with ui.spinner("listening for robots", target=console) as say:
        say("still listening")
    assert buf.getvalue() == ""


def test_the_status_stack_empties_even_when_the_run_raises() -> None:
    console, _ = wide(force_terminal=True)
    with pytest.raises(KeyboardInterrupt), ui.RunStatus(console):
        raise KeyboardInterrupt
    assert not ui._ACTIVE


def test_installing_the_log_handler_leaves_records_reaching_a_root_handler() -> None:
    """Turning off propagation is the obvious way to stop a record being handled twice, and
    it would have been wrong: Roboglot puts no handler on the root logger, so there is nothing
    to stop, and what it would really have stopped is pytest's own caplog, which is how four
    tests read what the MCP server logged."""
    import logging

    seen: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append(record.getMessage())

    ui.install_logging()
    ui.install_logging()  # twice: it must replace its handler, not stack a second one
    roboglot_log = logging.getLogger("roboglot")
    assert roboglot_log.propagate is True
    assert sum(1 for h in roboglot_log.handlers if type(h).__name__ == "RichHandler") == 1

    root, handler = logging.getLogger(), Capture()
    root.addHandler(handler)
    try:
        logging.getLogger("roboglot.mcp").warning("a line an MCP test would assert on")
    finally:
        root.removeHandler(handler)
        for h in list(roboglot_log.handlers):
            roboglot_log.removeHandler(h)
    assert seen == ["a line an MCP test would assert on"]


async def test_a_release_the_arm_refused_does_not_invite_anybody_to_pick_it_up() -> None:
    """`stage` is the moment that was asked for; `how` is what the arm answered. The status
    line read the stage, so a release the arm refused still put "waiting for you to place the
    arm" under the run, and left it there through the stop and the fold, over an arm that had
    never gone limp and that nobody should be reaching for."""
    status = ui.RunStatus(Console(file=io.StringIO(), force_terminal=False))
    status.sink(LogEvent(t=0.0, kind="hand_off", data={"stage": "released", "how": "refused"}))
    assert status._text != "waiting for you to place the arm"

    status.sink(LogEvent(t=0.0, kind="hand_off", data={"stage": "released", "how": "released"}))
    assert status._text == "waiting for you to place the arm"


# ── the terminal capture ────────────────────────────────────────────────────────────────


def test_both_consoles_pour_into_the_file_in_the_order_they_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The answer goes to stdout and the narration to stderr, and what you saw was one
    terminal with the two interleaved. The file is that terminal, not either stream."""
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    ui.console.print("the answer")
    ui.err_console.print("the narration")
    ui.console.print("and the verdict")
    capture.close()
    out, err = capsys.readouterr()
    assert out == "the answer\nand the verdict\n"
    assert err == "the narration\n"
    assert saved(tmp_path) == "the answer\nthe narration\nand the verdict\n"


def _held_tee(
    terminal: io.StringIO, width: int = 200, *, force_terminal: bool | None = None
) -> ui.TeeConsole:
    """A Roboglot console on a terminal a test holds (`tests.support.HeldTerminal`)."""
    return ui.TeeConsole(
        file=terminal,
        width=width,
        theme=ui.THEME,
        highlight=False,
        emoji=False,
        force_terminal=force_terminal,
    )


def test_a_terminal_slow_to_take_its_writes_gets_every_line_in_the_order_printed(
    tmp_path: Path,
) -> None:
    """While a command runs, what its consoles print is written by a thread of their own
    (`ui.writing`), so a terminal that holds a write holds that thread and never the run's loop.
    A terminal that takes its writes, however late, gets the same lines as before in the order
    they were printed, from both consoles, and the file gets them too, with a note to the file
    where it was said: written straight into the file, it went in ahead of lines printed before
    it that were still waiting for the terminal."""
    from tests.support import HeldTerminal

    terminal = HeldTerminal()
    answers, narration = _held_tee(terminal), _held_tee(terminal)
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    try:
        with ui.writing():
            answers.print("the answer")
            narration.print("the narration")
            ui.note("[y/N] y")
            answers.print("and the verdict")
            terminal.release()
    finally:
        terminal.release()
    capture.close()
    assert terminal.getvalue() == "the answer\nthe narration\nand the verdict\n"
    assert saved(tmp_path) == "the answer\nthe narration\n[y/N] y\nand the verdict\n"


def test_a_terminal_that_falls_behind_is_told_how_many_of_the_loops_lines_it_missed() -> None:
    """A terminal that takes no writes for long enough would have the lines waiting for it grow
    without end. Past `HELD_LINES` the newest of the lines a run's loop prints are dropped, and
    counted in a line said where they would have been, once the terminal takes a write again.
    What is said to a person being asked (`ui.kept`), and what is printed off the loop, the
    verdict among it, is never dropped."""
    import asyncio

    from tests.support import UNTIL_WITHIN_S, HeldTerminal

    terminal = HeldTerminal()
    console = _held_tee(terminal)
    over = 3

    async def the_loop_prints() -> None:
        console.print("held")  # the writer takes this one, and the terminal holds it
        assert await asyncio.to_thread(terminal.entered.wait, UNTIL_WITHIN_S)
        for n in range(ui.HELD_LINES + over):
            console.print(f"line {n}")
        with ui.kept():
            console.print("Go ahead anyway?")

    try:
        with ui.writing():
            asyncio.run(the_loop_prints())
            console.print("the verdict")
            terminal.release()
    finally:
        terminal.release()
    assert terminal.getvalue().splitlines() == [
        "held",
        *(f"line {n}" for n in range(ui.HELD_LINES)),
        ui.DROPPED.format(count=over),
        "Go ahead anyway?",
        "the verdict",
    ]


def test_a_terminal_slow_to_take_its_writes_loses_no_line_however_many_wait() -> None:
    """Past `HELD_LINES` waiting, a line is dropped only for a terminal that has held one write
    past `HELD_WRITE_S`. A loop that prints faster than a terminal takes its writes makes the line
    wait for room instead, as every print did before there was a writer, and the terminal gets
    every line. On a clock the test moves: while it stands still a line put to a full queue waits
    and is written; once it has moved past `HELD_WRITE_S` the next one is dropped and counted."""
    import functools

    from tests.support import UNTIL_WITHIN_S, HeldTerminal

    now = [0.0]
    terminal = HeldTerminal()
    console = _held_tee(terminal)
    writer = ui.TerminalWriter(held=2, clock=lambda: now[0])

    def put(text: str) -> None:
        writer.put(functools.partial(console.print, text), droppable=True, console=console)

    try:
        put("held")
        assert terminal.entered.wait(UNTIL_WITHIN_S), "the terminal was never written to"
        put("one")
        put("two")  # the queue is full now, behind the write the terminal holds
        late = threading.Thread(target=put, args=("three",), daemon=True)
        late.start()
        terminal.release()
        late.join(UNTIL_WITHIN_S)
        assert writer.drain(UNTIL_WITHIN_S)
        assert writer.dropped == 0, "a line was dropped while the terminal was taking writes"
        terminal.hold()
        put("four")
        assert terminal.entered.wait(UNTIL_WITHIN_S), "the terminal was never written to"
        put("five")
        put("six")
        now[0] = 2 * ui.HELD_WRITE_S  # the write under way has been held past the bound
        put("seven")
        assert writer.dropped == 1, "a terminal that held a write past the bound held the loop"
        terminal.release()
        assert writer.drain(UNTIL_WITHIN_S)
    finally:
        terminal.release()
        writer.close()
    assert terminal.getvalue().splitlines() == [
        *("held", "one", "two", "three", "four", "five", "six"),
        ui.DROPPED.format(count=1),
    ]


class _RefusesOnce(io.StringIO):
    """A terminal that refuses one write, as a stream in non-blocking mode refuses a write it has
    no room for (`BlockingIOError`), takes every write after it, and says it is a terminal."""

    def __init__(self, needle: str) -> None:
        super().__init__()
        self.needle = needle
        self.refused = threading.Event()

    def isatty(self) -> bool:
        return True

    def write(self, s: str) -> int:
        import errno

        if self.needle in s and not self.refused.is_set():
            self.refused.set()
            raise BlockingIOError(errno.EAGAIN, "write could not complete without blocking")
        return super().write(s)


def test_a_line_the_terminal_refused_once_does_not_end_the_run_at_its_status_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write the stream refused was kept by the writer and raised into the next thing anybody
    put, from any thread: here the status line coming down, so `with status:` raised in place of
    the run's result, no verdict was printed, and the live region was never stopped. The kill
    switch's own line could have been the one to draw it. A refused print is settled where it was
    made now, counted as a line that could not be shown, as the run's event log counted it."""
    import asyncio
    import contextlib

    from roboglot.log import EventLog
    from tests.support import UNTIL_WITHIN_S, until_async

    monkeypatch.setenv("TERM", "xterm-256color")
    _writer_let_go(monkeypatch)
    terminal = _RefusesOnce("a narration line")
    console = _held_tee(terminal, force_terminal=True)
    monkeypatch.setattr(ui, "err_console", console)
    status = ui.RunStatus(console)
    events = EventLog(observers=[lambda _e: console.print("a narration line")])
    live = None
    escaped: BaseException | None = None
    counted = 0

    async def the_loop() -> None:
        events.emit("observation")
        assert await asyncio.to_thread(terminal.refused.wait, UNTIL_WITHIN_S)
        writer = ui._writer
        assert writer is not None
        await until_async(lambda: not writer.behind(), what="the refused line was never tried")

    try:
        with ui.writing():
            try:
                with status:
                    live = status._status
                    asyncio.run(the_loop())
            except BaseException as e:
                escaped = e
            counted = events.dropped + ui.prints_failed()
    finally:
        if live is not None:
            with contextlib.suppress(Exception):
                live.stop()
    assert live is not None, "no status line was drawn on the stand-in"
    assert escaped is None, f"the run ended at its status line: {type(escaped).__name__}: {escaped}"
    assert counted == 1, f"the refused line was counted {counted} time(s)"


class _ClosesUnder(io.StringIO):
    """A terminal whose reader went away under one write, as `roboglot run ... | head` leaves it:
    Rich raises `SystemExit` for that (`Console.on_broken_pipe`), raised here by the write itself,
    since Rich's own handler first points the process's stdout at the null device."""

    def __init__(self, needle: str) -> None:
        super().__init__()
        self.needle = needle
        self.closed_under = threading.Event()

    def write(self, s: str) -> int:
        if self.needle in s and not self.closed_under.is_set():
            self.closed_under.set()
            raise SystemExit(1)
        return super().write(s)


def test_a_pipe_that_closed_under_one_write_never_ends_the_key_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The `SystemExit` Rich raises for a pipe that closed was kept by the writer and raised into
    the next print anybody put, the key thread's among them: its line for a press raised it,
    `KillSwitch._fire` lets only an `Exception` by, and the thread ended there, so no `q` and no
    Enter was read again and a hand-back waited out its deadline. It is kept for the end of the
    command alone now, which still ends on it. Stand-in for the key thread: a thread that
    presses twice, with the run's console for the switch's lines."""
    import asyncio

    from roboglot.safety import KillSwitch
    from tests.support import UNTIL_WITHIN_S, until

    _writer_let_go(monkeypatch)
    terminal = _ClosesUnder("the line whose reader went away")
    console = _held_tee(terminal)
    switch = KillSwitch(asyncio.Event(), log=console.print)
    escaped: list[BaseException] = []

    def the_key_thread() -> None:
        try:
            switch._fire("'q' pressed")
            switch._fire("'q' pressed")
        except BaseException as e:
            escaped.append(e)

    with pytest.raises(SystemExit), ui.writing():
        console.print("the line whose reader went away")
        writer = ui._writer
        assert writer is not None
        until(lambda: terminal.closed_under.is_set() and not writer.behind())
        keys = threading.Thread(target=the_key_thread, daemon=True)
        keys.start()
        keys.join(UNTIL_WITHIN_S)
    assert not escaped, f"the key thread ended on {escaped[0]!r}"
    assert switch.presses == 2, switch.presses
    assert terminal.getvalue().count("kill switch: 'q' pressed") == 2, terminal.getvalue()


class _RefusesAll(io.StringIO):
    """A stderr that refuses every write, as one on a disk that has filled refuses it."""

    def write(self, s: str) -> int:
        import errno

        raise OSError(errno.ENOSPC, "No space left on device")


def test_the_count_of_lines_a_stream_refused_is_every_line_it_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The count under the verdict of lines that could not be shown is the run's event log's and
    the writer's together. The writer counted no refused write: it kept the first to raise into
    the next print, whose own line was then never queued, and dropped every refusal while one was
    kept, so the count came to about half the lines lost. Each refused print counts once now."""
    import asyncio

    from roboglot.log import EventLog
    from tests.support import until_async

    _writer_let_go(monkeypatch)
    console = _held_tee(_RefusesAll())
    events = EventLog(observers=[lambda e: console.print(f"line {e.data['n']}")])
    lines = 10
    counted = 0

    async def the_loop() -> None:
        for n in range(lines):
            events.emit("observation", n=n)
            writer = ui._writer
            assert writer is not None
            await until_async(lambda w=writer: not w.behind(), what="the line was never tried")

    with ui.writing():
        asyncio.run(the_loop())
        counted = events.dropped + ui.prints_failed()
    assert counted == lines, f"{lines} lines were refused and {counted} were counted"


def test_a_verdict_the_terminal_refused_is_counted_with_the_lines_before_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The line under the verdict that counts what could not be shown was worked out before the
    verdict's own print had been tried, so a verdict the stream refused was counted nowhere and
    the run ended as if it had been shown. The count is made once everything before it has been
    tried now, the verdict's own print among them."""
    from roboglot import cli

    _writer_let_go(monkeypatch)
    monkeypatch.setattr(ui, "console", _held_tee(_RefusesAll()))
    monkeypatch.setattr(ui, "err_console", _held_tee(io.StringIO()))
    with ui.writing():
        cli._print_outcome("success", "done", counters=["steps 1"], run_dir="runs/x")
        said = ui.err_console.file
    assert "log: 1 line(s) could not be shown" in said.getvalue(), said.getvalue()


def test_a_python_warning_during_a_run_never_waits_on_a_held_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While a run's lines are written by a thread of their own, Python's own warnings and a
    record no logging handler takes were still written raw, on the thread that made them, the
    run's loop among them: with the terminal holding a write, a warning froze the loop there.
    Both go through the writer now, written as they always were."""
    import logging
    import sys
    import warnings

    from tests.support import UNTIL_WITHIN_S, HeldTerminal

    _writer_let_go(monkeypatch)
    terminal = HeldTerminal()
    monkeypatch.setattr(sys, "stderr", terminal)

    def shown(message: Any, category: Any, filename: str, lineno: int, *_: Any) -> None:
        # what Python's own `showwarning` writes, where pytest keeps its warnings to itself
        sys.stderr.write(warnings.formatwarning(message, category, filename, lineno))

    monkeypatch.setattr(warnings, "showwarning", shown)
    nobody = logging.getLogger("roboglot-test.a-library-nobody-configured")
    monkeypatch.setattr(nobody, "propagate", False)  # so no handler takes it but the last resort
    came_back = threading.Event()

    def the_loop_warns() -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.warn("a warning from a library the loop called", UserWarning, stacklevel=1)
        nobody.warning("a record no handler takes")
        came_back.set()

    try:
        with ui.writing():
            ui.err_console.print("the line the terminal is holding")  # where `sys.stderr` is
            assert terminal.entered.wait(UNTIL_WITHIN_S), "the terminal was never written to"
            loop_thread = threading.Thread(target=the_loop_warns, daemon=True)
            loop_thread.start()
            returned = came_back.wait(UNTIL_WITHIN_S)  # the terminal holds until it is let go
            terminal.release()
            loop_thread.join(UNTIL_WITHIN_S)
    finally:
        terminal.release()
    assert returned, "a warning waited on the held terminal, on the thread that made it"
    said = terminal.getvalue()
    assert "UserWarning: a warning from a library the loop called" in said, said
    assert "a record no handler takes" in said, said


async def test_a_prompt_whose_question_was_taken_back_is_never_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A question put on a pipe writes its prompt in turn, behind the lines before it, and a
    question taken back while its prompt still waited wrote it all the same, after it was gone:
    a program answering it answered the next question. A prompt whose question was taken back is
    not written now."""
    import asyncio

    from tests.support import UNTIL_WITHIN_S, HeldTerminal

    _writer_let_go(monkeypatch)
    terminal = HeldTerminal()
    console = _held_tee(terminal)
    written: list[str] = []
    with ui.writing():
        console.print("the line the terminal is holding")
        assert await asyncio.to_thread(terminal.entered.wait, UNTIL_WITHIN_S)
        asking = asyncio.ensure_future(ui.in_turn(lambda: written.append("run kick()? [y/N]: ")))
        await asyncio.sleep(0)
        asking.cancel()  # the run's abort takes the question back
        with pytest.raises(asyncio.CancelledError):
            await asking
        terminal.release()
    assert written == [], "the prompt of a question taken back was written"


@pytest.mark.parametrize("writer", [False, True], ids=["no writer", "under the writer"])
async def test_a_prompt_the_stream_refused_is_raised_to_who_put_it(
    writer: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt written here raised what the stream refused it with, and the question ended there.
    Written in turn by a command's writer, the refusal was only counted, and the question went on
    to wait for an answer to a prompt nobody had seen. It is raised here either way now."""
    import contextlib
    import errno

    def refused() -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    _writer_let_go(monkeypatch)
    under = ui.writing() if writer else contextlib.nullcontext()
    with under, pytest.raises(OSError, match="No space left"):
        await ui.in_turn(refused)


def test_a_command_ends_only_once_its_last_lines_are_on_the_terminal() -> None:
    """A run's verdict and summary are its last lines, printed through the writer like the rest
    (`ui.writing`). The end of the command waits for them, so a terminal slow to take its writes
    has them before the process ends, and `terminal.txt`, which is closed after, has them too.
    The terminal here is let go only once everything has been printed."""
    from tests.support import UNTIL_WITHIN_S, HeldTerminal

    terminal = HeldTerminal()
    console = _held_tee(terminal)
    printed = threading.Event()

    def let_go() -> None:
        printed.wait(UNTIL_WITHIN_S)
        terminal.release()

    letting = threading.Thread(target=let_go, daemon=True)
    letting.start()
    try:
        with ui.writing():
            console.print("walked to the door")
            console.print("SUCCESS: the door is open")
            printed.set()
        assert terminal.getvalue() == "walked to the door\nSUCCESS: the door is open\n"
    finally:
        printed.set()
        terminal.release()
        letting.join(UNTIL_WITHIN_S)


def test_a_terminal_that_never_takes_another_write_cannot_hold_the_end_of_a_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The end of a command waits `END_WRITES_S` for its last lines (`ui.writing`), and a terminal
    that holds a write past that is left behind, which `terminal_stuck` says to the one place
    that ends the process (`roboglot.cli.main`). A short wait here, and a watchdog that lets the
    terminal go well after it, so a wait with no end fails rather than hangs."""
    from tests.support import UNTIL_WITHIN_S, HeldTerminal

    monkeypatch.setattr(ui, "END_WRITES_S", 0.1)
    monkeypatch.setattr(ui, "_writer", None)  # put back as it was, whatever this leaves
    terminal = HeldTerminal()
    console = _held_tee(terminal)
    watchdog = threading.Timer(UNTIL_WITHIN_S, terminal.release)
    watchdog.start()
    try:
        with ui.writing():
            console.print("SUCCESS: the door is open")
        assert ui.terminal_stuck(), "the end waited for the terminal until it took the line"
    finally:
        watchdog.cancel()
        terminal.release()
        left = ui._writer
        if left is not None:
            left.drain(UNTIL_WITHIN_S)
            left.close()


def _writer_let_go(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ui._writer` put back as it was when the test ends, whatever the test leaves there."""
    monkeypatch.setattr(ui, "_writer", None)


def test_terminal_txt_says_where_it_stops_when_the_end_gives_up_on_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`terminal.txt` is a file nothing held, but its copy of each line is made after the
    terminal's, so when the end of a command gave up on a terminal that held a write, every line
    behind that write, the verdict among them, was missing from the file, and nothing said so:
    the file read as a run that stopped there, which `TerminalCapture.close`'s own line about where
    a file stops exists to rule out. It says where it stops and why now (`ui.GAVE_UP`)."""
    from tests.support import HeldTerminal

    monkeypatch.setattr(ui, "END_WRITES_S", ui.HELD_WRITE_S)
    _writer_let_go(monkeypatch)
    terminal = HeldTerminal()
    console = _held_tee(terminal)
    capture = ui.begin_capture(header=["$ roboglot run hello-world"])
    capture.attach(tmp_path)
    try:
        with ui.writing():
            console.print("walked to the door")
            console.print("SUCCESS: the door is open")
        assert ui.terminal_stuck(), "the stand-in did not hold the end"
    finally:
        capture.close()
        terminal.release()
    said = saved(tmp_path)
    assert ui.GAVE_UP.format(seconds=ui.END_WRITES_S) in said, said
    assert said.startswith("$ roboglot run hello-world\n"), said


def test_a_ctrl_c_during_the_ends_wait_does_not_start_it_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The end of a command waited `END_WRITES_S` again after anything that interrupted its wait,
    so each Ctrl-C at a frozen terminal ("Ctrl-C twice quits at once") started the whole wait
    again, and somebody pressing kept the process for as long as they pressed. One bound holds
    for the whole end now. The first wait here is interrupted halfway, as the wait the end polls
    is when a SIGINT lands under the default handler, after at least half the bound has gone by:
    whatever the machine's speed, what is left of it is half at most, and every wait after asks
    for no more."""
    from tests.support import HeldTerminal

    end_s = 4 * ui.HELD_WRITE_S
    monkeypatch.setattr(ui, "END_WRITES_S", end_s)
    _writer_let_go(monkeypatch)
    real_drain = ui.TerminalWriter.drain
    calls: list[float] = []

    def drain(self: ui.TerminalWriter, timeout_s: float) -> bool:
        calls.append(timeout_s)
        if len(calls) == 1:
            real_drain(self, timeout_s / 2)
            raise KeyboardInterrupt  # a Ctrl-C halfway through the wait
        return real_drain(self, timeout_s)

    monkeypatch.setattr(ui.TerminalWriter, "drain", drain)
    terminal = HeldTerminal()
    console = _held_tee(terminal)
    try:
        with pytest.raises(KeyboardInterrupt), ui.writing():
            console.print("SUCCESS: the door is open")
            raise KeyboardInterrupt  # the second Ctrl-C, out of `asyncio.run`
    finally:
        terminal.release()
    _first, *after = calls
    assert all(wait <= end_s / 2 for wait in after), (
        f"a wait after the Ctrl-C asked for more than was left of the end's {end_s:.2f} s: "
        f"its waits were {calls}"
    )


class _Slow(io.StringIO):
    """A terminal that takes every write slowly and is never held: half of `HELD_WRITE_S` of real
    time each, as a serial console at 9600 baud takes about a tenth of a second for an
    80-character line, and a quarter of it on the writer's clock (`clock`), which only its writes
    move, so a loaded machine that stretches the real time never makes a write read as held."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def write(self, s: str) -> int:
        self.now += ui.HELD_WRITE_S / 4
        time.sleep(ui.HELD_WRITE_S / 2)
        return super().write(s)


def test_a_terminal_that_takes_every_write_slowly_gets_its_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A loop that prints faster than a slow terminal takes its writes fills the queue and puts
    the verdict behind it, and the end of the command gave up after `END_WRITES_S` whether or not
    the terminal was writing: the process left without the verdict, from a terminal that took
    every line it was given. Past that bound the end waits on while writes go through, and gives
    up only on one held past `HELD_WRITE_S`. Shortened here: eight lines held, `END_WRITES_S`
    three `HELD_WRITE_S`, so the backlog takes longer to write than the end's bound."""
    import asyncio

    held = 8
    terminal = _Slow()
    monkeypatch.setitem(ui.TerminalWriter.__init__.__kwdefaults__, "held", held)
    monkeypatch.setitem(ui.TerminalWriter.__init__.__kwdefaults__, "clock", terminal.clock)
    monkeypatch.setattr(ui, "END_WRITES_S", 3 * ui.HELD_WRITE_S)
    _writer_let_go(monkeypatch)
    assert (held + 1) * ui.HELD_WRITE_S / 2 > ui.END_WRITES_S
    console = _held_tee(terminal)

    async def the_loop() -> None:
        for n in range(4 * held):
            console.print(f"line {n}")

    with ui.writing():
        asyncio.run(the_loop())
        console.print("SUCCESS: the door is open")
    assert not ui.terminal_stuck(), "a terminal that took every write was called stuck"
    assert ui._writer is None, "the end let go of a writer that still had lines to write"
    lines = terminal.getvalue().splitlines()
    assert lines == [*(f"line {n}" for n in range(4 * held)), "SUCCESS: the door is open"], lines


_PIPE_NOWAIT = 1
"""`PIPE_NOWAIT` in Windows' `winbase.h`, which `_winapi` does not name."""


def _nowait(fd: int, on: bool) -> None:
    """A pipe's write end made to return at once, `on`, or to wait as before."""
    import os
    import sys

    if sys.platform == "win32":
        import _winapi
        import msvcrt

        mode = _PIPE_NOWAIT if on else _winapi.PIPE_WAIT
        _winapi.SetNamedPipeHandleState(msvcrt.get_osfhandle(fd), mode, None, None)
    else:
        os.set_blocking(fd, not on)


_STUCK = r"""
import sys

from roboglot import ui

ui.END_WRITES_S = 0.5  # the minute a person is given, shortened for a test
from roboglot.cli import main

sys.argv = ["roboglot", *sys.argv[1:]]
main()
"""


def test_a_run_whose_terminal_takes_no_writes_still_ends_with_its_own_exit_code(
    tmp_path: Path,
) -> None:
    """A run's stderr here is a pipe that is full and that nobody reads: a terminal that never
    takes another write. The run's first line of narration held it there for good. Its lines go
    to a writer of their own now (`ui.writing`), so the run goes on to its end and writes its
    record, and the end of the command waits for the terminal only so long. Leaving through the
    interpreter, which flushes the stream the held write is inside, then waited on it for ever or
    ended in a fatal error, so the process leaves without that, with the run's own exit code
    (`roboglot.cli.main`)."""
    import contextlib
    import json
    import os
    import subprocess
    import sys

    read, write = os.pipe()
    _nowait(write, True)
    # filled without a write left waiting: on Windows a write that waits on a pipe holds up
    # everything else asked of it, the child's own start among it
    with contextlib.suppress(OSError):
        while os.write(write, b"x" * 512):
            pass
    _nowait(write, False)
    # `--log`, since the suite turns the narration off, and with it every line for stderr
    argv = ["run", "hello-world", "--llm", "fake", "--robot", "microduck:mock", "--no-memory"]
    argv.append("--log")
    try:
        done = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", _STUCK, *argv, "--runs-dir", str(tmp_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=write,
            timeout=240,
        )
    finally:
        os.close(read)
        os.close(write)
    assert done.returncode == 0, done.stdout.decode("utf-8", "replace")[-2000:]
    (run_dir,) = [d for d in tmp_path.iterdir() if d.is_dir()]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["outcome"] == "success", summary


_CRASHES = r"""
import sys

from roboglot import ui

ui.END_WRITES_S = 0.5  # the minute a person is given, shortened for a test
import roboglot.agent.loop as loop_module


async def crashes(self, *args, **kwargs):
    ui.err_console.print("the narration line the terminal never takes")
    raise RuntimeError("planted")


loop_module.AgentLoop.run = crashes
from roboglot.cli import main

sys.argv = ["roboglot", *sys.argv[1:]]
main()
"""

_PRESSES = r"""
import signal
import sys
import threading

from roboglot import safety, ui

ui.END_WRITES_S = 4 * safety.OUTSTAYED_S  # a press lands well inside the end's wait
uninstall = safety.KillSwitch.uninstall


def then_a_press(self, *args, **kwargs):
    uninstall(self, *args, **kwargs)
    threading.Timer(safety.OUTSTAYED_S + 1, signal.raise_signal, (signal.SIGINT,)).start()


safety.KillSwitch.uninstall = then_a_press
from roboglot.cli import main

sys.argv = ["roboglot", *sys.argv[1:]]
main()
"""


def _a_full_pipe() -> tuple[int, int]:
    """A pipe whose write end is full and that nobody reads, filled with no write left waiting:
    on Windows a write that waits on a pipe holds up everything else asked of it."""
    import contextlib
    import os

    read, write = os.pipe()
    _nowait(write, True)
    with contextlib.suppress(OSError):
        while os.write(write, b"x" * 512):
            pass
    _nowait(write, False)
    return read, write


@pytest.mark.parametrize("stuck", [False, True], ids=["terminal takes its writes", "stuck"])
def test_a_run_that_crashes_once_its_terminal_takes_no_writes_still_ends(
    stuck: bool, tmp_path: Path
) -> None:
    """The process left by `os._exit` only on an exit: a crash out of a run whose terminal had
    stopped taking writes went on through the interpreter, whose last flush of the stream the
    writer was held in waited for good. Every way out leaves that way now, a crash with 1, and
    the crash is said in `terminal.txt`, which no terminal holds. The same child with stderr a pipe
    that is read ends with 1 at once."""
    import os
    import subprocess
    import sys

    from tests.conftest import EXIT_GRACE_S

    read, write = _a_full_pipe() if stuck else os.pipe()
    argv = ["run", "hello-world", "--llm", "fake", "--robot", "microduck:mock", "--no-memory"]
    argv += ["--log", "--runs-dir", str(tmp_path / "runs")]
    try:
        done = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", _CRASHES, *argv],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=write if stuck else subprocess.PIPE,
            timeout=EXIT_GRACE_S,
        )
    finally:
        os.close(read)
        os.close(write)
    assert done.returncode == 1, f"exit code {done.returncode:#x} for a crash"
    if stuck:
        (said,) = [p.read_text(encoding="utf-8") for p in tmp_path.rglob("terminal.txt")]
        assert "Roboglot crashed: RuntimeError: planted" in said, said


def test_a_ctrl_c_during_the_ends_wait_for_a_held_terminal_ends_the_process(
    tmp_path: Path,
) -> None:
    """A press after the close ends a process that has outstayed it (`AfterTheClose`), and says so
    on fd 2 first: the held terminal, so the press waited there, on the main thread, inside the
    end's wait, and the process outlasted even the end's own bound. It says nothing there while a
    command's writer still has something for the terminal. The press is `signal.raise_signal` in
    the child, `OUTSTAYED_S` and a second after the close, which reaches no other process."""
    import os
    import subprocess
    import sys

    from roboglot.safety import EXIT_PRESSED
    from tests.conftest import EXIT_GRACE_S

    read, write = _a_full_pipe()
    argv = ["run", "hello-world", "--llm", "fake", "--robot", "microduck:mock", "--no-memory"]
    argv += ["--log", "--runs-dir", str(tmp_path / "runs")]
    try:
        done = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", _PRESSES, *argv],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=write,
            timeout=EXIT_GRACE_S,
        )
    finally:
        os.close(read)
        os.close(write)
    assert done.returncode == EXIT_PRESSED, f"exit code {done.returncode:#x}"


def test_terminal_txt_says_where_it_stops_when_a_press_ends_the_ends_wait(tmp_path: Path) -> None:
    """The press that ends a process outstaying its close (`AfterTheClose`) leaves by `os._exit`
    from inside the end's wait, where neither the end's own line about where `terminal.txt` stops
    nor the `^C` a Ctrl-C leaves there is written, and the header `attach` carried into the file
    was still in its buffer: the file stopped where the held terminal had, with no word of why,
    and was empty on some runs. The header is on disk from `attach` on, and the press gives the
    file its last line and closes it, for `ui.LAST_WORD_S` at most, before it leaves. The run's
    own record is whole either way, and asserted first."""
    import os
    import subprocess
    import sys

    from roboglot.safety import EXIT_PRESSED
    from tests.conftest import EXIT_GRACE_S

    read, write = _a_full_pipe()
    runs = tmp_path / "runs"
    argv = ["run", "hello-world", "--llm", "fake", "--robot", "microduck:mock", "--no-memory"]
    argv += ["--log", "--runs-dir", str(runs)]
    try:
        done = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", _PRESSES, *argv],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=write,
            timeout=EXIT_GRACE_S,
        )
    finally:
        os.close(read)
        os.close(write)
    assert done.returncode == EXIT_PRESSED, f"exit code {done.returncode:#x}"
    (run_dir,) = [d for d in runs.iterdir() if d.is_dir()]
    assert '"run_end"' in (run_dir / "transcript.jsonl").read_text(encoding="utf-8")
    assert (run_dir / "summary.json").exists()
    saved = (run_dir / "terminal.txt").read_text(encoding="utf-8")
    assert saved.startswith("$ "), f"terminal.txt lost its header: {saved[:300]!r}"
    assert saved.rstrip().endswith(ui.PRESSED_OUT), (
        f"terminal.txt ends without saying where or why it stops: ...{saved[-300:]!r}"
    )


def test_a_press_out_of_the_ends_wait_leaves_a_crash_in_terminal_txt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The press that ends a process outstaying its close leaves from inside the end's wait, before
    anybody has said what the command ended on, so a crash was nowhere in `terminal.txt` and the
    press stood in its place. The crash's own line is there now, and then where the file stops.
    Stand-ins: `AfterTheClose` called from the end's first `drain`, as the signal lands there, and
    `os._exit` kept from ending the tests."""
    import math
    import os
    import signal

    from roboglot import cli
    from roboglot.safety import EXIT_PRESSED, AfterTheClose
    from tests.support import UNTIL_WITHIN_S, HeldTerminal

    monkeypatch.setattr(ui, "END_WRITES_S", ui.HELD_WRITE_S)
    monkeypatch.setattr(ui, "LAST_WORD_S", UNTIL_WITHIN_S)  # long enough for any machine
    _writer_let_go(monkeypatch)
    left: list[int] = []
    monkeypatch.setattr(os, "_exit", left.append)
    monkeypatch.setattr(AfterTheClose, "heard", 0)
    press = AfterTheClose.__new__(AfterTheClose)  # its `__init__` is for a whole process
    press.since = -math.inf
    real_drain = ui.TerminalWriter.drain

    def drain(self: ui.TerminalWriter, timeout_s: float) -> bool:
        if not left:
            press(signal.SIGINT, None)
        return real_drain(self, timeout_s)

    monkeypatch.setattr(ui.TerminalWriter, "drain", drain)
    terminal = HeldTerminal()
    monkeypatch.setattr(ui, "err_console", _held_tee(terminal))
    path = tmp_path / "terminal.txt"
    try:
        with pytest.raises(RuntimeError, match="planted"), cli._terminal_record():
            ui.attach_capture(tmp_path)
            # on disk from here, whatever the terminal holds
            assert path.read_text(encoding="utf-8").startswith("$ ")
            ui.err_console.print("the line the terminal is holding")
            assert terminal.entered.wait(UNTIL_WITHIN_S), "the terminal was never written to"
            raise RuntimeError("planted")
    finally:
        terminal.release()
    assert left == [EXIT_PRESSED]
    saved = path.read_text(encoding="utf-8").rstrip().splitlines()
    assert saved[-2:] == ["Roboglot crashed: RuntimeError: planted", ui.PRESSED_OUT], saved


class _HeldDisk:
    """The disk under `terminal.txt`, holding a write until it is let go, as a network share that
    stopped answering does: `_CaptureSink.write` waits here."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.let_go = threading.Event()

    def __call__(self, real: Callable[..., int]) -> Callable[..., int]:
        def write(sink: Any, text: str) -> int:
            self.entered.set()
            self.let_go.wait()
            return real(sink, text)

        return write


def test_the_last_word_for_terminal_txt_has_a_bound_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a press's way out gives `terminal.txt` before `os._exit` (`ui.last_word`) is written
    for `LAST_WORD_S` at most: the writer's thread can be inside a copy into the file, holding its
    lock, on a disk that holds the write, and the way out must not wait on that either."""
    from tests.support import UNTIL_WITHIN_S

    monkeypatch.setattr(ui, "LAST_WORD_S", ui.HELD_WRITE_S)
    _writer_let_go(monkeypatch)
    disk = _HeldDisk()
    capture = ui.begin_capture(header=["$ roboglot run hello-world"])
    capture.attach(tmp_path)
    monkeypatch.setattr(ui._CaptureSink, "write", disk(ui._CaptureSink.write))
    console = _held_tee(io.StringIO())
    returned = threading.Event()
    try:
        with ui.writing():
            console.print("a line whose copy the disk holds")
            assert disk.entered.wait(UNTIL_WITHIN_S), "the copy never reached the disk"
            leaving = threading.Thread(target=lambda: (ui.last_word(), returned.set()), daemon=True)
            leaving.start()
            came_back = returned.wait(UNTIL_WITHIN_S)
            disk.let_go.set()
            leaving.join(UNTIL_WITHIN_S)
    finally:
        disk.let_go.set()
        capture.close()
    assert came_back, "the way out waited on a disk that held terminal.txt's last write"


def test_a_disk_that_holds_terminal_txt_holds_no_line_the_loop_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copy into `terminal.txt` is made on the writer's thread, and a disk that holds it holds
    up the lines behind it, never the run's loop: a line that finds no room waits `HELD_WRITE_S`
    for it at most, as behind a terminal that holds a write, and is dropped. The terminal took
    every write it was given, and the line that counts them says it was the disk."""
    import asyncio

    from tests.support import UNTIL_WITHIN_S

    held = 2
    monkeypatch.setitem(ui.TerminalWriter.__init__.__kwdefaults__, "held", held)
    _writer_let_go(monkeypatch)
    disk = _HeldDisk()
    terminal = io.StringIO()
    console = _held_tee(terminal)
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    monkeypatch.setattr(ui._CaptureSink, "write", disk(ui._CaptureSink.write))
    printed = threading.Event()

    async def the_loop() -> None:
        console.print("line 0")
        assert await asyncio.to_thread(disk.entered.wait, UNTIL_WITHIN_S)
        for n in range(1, held + 3):
            console.print(f"line {n}")
        printed.set()

    try:
        with ui.writing():
            loop_thread = threading.Thread(target=lambda: asyncio.run(the_loop()), daemon=True)
            loop_thread.start()
            came_back = printed.wait(UNTIL_WITHIN_S)  # the disk holds until it is let go
            disk.let_go.set()
            loop_thread.join(UNTIL_WITHIN_S)
    finally:
        disk.let_go.set()
        capture.close()
    assert came_back, "the run's loop waited on the disk terminal.txt is on"
    assert terminal.getvalue().splitlines() == [
        *("line 0", "line 1", "line 2"),
        ui.DROPPED_FOR_THE_DISK.format(count=2),
    ]


def test_a_slow_disk_under_terminal_txt_is_not_taken_for_a_held_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A print's job on the writer's thread is the terminal's write and then the file's copy, and
    `holding()` timed the job, so a copy into `terminal.txt` on a slow disk read as a terminal
    holding a write: past `END_WRITES_S` with a backlog the end gave up on a terminal that took
    every write at once, and `main` would have left by `os._exit` with the verdict unwritten.
    Only the terminal's own write is timed now. Stand-in for the slow disk: `_CaptureSink.write`
    waits two `HELD_WRITE_S`, the one thing that moves the writer's clock, so no machine slow to
    render a line is taken for a terminal either; shortened, eight lines held, `END_WRITES_S` two
    `HELD_WRITE_S`."""
    import asyncio

    held = 8
    now = [0.0]
    monkeypatch.setitem(ui.TerminalWriter.__init__.__kwdefaults__, "clock", lambda: now[0])
    monkeypatch.setitem(ui.TerminalWriter.__init__.__kwdefaults__, "held", held)
    monkeypatch.setattr(ui, "END_WRITES_S", 2 * ui.HELD_WRITE_S)
    _writer_let_go(monkeypatch)
    real_write = ui._CaptureSink.write

    def slow_write(self: ui._CaptureSink, text: str) -> int:
        now[0] += ui.HELD_WRITE_S * 2
        time.sleep(ui.HELD_WRITE_S * 2)
        return real_write(self, text)

    terminal = io.StringIO()
    console = _held_tee(terminal)
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    monkeypatch.setattr(ui._CaptureSink, "write", slow_write)

    async def the_loop() -> None:
        for n in range(2 * held):
            console.print(f"line {n}")

    try:
        with ui.writing():
            asyncio.run(the_loop())
            console.print("SUCCESS: the door is open")
        stuck = ui.terminal_stuck()
    finally:
        monkeypatch.setattr(ui._CaptureSink, "write", real_write)
        capture.close()
    assert not stuck, (
        "the end gave up on a terminal that took every write at once, for a slow terminal.txt "
        f"(the verdict on the terminal: {'SUCCESS' in terminal.getvalue()})"
    )
    assert terminal.getvalue().splitlines()[-1] == "SUCCESS: the door is open"


@pytest.mark.parametrize("command", ["crashed", "ended"])
def test_a_ctrl_c_during_the_ends_wait_never_replaces_what_the_command_raised(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C during the end's wait was raised in place of what the command was raising: a
    crash left as an interrupt, `^C` in `terminal.txt` where its own line belonged
    (`roboglot.cli._terminal_record`), and 130 where the crash's 1 did. What the command raised
    is its outcome now, and a press during the end's wait is raised only where it raised
    nothing, as before."""
    from tests.support import HeldTerminal

    monkeypatch.setattr(ui, "END_WRITES_S", 2 * ui.HELD_WRITE_S)
    _writer_let_go(monkeypatch)
    real_drain = ui.TerminalWriter.drain
    calls: list[float] = []

    def drain(self: ui.TerminalWriter, timeout_s: float) -> bool:
        calls.append(timeout_s)
        if len(calls) == 1:
            raise KeyboardInterrupt  # a Ctrl-C as the end's wait begins
        return real_drain(self, timeout_s)

    monkeypatch.setattr(ui.TerminalWriter, "drain", drain)
    terminal = HeldTerminal()
    console = _held_tee(terminal)
    expected: type[BaseException] = RuntimeError if command == "crashed" else KeyboardInterrupt
    raised: BaseException | None = None
    try:
        with ui.writing():
            console.print("the line the terminal is holding")
            if command == "crashed":
                raise RuntimeError("planted")
    except BaseException as e:  # caught here: an interrupt let out ends the whole session
        raised = e
    finally:
        terminal.release()
    assert calls, "the end never waited"
    assert isinstance(raised, expected), (
        f"the command {command}, and {type(raised).__name__} left the end of it: {raised!r}"
    )


def test_a_status_line_leaves_exactly_the_line_the_run_printed(tmp_path: Path) -> None:
    """Rich puts two things on a terminal around a live region that mean nothing in a file.
    Every refresh prints a bare `Control`, and `Live.stop` asks for a trailing blank line
    through `console.line()` and then erases it again with a cursor control that never goes
    through `print`. Following either into the file would cost a blank line and a spinner
    frame for every prompt, every pause and every status that was ever up."""
    console, _ = tee(force_terminal=True)
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    with ui.RunStatus(console) as status:
        status._status._live.refresh()
        console.print("a line of narration")
        with status.paused():
            pass
    capture.close()
    out = saved(tmp_path)
    assert out == "a line of narration\n"
    assert "starting" not in out, "the spinner's own text is not a line the run printed"
    assert "\x1b" not in out, "nor are the codes it was drawn with"


def test_a_live_region_frame_puts_nothing_in_the_file(tmp_path: Path) -> None:
    """A frame draws nothing off a terminal anyway, and a file is never a terminal."""
    console, _ = tee(force_terminal=True)
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    console.print(Control())
    console.print(Control.show_cursor(False))
    capture.close()
    assert saved(tmp_path) == ""


def test_the_blank_lines_in_the_file_are_the_ones_the_run_asked_for(tmp_path: Path) -> None:
    """`print` is Roboglot talking and `line` is Rich tidying up after its own live region."""
    console, buf = tee()
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    console.print("kept")
    console.line(2)
    capture.close()
    assert buf.getvalue() == "kept\n\n\n"
    assert saved(tmp_path) == "kept\n"


def test_a_note_reaches_the_file_and_never_the_terminal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What you typed at a prompt is echoed by the terminal itself, so Roboglot never prints it
    and a tee cannot see it. Without this the file would hold every question and no answer."""
    console, buf = tee()
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    console.print("place the arm on the table")
    ui.note("[y/N] y")
    capture.close()
    assert buf.getvalue() == "place the arm on the table\n"
    assert capsys.readouterr() == ("", "")
    assert saved(tmp_path) == "place the arm on the table\n[y/N] y\n"


def test_attaching_carries_the_buffer_in_with_the_header_first(tmp_path: Path) -> None:
    """The first thing a run prints is its header and the first thing a bad flag prints is an
    error, and neither of them has a run directory to go in yet."""
    console, _ = tee()
    capture = ui.begin_capture(header=("$ roboglot run find-and-kick", ""))
    console.print("before there was anywhere to put it")
    assert capture.path is None
    assert list(tmp_path.iterdir()) == []
    assert capture.attach(tmp_path) == tmp_path / "terminal.txt"
    console.print("and after")
    capture.close()
    assert saved(tmp_path) == (
        "$ roboglot run find-and-kick\n\nbefore there was anywhere to put it\nand after\n"
    )


def test_a_run_that_never_got_a_directory_leaves_nothing_behind(tmp_path: Path) -> None:
    """A command refused on a bad flag has printed a sentence and made no run. It must not
    leave a directory, or a file in somebody else's."""
    console, buf = tee()
    capture = ui.begin_capture(header=("$ roboglot run --robot nonsense",))
    console.print("error: no adapter called nonsense")
    capture.close()
    assert capture.path is None
    assert list(tmp_path.iterdir()) == []
    assert buf.getvalue() == "error: no adapter called nonsense\n"


def test_the_file_wears_the_glyphs_the_screen_wore(tmp_path: Path) -> None:
    """The sink's `encoding` is set to the source console's on every forward, and that is the
    whole of how this works: Rich reads `ascii_only` off that attribute and nothing else. A
    run redirected on a Windows codepage draws an ASCII box, and so does its saved terminal.

    The file is compared against the screen rather than against a box drawn here, because
    which box a screen gets is the operating system's answer and not this test's: Rich swaps
    the rounded corners for square ones on a legacy Windows console, so a corner written into
    the assertion passes on the machine it was written on and fails on the other two. What is
    being claimed is that the two agree, so that is what is asserted."""
    for encoding, mark, ascii_only in (("cp1252", "+", True), ("utf-8", "✓", False)):
        raw = io.BytesIO()
        console = ui.TeeConsole(
            file=io.TextIOWrapper(raw, encoding=encoding, errors="replace"),
            width=70,
            theme=ui.THEME,
            highlight=False,
            emoji=False,
        )
        run_dir = tmp_path / encoding
        run_dir.mkdir()
        capture = ui.begin_capture()
        capture.attach(run_dir)
        console.print(ui.verdict("success", "kicked it"))
        console.file.flush()
        capture.close()
        out = saved(run_dir)
        screen = raw.getvalue().decode(encoding, "replace")
        # the corner each of them drew, which is the glyph claim. Not the whole line: the
        # capture resolves its own width from the console it was opened against, so the two
        # boxes are the same drawing at two widths.
        assert out.splitlines()[0][0] == screen.splitlines()[0][0], encoding
        assert set(out.splitlines()[0]) == set(screen.splitlines()[0]), encoding
        assert f"{mark} SUCCESS" in out, encoding
        assert out.isascii() is ascii_only, encoding


def test_the_screen_keeps_its_colour_and_the_file_carries_none(tmp_path: Path) -> None:
    """The capture console is a plain one with no colour system, so a style is a pass-through
    rather than an escape code somebody has to strip to read the file."""
    console, buf = tee(60, force_terminal=True)
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    console.print(ui.verdict("success", "kicked it"))
    capture.close()
    assert "\x1b[32m" in buf.getvalue(), "green on the terminal it was drawn for"
    out = saved(tmp_path)
    assert "SUCCESS" in out and "kicked it" in out
    assert "\x1b" not in out


ESCAPED = "\x1b[2Jthe ball is \x1b[31mbehind\x1b[0m the sofa"
"""A goal somebody typed, or a line of a `.glot` fetched off the internet. `ESC[2J` clears
the screen of whoever cats the file and `ESC[31m` repaints the rest of it red."""


def test_an_escape_sequence_drives_the_terminal_and_never_the_file(tmp_path: Path) -> None:
    """The text is not ours. Rich strips its own small set on the way out and ESC has never
    been in it, so an escape that arrived inside a string rather than from a style reached
    both ends, and the screen obeyed it. Neither end obeys it now: the screen shows it
    written out (`TeeConsole`), and the file drops it."""
    console, buf = tee()
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    console.print(ESCAPED)
    capture.close()
    assert buf.getvalue() == f"{ui.printable(ESCAPED)}\n", "the screen sees it, written out"
    out = saved(tmp_path)
    assert "\x1b" not in out
    assert out == "[2Jthe ball is [31mbehind[0m the sofa\n", "inert, and still readable"


def test_the_other_characters_that_drive_a_terminal_are_dropped_too(tmp_path: Path) -> None:
    """A bell, a carriage return, a window title and a delete. Rich's own set covers the
    bell and the carriage return before either end sees them; the ESC and the DEL are this
    file's to take out, and the screen's to write out (`TeeConsole`)."""
    said = "\x07the arm stalled\x7f\r\x1b]0;Roboglot owns your title bar\x07 at 0.3 rad"
    console, buf = tee()
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    console.print(said)
    capture.close()
    assert "\x1b" not in buf.getvalue() and "\x7f" not in buf.getvalue()
    assert "\\x1b]0;" in buf.getvalue() and "\\x7f" in buf.getvalue()
    out = saved(tmp_path)
    for control in ("\x07", "\r", "\x1b", "\x7f"):
        assert control not in out, repr(control)
    assert out == "the arm stalled]0;Roboglot owns your title bar at 0.3 rad\n"


def test_the_file_keeps_nothing_the_screen_writes_out(tmp_path: Path) -> None:
    """The screen writes out one table (`ui.ACTS`), and the file dropped only C0 and DEL of it: a
    one-character CSI, a line separator, a bidi override and isolate and a lone surrogate reached
    `terminal.txt` as they came, by every door the screen's filter alone covers, and a reader who
    `cat`s it got the override reordering the line. The file drops the whole table now, its line
    breaks kept."""
    said = (
        "walked 0.2 m \x9b2J\N{RIGHT-TO-LEFT OVERRIDE}done\N{LEFT-TO-RIGHT ISOLATE}x"
        f"\N{LINE SEPARATOR}y{chr(0xD800)}z\nsecond"
    )
    console, buf = tee()
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    console.print(said, markup=False)
    capture.close()
    assert "\\x9b2J\\u202edone\\u2066x\\u2028y\\ud800z" in buf.getvalue(), "the screen's"
    assert saved(tmp_path) == "walked 0.2 m 2Jdonexyz\nsecond\n"


def test_tab_and_newline_are_layout_and_are_kept(tmp_path: Path) -> None:
    """The two a reader wants and no terminal obeys. A tab seldom reaches the file as a tab,
    because Rich expands one into its columns while it renders, so the filter itself is the
    only place that half of the rule can be read."""
    assert ui._printable("posture\tstanding\nballs\t1\n") == "posture\tstanding\nballs\t1\n"
    assert ui._printable("\x00\x07\r\x1b\x7f") == "", "and none of the rest of C0"
    console, _ = tee()
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    console.print("state: posture=standing\nballs seen: 1")
    capture.close()
    assert saved(tmp_path) == "state: posture=standing\nballs seen: 1\n"


def test_a_file_that_cannot_be_written_costs_the_terminal_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The capture is a copy of what happened. Losing it is worth a line in nobody's run, so
    the first failure disables it and is remembered instead of raised."""
    console, buf = tee()
    capture = ui.begin_capture()

    def boom(_text: str) -> int:
        raise OSError("the disk went away")

    monkeypatch.setattr(capture._sink, "write", boom)
    console.print("the run goes on")
    console.print("and on")
    assert buf.getvalue() == "the run goes on\nand on\n"
    assert capture.broken == "OSError: the disk went away"
    assert capture.attach(tmp_path) is None
    assert list(tmp_path.iterdir()) == [], "a capture that broke leaves no half a file"


def test_a_capture_that_broke_says_where_it_stopped_in_the_file_and_on_the_screen(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capture that stops forwarding leaves a file that stops, which reads exactly like a
    run that stopped there. That is a wrong answer to the only question the file exists to
    answer, so the truncation is written where it will be read and said once on the screen
    while somebody is still standing in front of it."""
    console, buf = tee()
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    console.print("the last line anybody saw")
    writing = capture._sink.write
    to_lose = [1]

    def the_disk_goes_away(text: str) -> int:
        # one write, because what breaks a capture is between it and the file: a render that
        # raised, a codec, a disk that came back. The handle close() writes through still works
        if to_lose:
            to_lose.pop()
            raise OSError("the disk went away")
        return writing(text)

    monkeypatch.setattr(capture._sink, "write", the_disk_goes_away)
    console.print("and the one after it")
    console.print("and the one after that")
    assert capture.broken == "OSError: the disk went away"
    capture.close()

    assert buf.getvalue() == (
        "the last line anybody saw\nand the one after it\nand the one after that\n"
    ), "a file that cannot be written still costs the terminal nothing"
    assert saved(tmp_path) == (
        "the last line anybody saw\n\n(the terminal log stops here: OSError: the disk went away)\n"
    )
    err = capsys.readouterr().err
    assert err.count("terminal.txt is not the whole session") == 1, "once, not once a line"
    assert "OSError: the disk went away" in err


def test_a_capture_that_ran_to_the_end_says_nothing_about_itself(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The line and the warning are how a short file tells you it is short. A whole one that
    carried either would teach a reader to ignore both."""
    console, _ = tee()
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    console.print("the whole session")
    capture.close()
    assert capture.broken is None
    assert saved(tmp_path) == "the whole session\n"
    assert capsys.readouterr() == ("", "")


def test_configure_leaves_an_open_capture_capturing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--no-color` rebuilds both consoles in the middle of a command that has already
    printed. The capture survives it because it is looked up at print time rather than held
    by the console, and the new pair forwards into it exactly as the old pair did."""
    capture = ui.begin_capture()
    capture.attach(tmp_path)
    ui.console.print("before")
    ui.configure(no_color=True)
    ui.console.print("after")
    ui.configure()
    capture.close()
    capsys.readouterr()
    assert saved(tmp_path) == "before\nafter\n"


def test_what_the_loggers_said_is_part_of_what_you_saw(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A warning from the camera or the transport is on the screen and belongs in the file
    with everything else that was, which it gets for free by going through `err_console`."""
    import logging

    capture = ui.begin_capture()
    capture.attach(tmp_path)
    ui.install_logging()
    roboglot_log = logging.getLogger("roboglot")
    try:
        logging.getLogger("roboglot.transport").warning("the camera stopped answering")
    finally:
        for handler in list(roboglot_log.handlers):
            roboglot_log.removeHandler(handler)
    capture.close()
    capsys.readouterr()
    assert "the camera stopped answering" in saved(tmp_path)
