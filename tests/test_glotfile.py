"""The .glot contract: parses what it should, refuses what it must, schema stays in sync."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from roboglot.glotfile.parser import (
    GlotParseError,
    list_bundled_tasks,
    load_glot,
    parse_glot_text,
    resolve_glot_path,
)
from roboglot.glotfile.schema import GLOT_SPEC_VERSION, json_schema

from .conftest import TASKS

VALID = """\
---
glot: 0
name: t
description: d
verbs:
  allow: [quack]
success: [x]
---
# Task
Do it.
"""


@pytest.mark.parametrize("path", sorted(TASKS.glob("*.glot")), ids=lambda p: p.stem)
def test_starter_task_files_parse(path: Path) -> None:
    glot = load_glot(str(path))
    assert glot.name == path.stem
    assert glot.body.strip().startswith("# Task")
    assert glot.frontmatter.learned_verbs == []


def test_bundled_list() -> None:
    assert {p.stem for p in list_bundled_tasks()} == {
        "hello-world",
        "find-and-kick",
        "patrol-and-quack",
        "follow-me",
        "fetch",
        "team-hello",
        "open-duck-scout",
        "open-duck-lookout",
        "microduck-lookout",
        "microduck-watch",
        "xlerobot-lookout",
        "alohamini-lookout",
        "toddlerbot-lookout",
        "lerobot-lookout",
        "arm-grip-check",
        "rosarm-lookout",
    }


def test_resolve_by_bundled_name() -> None:
    assert resolve_glot_path("hello-world").name == "hello-world.glot"
    assert resolve_glot_path("hello-world.glot").name == "hello-world.glot"
    with pytest.raises(GlotParseError):
        resolve_glot_path("no-such-duck")


@pytest.mark.parametrize(
    "name", ["notes.txt", "notes.yaml", "notes", "notes.glot.txt", "notes.glot.", "notes.glot "]
)
def test_a_task_is_read_only_from_a_file_named_as_one_and_the_refusal_never_says_if_it_is_there(
    name: str, tmp_path: Path
) -> None:
    """`load_glot` read any file that existed, whatever its name, so whoever gave it a path, an
    MCP client steered by text it read among them, could have Roboglot read any file its user
    can, and learn from the refusal whether one was there. The owner decided only a task file
    is read (B12). A file holding a valid task under another name is refused, in the same words
    as a path where nothing is, and a trailing dot or space, which Windows drops when it opens a
    file, does not make a name a task file's."""
    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    there = tmp_path / "there"
    there.mkdir()
    (there / "notes.glot").write_text(VALID, encoding="utf-8")
    if name.rstrip(". ") == name:
        (there / name).write_text(VALID, encoding="utf-8")
    refusals = []
    for folder in (there, tmp_path / "nowhere"):
        with pytest.raises(GlotParseError) as caught:
            load_glot(str(folder / name))
        refusals.append(caught.value.reason)
    assert refusals == [NOT_A_TASK_FILE, NOT_A_TASK_FILE], refusals


@pytest.mark.parametrize("name", ["t.glot", "T.GLOT", "t.Glot", "t.task", "t.brief"])
def test_a_task_file_loads_whatever_the_case_of_its_ending(name: str, tmp_path: Path) -> None:
    """The three endings a task file may have are matched in any case, as Windows matches a
    name, so the rule that refuses every other file refuses no task file somebody saved as
    `T.GLOT`."""
    (tmp_path / name).write_text(VALID, encoding="utf-8")
    assert load_glot(str(tmp_path / name)).name == "t"


def test_a_folder_named_as_a_task_file_is_refused_as_no_task_file(tmp_path: Path) -> None:
    """A folder is never a task, whatever it is called, and its refusal is the one a file of any
    other name gets."""
    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    (tmp_path / "x.glot").mkdir()
    with pytest.raises(GlotParseError) as caught:
        load_glot(str(tmp_path / "x.glot"))
    assert caught.value.reason == NOT_A_TASK_FILE


def test_a_link_named_as_a_task_file_is_read_only_when_it_leads_to_one(tmp_path: Path) -> None:
    """A name is all the first check reads, so a link named `x.glot` that leads to any other file
    would have read that file. What the link leads to is judged by its own name as well: a link
    to a task file loads, and one to anything else is refused as that file itself would be."""
    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    (tmp_path / "notes.txt").write_text(VALID, encoding="utf-8")
    (tmp_path / "real.glot").write_text(VALID, encoding="utf-8")
    try:
        (tmp_path / "x.glot").symlink_to(tmp_path / "notes.txt")
        (tmp_path / "y.glot").symlink_to(tmp_path / "real.glot")
    except OSError as e:  # Windows makes links only in developer mode or as an administrator
        pytest.skip(f"this account cannot make a link: {e}")
    with pytest.raises(GlotParseError) as caught:
        load_glot(str(tmp_path / "x.glot"))
    assert caught.value.reason == NOT_A_TASK_FILE
    assert load_glot(str(tmp_path / "y.glot")).name == "t"


@pytest.mark.skipif(sys.platform != "win32", reason="junctions and streams are Windows'")
def test_a_junction_or_a_stream_named_as_a_task_file_is_refused(tmp_path: Path) -> None:
    """Windows has two more ways for a path that ends in `.glot` to lead somewhere else: a
    junction, which any account can make and which leads to a folder, and a stream inside a
    file, `notes.txt:x.glot`, which is not a file at all. Both are refused as no task file."""
    import _winapi  # type: ignore[import-not-found,unused-ignore]

    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    (tmp_path / "inside").mkdir()
    (tmp_path / "inside" / "t.glot").write_text(VALID, encoding="utf-8")
    _winapi.CreateJunction(str(tmp_path / "inside"), str(tmp_path / "j.glot"))
    (tmp_path / "notes.txt").write_text("not a task", encoding="utf-8")
    with open(tmp_path / "notes.txt:x.glot", "w", encoding="utf-8") as stream:
        stream.write(VALID)
    for path in (tmp_path / "j.glot", tmp_path / "notes.txt:x.glot"):
        with pytest.raises(GlotParseError) as caught:
            load_glot(str(path))
        assert caught.value.reason == NOT_A_TASK_FILE, path
    # through the junction, a task file is still read
    assert load_glot(str(tmp_path / "j.glot" / "t.glot")).name == "t"


def test_a_bundled_name_loads_the_bundled_task_and_never_a_file_of_that_name_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bundled task's name loads as it always did. A file of that very name in the folder a
    command starts from, which is no task file's name, was read in its place; it is never
    opened now."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hello-world").write_text("not a task", encoding="utf-8")
    assert load_glot("hello-world").name == "hello-world"


KELVIN_TASK = "x.tas" + chr(0x212A)
"""A name that ends in `.tas` and U+212A KELVIN SIGN, which `str.lower()` turns into a `k`."""


def _said(path: Path | str) -> str:
    """What loading `path` says, its refusal's reason, or LOADED."""
    try:
        load_glot(str(path))
    except GlotParseError as e:
        return e.reason
    return "LOADED"


def _touched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every path anything asks the system about from now on, through `os.stat`, `os.lstat` or
    `io.open`, each still answered by the real call."""
    import io
    import os

    seen: list[str] = []
    for module, name in ((os, "stat"), (os, "lstat"), (io, "open")):
        real = getattr(module, name)

        def spy(path: object, *a: object, _real: object = real, **k: object) -> object:
            seen.append(str(path))
            return _real(path, *a, **k)  # type: ignore[operator]

        monkeypatch.setattr(module, name, spy)
    return seen


def test_every_path_that_leads_to_no_task_file_is_refused_in_the_same_line(
    tmp_path: Path,
) -> None:
    """A path named as a task file that led nowhere said `file not found`, and one that led to a
    folder, or through a link to a file of another name, said `not a task file`: the refusal
    told whether a folder named `x.glot` was there, and whether the file a link names exists.
    The owner's rule is that a refusal never says whether anything is at a path, so every one
    of them says the one line, a dangling link among them."""
    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    (tmp_path / "x.glot").mkdir()
    (tmp_path / "notes.txt").write_text(VALID, encoding="utf-8")
    said = {
        "a folder": _said(tmp_path / "x.glot"),
        "nothing": _said(tmp_path / "nowhere" / "x.glot"),
        "nothing beside it": _said(tmp_path / "y.glot"),
    }
    try:
        (tmp_path / "a.glot").symlink_to(tmp_path / "notes.txt")
        (tmp_path / "b.glot").symlink_to(tmp_path / "nowhere" / "notes.txt")
        said |= {"a link to a file": _said(tmp_path / "a.glot")}
        said |= {"a dangling link": _said(tmp_path / "b.glot")}
    except OSError:  # Windows makes links only in developer mode or as an administrator
        pass
    assert set(said.values()) == {NOT_A_TASK_FILE}, said


@pytest.mark.parametrize(
    "error", ["EACCES", "ENOTDIR", "ENAMETOOLONG", "ELOOP", "EIO"], ids=lambda e: e
)
def test_a_path_the_system_will_not_judge_is_refused_in_the_same_line(
    error: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Path.is_file()` swallows only a few of the errors a lookup can end in. A path through a
    folder the user may not search, `/root/x.glot` on Linux, raised `PermissionError` out of the
    loader, so a command ended in a traceback and the MCP tool in a bare error, where a missing
    folder got a refusal: the answer said the folder was there. Every error of the lookup is
    the one line now. Stand-in: `Path.stat` raising, for paths under one folder, the error the
    system gives there."""
    import errno

    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    locked = tmp_path / "locked"
    real_stat = Path.stat

    def stat(self: Path, *a: object, **k: object) -> object:
        if str(self).startswith(str(locked)):
            code = getattr(errno, error)
            raise OSError(code, os.strerror(code), str(self))
        return real_stat(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "stat", stat)
    assert _said(locked / "x.glot") == NOT_A_TASK_FILE
    assert _said(tmp_path / "nowhere" / "x.glot") == NOT_A_TASK_FILE


def test_a_task_file_the_system_will_not_let_be_read_is_refused_in_the_same_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task file that is there and that the user may not read ended in a traceback naming
    `Permission denied` when it was read, unlike a path where nothing is. Stand-in: `read_text`
    raising for that one file the error a file without read permission gives."""
    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    task = tmp_path / "t.glot"
    task.write_text(VALID, encoding="utf-8")
    real_read = Path.read_text

    def read_text(self: Path, *a: object, **k: object) -> str:
        if self.name == "t.glot":
            raise PermissionError(13, "Permission denied", str(self))
        return real_read(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", read_text)
    assert _said(task) == NOT_A_TASK_FILE


def test_a_dot_dot_after_a_named_part_is_refused_by_name_before_anything_is_touched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Linux and macOS the system looks up every part before a `..`, so `there/../t.glot`
    loaded where `there` is a folder and was not found where nothing is: with any task file
    whose path is known, a bundled one among them, a client could ask whether any folder
    exists. A `..` after a named part is refused by its name now, on every platform, before
    anything at the path is asked about. A leading `..`, from the folder a command starts in,
    still loads."""
    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    (tmp_path / "t.glot").write_text(VALID, encoding="utf-8")
    (tmp_path / "there").mkdir()
    (tmp_path / "start").mkdir()
    monkeypatch.chdir(tmp_path / "start")
    assert _said("../t.glot") == "LOADED"
    touched = _touched(monkeypatch)
    for path in (
        tmp_path / "there" / ".." / "t.glot",
        tmp_path / "nowhere" / ".." / "t.glot",
        f"x/../../{tmp_path.name}/t.glot",
        "x/../../../hello-world",
    ):
        assert _said(path) == NOT_A_TASK_FILE, path
    assert touched == [], touched


@pytest.mark.skipif(sys.platform == "win32", reason="Win32 folds `..` by text before any lookup")
def test_dot_dot_through_a_folder_is_answered_alike_whether_the_folder_is_there(
    tmp_path: Path,
) -> None:
    """The lookup itself on Linux and macOS, where the kernel walks into `there` before the
    `..`: a folder that is there and one that is not are answered alike."""
    (tmp_path / "t.glot").write_text(VALID, encoding="utf-8")
    (tmp_path / "there").mkdir()
    there = _said(tmp_path / "there" / ".." / "t.glot")
    nowhere = _said(tmp_path / "nowhere" / ".." / "t.glot")
    assert there == nowhere, f"a folder there: {there!r}; nothing there: {nowhere!r}"


def test_a_name_ending_in_a_kelvin_sign_is_no_task_file(tmp_path: Path) -> None:
    """The ending was matched with `str.lower()`, which turns U+212A KELVIN SIGN into an ASCII
    `k`, so `x.tas\\u212a` passed as `.task`, though NTFS, ext4 and APFS keep it apart from
    `x.task`: a file whose name does not end in `.task` was read as a task. The ending is
    matched in ASCII case only."""
    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    odd = tmp_path / KELVIN_TASK
    odd.write_text(VALID, encoding="utf-8")
    assert _said(odd) == NOT_A_TASK_FILE


def test_a_name_the_system_refuses_in_the_bundled_lookup_is_refused_in_the_same_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name with no task ending is looked up as `<bundled>/<name>.glot`, and a name of 300
    characters is one part too long for ext4 and APFS, whose `ENAMETOOLONG` `is_file()`
    raises: the command ended in a traceback naming the bundled folder. Stand-in: `Path.stat`
    raising that error for such a name, as Linux does."""
    import errno

    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    real_stat = Path.stat

    def stat(self: Path, *a: object, **k: object) -> object:
        if self.name.startswith("a" * 300):
            raise OSError(errno.ENAMETOOLONG, "File name too long", str(self))
        return real_stat(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "stat", stat)
    assert _said("a" * 300) == NOT_A_TASK_FILE


@pytest.mark.skipif(sys.platform == "win32", reason="NTFS answers a long name as not found")
def test_a_long_name_with_no_task_ending_is_refused_in_the_one_line() -> None:
    """The same, for real, on a file system whose names stop at 255 bytes."""
    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    assert _said("a" * 300) == NOT_A_TASK_FILE


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' devices and its device namespace")
@pytest.mark.parametrize(
    "path",
    [
        "NUL",
        "NUL.glot",
        "nul.GLOT",
        "NUL .glot",
        "NUL.tar.glot",
        "sub/NUL.glot",
        "\\\\.\\NUL",
        "//./NUL",
        "\\\\.\\nul.glot",
        "\\\\?\\GLOBALROOT\\Device\\Null",
        "\\\\?\\GLOBALROOT\\Device\\Null.glot",
        "\\??\\NUL.glot",
    ],
)
def test_a_windows_device_is_refused_by_name_before_anything_is_touched(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows opens a device for any name reserved to one, with an ending or without, and for
    any path in its device namespace, and a stat opens what it names: a task file's path or a
    bundled name could reach a serial port. Such a path is refused by its name now, before the
    system is asked about it. Only the null device is named here: a real arm may be on a
    serial port of this machine."""
    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    touched = _touched(monkeypatch)
    assert _said(path) == NOT_A_TASK_FILE
    assert touched == [], touched


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' \\\\?\\ prefix")
def test_a_task_file_by_its_long_path_prefix_still_loads(tmp_path: Path) -> None:
    """`\\\\?\\` followed by a drive letter's path is a file's path written so Windows skips its
    folding, not a device, and a task file named that way loads as before."""
    (tmp_path / "t.glot").write_text(VALID, encoding="utf-8")
    assert _said("\\\\?\\" + str(tmp_path.resolve() / "t.glot")) == "LOADED"


def test_a_task_file_given_as_a_path_object_loads_as_its_text_does(tmp_path: Path) -> None:
    """The Windows refusals by name read the path as text, and a `Path`, which the loader took
    before and callers still pass, met `str.replace` as `Path.replace` and raised a TypeError on
    Windows. This loads one each way and refuses one, so the rule failing on a `Path` shows."""
    (tmp_path / "t.glot").write_text(VALID, encoding="utf-8")
    assert load_glot(tmp_path / "t.glot").name == load_glot(str(tmp_path / "t.glot")).name
    with pytest.raises(GlotParseError, match="no task file to read there"):
        load_glot(tmp_path / "notes" / ".." / "t.glot")


@pytest.mark.parametrize(
    ("name", "ok"),
    [
        ("mine.glot", True),
        ("Mine.TASK", True),
        ("notes.txt", False),
        ("notes.txt:x.glot", False),
        ("x.glot.", False),
        (KELVIN_TASK, False),
        ("NUL.glot", False),
        ("NULL.glot", True),
        ("dir/x.glot", False),
        ("dir\\x.glot", False),
    ],
)
def test_an_upload_name_is_held_to_the_rule_of_a_path(name: str, ok: bool) -> None:
    """The page saves an upload under its own name, so a name the rule refuses, a stream such
    as `notes.txt:x.glot` among them, would have been written somewhere else than a task file.
    `upload_name_refused` says which names the page turns away before it writes anything."""
    from roboglot.glotfile.parser import upload_name_refused

    assert upload_name_refused(name) is not ok


def test_leading_comments_allowed() -> None:
    glot = parse_glot_text("# a comment\n\n# another\n" + VALID)
    assert glot.name == "t"


@pytest.mark.parametrize("starter", ["hello-world", "fetch"])
def test_a_task_file_saved_with_a_byte_order_mark_is_read_like_one_without(
    starter: str, tmp_path: Path
) -> None:
    """Notepad can save UTF-8 with a byte-order mark, and every way into a `.glot` refused a file
    saved so as missing its frontmatter: the mark decoded to a character in front of the first
    line, and the fence check never got past it. hello-world opens on its fence and fetch on
    comment lines, so the mark lands in front of both shapes a file may open with."""
    from typer.testing import CliRunner

    from roboglot.cli import app
    from roboglot.mcp_server import build_server
    from roboglot.transport.mock import MockTransport

    plain = TASKS / f"{starter}.glot"
    marked = tmp_path / plain.name
    marked.write_bytes(b"\xef\xbb\xbf" + plain.read_bytes())
    want = load_glot(str(plain))

    parsed = parse_glot_text("\ufeff" + plain.read_text(encoding="utf-8"))
    loaded = load_glot(str(marked))
    for got in (parsed, loaded):
        assert (got.frontmatter, got.body) == (want.frontmatter, want.body)

    checked = CliRunner().invoke(app, ["validate", str(marked)])
    assert checked.exit_code == 0, checked.output

    # what `robot_load_glotfile` calls
    _server, session = build_server(MockTransport(), memory=False)
    adopted = session.load(str(marked))
    assert adopted["ok"], adopted
    assert adopted["instructions"] == want.body


def test_a_task_file_that_is_not_utf8_is_refused_in_a_sentence_wherever_it_is_read(
    tmp_path: Path,
) -> None:
    """Windows PowerShell 5.1 saves UTF-16 with `>`, and every way into a `.glot` read such a file
    into a UnicodeDecodeError traceback, `roboglot validate` and what `robot_load_glotfile` calls
    among them. The one place that opens a file refuses it now as a task file it cannot read,
    which every caller already says in a sentence, and says what to do."""
    from typer.testing import CliRunner

    from roboglot.cli import app
    from roboglot.mcp_server import build_server
    from roboglot.transport.mock import MockTransport

    wide = tmp_path / "hello-world.glot"
    wide.write_bytes((TASKS / "hello-world.glot").read_text(encoding="utf-8").encode("utf-16"))
    with pytest.raises(GlotParseError, match="saved as UTF-16"):
        load_glot(str(wide))
    checked = CliRunner().invoke(app, ["validate", str(wide)])
    assert checked.exit_code == 1 and isinstance(checked.exception, SystemExit), checked.exception
    assert "saved as UTF-16" in " ".join(checked.output.split()), checked.output
    _server, session = build_server(MockTransport(), memory=False)
    adopted = session.load(str(wide))
    assert not adopted["ok"] and "saved as UTF-16" in adopted["error"], adopted

    latin = tmp_path / "latin.glot"
    latin.write_bytes("---\nname: caf\u00e9\n---\n".encode("latin-1"))
    with pytest.raises(GlotParseError, match="not UTF-8"):
        load_glot(str(latin))


def test_machine_enforced_abort_conditions() -> None:
    glot = load_glot(str(TASKS / "find-and-kick.glot"))
    fm = glot.frontmatter
    assert fm.battery_abort_percent == 15
    assert fm.repeat_failure_abort == 3
    assert fm.advisory_abort_conditions == []


def test_advisory_abort_conditions_pass_through() -> None:
    text = VALID.replace(
        "success: [x]", "success: [x]\nabort_when: [the cat appears, Battery below 20%]"
    )
    fm = parse_glot_text(text).frontmatter
    assert fm.battery_abort_percent == 20
    assert fm.repeat_failure_abort is None
    assert fm.advisory_abort_conditions == ["the cat appears"]


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        (lambda s: s.replace("---\nglot", "glot", 1), "missing frontmatter"),
        (lambda s: s.replace("---\n# Task", "# Task"), "unterminated"),
        # one past the newest, so a new spec version needs no edit here
        (lambda s: s.replace("glot: 0", f"glot: {GLOT_SPEC_VERSION + 1}"), "glot"),
        (lambda s: s.replace("success: [x]", "success: [x]\nrequires: [quack]"), "needs glot: 1"),
        (lambda s: s.replace("name: t", "name: Not A Slug"), "name"),
        (lambda s: s.replace("success: [x]", "success: [x]\nbogus: 1"), "bogus"),
        (lambda s: s.replace("allow: [quack]", "allow: [quack]\n  confirm: [kick]"), "not allowed"),
        (lambda s: s.replace("allow: [quack]", "allow: []"), "allow"),
        (lambda s: s.replace("allow: [quack]", "allow: [quack, quack]"), "duplicate"),
        (lambda s: s.replace("# Task\nDo it.\n", ""), "body is empty"),
        (
            lambda s: s.replace("success: [x]", "success: [x]\nbudgets:\n  max_steps: 0"),
            "max_steps",
        ),
        (lambda s: s.replace("glot: 0", "glot: [0"), "YAML"),
    ],
)
def test_invalid_task_files_fail_fast(mutation, needle: str) -> None:
    with pytest.raises(GlotParseError) as exc:
        parse_glot_text(mutation(VALID), path="x.glot")
    assert needle.lower() in str(exc.value).lower()
    assert "x.glot" in str(exc.value)


def test_schema_json_in_sync() -> None:
    on_disk = json.loads(
        (Path("roboglot") / "glotfile" / "schema.json").read_text(encoding="utf-8")
    )
    assert on_disk == json_schema(), "run: uv run python -m roboglot.glotfile.export"


def test_defaults_applied() -> None:
    fm = parse_glot_text(VALID).frontmatter
    assert fm.budgets.max_steps == 40
    assert fm.budgets.max_minutes == 5
    assert fm.verbs.confirm == []
    assert fm.providers == []
    assert fm.requires == [] and fm.robots is None
    assert fm.effective_requires == ["quack"]  # a v0 task needs everything it allows


V1 = """\
---
glot: 1
name: t
description: d
requires: [observe, kick]
robots: {lerobot-01: lerobot:mock, duck-01: microduck:mock}
verbs:
  allow: [observe, gaze, go_to, kick, stop]
success: [x]
team:
  members: [lerobot-01, duck-01]
---
# Task
Do it.
"""
MEMBERS = "  members: [lerobot-01, duck-01]\n"
COORDINATOR_GONE = "Roboglot no longer has the coordinator team it was for"


def test_glot_v1_parses_requires_and_robots() -> None:
    fm = parse_glot_text(V1).frontmatter
    assert fm.glot == 1 and fm.effective_requires == ["observe", "kick"]
    assert fm.robots == {"lerobot-01": "lerobot:mock", "duck-01": "microduck:mock"}
    assert fm.team is not None and fm.team.member_names == ["lerobot-01", "duck-01"]
    solo = parse_glot_text(
        V1.replace(
            "robots: {lerobot-01: lerobot:mock, duck-01: microduck:mock}",
            "robots: microduck:mock",
        ).split("team:")[0]
        + "---\n# Task\nx\n"
    )
    assert solo.frontmatter.robots == "microduck:mock"


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        (
            lambda s: s.replace("requires: [observe, kick]", "requires: [observe, fly]"),
            "not allowed",
        ),
        (
            lambda s: s.replace("requires: [observe, kick]", "requires: [observe, get_frame]"),
            "same verb",
        ),
        (lambda s: s.replace("microduck:mock", "Micro Duck"), "<adapter>"),
        # what only the coordinator team read is refused by its key, never dropped
        (
            lambda s: s.replace(
                MEMBERS, MEMBERS + "  roles:\n    spotter: {requires: [observe]}\n"
            ),
            f"team.roles: {COORDINATOR_GONE}",
        ),
        (
            lambda s: s.replace(MEMBERS, MEMBERS + "  frame_hints: auto\n"),
            f"team.frame_hints: {COORDINATOR_GONE}",
        ),
        (
            lambda s: s.replace(MEMBERS, MEMBERS + "  allocation: {method: auction}\n"),
            f"team.allocation.method: auction: {COORDINATOR_GONE}",
        ),
        (lambda s: s.replace("glot: 1", "glot: 0"), "a glot: 0 team was a coordinator team"),
    ],
)
def test_invalid_v1_task_files_fail_fast(mutation, needle: str) -> None:
    with pytest.raises(GlotParseError) as exc:
        parse_glot_text(mutation(V1), path="x.glot")
    assert needle.lower() in str(exc.value).lower()


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        (
            lambda s: s.replace(
                "allow: [observe, gaze, go_to, kick, stop]",
                'allow: [observe, gaze, go_to, kick, stop, "kick\\n"]\n  confirm: ["kick\\n"]',
            ),
            "'kick\\n' is not a valid verb name",
        ),
        (
            lambda s: s.replace("requires: [observe, kick]", 'requires: [observe, "kick\\n"]'),
            "'kick\\n' is not a valid verb name",
        ),
        (
            lambda s: s.replace("duck-01: microduck:mock}", 'duck-01: "microduck:mock\\n"}'),
            "'microduck:mock\\n' is not <adapter>[:<backend>]",
        ),
        (
            lambda s: s.replace("duck-01: microduck:mock}", '"duck-02\\n": microduck:mock}'),
            "'duck-02\\n' is not a valid member name (slug)",
        ),
        (
            lambda s: s.replace(MEMBERS, '  members: [lerobot-01, "duck-01\\n"]\n'),
            "'duck-01\\n' is not a valid member name (slug)",
        ),
    ],
    ids=["confirm", "requires", "robot", "robots key", "team member"],
)
def test_a_name_that_ends_in_a_newline_is_refused_as_any_bad_name_is(mutation, needle: str) -> None:
    """A pattern ending in `$` matches before a final newline, so `"kick\\n"` was a valid verb
    name: a file that allowed and confirmed it read as `confirm: kick`, the executor compared the
    names exactly, and `kick` ran with no question. Every name the file gives ends where its
    pattern ends now, a verb's, a robot's spec and a member's, each refused in the words a bad
    one already gets."""
    with pytest.raises(GlotParseError) as exc:
        parse_glot_text(mutation(V1), path="x.glot")
    assert needle in str(exc.value), str(exc.value)


def test_a_task_name_that_ends_in_a_newline_is_refused_as_a_bad_name_is() -> None:
    """The same `$` let `name: "hello\\n"` through, and the run folder is named after the task:
    on Windows its mkdir raised before anything connected, and elsewhere the folder's name ended
    in a newline. Such a name is refused when the file is read, with the reason any bad name
    gets."""
    reasons = []
    for name in ("Not A Slug", '"hello\\n"'):
        with pytest.raises(GlotParseError) as exc:
            parse_glot_text(VALID.replace("name: t", f"name: {name}"), path="x.glot")
        reasons.append(str(exc.value))
    assert all("name must match ^[a-z0-9][a-z0-9-]{0,63}$" in r for r in reasons), reasons


# ── v2: the datasheet a task file corrects ──────────────────────────────────────────────

V2 = """\
---
glot: 2
name: lift-the-mug
description: Pick up the mug and put it on the shelf.
robots: lerobot:mock
requires: [gripper]
verbs:
  allow: [observe, report_state, gripper, stop]
success: [The mug is on the shelf.]
datasheet:
  payload_kg: {value: 0.3, confidence: measured, source: weighed with the printed gripper}
  reach_m: 0.35
  cannot: [lift anything wider than the printed gripper's 60 mm opening]
---
# Task
Do it.
"""


def test_a_v2_task_file_corrects_the_datasheet_for_its_own_build() -> None:
    fm = parse_glot_text(V2).frontmatter
    sheet = fm.datasheet
    assert sheet is not None
    assert sheet.payload_kg is not None
    assert (sheet.payload_kg.value, sheet.payload_kg.confidence) == (0.3, "measured")
    assert sheet.payload_kg.source == "weighed with the printed gripper"
    assert sheet.reach_m is not None  # a bare number is shorthand for one
    assert (sheet.reach_m.value, sheet.reach_m.confidence) == (0.35, "estimate")
    assert sheet.reach_m.source == ""
    assert len(sheet.cannot) == 1
    assert fm.effective_requires == ["gripper"]


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        (lambda s: s.replace("glot: 2", "glot: 1"), "needs glot: 2"),
        (lambda s: s.replace("confidence: measured", "confidence: hearsay"), "confidence"),
        (lambda s: s.replace("reach_m: 0.35", "reach_m: -1"), "greater than or equal"),
        (lambda s: s.replace("reach_m: 0.35", "bogus_m: 0.35"), "bogus_m"),
        # a backtick reads as an offered verb in the prompt, so the sentence is refused. It
        # has to be quoted to get past YAML at all, which is where the plain form would die
        (
            lambda s: s.replace(
                "cannot: [lift anything wider than the printed gripper's 60 mm opening]",
                'cannot: ["`gripper` is not for you"]',
            ),
            "start with a word",
        ),
        (lambda s: s.replace("  reach_m: 0.35\n", "  manipulator: claw\n"), "manipulator"),
        (
            lambda s: s.replace("robots: lerobot:mock", "team:\n  members: 2"),
            "a team task cannot carry one",
        ),
    ],
)
def test_invalid_v2_task_files_fail_fast(mutation, needle: str) -> None:
    with pytest.raises(GlotParseError) as exc:
        parse_glot_text(mutation(V2), path="x.glot")
    assert needle.lower() in str(exc.value).lower()


# ── the strategy paragraph a `--goal` run writes ────────────────────────────────────────


def _goal_allowlist(spec: str) -> list[str]:
    """As `roboglot run --goal` builds it: the safe verbs of the STATIC manifest, plus `stop`.

    Static because a description is all the CLI has before it connects: the arm claims no
    camera until `connect()` finds one, which is why `observe` is absent from its goal
    allowlist and why the paragraph under test used to promise it anyway."""
    from roboglot.adapters.factory import RobotSpec, registry_for

    adapter, backend = spec.split(":")
    registry = registry_for(RobotSpec(adapter, backend))
    return sorted(verb.name for verb in registry.verbs() if verb.safety_class == "safe")


@pytest.mark.parametrize("spec", ["lerobot:real", "lerobot:mock", "microduck:mock"])
def test_a_goal_task_file_names_no_verb_the_body_was_not_granted(spec: str) -> None:
    """The strategy paragraph `--goal` writes used to name `observe`, `search_scan` and
    `go_to` whatever the body was. On 2026-09-15 an SO-101 arm read all three in a prompt
    whose allowlist listed none of them, and looked with `report_state` on its own initiative.

    Every backticked verb in the body has to be one the contract allows. `remember` is the
    exception: it is a meta tool the loop offers beside the verbs rather than a verb."""
    import re

    from roboglot.glotfile.parser import glot_from_goal

    glot = glot_from_goal("wave to me", _goal_allowlist(spec), memory=True)
    named = set(re.findall(r"`([a-z_]+)`", glot.body))
    assert named, "the body names its verbs in backticks"
    allowed = set(glot.frontmatter.verbs.allow) | {"remember"}
    assert named <= allowed, f"{spec} is promised {sorted(named - allowed)}"


def test_an_arm_is_told_to_look_with_report_state_and_a_duck_keeps_its_composites() -> None:
    """The other half: narrowing the advice must not empty it. An arm is pointed at the verb
    it does have, and a Microduck reads the sentence it has always read, byte for byte."""
    from roboglot.glotfile.parser import glot_from_goal

    arm = glot_from_goal("wave to me", _goal_allowlist("lerobot:real")).body
    assert "Look before you act (`report_state`)" in arm
    assert "verify with a fresh reading" in arm, "an arm with no camera verb has no frame"
    assert "composite" not in arm and "go_to" not in arm

    glot = glot_from_goal("find the ball", _goal_allowlist("microduck:mock"), memory=True).body
    assert "Look before you act (`observe` or `search_scan`)" in glot
    assert "prefer composite verbs like `go_to`" in glot
    assert "verify with a fresh frame" in glot
