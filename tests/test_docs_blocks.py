"""The module the `scripts/*_docs.py` scripts share (`scripts/docs_blocks.py`): it writes between
the markers it is sure of and nowhere else, and every marker on a page is one script's. That each
page holds what its scripts write is `tests/test_docs.py`'s."""

from __future__ import annotations

import re

import pytest

from .conftest import REPO
from .support import docs_script

blocks = docs_script("docs_blocks")
SCRIPTS = [docs_script(path.stem).SCRIPT for path in sorted((REPO / "scripts").glob("*_docs.py"))]


def test_every_marker_on_a_page_is_one_scripts_to_fill() -> None:
    """A script leaves another's block be, so a marker no script has, a misspelt name or a page
    missing from a script's list, would be a table nothing ever renders."""
    owned = [
        (page, block)
        for script in SCRIPTS
        for page, names in script.pages.items()
        for block in names
    ]
    assert len(owned) == len(set(owned)), "two scripts write one block on one page"
    found = []
    pages = [*REPO.glob("*.md"), *REPO.glob("docs/**/*.md"), *REPO.glob("adapters/**/*.md")]
    # roboglot-caap's own page, and not CaaP 0.1's evidence under it, which is kept as it was
    for path in [*pages, *REPO.glob("caap/*.md"), *REPO.glob("robolab/*.md")]:
        page = path.relative_to(REPO).as_posix()
        starts = re.findall(
            r"^<!-- generated: ([a-z0-9-]+)\b", path.read_text(encoding="utf-8"), flags=re.M
        )
        found += [(page, name) for name in starts]
    assert sorted(found) == sorted(owned)


def _script(**pages: tuple[str, ...]):
    """A script of two blocks over the pages given, `README` standing for README.md."""
    return blocks.Script(
        "toy_docs",
        blocks={
            "one": blocks.Block("one.py", blocks.anywhere(lambda: "| A |\n|---|\n| 1 |")),
            "two": blocks.Block("two.py", lambda page: f"[t]({blocks.link('docs/t.md', page)})"),
        },
        pages={"README.md" if page == "README" else page: names for page, names in pages.items()},
    )


def _fresh(*names: str) -> str:
    return "".join(
        f"Before {name}.\n\n<!-- generated: {name} -->\n<!-- end generated: {name} -->\n\n"
        for name in names
    )


def test_a_fresh_marker_is_filled_wherever_it_stands_and_a_filled_one_stays() -> None:
    """The README's sections are moved about, so a block has no place of its own on a page and no
    order among the others, another script's among them, which is left as it is."""
    script = _script(README=("one", "two"))
    theirs = "<!-- generated: other, by scripts/other_docs.py from x -->\n\nX\n\n"
    theirs += "<!-- end generated: other -->\n"
    for order in (("one", "two"), ("two", "one")):
        filled = script.rewrite((_fresh(*order) + theirs).replace("\n", "\r\n"), "README.md")
        assert filled.count("\n\n| A |\n|---|\n| 1 |\n\n<!-- end generated: one -->\n") == 1
        assert "two, by scripts/toy_docs.py from two.py." in filled and "[t](docs/t.md)" in filled
        assert filled.endswith(theirs) and "\r" not in filled
        assert script.rewrite(filled, "README.md") == filled


@pytest.mark.parametrize(
    ("text", "said"),
    [
        (_fresh("one"), "should carry"),
        (_fresh("one", "two", "two"), "should carry"),
        (_fresh("one", "two") + "<!-- generated: gone, by scripts/toy_docs.py -->\n", "not render"),
        (_fresh("one", "two").replace("<!-- end generated: two -->", ""), "two has no end marker"),
        (_fresh("one", "two").replace("<!-- end generated: one -->", ""), "one has no end marker"),
    ],
)
def test_a_page_the_script_is_not_sure_of_is_refused(text: str, said: str) -> None:
    """It writes over what stands between two markers, so a lost end marker would have it write
    over the prose after the block, as far as the next block's."""
    with pytest.raises(ValueError, match=said):
        _script(README=("one", "two")).rewrite(text, "README.md")


@pytest.mark.parametrize(
    ("body", "what"),
    [
        ("| A; b |", "a semicolon"),
        ("It ran \N{EM DASH} once.", "a dash"),
        ("It ran - once.", "a dash"),
        ("> [!NOTE]\n> Read this.", "an alert"),
        ("One paragraph\nover two lines.", "more than one line"),
        ("| Microduck | `roboglot[microduck]` |", "bare name"),
    ],
)
def test_a_block_that_breaks_a_readme_rule_is_refused_there_and_nowhere_else(
    body: str, what: str
) -> None:
    """The README's own tests would catch it after the script had written it, and say nothing of
    where it came from. The other pages have no such rules."""
    script = blocks.Script(
        "toy_docs",
        blocks={"one": blocks.Block("one.py", blocks.anywhere(lambda: body))},
        pages={"README.md": ("one",), "docs/a.md": ("one",)},
    )
    with pytest.raises(ValueError, match=r"README\.md's block one would hold"):
        script.rewrite(_fresh("one"), "README.md")
    assert body in script.rewrite(_fresh("one"), "docs/a.md"), what


def test_a_link_is_written_for_the_page_it_is_on() -> None:
    """The code holds each link from the repository's root, and a page in a folder needs its own."""
    text = "[a](docs/adr/1.md) [b](docs/a/s.md#here) [c](https://x.dev) [d](#there)"
    assert blocks.linked(text, "README.md") == text
    assert blocks.linked(text, "docs/a/s.md") == (
        "[a](../adr/1.md) [b](#here) [c](https://x.dev) [d](#there)"
    )


def test_check_writes_nothing_and_says_which_script_to_run(tmp_path, monkeypatch, capsys) -> None:
    script = _script(README=("one",))
    page = tmp_path / "README.md"
    page.write_bytes(_fresh("one").encode("utf-8"))
    monkeypatch.setattr(blocks, "REPO", tmp_path)
    assert script.main(["--check"]) == 1
    assert "scripts/toy_docs.py" in capsys.readouterr().out
    assert page.read_bytes().decode("utf-8") == _fresh("one")
    assert script.main([]) == 0 and script.main(["--check"]) == 0
