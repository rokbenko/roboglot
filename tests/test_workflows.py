"""The five workflows under `.github/workflows/`, held to how they were hardened.

Each rule here is one a later edit could quietly undo: an action named by a tag a force push can
move, a uv release that differs from one job to the next, a sync that rewrites a stale lock, a
token left in `.git/config`, a write granted to every job of a workflow. The files are read as
text where a comment is the point (a version beside a pin) and as YAML everywhere else. What
the drift and the nightly's report jobs do is held beside their scripts' tests.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from tests.conftest import VENDOR_LIBRARIES, pytest_configure

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / ".github" / "workflows"
RUN_SH = REPO / "tests" / "rosarm_contract" / "run.sh"

#: Every workflow there is, and every job each one has: a job added or dropped is a change to
#: what CI proves, made here on purpose or not at all.
JOBS = {
    "ci.yml": {
        "changes",
        "lint",
        "types",
        "test",
        "coverage",
        "lowest",
        "vendors",
        "packaging",
        "bridges",
        "farend",
        "onboard",
        "policy",
        "workflows",
        "docs",
        "ok",
    },
    "contributors.yml": {"regenerate"},
    "fresh-install.yml": {"fresh", "wheels", "report"},
    "rosarm-contract.yml": {"contract"},
    "upstream-drift.yml": {"drift"},
}

#: The jobs that ask for more than the workflow's read only token, and what they ask for.
WRITES = {
    # reads the pull request's list of files, and writes nothing
    ("ci.yml", "changes"): {"contents": "read", "pull-requests": "read"},
    ("contributors.yml", "regenerate"): {"contents": "write"},
    ("fresh-install.yml", "report"): {"contents": "read", "issues": "write"},
    ("upstream-drift.yml", "drift"): {"contents": "read", "issues": "write"},
}

#: A file whose one test of a vendor's library pays for a real answer: it asks for a key and for
#: `ROBOGLOT_LIVE_LLM=1`, so no job runs it.
LIVE_ONLY = {"tests/test_play.py"}

_USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)(.*)$")


def _workflow(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    return loaded


def _steps() -> list[tuple[str, str, dict[str, Any]]]:
    """(file, job id, step) for every step of every workflow."""
    return [
        (name, job_id, step)
        for name in JOBS
        for job_id, job in _workflow(name)["jobs"].items()
        for step in job["steps"]
    ]


def _uv_version() -> str:
    match = re.search(r"^uv_version=(\d+\.\d+\.\d+)$", RUN_SH.read_text(encoding="utf-8"), re.M)
    assert match, "tests/rosarm_contract/run.sh pins no uv_version"
    return match.group(1)


def _piped_into_a_shell(text: str) -> bool:
    """Whether a pipe in `text` feeds `sh` or `bash`, with or without `env NAME=VALUE` words
    before it. Read word by word: a pattern with a repeated group for the `env` words can take
    exponential time on a long line of near misses."""
    for line in text.splitlines():
        for after in line.split("|")[1:]:
            words = after.split()
            if words and words[0] == "env":
                words = words[1:]
                while words and "=" in words[0]:
                    words = words[1:]
            if words and words[0].rstrip(";)&") in ("sh", "bash"):
                return True
    return False


def test_the_workflows_and_their_jobs_are_the_ones_this_file_names() -> None:
    """A job added without a line here would be held to none of the rules below."""
    assert {path.name for path in WORKFLOWS.glob("*.yml")} == set(JOBS)
    assert not list(WORKFLOWS.glob("*.yaml"))
    for name, jobs in JOBS.items():
        assert set(_workflow(name)["jobs"]) == jobs, name


def _project() -> dict[str, Any]:
    project: dict[str, Any] = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    return project["project"]


def _declared_pythons() -> list[str]:
    """Every Python the core's classifiers name, the oldest first."""
    named = "Programming Language :: Python :: "
    project = _project()
    declared = [c.removeprefix(named) for c in project["classifiers"] if c.startswith(f"{named}3.")]
    assert project["requires-python"] == f">={declared[0]}"
    return declared


def _runs(job_id: str) -> list[str]:
    """What each step of one of ci.yml's jobs runs."""
    return [step["run"] for step in _workflow("ci.yml")["jobs"][job_id]["steps"] if "run" in step]


def test_the_suite_runs_on_every_python_the_packages_declare() -> None:
    """The classifiers named 3.11 and 3.12 while anybody on a newer Python could install Roboglot,
    and on 3.14 a bound on what a downloaded file may nest had moved and nothing ran to say so.
    Every Python a classifier names is one ci.yml's test job runs the whole suite on: all of them
    on Linux, and the oldest and the newest on macOS and Windows. Linux on the Python
    `.python-version` names is `coverage`'s, which runs the same suite under pytest-cov in its
    place, and `ok` waits for both."""
    declared = _declared_pythons()
    pinned = (REPO / ".python-version").read_text(encoding="utf-8").strip()
    jobs = _workflow("ci.yml")["jobs"]
    matrix = jobs["test"]["strategy"]["matrix"]
    assert matrix["python"] == declared
    left_out = [(cell["os"], cell["python"]) for cell in matrix["exclude"]]
    cells = {
        image: [python for python in declared if (image, python) not in left_out]
        for image in matrix["os"]
    }
    covered = jobs["coverage"]
    assert covered["runs-on"] == "ubuntu-latest" and covered["env"]["UV_PYTHON"] == pinned
    cells["ubuntu-latest"] = sorted([*cells["ubuntu-latest"], pinned], key=declared.index)
    ends = [declared[0], declared[-1]]
    assert cells == {"ubuntu-latest": declared, "macos-latest": ends, "windows-latest": ends}
    test_steps = [re.sub(r' --junitxml="[^"]*"', "", run) for run in _runs("test")]
    under_cov = [
        re.sub(r' --junitxml="[^"]*"| --cov\S*', "", run)
        for run in _runs("coverage")
        if "pytest" in run or "validate" in run
    ]
    suite = [run for run in test_steps if "pytest" in run or "validate" in run]
    assert under_cov == suite, "coverage's cell runs less, or more, than test's"


def test_the_files_are_linted_once_and_by_the_hooks_a_commit_runs() -> None:
    """Every cell of `test` checked the lock, linted and formatted before its first test, which says
    the same thing nine times. One job does it now, and no other runs ruff or the lock's check.

    It also runs `.pre-commit-config.yaml` over every file, which nothing did: 71 committed files
    were ones a hook would have rewritten, the recorded logs of real runs among them. A recording is
    kept byte for byte, so neither of the two hooks that rewrite text may reach one. Nor may they or
    `check-yaml` reach CaaP 0.1's evidence, which is kept byte for byte as CaaP measured it."""
    for job_id in JOBS["ci.yml"] - {"lint"}:
        for run in _runs(job_id):
            assert "ruff" not in run and "uv lock" not in run, f"{job_id}: {run}"
    runs = _runs("lint")
    assert {"uv lock --check", "uv run ruff check .", "uv run ruff format --check ."} <= set(runs)
    (hooks,) = [run for run in runs if "pre-commit" in run]
    assert re.match(r"uvx pre-commit==\d+\.\d+\.\d+ run --all-files\b", hooks), hooks
    config = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    by_id = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}
    recorded = [
        path.relative_to(REPO).as_posix()
        for path in (REPO / "docs" / "examples").glob("*/e*/log/**/*")
        if path.is_file()
    ]
    assert recorded
    for hook_id in ("end-of-file-fixer", "trailing-whitespace"):
        reached = [path for path in recorded if not re.search(by_id[hook_id]["exclude"], path)]
        assert not reached, f"{hook_id} would rewrite {reached[:3]}"
    evidence = [
        path.relative_to(REPO).as_posix()
        for folder in ("results", "policies")
        for path in (REPO / "caap" / folder).rglob("*")
        if path.is_file()
    ]
    assert evidence
    for hook_id in ("end-of-file-fixer", "trailing-whitespace", "check-yaml"):
        reached = [path for path in evidence if not re.search(by_id[hook_id]["exclude"], path)]
        assert not reached, f"{hook_id} would read CaaP 0.1's evidence: {reached[:3]}"
    assert "--enforce-all" in by_id["check-added-large-files"]["args"], (
        "the size cap weighs only a file being added, and CI's run over the tree adds none"
    )


def test_every_hook_repository_is_pinned_by_the_commit_of_a_release_named_beside_it() -> None:
    """`lint` runs the hooks of every repository `.pre-commit-config.yaml` fetches, and it fetched
    `pre-commit-hooks` by its tag, a pointer a force push can move, while every action was pinned
    by its commit. Each remote repository is named by the full sha, with the release beside it in
    the comment `pre-commit autoupdate --freeze` writes."""
    text = (REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    config = yaml.safe_load(text)
    remote = [repo for repo in config["repos"] if repo["repo"] not in ("local", "meta")]
    assert remote, "no remote hook repository was read"
    for repo in remote:
        rev = str(repo["rev"])
        assert re.fullmatch(r"[0-9a-f]{40}", rev), f"{repo['repo']} is fetched by {rev}"
        assert re.search(rf"rev: {rev} +# frozen: v\d+\.\d+\.\d+\n", text), repo["repo"]


def test_the_types_are_checked_for_each_platform_on_the_pythons_that_differ() -> None:
    """mypy ran on each cell of `test` and saw that cell's platform alone. The `types` job checks
    each of the three platforms by name on one Linux runner, on the oldest and the newest Python the
    packages declare and the one a contributor's environment is built on, each once, whose numpy
    stubs differ. A platform or a Python dropped here is a branch of the code nobody checks. And the
    vendors' libraries are installed: mypy reads one it cannot find as `Any`, so a call that no
    longer fits a new major passed, as two calls into anthropic 2 and google-genai 3 did."""
    declared = _declared_pythons()
    pinned = (REPO / ".python-version").read_text(encoding="utf-8").strip()
    job = _workflow("ci.yml")["jobs"]["types"]
    pythons = list(dict.fromkeys([declared[0], pinned, declared[-1]]))
    assert job["strategy"]["matrix"] == {"python": pythons}
    assert any(run.startswith("uv sync") and "--extra all" in run for run in _runs("types")), (
        "mypy would read every vendor's library as Any"
    )
    checked = [run for run in _runs("types") if "mypy" in run]
    platforms = ("linux", "darwin", "win32")
    assert checked == [f"uv run mypy --platform {platform}" for platform in platforms]


def test_every_test_of_a_vendors_library_runs_in_the_vendors_job() -> None:
    """Claude's and Gemini's wire tests and TypeSafe's ran in no job at all: each skips without its
    library, every job was green, and nothing said so. A file that skips without a vendor's library
    is one the `vendors` job names, the job installs every one of those libraries and requires them,
    and it has no key to spend."""
    extras = _project()["optional-dependencies"]
    installed = {re.split(r"[<>=~!;\[ ]", r)[0] for r in extras["all"]}
    assert {re.sub(r"[._]", "-", name) for name in VENDOR_LIBRARIES} == installed
    skips = re.compile(r"pytest\.importorskip\(\"([\w.]+)\"")
    needy = {
        path.relative_to(REPO).as_posix()
        for path in (REPO / "tests").glob("test_*.py")
        if set(skips.findall(path.read_text(encoding="utf-8"))) & set(VENDOR_LIBRARIES)
    }
    assert needy >= LIVE_ONLY
    job = _workflow("ci.yml")["jobs"]["vendors"]
    runs = _runs("vendors")
    (tests,) = [run for run in runs if "uv run pytest" in run]
    assert set(re.findall(r"tests/test_\w+\.py", tests)) == needy - LIVE_ONLY
    assert any("--extra all" in run for run in runs), runs
    assert job["env"]["ROBOGLOT_REQUIRE_SDKS"] == "1"
    declared = _declared_pythons()
    assert job["strategy"]["matrix"] == {"python": [declared[0], declared[-1]]}
    for path in WORKFLOWS.glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        assert "secrets." not in text and "_API_KEY" not in text, path.name


def test_a_run_that_requires_the_vendors_libraries_stops_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wire tests skip without their library, so a job that failed to install one was green with
    nothing run. With `ROBOGLOT_REQUIRE_SDKS=1` the run ends before its first test and names it, and
    without the variable a contributor with no library is left alone. A child Python does the
    importing, so a library that does import is not in this one's `sys.modules` after."""
    absent = "roboglot_no_such_vendor_library"
    names = (*VENDOR_LIBRARIES, absent)
    monkeypatch.setitem(pytest_configure.__globals__, "VENDOR_LIBRARIES", names)
    before = set(sys.modules)
    config = cast("pytest.Config", None)  # the hook reads only the environment
    monkeypatch.delenv("ROBOGLOT_REQUIRE_SDKS", raising=False)
    pytest_configure(config)
    monkeypatch.setenv("ROBOGLOT_REQUIRE_SDKS", "1")
    with pytest.raises(pytest.UsageError, match=rf"{absent} \(ModuleNotFoundError"):
        pytest_configure(config)
    assert [name for name in set(sys.modules) - before if name.startswith(VENDOR_LIBRARIES)] == []


def test_every_file_built_is_checked_as_pypi_reads_it_and_installed_as_a_person_would() -> None:
    """`packaging` installed the core's wheel and five adapters' and ran a task on none of them, so
    the other five adapters' wheels and the core's sdist were published as built, never installed,
    and `twine check` ran on no file. Every file is checked strictly, every wheel goes into one
    environment where each adapter's mock runs a task with the fake LLM, and the core installs from
    its sdist too. roboglot-robolab's arm runs one there as well, named apart from the eight: its
    wheel is installed, and it is none of the robots Roboglot publishes."""
    runs = _runs("packaging")
    (twine,) = [run for run in runs if "twine" in run]
    strict = r"uvx twine==\d+\.\d+\.\d+ check --strict dist/\*\.whl dist/\*\.tar\.gz"
    assert re.search(strict, twine), twine
    adapters = len(list((REPO / "adapters").glob("*/pyproject.toml")))
    packages = 1 + adapters + 2  # the core, each adapter, roboglot-caap and roboglot-robolab
    counted = 'test "${#files[@]}" -eq 22'
    assert counted in twine and 2 * packages == 22, "a wheel and an sdist each"
    (every,) = [run for run in runs if "dist/*.whl" in run and "twine" not in run]
    for needed in ('"list-verbs"', '"--llm", "fake"', "hello-world.glot", "-lookout.glot"):
        assert needed in every, needed
    assert f"len(adapters) == {adapters}" in every
    assert 'beside == ["robolab"]' in every and "[*adapters, *beside]" in every
    assert any("uv pip install --python from-sdist dist/roboglot-*.tar.gz" in run for run in runs)


def test_every_bridge_starts_on_the_python_a_jetson_has_with_nothing_installed() -> None:
    """A bridge runs on the robot's own computer, and a Jetson on JetPack 6 has Python 3.10, which
    Roboglot itself does not run on, so nothing ever started a bridge there. The `bridges` job
    starts every `bridge/*/*.py` on 3.10, isolated from anything installed, and runs the tests that
    need a bridge and not Roboglot; the pytest it installs for them is the lock's."""
    runs = _runs("bridges")
    (started,) = [run for run in runs if "--help" in run]
    assert "uv python install 3.10" in started and "for script in bridge/*/*.py" in started
    assert '"$python" -I "$script" --help' in started
    assert list((REPO / "bridge").glob("*/*.py")), "no bridge was found"
    (tests,) = [run for run in runs if "-m pytest" in run]
    assert "--noconftest" in tests and "uv venv --python 3.10 " in tests
    lock = (REPO / "uv.lock").read_text(encoding="utf-8")
    for name in ("pytest", "pytest-asyncio", "pytest-timeout"):
        (pinned,) = re.findall(rf"\b{name}==(\S+)", tests)
        locked = f'name = "{name}"\nversion = "{pinned}"'
        assert locked in lock, f"{name} {pinned} is not the lock's"


def test_the_far_end_of_robolab_runs_on_the_simulators_python_with_numpy_alone() -> None:
    """`farend/` is the half of roboglot-robolab that runs inside the simulator's process, on
    Python 3.11 in Isaac Sim 5, which Roboglot itself does not run on, so a line only 3.12 can read
    would pass every other job and fail on the one machine it is for. The `farend` job installs
    numpy and the lock's pytest and nothing else, puts the folder `farend` sits in on the path as
    the simulator has it, and runs every test file that says it can run without Roboglot, which one
    says by importing `farend` by that name where `roboglot_robolab` is not installed."""
    runs = _runs("farend")
    (tests,) = [run for run in runs if "-m pytest" in run]
    assert "uv venv --python 3.11 " in tests and "--noconftest" in tests and "-c /dev/null" in tests
    (installed,) = re.findall(r'uv pip install --python "\$RUNNER_TEMP/farend" (.+)', tests)
    assert {what.split("==")[0] for what in installed.split()} == {"pytest", "numpy"}, installed
    (pinned,) = re.findall(r"\bpytest==(\S+)", installed)
    lock = (REPO / "uv.lock").read_text(encoding="utf-8")
    assert f'name = "pytest"\nversion = "{pinned}"' in lock, f"pytest {pinned} is not the lock's"
    (folder,) = re.findall(r'PYTHONPATH="\$GITHUB_WORKSPACE/([^"]+)"', tests)
    assert (REPO / folder / "farend" / "__init__.py").is_file(), folder
    named = set(re.findall(r"tests/(test_robolab_\w+\.py)", tests))
    both = {
        path.name
        for path in (REPO / "tests").glob("test_robolab_*.py")
        if re.search(r"^ +from farend\b", path.read_text(encoding="utf-8"), re.M)
    }
    assert both <= named, f"these run without Roboglot and the job leaves them out: {both - named}"


def _is_a_page(script: str, path: str) -> bool:
    """What the `case` of `changes` makes of `path`: a page where the first pattern it matches
    ends in `continue`. A bash pattern's `*` matches a `/` as fnmatch's does."""
    from fnmatch import fnmatchcase

    body = script.split('case "$path" in', 1)[1].split("esac", 1)[0]
    for line in body.strip().splitlines():
        patterns, _, action = line.strip().partition(")")
        if any(fnmatchcase(path, p.strip()) for p in patterns.split("|")):
            return action.strip().startswith("continue")
    return False


def test_a_pull_request_of_pages_alone_runs_the_page_checks_and_nothing_else() -> None:
    """A change to a guide waited for macOS to run a suite it cannot change. `changes` lists a pull
    request's files, and where every one is a page, only `lint`, `workflows` and `docs` run. Any
    other event runs everything, and so does a list that could not be read or is cut short. A
    README a package's PyPI page is made of, the changelog and a script under `docs/` are no pages
    here, so a mistake in the list runs too much and never too little. Every other job waits for
    `changes` and runs unless it said pages alone, which also holds where `changes` failed."""
    jobs = _workflow("ci.yml")["jobs"]
    (script,) = _runs("changes")
    assert '[ "$EVENT" = pull_request ] || everything' in script
    assert re.search(r"gh api [^\n]*\|\|\s*\n\s*everything ", script), "a failed list runs nothing"
    assert re.search(r'\[ "\$count" -lt 3000 \] \|\| everything', script)
    pages = ["docs/guides/jetson.md", "docs/examples/e101/log/run.gif", "CONTRIBUTING.md"]
    pages += ["RELEASING.md", "bridge/jetson/README.md", ".github/PULL_REQUEST_TEMPLATE.md"]
    code = [
        "README.md",
        "CHANGELOG.md",
        "adapters/lerobot/README.md",
        "docs/assets/lerobot_hero.py",
    ]
    code += ["roboglot/cli.py", "tests/test_docs.py", ".github/workflows/ci.yml", "uv.lock"]
    code += ["bridge/jetson/roboglot_jetson_hostd.py", "pyproject.toml", "tasks/hello-world.glot"]
    assert [p for p in pages if not _is_a_page(script, p)] == []
    assert [p for p in code if _is_a_page(script, p)] == []
    always = {"changes", "lint", "workflows", "docs", "ok"}
    for job_id, job in jobs.items():
        if job_id in always:
            continue
        assert job.get("needs") == "changes", job_id
        assert job["if"] == "${{ !cancelled() && needs.changes.outputs.code != 'false' }}", job_id
    assert "needs" not in jobs["lint"] and "needs" not in jobs["workflows"]
    assert jobs["docs"]["if"] == "${{ needs.changes.outputs.code == 'false' }}"
    docs = " ".join(_runs("docs"))
    for name in ("test_docs", "test_llm_wording", "test_names", "test_docs_commands"):
        assert f"tests/{name}.py" in docs, name
    for name in ("test_docs_robolab", "test_project_files", "test_pypi_readme", "test_arm_bench"):
        assert f"tests/{name}.py" in docs, name
    assert "for script in scripts/*_docs.py" in docs and '"$script" --check' in docs


def test_one_row_says_whether_every_job_passed() -> None:
    """A person read twenty rows to know whether a pull request could go in, and a job skipped on
    purpose looked like one that had not run. `ok` needs every other job, runs whatever they did,
    and fails where one failed or was cancelled; a job skipped on purpose passes there."""
    jobs = _workflow("ci.yml")["jobs"]
    ok = jobs["ok"]
    assert set(ok["needs"]) == set(jobs) - {"ok"}
    assert ok["if"] == "${{ always() }}"
    (step,) = ok["steps"]
    assert step["env"]["RESULTS"] == "${{ toJSON(needs) }}"
    assert 'not in ("success", "skipped")' in step["run"]


def test_every_floor_is_installed_and_the_suite_runs_on_it() -> None:
    """The floors in pyproject.toml were never installed: `typer>=0.12` stood while the console sat
    on a private method of a Rich that came later. `lowest` installs every direct dependency at the
    lowest release it allows, the vendors' libraries among them and outside the lock on purpose, on
    the oldest Python, requires the vendors' libraries, and runs the whole suite."""
    job = _workflow("ci.yml")["jobs"]["lowest"]
    runs = _runs("lowest")
    (install,) = [run for run in runs if "--resolution lowest-direct" in run]
    assert f"uv venv --python {_declared_pythons()[0]} " in install
    assert '-e ".[all]"' in install and "adapters/*/" in install and "--group dev" in install
    assert not any("uv sync" in run for run in runs)
    assert job["env"]["ROBOGLOT_REQUIRE_SDKS"] == "1"
    suite = [run for run in runs if "-m pytest" in run]
    assert any('-m "not serial"' in run for run in suite) and any(
        "-m serial" in run for run in suite
    )


def test_a_job_that_installs_with_no_lock_takes_every_package_from_the_checkout() -> None:
    """`lowest` and the nightly install with no lock, so no workspace answers for a package the dev
    group asks for: one neither names would come from PyPI, at another release or not at all. Each
    installs every adapter's folder and every other member of the workspace, roboglot-caap and
    roboglot-robolab, from the checkout."""
    uv = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]
    beside = [member for member in uv["workspace"]["members"] if member != "adapters/*"]
    assert beside == ["caap", "robolab"]
    for name, job_id in (("ci.yml", "lowest"), ("fresh-install.yml", "fresh")):
        runs = [step.get("run", "") for step in _workflow(name)["jobs"][job_id]["steps"]]
        (install,) = [run for run in runs if "editable=(" in run]
        assert 'for adapter in adapters/*/; do editable+=(-e "$adapter"); done' in install, name
        for member in beside:
            assert f'-e "./{member}"' in install, f"{name} {job_id} leaves {member} to PyPI"


def test_coverage_goes_to_the_summary_and_an_artifact_and_gates_nothing() -> None:
    """The suite's coverage was measured nowhere. `coverage` runs it under pytest-cov in place of
    `test`'s cell on Linux and `.python-version`'s Python, puts each package's share in the job's
    summary and keeps the XML for a week, with its data outside the checkout, where the sdist
    would take it (#224). No number fails the job. roboglot-caap is measured by its source alone,
    since its evidence holds programs nothing here runs, and roboglot-robolab by its own."""
    runs = _runs("coverage")
    assert any("COVERAGE_FILE=$RUNNER_TEMP/" in run for run in runs)
    suite = [run for run in runs if "pytest" in run]
    for source in ("--cov=caap/src ", "--cov=robolab/src "):
        assert suite and all(source in run for run in suite), suite
    assert not any("--cov-fail-under" in run or "fail_under" in run for run in runs)
    assert any("$GITHUB_STEP_SUMMARY" in run for run in runs)
    (upload,) = [
        s for s in _workflow("ci.yml")["jobs"]["coverage"]["steps"] if "upload" in s.get("uses", "")
    ]
    assert upload["with"]["retention-days"] == 7


def test_every_action_is_pinned_by_the_commit_of_a_release_named_beside_it() -> None:
    """A tag is a pointer its owner, or whoever takes over its repository, can move to any
    commit, and the next run would execute it with the job's token. Each action is named by the
    full sha of a released commit, with the release as a comment so a person and Dependabot can
    read which, and one action is the same commit in every file."""
    pins: dict[str, set[tuple[str, str]]] = {}
    found = 0
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = _USES.match(line)
            if not match:
                continue
            found += 1
            where = f"{path.name}:{number}"
            action, _, ref = match.group(1).partition("@")
            assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{where}: {action} is not pinned by a sha"
            comment = re.match(r"\s+# (v\d+\.\d+\.\d+)\b", match.group(2))
            assert comment, f"{where}: {action} has no `# vX.Y.Z` beside its sha"
            pins.setdefault(action, set()).add((ref, comment.group(1)))
    assert found >= len(JOBS), "no `uses:` line was read"
    for action, seen in pins.items():
        assert len(seen) == 1, f"{action} is pinned differently across the workflows: {seen}"


def test_every_setup_uv_step_installs_the_uv_the_ros_container_pins() -> None:
    """With no version each job took whatever uv was newest that morning, so two jobs of one run
    could resolve with two releases. Every setup-uv step installs the release
    `tests/rosarm_contract/run.sh` pins, so a bump there moves them all or fails here."""
    pinned = _uv_version()
    steps = [step for _, _, step in _steps() if "setup-uv" in step.get("uses", "")]
    assert len(steps) >= len(JOBS)
    for step in steps:
        assert step.get("with", {}).get("version") == pinned, step


def test_no_job_that_runs_the_suite_makes_an_environment_inside_the_checkout() -> None:
    """The nightly made its environment in `.fresh` at the checkout's root, and the suite's test of
    what the sdist holds asks hatchling about the checkout, so it found that folder there and the
    nightly was red every night from 2026-12-04 (#224). A job that runs pytest makes each
    environment under the runner's own temporary folder, named or through a variable set from it."""
    venv = re.compile(
        r"\buv venv\b(?:\s+--python\s+(?:\$\{\{[^}]*\}\}|\S+))?\s+\"?(\$\w+|[^\s\"]+)\"?(?:\s|$)"
    )
    found = 0
    for name in JOBS:
        for job_id, job in _workflow(name)["jobs"].items():
            runs = [step["run"] for step in job["steps"] if "run" in step]
            if not any("pytest" in run for run in runs):
                continue
            for run in runs:
                for target in venv.findall(run):
                    found += 1
                    where = f"{name} {job_id}: uv venv {target}"
                    if re.fullmatch(r"\$\w+", target) and target != "$RUNNER_TEMP":
                        set_from_temp = rf"^\s*{target[1:]}=\"?\$\{{?RUNNER_TEMP"
                        assert re.search(set_from_temp, run, re.M), where
                    else:
                        assert "RUNNER_TEMP" in target or "runner.temp" in target, where
    assert found, "no job that runs pytest makes an environment, so this reads nothing"


def test_ci_never_pipes_an_installer_into_a_shell() -> None:
    """The ROS container used to fetch uv's installer and run it. In CI it runs the runner's own
    uv, mounted read only, and the script refuses to fetch the installer when it is in CI; the
    installer stays for a person running the script by hand."""
    assert _piped_into_a_shell("curl -LsSf https://example.org/install.sh | sh")
    assert _piped_into_a_shell("curl x \\\n  | env UV_INSTALL_DIR=/usr/local/bin bash -s")
    assert not _piped_into_a_shell("uv run pytest | tee log.txt")
    for path in WORKFLOWS.glob("*.yml"):
        assert not _piped_into_a_shell(path.read_text(encoding="utf-8")), path.name
    (job,) = _workflow("rosarm-contract.yml")["jobs"].values()
    runs = " ".join(step.get("run", "") for step in job["steps"])
    assert '-v "$(command -v uv)":/usr/local/bin/uv:ro' in runs and "-e GITHUB_ACTIONS" in runs
    script = RUN_SH.read_text(encoding="utf-8")
    refusal = script.index('if [ -n "${GITHUB_ACTIONS:-}" ]; then')
    assert refusal < script.index("curl -LsSf") < script.index("| env UV_INSTALL_DIR")
    assert "https://astral.sh/uv/${uv_version}/install.sh" in script


def test_every_job_that_installs_from_the_lock_refuses_a_stale_one() -> None:
    """`uv sync` and `uv run` write a new uv.lock when a pyproject.toml has moved, so a job could
    test a lock that nobody committed. Each job that runs either does so with UV_LOCKED, and the
    ROS container's sync is `--locked`. The nightly fresh install is the one that installs with
    no lock, on purpose, and sets none."""
    for name in JOBS:
        workflow = _workflow(name)
        for job_id, job in workflow["jobs"].items():
            env = {**workflow.get("env", {}), **job.get("env", {})}
            runs = [step.get("run", "") for step in job["steps"]]
            from_lock = any(re.search(r"\buv (?:sync|run)\b(?! --no-project)", run) for run in runs)
            if from_lock:
                assert env.get("UV_LOCKED") == "1", f"{name} {job_id} syncs without UV_LOCKED"
    fresh = _workflow("fresh-install.yml")
    assert "UV_LOCKED" not in fresh.get("env", {})
    for job in fresh["jobs"].values():
        assert not any("uv sync" in step.get("run", "") for step in job["steps"])
    script = RUN_SH.read_text(encoding="utf-8")
    assert "uv sync --locked " in script and "--frozen" not in script


def test_a_job_that_syncs_on_another_python_keeps_every_uv_command_on_it() -> None:
    """`.python-version` names the Python a bare `uv sync` builds a contributor's environment on,
    the oldest CI's test job runs, and a `uv run` rebuilds an environment on any other Python to
    match that file. So a job whose sync names another, as the cells of `test`, `types` and
    `vendors` on a newer Python do, would run every step after the sync on the file's Python and
    say nothing. Such a job sets UV_PYTHON to the Python its sync names, which uv reads before the
    file."""
    pinned = (REPO / ".python-version").read_text(encoding="utf-8").strip()
    assert pinned in _workflow("ci.yml")["jobs"]["test"]["strategy"]["matrix"]["python"], pinned
    elsewhere = 0
    for name in JOBS:
        workflow = _workflow(name)
        for job_id, job in workflow["jobs"].items():
            env = {**workflow.get("env", {}), **job.get("env", {})}
            for step in job["steps"]:
                run = step.get("run", "")
                for python in re.findall(r"\buv sync\b.*?--python (\$\{\{.*?\}\}|\S+)", run):
                    if python != pinned:
                        elsewhere += 1
                        assert env.get("UV_PYTHON") == python, f"{name} {job_id}: {python}"
    assert elsewhere, "no job syncs on another Python than .python-version's, so this holds none"


def test_every_checkout_drops_its_token_but_the_one_that_pushes() -> None:
    """actions/checkout leaves the job's token in `.git/config` unless told not to, where every
    later step can read it. Only the contributors job pushes, and it is the one checkout that
    keeps it."""
    kept = []
    for name, job_id, step in _steps():
        if "actions/checkout" not in step.get("uses", ""):
            continue
        if step.get("with", {}).get("persist-credentials") is not False:
            kept.append((name, job_id))
    assert kept == [("contributors.yml", "regenerate")]
    pushes = [(name, job) for name, job, step in _steps() if "git push" in step.get("run", "")]
    assert pushes == kept


def test_each_workflow_reads_and_only_the_jobs_that_write_ask_for_it() -> None:
    """A write granted at the top of a workflow is every job's, so the contributors workflow's
    `contents: write` was its checkout's and its script's too. Each workflow grants
    `contents: read` and nothing more, and a job that writes asks for it, saying what for."""
    asked = {}
    for name in JOBS:
        workflow = _workflow(name)
        assert workflow["permissions"] == {"contents": "read"}, name
        for job_id, job in workflow["jobs"].items():
            if "permissions" in job:
                asked[(name, job_id)] = job["permissions"]
    assert asked == WRITES
    for name in {name for name, _job in WRITES}:
        text = (WORKFLOWS / name).read_text(encoding="utf-8")
        for line in text.splitlines():
            if re.match(r"\s+(?:issues|contents): write\b", line):
                assert "#" in line, f"{name}: {line.strip()} says not what it is for"


def test_each_pytest_step_writes_junit_and_the_job_puts_its_failures_in_its_summary() -> None:
    """A red job said which tests failed only in a log of thousands of lines. Every pytest step
    of ci.yml and the nightly writes a JUnit file, and the job's last step, which runs whenever
    the job was not cancelled, hands every one of them to `scripts/ci_failed_tests.py`."""
    for name in ("ci.yml", "fresh-install.yml"):
        for job_id, job in _workflow(name)["jobs"].items():
            runs = [step.get("run", "") for step in job["steps"]]
            tests = [run for run in runs if re.search(r"(?:-m|uv run(?: --no-sync)?) pytest", run)]
            if not tests:
                continue
            files = []
            for run in tests:
                match = re.search(r'--junitxml="([^"]+)"', run)
                assert match, f"{name} {job_id}: a pytest step writes no JUnit file: {run}"
                files.append(match.group(1))
            last = job["steps"][-1]
            assert last.get("if") == "${{ !cancelled() }}", f"{name} {job_id}"
            assert "scripts/ci_failed_tests.py" in last["run"], f"{name} {job_id}"
            assert re.findall(r'"([^"]+\.xml)"', last["run"]) == files, f"{name} {job_id}"


def test_the_workflows_are_linted_at_pinned_releases_on_every_pull_request() -> None:
    """A workflow is code that runs with a token, and nothing read it but a person. ci.yml's
    `workflows` job runs actionlint, from its release and checked against that release's sha256,
    and zizmor at an exact version, over every workflow and the Dependabot configuration."""
    job = _workflow("ci.yml")["jobs"]["workflows"]
    assert "actionlint" in job["name"] and "zizmor" in job["name"]
    (lint,) = [step for step in job["steps"] if "actionlint" in step.get("run", "")]
    assert re.fullmatch(r"\d+\.\d+\.\d+", lint["env"]["ACTIONLINT_VERSION"])
    assert re.fullmatch(r"[0-9a-f]{64}", lint["env"]["ACTIONLINT_SHA256"])
    assert "sha256sum --check" in lint["run"]
    (zizmor,) = [step for step in job["steps"] if "zizmor" in step.get("run", "")]
    assert re.search(r"\buvx zizmor==\d+\.\d+\.\d+ ", zizmor["run"])
    assert ".github/workflows" in zizmor["run"] and ".github/dependabot.yml" in zizmor["run"]


def test_no_workflow_names_the_repository_it_runs_in() -> None:
    """The slug written into a workflow is a line that breaks the day the repository is renamed:
    every workflow names its repository by `github.repository`."""
    for path in WORKFLOWS.glob("*.yml"):
        assert "rokbenko/" not in path.read_text(encoding="utf-8"), path.name
