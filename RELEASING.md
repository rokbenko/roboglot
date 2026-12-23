# RELEASING.md — what a version says, and how Roboglot ships one

Roboglot is eleven distributions with one version between them. This page is the rule that says
which release is a patch and which a minor, and then the order a maintainer ships one in. A
contributor needs only the part about the changelog, and
[CONTRIBUTING.md](CONTRIBUTING.md#versions-and-releases) says what that asks of a pull request.

- **The eleven** are `roboglot`, the adapters `roboglot-microduck`, `roboglot-lerobot`,
  `roboglot-rosbridge`, `roboglot-open-duck`, `roboglot-xlerobot`, `roboglot-alohamini`,
  `roboglot-toddlerbot` and `roboglot-rosarm`, and beside them `roboglot-caap`, which is no
  robot, and `roboglot-robolab`, whose robot is a benchmark's and in no catalogue.
- **Why there is a rule.** Sixteen releases, 0.1.0 to 0.16.0, were all minors whatever each one
  held, so the number said only that something had shipped. 0.16.1 is the first patch.
  [ADR-0049](docs/adr/0049-a-version-says-what-changed.md) records why it was written down.

## What a version number speaks about

A version is a promise about Roboglot's public surface: everything a person, a script or another
program relies on without reading Roboglot's source.

- **The CLI:** its commands and flags, their defaults, its exit codes, the refusals a script
  relies on to stop, and what `--json` prints for a script: each object's keys and the types
  of their values.
- **Task files:** a `.glot`, which carries its own version in its `glot:` field.
- **What Roboglot keeps between runs:** the robot registry, `robots.json`, and the memory files,
  including whether an older Roboglot can read what a newer one wrote.
- **The MCP server:** its tools and their parameters.
- **The adapter interface a third party implements:** `make()`, `describe()`, the manifest, the
  verbs and the factory's calls, which is how a robot Roboglot does not publish joins it
  ([docs/adapters/writing-an-adapter.md](docs/adapters/writing-an-adapter.md)).
- **Run records:** `summary.json`, the event kinds in `transcript.jsonl`, and the fields
  `run_counters` reads back from them, which `roboglot log` and people's own scripts read.
- **The wire protocols that carry a version of their own:** the policy server's
  `roboglot-policy`, the Jetson host daemon's `roboglot-jetson-hostd`, and the bridges that run on
  the Open Duck Mini and the ToddlerBot, `roboglot-open-duck-bridge` and
  `roboglot-toddlerbot-bridge`.
- **Packaging:** the extras' names, which adapters exist, the Python versions Roboglot supports,
  and the windows that tie the eleven packages together.
- **Safety behaviour:** what the executor refuses, what it asks a person to confirm, and what it
  clips.

Not part of it: the README and the pages under `docs/`, the images, the examples under
`docs/examples/`, the wording of a terminal line written for a person to read, the internal
modules, the tests, `scripts/`, `uv.lock` and the repository's CI and Dependabot configuration.
Any release may change those.

## While Roboglot is 0.x

The minor does the job a major will do after 1.0.0, and the patch does the rest. That is more
than [Semantic Versioning](https://semver.org/spec/v2.0.0.html) asks, which lets anything change
at any time while the major is 0.

### A patch

**A patch, 0.Y.Z+1, changes nothing a user has to act on and adds nothing to learn.** What
worked before it works after it, but for [the safety exception](#the-safety-exception). It
holds:
- fixes that bring shipped behaviour back to what the docs or Roboglot's own output said it
  would do
- safety fixes
- corrections to the docs, the examples and the images
- catalogue data that changes no default (a price, an LLM row)
- dependency and packaging fixes.

It adds no command, flag, verb, backend, adapter, extra, MCP tool, configuration key, `.glot`
version or protocol version, and it changes no default. It may:

- **Add a field** to a record, or to an object `--json` prints, only as part of a fix, and only
  if a reader that does not know the field still works.
- **Refuse what the release before it accepted,** only when what it accepted never did what
  Roboglot said it would, or under the safety exception.

### A minor

**A minor, 0.Y+1.0, is everything else:**

- anything new on the surface, and any changed default
- any removal or rename, which is announced a minor ahead with a `Deprecated` entry and a
  warning at run time wherever that is practical
- any file a newer Roboglot writes that an older one cannot read
- a dropped Python version, a new required dependency, or a raised floor a user has to act on.

### The changelog decides, by its headings

Every entry under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) sits under one of these, and
nobody has to weigh the entries to know what the release is:

| Heading | What goes under it | The release it makes |
|---|---|---|
| `Added` | something new on the surface | a minor |
| `Changed` | a default, or behaviour on the surface, that is now different for something that worked, and a refusal of something that worked | a minor |
| `Deprecated` | something still there that a later minor will remove | a minor |
| `Removed` | something gone from the surface | a minor |
| `Fixed` | shipped behaviour brought back to what the docs or Roboglot's own output said it would do, a refusal of what never did, catalogue data that changes no default, a dependency or packaging fix nobody has to act on, and the safety fixes below | a patch |
| `Security` | a vulnerability closed | a patch |
| `Documentation` | the README, the pages under `docs/`, the examples, the images, a CI job or nightly that stands on its own, and a refresh of `uv.lock` or of the tooling that makes one | no bump of its own |
| `Known limitations` | what the release does not do, written as it ships | no bump of its own |

So `[Unreleased]` with an entry under any of the first four is a minor, and with only `Fixed`,
`Security` and `Documentation` it is a patch.

**What goes under `Documentation`:**

- **An entry about the docs, the examples or the images,** whatever it does to them, a new page,
  a corrected sentence or a deleted picture, so it never raises the bump. That is where the
  bench steps and the corrected pages written after 0.16.0 are filed.
- **A test, a CI job or a script that stands on its own,** such as a new nightly job, since what
  it changes is the evidence the pages cite and not what Roboglot does. Any other is said in the
  entry of the change it checks.
- **A refresh of `uv.lock`,** a Dependabot pull request among them, and a change to the tooling
  that makes one. The lock is what a checkout and CI install, and a wheel's requirements are its
  `pyproject.toml`'s, so a refresh changes no requirement a user installs against. A floor
  raised in a `pyproject.toml` does, and is filed by what it asks of a user.

**`Fixed` or `Changed`** turns on whether what changed worked:

- **A refusal of something that worked** goes under `Changed`, and makes a minor.
- **A fix may change how something the pages describe works inside,** since the pages are not
  the surface.
- **A fix may refuse what the release before accepted** when that never did what Roboglot said
  it would. It goes under `Fixed`, and its entry says what is refused now and what to do
  instead. A latency is an example: `roboglot policy serve` took it and
  `roboglot policy check --bench` said it covered what it timed, but it left a segment nothing
  to play for part of every chunk.

**`tests/test_docs.py` fails** when a released patch carries one of the first four headings, and
when a release whose patch number is zero carries none of them. It fails too when any section
carries a heading this table does not have, a heading at any other level, or one twice.

### The safety exception

A fix that tightens behaviour, because the looser behaviour could move a body in a way the docs
never promised, ships as a patch even when a script relied on the looser one. It goes under
`Fixed`, and its entry says what changes for the user: what is refused or asked now that was
not, and what to do instead. Holding a fix like that back for a minor is the one trade these
rules will not make.

## 1.0.0

1.0.0 is Rok's decision, recorded in an ADR, and it waits for four things.

1. **Every surface above is written down as public and guarded by a test.** The guards that
   exist today fail when the surface changes and its page does not:
   - in `tests/test_docs.py`, the guards that fail when a command has no row in the README's
     table, or a flag or an environment variable they list is missing from the pages that
     document it;
   - `test_schema_json_in_sync` in `tests/test_glotfile.py`, which holds
     `roboglot/glotfile/schema.json` to the parser, and `test_manifest_schema_on_disk_is_current`
     in `tests/test_manifest.py`, which holds the manifest's schema to its model;
   - the MCP tool list in `tests/test_docs.py`, which fails when a tool the server registers is
     missing from [docs/guides/mcp.md](docs/guides/mcp.md) or a page counts them wrong, and beside
     it the event kinds a run's transcript holds and the keys of a run's `policy` block, which fail
     when docs/concepts/architecture.md leaves one out;
   - `tests/test_workspace.py`, which fails when the eleven versions or the windows between them
     disagree;
   - `tests/test_public_surface.py`, which holds every command, flag and default, every MCP tool,
     the adapter interface, the variables, the extras, the wire protocols' versions and what
     `--json` prints where a command needs no robot to the list in
     `tests/golden/public_surface.txt`. A change to one is a line of the pull request's diff.

   None of those proves that an older script still works:
   - **The exit codes, the refusals scripts match on, the keys `--json` prints where a command
     needs a robot, and the safety behaviour** are tested case by case, and none of them is written
     down as one list that a test holds a change to.
   - **The registry** has tests that a robot with no board and one with a single camera are
     written the way an older Roboglot reads them. Nothing covers the rest of it, or the memory
     files.
   - **The rest of `summary.json`'s keys** have no guard.
   - **Each wire protocol** is tested only against its other half from the same commit, never
     against an older one.
2. **At least one body has taken its bench checklist to the end on real hardware.** None has
   yet. The SO-101 is the nearest, and it still owes the bench steps 0.14.0 and 0.15.0 left.
3. **A deprecation path exists:** announced a minor ahead, warned at run time, and removed in
   the next major.
4. **The registry and the records carry a version that an older file is read by.**
   - `robots.json` carries `"version": 1` and has never moved it, while Roboglot since 0.15.0
     can write a registry that older releases cannot read: one holding a robot stored with a
     host is unreadable to 0.12 to 0.14.
   - `summary.json` carries the version of Roboglot that wrote it.
   - The memory files carry none.

After 1.0.0 it is Semantic Versioning proper: a major for anything that breaks the surface, a
minor for additions and deprecations that break nothing, and a patch for fixes. The safety
exception still holds.

## How the numbers move

Eleven distributions, one version, released together, even when only one of them changed. So
nobody has to work out which `roboglot-lerobot` goes with which `roboglot`.

### The windows between the packages

**Every window starts at the release it ships in.** Each adapter allows the core from its own
release up to the next minor (`roboglot>=X.Y.Z,<X.Y+1`), and each of the core's extras allows
its package's the same way. `roboglot-robolab` allows the core as an adapter does, and
`roboglot-caap` the core and the arm's package alike.

- **`scripts/set_version.py X.Y.Z`** writes both from the whole version, beside the eleven
  `__version__` lines. A patch raises every floor in the eleven `pyproject.toml` files to
  itself, and a minor or a major moves the whole window.
- **The window quoted in prose** is edited by hand at every release
  ([Cutting a release](#cutting-a-release) names the three pages).

**So an adapter from a patch never installs beside a core from before it.** `roboglot-lerobot`
0.16.1 needs `roboglot` 0.16.1 or a later 0.16, and `roboglot[lerobot]` 0.16.1 installs
`roboglot-lerobot` 0.16.1 or a later 0.16.

- **An adapter's fix may need what the core gained in the same patch.** An installer that
  upgrades the adapter upgrades the core with it, so the raised floor asks nothing of anybody.
- **A core's fix may not break an adapter from earlier in its minor.** The other way round still
  installs: `roboglot` 0.16.1 upgraded on its own beside `roboglot-lerobot` 0.16.0 is inside
  that adapter's window. A fix that would break one is a minor.

### Where a release is cut, and what it cannot take back

- **A patch is cut from `main`** when `main` holds nothing above patch level since the last tag,
  which its `[Unreleased]` headings say. Otherwise it is cut from the last tag, on its own
  `release/X.Y.Z` branch with the fixes brought over, and merged back into `main` once it has
  shipped.
- **A fix found while a release is still local goes into that release.** Nothing is public until
  the tag is pushed, so the release commit is written again on top of the fix. 0.15.0's release
  commit was written on 2026-09-27 and held for fixes found after it, and 0.15.0 shipped with
  them on 2026-09-29.
- **A published version is never uploaded again.** PyPI refuses a file name it has had once,
  even after the file is deleted. A broken release is yanked on PyPI, which leaves it
  installable by an exact pin and hides it from every other resolve, and the next patch fixes
  it.
- **A patch leaves the story alone.** It does not change the `Version X.Y` line under the
  README's Status, and it does not touch the GitHub About text or topics. Its tag message and
  its release body are short: what it fixes, in a paragraph or two.

## Cutting a release

Eighteen steps, in this order. Nothing is released until step 9 pushes the tag. A tag cannot be
moved or deleted, a published GitHub Release cannot be changed, and no file can be uploaded to
PyPI twice. So CI proves the release branch before anything reaches `main`, all 22 files are
built and checked before the tag exists, and the Release stays a draft until PyPI holds them all.

The commands are for Git Bash on this project's Windows machine. A running MCP server holds
`.venv`'s `roboglot.exe` open there, and a plain `uv run` fails trying to replace it, so every
`uv run` below carries `--no-sync`.

Set the two versions once, here for 0.16.1, and a scratch directory outside the checkout for
everything the steps write:

```bash
v=0.16.1 last=0.16.0 out="$(mktemp -d)"
```

1. **Decide the number** from `[Unreleased]`'s headings, as above.

   ```bash
   awk '/^## \[Unreleased\]/ {f = 1; next} /^## \[/ {f = 0} f && /^### (Added|Changed|Deprecated|Removed)$/' CHANGELOG.md
   ```

   It prints the headings that make a minor, and for a patch it prints nothing.

   An entry under one of them that the table files elsewhere, such as a deleted picture under
   `Removed`, moves to its own heading first, since the headings are what the number is read
   from.
2. **Branch.** `git switch -c release/$v main`.

   **A patch while `main` holds work above patch level** starts from the last tag instead,
   `git switch -c release/$v v$last`, and brings each fix over with its changelog entry by
   `git cherry-pick -x`.
3. **Set the version.**

   ```bash
   uv run --no-sync python scripts/set_version.py $v
   uv lock
   ```

   It changes the eleven `__version__` lines and every window in the eleven
   `pyproject.toml` files, each [moved as above](#the-windows-between-the-packages).

   **Then by hand:**
   - the copies of the window in CONTRIBUTING.md, docs/adapters/writing-an-adapter.md and
     ADR-0037
   - the version in the `policy` line of the two `roboglot policy check` outputs quoted in
     docs/adapters/lerobot/README.md, which a check run on the release has to print
   - on a minor, the `Version X.Y` line under the README's Status, and with it each sentence
     of the README that says something is in no release yet, once this release has it.
4. **The changelog.**
   - **The heading.** `## [Unreleased]` becomes `## [X.Y.Z] — YYYY-MM-DD`, dated the day it
     ships, so a release that is held is dated again.
   - **The links at the foot.** `[Unreleased]:` compares `vX.Y.Z...HEAD`, and a new `[X.Y.Z]:`
     line compares the last tag with `vX.Y.Z` the way every line below it does.
   - **The opening.** A minor opens with a few paragraphs on what the release is, and a patch
     with a sentence or two.

   Once the note reads as it will ship, lock the new section:

   ```bash
   uv run --no-sync python scripts/changelog_lock.py add $v
   ```

   It writes the section's hash into `tests/golden/changelog_released.json`, and it takes only
   the newest released section, once.

   **What proves it:** from the dated heading until the lock is added
   `tests/test_changelog_lock.py` fails and names this command, which is the step.

   A sentence corrected in step 5 changes the bytes again. Run `update` as step 5 says, or put
   the correction in before the `add`.
5. **Read the note against the code.** Every release so far has found claims that went stale
   between writing and tagging.
   - **Read the surface's own diff.** `git diff v$last..HEAD -- tests/golden/public_surface.txt`
     lists every flag, default, tool and key that moved, once the last tag is 0.35.0 or later, the
     first with that file. Each line has an entry under the heading it needs.
   - **Read your corrections again after.** A correction made during the read is the likeliest
     sentence in the file to be wrong.
   - **Sweep every `used to`, `no longer` and `now`** against the last tag and not the commit
     before. A note written commit by commit compares each fix with a state no user ever
     installed. `git show v$last:<path>` is what users had, and
     `git log -S'<text>' v$last..HEAD` says when it changed.

   Then check that every released section is byte for byte what its lock holds:

   ```bash
   uv run --no-sync python scripts/changelog_lock.py
   ```

   It prints how many released sections are as locked, or names each one whose bytes moved and
   exits 1. `tests/test_changelog_lock.py` makes the same check in every gate.

   **A released section changes only on purpose,** and then with a reason, which the lock keeps
   beside the old and the new hash:

   `uv run --no-sync python scripts/changelog_lock.py update --accept "<why>"`

   The lock reads CRLF as LF and leaves `[Unreleased]` and the links at the foot alone.

   **Last, read PLAN.md's open items against the release the same way.** An item that lists what
   each release still owes the hardware, as the SO-101's does, names this release too when it
   changed what the item is about. Reflow what you splice in: `tests/test_docs.py` fails on a
   PLAN.md line that stops short in the middle of a sentence.
6. **Commit** `release: X.Y.Z`, with a body that says what the release is and what the read
   against the code changed.
7. **Run every gate on the release commit.**

   ```bash
   uv lock --check
   uv run --no-sync ruff check .
   uv run --no-sync ruff format --check .
   uv run --no-sync python -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
   uv run --no-sync mypy
   uv run --no-sync pytest -n auto -m "not serial"
   uv run --no-sync pytest -m serial
   GITHUB_ACTIONS=true uv run --no-sync pytest -n auto -m "not serial"
   GITHUB_ACTIONS=true uv run --no-sync pytest -m serial
   uv run --no-sync roboglot validate tasks/*.glot
   ```

   Without `--no-sync` and the lines this step adds, these are the lines of CI's `lint`, `types`
   and `test` jobs, and `test` runs the suite on Python 3.12, 3.13, 3.14 and 3.15 on Linux, and
   on 3.12 and 3.15 on macOS and Windows. Step 8 waits for all of them.

   - **The line before mypy** fails when `.venv` is not on 3.12, the oldest Python the packages
     declare and the first CI's `types` job checks. mypy reads the stubs of whatever Python
     `.venv` holds, and on another it would check that one and say nothing. `types` checks 3.15
     too, and step 8 waits for it.
   - **The second pair of pytest lines** is for what fails only on GitHub's runners, where Typer
     colours `--help` because `GITHUB_ACTIONS` is set.
   - **The packaging check,** a core wheel installed alone that must refuse and say what to
     install, is CI's `packaging` job, and it runs in the next step.
8. **Push the release branch and wait, then merge, push and wait again.**

   ```bash
   git push -u origin release/$v
   gh workflow run rosarm-contract.yml -R rokbenko/roboglot --ref release/$v
   gh run watch -R rokbenko/roboglot
   ```

   CI runs every job on a push to a release branch, so the exact commit the tag will name is
   proved before anything reaches `main`. The `rosarm contract` workflow runs on `main` and on
   pull requests alone, so the second line starts it by hand on the branch. Wait for both runs.

   ```bash
   git switch main
   git merge --no-ff release/$v -m "Merge release/$v: <the tag's clause>"
   git push origin main
   gh run watch -R rokbenko/roboglot
   ```

   **What has to pass,** on the release branch and again on `main`:
   - every job of the run, which its `ok` row sums up: `changes`, `lint`, the three `types`
     jobs, the eight test jobs, `coverage`, `lowest`, the two `vendors` jobs, `packaging`,
     `bridges`, `farend`, the two `onboard` jobs, `policy` and `workflows` (`docs` runs only
     on a pull request of pages alone)
   - the `rosarm contract` workflow's run, which a push to `main` starts when it moves anything
     under `adapters/rosarm/`, `adapters/rosbridge/` or `tests/rosarm_contract/`, or touches
     `tests/test_rosarm_contract.py`, `uv.lock` or the workflow's own file. A release's versions
     move the first two. A pull request over the same paths starts it too, and so does a run by
     hand.

   A red one stops the release here, with nothing tagged.

   **A patch cut from the last tag** stops after the first block, because `main` carries work
   the patch leaves out and its merge would carry that work too. Step 9 then tags the release
   commit, and the branch merges into `main` only at step 18.
9. **Build and check all 22 files, then tag the merge commit**, or on a patch cut from the last
   tag, the release commit. Either is the commit checked out after step 8, and a tag is there
   for good, so what it would ship is built from that commit and checked first:

   ```bash
   mkdir "$out/try-src"
   git archive HEAD | tar -x -C "$out/try-src"
   (cd "$out/try-src" && uv build --all-packages --out-dir "$out/try")
   uv run --no-sync python "$out/try-src/scripts/check_dist.py" "$out/try"
   uvx twine check --strict "$out"/try/*
   uv venv "$out/try-env" && uv pip install --python "$out/try-env" "$out"/try/*.whl
   export UV_PUBLISH_TOKEN="$(grep '^UV_PUBLISH_TOKEN=' .env | cut -d= -f2-)"
   uv publish --dry-run --check-url https://pypi.org/simple/ "$out"/try/*
   ```

   **What proves it:** `check_dist.py` ends on 22 files and nothing wrong, as step 10 explains,
   `twine` passes each README as PyPI will render it, the eleven wheels install together into
   one environment, and the dry run refuses no file. A failure stops the release here, with
   nothing tagged.

   Then the tag. Read its first line back, and it is pushed only if it names the commit
   checked out:

   ```bash
   git tag -a v$v -F "$out/tag.txt"
   git tag -n1 -l "v$v"
   test "$(git rev-parse "v$v^{commit}")" = "$(git rev-parse HEAD)" && git push origin v$v
   ```

   **The message** is, in this order:
   - a first line that is `vX.Y.Z:` and a lowercase clause, the one the merge carries
   - paragraphs on what changed
   - the line `Eleven distributions, one version between them:` naming all eleven
   - last, `The full note is in CHANGELOG.md.`

   **Its voice.** It goes out under the maintainer's name, so it keeps the first two rules of
   [How the reply is written](CONTRIBUTING.md#how-the-reply-is-written): no dash used as
   punctuation, with a hyphen only inside a name such as `roboglot-lerobot`, and none of the
   assistant tells. That section's rule on length is for a reply to one person, and a minor's
   release body has a heading for each theme.

   **Pushing the tag runs CI again on the same commit.** That run is for the record, since this
   order exists so that a red run never sits behind a tag that is already public.
10. **Build from the tag, never from the checkout.**

    ```bash
    mkdir "$out/src"
    git archive "v$v" | tar -x -C "$out/src"
    (cd "$out/src" && uv build --all-packages --out-dir "$out/dist")
    uv run --no-sync python "$out/src/scripts/check_dist.py" "$out/dist"
    ```

    **What proves it:** the last line it prints says 22 files and nothing wrong. Otherwise the
    script prints a line for each thing wrong and exits 1, and then none of the files is
    published.

    **What the script checks.** It opens all of them, eleven wheels and eleven sdists, and holds
    each to the tree it was run from, here the archive of the tag:
    - the names and the version
    - the licence, with LICENSE and NOTICE inside
    - the windows between the eleven
    - the classifiers and the addresses
    - `py.typed`
    - no test and no example's log
    - every link from each PyPI page, the core's, each adapter's, `roboglot-caap`'s and
      `roboglot-robolab`'s, into this repository at this version's tag
    - a size within its bound.

    CI's `packaging` job ran the same script on this commit in step 8, so a line here is first
    of all about the archive or the machine that built it.

    **Why not the checkout.** The core's wheel takes `roboglot/` and `tasks/` whole, and its
    sdist takes those and `bridge/`, so a file the checkout has and no commit does would ship.
    The archive holds exactly what the tag names.
11. **The GitHub Release, as a draft**, with all twenty-two attached:

    ```bash
    gh release create "v$v" --draft --verify-tag -R rokbenko/roboglot \
      --title "v$v <the tag's clause>" --notes-file "$out/body.md" "$out"/dist/*
    ```

    The title is the tag's first line without its colon. The body is in the tag's voice, with a
    heading for each theme in a minor and a paragraph or two in a patch. It stays a draft until
    step 13, because a published Release cannot be changed, and an upload that fails in step 12
    must not leave a Release that offers files PyPI does not have.
12. **Publish to PyPI, one name at a time, the core first.** Every other package depends on it,
    and a resolver that meets `roboglot-lerobot` before `roboglot` has nothing to resolve
    against. The rosarm package needs rosbridge's, and `roboglot-caap` the arm's, so each comes
    after the one it needs.

    ```bash
    export UV_PUBLISH_TOKEN="$(grep '^UV_PUBLISH_TOKEN=' .env | cut -d= -f2-)"
    for n in roboglot roboglot_microduck roboglot_lerobot roboglot_rosbridge roboglot_rosarm roboglot_open_duck roboglot_xlerobot roboglot_alohamini roboglot_toddlerbot roboglot_caap roboglot_robolab; do
      uv publish --check-url https://pypi.org/simple/ "$out"/dist/"$n"-"$v"[-.]* || break
    done
    ```

    The token lives in the repository's ignored `.env`, and nothing echoes it. `--check-url`
    skips a file PyPI already has, so the loop can run again after a partial upload, and it
    stops at the first name that fails.

    **A `429 Too many new projects created`** is PyPI's limit on new projects: four in any 24
    hours for one account, and four from one address, each slot free again a day after the
    project that took it. A refused upload spends nothing. So a release that brings more than
    four new names runs the loop again a day after the fourth went up, once a day until the last
    is on PyPI, and the Release stays a draft until then. A release whose projects all exist
    already meets no such limit.

    **The first release after 0.37.0 brings two new names,** `roboglot-caap` and
    `roboglot-robolab`, which is inside that limit. A new project needs a token for the whole
    account, since one scoped to a project cannot create another. Whether `roboglot-robolab`
    goes to PyPI at all is the maintainer's to decide before step 2: a core published without
    it would offer an extra, `roboglot[robolab]`, that names a package PyPI does not have.
13. **Compare every hash in three places, then publish the Release.**

    ```bash
    names="roboglot roboglot-microduck roboglot-lerobot roboglot-rosbridge roboglot-open-duck roboglot-xlerobot roboglot-alohamini roboglot-toddlerbot roboglot-rosarm roboglot-caap roboglot-robolab"
    (cd "$out/dist" && sha256sum *) | awk '{sub(/^\*/, "", $2); print "sha256:" $1, $2}' | sort > "$out/local.txt"
    for n in $names; do curl -s "https://pypi.org/pypi/$n/$v/json" | python -c "import json, sys; [print('sha256:' + u['digests']['sha256'], u['filename']) for u in json.load(sys.stdin)['urls']]"; done | tr -d '\r' | sort > "$out/pypi.txt"
    gh release view "v$v" -R rokbenko/roboglot --json assets --jq '.assets[] | "\(.digest) \(.name)"' | tr -d '\r' | sort > "$out/github.txt"
    (cd "$out" && wc -l < local.txt && diff local.txt pypi.txt && diff local.txt github.txt && echo "one hash each")
    ```

    **What proves it:** twenty-two lines, and no difference. PyPI's JSON is the verdict and the
    upload's output is not: it has reported files uploading that never appeared.

    **Then publish the Release,** and read it back:

    ```bash
    gh release edit "v$v" --draft=false --latest -R rokbenko/roboglot
    gh release view "v$v" -R rokbenko/roboglot --json isDraft,assets --jq '"draft \(.isDraft), \(.assets | length) files"'
    ```

    **What proves it:** `draft false, 22 files`. From here the Release cannot be changed.
14. **Wait for PyPI's simple index**, which is what `uv` resolves from:

    ```bash
    for n in $names; do curl -s -H 'Cache-Control: no-cache' "https://pypi.org/simple/$n/" | grep -cE -- "-$v(-py3-none-any\.whl|\.tar\.gz)#"; done
    ```

    **What proves it:** every line says 2.

    **`uvx` may still refuse for some minutes.** The check above asks the origin, where a client
    with an empty cache takes what the CDN holds, for as long as the index's `max-age` of ten
    minutes.
    - A minute after the 0.15.0 and 0.16.0 uploads the first `uvx` found no solution, while
      PyPI's JSON already listed every file.
    - After the 0.30.1 upload every line said 2 and `uvx` went on refusing for about five
      minutes, with `only roboglot-microduck<=0.30.0 is available`.

    Nothing is wrong with a release that says that. Wait a minute and run the next step again
    from a new empty cache, and stop only if it outlasts the ten minutes.
15. **Smoke the published release from an empty cache**, on the oldest Python the project
    declares, 3.12, which a real SO-101 can use, and on the newest, 3.15 as of 0.35.0.

    ```bash
    export UV_CACHE_DIR="$(mktemp -d)" ROBOGLOT_MEMORY_DIR="$(mktemp -d)"
    for py in 3.12 3.15; do
      uvx --python $py --refresh --from "roboglot[microduck]==$v" roboglot run hello-world --robot microduck:mock --llm fake
    done
    uvx --refresh --from "roboglot==$v" roboglot run hello-world
    ```

    **What proves it:**
    - **The first run's** header says `0 notes, 0 earlier runs` on its `memory` line.
    - **The second's** says `0 notes, 1 earlier runs`: it read the episode of the run before it.
    - **The last** installs no body, so it must refuse with `no robot adapter is installed` and
      the line that installs one, and run nothing.

    The scratch memory keeps the smoke out of the maintainer's own.

    **A release that touched the arm's policy path** also runs this, whose `policy` line names
    the new version:

    `uvx --refresh --from "roboglot[lerobot]==$v" roboglot policy check --policy scripted:sweep`
16. **Dispatch the drift job on `main`** when the release moved a pin or a `READ_ON`, so the
    issue `upstream-drift.yml` keeps for that upstream closes the same day rather than the next
    night.

    ```bash
    gh workflow run upstream-drift.yml --ref main -R rokbenko/roboglot
    ```

17. **The About text, the topics and the homepage** change only for a minor or a major whose
    positioning changed: `gh repo edit rokbenko/roboglot --description "..."`, within
    GitHub's 350 characters, at most 20 topics, and `--homepage`, which is the core's PyPI
    page, `https://pypi.org/project/roboglot/`, while the project has no site of its own.
18. **A patch cut from the last tag** merges `release/X.Y.Z` into `main` now, with `--no-ff`,
    and `main`'s `[Unreleased]` loses the entries that shipped in it. Then, for every release,
    the release branch leaves GitHub once `main` holds it: `git push origin --delete release/$v`.
