## What

<!-- One or two sentences. Link the issue if there is one. -->

## Kind of change

- [ ] New or changed **verb** (core in `roboglot/verbs/core.py`, or an extension in `adapters/<name>/src/roboglot_<name>/verbs.py`)
  - it has a `VerbSpec` in the owning manifest (without one it does not exist)
  - I updated `docs/concepts/architecture.md` and the README's verb table
  - `roboglot list-verbs --robot <adapter>:<backend>` shows it
- [ ] New or changed **`.glot` file** (`tasks/`): `roboglot validate` passes and I ran it with `--llm fake`
- [ ] **Adapter or upstream API**
  - every upstream name is in that adapter's own `upstream_api.py` (`adapters/<name>/src/roboglot_<name>/upstream_api.py`), marked `VERIFIED` (with a pinned link) or `UNVERIFIED`
  - the adapter's page, `docs/adapters/<name>/README.md`, is updated
- [ ] Docs only
- [ ] Other

## Checklist

- [ ] What CI's `lint`, `types` and `test` jobs run passes locally, in that order, on one Python (CI runs the tests on Python 3.11, 3.12, 3.13, 3.14 and 3.15 on Linux, and on 3.11 and 3.15 on macOS and Windows):

  ```bash
  uv lock --check
  uv run ruff check .
  uv run ruff format --check .
  uv run mypy
  uv run pytest -n auto -m "not serial"
  uv run pytest -m serial
  uv run roboglot validate tasks/*.glot
  ```

- [ ] No network calls in tests; no API keys needed
- [ ] No upstream assets added, from any project: no logos, meshes (`.stl`), MJCF or URDF, ONNX policies, keyframes or videos
- [ ] CHANGELOG.md updated under *Unreleased*

<!--
What happens next: your commits are merged as they are, under your name, and never
squashed or retyped. Anything that needs fixing on top lands in separate commits so you
can see exactly what changed after you and why, and the review comment lists everything
that was found rather than just a verdict.

Two things worth doing before you open this: rebase on `main` (a checklist ticked against
an old base is not evidence about the merge), and check that any claim you make in prose is
actually true of the code, because that is where this project's honesty tends to leak.
Details in CONTRIBUTING.md, under "How your PR gets handled".
-->
