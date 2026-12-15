"""The digest and the verb list of every manifest the Microduck can describe.

`tests/test_microduck_body.py` holds the code to `manifest_digests.json`, which is how a refactor
of the family says it changed no description: a digest changes with anything a pilot or a peer
reads off a manifest, and the verb list says in what order. Run
`uv run python -m tests.golden.manifest_digests` only when a manifest is meant to change, and say
why in the commit: a digest is the fingerprint a LAN announce carries (`roboglot.lan.txt`).
This is on its own and not in `generate.py`, which writes the task files' hashes and the log lines.

Only robots Roboglot ships are here. The stand-in body of `tests/fake_robotd.py` is not a robot,
so what it is offered is held by the tests that use it and not by a fingerprint.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

GOLDEN = Path(__file__).resolve().parent / "manifest_digests.json"

TRI = (None, True, False)
"""What a connection may say of a thing, and what a description says before one: yes, no, unset."""


def digests() -> dict[str, Any]:
    """Every manifest over what a connection can settle: `{body: {case: digest}}`, and `verbs`,
    what each digest offers in order."""
    from roboglot_microduck import BACKENDS, microduck_manifest

    microduck: dict[str, str] = {}
    verbs: dict[str, list[str]] = {}
    for backend, camera, places, fov in itertools.product(
        BACKENDS, (True, False), TRI, (None, 62.2)
    ):
        manifest = microduck_manifest(
            backend,
            camera=camera,
            camera_fov_deg=fov,
            camera_fov_assumed="the words of an assumption" if fov else None,
            places=places,
        )
        digest = manifest.digest()
        microduck[f"{backend} {camera} {places} {fov}"] = digest
        verbs[digest] = manifest.verb_names()
    return {"microduck": microduck, "verbs": verbs}


def main() -> int:
    GOLDEN.write_text(
        json.dumps(digests(), indent=0, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {GOLDEN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
