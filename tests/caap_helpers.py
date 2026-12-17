"""What the tests of roboglot-caap's sandbox share: a test that needs the sandbox's child runs only
where the host starts one, which is Windows for now."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest

from roboglot_caap.runner.policy_host import PolicyHost, SandboxRefused

ANY_PROGRAM = "PARAMS = {}\ndef run(s):\n    return 'done'\n"


def skip_where_the_host_refuses() -> None:
    """Skip the test or fixture that calls this where the host starts no child, with the host's
    own refusal as the reason. Programs run on Windows only for now, so everywhere else the host
    must refuse before any process starts. A host that starts one there, or runs the program,
    fails the test loudly instead of letting it skip."""
    if sys.platform == "win32":
        return
    started: list[Any] = []

    def no_process(self: subprocess.Popen[Any], args: Any, *rest: Any, **kw: Any) -> None:
        started.append(args)
        raise AssertionError(f"the host started a process on {sys.platform}: {args!r}")

    with pytest.MonkeyPatch.context() as patch:
        # every Popen, however it was imported, starts its process here
        patch.setattr(subprocess.Popen, "_execute_child", no_process)
        try:
            result = PolicyHost(timeout_s=5).run_policy(ANY_PROGRAM, object())
        except SandboxRefused as refused:
            reason = str(refused)
        else:
            pytest.fail(f"the host ran a program on {sys.platform}, where it refuses: {result}")
    assert not started, f"the host started a process on {sys.platform}: {started}"
    pytest.skip(reason)
