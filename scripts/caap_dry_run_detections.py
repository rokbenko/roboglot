"""Capture CaaP's own detections from CaaP's own simulator, for the dry run's check.

The dry run's world (`roboglot_caap.so101.dryrun.world`) finds the cube as CaaP's simulator found
it, drawing the same noise in the same order. This runs CaaP's own episodes, on CaaP's own
interpreter, which has MuJoCo, and notes every `detect_cube` call: the reading and the look jitter
at the call, how many fresh arrivals at the look pose came before it, where MuJoCo had the cube
then, and what the call returned. It notes what `reset` drew as well. Nothing CaaP's simulator does
is changed: `detect_cube`, `reset` and `set_joints` are wrapped only to note. The episodes are
`caap.sim_runner.run_episode(src, SimBackend(), seed, speed_scale=0.5)` with CaaP's own sandboxed
host: the seed program on placements 100, 104, 126 and 139, and nemotron-default-reasoning's final
program on placement 113. Each run's record has to be the one CaaP committed, or nothing is
written. `tests/test_caap_dry_run.py` holds the world to what this writes.

    export PYTHONDONTWRITEBYTECODE=1 CAAP_CAMERA=0
    <CaaP's python> -B scripts/caap_dry_run_detections.py CAAP            # compare with the file
    <CaaP's python> -B scripts/caap_dry_run_detections.py CAAP --write    # rewrite the file

CAAP is the checkout, at the commit the file names. `-B` and PYTHONDONTWRITEBYTECODE keep bytecode
out of both trees, and CaaP's checkout and interpreter are only read.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import math
import platform
import subprocess
import sys
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CAPTURE = REPO / "tests" / "golden" / "caap_dry_run_detections.json"

RUNS = (
    ("policies/seed_policy.py", "seed_policy", (100, 104, 126, 139)),
    (
        "results/simulation/nemotron-default-reasoning/20261202-115149-pick_place_bowl/"
        "policy_final.py",
        "nemotron-default-reasoning",
        (113,),
    ),
)
"""Each program, the held-out records it is read against, and its placements."""

HELD_OUT = "results/simulation/held-out"
COMPARED = ("success", "refusals", "recoveries", "error")
COMPARED_NOTES = ("returned", "marks", "log", "env", "cube_xy", "gripper_at_grasp")
"""What of a run's record has to be CaaP's committed record's, field by field."""


def read(caap: Path, rel: str) -> str:
    with open(caap / rel, encoding="utf-8", newline="") as f:
        return f.read()


def committed(caap: Path, name: str, seed: int) -> dict[str, Any]:
    """CaaP's held-out record of `name` on placement `seed`."""
    with open(caap / HELD_OUT / f"{name}.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip() and (row := json.loads(line))["seed"] == seed:
                return row
    raise KeyError(f"{name} has no held-out record of placement {seed}")


def noted(sim_backend: type, joints: Sequence[str]) -> type:
    """CaaP's SimBackend with every reset and detection noted, and nothing else changed."""

    class Noted(sim_backend):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.resets: list[dict[str, Any]] = []
            self.arrivals = 0
            super().__init__()

        def _cube(self) -> dict[str, Any]:
            a = self._cube_qadr
            return {
                "xyz": [float(v) for v in self.data.qpos[a : a + 3]],
                "quat": [float(v) for v in self.data.qpos[a + 3 : a + 7]],
                "yaw_deg": float(self.cube_yaw_deg()),
            }

        def reset(self, seed: int | None = None) -> Any:
            scene = super().reset(seed)
            self.arrivals = 0
            self.resets.append({"cube": self._cube(), "bias_m": [float(v) for v in self._bias]})
            return scene

        def set_joints(self, target: Any) -> Any:
            before = self._at_look
            out = super().set_joints(target)
            if self._at_look and not before:
                self.arrivals += 1
            return out

        def detect_cube(self) -> Any:
            reading = self.get_joints()
            call = {
                "t_s": float(self.now()),
                "reading": [float(reading[j]) for j in joints],
                "jitter": [float(v) for v in self._look_jitter],
                "arrivals": self.arrivals,
                "cube": self._cube(),
            }
            det = super().detect_cube()
            call["detection"] = None
            if det is not None:
                call["detection"] = {
                    "x": det.x,
                    "y": det.y,
                    "yaw_deg": det.yaw_deg,
                    "u": det.u,
                    "v": det.v,
                    "conf": det.conf,
                }
            self.calls.append(call)
            return det

    return Noted


def episode(
    sim_runner: Any, backend_class: type, caap: Path, program: str, name: str, seed: int
) -> tuple[dict[str, Any], list[str]]:
    """One of CaaP's episodes with its detections noted, and what of its record differs from
    CaaP's committed one."""
    backend = backend_class()
    try:
        _, record = sim_runner.run_episode(read(caap, program), backend, seed, speed_scale=0.5)
        hold_rad = float(backend._q_hold)
    finally:
        backend.close()
    got, want = record.to_dict(), committed(caap, name, seed)
    differs = [key for key in COMPARED if got[key] != want[key]]
    differs += [
        f"notes.{key}" for key in COMPARED_NOTES if got["notes"].get(key) != want["notes"].get(key)
    ]
    start = got["notes"]["cube_xy"]
    first = next((c["detection"] for c in backend.calls if c["detection"] is not None), None)
    error_mm = (
        None if first is None else 1000.0 * math.hypot(first["x"] - start[0], first["y"] - start[1])
    )
    return {
        "program": program,
        "seed": seed,
        "placement": f"seed{seed}",
        "reset": backend.resets[-1],
        "detections": backend.calls,
        "first_error_mm": error_mm,
        "hold_rad": hold_rad,
        "record": {key: got[key] for key in COMPARED}
        | {"returned": got["notes"]["returned"], "cube_xy": start},
    }, differs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("caap", type=Path, help="a CaaP checkout")
    parser.add_argument("--write", action="store_true", help="rewrite the capture")
    args = parser.parse_args(argv)
    caap = args.caap.resolve()
    sys.path[:0] = [str(caap)]
    sim_runner = importlib.import_module("caap.sim_runner")
    backend_sim = importlib.import_module("caap.backend_sim")
    joints = importlib.import_module("caap.types").JOINTS
    backend_class = noted(backend_sim.SimBackend, joints)
    runs, wrong = [], []
    for program, name, seeds in RUNS:
        for seed in seeds:
            run, differs = episode(sim_runner, backend_class, caap, program, name, seed)
            runs.append(run)
            wrong += [f"{name} on placement {seed}: {key}" for key in differs]
            found = sum(call["detection"] is not None for call in run["detections"])
            error = run["first_error_mm"]
            print(
                f"{name} {seed}: {len(run['detections'])} detections, {found} found, the first "
                f"{'none' if error is None else f'{error:.3f} mm'} off the cube"
            )
    if wrong:
        print("these differ from CaaP's committed records:\n" + "\n".join(wrong))
        return 1
    git = ["git", "-C", str(caap), "rev-parse", "HEAD"]
    commit = subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()
    capture = {
        "about": (
            "CaaP's own detections in CaaP's own simulator (caap/backend_sim.py at caap_commit, on "
            "MuJoCo): each detect_cube call of five episodes, with the reading and the look jitter "
            "at the call, the fresh arrivals at the look pose before it, where MuJoCo had the "
            "cube, and what came back, and what each episode's reset drew. Written by "
            "scripts/caap_dry_run_detections.py --write on CaaP's own interpreter, from episodes "
            "whose records are CaaP's committed held-out records; tests/test_caap_dry_run.py holds "
            "the dry run's world to it."
        ),
        "caap_commit": commit,
        "mujoco": version("mujoco"),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "written": datetime.date.today().isoformat(),
        "joints": list(joints),
        "runs": runs,
    }
    if not args.write:
        with open(CAPTURE, encoding="utf-8") as f:
            kept = json.load(f)
        same = kept["runs"] == runs and kept["caap_commit"] == commit
        print("the same as the capture" if same else "not the same as the capture")
        return 0 if same else 1
    with open(CAPTURE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(capture, f, indent=1)
        f.write("\n")
    print(f"wrote {CAPTURE.relative_to(REPO).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
