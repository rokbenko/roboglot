"""What the records of each flight say, in numbers that two simulators can be held against each other by.

    python facts.py --out FILE FOLDER [FOLDER ...]     RoboLab's own recordings, run_*.hdf5 below slots/N/TASK/
    python facts.py --out FILE --truth FILE [FILE ...] the records of Claude's practice simulator, a line a step

For every flight: where each thing stood as it began, and every closing of the hand, with what came up in it,
how far that slid along the fingers, and whether the hand lost it before it was told to open. Both kinds of
record go through the same counting. It needs numpy, and h5py for RoboLab's, which RoboLab's own Python has.
It reads where every object is, so it is for Claude and Rok after a flight and never for the pilot.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

DT = 1 / 15
UP_M = 0.005  # so far up a thing has come along
MOVES_M_S = 0.02  # from this speed of the hand on the arm counts as moving
GONE_M = 0.06  # so far from where it was held it is gone
TABLE = "table"


def axes(q):
    """Where the fingers point, one row a step, from quaternions w, x, y, z."""
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], axis=1)


def closings(told, ee, along, things):
    """Every time the hand was told to close, until it was told to open."""
    count = min(len(told), len(ee), *(len(v) for v in things.values()))
    told, ee, along = told[:count], ee[:count], along[:count]
    speed = np.r_[0, np.linalg.norm(np.diff(ee, axis=0), axis=1)] / DT
    begins = (np.where(told[1:] & ~told[:-1])[0] + 1).tolist()
    if count and told[0]:
        begins.insert(0, 0)
    for t0 in begins:
        opens = np.where(~told[t0:])[0]
        end = t0 + int(opens[0]) if len(opens) else count
        one = {"from": t0, "to": end, "thing": None}
        best = None
        for name, pose in things.items():
            up = np.where(pose[t0:end, 2] > pose[t0, 2] + UP_M)[0]
            if not len(up):
                continue
            first = t0 + int(up[0])
            near = float(np.linalg.norm(pose[first, :3] - ee[first] - 0.15 * along[first]))
            follows = min(first + 3, end - 1)
            went = np.linalg.norm((pose[follows, :3] - pose[first, :3]) - (ee[follows] - ee[first]))
            if near < 0.25 and went < 0.03 and (best is None or near < best[0]):
                best = near, name, first
        if best:
            _, name, first = best
            pose = things[name][:, :3]
            rel = np.einsum("ij,ij->i", pose - ee, along)  # along the fingers, from the hand
            away = np.linalg.norm(pose - ee, axis=1)
            lost = np.where(np.abs(away[first:end] - away[first]) > GONE_M)[0]
            last = first + int(lost[0]) if len(lost) else end - 1
            one |= {
                "thing": name,
                "lost": bool(len(lost)),
                "held_s": round((last - first) * DT, 2),
                "up_mm": round(1000 * float(pose[first : last + 1, 2].max() - pose[t0, 2])),
            }
            moving = [t for t in range(max(t0, first - 1) + 1, last + 1) if speed[t] >= MOVES_M_S]
            if len(moving) >= 4:
                slid = np.cumsum([0.0, *(1000 * float(rel[t] - rel[t - 1]) for t in moving)])
                secs = DT * np.arange(len(slid))
                half = float(np.interp(0.5, secs, slid))
                lean = np.degrees(np.arccos(np.clip(-np.median(along[moving, 2]), -1, 1)))
                one |= {"slid_all_mm": round(float(slid[-1]), 1), "slid_mm": round(half, 1), "lean": round(float(lean))}
                if secs[-1] > 0.8:
                    one["then_mm_s"] = round((float(slid[-1]) - half) / (float(secs[-1]) - 0.5), 1)
        yield one


def came_to(told, ee, turn, things):
    """A flight in numbers. `things` has x, y, z, w, x, y, z of each, one row a step."""
    return {
        "steps": len(told) - 1,
        "start": {name: np.round(pose[0], 5).tolist() for name, pose in things.items()},
        "end": {name: np.round(pose[-1], 5).tolist() for name, pose in things.items()},
        "closings": list(closings(told, ee, axes(turn), things)),
    }


def of_robolab(folders):
    """The recordings below these folders, by task and run. What cannot be read is named and left out."""
    import h5py

    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "**", "run_*.hdf5"), recursive=True)):
            parts = path.replace("\\", "/").split("/")
            task = parts[parts.index("slots") + 2] if "slots" in parts[:-3] else parts[-2]
            run = int(re.search(r"run_(\d+)", parts[-1])[1])
            try:
                with h5py.File(path, "r") as recording:
                    data = recording["data"] if "data" in recording else recording
                    for demo in data:
                        d = data[demo]
                        if "actions" not in d or "states/rigid_object" not in d:
                            continue
                        group = d["states/rigid_object"]
                        things = {n: group[f"{n}/root_pose"][:].astype(float) for n in group if n != TABLE}
                        told = d["actions"][:][:, -1].astype(float) > 0.5
                        ee, turn = (d[f"ee_pose/{x}"][:].astype(float) for x in ("position", "orientation"))
                        if len(told) and things:
                            yield task, run, {"of": path, **came_to(told, ee, turn, things)}
            except (OSError, KeyError) as wrong:  # RoboLab holds the recording of the flight that is in the air
                print(f"left out: {path}: {wrong!r}"[:300], file=sys.stderr)


def of_practice(paths):
    """The same from the lines that Claude's simulator writes. A flight that began anew counts from there."""
    for path in paths:
        flights = {}
        with open(path, encoding="utf-8") as lines:
            for line in lines:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                key = row["task"], row["run"]
                if row["step"] == 0 or key not in flights:
                    flights[key] = []
                flights[key].append(
                    (
                        bool(row["closing"]),
                        row["tool"],
                        {n: [*t["at"], *t["q"]] for n, t in row["things"].items() if n != TABLE and "v" in t},
                    )
                )
        for (task, run), rows in flights.items():
            tool = np.array([r[1] for r in rows], dtype=float)
            things = {n: np.array([r[2][n] for r in rows], dtype=float) for n in rows[0][2]}
            told = np.array([r[0] for r in rows])
            if things:
                yield task, run, {"of": os.path.basename(path), **came_to(told, tool[:, :3], tool[:, 3:], things)}


def main():
    said = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    said.add_argument("--out", required=True)
    said.add_argument("--truth", action="store_true")
    said.add_argument("paths", nargs="+")
    asked = said.parse_args()
    found = {}
    for task, run, facts in (of_practice if asked.truth else of_robolab)(asked.paths):
        found[f"{task}/{run}"] = facts  # of one flown twice the later one, as the folders are named
    with open(asked.out + ".new", "w", encoding="utf-8", newline="\n") as out:
        json.dump(found, out, separators=(",", ":"))
    os.replace(asked.out + ".new", asked.out)
    grips = [one for facts in found.values() for one in facts["closings"]]
    came = [one for one in grips if one["thing"]]
    print(
        f"{len(found)} flights: the hand closed {len(grips)} times, something came up with it"
        f" {len(came)} times, and {sum(one['lost'] for one in came)} of those it lost"
    )
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
