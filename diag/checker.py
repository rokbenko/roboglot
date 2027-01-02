"""checker.py RUN STAGE PARTS ASKED MOST_LOST: whether each episode is there once, by the ledgers and by the simulator's
rows, and how many ended by a fault that was not the pilot's. It reads what the PC has and nothing else."""
import collections
import glob
import json
import pathlib
import sys

run, stage, parts, asked, most_lost = pathlib.Path(sys.argv[1]), sys.argv[2], *map(int, sys.argv[3:])
closed, begun, rows, machines, hows = (collections.Counter() for _ in range(5))
videos = 0
for k in range(1, parts + 1):
    root, on, how = run / "parts" / f"{stage}-{k}", "", {}
    for line in (root / "ledger.jsonl").read_text("utf-8").splitlines():
        e = json.loads(line)
        key = e.get("task"), e.get("run")
        if e["event"] == "runner":
            on = e["machine"].rsplit("-", 1)[0]
        elif e["event"] == "begin":
            begun[key] += 1
            machines[on] += 1
        elif e["event"] == "grounded":
            begun[key] -= 1
        elif e["event"] == "ended":
            how[key] = e["how"]
        elif e["event"] == "closed":
            closed[key] += 1
    hows.update(how.values())
    for path in glob.glob(f"{root}/slots/*/*/output/episode_results.jsonl"):
        rows.update((row["env_name"], row["run"]) for row in map(json.loads, open(path, encoding="utf-8")))
    videos += len(glob.glob(f"{root}/slots/*/*/output/*/*.mp4"))
FAULTS = {"session_failed", "outage", "refused", "stopped", "engine_died", "no_picture", "runner_died"}
lost = sum(count for how, count in hows.items() if how in FAULTS)
print(f"{stage}: {len(closed)} of {asked} episodes, begun on {dict(machines)}, ended {dict(hows)}, {lost} lost, {videos} videos")
bad = []
for name, found in (("closed", closed), ("begun", begun), ("rows", rows)):
    if len(+found) != asked or any(count != 1 for count in found.values()):
        bad.append(f"{name}: {len(+found)} episodes, and {[key for key, count in found.items() if count != 1]} not once")
if lost > most_lost:
    bad.append(f"{lost} are lost, and {most_lost} were to be expected at most")
print(*(bad or ["each episode was flown once, and none is missing"]), sep="\n")
sys.exit(bool(bad))
