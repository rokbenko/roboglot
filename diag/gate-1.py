"""Gate 1: the practice tasks as they have just been flown in Isaac Sim, beside the last time there and beside Claude's
own simulator, which both had the same tasks and the same starts.

    python gate-1.py --mine mine-35.json --last last-35.json --out gate-1.md [--start] FOLDER [FOLDER ...]
    python gate-1.py --keep last-35.json --called "30 December 2026" FOLDER [FOLDER ...]

FOLDER is an experiment's folder. A later one has what an earlier one lost to a fault. It reads their ledgers, and
facts.json where facts.py has written one, and needs nothing but Python. It may be asked while the machine still flies:
then the page says how far it is. --start says of the first flight whether it began from the same place. --keep writes
these flights down as the next time's `last`.
"""

import argparse
import json
import math
import os
import sys
import time

FAULTS = "session_failed", "outage", "refused", "stopped", "engine_died", "no_picture", "runner_died"
SAME_MM = 10
SLID_MM = 5
CALLED = {"moonshotai/Kimi-K3.1-Pro": "Kimi K3.1 Pro", "claude-opus-5-6": "Claude Opus 5.6"}


def lines_of(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as lines:
            for line in lines:
                try:
                    said = json.loads(line)
                except ValueError:  # the last line, half written
                    continue
                if isinstance(said, dict):
                    yield said
    except FileNotFoundError:
        return


def flown(folder):
    """What every flight of this folder came to, and the hours that it took: {task: {...}}, hours."""
    found, times = {}, []
    for e in lines_of(os.path.join(folder, "ledger.jsonl")):
        kind, task = e.get("event"), e.get("task")
        times.append(e.get("time") or 0)
        if e.get("run") != 0 or not task:
            continue
        one = found.setdefault(task, {})
        if kind == "begin":
            one.clear()
            one["began"] = e["time"]
        elif kind == "ended":
            told = e.get("told") or {}
            one.update(how=e.get("how"), answers=told.get("turns"), usd=told.get("cost_usd"))
            one["minutes"] = (e["time"] - one.get("began", e["time"])) / 60
        elif kind == "row_lost":
            one["how"] = "engine_died"
        elif kind == "closed":
            one.update(won=bool(e.get("success")), steps=e.get("steps"), closed=True)
    try:
        with open(os.path.join(folder, "facts.json"), encoding="utf-8") as facts:
            for key, its in json.load(facts).items():
                task, _, run = key.partition("/")
                if run == "0" and task in found:
                    found[task].update(start=its["start"], closings=its["closings"])
    except (FileNotFoundError, ValueError):
        pass
    return found, (max(times) - min(times)) / 3600 if times else 0.0


def together(folders):
    """Each task's flight that counts, those in the air, those that a fault ended, the hours, the dollars, who flew."""
    good, air, lost, hours, spent, llm = {}, set(), {}, 0.0, 0.0, ""
    for folder in folders:
        found, took = flown(folder)
        hours += took
        try:
            with open(os.path.join(folder, "experiment.json"), encoding="utf-8") as said:
                llm = json.load(said)["frozen"]["llm"]
        except (FileNotFoundError, ValueError, KeyError):
            pass
        for task, one in found.items():
            spent += one.get("usd") or 0
            if one.get("closed") and one.get("how") not in FAULTS:
                good[task] = one
                lost.pop(task, None)
            elif one.get("how") in FAULTS:
                lost[task] = one
            elif "began" in one:
                air.add(task)
    return good, air - set(good), {t: o for t, o in lost.items() if t not in good}, hours, spent, llm


def name_of(llm):
    return CALLED.get(llm, llm or "the LLM")


def cell(one):
    if not one:
        return "not flown"
    said = "won" if one["won"] else "**lost**"
    return said + (f", {one['steps']} steps" if one.get("steps") is not None else "")


def far(before, now):
    """How far the things of one task began from where they began before: the most, in mm, and which."""
    each = [(1000 * math.dist(before[name][:3], now[name][:3]), name) for name in before if name in now]
    return max(each) if each else (None, "")


def hand(flights):
    """The hand's closings over these flights, in numbers."""
    every = [one for flight in flights for one in flight["closings"]]
    came = [one for one in every if one["thing"]]
    kept = [one for one in came if not one["lost"]]
    slid = sum(abs(one.get("slid_all_mm", 0)) > SLID_MM for one in kept)
    return len(every), len(came), sum(one["lost"] for one in came), slid


def share(part, of):
    return f"{part}, or {100 * part / of:.0f} %" if of else "0"


def by_luck(one, other):
    """How often luck alone makes at least such a difference, where tasks that end otherwise fall to either side alike."""
    n, least = one + other, min(one, other)
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(least + 1)) / 2**n) if n else 1.0


def page(mine, last, good, air, lost, hours, spent, llm):
    tasks, then, who = mine["tasks"], last["tasks"], name_of(llm)
    both = [t for t in tasks if t in good]
    n, won = len(both), sum(good[t]["won"] for t in both)
    out = [
        f"# Gate 1: {who} on the {len(tasks)} practice tasks",
        "",
        f"*Made from the flights' own records on {time.strftime('%d %B %Y, %H:%M').lstrip('0')}. {n} of {len(tasks)} flights are in"
        + (f", and {len(air)} in the air" if air else "")
        + ".*",
        "",
    ]
    if not n:
        return [*out, "Nothing has landed yet."]
    there = [t for t in both if t in then]
    was, here = sum(then[t]["won"] for t in there), sum(tasks[t]["won"] for t in both)
    up = [t for t in there if good[t]["won"] and not then[t]["won"]]
    down = [t for t in there if then[t]["won"] and not good[t]["won"]]
    luck = by_luck(len(up), len(down))
    out += [
        f"**{won} of {n} are won now in Isaac Sim. Of the same ones {was} of {len(there)} were won there on {last['called']},"
        f" and {here} of {n} in Claude's simulator.**",
        "",
        f"Against {last['called']}, {len(up)} are won that were lost then, and {len(down)} are lost that were won then."
        + (
            f" Luck alone makes such a difference, or a larger one, in {100 * luck:.0f} of 100 cases."
            if up or down
            else ""
        ),
        "",
        f"| | Now, in Isaac Sim | {last['called']}, in Isaac Sim | Claude's simulator |",
        "|---|---|---|---|",
        f"| Who flew | {who} | {name_of(last.get('llm'))} | {name_of(mine.get('llm'))} |",
        f"| Won | **{won} of {n}** | {was} of {len(there)} | {here} of {n} |",
    ]
    for name, what in ("steps", "Steps of the robot"), ("answers", "Answers of the LLM"):
        sums = [sum(some[t].get(name) or 0 for t in of) for some, of in ((good, both), (then, there), (tasks, both))]
        out.append(f"| {what} | {sums[0]:,} | {sums[1]:,} | {sums[2]:,} |")
    dear = [sum(then[t].get("usd") or 0 for t in there), sum(tasks[t].get("usd") or 0 for t in both)]
    out.append(f"| By the list prices | ${spent:.2f} | ${dear[0]:.2f} | ${dear[1]:.2f} |")
    out.append(f"| Hours for all of it | {hours:.1f} | {last.get('hours') or 0:.1f} | |")
    known = [t for t in there if all("closings" in some[t] for some in (good, then, tasks))]
    if known:
        rows = zip(*(hand([some[t] for t in known]) for some in (good, then, tasks)), strict=True)
        closed, came, gone, slid = ([*one] for one in rows)
        out += [
            "",
            "## The hand",
            "",
            f"Counted from where everything was at every step of {len(known)} flights, by the same program each time.",
            "",
            f"| | Now, in Isaac Sim | {last['called']}, in Isaac Sim | Claude's simulator |",
            "|---|---|---|---|",
            "| Times the hand closed | " + " | ".join(map(str, closed)) + " |",
            "| Something came up with it | " + " | ".join(map(share, came, closed)) + " |",
            "| Of these it lost before it opened | " + " | ".join(map(share, gone, came)) + " |",
            f"| Of these it kept, but they slid by over {SLID_MM} mm | " + " | ".join(map(share, slid, came)) + " |",
        ]
        off = [(t, *far(then[t]["start"], good[t]["start"])) for t in known if "start" in good[t] and "start" in then[t]]
        moved = [f"{t.removesuffix('Task')} (`{name}`, {mm / 10:.0f} cm)" for t, mm, name in off if mm is not None and mm > SAME_MM]
        out += [
            "",
            f"In {len(off) - len(moved)} of {len(off)} tasks everything began within {SAME_MM} mm of where it began in Isaac Sim on"
            f" {last['called']}." + (f" In the others: {', '.join(moved)}." if moved else ""),
        ]
    out += [
        "",
        "## Every task",
        "",
        f"What ended otherwise than on {last['called']} comes first.",
        "",
        f"| Task | Now, in Isaac Sim | {last['called']}, in Isaac Sim | Claude's simulator |",
        "|---|---|---|---|",
    ]

    def order(task):
        if task not in good:
            return 3, True, task
        return 0 if task in up or task in down else 1 if not good[task]["won"] else 2, good[task]["won"], task

    for t in sorted(tasks, key=order):
        if t in air:
            now = "in the air"
        elif t in lost:
            now = f"broken off by a fault that was not the LLM's ({lost[t]['how'].replace('_', ' ')})"
        else:
            now = cell(good.get(t))
        out.append(f"| {t.removesuffix('Task')} | {now} | {cell(then.get(t))} | {cell(tasks[t])} |")
    out += [
        "",
        "## What this does not say",
        "",
        "* **One flight a task, each time.** The sum over all of them says something, and a single row little.",
        "* **Such a round sees large differences only,** of about 15 points or more.",
        "* **It is no leaderboard score.** These are practice tasks, which our code was mended on, with everything moved by up to"
        " 10 cm. The check flies 24 tasks that nobody has practised.",
    ]
    return out


def begun(task, mine, last, now):
    """Of one flight: whether everything stood where it stood before, and how the grips went."""
    yield f"{task}: {'won' if now['won'] else 'lost'} now."
    if "start" not in now:
        yield "There is no count of its recording."
        return
    for where, one in (f"Isaac Sim on {last['called']}", last["tasks"].get(task)), ("Claude's simulator", mine["tasks"].get(task)):
        if not one or "start" not in one:
            continue
        mm, name = far(one["start"], now["start"])
        if mm is None:
            yield f"NOT ONE THING HAS THE SAME NAME as in {where}: {sorted(one['start'])} there, {sorted(now['start'])} here. TELL CLAUDE"
        elif mm <= SAME_MM:
            yield f"It began as in {where}: nothing stood more than {mm:.1f} mm from its place there."
        else:
            yield f"It began otherwise than in {where}: {name} stood {mm:.0f} mm from its place there. Tell Claude"
    said = [f"{g['thing'] or 'nothing'}{' lost' if g['thing'] and g['lost'] else ''}" for g in now["closings"]]
    yield f"The hand closed {len(said)} times: {', '.join(said) or 'never'}"


def write(path, text):
    with open(path + ".new", "w", encoding="utf-8", newline="\n") as out:
        out.write(text)
    os.replace(path + ".new", path)


def main():
    said = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    said.add_argument("--mine")
    said.add_argument("--last")
    said.add_argument("--out")
    said.add_argument("--start", action="store_true")
    said.add_argument("--keep")
    said.add_argument("--called")
    said.add_argument("folders", nargs="+")
    asked = said.parse_args()
    good, air, lost, hours, spent, llm = together(sorted(asked.folders))
    if asked.keep:
        names = "won", "steps", "how", "answers", "usd", "minutes", "start", "closings"
        tasks = {t: {k: one[k] for k in names if k in one} for t, one in good.items()}
        write(asked.keep, json.dumps({"llm": llm, "called": asked.called, "hours": round(hours, 2), "tasks": tasks}) + "\n")
        print(f"{len(tasks)} flights, {sum(one['won'] for one in tasks.values())} won")
        return 0
    with open(asked.mine, encoding="utf-8") as text:
        mine = json.load(text)
    with open(asked.last, encoding="utf-8") as text:
        last = json.load(text)
    write(asked.out, "\n".join(page(mine, last, good, air, lost, hours, spent, llm)) + "\n")
    both = [t for t in mine["tasks"] if t in good]
    if asked.start:
        for t in good:
            print(*begun(t, mine, last, good[t]), sep="\n")
        return 0
    before = [t for t in both if t in last["tasks"]]
    print(
        f"{len(both)} of {len(mine['tasks'])} are in, and {sum(good[t]['won'] for t in both)} are won. Of the same ones"
        f" {sum(last['tasks'][t]['won'] for t in before)} were won in Isaac Sim on {last['called']}, and"
        f" {sum(mine['tasks'][t]['won'] for t in both)} in Claude's simulator. ${spent:.2f} by the list prices"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
