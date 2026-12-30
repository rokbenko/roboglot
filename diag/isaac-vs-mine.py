"""Isaac Sim beside Claude's own simulator: the same tasks, flown by the same LLM from the same start, in one page.

    python isaac-vs-mine.py --mine mine-35.json --out isaac-vs-mine.md [--start] FOLDER [FOLDER ...]

FOLDER is an experiment's folder from the rented machine. A later one has what an earlier one lost to a fault.
It reads their ledgers, and facts.json where facts.py has written one, and needs nothing but Python. It may be
asked while the machine still flies: then the page says how far it is. --start says of each flight whether it
began from the same place, and how its grips went, for a look before the others are flown.
"""

import argparse
import json
import math
import os
import sys
import time

FAULTS = "session_failed", "outage", "refused", "stopped", "engine_died", "no_picture", "runner_died"
ENOUGH, UNCLEAR, MORE = 22, 18, 32  # of 35, fixed on 30 December 2026 before anything flew in Isaac Sim
SAME_MM = 10
SLID_MM = 5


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
            one.update(how=e.get("how"), why=e.get("why") or "", answers=told.get("turns"), usd=told.get("cost_usd"))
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
    """Each task's flight that counts, those that are in the air, those that a fault ended, and the hours."""
    good, air, lost, hours, spent = {}, set(), {}, 0.0, 0.0
    for folder in folders:
        found, took = flown(folder)
        hours += took
        for task, one in found.items():
            spent += one.get("usd") or 0
            if one.get("closed") and one.get("how") not in FAULTS:
                good[task] = one
                lost.pop(task, None)
            elif one.get("how") in FAULTS:
                lost[task] = one
            elif "began" in one:
                air.add(task)
    return good, air - set(good), {t: o for t, o in lost.items() if t not in good}, hours, spent


def cell(one):
    if not one:
        return "not flown yet"
    said = "won" if one["won"] else "**lost**"
    if one.get("steps") is not None:
        said += f", {one['steps']} steps"
    if one.get("answers"):
        said += f", {one['answers']} answers"
    return said + (f", ${one['usd']:.2f}" if one.get("usd") is not None else "")


def apart(mine, there):
    """How far the things of one task began from where they began in the other: the most, in mm, and which."""
    far = [(1000 * math.dist(mine[name][:3], there[name][:3]), name) for name in mine if name in there]
    return max(far) if far else (None, "")


def hand(flights):
    """The hand's closings over these flights, in numbers."""
    every = [one for flight in flights for one in flight["closings"]]
    came = [one for one in every if one["thing"]]
    kept = [one for one in came if not one["lost"]]
    return {
        "closed": len(every),
        "came": len(came),
        "lost": sum(one["lost"] for one in came),
        "slid": sum(abs(one.get("slid_all_mm", 0)) > SLID_MM for one in kept),
    }


def share(part, of):
    return f"{part}, or {100 * part / of:.0f} %" if of else "0"


def reading(won, of):
    """What the rule says that was fixed before the flights, in words."""
    if of < 35:
        return "The rule below speaks once all 35 are in."
    if won >= MORE:
        return (
            "**By the rule below: Isaac Sim is kinder than my simulator.** What is won in mine should be won there, and a full"
            " round in mine will come out too low."
        )
    if won >= ENOUGH:
        return (
            "**By the rule below: not far off.** The difference is no larger than luck alone makes it, so what gets better in my"
            " simulator is likely to get better in Isaac Sim, and the full run can be prepared in mine."
        )
    if won >= UNCLEAR:
        return (
            "**By the rule below: unclear.** Isaac Sim is probably somewhat harder than my simulator. A second round of the same"
            " 35 in mine, for about $17, would show how much of it is luck."
        )
    return (
        "**By the rule below: my simulator is too easy.** What gets better in it need not get better in Isaac Sim. First I mend"
        " it by the recordings of these flights, and only then is it worth to go on in it."
    )


def begun(task, mine, there):
    """Of one flight: whether everything stood where it stood in the other simulator, and how the grips went."""
    yield f"{task}: Kimi {'won' if there['won'] else 'lost'} it here and {'won' if mine['won'] else 'lost'} it in Claude's simulator."
    if "start" not in there:
        yield "There is no count of its recording."
        return
    names = set(mine["start"]), set(there["start"])
    mm, name = apart(mine["start"], there["start"])
    if mm is None:
        yield f"NOT ONE THING HAS THE SAME NAME: {sorted(names[0])} there, and {sorted(names[1])} here. TELL CLAUDE"
        return
    if mm <= SAME_MM:
        yield f"It began as over there: of {len(names[0] & names[1])} things none stood more than {mm:.1f} mm from its place there."
    else:
        yield f"IT BEGAN OTHERWISE THAN OVER THERE: {name} stood {mm:.0f} mm from its place there. TELL CLAUDE before the 35 fly"
    if names[0] != names[1]:
        yield f"Only one of the two records these: {sorted(names[0] ^ names[1])}"
    for where, one in ("Claude's simulator", mine), ("Isaac Sim", there):
        said = [f"{g['thing'] or 'nothing'}{' lost' if g['thing'] and g['lost'] else ''}" for g in one["closings"]]
        yield f"The hand closed {len(said)} times in {where}: {', '.join(said) or 'never'}"


def page(mine, good, air, lost, hours, spent):
    tasks = mine["tasks"]
    both = [t for t in tasks if t in good]
    n, there, here = len(both), sum(good[t]["won"] for t in both), sum(tasks[t]["won"] for t in both)
    alike = [t for t in both if good[t]["won"] == tasks[t]["won"]]
    out = [
        "# Kimi K3.1 Pro in Isaac Sim, beside the same tasks in my simulator",
        "",
        f"*Made from the flights' own records on {time.strftime('%d %B %Y, %H:%M').lstrip('0')}. {n} of {len(tasks)} flights are in"
        + (f", and {len(air)} in the air" if air else "")
        + ".*",
        "",
    ]
    if not n:
        return [*out, "Nothing has landed yet."]
    out += [
        f"**Kimi won {there} of {n} in Isaac Sim. In my simulator it won {here} of the same {n}.** The two end alike in"
        f" {len(alike)} of them.",
        "",
        reading(there, n),
        "",
        "| | My simulator | Isaac Sim |",
        "|---|---|---|",
        f"| Won | {here} of {n} | {there} of {n} |",
        f"| Won here and lost there | {sum(tasks[t]['won'] and not good[t]['won'] for t in both)} | |",
        f"| Lost here and won there | | {sum(good[t]['won'] and not tasks[t]['won'] for t in both)} |",
    ]
    for name, what in ("steps", "Steps of the robot"), ("answers", "Answers of Kimi"):
        sums = [sum(some[t].get(name) or 0 for t in both) for some in (tasks, good)]
        out.append(f"| {what} | {sums[0]:,} | {sums[1]:,} |")
    out.append(
        f"| Credits at Nebius, by the list prices | ${sum(tasks[t]['usd'] for t in both):.2f} | ${spent:.2f} |"
    )
    out.append(f"| Hours for all of it | | {hours:.1f} |")
    known = [t for t in both if "closings" in good[t]]
    if known:
        a, b = hand([tasks[t] for t in known]), hand([good[t] for t in known])
        out += [
            "",
            "## The hand",
            "",
            f"Counted from where everything was at every step of {len(known)} flights, by the same program on both sides.",
            "",
            "| | My simulator | Isaac Sim |",
            "|---|---|---|",
            f"| Times the hand closed | {a['closed']} | {b['closed']} |",
            f"| Something came up with it | {share(a['came'], a['closed'])} | {share(b['came'], b['closed'])} |",
            f"| Of these it lost before it opened | {share(a['lost'], a['came'])} | {share(b['lost'], b['came'])} |",
            f"| Of these it kept, but they slid by over {SLID_MM} mm | {share(a['slid'], a['came'])} | {share(b['slid'], b['came'])} |",
        ]
        far = {t: apart(tasks[t]["start"], good[t]["start"]) for t in known if "start" in good[t]}
        off = sorted(((mm, name, t) for t, (mm, name) in far.items() if mm is not None and mm > SAME_MM), reverse=True)
        out += [
            "",
            "## Did they start from the same place?",
            "",
            f"In {len(far) - len(off)} of {len(far)} tasks everything began within {SAME_MM} mm of where it began in my simulator.",
        ]
        if off:
            out.append("In the others this thing began furthest from it:")
            out += ["", *(f"* {t.removesuffix('Task')}: `{name}`, {mm / 10:.0f} cm" for mm, name, t in off)]
    out += ["", "## Every task", "", "Where the two differ comes first.", "", "| Task | My simulator | Isaac Sim | |", "|---|---|---|---|"]

    def order(task):
        if task not in good:
            return 3, not tasks[task]["won"], task
        return 0 if task not in alike else 1 if good[task]["won"] else 2, not tasks[task]["won"], task

    for t in sorted(tasks, key=order):
        note = ("alike" if t in alike else "**not alike**") if t in good else ""
        if t in air:
            theirs = "in the air"
        elif t in lost:
            theirs = f"broken off by a fault that was not Kimi's ({lost[t]['how'].replace('_', ' ')})"
        else:
            theirs = cell(good.get(t))
        out.append(f"| {t.removesuffix('Task')} | {cell(tasks[t])} | {theirs} | {note} |")
    out += [
        "",
        "## The rule, fixed on 30 December before any of these flights",
        "",
        "Kimi won 27 of the 35 in my simulator. If Isaac Sim were just the same, about 4 to 7 of the tasks would still end",
        "otherwise there, since two flights of the same task do not end alike every time, and Kimi would win 23 to 31. So:",
        "",
        "| Won in Isaac Sim | What it means |",
        "|---|---|",
        f"| {MORE} or more | Isaac Sim is kinder than my simulator |",
        f"| {ENOUGH} to {MORE - 1} | Not far off: no more than luck |",
        f"| {UNCLEAR} to {ENOUGH - 1} | Unclear: probably somewhat harder there |",
        f"| {UNCLEAR - 1} or fewer | My simulator is too easy |",
        "",
        "## What this does not say",
        "",
        "* **One flight a task, on each side.** The sum over all 35 says something, and a single row little.",
        "* **35 flights see large differences only,** of about 15 points or more.",
        "* **It is no leaderboard score.** These are 35 of the 40 practice tasks, with everything moved by up to 10 cm.",
        "* **My flights are of 29 December,** and all but two of them had larger picture files than Kimi gets now.",
    ]
    return out


def main():
    said = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    said.add_argument("--mine", required=True)
    said.add_argument("--out", required=True)
    said.add_argument("--start", action="store_true")
    said.add_argument("folders", nargs="+")
    asked = said.parse_args()
    with open(asked.mine, encoding="utf-8") as text:
        mine = json.load(text)
    good, air, lost, hours, spent = together(sorted(asked.folders))
    text = "\n".join(page(mine, good, air, lost, hours, spent)) + "\n"
    with open(asked.out + ".new", "w", encoding="utf-8", newline="\n") as out:
        out.write(text)
    os.replace(asked.out + ".new", asked.out)
    both = [t for t in mine["tasks"] if t in good]
    if asked.start:
        for t in both:
            print(*begun(t, mine["tasks"][t], good[t]), sep="\n")
        return 0
    print(
        f"{len(both)} of {len(mine['tasks'])} are in: Kimi won {sum(good[t]['won'] for t in both)} there, and"
        f" {sum(mine['tasks'][t]['won'] for t in both)} of the same ones in Claude's simulator. ${spent:.2f} at Nebius"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
