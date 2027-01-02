"""`roboglot-robolab compare`: two rounds of the same tasks, held against each other.

It reads the folders of two experiments and writes nothing. Each episode is held against the other
round's of the same task and run, so what one task takes and another does not is out of it. What is
left is what differs between the rounds, and chance. How many tasks there are decides whether those
two can be told apart: a difference is called real only where chance alone would seldom send as many
of them one way.

What was not the same comes before that, from the settings each folder froze. A difference that is
real is one between all of it together. Which part of it made the difference, two rounds cannot
say."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .experiment import Experiment, Refusal, allowed_by, apart
from .far import read_log
from .figures import cut_short, many, mean, named, percentile, sign_test
from .ledger import CLOSED, Flight, Key, fold, read
from .loops import by_chat, end_of
from .timing import waits_of

ODDS = 0.05
"""What is called real comes about by chance alone in no more than one of twenty such rounds."""

TOOK = {
    "sim_s": ("simulated s", 1),
    "answers": ("answers", 0),
    "tool_calls": ("tool calls", 0),
    "verbs": ("verbs run", 0),
    "tokens_in": ("tokens in", 0),
    "tokens_out": ("tokens out", 0),
    "usd": ("dollars", 2),
    "minutes": ("minutes", 1),
}
"""What an episode took: each figure's name in the tables, and the places after its point. The
tokens in are all that the LLM read, from the cache or not. The dollars are at list price, as the
session's own account has them, and an LLM whose price nobody knows here has none. The minutes are
the session's, without those it waited for a usage limit, for a service that gave no answer for
long, or between a break and going on."""

SETTINGS = {
    "roboglot": "code",
    "prompt_sha256": "prompt",
    "glotfile_sha256": "task contract",
    "verbs": "verbs allowed",
    "llm": "LLM",
    "effort": "effort",
    "claude_code": "Claude Code",
    "session": "session",
    "engine": "engine",
    "robolab": "RoboLab",
    "action_space": "action space",
    "init_pose_noise": "pose noise",
    "seed": "seed",
    "slots": "flown at once",
}
"""The settings a reader asks for first, by their names in `experiment.json`. What the engine says
of its versions is told with it, and how many episodes flew at once is the ledger's. Any other
setting that is not the same is told by its own name."""

ENDS = {"episode_over": "lost", "pilot_done": "left"}
"""How an episode ended that was not won: it was over first, or its pilot left it running."""

CHAINS = ("chains", "chained", "cut_short")
"""The calls of several verbs, the verbs that ran in them, and how many of the calls ended early."""

Pair = tuple[dict[str, Any], dict[str, Any]]
"""One episode as A flew it, and as B did."""


def survey(a: Experiment, b: Experiment) -> dict[str, Any]:
    """Everything `compare` tells, as numbers."""
    there = set(b.keys)
    shared = [key for key in a.keys if key in there]
    if not shared:
        raise Refusal("the two have no episode of the same task in common")
    events = read(a.ledger), read(b.ledger)
    flown = _flown(a, events[0]), _flown(b, events[1])
    done: dict[Key, Pair] = {
        key: (flown[0][key], flown[1][key]) for key in shared if key in flown[0] and key in flown[1]
    }
    lost = [key for key, (one, other) in done.items() if one["fault"] or other["fault"]]
    pairs = {key: both for key, both in done.items() if key not in lost}
    kinds = Counter((bool(one["won"]), bool(other["won"])) for one, other in pairs.values())
    won = {
        **_split(pairs, "won"),
        "both": kinds[True, True],
        "only_a": kinds[True, False],
        "only_b": kinds[False, True],
        "neither": kinds[False, False],
    }
    won["real"] = won["chance"] <= ODDS
    took = {name: _split(pairs, name) for name in TOOK}
    carried = _carried({name: split["chance"] for name, split in took.items()})
    for name, split in took.items():
        split["real"] = name in carried
    settings = _settings(a, events[0]), _settings(b, events[1])
    versions = [_versions(some) for some in events]
    if all(versions):  # an engine that has not run yet has not told its own
        for one, its in zip(settings, versions, strict=True):
            one["engine"] = {**one["engine"], "versions": its}
    said = {
        "a": str(a.root),
        "b": str(b.root),
        "not_the_same": _not_the_same(*map(_loops_apart, settings, reversed(settings))),
        "the_same": _the_same(*settings),
        "shared": len(shared),
        "not_done": [_name(key) for key in shared if key not in done],
        "lost": [f"{_name(key)} ({_faults(done[key])})" for key in lost],
        "compared": len(pairs),
        "won": won,
        "took": took,
        "chains": [
            {what: sum(both[i][what] for both in pairs.values()) for what in CHAINS} for i in (0, 1)
        ],
        "verbs": _verbs(pairs.values()),
        "episodes": [
            {"task": task, "run": run, "a": one, "b": other}
            for (task, run), (one, other) in pairs.items()
        ],
    }
    if unknown := _no_price((a, b), pairs.values()):
        said["no_price"] = unknown
    return {"in_short": _in_short(said), **said}


# ── what each round came to ───────────────────────────────────────────────────────────────────


def _flown(one: Experiment, events: list[dict[str, Any]]) -> dict[Key, dict[str, Any]]:
    """What every episode that is done came to."""
    folders = {str(e["task"]): one.root / str(e["folder"]) for e in events if e["event"] == "task"}
    step_s = {
        (str(e["task"]), int(e["start"])): float(e.get("step_s") or 0.0)
        for e in events
        if e["event"] == "engine_ready"
    }
    limits = {
        (task, start, row["episode"]): float(row["time_limit_s"])
        for task, start in step_s
        for row in read_log(folders[task] / f"farend-{start}.jsonl")
        if row["kind"] == "begin"
    }
    return {
        key: _came_to(
            flight,
            flight.steps * step_s.get((flight.task, flight.start), 0.0),
            limits.get((flight.task, flight.start, flight.episode)),
        )
        for key, flight in fold(events).items()
        if flight.state == CLOSED
    }


def _came_to(flight: Flight, sim_s: float, limit_s: float | None) -> dict[str, Any]:
    told = flight.told
    tokens = told.get("tokens") if told.get("whole") else None  # or they are only the least it took
    chains = told.get("chains") or []
    verbs = dict(told.get("verbs") or {})
    waited = sum(until - since for since, until in waits_of(flight))
    return {
        "won": float(bool(flight.success)),
        "how": end_of(flight),
        "fault": flight.fault,
        "sim_s": sim_s,
        "of_limit": sim_s / limit_s if limit_s else None,
        "answers": told.get("turns"),
        "tool_calls": sum((told.get("tool_calls") or {}).values()),
        "verbs": sum(verbs.values()),
        "by_verb": verbs,
        "chains": len(chains),
        "chained": sum(chain["steps"] for chain in chains),
        "cut_short": cut_short(chains),
        "tokens_in": sum(tokens[name] for name in ("input", "cache_read", "cache_write"))
        if tokens
        else None,
        "tokens_out": tokens["output"] if tokens else None,
        "usd": told.get("cost_usd"),
        "minutes": (flight.ended - flight.began - waited) / 60,
    }


def _no_price(rounds: tuple[Experiment, Experiment], pairs: Iterable[Pair]) -> list[str]:
    """Which of the two flew an LLM whose price `chat.py` does not know: its sessions gave an
    account, and none of them says what it cost."""
    both = list(pairs)
    found = []
    for i, (who, one) in enumerate(zip("AB", rounds, strict=True)):
        told = [pair[i]["usd"] for pair in both if pair[i]["tokens_in"] is not None]
        if by_chat(one.frozen) and told and all(usd is None for usd in told):
            found.append(who)
    return found


def _verbs(pairs: Iterable[Pair]) -> dict[str, list[int]]:
    """How often each verb ran in A and in B, the most used first."""
    a: Counter[str] = Counter()
    b: Counter[str] = Counter()
    for one, other in pairs:
        a.update(one["by_verb"])
        b.update(other["by_verb"])
    return {name: [a[name], b[name]] for name, _count in (a + b).most_common()}


# ── what was not the same ─────────────────────────────────────────────────────────────────────


def _settings(one: Experiment, events: list[dict[str, Any]]) -> dict[str, Any]:
    """What it was flown with. An experiment from before the allowed verbs were among its settings
    has them in its contract."""
    slots = sorted({int(e["slots"]) for e in events if e["event"] == "runner"})
    return {
        **one.frozen,
        "verbs": one.frozen.get("verbs") or allowed_by(one.contract),
        "slots": " and ".join(str(count) for count in slots),
    }


def _loops_apart(one: dict[str, Any], other: Mapping[str, Any]) -> dict[str, Any]:
    """The settings of a round, as they are held against the other's. Where only one of the two was
    flown in Claude Code, its two dozen settings of its own are one line and not two dozen, and
    what is nothing in both is no difference."""
    if by_chat(one) == by_chat(other):
        return one
    count = len(one["session"].get("environment") or {})
    said = many(count, "setting") + " of Claude Code's" if count else ""
    session = {**one["session"], "environment": said}
    return {**one, "session": {name: value for name, value in session.items() if value}}


def _versions(events: list[dict[str, Any]]) -> dict[str, Any]:
    """What the engine said of itself last."""
    told = [e["versions"] for e in events if e["event"] == "engine_ready" and e.get("versions")]
    return dict(told[-1]) if told else {}


def _not_the_same(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Every setting that is not the same, what a reader asks for first at the top."""
    lines: dict[str, list[str]] = {}
    packages: list[str] = []
    for name, one, other in apart(a, b):
        head, _, rest = name.partition(".")
        if name.startswith("python.packages."):
            packages.append(name.removeprefix("python.packages."))
            continue
        if isinstance(one, list) and isinstance(other, list):
            said = _lists(one, other, count=head == "tasks")
        else:
            said = f"{_value(one)} in A, {_value(other)} in B"
        what = SETTINGS.get(head, head) + (f", {rest}" if rest else "")
        lines.setdefault(head, []).append(f"{what}: {said}")
    if packages:
        lines["python"] = [*lines.get("python", []), f"Python packages: {', '.join(packages)}"]
    order = [*SETTINGS, *(head for head in lines if head not in SETTINGS)]
    return [line for head in order for line in lines.get(head, [])]


def _lists(one: list[Any], other: list[Any], *, count: bool) -> str:
    """What only one of two lists has, or how much of it."""
    only = [x for x in one if x not in other], [x for x in other if x not in one]
    said = [
        f"{len(which) if count else ', '.join(map(str, which))} only in {who}"
        for who, which in zip("AB", only, strict=True)
        if which
    ]
    return "; ".join(said) or "the same ones otherwise"


def _the_same(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    heads = {name.partition(".")[0] for name, _one, _other in apart(a, b)}
    if by_chat(a) and by_chat(b):
        heads.add("claude_code")  # it has no part in either
    return [words for head, words in SETTINGS.items() if head not in heads]


def _value(value: Any) -> str:
    """A setting as it is, a hash by its first eight characters."""
    text = "nothing" if value in (None, "", [], {}) else str(value)
    if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", text):
        return text[:8]
    return text if len(text) <= 100 else f"{text[:97]}..."


# ── what the count carries ────────────────────────────────────────────────────────────────────


def _split(pairs: Mapping[Key, Pair], what: str) -> dict[str, Any]:
    """How one figure differs from A to B, by task. Two runs of one task are no two witnesses, so
    a task counts once, with the mean of what its runs differ by."""
    known = {
        key: (float(one[what]), float(other[what]))
        for key, (one, other) in pairs.items()
        if one[what] is not None and other[what] is not None
    }
    by_task: dict[str, list[float]] = {}
    for (task, _run), (one, other) in known.items():
        by_task.setdefault(task, []).append(other - one)
    each = [mean(some) for some in by_task.values()]
    less, more = sum(x < 0 for x in each), sum(x > 0 for x in each)
    return {
        "a": sum(one for one, _other in known.values()),
        "b": sum(other for _one, other in known.values()),
        "median": percentile(each, 0.5) if each else None,
        "less": less,
        "same": len(each) - less - more,
        "more": more,
        "chance": sign_test(less, more),
    }


def _carried(chances: Mapping[str, float]) -> set[str]:
    """Which of several figures differ by more than chance, by Holm's rule. The more of them one
    looks at, the likelier chance alone makes one of them stand out, so the least likely has to be
    as many times rarer as there are figures, and each after it one time less."""
    found: set[str] = set()
    for i, (name, chance) in enumerate(sorted(chances.items(), key=lambda one: one[1])):
        if chance > ODDS / (len(chances) - i):
            break
        found.add(name)
    return found


def _it_takes(count: int) -> str:
    """What split of so many tasks would be real, in words."""
    for more in range((count + 1) // 2, count + 1):
        if sign_test(more, count - more) <= ODDS:
            return f"{more} to {count - more} would be"
    return "no split of so few would be"


# ── in words ──────────────────────────────────────────────────────────────────────────────────


def _in_short(said: Mapping[str, Any]) -> str:
    """The first line of `compare`: who won how many, what took more, and what of it is real."""
    won, count = said["won"], said["compared"]
    if not count:
        return "no episode is done in both rounds yet"
    score = f"A won {won['a']:.0f} and B {won['b']:.0f} of {many(count, 'episode')}"
    went = won["less"] + won["more"]
    if not went:
        score += ", and no task went to one of them alone"
    else:
        ways = (
            f"{many(won['more'], 'task')} went B's way and {won['less']} A's, which chance alone "
        )
        ways += f"brings about in {_share(won['chance'])} of such rounds"
        score += (
            f". That is real: {ways}"
            if won["real"]
            else f". That is not shown to be real: {ways} ({_it_takes(went)})"
        )
    real: dict[str, list[str]] = {"less": [], "more": []}
    for name, (words, _places) in TOOK.items():
        split = said["took"][name]
        if split["real"]:
            real["less" if split["less"] > split["more"] else "more"].append(words)
    parts = [f"really {way} in B: {', '.join(which)}" for way, which in real.items() if which]
    if not parts:
        return f"{score}. Nothing that an episode took is shown to differ"
    return f"{score}. Of what an episode took, {'; '.join(parts)}"


def table(said: Mapping[str, Any]) -> list[str]:
    """The comparison as lines that read as well in a log as on a screen."""
    won, count = said["won"], said["compared"]
    lines = [
        f"in short      {said['in_short']}",
        f"A             {said['a']}",
        f"B             {said['b']}",
        *(f"not the same  {line}" for line in said["not_the_same"] or ["nothing that is kept"]),
        f"the same      {', '.join(said['the_same']) or 'none of what a reader asks for first'}",
        f"compared      {count} of the {many(said['shared'], 'episode')} they share",
    ]
    if said["not_done"]:
        lines.append(f"left out      not done in both: {named(said['not_done'])}")
    if said["lost"]:
        lines.append(
            f"left out      lost to what was no doing of the pilot's: {', '.join(said['lost'])}"
        )
    if not count:
        return lines
    lines.append(
        f"won           both {won['both']}, only A {won['only_a']}, only B {won['only_b']}, "
        f"neither {won['neither']}"
    )
    for who, chains in zip("AB", said["chains"], strict=True):
        if chains["chains"]:
            lines.append(
                f"chains        {who}: {many(chains['chains'], 'call')} of several verbs, "
                f"{chains['chained']} verbs run in them, and {chains['cut_short']} ended early"
            )
    return [
        *lines,
        "",
        *_took(said["took"]),
        *(
            f"The line on dollars says nothing: what {who} cost is not known here, since its LLM "
            "has no price in `llms.KNOWN`."
            for who in said.get("no_price", [])
        ),
        "Chance alone makes any of these lines `real` in no more than one of twenty such "
        "comparisons (Holm's rule). `not shown` does not mean that the two are alike.",
        "What is real comes from all that was not the same, together: two rounds cannot say which "
        "part of it did it.",
        "",
        *_aligned(
            [["verb", "A", "B"], *([v, f"{a:,}", f"{b:,}"] for v, (a, b) in said["verbs"].items())],
            1,
        ),
        "",
        *_by_episode(said["episodes"]),
    ]


def _took(took: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """What the episodes took in all, and how many tasks took less or more of it in B."""
    head = "took|A in all|B in all|median of B - A|less in B|same|more in B|by chance|"
    rows = [head.split("|")]
    for name, (words, places) in TOOK.items():
        split = took[name]
        middle = split["median"]
        rows.append(
            [
                words,
                f"{split['a']:,.{places}f}",
                f"{split['b']:,.{places}f}",
                "-" if middle is None else f"{middle:+,.{places}f}",
                str(split["less"]),
                str(split["same"]),
                str(split["more"]),
                _share(split["chance"]),
                "real" if split["real"] else "not shown",
            ]
        )
    return _aligned(rows, 1)


def _by_episode(episodes: Iterable[Mapping[str, Any]]) -> list[str]:
    """Each episode as two lines, A's over B's."""
    rows = [["task", "", "end", "of limit", *(words for words, _places in TOOK.values()), "chains"]]
    for both in episodes:
        for who in ("a", "b"):
            one = both[who]
            figures = [
                "-" if one[name] is None else f"{one[name]:,.{places}f}"
                for name, (_words, places) in TOOK.items()
            ]
            early = f" ({one['cut_short']} early)" if one["cut_short"] else ""
            rows.append(
                [
                    _name((both["task"], both["run"])) if who == "a" else "",
                    who.upper(),
                    "won" if one["won"] else ENDS.get(one["how"], one["how"]),
                    "-" if one["of_limit"] is None else f"{one['of_limit']:.0%}",
                    *figures,
                    f"{one['chains']}{early}" if one["chains"] else "-",
                ]
            )
    return _aligned(rows, 3)


def _name(key: Key) -> str:
    task, run = key
    return f"{task} run {run}" if run else task


def _faults(both: Pair) -> str:
    said = zip("AB", both, strict=True)
    return ", ".join(f"{who} {one['fault'].replace('_', ' ')}" for who, one in said if one["fault"])


def _share(chance: float) -> str:
    """A share of many rounds, to as many places as say something."""
    if chance < 0.0001:
        return "under 0.01%"
    return f"{chance:.0%}" if chance >= 0.1 else f"{100 * chance:.2g}%"


def _aligned(rows: Sequence[Sequence[str]], left: int) -> list[str]:
    """Rows of cells as lines, the first columns set to the left and the others to the right."""
    wide = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return [
        "  ".join(
            cell.ljust(width) if i < left else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, wide, strict=True))
        ).rstrip()
        for row in rows
    ]


__all__ = ["survey", "table"]
