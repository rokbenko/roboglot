"""What `pack`, `status`, `timing` and `compare` tell of a run whose LLM answers by a Chat
Completions API: our own loop flew it (`evalrun/chat.py`), and Claude Code had no part in it.

The runs are written by hand, as those of `test_robolab_pack.py` are, which holds what is told of a
run by Claude Code. Their sessions are frozen as `Recipe` freezes them.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.evalrun import compare, llms, loops, pack, status, timing
from roboglot_robolab.evalrun.chat import CUT_OFF
from roboglot_robolab.evalrun.experiment import Experiment, text_hash
from roboglot_robolab.evalrun.pilot import EFFORTS, RESUME_PROMPT, SEND_ON, Recipe
from tests.test_robolab_pack import TASKS, Flown, settings, stand_in, write

NEMOTRON, ANOTHER = "nvidia/Nemotron-3.5-Super-VL", "acme/Wonder-2"
KIMI = "moonshotai/Kimi-K3.1-Pro"
NEBIUS = "https://api.tokenfactory.nebius.com/v1"
CHECKPOINT = "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
HERE = "http://127.0.0.1:8000/v1"
"""An address that somebody gives by `--api`, for an LLM on a computer of their own."""
OF_CLAUDE = re.compile(r"claude|anthropic|subscription|usage limit", re.IGNORECASE)
OF_OURS = re.compile(r"our own loop|agent loop of our own|evalrun/chat|nebius|nemotron", re.I)
PROMPT = "Fly the arm.\n"
TOKENS = {"input": 10, "cache_read": 1000, "cache_write": 0, "output": 400}


def by_chat(
    llm: str = NEMOTRON,
    *,
    api: str = "",
    send_on: bool = False,
    most_answers: str = "",
    ways: llms.Ways | None = None,
) -> dict[str, Any]:
    """What `run` freezes of such a pilot and its sessions, for `settings`. How many answers a
    session may have is each test's own to say."""
    recipe = Recipe(
        claude=(),
        claude_code="",
        llm=llm,
        effort="high",
        prompt=PROMPT,
        glotfile=None,
        billing="nebius",
        api=api,
        send_on=send_on,
        ways=ways,
    )
    session = recipe.said()
    flags, cap = session["flags"], "--most-answers"
    if cap in flags:
        del flags[flags.index(cap) : flags.index(cap) + 2]
    flags += [cap, most_answers] if most_answers else []
    return {"llm": llm, "claude_code": "", "session": session}


def spent(usd: float | None = 0.125, **more: Any) -> dict[str, Any]:
    """The account that a session of our loop gives of itself."""
    return {"whole": True, "turns": 40, "tokens": TOKENS, "cost_usd": usd, "sent_on": 0, **more}


class ByChat(Flown):
    """A run that our own loop flew."""

    def __init__(
        self,
        root: Path,
        llm: str = NEMOTRON,
        *,
        api: str = "",
        send_on: bool = False,
        most_answers: str = "",
        ways: llms.Ways | None = None,
        **changes: Any,
    ) -> None:
        self.llm = llm
        pilot = by_chat(llm, api=api, send_on=send_on, most_answers=most_answers, ways=ways)
        super().__init__(root, **{"tasks": TASKS[:1], "episodes": 1, **pilot, **changes})

    def fly(self, task: str, run: int, **said: Any) -> None:
        super().fly(task, run, **{"llms": [self.llm], "retries": {}, **said})


def packed(experiment: Experiment, out: Path) -> SimpleNamespace:
    """All that is told of it: `form.md`, the answers, and the lines of `status` and `timing`."""
    told = pack.pack(experiment, out, {})
    survey, times = status.survey(experiment), timing.measure(experiment)
    return SimpleNamespace(
        experiment=experiment,
        told=told,
        answers=told["answers"],
        form=(out / "form.md").read_text("utf-8"),
        disclosed="\n".join(told["disclosures"]),
        survey=survey,
        status="\n".join(status.table(survey)),
        times=times,
        timing="\n".join(timing.table(times)),
    )


@pytest.fixture(autouse=True)
def the_benchmark_is_ours(monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in(monkeypatch)


@pytest.fixture(scope="module")
def nemotron(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """A run with everything in it that can become of a session of our loop."""
    root, one = tmp_path_factory.mktemp("nemotron"), TASKS[0]
    flown = ByChat(
        root / "run",
        tasks=TASKS[:2],
        episodes=8,
        most_answers="300",
        # a word that a path would give away, if any path were told
        air="/data/robolab/a",
        prompt_sha256=text_hash(PROMPT),
        glotfile_sha256=text_hash("glot: 1\n"),
    )
    flown.fly(one, 0, success=True, **spent())
    full = [("overloaded: HTTP 529", 600.0)]
    flown.fly(one, 1, retries={"rate_limit": 2, "overloaded": 1}, inside=full)
    flown.fly(one, 2, context_cuts=3, fewer_pictures=8, largest_context=61_000, **spent(0.5))
    flown.fly(one, 3, how="pilot_done", why="completed", busy_cuts=1)
    flown.fly(one, 4, how="pilot_done", why="max_answers")
    flown.fly(one, 5, how="outage", why="overloaded: HTTP 503")
    flown.fly(one, 6, waits=[("rate_limit: HTTP 429", 60.0), ("connection: lost", 30.0)])
    flown.fly(one, 7, how="pilot_done", why="no_answer")
    flown.fly(TASKS[1], 0)
    flown.lines[-2]["told"] = {}  # as of a session that never said a word
    with pytest.MonkeyPatch.context() as patch:
        stand_in(patch)
        experiment = flown.land()
        experiment.keep(PROMPT, "glot: 1\n")
        return packed(experiment, root / "out")


def told_of(tmp_path: Path, llm: str = NEMOTRON, **changes: Any) -> SimpleNamespace:
    """All that is told of a run of one episode."""
    return packed(ByChat(tmp_path / "run", llm, **changes).land(), tmp_path / "out")


# ── is it one for the form ────────────────────────────────────────────────────────────────────


def test_a_run_without_claude_code_needs_no_version_of_it() -> None:
    assert pack.not_for_the_form(settings(**by_chat())) == []
    [line] = pack.not_for_the_form(settings(claude_code=""))
    assert "Claude Code's version is not known" in line


# ── what is told of the LLM and its host ──────────────────────────────────────────────────────


def test_no_word_of_claude_is_told_of_a_run_it_had_no_part_in(nemotron: SimpleNamespace) -> None:
    for text in (nemotron.form, json.dumps(nemotron.told), nemotron.status, nemotron.timing):
        assert OF_CLAUDE.findall(text) == []


@pytest.mark.parametrize(
    ("question", "words"),
    [
        (
            "description",
            [
                "NVIDIA's Nemotron 3.5 Super VL, used as released, hosted by Nebius and run in an "
                "agent loop of our own, flies the arm itself"
            ],
        ),
        (
            "lm_model",
            [
                f"NVIDIA's Nemotron 3.5 Super VL ({NEMOTRON}), used as released, at effort high, ",
                "hosted by Nebius and reached by its Chat Completions API (Nebius Token Factory, "
                f"{NEBIUS}) with a key, paid by the token.",
                "The effort goes with every request as `reasoning_effort`.",
                "28 December 2026, does not say what comes of it.",
                "NVIDIA's card knows reasoning on, medium and off alone.",
                "drawn at temperature 0.6 and top-p 0.95, and none has more than 16,384 tokens",
            ],
        ),
        ("lm_size", ["120B, a mixture of experts with 12B of them active at a time"]),
        (
            "lm_harness_name",
            [
                "an agent loop of our own, `evalrun/chat.py`, open source with the rest of ",
                "one session an episode. Its system prompt is what Roboglot's server says of "
                "itself to every pilot, and then ours, and last what a pixel is counted in "
                "(`WORDS` in `evalrun/pointing.py`). Our loop leaves out of the server's words on "
                "itself and on its tools whatever this pilot has not got: the other tools, task "
                "files, other robots and somebody to ask, and the three fields of a verdict that "
                "are for those (`NOT_HERE` and `NOT_ASKED` in `evalrun/chat.py`).",
                "Its only tools are four of the ten of Roboglot 0.37.0, over MCP. The calls of "
                "one answer are played one after another in the LLM's order, and nothing is "
                "changed in what it asked for but the unit of its pixels: arguments that are no "
                "JSON come back to it as an error, and are left out of its own call in what it is "
                "sent from then on. It is told that a pixel is counted in thousandths of its "
                "picture's width and height. Our loop makes those into pixels for Roboglot's "
                "server, and the pixels in what that says into thousandths.",
                "An answer without a call ends its turn. So does the word of Roboglot's server "
                "that the episode is over: no request goes out after that. An answer that was ",
                "cut off at 16,384 tokens, was empty, or had a call written into its text that the "
                "service did not read as one (it begins with `<tool_call>`, `<function=` or "
                "`<|open|>`), is dropped and asked for again, after a cut with a message that says "
                "so and has the LLM think less, and 3 such in a row end the session.",
                "meets a rate limit, or a service that is busy or gone, is sent again after a wait"
                ", and one that is not connected within 20 seconds or not answered within 240 is "
                "given up and sent again, the first time at once",
            ],
        ),
        (
            "whats_new",
            [
                "The LLM is used as released. What is new is the harness: Roboglot, ",
                "the LLM, which Nebius hosts; our own loop, which calls it, hands what it asks for "
                "to Roboglot's server and keeps its session; ",
            ],
        ),
        (
            "lm_context",
            [
                "are sent as JPEG, in the answer of the tool that took it, each under the caption "
                "that Roboglot's server gave it.",
                "by the camera's calibration. No path of a file comes with them.",
                "Its thinking goes back to it with its answers, as far as the LLM's own chat "
                "template keeps it: that drops the thinking before the last message of a user's "
                "kind. Here that is the task's instruction, or what a session was told as it went "
                "on, and so all that it thought after that stays.",
                "Roboglot's own memory is off, and our loop has none.",
                "Nothing is ever summed up, and our loop takes no text out.",
                "One request holds at most 8 pictures. Where there would be more, the oldest are "
                "taken out until 4 or fewer are left, or only those of the last look, and a line "
                "in their place says so. Once the service has turned a request down 5 times "
                "because it was busy, every other try has none but those of the last look, and "
                "where it takes one of these, the older ones are gone in the same way. Where that "
                "look was a close-up alone, the last one at the whole stays too. A busy service "
                "made pictures go in 1 of 15 sessions.",
                "tells of pictures that went, or of thinking that its template dropped, and there "
                "was one in 1 of 15 sessions.",
                f'the words "{RESUME_PROMPT}", while the simulator stood still.',
                f'A call whose answer was lost with it is answered with: "{CUT_OFF}"',
            ],
        ),
        (
            "timing_notes",
            [
                "left out because their session broke off in them, or waited for the service for "
                "longer than 2 minutes at a stretch, and 0 episodes had none",
                "Where our loop waited for less than that, before it sent a request again that had "
                "met a rate limit or a service that was busy or gone, that is in the times.",
                "the LLM was reached from there over the internet. ",
                "any wait for a rate limit or an outage among it",
                # the two sources do not agree, and neither is told as if it were settled
                "Nebius's own pages do not agree on the precision and the region",
                "Its public list of LLMs says `fp4` and us-north1.",
                f"https://nebius.com/models/{NEMOTRON}, says BF16 and Global, and links NVIDIA's "
                "NVFP4 checkpoint. Both were read on 28 December 2026.",
            ],
        ),
        (
            "model_link",
            [
                f"{CHECKPOINT}\n\nThis is NVIDIA's own checkpoint, and Nebius's page on this LLM ",
                "60 GB and more of VRAM, and the form takes a download for 36 GB at the most.",
                f"reaches the LLM at Nebius Token Factory, by the name {NEMOTRON} and with a key",
            ],
        ),
        ("links", [f"{pack.MODEL.title()}: {CHECKPOINT}."]),
        ("share_links", [f"Yes - Client/server code and Yes - {pack.MODEL.title()}, or nothing"]),
        (
            "notes",
            [
                f"NVIDIA gives them out under the OpenMDW License Agreement 1.1, at {CHECKPOINT}.",
                "they are drawn at temperature 0.6 and top-p 0.95, and no seed goes with a request",
                f"is {NEMOTRON}'s, by the name on it, and our loop's accounts of the sessions name",
            ],
        ),
    ],
)
def test_what_is_known_of_the_llm_stands_where_the_form_asks_for_it(
    nemotron: SimpleNamespace, question: str, words: Sequence[str]
) -> None:
    for some in words:
        assert some in nemotron.answers[question]


def test_the_name_that_the_service_writes_is_told(tmp_path: Path) -> None:
    """It is the LLM that was asked for, and the record has it in other letters."""
    flown, otherwise = ByChat(tmp_path / "run"), NEMOTRON.partition("/")[2].lower()
    flown.fly(TASKS[0], 0, success=True, llms=[otherwise], by_llm={otherwise: {}}, **spent())
    said = packed(flown.land(), tmp_path / "out")
    assert (
        f"is {NEMOTRON}'s, by the name on it, which the service writes as {otherwise}, and our "
        "loop's accounts of the sessions name no other."
    ) in said.disclosed


def test_a_hosted_llm_is_told_by_the_forms_own_options(nemotron: SimpleNamespace) -> None:
    """Letter for letter, as the form's `questionnaire.json` had them on 24 December 2026."""
    named = ("open_source", "lm_harness", "hardware", "hardware_count", "hardware_precision")
    assert {name: nemotron.answers[name] for name in (*named, "hardware_api", "vram")} == {
        "open_source": "Open",
        "lm_harness": "Agentic",
        "hardware": f"API-hosted {pack.MODEL}: no GPU of your own",
        "hardware_count": f"0: API {pack.MODEL}s only",
        "hardware_precision": f"N/A: API {pack.MODEL}s only",
        "hardware_api": "Nebius Token Factory",
        "vram": "N/A",
    }
    # and the form has a single line for each of these
    for name in ("lm_model", "lm_size", "lm_harness_name", "lm_action_gen_name", "hardware_api"):
        assert "\n" not in nemotron.answers[name]


def test_what_is_left_to_a_person_is_no_more_than_nobody_else_can_know(
    nemotron: SimpleNamespace,
) -> None:
    left = nemotron.told["left_to_fill_in"]
    assert not {"open_source", "lm_model", "lm_size", "lm_context", "model_link"} & set(left)
    assert left["timing_notes"] == ["whoever ran the simulator: where that computer stood"]
    # the box on a run by the organizers applies, since a checkpoint is linked
    [box] = [one for one in nemotron.told["boxes"] if "may re-run this policy" in one["box"]]
    assert box["what_there_is"].startswith("The checkpoint that is linked is NVIDIA's own, so ")
    assert box["what_there_is"].endswith("may the organizers expect similar results?")


def test_of_another_llm_that_is_known_its_own_maker_is_told(tmp_path: Path) -> None:
    """Nothing of Nemotron's is left in the form of a run that Kimi flew, and no more is left to a
    person than there."""
    said = told_of(tmp_path, KIMI)
    assert not re.search(r"nvidia's|nemotron|openmdw|120B|thousandths", said.form, re.IGNORECASE)
    assert OF_CLAUDE.findall(said.form) == []
    answers, left = said.answers, said.told["left_to_fill_in"]
    assert answers["description"].startswith(
        "Moonshot AI's Kimi K3.1 Pro, used as released, hosted by Nebius and run in an agent loop "
    )
    model = answers["lm_model"]
    assert f"Moonshot AI's Kimi K3.1 Pro ({KIMI}), used as released, at effort high," in model
    assert "Moonshot AI's card knows low, high and max alone." in model
    assert "drawn at temperature 1.0 and top-p 0.95" in model
    assert answers["lm_size"].startswith("2.8T, a mixture of experts with 104B of them active")
    context = " ".join(answers["lm_context"].split())
    assert "as far as the LLM's own chat template keeps it, and that keeps all of it." in context
    assert "One request holds at most 96 pictures." in context
    again = "are sent as JPEG, which our loop saves again at quality 60 in the same size, in the "
    assert f"{again}answer of the tool that took it, each under the caption that" in context
    assert "tells of pictures that went, and there was one in 0 of 1 session." in context
    assert answers["model_link"].startswith("https://huggingface.co/moonshotai/Kimi-K3.1-Pro\n")
    assert (answers["open_source"], answers["hardware_api"]) == ("Open", "Nebius Token Factory")
    assert "under the Kimi K3.1 Pro License, at https://" in answers["notes"]
    assert not {"open_source", "lm_model", "lm_size", "lm_context", "model_link"} & set(left)


def test_an_llm_that_nobody_wrote_down_is_told_by_its_id_and_marked(tmp_path: Path) -> None:
    said = told_of(tmp_path, ANOTHER)
    assert not re.search(r"nvidia|nemotron|openmdw|120B", said.form, re.IGNORECASE)
    assert OF_CLAUDE.findall(said.form) == []
    answers, left = said.answers, said.told["left_to_fill_in"]
    assert answers["description"].startswith(f"The LLM {ANOTHER}, hosted by Nebius and run in ")
    assert answers["lm_model"].startswith(f"{ANOTHER} at effort high, hosted by Nebius and ")
    assert answers["whats_new"].startswith("The LLM is used as Nebius hosts it. ")
    assert answers["hardware_api"] == "Nebius Token Factory"
    for name, words in {
        "open_source": "Open or Closed. The harness is open. Whether the LLM's weights are",
        "lm_model": "whose LLM it is, and whether it is used as its maker released it",
        "lm_size": f"how many parameters {ANOTHER} has, or Undisclosed",
        "lm_context": "what the template of this one keeps of it",
        "timing_notes": f"at which precision Nebius serves {ANOTHER}",
        "model_link": f"a link to the checkpoint of {ANOTHER}, or nothing",
        "model_access_private": "the box where that link needs a token, or nothing",
        "notes": f"whether the weights of {ANOTHER} are open, and by which licence",
    }.items():
        assert any(words in one for one in left[name]), name
    # what was set is told, and where nothing was, that it is the service's
    drawn = "Its answers are drawn by chance, at the service's own settings, and none has more than"
    assert drawn in answers["lm_model"]
    some = told_of(
        tmp_path / "some", ANOTHER, ways=llms.Ways(temperature="0.7", points_in="pixels")
    )
    assert "Its answers are drawn at temperature 0.7, and none has" in some.answers["lm_model"]


def test_nothing_is_told_of_whoever_answers_at_another_address(tmp_path: Path) -> None:
    said = told_of(tmp_path, api=HERE)
    assert "Nebius" not in said.form
    assert OF_CLAUDE.findall(said.form) == []
    answers, left = said.answers, said.told["left_to_fill_in"]
    assert f"hosted by whoever answers at {HERE} and run in an agent" in answers["description"]
    assert f"the LLM was reached from there at {HERE}." in answers["timing_notes"]
    # what its maker says of it holds there too, and whether it was changed there nobody knows here
    assert (answers["open_source"], answers["lm_size"][:4]) == ("Open", "120B")
    assert "as released" not in f"{answers['description']} {answers['whats_new']}"
    assert left["lm_model"] == ["the submitter: whether it is used there as NVIDIA released it"]
    assert answers["model_link"].endswith("needs a service that hosts it.")
    for name in ("hardware", "hardware_count", "hardware_precision", "hardware_api", "vram"):
        assert left[name][0].startswith("whoever ran the simulator: ")
    # a slash at its end makes it no other address
    same = pack.hosted(settings(**by_chat(api=f"{NEBIUS}/")))
    assert (same.host, same.way) == ("Nebius", "over the internet")


def test_the_efforts_are_among_those_that_the_service_takes() -> None:
    """`reasoning_effort` in Nebius's openapi.json, version 20261222-08d2c6485: every answer says
    that its API takes the value that was sent."""
    assert set(EFFORTS) <= {"none", "minimal", "low", "medium", "high", "xhigh", "max"}


# ── what is told of our loop ──────────────────────────────────────────────────────────────────


def test_what_became_of_the_sessions_is_counted(nemotron: SimpleNamespace) -> None:
    said = nemotron.answers["lm_context"]
    for words in (
        "takes no text out. Of 15 sessions the fullest held 61,000 tokens. One request",
        "never more from then on. That happened in 1 of 15 sessions, down to 8 at the fewest. ",
        "and there was one in 1 of 15 sessions. 1 session had no count of this.",
        "A session that broke off, for a rate limit, an overload or an outage of the service, a "
        "lost connection or a crash of our loop, went on with",
        "stood still. That happened in 1 of 16 sessions.",
    ):
        assert words in said
    for words in (
        "says nothing of it to the LLM but the line in the place of pictures that it takes out. "
        "It did so in 1 of 15 sessions. 1 session had no count of this. It waited for longer than "
        "2 minutes at a stretch in 1 of 16 sessions.",
        "The reasons: once rate_limit; once connection.",
        "Once the pilot ended its session with the episode still running.",
        "Once a rate limit or an outage of the service outlasted the wait allowed.",
        "and neither is a wait for a rate limit, an overload or an outage of the service.",
    ):
        assert words in nemotron.disclosed


def test_a_session_that_may_have_no_more_answers_is_told_apart_from_a_pilot_that_stopped(
    nemotron: SimpleNamespace, tmp_path: Path
) -> None:
    words = " A session has 300 answers at most. After the last of them no request goes out, and "
    assert words in nemotron.answers["lm_harness_name"]
    capped = "the session had had all the answers it may have, with the episode still running"
    assert f"Once {capped}." in nemotron.disclosed
    assert nemotron.told["numbers"]["ended"]["max_answers"] == 1
    assert nemotron.survey["ended"]["max_answers"] == nemotron.survey["ended"]["pilot_done"] == 1
    assert re.search(rf"^ended +6% +1  {capped}$", nemotron.status, re.MULTILINE)
    # nor is one a pilot that stopped whose LLM thought until it was cut off, over and over
    speechless = "the LLM came to no answer, 3 times in a row, with the episode still running"
    assert f"Once {speechless}." in nemotron.disclosed
    assert nemotron.told["numbers"]["ended"]["no_answer"] == 1
    # a pilot that is sent on ends otherwise, by the same cap
    flown = ByChat(tmp_path / "run", send_on=True, most_answers="300")
    flown.fly(TASKS[0], 0, how="pilot_done", why="max_answers, and told 3 times to go on")
    assert loops.CAPPED in status.survey(flown.land())["ended"]
    # and nothing is said of a cap that nobody set
    said = told_of(tmp_path / "none")
    assert "answers at most" not in said.form


def test_the_form_says_so_where_the_pictures_came_in_a_message_of_their_own(
    tmp_path: Path,
) -> None:
    ways = dataclasses.replace(llms.ways_of(NEMOTRON), pictures_in="message")
    said = " ".join(told_of(tmp_path, ways=ways).answers["lm_context"].split())
    assert "sent as JPEG, in a message right after the tools' answers, each under the" in said
    assert "before the last message of a user's kind, which a message with pictures is." in said
    assert "so all that it thought after that stays" not in said


def test_the_form_says_what_a_pixel_is_counted_in(
    nemotron: SimpleNamespace, tmp_path: Path
) -> None:
    counted = "It is told that a pixel is counted in thousandths of its picture's width and height."
    last = (
        ", and then ours, and last what a pixel is counted in (`WORDS` in `evalrun/pointing.py`)."
    )
    said = " ".join(nemotron.answers["lm_harness_name"].split())
    assert counted in said and last in said and "asked for but the unit of its pixels: " in said
    assert last.removesuffix(".") in " ".join(nemotron.disclosed.split())
    ways = dataclasses.replace(llms.ways_of(NEMOTRON), points_in="pixels")
    said = " ".join(str(told_of(tmp_path, ways=ways).answers).split())
    assert "nothing is changed in what it asked for: arguments that are no JSON" in said
    assert "thousandths" not in said


def test_the_flags_and_both_parts_of_the_prompt_are_disclosed(nemotron: SimpleNamespace) -> None:
    said = nemotron.disclosed
    assert f"{NEMOTRON} at effort high, our own loop that calls it (`evalrun/chat.py`), " in said
    # the hash is that of our prompt alone, which is the second part
    assert f", one prompt of ours (sha256 {text_hash(PROMPT)}) and one task contract" in said
    assert "is what Roboglot's server says of itself to every pilot (`INSTRUCTIONS` in " in said
    flags = " ".join(nemotron.experiment.frozen["session"]["flags"])
    assert f"The flags of our loop: {flags}. It has no other settings." in said
    for one in (f"--api {NEBIUS}", "--system-prompt pilot.md", "--most-answers 300"):
        assert one in flags
    [box] = [one for one in nemotron.told["boxes"] if "No task-specific content" in one["box"]]
    assert (
        "The prompt has no word of RoboLab or of a simulator. Neither has an answer of the tools "
        "that it is given. Nor has what the server says of itself, with which the system prompt "
        "begins."
    ) in box["what_there_is"]


def test_a_pilot_of_our_loop_that_is_sent_on_is_told_as_that(tmp_path: Path) -> None:
    said = told_of(tmp_path, send_on=True).answers
    assert f'the same for every task and every episode: "{SEND_ON}"' in said["lm_harness_name"]
    assert "it is told that the episode still runs, as Harness name tells." in said["lm_context"]


# ── status, timing and compare ────────────────────────────────────────────────────────────────


def test_status_tells_the_money_and_the_waits_as_they_are(
    nemotron: SimpleNamespace, tmp_path: Path
) -> None:
    for words in (
        "an episode, and $0.62 in all at Nebius's list price\n",
        " waiting for the service, or for a session that broke off to go on\n",
        " and no session summed up (our loop never does that)\n",
        " less to read, as where our loop takes the oldest pictures out: Task000 run 2 (3x)\n",
        "  a rate limit or an outage of the service outlasted the wait allowed\n",
    ):
        assert words in nemotron.status
    # and while a runner has the folder, with some episodes left
    flown = ByChat(tmp_path / "run", episodes=4)
    for run in range(2):
        flown.fly(TASKS[0], run)
    write(flown.experiment.ledger, [json.dumps(line) for line in flown.lines])
    with flown.experiment.held():
        line = status.survey(flown.experiment)["in_short"]
    assert line.startswith("all is well: 2 of 4 episodes are done (50%), and the rest takes about ")
    assert line.endswith(" UTC if no rate limit and no outage holds it up")


def test_a_price_that_nobody_knows_is_not_told_as_nothing(tmp_path: Path) -> None:
    flown = ByChat(tmp_path / "run", ANOTHER, episodes=2)
    for run in range(2):
        flown.fly(TASKS[0], run, **spent(None))
    unknown = flown.land()
    survey = status.survey(unknown)
    assert survey["cost_usd"] is None
    said = "\n".join(status.table(survey))
    assert "40.0 an episode, and what it cost is not known here, since the LLM has no price" in said
    assert "$" not in said
    # nor is it held against what the other round cost
    known = ByChat(tmp_path / "known", episodes=2)
    for run in range(2):
        known.fly(TASKS[0], run, **spent())
    both = compare.survey(known.land(), unknown)
    assert both["no_price"] == ["B"]
    assert (both["took"]["usd"]["a"], both["took"]["usd"]["median"]) == (0.0, None)
    assert "The line on dollars says nothing: what B cost is not known here" in "\n".join(
        compare.table(both)
    )


def test_a_time_that_a_broken_session_holds_is_left_out_and_said(tmp_path: Path) -> None:
    flown = ByChat(tmp_path / "run", episodes=2)
    times = timing.measure(flown.land())
    told = {**times, "left_out": 3}
    assert "3 more are left out because their session broke off in them, or " in timing.notes(told)
    assert (
        "and 3 left out for a break of the session or a long wait for the service in them"
    ) in "\n".join(timing.table(told))


def test_a_round_by_claude_code_is_held_against_one_by_our_loop(
    nemotron: SimpleNamespace, tmp_path: Path
) -> None:
    claude = Flown(tmp_path / "claude", tasks=TASKS[:2], episodes=8).land()
    said = compare.survey(claude, nemotron.experiment)
    lines = "\n".join(said["not_the_same"])
    for words in (
        f"LLM: claude-opus-5-6 in A, {NEMOTRON} in B",
        "Claude Code: 2.1.354 in A, nothing in B",
        "session, billing: subscription in A, nebius in B",
        f"session, api: nothing in A, {NEBIUS} in B",
        "session, environment: 1 setting of Claude Code's in A, nothing in B",
    ):
        assert words in lines
    # what is nothing in both is no difference
    assert "nothing in A, nothing in B" not in lines
    assert "no_price" not in said
    assert "max_answers" in "\n".join(compare.table(said))
    # and two rounds of our loop have no Claude Code to be alike in
    alike = compare.survey(nemotron.experiment, nemotron.experiment)
    assert alike["not_the_same"] == []
    assert "Claude Code" not in "\n".join(compare.table(alike))


# ── a run by Claude Code ──────────────────────────────────────────────────────────────────────


def test_a_run_by_claude_code_has_no_word_of_our_loop(tmp_path: Path) -> None:
    """Each of its texts was held to what it was before, byte for byte, by a script on 28 December
    2026: eight runs of every kind, packed at 79593e5a and after the change."""
    flown = Flown(tmp_path / "run", tasks=TASKS[:1], episodes=2)
    flown.fly(TASKS[0], 0, waits=[("rate_limit: over", 60.0)], context_cuts=1)
    said = packed(flown.land(), tmp_path / "out")
    for text in (said.form, said.status, said.timing):
        assert OF_OURS.findall(text) == []
    # and what a survey is read by has nothing in it that it did not have
    assert "session" not in {**said.survey, **said.times}


def test_both_loops_have_a_word_for_everything() -> None:
    """A word that one of them lacks is left out on purpose, and here it says which."""
    claude, ours = (loops.loop_of(settings(**changes)) for changes in ({}, by_chat()))
    nothing: Mapping[bool, set[str]] = {
        loop.ours: {name for name, said in vars(loop).items() if said == ""}
        for loop in (claude, ours)
    }
    assert nothing == {
        False: {"plays", "shows", "begins", "lost", "held", "no_price"},
        True: set(),
    }
    assert set(claude.ends) == set(ours.ends) - {loops.CAPPED, loops.SPEECHLESS}
