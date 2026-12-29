"""The LLMs that can fly in Claude's place, and how each of them is asked.

Nothing fails where one is asked in another's way. An LLM that points in pixels is taken to mean
thousandths, say, and the arm goes beside everything without a single error. So all that differs
from one LLM to the next is in one entry here (`KNOWN`), and `--llm` picks it. The verbs, the
robot and the runner are the same for every one of them, and so is the prompt, but for what a pixel
is counted in: whoever counts it in thousandths is told so (`pointing.WORDS`).

**Another LLM needs no entry to fly.** It is asked as `Ways` has it by itself, and each of these can
be said on the command line, by the flag of the same name. One of them has to be: what it counts a
pixel in (`--points-in`), since nobody can guess that. `roboglot-robolab probe` finds it out. An
entry spares whoever flies it the flags, says what a flight costs, and answers what the
leaderboard's form asks of an LLM.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Ways:
    """How an LLM is asked. The name of each is that of its flag, and one that is empty is left out
    of what the service is sent."""

    longest_answer: int = 16_384
    """The most tokens of one answer, its thinking among them."""
    temperature: str = ""
    top_p: str = ""
    pictures: int = 8
    """The most pictures in one request (`chat.Conversation.make_room`): four looks of the arm's two
    cameras, and after a cut the last two. Where a refusal names fewer, that is kept to."""
    pictures_in: str = "answers"
    """Where the pictures of a look stand: in the answer of the tool that took them, or in a
    `message` of a user's after it. One of `PLACES`."""
    picture_quality: int | None = None
    """The JPEG quality that the pictures are saved at again, as wide and as high as they were.
    Without it they go as the robot's server made them."""
    points_in: str = ""
    """What it counts a pixel in, one of `pointing.UNITS`. That module says why."""

    @classmethod
    def names(cls) -> Iterator[tuple[str, str]]:
        """Each of them, and its flag."""
        for one in fields(cls):
            yield one.name, "--" + one.name.replace("_", "-")

    @property
    def flags(self) -> list[str]:
        """As the session's own program takes them (`chat.parser`)."""
        said = ((flag, getattr(self, name)) for name, flag in self.names())
        return [word for flag, one in said if one not in ("", None) for word in (flag, str(one))]

    @classmethod
    def of(cls, flags: Sequence[str]) -> Ways:
        """What such flags say, among others that are not its own."""
        found: dict[str, str | int] = {}
        for name, flag in cls.names():
            said = flags[flags.index(flag) + 1] if flag in flags[:-1] else ""
            found[name] = int(said) if name in NUMBERS and said else said
        return cls(**{name: said for name, said in found.items() if said != ""})  # type: ignore[arg-type]


NUMBERS = ("longest_answer", "pictures", "picture_quality")
PLACES = ("answers", "message")


@dataclass(frozen=True)
class Known:
    """What is known of one LLM. No program can find most of it out: a person read it, on its
    maker's page and on that of the service that hosts it."""

    maker: str
    name: str
    size: str
    licence: str
    checkpoint: str
    too_large: str
    """Why nobody takes that link for a download, by the form's own limit."""
    effort: str
    """What its maker's card knows of an effort."""
    efforts: tuple[str, ...]
    """The values of `--effort` that it takes where it is hosted."""
    drops: str
    """What its chat template does not keep of the thinking that it is sent back, or nothing."""
    service: str
    """Whose word the next three are, by the names in `loops.SERVICES`."""
    serves: str
    """What that one says of the checkpoint."""
    precision: str
    """At which precision it serves the LLM, and where."""
    price: tuple[float, float, float]
    """US dollars for a million tokens read, read from the cache, and written, by its own list."""
    ways: Ways


KNOWN = {
    "nvidia/Nemotron-3.5-Super-VL": Known(
        maker="NVIDIA",
        name="Nemotron 3.5 Super VL",
        size="120B, a mixture of experts with 12B of them active at a time",
        licence="the OpenMDW License Agreement 1.1",
        checkpoint="https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
        too_large="With 120 billion parameters of 4 bits it takes 60 GB and more of VRAM, and the "
        "form takes a download for 36 GB at the most",
        effort="reasoning on, medium and off",
        efforts=("low", "medium", "high", "xhigh", "max"),
        drops="the thinking before the last message of a user's kind",
        service="nebius",
        serves="Nebius's page on this LLM links it",
        precision="Nebius's own pages do not agree on the precision and the region it serves this "
        "LLM in. Its public list of LLMs says `fp4` and us-north1. Its page on this one, "
        "https://nebius.com/models/nvidia/Nemotron-3.5-Super-VL, says BF16 and Global, and links "
        "NVIDIA's NVFP4 checkpoint. Both were read on 28 December 2026.",
        price=(0.30, 0.06, 0.90),
        # The longest answer is that of NVIDIA's own examples, and the sampling what its card
        # recommends where pictures are in the request (read on 28 December 2026). No page of
        # Nebius's says how many pictures it takes, but its refusal does: "At most 8 image(s) may be
        # provided in one prompt". With the pictures in a message of a user's NVIDIA's template
        # drops all that the LLM thought before. Asked on 29 December 2026 it saw them in both
        # places, and knew what it had thought in the first alone.
        ways=Ways(
            longest_answer=16_384,
            temperature="0.6",
            top_p="0.95",
            pictures=8,
            pictures_in="answers",
            points_in="thousandths",
        ),
    ),
    "moonshotai/Kimi-K3.1-Pro": Known(
        maker="Moonshot AI",
        name="Kimi K3.1 Pro",
        size="2.8T, a mixture of experts with 104B of them active at a time",
        licence="the Kimi K3.1 Pro License",
        checkpoint="https://huggingface.co/moonshotai/Kimi-K3.1-Pro",
        too_large="With 2.8 trillion parameters of 4 bits it takes 1.4 TB and more of VRAM, and "
        "the form takes a download for 36 GB at the most",
        effort="low, high and max",
        efforts=("low", "medium", "high", "max"),
        drops="",
        service="nebius",
        serves="Nebius's list of LLMs has it by the same name",
        precision="Nebius's public list of LLMs says `fp4` and us-north1 of it, and its maker's "
        "card MXFP4 of the weights. Both were read on 29 December 2026.",
        price=(2.00, 0.20, 10.00),
        # The sampling is what its card's own results were made with. Asked on 29 December 2026 it
        # pointed 7 pixels off in the middle when it was told nothing of the pictures' size, which
        # nothing else made better. While Nebius was busy that day it turned requests down for the
        # bytes of the pictures that were not in its cache. In 6 rounds it took the two of a look
        # never as the robot's server makes them (530 kB), and always at quality 60 (140 kB). In
        # such pictures Kimi pointed 6 pixels off. Where the oldest go, all that follows has to be
        # read anew. It took 100 pictures in one request, so 96 are sent before that comes.
        ways=Ways(
            longest_answer=16_384,
            temperature="1.0",
            top_p="0.95",
            pictures=96,
            pictures_in="answers",
            picture_quality=60,
            points_in="pixels",
        ),
    ),
}
"""By the name that the service has for it. Any other LLM is told of by that name alone, and what a
person has to know of it is marked in the form."""


def ways_of(llm: str) -> Ways:
    """How this one is asked where nobody says otherwise."""
    return KNOWN[llm].ways if llm in KNOWN else Ways()


__all__ = ["KNOWN", "NUMBERS", "PLACES", "Known", "Ways", "ways_of"]
