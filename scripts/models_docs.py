"""Render the tables in `docs/models/`, and the README's two of the same rows, from the code that
decides what Roboglot takes, or check that the pages still hold what the code says.

Every table on those pages that names a model, a vendor, a flag, a key or a rate sits between two
markers this script owns, and the rows between them are the catalogues rendered:
`roboglot/agent/providers/catalogue.py` and `factory.py` for the pilots, `local.py` for the local
servers, `roboglot/agent/decision/catalogue.py` for the decision LLMs and
`roboglot/adapters/policies.py` for the policy types. So a row is changed in the code and this
script run, never in a table, and a test runs it on every commit and fails when a page says
something the code no longer does.

    uv run --no-sync python scripts/models_docs.py          # rewrite the pages
    uv run --no-sync python scripts/models_docs.py --check  # exit 1 if any page would change

It imports the catalogues and nothing that reaches a vendor, and it reads no environment: a
`ROBOGLOT_LLM` or an `OPENAI_BASE_URL` on the machine that runs it changes nothing it writes.
"""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Sequence

from docs_blocks import Block, Script, anywhere, table

from roboglot.adapters.catalogue import ARM_BENCH, MARK
from roboglot.adapters.policies import FAMILIES, NOT_SERVED, PolicyFamily
from roboglot.agent.decision.catalogue import (
    DECISIONS_API,
    IN_PROCESS,
    PRESET_NAMES,
    PRESETS,
    SYSTEM_ONE,
    DecisionSpec,
)
from roboglot.agent.providers.catalogue import (
    CLOUD_NAMES,
    KEY_FALLBACKS,
    LOCAL_NAMES,
    OPEN_ENDED,
    OPENROUTER_PRICES_CHECKED,
    PRICES_CHECKED,
    LLMSpec,
    Price,
    llms_for,
)
from roboglot.agent.providers.factory import EXTRA_FOR, KEY_ENV, OPENAI_COMPATIBLE
from roboglot.agent.providers.local import PRESETS as LOCAL_PRESETS
from roboglot.agent.providers.openai import BASE_URL_ENV, DEFAULT_BASE_URL

#: Who makes or runs each thing a page names, as a reader would say it. A name the code adds
#: and this table does not know is an error rather than a blank cell, so a new vendor cannot
#: reach a page unnamed.
MAKERS: dict[str, str] = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "gemini": "Google",
    "grok": "xAI",
    "mistral": "Mistral AI",
    "deepseek": "DeepSeek",
    "cohere": "Cohere",
    "qwen": "Alibaba Cloud (Qwen)",
    "kimi": "Moonshot AI (Kimi)",
    "glm": "Z.ai (GLM)",
    "meta": "Meta",
    "openrouter": "OpenRouter, other vendors' LLMs behind one key",
    "local": "any server that speaks OpenAI's API",
    "ollama": "Ollama",
    "vllm": "vLLM",
    "llamacpp": "llama.cpp's `llama-server`",
    "lmstudio": "LM Studio",
}

#: The company or project behind each name `--llm` and `--decision-llm` take, as one row of
#: `vendors.md` names it, so a company that fills two roles is one row there.
COMPANIES: dict[str, str] = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "gemini": "Google",
    "grok": "xAI",
    "mistral": "Mistral AI",
    "deepseek": "DeepSeek",
    "cohere": "Cohere",
    "qwen": "Alibaba Cloud",
    "kimi": "Moonshot AI",
    "glm": "Z.ai",
    "meta": "Meta",
    "openrouter": "OpenRouter",
    "local": "any server that speaks OpenAI's API",
    "ollama": "Ollama",
    "vllm": "vLLM",
    "llamacpp": "llama.cpp",
    "lmstudio": "LM Studio",
    "decision:jev": "TypeSafe",
    "decision:openai": "OpenAI",
    "decision:kev": "Kev (jaredpalmer/kev)",
    "decision:openjev": "OpenJev (razorback16/openjev)",
    "decision:opendecision": "OpenDecision",
    "decision:local": "any server that speaks System One",
    "decision:laya": "Laya",
}

#: What the README's table of pilots calls each one a person picks: the LLM's name where its vendor
#: is known by it, and the server's where the LLM is one's own.
PILOTS: dict[str, str] = {
    "anthropic": "Claude",
    "openai": "OpenAI",
    "gemini": "Gemini",
    "grok": "Grok",
    "mistral": "Mistral",
    "deepseek": "DeepSeek",
    "cohere": "Cohere",
    "qwen": "Qwen",
    "kimi": "Kimi",
    "glm": "GLM",
    "meta": "Meta",
    "openrouter": "OpenRouter",
    "ollama": "Ollama (local)",
    "vllm": "vLLM (local)",
    "llamacpp": "llama.cpp (local)",
    "lmstudio": "LM Studio (local)",
    "local": "any OpenAI compatible server",
}

#: What a local server's line adds to its name, where a line without it would not show how the
#: server is used: the id of an LLM it serves, or the address a preset has none of.
LOCAL_ARGS = {
    "ollama": ":qwen3:8b",
    "vllm": ":Qwen/Qwen3-8B",
    "local": " --base-url http://host:8000/v1",
}

#: The vendors whose own SDK picks the address, which Roboglot leaves alone.
SDK_ADDRESS = ("anthropic", "gemini")

_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]


def number_word(n: int) -> str:
    """`n` as the docs write a count: a word up to twenty, digits past it."""
    return _WORDS[n] if 0 <= n < len(_WORDS) else str(n)


def maker(name: str) -> str:
    try:
        return MAKERS[name]
    except KeyError:
        raise SystemExit(
            f"scripts/models_docs.py has no maker for {name!r}: add it to MAKERS"
        ) from None


def company(name: str) -> str:
    try:
        return COMPANIES[name]
    except KeyError:
        raise SystemExit(
            f"scripts/models_docs.py has no company for {name!r}: add it to COMPANIES"
        ) from None


def rate(value: float | None) -> str:
    """A rate the way the guides write one: 2.0 as 2, every other digit kept, none for a rate
    the vendor does not publish."""
    return "none" if value is None else str(value).removesuffix(".0")


def rates(price: Price | None) -> str:
    if price is None:
        return "unpriced"
    return " / ".join(
        rate(r) for r in (price.input, price.output, price.cache_read, price.cache_write)
    )


def key_cell(name: str) -> str:
    key = f"`{KEY_ENV[name]}`"
    return f"{key}, or `{KEY_FALLBACKS[name]}`" if name in KEY_FALLBACKS else key


def address(name: str) -> str:
    """Where a vendor's requests go when nothing overrides it."""
    if name in SDK_ADDRESS:
        return "the SDK's own"
    if name == "openai":
        return f"`{DEFAULT_BASE_URL}`, or `{BASE_URL_ENV}`"
    module = importlib.import_module(f"roboglot.agent.providers.{name}")
    url = getattr(module, OPENAI_COMPATIBLE[name]).base_url
    return f"`{url}`"


# ── the blocks ──────────────────────────────────────────────────────────────────────────


def pilot_vendors() -> str:
    rows = []
    for name in CLOUD_NAMES:
        ids = llms_for(name)
        count = f"[{len(ids)}](#{name})"
        if name in OPEN_ENDED:
            count = f"[{len(ids)}, and ids it lists](#{name})"
        rows.append(
            [
                f"`{name}`",
                maker(name),
                f"`roboglot[{EXTRA_FOR[name]}]`",
                key_cell(name),
                address(name),
                f"`{ids[0].id}`",
                count,
            ]
        )
    return table(("`--llm`", "Who", "Extra", "Key", "Address", "Default", "Ids"), rows)


def pilot_local() -> str:
    rows = []
    for name in LOCAL_NAMES:
        url = LOCAL_PRESETS[name]
        where = f"`{url}`" if url else "none: give `--base-url` or `ROBOGLOT_BASE_URL`"
        rows.append(
            [
                f"`{name}`",
                maker(name),
                where,
                f"`roboglot[{EXTRA_FOR[name]}]`",
                f"`{KEY_ENV[name]}`, or none",
            ]
        )
    return table(("`--llm`", "Server", "Default address", "Extra", "Key"), rows)


def _notes(i: int, m: LLMSpec) -> str:
    notes = ["default"] if i == 0 else []
    if m.api == "responses":
        notes.append("Responses API")
    if not m.forced_tools:
        notes.append("asked with `auto`")
    return ", ".join(notes)


def pilot_ids() -> str:
    total = sum(len(llms_for(name)) for name in CLOUD_NAMES)
    # a rate read on a day of its own is dated so, as its row is: one added after the catalogue's
    # own read would otherwise be dated to a day nobody had read it
    later = "".join(
        f", `{name}:{m.id}`'s on {m.price.checked}"
        for name in CLOUD_NAMES
        for m in llms_for(name)
        if m.price is not None
        and m.price.checked not in (None, PRICES_CHECKED, OPENROUTER_PRICES_CHECKED)
    )
    out = [
        f"{total} LLM ids from {number_word(len(CLOUD_NAMES))} cloud vendors. Rates are USD "
        f"per million tokens, input / output / cache read / cache write, as each vendor's own "
        f"page gave them on {PRICES_CHECKED}{later}, and OpenRouter's list on "
        f"{OPENROUTER_PRICES_CHECKED}. None is a rate the vendor does not publish, and unpriced "
        "an LLM with no public per-token rate at all, which a run records as an unknown cost "
        "rather than a free one."
    ]
    for name in CLOUD_NAMES:
        rows = [
            [
                f"`{name}:{m.id}`",
                m.label,
                m.status,
                "yes" if m.vision else "no",
                _notes(i, m),
                rates(m.price),
            ]
            for i, m in enumerate(llms_for(name))
        ]
        out.append(f"### `{name}`")
        out.append(table(("`--llm`", "Label", "Status", "Frames", "Notes", "USD per Mtok"), rows))
    return "\n\n".join(out)


def _wire(spec: DecisionSpec) -> str:
    return {
        SYSTEM_ONE: "System One, `POST /v1/systemone`",
        DECISIONS_API: "OpenAI's Decisions API, `POST /v1/decisions`",
        IN_PROCESS: "none: asked in this process",
    }.get(spec.backend, spec.backend)


def _runs(spec: DecisionSpec) -> str:
    if spec.backend == IN_PROCESS:
        return "in this process"
    if spec.key_env:
        return "hosted, by its maker"
    return "a server you run" if spec.url else "a server you run, at `--decision-url`"


def _decision_address(spec: DecisionSpec) -> str:
    if spec.url:
        return f"`{spec.url}`"
    if spec.backend == IN_PROCESS:
        return "none"
    return "the SDK's own" if spec.key_env else "the one you give"


def _decision_rate(spec: DecisionSpec) -> str:
    if spec.price is None:
        return "nothing billed: it is yours"
    return f"{rate(spec.price.input)} / {rate(spec.price.output)}, {spec.price.source}"


def decision_rows() -> str:
    rows = [
        [
            f"`{name}`",
            PRESETS[name].summary,
            _wire(PRESETS[name]),
            _runs(PRESETS[name]),
            f"`{PRESETS[name].key_env}`" if PRESETS[name].key_env else "none",
            f"`roboglot[{PRESETS[name].extra}]`" if PRESETS[name].extra else "none",
            _decision_address(PRESETS[name]),
            f"`{PRESETS[name].llm_id}`" if PRESETS[name].llm_id else "the server's own",
            "with `--decision-frames`" if PRESETS[name].sees else "no",
            _decision_rate(PRESETS[name]),
            f"[{name}](../guides/decision-llms/{name}.md)",
        ]
        for name in PRESET_NAMES
    ]
    header = (
        "`--decision-llm`",
        "What it is",
        "Wire",
        "Runs",
        "Key",
        "Extra",
        "Address",
        "Default LLM",
        "Frames",
        "USD per Mtok in / out",
        "Guide",
    )
    return table(header, rows)


def roles() -> str:
    ids = sum(len(llms_for(name)) for name in CLOUD_NAMES)
    vlas = sum(1 for family in FAMILIES if family.takes_words)
    rows = [
        [
            "**Pilot LLM**",
            "`--llm VENDOR[:LLM]`",
            "yes, and `fake`, the scripted pilot, flies when nothing names one",
            f"{ids} ids from {number_word(len(CLOUD_NAMES))} cloud vendors, more through "
            f"OpenRouter's own list, and {number_word(len(LOCAL_NAMES))} local presets",
            "[pilot-llms.md](pilot-llms.md)",
        ],
        [
            "**Decision LLM**",
            "`--decision-llm NAME[:LLM]`",
            "no, and off unless a run names one",
            f"{number_word(len(PRESET_NAMES))} decision LLMs, hosted or your own",
            "[decision-llms.md](decision-llms.md)",
        ],
        [
            "**Learned policy**",
            "`--policy-url`, to a `roboglot policy serve` or an endpoint as `hf:NAME`",
            "no, and the SO-101 arm alone takes one",
            f"{number_word(len(FAMILIES))} LeRobot policy types, {number_word(vlas)} of them "
            "VLAs, served from the Hub",
            "[vlas.md](vlas.md)",
        ],
    ]
    return table(("Role", "Named with", "Required", "What Roboglot names", "Page"), rows)


def _listed(parts: Sequence[str], word: str = "and") -> str:
    """`a`, `a and b`, or `a, b and c`."""
    return f" {word} ".join(part for part in (", ".join(parts[:-1]), parts[-1]) if part)


def _flown() -> str:
    """The LLMs that have piloted a real robot, each with the first day it did."""
    first: dict[str, str] = {}
    for day in ARM_BENCH:
        for runs in day.runs:
            for pilot in runs.pilots:
                first.setdefault(pilot, day.day)
    said = _listed([f"`{pilot}` first on {day}" for pilot, day in first.items()])
    have = "LLM has" if len(first) == 1 else "LLMs have"
    text = f"{MARK['verified']} {number_word(len(first))} {have} flown the SO-101 arm, {said}"
    if not any(pilot.startswith("openrouter:") for pilot in first):
        text += ". No OpenRouter LLM has answered a real Roboglot request"
    return text


def readme_roles() -> str:
    """The same three roles as a front page says them: what each does, and how far it has got."""
    ids = sum(len(llms_for(name)) for name in CLOUD_NAMES)
    vlas = sum(1 for family in FAMILIES if family.takes_words)
    servers = _listed([company(name) for name in LOCAL_NAMES if LOCAL_PRESETS[name]], "or")
    rows = [
        [
            "**Pilot LLM**, required",
            "`--llm VENDOR[:LLM]`",
            "reads the robot's manifest, plans, calls its verbs one turn at a time and judges the "
            "result",
            f"{ids} LLM ids from {number_word(len(CLOUD_NAMES))} cloud vendors, more through "
            f"OpenRouter, and any LLM your own {servers} serves",
            _flown(),
        ],
        [
            "**Decision LLM**, optional",
            "`--decision-llm NAME[:LLM]`",
            "answers the turns that are a choice among calls the body already has, with a "
            "probability, and writes nothing",
            f"{number_word(len(PRESET_NAMES))} decision LLMs, hosted or your own",
            f"{MARK['bound']} stand-ins only. None has answered a real robot",
        ],
        [
            "**Learned policy**, the SO-101 arm only",
            "`--policy-url`, to `roboglot policy serve` or to an endpoint as `hf:NAME`",
            "drives the arm for one `manipulate` or `pick` segment, at the arm's rate, with every "
            "goal held to its travel",
            f"{number_word(len(FAMILIES))} LeRobot policy types from the Hub, {number_word(vlas)} "
            f"of them VLAs: {_listed([family.label for family in FAMILIES])}",
            f"{MARK['bound']} a trained ACT from the Hub has answered Roboglot's own client from a "
            "laptop's CPU, and none has driven the real arm",
        ],
    ]
    header = ("Role", "Named with", "What it does", "What Roboglot names", "How far it has got")
    return table(header, rows)


def readme_pilots() -> str:
    """One row per pilot with a line that runs it as it stands, the cloud's first, then the
    scripted one that needs no key, then your own servers, the one with no preset last."""

    def row(name: str, key: str) -> list[str]:
        if name not in PILOTS:
            raise SystemExit(
                f"scripts/models_docs.py has no pilot called {name!r}: add it to PILOTS"
            )
        extra = EXTRA_FOR[name]
        run = f'uvx --from "roboglot[microduck,{extra}]" roboglot run hello-world --llm {name}'
        return [PILOTS[name], f"`roboglot[{extra}]`", key, f"`{run}{LOCAL_ARGS.get(name, '')}`"]

    scripted = '`uvx --from "roboglot[microduck]" roboglot run hello-world --llm fake`'
    rows = [
        *(row(name, key_cell(name)) for name in CLOUD_NAMES),
        ["fake (scripted)", "none", "none", scripted],
        *(
            row(name, f"`{KEY_ENV[name]}`, or none")
            for name in sorted(LOCAL_NAMES, key=lambda name: LOCAL_PRESETS[name] is None)
        ),
    ]
    return table(("Provider", "Extra", "Key", "Run"), rows)


def _code(text: str) -> str:
    """A need as a page writes it: a `--pin REPO@REVISION` and a config key set as code."""
    text = re.sub(r"(--pin [\w./-]+@REVISION)", r"`\1`", text)
    return re.sub(r"\((vlm_model_name|base_model_path)\)", r"(`\1`)", text)


def _licence(family: PolicyFamily) -> str:
    if family.licence_url is None:
        return family.licence
    return f"[{family.licence}]({family.licence_url}), read {family.licence_read}"


def policy_served() -> str:
    rows = [
        [
            f"`{family.type}`",
            family.label,
            family.maker,
            "yes" if family.takes_words else "no, it learns one task",
            "; ".join(_code(need) for need in family.needs) if family.needs else "nothing",
            family.gpu,
            _licence(family),
            family.ran,
        ]
        for family in FAMILIES
    ]
    header = (
        "Type",
        "Family",
        "Maker",
        "Told the subtask in words",
        "Needs besides the extra",
        "GPU",
        "Licence",
        "How far it has got",
    )
    return table(header, rows)


def policy_refused() -> str:
    rows = [
        [
            refused.name,
            refused.maker,
            f"`{refused.type}`" if refused.type else "none",
            refused.why,
            refused.would_change,
        ]
        for refused in NOT_SERVED
    ]
    return table(("Not served", "Maker", "LeRobot type", "Why not", "What would change that"), rows)


def vendor_roles() -> str:
    """One row per company or project, the roles it fills merged: OpenAI's pilot and decision
    rows are one row, and so are Physical Intelligence's two policy types."""
    seen: dict[str, dict[str, list[str]]] = {}

    def row(who: str) -> dict[str, list[str]]:
        return seen.setdefault(
            who, {"pilot": [], "decision": [], "policy": [], "key": [], "extra": []}
        )

    def add(entry: dict[str, list[str]], column: str, value: str) -> None:
        if value not in entry[column]:
            entry[column].append(value)

    for name in (*CLOUD_NAMES, *LOCAL_NAMES):
        entry = row(company(name))
        add(entry, "pilot", f"`{name}`")
        add(entry, "key", key_cell(name) if name in CLOUD_NAMES else "none needed")
        add(entry, "extra", f"`roboglot[{EXTRA_FOR[name]}]`")
    for name in PRESET_NAMES:
        spec = PRESETS[name]
        entry = row(company(f"decision:{name}"))
        add(entry, "decision", f"`{name}`")
        add(entry, "key", f"`{spec.key_env}`" if spec.key_env else "none needed")
        add(entry, "extra", f"`roboglot[{spec.extra}]`" if spec.extra else "none")
    for family in FAMILIES:
        entry = row(family.maker)
        add(entry, "policy", f"`{family.type}`")
        gated = any("gated" in need for need in family.needs)
        add(
            entry,
            "key",
            "a Hub token granted the gated tokenizer it names" if gated else "none needed",
        )
        add(entry, "extra", f"`{family.extra}`")
    rows = [
        [
            who,
            ", ".join(entry["pilot"]) or " ",
            ", ".join(entry["decision"]) or " ",
            ", ".join(entry["policy"]) or " ",
            ", ".join(entry["key"]),
            ", ".join(entry["extra"]),
        ]
        for who, entry in seen.items()
    ]
    header = (
        "Who",
        "Pilot, `--llm`",
        "Decision LLM, `--decision-llm`",
        "Learned policy, its `type`",
        "Key",
        "Extra",
    )
    return table(header, rows)


_PILOTS = "roboglot/agent/providers/catalogue.py"
_POLICIES = "roboglot/adapters/policies.py"

SCRIPT = Script(
    "models_docs",
    blocks={
        "roles": Block(f"{_PILOTS} and {_POLICIES}", anywhere(roles)),
        "pilot-vendors": Block("roboglot/agent/providers/factory.py", anywhere(pilot_vendors)),
        "pilot-local": Block("roboglot/agent/providers/local.py", anywhere(pilot_local)),
        "pilot-ids": Block(_PILOTS, anywhere(pilot_ids)),
        "decision-rows": Block("roboglot/agent/decision/catalogue.py", anywhere(decision_rows)),
        "policy-served": Block(_POLICIES, anywhere(policy_served)),
        "policy-refused": Block(_POLICIES, anywhere(policy_refused)),
        "vendor-roles": Block("the three catalogues", anywhere(vendor_roles)),
        "readme-roles": Block("the three catalogues and ARM_BENCH", anywhere(readme_roles)),
        "readme-pilots": Block(
            "roboglot/agent/providers/factory.py and local.py", anywhere(readme_pilots)
        ),
    },
    pages={
        "README.md": ("readme-roles", "readme-pilots"),
        "docs/models/README.md": ("roles",),
        "docs/models/pilot-llms.md": ("pilot-vendors", "pilot-local", "pilot-ids"),
        "docs/models/decision-llms.md": ("decision-rows",),
        "docs/models/vlas.md": ("policy-served", "policy-refused"),
        "docs/models/vendors.md": ("vendor-roles",),
    },
)

if __name__ == "__main__":
    sys.exit(SCRIPT.main(sys.argv[1:]))
