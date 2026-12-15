# Laya

Laya, in this process: an encoder off Hugging Face, no server and no key. Made by
[NandhaKishorM/laya](https://github.com/NandhaKishorM/laya), Apache-2.0, read at `main` on
2026-09-22 against 0.3.5 on PyPI (fifteen releases, 0.1.0 through 0.3.5). It is the row that is
not a server, and the proof that this seam is a protocol and not an HTTP call: the same four
questions reach it unchanged and there is nowhere to send them.

**Nothing here has ever answered a real robot.**

## What it is

Three checkpoints, all pulled from Hugging Face the first time one is asked for:

* `english` (`convaiinnovations/laya`, 421M, ModernBERT-large, 512 tokens)
* `multilingual` (`convaiinnovations/laya-multilingual`, 322M, mmBERT-base, 1,024 tokens, 100+
  languages)
* `typed-decisions` (`convaiinnovations/laya-typed-decisions`, 421M, ModernBERT-large, 1,024
  tokens), which is the one Roboglot asks for

The bundle repo holds all three, `english` at the root and the other two in subfolders, and
`snapshot_download` fetches only the one asked for. It wants Python 3.10 and up.
`snapshot_download` fetches from wherever `HF_ENDPOINT` points, with your Hugging Face token
where it finds one, so an `HF_ENDPOINT` that came from a project's `.env`, or a
`HUGGINGFACE_CO_STAGING` it turns on, stops the run before anything loads, naming the file.
Export it in your shell to use another Hub.

## What you need

* **The extra.** `roboglot[laya]`, which pulls torch.
* **No GPU.** It needs none, which is the point of it: the order is `cuda -> mps -> cpu`, an
  unavailable device warns and falls back, an out-of-memory falls back at runtime too, and
  float32 is forced on `cpu` and `mps`.

## The shortest way to try it

```bash
uv pip install "roboglot[laya]"   # not run here; nothing to start after it, and no port and no key
roboglot run arm-grip-check --robot lerobot:mock --decision-llm laya --decision-mode shadow  # not run here: no decision LLM is installed on this machine
```

## The row

Every name Roboglot spells for it lives in its row in
[`catalogue.py`](../../../roboglot/agent/decision/catalogue.py), `PRESETS["laya"]`, a decision
LLM having no `upstream_api.py`.

| Field | Value |
|---|---|
| `name` | `laya` |
| `backend` | `laya`, the `IN_PROCESS` constant, not `systemone`: it is imported, never posted to |
| `summary` | `Laya, in this process: an encoder off Hugging Face, no server and no key` |
| `install` | `uv pip install "roboglot[laya]"`, quoted because an unquoted `[laya]` is a glob the shell eats before pip sees it. It pulls torch, and the weights download on first use |
| `url` | `none`, because it has no address at all and nothing leaves the machine |
| `key_env` | `none`; the field names a server that wants no key, and this is not a server, so not even the literal `local` the HTTP client would send goes anywhere |
| `llm_id` | `typed-decisions` |
| `price` | `none`, see [What it costs](#what-it-costs) |
| `extra` | `laya`, so `roboglot[laya]` |
| `sdk` | `laya`, the import name that says whether the extra is here |

A test reads the url, the LLM, the key, the install line and the extra back off this page.
`--decision-url` overrides the address, which here overrides nothing because there is none to
move, while `--decision-llm laya:multilingual` overrides the LLM id. `--decision-key` has nowhere
to go either, so typed beside `--decision-llm laya` it stops the run, and `ROBOGLOT_DECISION_KEY`
is not read.

## What it costs

* **Money.** The row has no price, which is neither free nor unknown:
  `factory.resolve_decision_price` turns it into the self-hosted rate Roboglot already prices an
  LLM on your own machine at.
* **Time.** Nobody has timed it against a robot. Its own README measures 33 ms for a single
  question on a T4 and 7.2 ms a question batched, against an LLM reload at 7.4 s on a CPU and
  10.3 s on a T4. The question fits the budget at the seam many times over and the reload is
  seven times it, so what has to be kept off a turn is the load rather than the inference.

## What to know before you point a robot at it

- **The LLM name Roboglot sends is `typed-decisions`, not `laya`.** `predict(model=...)` goes
  through `normalise_name()`, which lowercases, strips and then looks up a closed alias table,
  raising `ValueError` on anything else, so a Hugging Face repo id is rejected and the bare name
  `laya` is an alias for the plain **English** checkpoint rather than the decision-tuned one.
- **The Router's defaults are built for a notebook, not for a run.** `max_loaded=1` with
  `preload=False` evicts on every LLM switch, a reload its own README measures at 7.4 s against
  a one-second budget. Roboglot builds `Router(preload=True, default=<the LLM>)` so what is
  preloaded is the checkpoint the run will ask for, falling back to `Router(preload=True,
  max_loaded=2)` where that keyword is not accepted.
- **It loads lazily and calls off the loop.**
  * The load happens on the turn that first needs it, because paying seven seconds while the CLI
    parses would stall every run that never reaches a turn. A load that failed is remembered, so
    a broken install costs one attempt rather than one a turn.
  * `predict` is a synchronous `@torch.no_grad()` forward pass, so Roboglot calls it on a thread
    of its own: the loop it would block is the one holding the robot's deadman.
- **A load or a pass the turn's second overtook goes on, once.**
  * The stepper's second and the fast lane's in `roboglot drive` cancel the wait and not the
    work. A load the second overtook goes on to its end and is kept, so the first turn after it
    is answered. A forward pass goes on to its end and its answer is dropped.
  * While either is still running and no turn is waiting for it, a turn starts nothing behind it
    and goes to the pilot LLM as `gate: error`. Its record says
    `Busy: the load of the decision LLM's weights was still running` or
    `Busy: a forward pass an earlier turn started was still running`. At most one load and one
    pass exist at a time.
  * `roboglot drive` loads before its prompt opens. `roboglot run` loads on its first turn, so
    the turns of a run's first seconds can read that way.
- **Its confidence is two scales under one key, and neither is Jev's.**
  * A choice or a score reports normalised Shannon entropy, `1 - H(p)/log k`, 0.0 to 1.0. A noul
    reports `round(max(p_true, 1 - p_true), 4)`, which floors at 0.5 and never drops below it.
    Roboglot reads a noul's raw probability against `DONE_THRESHOLD` and `HUMAN_THRESHOLD`, both
    0.5, and not its confidence at all.
  * Roboglot's floors are two of TypeSafe's numbers with two of its own between them, all four
    shaped around Jev, while this one computes confidence by its own formula. So anybody tuning
    one from these numbers needs to know the two are not comparable:
    [how a turn is decided](README.md#how-a-turn-is-decided).
- **A wide allowlist can raise rather than answer.** `head_max_len` is 192 tokens and each option
  is truncated to 48, the state getting what is left. Options that do not fit make `system_one`
  raise `ValueError("question %r options exceed head_max_len=%d")`, which Roboglot records as
  `gate: error` and hands to the pilot LLM, so it costs a turn rather than a run.

> [!WARNING]
> **Some of its shipped calibration is wrong by its own account.** `common.py` clamps checkpoint
> temperatures to `[0.5, 5.0]` and emits a `RuntimeWarning` naming the buckets it rejected, and
> its own source comment states that the shipped `choice:11+` bucket is 0.1006, a temperature that
> would publish a 0.24 top probability as 0.99. Treat a confidence out of an affected bucket as
> uncalibrated.

## How it was checked

What was read, what is assumed, and where the page stands.

## VERIFIED (read from its README and source on 2026-09-22, laya 0.3.5 with the repository at `main`)

| Thing | Value | What Roboglot does with it |
|---|---|---|
| No HTTP layer at all | no `/v1/systemone`, no FastAPI, uvicorn, flask, starlette or aiohttp import, no `app =` and no `async def` anywhere; checked twice, by a grep over every source file and the README and against the full 49-blob repository tree | reached through Roboglot's own `laya.py` rather than `systemone.py`: no port, no key, and no request leaving the machine |
| Licence, releases, install | `Apache-2.0`; fifteen releases on PyPI, 0.1.0 through 0.3.5; `requires-python >= 3.10`; pulls `torch>=2.0`, `transformers>=4.48`, `safetensors`, `huggingface_hub` and `numpy` | the pin this page quotes, and why the extra is separate from `roboglot[decision]` and why neither is in `roboglot[all]`: a decision LLM nobody asked for should not drag torch into an install |
| `english` and `multilingual` | `convaiinnovations/laya`, 421M, ModernBERT-large, 512 tokens; and `convaiinnovations/laya-multilingual`, 322M, mmBERT-base, 1,024 tokens, 100+ languages | the first is what the bare alias `laya` resolves to and is not what Roboglot asks for; the second is `--decision-llm laya:multilingual` |
| `typed-decisions` | `convaiinnovations/laya-typed-decisions`, 421M, ModernBERT-large, 1,024 tokens; a subfolder of the bundle repo, fetched alone by `snapshot_download` | the row's `llm_id`, and what `laya.py` passes as `default` so the preload is the checkpoint the run will use |
| Device resolution | `cuda -> mps -> cpu` with no device argument; an unavailable explicit device warns and falls back; an OOM in `.to(device)` or in the forward pass moves the LLM to CPU at runtime; float32 and no autocast on `cpu` and `mps` | CPU-only is fully supported, which is what makes this the row you can run with no GPU at all |
| The names it accepts | a closed alias table through `normalise_name()`: `en` / `laya` / `default` to `english`, `multi` / `ml` / `laya-multilingual` to `multilingual`, `typed` / `typed_decisions` / `laya-typed-decisions` / `decisions` to `typed-decisions`, anything else a `ValueError`; `auto_task_detection` defaults to `False` and when `True` wants an exact question-id set match against one of four hardcoded workflow signatures | Roboglot sends the canonical `typed-decisions` and a Hugging Face repo id would be refused; the decision-tuned checkpoint is only ever reached by passing `model=`, so the row does |
| Router and `predict` | `Router(models=None, device=None, token=None, max_loaded=1, default="english", auto_task_detection=False, preload=False, standalone_repos=False)`, whose defaults its README measures reloading at 7.4 s on a CPU and 10.3 s on a T4; `predict` itself is synchronous, `@torch.no_grad()`, every question in one batched forward pass, one row per question, with an `RLock` over load, unload and the LRU (its own tests prove 8 concurrent `load()` calls build exactly one agent) and inference explicitly left outside that lock | the signature is read with `inspect.signature` before `default` is passed, so an older Router gets `Router(preload=True, max_loaded=2)` rather than a `TypeError` that a real failure inside somebody's `Router` could hide in; against `TIMEOUT_S` of 1.0 s in `base.py`, any server-shaped use needs one or the other; and the forward pass runs on a thread of its own in `laya.py` so the deadman's loop keeps running |
| Result dict | `{"model": "laya-rl-agent", "answers": {...}, "usage": {"input_tokens": int, "output_tokens": 0}}`, plus `"routing"` through `Router.predict` and a per-answer `action` sub-dict `{"act_probability": float}` that is not in the wire format. `result["model"]` is that hardcoded literal on every call whatever ran. `input_tokens` is a real tokeniser count, `int(b["attention_mask"].sum())`, and `output_tokens` is a hardcoded `0` | `stepper._answer` takes a plain mapping as readily as an SDK object; the record says the checkpoint Roboglot asked for, since the one that answered is only in `result["routing"]["model"]`; `_usage` reads `input_tokens`, so this is one of the two rows whose turns are costed **measured** rather than estimated and the log prints the count with no `~`. The zero output is discarded as a field never filled in, which never reaches the flag, and the cost is $0 regardless because a checkpoint in your own process is charged at the self-hosted rate; `act_probability` is ignored |
| Confidence | choice and score are normalised Shannon entropy, `1 - H(p)/log k`, 0.0 to 1.0; a noul is `round(max(p_true, 1 - p_true), 4)`, floored at 0.5, and carries no `probabilities` where a choice and a score do | a choice is read against `FLOORS` (brake 0.50, read 0.60, motion 0.85, confirm 0.90); a noul's confidence is not read at all, only its raw probability against `DONE_THRESHOLD` and `HUMAN_THRESHOLD`. The choice probabilities are read too, so its answers do get the `decide?` runner-up line in the log, which a noul on its own would not |
| Questions, limits, calibration | `type` and `instructions` required, read as `qdef["type"]` so a missing key is a `KeyError`, `criteria` optional; the types are exactly `choice`, `score` and `noul`; state may be a string, a dict or a list; `max_len` 512 on `english` and 1,024 on the other two, `head_max_len` 192, each option truncated to 48 tokens; and `common.py` clamps checkpoint temperatures to `[0.5, 5.0]` with a `RuntimeWarning` naming the rejected buckets, its own comment putting the shipped `choice:11+` bucket at 0.1006 | Roboglot's four questions are the same plain dicts every other preset gets, over the flat mapping of short English strings `stepper._build_state` builds; options that do not fit raise, and `Stepper.advise` catches that as `gate: error`; and the warning above stands, since a confidence out of an affected bucket is not a number to tune a floor with |

## UNVERIFIED, and what Roboglot does about each

| Name | The assumption | What Roboglot does |
|---|---|---|
| `WIRE_COMPATIBLE` | that its result keeps the shape Roboglot's reader parses, though nothing here goes near `typesafe_sdk` | the SDK wants the `model` and `usage` keys present and lets their contents be null; Roboglot's own reader takes an answer as an object or as a plain mapping, and one it cannot read costs the turn as `gate: unreadable` or `gate: error` and goes to the pilot LLM rather than raising |
| `CONFIDENCE_MEANS_THE_SAME` | that its confidence is comparable to the one Roboglot's floors were set against. It is not: this one computes confidence by its own formula, and the floors (brake 0.50, read 0.60, motion 0.85, confirm 0.90) are Jev-shaped and unmeasured here | nothing automatic. `--decision-mode shadow` records what it would have chosen without letting it act, which is how the floors get re-tuned |
| `LATENCY_UNDER_ONE_SECOND` | that a forward pass answers inside the turn budget on whatever CPU you have. Nobody has measured it against a robot | `TIMEOUT_S` is 1.0 s, enforced with `asyncio.timeout` around `decide()` in `stepper.py` so it holds whatever the backend is; a turn that runs out escalates to the pilot LLM and the record says how long it waited |
| `USAGE_REPORTED` | that `int(attention_mask.sum())` is the number you would want billed. It is what the LLM actually read, which is the honest answer for a forward pass and not the same thing as a hosted API's notion of an input token, and the zero output is a constant rather than a count | Roboglot takes it as a measurement, so these turns are recorded without `usage_estimated` while a row that counts nothing is recorded with it. It costs nothing either way |
| `PYTHON_FLOOR` | that its own interpreter floor is its own | nothing. `roboglot[laya]` is an import into Roboglot's own process, on Roboglot's own Python |
| `ALIAS_TABLE_IS_CLOSED` | that `typed-decisions` keeps resolving | an unknown name raises `ValueError` rather than falling back to `english`, which is the right direction: a rename would refuse the run rather than quietly answer with the wrong checkpoint |
| `OPTIONS_OVER_HEAD_MAX_LEN_RAISE` | that Roboglot's labels fit in 192 tokens | a wide allowlist is where they would not, and that turn becomes `gate: error` and goes to the pilot LLM; `MAX_CALLS_PER_VERB` of 12 bounds one verb's share of it |
| `NOUL_CONFIDENCE_FLOOR_IS_HALF` | that a confidence is a confidence | on a noul this one cannot go below 0.5, so no floor should be read against it; Roboglot reads the raw probability instead |

## Status

* It has never answered a real robot. `--decision-mode shadow` is how that changes: it asks every
  turn and acts on nothing.
* The client is exercised against a stand-in rather than the real package: `tests/fake_laya.py`,
  installed in its place, loads no weights, and `tests/test_decision_llms.py` drives the seam,
  the lazy load, the remembered failure and the `to_thread` hop included.
* On a machine without the extra, `roboglot doctor` prints the row as `missing (roboglot[laya])`,
  `none needed` for the key, `typed-decisions` for the LLM and `in this process` where every
  other row has a URL.

## How to help

Run it in shadow mode on your own bench and report what came back:
[measuring it yourself](README.md#measuring-it-yourself) has the commands.

* **The numbers worth sending** are the agreement rate against what the pilot LLM chose, the
  latency per turn on the hardware you ran it on, and the answers that surprised you.
* **Say** which checkpoint you asked for, whether it ran on `cuda`, `mps` or `cpu`, and whether a
  turn came back as `gate: error` with `ValueError` as its `error`, which is what options that
  overflow `head_max_len` raise.
* **Send that turn's `labels` with it.** The record keeps an error's type and never its message,
  and how many calls your body put on offer, and how long they are, decide whether they fit.
* **If a floor looks wrong,** [how a turn is decided](README.md#how-a-turn-is-decided) has them,
  and a shadow record moves one.
