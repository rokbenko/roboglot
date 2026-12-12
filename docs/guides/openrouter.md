# OpenRouter

OpenRouter is a router rather than a lab. One key and one bill reach LLMs made by many vendors,
and OpenRouter decides which provider serves each call. With `OPENROUTER_API_KEY` set,
`--llm openrouter` makes one of them the pilot.

**No OpenRouter LLM has answered a real Roboglot request.**

**Nothing here has ever answered a real robot.**

```bash
uv pip install "roboglot[openrouter]"                    # not run here
export OPENROUTER_API_KEY=...                           # not run here: no OpenRouter key on this machine
roboglot run hello-world --llm openrouter --robot microduck:mock    # not run here against OpenRouter
```

* **An id names the vendor:** `anthropic/claude-opus-5.5`.
* **The address** is `https://openrouter.ai/api/v1`, over the same OpenAI-compatible client most
  of the other vendors use. `roboglot[openrouter]` installs the `openai` package and nothing else.
* **Where this page comes from.** Everything here about OpenRouter was read off its own
  documentation on 2026-10-06. The code is
  [`openrouter.py`](../../roboglot/agent/providers/openrouter.py).

## The rows Roboglot carries

```
$ roboglot list-models --llm openrouter
LLMs (--llm VENDOR:LLM, ROBOGLOT_LLM)
┌────────────┬─────────────────────────────┬────────────────────────────────────┬─────────┬─────────┐
│ provider   │ id                          │ label                              │ status  │ notes   │
├────────────┼─────────────────────────────┼────────────────────────────────────┼─────────┼─────────┤
│ openrouter │ openai/gpt-6-sol            │ GPT-6 Sol (via OpenRouter)         │ current │ default │
│            │ openai/gpt-6-luna           │ GPT-6 Luna (via OpenRouter)        │ current │         │
│            │ anthropic/claude-sonnet-5.5 │ Claude Sonnet 5.5 (via OpenRouter) │ current │         │
│            │ anthropic/claude-opus-5.5   │ Claude Opus 5.5 (via OpenRouter)   │ current │         │
│            │ anthropic/claude-fable-5.2  │ Claude Fable 5.2 (via OpenRouter)  │ current │         │
│            │ google/gemini-4-hydrogen    │ Gemini 4 Hydrogen (via OpenRouter) │ current │         │
│            │ x-ai/grok-4.7               │ Grok 4.7 (via OpenRouter)          │ current │         │
└────────────┴─────────────────────────────┴────────────────────────────────────┴─────────┴─────────┘
openrouter: the rows above are a selection. An id Roboglot does not carry can be named as --llm openrouter:AUTHOR/LLM (or AUTHOR/LLM:free). A few shapes of id are refused on their spelling alone. Any other is checked against OpenRouter's public LLM list when a run starts. That list has to carry the id with tool calling, and one Roboglot takes is priced from it.
```

The first row is the default, so `--llm openrouter` runs `openai/gpt-6-sol`.

**What gets a row.** An LLM from a vendor Roboglot already drives on its own API, served by its
own maker. Its entry in OpenRouter's LLM list on 2026-11-14 named `tools` and `tool_choice` among
its supported parameters, took `image` input and carried no `expiration_date`.

**The rates** are dollars per million tokens, from OpenRouter's per-token figures on its list that
day. They are the base rates rather than the higher ones some entries charge past a long prompt:

| Id | Asked with | Frames | In / out / cache read / cache write |
|---|---|---|---|
| `openai/gpt-6-sol` | `tool_choice: "required"` | yes | 2 / 10 / 0.2 / 2.5 |
| `openai/gpt-6-luna` | `tool_choice: "required"` | yes | 0.1 / 0.5 / 0.01 / 0.125 |
| `anthropic/claude-sonnet-5.5` | `tool_choice: "auto"` | yes | 2 / 10 / 0.1 / 2.5 |
| `anthropic/claude-opus-5.5` | `tool_choice: "auto"` | yes | 4 / 20 / 0.2 / 5 |
| `anthropic/claude-fable-5.2` | `tool_choice: "auto"` | yes | 8 / 40 / 0.2 / 10 |
| `google/gemini-4-hydrogen` | `tool_choice: "required"` | yes | 1.5 / 7.5 / 0.075 / 0.0833333333333333 |
| `x-ai/grok-4.7` | `tool_choice: "required"` | yes | 2 / 6 / 0.5 / none listed |

**The three Claude rows** are asked rather than told because they refuse a forced call.
OpenRouter's migration guide for Claude 5.5 says a forced `tool_choice` on Opus 5.5 or Sonnet 5.5
gets "the provider's 400", Anthropic's own sentence. Anthropic lists Fable 5.2 beside them as
refusing forced tool use. A turn answered in prose is the loop's to handle: it asks once more,
then ends the run.

## Ids Roboglot does not carry

You can name any other id too. It is checked in two steps, and taken only when it passes both.

1. **Its spelling, offline and before a key is read.** An OpenRouter id is `AUTHOR/LLM`, with
   `:free` the only suffix Roboglot takes. A few shapes are refused whatever the list says,
   several of them ids OpenRouter does list ([the shapes](#refused-before-a-key-is-read)).
2. **OpenRouter's public LLM list, before the first paid call.** Roboglot reads
   `GET https://openrouter.ai/api/v1/models` once per process, with no key and with its own
   `User-Agent`. `--base-url` moves the list along with the requests.

The run is refused when that list:

* does not carry the id, naming the nearest ids it does carry, when any come close,
* carries it without tool calling,
* says it expired on or before today,
* cannot be read within ten seconds, or is not in OpenRouter's shape. The run says so, rather than
  reading it as "no such LLM".

**How an id taken that way is used:**

* **The call.** It is asked with `tool_choice: "auto"`, or sent no `tool_choice` where its entry
  names none, as local LLMs are. Nobody here has seen how each provider behind OpenRouter words a
  refusal of a forced call.
* **The camera.** It gets the frame when its entry names `image` among its input modalities, and
  the detections as text when it does not.
* **The price** is its entry's base rates, recorded with `source: openrouter` and the day of the
  run, for any turn OpenRouter [does not bill](#what-a-turn-costs).

```
$ roboglot run hello-world --llm openrouter:qwen/qwen3.8-flsh --robot microduck:mock
✗ error: openrouter: 'qwen/qwen3.8-flsh' from --llm is not on OpenRouter's LLM list. Nearest on the
         list: qwen/qwen3.8-flash, qwen/qwen3.7-flash, qwen/qwen3.6-flash. See `roboglot
         list-models --llm openrouter` for the ids Roboglot carries.
```

That one ran against OpenRouter's real list, with no key, on 2026-10-06. An id with a suffix needs
`openrouter:` in front of it, because `--llm` splits at the first colon, and Roboglot says so when
the vendor is left off:

```
$ roboglot run hello-world --llm google/gemma-4-31b-it:free --robot microduck:mock
✗ error: unknown provider 'google/gemma-4-31b-it' in 'google/gemma-4-31b-it:free' from --llm. It
         reads as an OpenRouter id: --llm openrouter:google/gemma-4-31b-it:free. Pass a vendor, or
         a vendor and an LLM: --llm anthropic, --llm anthropic:claude-opus-5-5. Vendors: fake,
         anthropic, openai, gemini, grok, mistral, deepseek, cohere, qwen, kimi, glm, meta,
         openrouter, local, ollama, vllm, llamacpp, lmstudio.
```

### Refused before a key is read

| Shape | Why |
|---|---|
| `~author/...` | a `~` alias always resolves to the newest LLM of its family, so the LLM that answers could change under a run that names it |
| `openrouter/...` | OpenRouter's own routers choose the LLM per request, so neither the LLM that answers nor its price is known before the call |
| `:batch` | the batch-priced entry is served by OpenRouter's Batch API, and a run asks Chat Completions every turn |
| `:nitro` | a routing variant OpenRouter accepts on any id and does not list, and a request a priority endpoint serves is billed at that endpoint's priority rate; sort providers with --extra-body '{"provider": {"sort": "throughput"}}' instead |
| `:floor` | a routing variant OpenRouter accepts on any id and does not list, and a request a flex endpoint serves is billed at that endpoint's flex rate; sort providers with --extra-body '{"provider": {"sort": "price"}}' instead |
| `:exacto` | a routing variant OpenRouter accepts on any id and does not list, so there is no entry to check it against or price it from |
| `:thinking` | OpenRouter says to use the `reasoning` parameter instead, which --extra-body carries |
| `:extended` | OpenRouter says no LLM currently offers it |
| `:online` | OpenRouter says to use its `openrouter:web_search` server tool instead |

```
$ roboglot run hello-world --llm openrouter:~anthropic/claude-opus-latest --robot microduck:mock
✗ error: openrouter: '~anthropic/claude-opus-latest' from --llm is refused: a `~` alias always
         resolves to the newest LLM of its family, so the LLM that answers could change under a run
         that names it. Roboglot lists openai/gpt-6-sol, openai/gpt-6-luna,
         anthropic/claude-sonnet-5.5, anthropic/claude-opus-5.5, anthropic/claude-fable-5.2,
         google/gemini-4-hydrogen, x-ai/grok-4.7. See `roboglot list-models --llm openrouter`.
```

### Free LLMs

An id ending `:free` is its own entry on OpenRouter's list, with its own providers and its own
limits. It is checked like any other id Roboglot does not carry, and has no row of its own.

**The limits.** OpenRouter's limits page, read 2026-10-06, allows 20 requests a minute on them,
and 50 a day until 10 credits have been bought, 1,000 a day after.

**Past a limit,** OpenRouter refuses with an HTTP 429. Roboglot waits and asks the same turn
again, up to four times, after waits that grow from 5 seconds to a minute. So a minute's limit can
be waited out inside the task's `max_minutes`, and a day's still ends the run
([concepts/safety.md](../concepts/safety.md#when-the-llms-api-fails)). An error OpenRouter sends
inside a `200` is not asked again.

**Which providers serve a free LLM,** and what they do with a prompt, is up to them and to your
OpenRouter [privacy settings](#where-your-prompt-goes), which can leave a free LLM with no
provider you allow.

## Where your prompt goes

The system prompt, the conversation and, wherever the LLM takes one, the camera frame go to
OpenRouter, and on to whichever provider it picks for that LLM, under both their terms.

**What OpenRouter says it keeps.** Its FAQ, read 2026-10-06: "Prompt and completion are not logged
by default. We do zero logging of your prompts/completions, even if an error occurs, unless you
opt-in to logging them." And: "Providers that do log, or where we have been unable to confirm
their policy, will not be routed to unless the model training toggle is switched on in the privacy
settings tab."

**Narrowing the providers for one run.** `--extra-body` takes
`{"provider": {"data_collection": "deny"}}`, or `{"provider": {"zdr": true}}` for zero data
retention.

**Two headers name Roboglot** on every request, the LLM list's included:
`HTTP-Referer: https://github.com/rokbenko/roboglot` and `X-OpenRouter-Title: roboglot`.
OpenRouter credits an app on its public rankings by them. They say nothing about you, your robot
or your key, and nothing else is added.

**What does not go.** Nothing the `openai` package reads out of the environment for itself. That
is a line of `OPENAI_CUSTOM_HEADERS`, which may be a gateway's credential, and `OPENAI_ORG_ID` and
`OPENAI_PROJECT_ID`, OpenAI's identifiers for an account. They go to OpenAI's own API and to the
address `OPENAI_BASE_URL` gives `--llm openai`, and `--llm openrouter` sends OpenRouter none of
them. No authorization goes with a turn but your OpenRouter key, `--api-key` or
`OPENROUTER_API_KEY`, even where `OPENAI_CUSTOM_HEADERS` carries an `Authorization` line of its
own ([SECURITY.md](../../SECURITY.md)).

A turn OpenRouter answers with a redirect fails, because the client follows none.

## Routing preferences

Every request carries `{"provider": {"require_parameters": true}}`, so a `tool_choice` Roboglot
sends is one the serving provider honours. OpenRouter's provider routing page: providers "that
don't support all the LLM parameters specified in your request can still receive the request, but
will ignore unknown parameters. When you set `require_parameters` to `true`, the request won't
even be routed to that provider."

`parallel_tool_calls` is never sent. 13 of the 465 LLMs on the list when it was first read on
2026-10-06 named it, so with `require_parameters` a request carrying it would have reached almost
none of them. The loop takes the first call when an LLM sends several.

Anything else goes through `--extra-body`:

* **A `provider` object** is merged beside `require_parameters` rather than replacing it.
  `--extra-body '{"provider": {"sort": "price"}}'` sorts the providers by price and still insists
  on the parameters, and `{"provider": {"require_parameters": false}}` turns the insisting off.
* **Reasoning settings** go the same way: `--extra-body '{"reasoning": {"effort": "low"}}'`.
  `ROBOGLOT_OPENAI_REASONING_EFFORT` is OpenAI's and is not read here, because with
  `require_parameters` a parameter nobody asked for can leave an LLM with no provider at all.
* **`models` is refused.** It is OpenRouter's fallback list, and would let it answer with an LLM
  `run_start` does not name, priced as that LLM.

## What a turn costs

A turn costs what OpenRouter says it billed. Its usage accounting page, read 2026-10-06: "Full
usage details are now always included automatically in every response", including `usage.cost`,
and its FAQ says "the base currency is US dollars". That figure already knows which provider
served the call, at which tier and with what cache. Roboglot records it as the turn's `cost_usd`
and marks that `llm` record `billed: true`, and `summary.json` counts such calls in
`billed_calls`.

* **On a bring-your-own-key (BYOK) call** `usage.cost` is only OpenRouter's fee, and the provider
  bills your own key for the rest. OpenRouter reports that as
  `cost_details.upstream_inference_cost`, so the two are added. With no upstream figure, the call
  is costed at the rate instead, since the fee alone would leave out the whole of the LLM's
  charge.
* **A call that comes back with no `cost`** is costed at the rate too. That is the row's, or for
  an id Roboglot does not carry, the one the list gave it.
* **`--price` and `ROBOGLOT_PRICE`** beat the bill as they beat the catalogue.
* **A call that ends in an error** is costed the same way when OpenRouter reports what it billed
  or used.
* **A call with neither a bill nor a rate** makes the run's total unknown from then on, rather
  than a total that leaves it out: `cost_usd_total: null` on each later `llm` record, and a null
  `cost_usd` in `summary.json`.

The fee OpenRouter charges when you buy credits is outside every run. By its FAQ it is 5.5% with a
$0.80 minimum by card and 5% in crypto.

## What to know before you point a robot at it

- **Chat Completions only.** OpenRouter has a Responses API too, but everything above is
  chat-shaped. `ROBOGLOT_OPENAI_API` is not read. If OpenRouter relays OpenAI's refusal of
  function tools on Chat Completions for an LLM, the run ends and says to pick another LLM rather
  than moving.
- **Reasoning goes back as it came.** An LLM's `reasoning_details`, which carry Claude's signed
  thinking and Gemini's thought signatures, go back unmodified on the assistant turn that made the
  call, as OpenRouter asks.
- **Old camera frames.** OpenRouter's Opus 5.5 guide says requests through it "are not subject to"
  Anthropic's thinking-binding enforcement. So the Claude rows have them trimmed on every call,
  where `--llm anthropic` trims Opus 5.5 in steps of eight.
- **An error inside a `200` ends the turn.** OpenRouter can answer that with an `error` and no
  choices, and its errors page says to "Check the body for an `error` field even on a `200`".
  Roboglot gives its code and message, the provider it came from and the start of what that
  provider said. It does not read it as an LLM that declined to call a tool.
- **The LLM in the record is the one asked for.** Which provider served each turn is not
  recorded.

## Not the decision LLMs OpenRouter also serves

OpenRouter also serves decision LLMs such as Jev, which answer typed questions about a state
rather than pilot anything. `--llm openrouter` is its chat LLMs as the pilot, and nothing on this
page touches the stepper. That is `--decision-llm`
([decision-llms/README.md](decision-llms/README.md)), and reaching a decision LLM through
OpenRouter from there has never been tried here. [What is not
covered](decision-llms/README.md#what-is-not-covered-and-why) says why neither of OpenRouter's two
decision endpoints is a row.

## VERIFIED (read from OpenRouter's documentation on 2026-10-06, and measured the same day; the LLM list and the Claude guide read again on 2026-11-14)

| Thing | Value | What Roboglot does with it |
|---|---|---|
| LLM list | `GET /api/v1/models` answered with no key: 471 entries on 2026-11-14, 407 naming `tools`, 401 `tool_choice` and 19 `parallel_tool_calls`, against 465, 397, 390 and 13 when it was first read on 2026-10-06, every entry carrying `supported_parameters`, `pricing` and `architecture`. A request sending `anthropic-version` got a list in Anthropic's shape instead, with no `supported_parameters` in it | read once per process, keyless, before the first paid call, with Roboglot's own `User-Agent`; a list in which no entry names `supported_parameters` is refused as not OpenRouter's. A typo'd id was refused against the real list with its nearest real ids, and a listed one passed the check and stopped at the missing key |
| Attribution | "Site URL for rankings on openrouter.ai" and "Site title for rankings", for `HTTP-Referer` and `X-OpenRouter-Title`; `X-Title` "is still supported for backwards compatibility" | both sent on every request, naming Roboglot |
| A forced call on Claude | its Claude 5.5 migration guide on 2026-11-14: Opus 5.5 rejects a forced `tool_choice` "with the provider's 400", and so does Sonnet 5.5; on 2026-10-06 its Opus 5.5 guide said such a call "fails at routing with no compatible endpoint rather than reaching the provider" | the Claude rows are asked with `auto` |
| `require_parameters` | routes only to providers that support every parameter in the request | sent on every request, under `--extra-body` |
| Thinking binding | requests through OpenRouter "are not subject to this enforcement" | frames trimmed on every call |
| `reasoning_details` | "the entire sequence of consecutive reasoning blocks must match", and they "cannot" be rearranged or modified | replayed verbatim on the assistant turn that produced them |
| Usage and cost | usage is "always included automatically in every response"; "the base currency is US dollars" | `usage.cost` is the turn's `cost_usd`, `billed: true` |
| BYOK | the chat API's usage block names `is_byok`, and carries `cost_details.upstream_inference_cost` as the upstream charge, null when the call is not BYOK | added to the fee on a BYOK call, and only there |
| Errors | a `200` can carry an `error` and no `choices` | a ProviderError in OpenRouter's words |
| Variants | catalog variants, `:free` and `:batch` among them, are separate entries on the list; routing variants "are accepted on any model ID at request time" and "are not listed" | only `:free` is taken; the rest are refused on their spelling, listed or not |
| `~` aliases | "always resolve to the newest concrete model", and the list carries them | refused on their spelling |
| Free LLMs | 20 a minute, 50 a day below 10 credits bought and 1,000 a day after | stated here; a 429 is asked again up to four times, then ends the run |
| No key | a keyless POST answered `401` | none: a run with no key stops before it posts |

## UNVERIFIED, and what Roboglot does about each

| Name | The assumption | What Roboglot does |
|---|---|---|
| `DEFAULT_ON_CHAT` | that `openai/gpt-6-sol` takes function tools through OpenRouter's Chat Completions. Roboglot's catalogue starts the same LLM on OpenAI's Responses API under `--llm openai`, the mark it gives LLMs that will not take function tools on Chat Completions | nothing it can test; if OpenRouter relays such a refusal, the run ends on the first call and says to pick another LLM |
| `TOOLS_HONOURED` | that `require_parameters` leaves a provider that honours `tool_choice` for every row | an LLM with no such provider is refused by OpenRouter, in its words |
| `AUTO_CALLS_A_TOOL` | that an LLM asked with `auto` calls a tool | the loop asks once more, then ends the run |
| `REPLAY_ACCEPTED` | that each provider takes its `reasoning_details` back as sent | they are sent verbatim; nothing reads a refusal of them |
| `TRIMMED_HISTORY_ACCEPTED` | that the Claude rows take a history whose old frames were trimmed every call | rests on OpenRouter's statement; the native provider's binding controls are not available here |
| `COST_IS_THE_BILL` | that `usage.cost`, with the upstream figure on BYOK, is what your key is charged | recorded as billed; `--price` overrides it |
| `LIST_PRICE_MATCHES_BILL` | that a row's rate, or the list's, is near what a turn costs | used only for a turn that came back with no bill |
| `NO_MAX_TOKENS` | how OpenRouter treats a request that names no `max_tokens` against a small balance | nothing; a 402 ends the run in OpenRouter's words |
| `FREE_LIMITS` | that the limits above still hold | a 429 is asked again up to four times, by Roboglot alone since the SDK retries nothing of its own, then ends the run |
| `ROUTED_PROVIDER_VARIES` | which provider served a turn | not recorded |

## Status

It has never answered a real robot, and this page says so until somebody reports that it has. The
LLM list check ran against OpenRouter itself, keyless. Everything after it ran against a stand-in:
`tests/fake_openrouter.py` answers on 127.0.0.1, and `tests/test_openrouter_wire.py` drives a real
`roboglot run` through the real `openai` SDK at it, checking the headers, the body, the replay, the
cost of every turn and every refusal. None of that proves OpenRouter answers.

## How to help

Run it on your own key and report what came back: the transcript, the LLM id, and the charge
OpenRouter's activity page shows for the run beside the `cost_usd` Roboglot recorded. A bare
`--llm openrouter` first, because the default is the row that rests on the most. Then a Claude
row past eight exchanges with frames, a Gemini row, and an id Roboglot does not carry, `:free` or
otherwise.
