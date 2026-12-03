# Who makes what

Every company and project whose models Roboglot can use, which of the three roles each one fills,
and the key and the extra it needs. These are the other pages' lists turned around. A company
that fills two roles, as OpenAI does, is one row.

<!-- generated: vendor-roles, by scripts/models_docs.py from the three catalogues. Change a row there and run the script, not this table. -->

| Who | Pilot, `--llm` | Decision LLM, `--decision-llm` | Learned policy, its `type` | Key | Extra |
|---|---|---|---|---|---|
| Anthropic | `anthropic` |   |   | `ANTHROPIC_API_KEY` | `roboglot[anthropic]` |
| OpenAI | `openai` | `openai` |   | `OPENAI_API_KEY` | `roboglot[openai]` |
| Google | `gemini` |   |   | `GEMINI_API_KEY`, or `GOOGLE_API_KEY` | `roboglot[gemini]` |
| xAI | `grok` |   |   | `XAI_API_KEY` | `roboglot[grok]` |
| Mistral AI | `mistral` |   |   | `MISTRAL_API_KEY` | `roboglot[mistral]` |
| DeepSeek | `deepseek` |   |   | `DEEPSEEK_API_KEY` | `roboglot[deepseek]` |
| Cohere | `cohere` |   |   | `COHERE_API_KEY`, or `CO_API_KEY` | `roboglot[cohere]` |
| Alibaba Cloud | `qwen` |   |   | `DASHSCOPE_API_KEY` | `roboglot[qwen]` |
| Moonshot AI | `kimi` |   |   | `MOONSHOT_API_KEY` | `roboglot[kimi]` |
| Z.ai | `glm` |   |   | `ZAI_API_KEY` | `roboglot[glm]` |
| Meta | `meta` |   |   | `META_API_KEY`, or `MODEL_API_KEY` | `roboglot[meta]` |
| OpenRouter | `openrouter` |   |   | `OPENROUTER_API_KEY` | `roboglot[openrouter]` |
| any server that speaks OpenAI's API | `local` |   |   | none needed | `roboglot[openai]` |
| Ollama | `ollama` |   |   | none needed | `roboglot[openai]` |
| vLLM | `vllm` |   |   | none needed | `roboglot[openai]` |
| llama.cpp | `llamacpp` |   |   | none needed | `roboglot[openai]` |
| LM Studio | `lmstudio` |   |   | none needed | `roboglot[openai]` |
| TypeSafe |   | `jev` |   | `TYPESAFE_API_KEY` | `roboglot[decision]` |
| Kev (jaredpalmer/kev) |   | `kev` |   | none needed | `roboglot[decision]` |
| OpenJev (razorback16/openjev) |   | `openjev` |   | none needed | `roboglot[decision]` |
| OpenDecision |   | `opendecision` |   | none needed | `roboglot[decision]` |
| any server that speaks System One |   | `local` |   | none needed | `roboglot[decision]` |
| Laya |   | `laya` |   | none needed | `roboglot[laya]` |
| Tony Z. Zhao (ALOHA) |   |   | `act` | none needed | `roboglot[lerobot-vla]` |
| Hugging Face |   |   | `smolvla` | none needed | `roboglot[lerobot-vla]` |
| Physical Intelligence |   |   | `pi05`, `pi0` | a Hub token granted the gated tokenizer it names | `roboglot[lerobot-vla]` |
| Jinliang Zheng et al. (2toINF) |   |   | `xvla` | none needed | `roboglot[lerobot-vla]` |
| NVIDIA |   |   | `groot` | a Hub token granted the gated tokenizer it names | `roboglot[lerobot-vla]` |

<!-- end generated: vendor-roles -->

## Notes

Only where something is worth knowing before you sign up or install.

### Anthropic

`ANTHROPIC_API_KEY`, or `ANTHROPIC_AUTH_TOKEN` where you were given a token and no key. A request
carries only one of them, so with both set a run is refused: unset one, or give the key with
`--api-key`. With neither, Anthropic's SDK looks for a profile of its own, such as the one
`ant auth login` makes. The extra installs version 2 of that SDK.

### Google

* `GEMINI_API_KEY`, and Roboglot reads `GOOGLE_API_KEY` when that is empty. The key is asked of
  the Gemini API and never of Vertex, whatever Google's own variables say, on `v1beta`, the
  version of it that serves the previews in the catalogue.
* The extra installs version 3 of Google's SDK. A call the API has said nothing to for ten
  minutes has failed, as with the other vendors.
* The catalogue carries Gemini Robotics-ER 2 as a pilot row,
  `gemini:gemini-robotics-er-2-preview`. It is Google's embodied-reasoning LLM and a planner
  rather than a VLA.
* pi0 and pi05 use Google's PaliGemma tokenizer, `google/paligemma-3b-pt-224`, which is gated on
  the Hub. Accept its licence there, and give the machine that serves them a Hub token that has
  been granted it.

### OpenAI

One key, `OPENAI_API_KEY`, and one SDK fill two roles: the pilot, `--llm openai`, and a decision
LLM, `--decision-llm openai`, which is OpenAI's Decisions API and the only decision LLM Roboglot
may show the camera, with `--decision-frames`.

### Hugging Face

Hugging Face does not fill one role so much as carry the third. Every policy Roboglot serves is
fetched from the Hub at a revision you name, through LeRobot, Hugging Face's robotics library.
SmolVLA is Hugging Face's own.

A Hugging Face Inference Endpoint can run Roboglot's policy server on a GPU Hugging Face rents by
the hour, through `roboglot policy endpoint`, which has met only the test suite's stand-ins. A
Hub token, from `hf auth login` or `HF_TOKEN`, is what reaches a gated repository and what starts
and reaches an endpoint ([vlas.md](vlas.md)).

### NVIDIA

GR00T N1.7 is served as LeRobot's `groot` type. Its backbone's tokenizer,
`nvidia/Cosmos-Reason2-2B`, is gated on the Hub, and its weights are under the NVIDIA Open Model
License. An NVIDIA Jetson is something else: a board Roboglot reaches with `--host` for its LLM
server, camera and detector ([guides/jetson.md](../guides/jetson.md)).

### Physical Intelligence

pi0 and pi05 are served as LeRobot's ports of them. Two are not: pi0-FAST, because its policy
runs the FAST tokenizer's own code from the Hub, and the Pi API, a hosted beta behind a waitlist
since 2026-10-13, which has no public protocol to speak ([vlas.md](vlas.md#not-served-and-why)).

### TypeSafe

Jev, `--decision-llm jev`, is the decision LLM the System One wire format is named after, hosted
by TypeSafe, with `TYPESAFE_API_KEY` and `roboglot[decision]`.

### OpenRouter

One key, `OPENROUTER_API_KEY`, for other vendors' LLMs as the pilot, and a turn is costed at
what OpenRouter billed. **No OpenRouter LLM has answered a real Roboglot request.** Its guide
is [guides/openrouter.md](../guides/openrouter.md).

### Black Forest Labs

FLUX 3 Action has an official SO-101 checkpoint, and Roboglot does not serve it yet:

* it is a LeRobot type since 0.7.0 that Roboglot has not read,
* it wants a large NVIDIA GPU,
* its licence grants non-commercial use, with commercial use a question for its makers
  ([guides/policies.md](../guides/policies.md#flux-3-action)).

### Local servers and your own decision LLMs

* Ollama, vLLM, llama.cpp, LM Studio and any other server that speaks OpenAI's API serve the
  pilot on your own machine with no key ([guides/local-llms.md](../guides/local-llms.md)).
* Kev, OpenJev and OpenDecision are decision LLMs you run yourself, `local` is any other server
  that speaks System One, and Laya runs inside Roboglot's own process
  ([guides/decision-llms/README.md](../guides/decision-llms/README.md)).
