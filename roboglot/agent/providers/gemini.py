"""Gemini as the robot's brain, via `google-genai` (optional extra).

Function calling with `mode="ANY"` so a turn always yields a call; images ride as inline
PNG parts; tool results go back as `function_response` parts. Gemini's schema dialect
rejects a few JSON-Schema keywords, so `render_tools` strips them. Thought summaries are
asked for (`thinking_config.include_thoughts`) so the log can show them; an LLM that
rejects the field gets one retry without it, and `ROBOGLOT_GEMINI_THOUGHTS=0` never asks.

The key is read from `GEMINI_API_KEY`, then `GOOGLE_API_KEY` (`KEY_FALLBACKS`). The library reads
both too, the other way round, and is never left to.

Written against `google-genai` 3.x, whose client is handed everything the environment could
otherwise decide for it: the key, the address, the API's version and that this is the Gemini API
and not Vertex. It follows no redirect, and a call ends after `CALL_TIMEOUT_S` with no answer.
"""

from __future__ import annotations

import base64
import os
from typing import Any

from roboglot.agent.providers.base import (
    CALL_TIMEOUT_S,
    TIMED_OUT_ERRORS,
    Exchange,
    ProviderError,
    ProviderMissingKey,
    ProviderNotInstalled,
    ProviderTurn,
    ToolCall,
    Usage,
    picture_parts,
    tool_arguments,
)
from roboglot.agent.providers.catalogue import KEY_FALLBACKS, default_llm_for
from roboglot.agent.providers.openai import refused_redirect

API_ADDRESS = "https://generativelanguage.googleapis.com"
"""The Gemini API's own address, where the library sends when nothing names another."""

ADDRESS_ENV = "GOOGLE_GEMINI_BASE_URL"
"""The library's own variable for another address."""

API_VERSION = "v1beta"
"""The version every request names. google-genai 3.0 moved its default to `v1`, where by its own
changelog some preview LLMs are not served, and the catalogue lists previews."""

UNSUPPORTED_SCHEMA_KEYS = {
    "additionalProperties",
    "title",
    "default",
    "$schema",
    "$id",
    # pydantic writes `gt=0` as exclusiveMinimum; google-genai >= 2 validates the schema and
    # refuses the keyword outright. The executor still enforces the bound on the way in.
    "exclusiveMinimum",
    "exclusiveMaximum",
}


def clean_schema(schema: Any) -> Any:
    """Drop keywords Gemini's function-declaration schema does not accept."""
    if isinstance(schema, dict):
        return {k: clean_schema(v) for k, v in schema.items() if k not in UNSUPPORTED_SCHEMA_KEYS}
    if isinstance(schema, list):
        return [clean_schema(v) for v in schema]
    return schema


def render_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One `Tool` with all function declarations, as plain dicts (the SDK accepts dicts)."""
    return [
        {
            "function_declarations": [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": clean_schema(t["input_schema"]),
                }
                for t in tools
            ]
        }
    ]


def render_contents(history: list[Exchange]) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []
    for ex in history:
        obs = ex.observation
        parts: list[dict[str, Any]] = []
        if obs.tool_call_id and ex is not history[0]:
            prev = _previous_decision(history, ex)
            if prev is not None:
                parts.append(
                    {
                        "function_response": {
                            "name": prev.tool_call.name,
                            "response": {"result": obs.text},
                        }
                    }
                )
            else:
                parts.append({"text": obs.text})
        else:
            parts.append({"text": obs.text})
        parts.extend(
            picture_parts(
                obs,
                lambda png: {"inline_data": {"mime_type": "image/png", "data": png}},
                lambda text: {"text": text},
            )
        )
        contents.append({"role": "user", "parts": parts})
        if ex.decision is not None:
            tc = ex.decision.tool_call
            llm_parts: list[dict[str, Any]] = []
            if ex.decision.text:
                llm_parts.append({"text": ex.decision.text})
            call: dict[str, Any] = {"function_call": {"name": tc.name, "args": tc.arguments}}
            if tc.signature:
                call["thought_signature"] = base64.b64decode(tc.signature)
            llm_parts.append(call)
            contents.append({"role": "model", "parts": llm_parts})
    return contents


def _previous_decision(history: list[Exchange], current: Exchange) -> Any:
    idx = history.index(current)
    for ex in reversed(history[:idx]):
        if ex.decision is not None:
            return ex.decision
    return None


def parse_response(response: Any) -> ProviderTurn:
    tool_calls: list[ToolCall] = []
    texts: list[str] = []
    thoughts: list[str] = []
    candidates = getattr(response, "candidates", None) or []
    parts = (
        getattr(getattr(candidates[0], "content", None), "parts", None) or [] if candidates else []
    )
    for i, part in enumerate(parts):
        fc = getattr(part, "function_call", None)
        if fc is not None and getattr(fc, "name", None):
            # Gemini 3 signs the call; the signature rides on the part, not on the call, and
            # the next request is refused unless it comes back on the same function_call
            sig = getattr(part, "thought_signature", None)
            tool_calls.append(
                ToolCall(
                    id=f"gemini-{i}",
                    name=str(fc.name),
                    arguments=tool_arguments(getattr(fc, "args", None)),
                    signature=base64.b64encode(sig).decode() if sig else "",
                )
            )
        elif getattr(part, "text", None):
            # a thought part is the LLM's reasoning, not its answer: kept out of `text`, or
            # it would be shown as the reply and replayed to the LLM as something it said
            if getattr(part, "thought", False) is True:
                thoughts.append(str(part.text).strip())
            else:
                texts.append(part.text)
    meta = getattr(response, "usage_metadata", None)
    # Google reports thoughts BESIDE the answer rather than inside it: its own reference
    # defines `total_token_count` as "prompt + thoughts + response candidates", three addends,
    # so `candidates_token_count` cannot already contain the thinking without that total
    # double-counting. Roboglot's `output_tokens` is everything generated and billed at the
    # output rate, so the two are added up here. Every other vendor reports one inclusive
    # number and needs no such line, which is why this was the easy one to get wrong: before
    # this, a thinking Gemini run under-reported its output by however much it thought.
    thought_tokens = int(getattr(meta, "thoughts_token_count", 0) or 0)
    finish = getattr(candidates[0], "finish_reason", None) if candidates else None
    return ProviderTurn(
        tool_calls=tool_calls,
        text="\n".join(texts) or None,
        usage=Usage(
            # `prompt_token_count` is documented as "the total effective prompt size",
            # cached content included, so it passes through whole and the cached part is
            # named beside it. Google charges nothing to create a cache (it bills storage by
            # the hour instead, which is not a per-token rate and is not costed here).
            input_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(meta, "candidates_token_count", 0) or 0) + thought_tokens,
            reasoning_tokens=thought_tokens,
            cache_read_tokens=int(getattr(meta, "cached_content_token_count", 0) or 0),
        ),
        stop_reason=str(finish) if finish is not None else None,
        # google-genai's FinishReason is a str enum, so its value is read rather than its str()
        cut_off=getattr(finish, "value", finish) == "MAX_TOKENS",
        raw=None,
        thinking="\n\n".join(t for t in thoughts if t) or None,
    )


def _rejects_thoughts(e: Exception) -> bool:
    """The API's INVALID_ARGUMENT for an LLM without thinking names the config it refused.

    Both halves are needed. `APIError` carries `.code`/`.status` and stringifies as
    `400 INVALID_ARGUMENT. {details}`; without that check, a 429 or a 503 whose text merely
    mentions thinking would trigger a second (billed) request that fails the same way, and
    would turn thought summaries off for the rest of the run.
    """
    text = str(e).lower()
    invalid_argument = (
        getattr(e, "code", None) == 400
        or getattr(e, "status", None) == "INVALID_ARGUMENT"
        or "invalid_argument" in text
    )
    return invalid_argument and "thinking" in text


class GeminiProvider:
    name = "gemini"
    supports_vision = True

    def __init__(
        self,
        llm_id: str | None = None,
        *,
        client: Any = None,
        api_key: str | None = None,
        base_url: str | None = None,
        include_thoughts: bool | None = None,
        vision: bool | None = None,
    ) -> None:
        # No LLM means whatever the catalogue lists first for this vendor.
        self.llm_id = llm_id or default_llm_for(self.name) or ""
        # `--no-vision` has to reach every vendor, not most of them: the catalogue promises
        # the flag overrides it in both directions, and a reader who declined the frames must
        # not be billed for them anyway. The catalogue's own per-LLM flag is not consulted
        # here, because every LLM this vendor lists takes an image.
        if vision is not None:
            self.supports_vision = vision
        self.calls = 0
        if include_thoughts is None:
            include_thoughts = os.environ.get(
                "ROBOGLOT_GEMINI_THOUGHTS", "1"
            ).strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
            )
        self.include_thoughts = include_thoughts
        typed = (base_url or "").strip()
        self.address_typed = bool(typed)
        self.address = typed or (os.environ.get(ADDRESS_ENV) or "").strip() or API_ADDRESS
        if client is None:
            key = (
                api_key
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get(KEY_FALLBACKS["gemini"])
            )
            if not key:
                raise ProviderMissingKey("gemini", "GEMINI_API_KEY")
            try:
                import httpx2  # google-genai 3's own HTTP library, and its dependency
                from google import genai
            except ImportError as e:
                raise ProviderNotInstalled("gemini", "gemini") from e
            # An HTTP client of Roboglot's own, because the library's follows a redirect to any
            # host with the key still on it, and the whole body, frames included, on a 307 or a
            # 308. Handed over as a client, it also keeps the call off aiohttp, which the library
            # prefers wherever something else installed it, and which is told nothing of this.
            # The options go as a dict, which the library makes its `HttpOptions` of, and its own
            # `HttpOptionsDict` leaves out `httpx_async_client`, a field `HttpOptions` has: hence
            # the one ignore, which a type checker with the library installed needs.
            client = genai.Client(
                api_key=key,
                vertexai=False,
                http_options={  # type: ignore[arg-type]
                    "base_url": self.address,
                    "api_version": API_VERSION,
                    "timeout": round(CALL_TIMEOUT_S * 1000),
                    "httpx_async_client": httpx2.AsyncClient(follow_redirects=False),
                },
            )
        self.client = client

    def _config(self, system: str, tools: list[dict[str, Any]]) -> dict[str, Any]:
        config: dict[str, Any] = {
            "system_instruction": system,
            "tools": render_tools(tools),
            "tool_config": {"function_calling_config": {"mode": "ANY"}},
        }
        if self.include_thoughts:
            config["thinking_config"] = {"include_thoughts": True}
        return config

    async def _generate(
        self, system: str, history: list[Exchange], tools: list[dict[str, Any]]
    ) -> Any:
        return await self.client.aio.models.generate_content(
            model=self.llm_id,
            contents=render_contents(history),
            config=self._config(system, tools),
        )

    async def step(
        self, system: str, history: list[Exchange], tools: list[dict[str, Any]]
    ) -> ProviderTurn:
        self.calls += 1
        # parse_response is inside the classifying try on purpose: a response with no
        # candidates, or a usage field that is not a number, would otherwise escape the
        # provider as a raw traceback — the CLI only catches TransportError and ProviderError.
        try:
            try:
                response = await self._generate(system, history, tools)
            except Exception as e:
                if not (self.include_thoughts and _rejects_thoughts(e)):
                    raise
                # an LLM without thinking (gemini-1.5, gemini-2.0-flash): one retry without
                # the field, and no later turn asks again. The run loses the thoughts, not
                # itself.
                self.include_thoughts = False
                response = await self._generate(system, history, tools)
            return parse_response(response)
        except ProviderError:
            raise
        except Exception as e:
            variable = None if self.address_typed else ADDRESS_ENV
            if redirected := refused_redirect(self.name, self.address, e, variable=variable):
                raise redirected from e
            if TIMED_OUT_ERRORS & {cls.__name__ for cls in type(e).__mro__}:
                # httpx2 raises it with no words at all
                raise ProviderError(f"gemini: no answer within {CALL_TIMEOUT_S:g} s") from e
            raise ProviderError(f"gemini: {type(e).__name__}: {e}") from e
