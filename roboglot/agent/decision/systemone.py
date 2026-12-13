"""Every decision LLM that speaks `POST /v1/systemone`, over one client.

TypeSafe published the format and the client; Kev, OpenJev, OpenDecision and the rest
implement it and document the same sentence -- point the SDK at our base URL. So this is one
class with a row of data in front of it rather than a module per vendor, and a server Roboglot
has never heard of is `--decision-llm local --decision-url` and no code at all.

`typesafe_sdk` is the transport for all of them because it is the protocol's reference client:
it owns the retry policy, the typed errors and the `int | None` usage the billing already
reads tolerantly. The extra that installs it is named `decision` rather than for the vendor
for exactly that reason.

Imported only when a run has named one of these. Nothing at module scope touches the SDK.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roboglot.agent.decision.base import NO_KEY as NO_KEY
from roboglot.agent.decision.base import (
    TIMEOUT_S,
    DecisionError,
    DecisionNotInstalled,
    clean_key,
    client_timeout,
    host_reached,
    refuses_your_key,
    vendor_host,
)

if TYPE_CHECKING:
    from roboglot.agent.decision.catalogue import DecisionSpec

# `NO_KEY` lives in `base.py` now, because `decisions_api.py` sends it too, and is re-exported
# here so that everything which knew it as this module's still finds it. A row with a `key_env`
# sends nothing instead and lets the SDK read the variable itself; every other row, and a keyed
# one reached at an address somebody typed, sends the word, or the key of your own that
# `--decision-key` or `ROBOGLOT_DECISION_KEY` gives in its place.

MAX_RETRIES = 1

PATH = "/v1/systemone"
"""Where the SDK posts every question, on the end of its base URL: `SYSTEM_ONE_PATH`, which its
transport adds to the address it kept at every request (typesafe-sdk 0.7.0 to 0.7.6,
`typesafe_sdk/_core/transport.py`, read 2026-12-13)."""


class KeptElsewhere(LookupError):
    """The SDK's client keeps its address, or the HTTP client it sends through, somewhere
    `host_it_reaches` does not look, so where it would send a key cannot be read back. The release
    is at fault rather than the address, and the sentence says so."""


def host_it_reaches(client: Any) -> str | None:
    """The host the SDK's client sends every request to, read the way it sends one: the base URL
    it kept for itself, with `PATH` on the end, built into a request by the HTTP client it built,
    which is what its transport does at every request, so a host httpx2 reads differently from the
    string it was handed is read here as httpx2 reads it (`base.host_reached`).

    None where the address is at fault: its HTTP client refuses it as one it cannot read, with its
    own `InvalidURL`, as it would on the first turn, or reads no host in it. `KeptElsewhere` where
    the release is: the client keeps either somewhere else, as no release from 0.7.0 to 0.7.6 does,
    or its HTTP client fails to build the request for any other reason. Nothing is sent: building a
    request is not sending it."""
    try:
        build = client._http_client.build_request
        kept = client._config.base_url
    except AttributeError:
        raise KeptElsewhere from None
    try:
        request = build("POST", f"{kept}{PATH}")
    except Exception as e:
        if any(kind.__name__ == "InvalidURL" for kind in type(e).__mro__):
            return None
        raise KeptElsewhere from e
    return host_reached(request.url)


class SystemOneLLM:
    """One System One server, reached where its row says.

    Built while the CLI is still parsing rather than on the first turn: constructing a client
    can fail -- a missing extra, an SDK that renamed its own constructor -- and that is a
    sentence before the robot connects, not a phantom cost on a turn that never left the
    machine.
    """

    def __init__(
        self,
        spec: DecisionSpec,
        *,
        llm_id: str | None = None,
        url: str | None = None,
        key: str | None = None,
    ):
        # Before the SDK is asked for anything, so the refusal is the same sentence on a machine
        # without it. The vendor's hosted API is sent the vendor's key and nothing of yours.
        own_key = clean_key(key, "--decision-key")
        hosted = bool(spec.key_env and not url)
        if own_key is not None and hosted:
            raise DecisionError(
                f"--decision-key goes to a decision server of your own, and --decision-llm "
                f"{spec.name} with no --decision-url is its vendor's hosted API, which is sent "
                f"{spec.key_env} alone"
            )
        if own_key is not None and url and (why := refuses_your_key(url)) is not None:
            # OpenAI's hosts and TypeSafe's are sent no key of yours by any row, this one
            # included, which sends them the word as it always has, and a host written beyond
            # ASCII, or a host name with a percent sign, may be read as one of them on the way;
            # nor is an address no host can be read in, where no check can say where it would go
            raise DecisionError(f"--decision-key goes to a decision server of your own, and {why}")
        try:
            sdk = importlib.import_module("typesafe_sdk")
        except ImportError as e:  # pragma: no cover - exercised by tests/test_extras_absent
            raise DecisionNotInstalled(spec.name, spec.extra or "decision") from e
        self.name = spec.name
        self.llm_id = llm_id or ""
        self.url = url
        # A row with its own key env hands the SDK nothing and lets it read that variable, with
        # its own validation; a row without one is a server that wants no key, and gets a word
        # rather than the hosted key that may be sitting in the environment beside it.
        #
        # The second half of that condition is the interesting one. A keyed row reached at an
        # address somebody typed is no longer the hosted service: `--decision-llm jev
        # --decision-url http://localhost:8009` means "Jev's LLM id, at my address", and
        # sending a company's API key to whatever is listening on that port is precisely what
        # `SECURITY.md` lists as a thing that must not happen. An explicit address makes it a
        # server you run, and a server you run gets the word.
        #
        # Or, where it wants a key of its own, that key in the word's place: `key`, which
        # `factory.resolve_decision_key` read from `--decision-key` or `ROBOGLOT_DECISION_KEY`
        # for a server of your own and for nothing else. The SDK sends it as the bearer, the one
        # place the word went, and with none the word goes as it always has.
        #
        # `factory.sends_key` states this same rule for the two questions asked before any
        # client exists, whether the key is wanted and what a turn costs, and
        # `tests/test_decision_llms.py` holds the two to each other.
        api_key = None if hosted else (own_key or NO_KEY)
        self._client: Any = sdk.AsyncTypeSafeClient(
            **({"api_key": api_key} if api_key is not None else {}),
            **({"base_url": url} if url else {}),
            **({"model": self.llm_id} if self.llm_id else {}),
            # Two different numbers, and the difference is the whole reason this is spelled out.
            #
            # `timeout` is a clock: the SDK hands it to httpx2 for each operation of a request,
            # the connect and each read and write, and its default is ten seconds ("Default
            # timeout in seconds for each HTTP operation", typesafe-sdk 0.7.2, read 2026-10-10).
            # Leaving it there left a turn able to wait ten, which is a promise the docs made and
            # the code did not keep. It sits above the stepper's second rather than on it
            # (`base.client_timeout`). Set to that same second, it came due with the stepper's
            # bound, so a slow server's turn could be recorded either way, as Roboglot's `no answer
            # within 1.0 s` or as the SDK's own `TypeSafeAPITimeoutError`, whichever the event
            # loop reached first, as the openai row's two equal clocks were seen to do against a
            # stand-in. Above it, the stepper's bound ends every turn that runs out, one way, and
            # this is a backstop for whoever calls `decide` with nothing around it.
            #
            # `RetryPolicy.timeout` is no clock at all. It is the budget a retry has to fit
            # inside, read when an attempt fails and before the next one starts ("Stops before a
            # retry whose delay would reach or exceed the budget", the same release), so it can
            # fire on nothing, and at the stepper's second it keeps the SDK from sleeping
            # towards a retry the turn would not live to send.
            timeout=client_timeout(TIMEOUT_S),
            retry=sdk.RetryPolicy(max_retries=MAX_RETRIES, backoff_max=0.2, timeout=TIMEOUT_S),
        )
        if own_key is not None:
            # Read back from the client, as its HTTP client will read it, before anything is
            # sent: the checks above read the address as written, and the host a request reaches
            # is the one httpx2 makes of it. A key of yours goes to neither OpenAI's hosts nor
            # TypeSafe's, and to no host this cannot read, which is the address's fault where the
            # HTTP client cannot read one in it and the release's where it is kept elsewhere.
            version = getattr(sdk, "__version__", "?")
            try:
                reached = host_it_reaches(self._client)
            except KeptElsewhere:
                raise DecisionError(
                    f"--decision-llm {spec.name} cannot read back where typesafe-sdk {version} "
                    "would send a key of your own, so it is not built: run it without the key, "
                    'or install a release Roboglot reads (uv pip install -U "roboglot[decision]")'
                ) from None
            if reached is None:
                raise DecisionError(
                    f"--decision-llm {spec.name} cannot read back where a key of your own would "
                    "go, because the address given is not one its HTTP client can read, so it is "
                    "not built: give the address as https://host or http://host:port, or run it "
                    "without the key"
                )
            if (whose := vendor_host(reached)) is not None:
                raise DecisionError(
                    f"--decision-llm {spec.name} would send a key of your own to {reached}, "
                    f"{whose}, with typesafe-sdk {version}, so it is not built"
                )

    async def decide(
        self, state: Mapping[str, str], questions: Mapping[str, Mapping[str, Any]]
    ) -> Any:
        """One fan-out. The questions go as plain dicts, which the SDK takes beside its own
        `Choice` and `Noul`, so the same four reach every backend unrebuilt."""
        return await self._client.system_one(dict(state), dict(questions))
