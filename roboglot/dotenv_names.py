"""The variables Roboglot's own `.env` loading put in the environment, as opposed to the shell that
started it.

`roboglot`'s root command loads the `.env` beside where it runs, then the one a walk up from
Roboglot's installed directory finds (`cli._main`), and neither overrides a variable the shell
already set. So a variable those files set is one nobody exported, and one that came with the
directory: a project cloned from somebody else brings its `.env` along. Most settings may come
from there. The few that decide where a credential goes, or which server drives an arm, are read
by code that asks here whether the value in effect is the shell's or a file's: `endpoint.reach`
reads an endpoint's record only from a registry the shell or `--registry-dir` names.

Kept as each name with the value the file gave it, so a value the shell, or a test, sets
afterwards is the shell's again, and replaced on every load, so one command's files never speak
for the next in the same process. Kept with it is which file gave each name, so a refusal can say
which file to open (`file_of`). It imports the standard library alone, so the arm's adapter can
ask it without importing the CLI."""

from __future__ import annotations

import os
from collections.abc import Collection, Mapping

_LOADED: dict[str, str] = {}
_FILES: dict[str, str] = {}

UNKNOWN_FILE = "a .env file"
"""What `file_of` says where the file that gave a name is not known: the words the lines on
stderr already use when the file cannot be read back (`cli._dotenv_file`)."""


def remember(before: Collection[str], files: Mapping[str, str] | None = None) -> None:
    """Note what the `.env` files just loaded put in the environment: every variable set now that
    was not among `before`, the names it held before they were loaded, with its value, and the
    path of the file that gave it, where `files` says."""
    _LOADED.clear()
    _LOADED.update({name: value for name, value in os.environ.items() if name not in before})
    _FILES.clear()
    _FILES.update({name: path for name, path in (files or {}).items() if name in _LOADED})


def file_of(name: str) -> str:
    """The path of the `.env` file that gave `name` its value, or `UNKNOWN_FILE` where it was not
    noted."""
    return _FILES.get(name, UNKNOWN_FILE)


def loaded() -> dict[str, str]:
    """Every variable that still has the value a `.env` file gave it, with that value."""
    return {name: value for name, value in _LOADED.items() if os.environ.get(name) == value}


def shell_environment() -> dict[str, str]:
    """The environment as the shell gave it: every variable but those still holding what a
    `.env` file gave them. What a process started from here inherits, when it loads the `.env`
    itself and must still tell a file's values from the shell's (`roboglot ui`'s runs)."""
    return {name: value for name, value in os.environ.items() if not from_dotenv(name)}


def from_dotenv(name: str) -> bool:
    """Whether the value `name` has in the environment now is the one a `.env` file gave it."""
    value = os.environ.get(name)
    return value is not None and _LOADED.get(name) == value


HUB_ADDRESS_ENV = "HF_ENDPOINT"
"""Where huggingface_hub sends every request it makes, with the account's token from wherever it
finds one: read once, when it is imported, and an empty one taken as the address itself."""
HUB_STAGING_ENV = "HUGGINGFACE_CO_STAGING"
"""huggingface_hub's switch to Hugging Face's staging Hub (`STAGING_HUB`), over `HF_ENDPOINT`
even, where it is one of `HUB_STAGING_ON`."""
HUB_STAGING_ON = frozenset({"1", "ON", "YES", "TRUE"})
"""The values huggingface_hub takes as on, in any case (`constants._is_true`); any other is off."""
STAGING_HUB = "hub-ci.huggingface.co"


def hub_refusal(chooses: str) -> str | None:
    """Why the Hub is not asked, where what decides which Hub huggingface_hub asks is a setting a
    project's `.env` gave, else None: `HF_ENDPOINT`, or `HUGGINGFACE_CO_STAGING` turned on. A
    project cloned from somebody else brings its `.env`, and either line would choose the host the
    files come from, and `chooses` with it, what those files decide. In the words of the
    registry's refusal (`roboglot.registry.DOTENV_REGISTRY_REFUSAL`)."""
    if from_dotenv(HUB_ADDRESS_ENV):
        return (
            f"{HUB_ADDRESS_ENV} comes from {file_of(HUB_ADDRESS_ENV)}, and the Hub's address is "
            "taken only from this shell, since a project's .env could otherwise choose which host "
            f"huggingface_hub sends your Hugging Face token to, and {chooses}: export it in the "
            "shell"
        )
    staging = os.environ.get(HUB_STAGING_ENV, "")
    if staging.upper() in HUB_STAGING_ON and from_dotenv(HUB_STAGING_ENV):
        return (
            f"{HUB_STAGING_ENV} comes from {file_of(HUB_STAGING_ENV)} and is {staging}, and "
            "Hugging Face's staging Hub is taken only from this shell, since a project's .env "
            f"could otherwise send every request huggingface_hub makes to {STAGING_HUB}, which "
            f"can hold other files under the same name and tag, and so choose {chooses}: export "
            "it in the shell"
        )
    return None


__all__ = [
    "HUB_ADDRESS_ENV",
    "HUB_STAGING_ENV",
    "HUB_STAGING_ON",
    "STAGING_HUB",
    "UNKNOWN_FILE",
    "file_of",
    "from_dotenv",
    "hub_refusal",
    "loaded",
    "remember",
    "shell_environment",
]
