"""The served model's known limitations, listed by ``/model-info`` (PLAN.md R7).

The text mirrors spec §15; a unit test fails if the titles drift apart. The
file ships as package data so the container has it.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_PATH = Path(__file__).with_name("known_limitations.json")


class KnownLimitation(BaseModel):
    """One limitation: a stable code, the spec's title, and a one-line summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)


class _KnownLimitationsFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_version: str
    source: str
    limitations: tuple[KnownLimitation, ...]


def load_known_limitations(path: Path = DEFAULT_PATH) -> tuple[KnownLimitation, ...]:
    """Load and validate the limitations file.

    Args:
        path: The JSON file.

    Returns:
        The limitations, in spec order.

    Raises:
        pydantic.ValidationError: the file is malformed.
        OSError: the file cannot be read.
    """
    return _KnownLimitationsFile.model_validate_json(path.read_bytes()).limitations


@lru_cache(maxsize=1)
def get_known_limitations() -> tuple[KnownLimitation, ...]:
    """Return the packaged limitations, loaded once per process.

    Raises:
        pydantic.ValidationError: the packaged file is malformed.
    """
    return load_known_limitations()
