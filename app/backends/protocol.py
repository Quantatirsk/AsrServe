"""The single inference boundary. Sample offsets are absolute, end-exclusive."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

RATE = 16_000
MAX_SAMPLES = 30 * RATE
MODEL = "cohere-transcribe-2.0"
LANGUAGES = frozenset("ar de el en es fr it ja ko nl pl pt vi zh".split())


class BackendError(Exception):
    """A backend failed, returned invalid data or truncated a decode."""


class BusyError(Exception):
    """A bounded work queue is full."""


def parse_language(value: str | None) -> str | None:
    if value in (None, "auto"):
        return None
    if not isinstance(value, str) or value not in LANGUAGES:
        raise ValueError(
            "Unsupported language. Use auto or one of: " + ", ".join(sorted(LANGUAGES))
        )
    return value


@dataclass(frozen=True)
class Clip:
    id: int
    start_sample: int
    end_sample: int
    pcm: np.ndarray = field(repr=False, compare=False)
    language: str | None = None

    def __post_init__(self):
        if (
            self.start_sample < 0
            or self.pcm.dtype != np.float32
            or self.pcm.ndim != 1
            or not 0 < self.end_sample - self.start_sample == len(self.pcm) <= MAX_SAMPLES
            or self.language != parse_language(self.language)
        ):
            raise ValueError("Invalid 16 kHz mono clip")


@dataclass(frozen=True)
class Hypothesis:
    id: int
    text: str
    finish_reason: Literal["eos", "length", "unknown"] = "unknown"


class Backend(Protocol):
    async def start(self) -> None: ...
    async def healthy(self) -> bool: ...
    async def decode_batch(self, clips: list[Clip]) -> list[Hypothesis]: ...
    async def close(self) -> None: ...
