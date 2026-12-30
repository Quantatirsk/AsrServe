"""Diarization port and value types (no PyTorch or transport imports)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class DiarizerError(Exception):
    """Raised when offline speaker diarization fails."""


@dataclass(frozen=True)
class SpeakerSpan:
    """Speaker activity span on the 16 kHz mono sample timeline."""

    start_sample: int
    end_sample: int
    speaker: str
    confidence: float = 1.0


class DiarizerStream(Protocol):
    """Per-connection realtime speaker tracking interface.

    Streaming diarization is best-effort: implementations should isolate
    transport/inference errors and degrade to unknown labels instead of
    aborting live transcription.
    """

    async def feed(self, pcm: np.ndarray) -> None: ...

    async def track(self, segment_id: int, start_sample: int, end_sample: int) -> None: ...

    def drain_ready(self) -> list[tuple[int, str | None]]: ...

    async def finish(self) -> list[tuple[int, str | None]]: ...

    async def close(self) -> None: ...


class Diarizer(Protocol):
    """Offline and realtime speaker diarization port."""

    async def start(self) -> None: ...

    async def healthy(self) -> bool: ...

    async def diarize(self, pcm: np.ndarray) -> list[SpeakerSpan]: ...

    def open_stream(self) -> DiarizerStream: ...

    async def close(self) -> None: ...
