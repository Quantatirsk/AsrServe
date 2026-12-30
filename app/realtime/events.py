"""Internal realtime events, metrics, and text/PCM helpers."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import numpy as np

from app.backends.protocol import RATE


class OverloadError(Exception):
    """Session or scheduler queue capacity exceeded."""


class StreamProtocolError(Exception):
    """Client violated the WebSocket wire protocol."""

    def __init__(self, code: str, message: str, *, fatal: bool = True):
        super().__init__(message)
        self.code = code
        self.fatal = fatal


@dataclass(frozen=True)
class PartialEvent:
    generation: int
    turn_id: int
    segment_id: int
    revision: int
    start_sample: int
    end_sample: int
    text: str

    def to_native_dict(self) -> dict:
        return {
            "type": "partial",
            "id": self.segment_id,
            "rev": self.revision,
            "turn_id": self.turn_id,
            "segment_id": self.segment_id,
            "revision": self.revision,
            "text": self.text,
        }


@dataclass(frozen=True)
class FinalEvent:
    generation: int
    turn_id: int
    segment_id: int
    start_sample: int
    end_sample: int
    text: str

    def to_native_dict(self) -> dict:
        return {
            "type": "final",
            "id": self.segment_id,
            "turn_id": self.turn_id,
            "segment_id": self.segment_id,
            "start": round(self.start_sample / RATE, 3),
            "end": round(self.end_sample / RATE, 3),
            "text": self.text,
        }


@dataclass(frozen=True)
class SpeakerEvent:
    generation: int
    turn_id: int
    segment_id: int
    speaker: str | None

    def to_native_dict(self) -> dict:
        return {
            "type": "speaker",
            "id": self.segment_id,
            "turn_id": self.turn_id,
            "segment_id": self.segment_id,
            "speaker": self.speaker,
        }


@dataclass(frozen=True)
class DoneEvent:
    generation: int
    turn_id: int
    text: str

    def to_native_dict(self) -> dict:
        return {
            "type": "done",
            "turn_id": self.turn_id,
            "text": self.text,
        }


@dataclass(frozen=True)
class ErrorEvent:
    generation: int
    turn_id: int
    code: str
    message: str

    def to_native_dict(self) -> dict:
        return {
            "type": "error",
            "code": self.code,
            "message": self.message,
        }


RealtimeEvent = PartialEvent | FinalEvent | SpeakerEvent | DoneEvent | ErrorEvent


@dataclass
class SessionMetrics:
    audio_samples_received: int = 0
    decoded_samples_preview: int = 0
    decoded_samples_final: int = 0
    preview_count: int = 0
    final_count: int = 0
    preview_coalesced: int = 0
    preview_dropped_stale: int = 0
    preview_busy_drops: int = 0
    total_decode_wait_ms: float = 0.0

    @property
    def redecode_factor(self) -> float:
        if self.audio_samples_received <= 0:
            return 0.0
        return (
            self.decoded_samples_preview + self.decoded_samples_final
        ) / self.audio_samples_received


def _is_cjk_or_fullwidth(ch: str) -> bool:
    return unicodedata.east_asian_width(ch) in ("W", "F")


def join_delta(existing: str, next_text: str) -> str:
    """Compute the exact appendable delta so concatenation equals full transcript."""
    piece = next_text.strip()
    if not piece:
        return ""
    if not existing:
        return piece
    last = existing[-1]
    first = piece[0]
    if (
        last.isspace()
        or first.isspace()
        or _is_cjk_or_fullwidth(last)
        or _is_cjk_or_fullwidth(first)
        or first in ".,!?;:)]}"
    ):
        return piece
    return " " + piece


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    """Convert little-endian signed 16-bit PCM bytes to 1D float32 in [-1, 1]."""
    if len(data) % 2 != 0:
        raise ValueError("PCM16 payload must contain complete 16-bit samples")
    if not data:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
