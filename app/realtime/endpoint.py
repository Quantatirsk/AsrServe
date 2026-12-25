"""Adaptive energy endpoint detector with preroll, hysteresis, pause and hard cuts."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.backends.protocol import MAX_SAMPLES, RATE


@dataclass(frozen=True)
class EndpointConfig:
    sample_rate: int = RATE
    frame_ms: int = 20
    preroll_ms: int = 200
    speech_start_ms: int = 60
    pause_ms: int = 600
    tail_pad_ms: int = 200
    soft_max_ms: int = 11_000
    hard_max_ms: int = 15_000
    min_split_ms: int = 6_000
    low_energy_window_ms: int = 2_000
    initial_noise_floor: float = 0.003
    min_noise_floor: float = 0.002
    max_noise_floor: float = 0.05
    abs_start_rms: float = 0.008
    abs_end_rms: float = 0.0045
    start_ratio: float = 2.8
    end_ratio: float = 1.6

    @property
    def frame_samples(self) -> int:
        return self.sample_rate * self.frame_ms // 1000

    @property
    def preroll_samples(self) -> int:
        return self.sample_rate * self.preroll_ms // 1000

    @property
    def speech_start_frames(self) -> int:
        return max(1, self.speech_start_ms // self.frame_ms)

    @property
    def pause_frames(self) -> int:
        return max(1, self.pause_ms // self.frame_ms)

    @property
    def tail_pad_samples(self) -> int:
        return self.sample_rate * self.tail_pad_ms // 1000

    @property
    def soft_max_samples(self) -> int:
        return min(MAX_SAMPLES, self.sample_rate * self.soft_max_ms // 1000)

    @property
    def hard_max_samples(self) -> int:
        return min(MAX_SAMPLES, self.sample_rate * self.hard_max_ms // 1000)

    @property
    def min_split_samples(self) -> int:
        return self.sample_rate * self.min_split_ms // 1000

    @property
    def low_energy_window_samples(self) -> int:
        return self.sample_rate * self.low_energy_window_ms // 1000


@dataclass(frozen=True)
class FrozenSegment:
    start_sample: int
    end_sample: int
    pcm: np.ndarray
    reason: Literal["pause", "soft_cut", "hard_cut", "flush"]


class EnergyEndpoint:
    """Streaming 16 kHz energy endpoint detector with exact sample accounting."""

    def __init__(self, config: EndpointConfig | None = None):
        self.config = config or EndpointConfig()
        self.reset()

    def reset(self) -> None:
        self._chunks: deque[np.ndarray] = deque()
        self._buf_start: int = 0
        self._total_samples: int = 0
        self._framed_until: int = 0
        self._min_allowed_start: int = 0

        self._noise_floor: float = self.config.initial_noise_floor
        self._in_speech: bool = False
        self._candidate_frames: int = 0
        self._candidate_start_sample: int = 0

        self._segment_start_sample: int = 0
        self._speech_onset_sample: int = 0
        self._last_active_sample: int = 0
        self._silence_frames: int = 0
        self._frame_energies: deque[tuple[int, float]] = deque()

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def total_samples(self) -> int:
        return self._total_samples

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    @property
    def start_threshold(self) -> float:
        return max(
            self.config.abs_start_rms,
            self._noise_floor * self.config.start_ratio,
        )

    @property
    def end_threshold(self) -> float:
        return max(
            self.config.abs_end_rms,
            self._noise_floor * self.config.end_ratio,
        )

    @property
    def active_start_sample(self) -> int | None:
        return self._segment_start_sample if self._in_speech else None

    @property
    def active_speech_samples(self) -> int:
        if not self._in_speech:
            return 0
        return max(0, self._total_samples - self._speech_onset_sample)

    def active_snapshot(self) -> tuple[int, int, np.ndarray] | None:
        """Return (start_sample, end_sample, pcm) for the current unfinalized segment."""
        if not self._in_speech:
            return None
        start = self._segment_start_sample
        end = self._total_samples
        if end <= start:
            return None
        if end - start > MAX_SAMPLES:
            end = start + MAX_SAMPLES
        return start, end, self._slice(start, end)

    def _slice(self, start: int, end: int) -> np.ndarray:
        if start < self._buf_start or end > self._total_samples or end < start:
            raise ValueError(
                f"Invalid audio slice [{start}, {end}) for buffer "
                f"[{self._buf_start}, {self._total_samples})"
            )
        if start == end:
            return np.empty(0, dtype=np.float32)

        parts: list[np.ndarray] = []
        pos = self._buf_start
        for chunk in self._chunks:
            chunk_end = pos + len(chunk)
            if chunk_end <= start:
                pos = chunk_end
                continue
            if pos >= end:
                break
            lo = max(0, start - pos)
            hi = min(len(chunk), end - pos)
            parts.append(chunk[lo:hi])
            pos = chunk_end
        if len(parts) == 1:
            return np.ascontiguousarray(parts[0], dtype=np.float32).copy()
        return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)

    def _discard_before(self, sample: int) -> None:
        target = min(sample, self._total_samples)
        if target <= self._buf_start:
            return
        while self._chunks and self._buf_start + len(self._chunks[0]) <= target:
            self._buf_start += len(self._chunks.popleft())
        if self._chunks and self._buf_start < target:
            trim = target - self._buf_start
            self._chunks[0] = self._chunks[0][trim:]
            self._buf_start = target

    def _adapt_noise_floor(self, rms: float, *, in_speech: bool) -> None:
        if in_speech:
            if rms < self._noise_floor:
                self._noise_floor = 0.98 * self._noise_floor + 0.02 * rms
        else:
            alpha = 0.05 if rms > self._noise_floor else 0.15
            self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * rms
        self._noise_floor = min(
            max(self._noise_floor, self.config.min_noise_floor),
            self.config.max_noise_floor,
        )

    def _pick_split_point(
        self, frame_end: int, *, force: bool
    ) -> tuple[int, Literal["soft_cut", "hard_cut"]] | None:
        cfg = self.config
        min_cut = self._segment_start_sample + cfg.min_split_samples
        win_start = max(min_cut, frame_end - cfg.low_energy_window_samples)
        candidates = [
            (f_end, f_rms)
            for f_end, f_rms in self._frame_energies
            if f_end >= win_start and f_end <= frame_end
        ]
        if not candidates:
            if force:
                return frame_end, "hard_cut"
            return None

        best_end, best_rms = min(candidates, key=lambda item: item[1])
        if force:
            return best_end, "hard_cut"

        rms_values = [item[1] for item in candidates]
        median_rms = float(np.median(rms_values))
        dip_threshold = max(self.end_threshold * 1.5, median_rms * 0.45)
        if best_rms <= dip_threshold:
            return best_end, "soft_cut"
        return None

    def _cut_active_segment(
        self,
        cut_sample: int,
        reason: Literal["pause", "soft_cut", "hard_cut"],
    ) -> FrozenSegment:
        start = self._segment_start_sample
        pcm = self._slice(start, cut_sample)
        segment = FrozenSegment(
            start_sample=start,
            end_sample=cut_sample,
            pcm=pcm,
            reason=reason,
        )
        self._min_allowed_start = cut_sample
        self._discard_before(cut_sample)

        while self._frame_energies and self._frame_energies[0][0] <= cut_sample:
            self._frame_energies.popleft()

        if reason == "pause":
            self._in_speech = False
            self._candidate_frames = 0
            self._silence_frames = 0
            self._frame_energies.clear()
            keep_from = max(
                self._min_allowed_start,
                self._framed_until - self.config.preroll_samples,
            )
            self._discard_before(keep_from)
            return segment

        end_thr = self.end_threshold
        active_after = [f_end for f_end, f_rms in self._frame_energies if f_rms >= end_thr]
        if active_after:
            self._segment_start_sample = cut_sample
            self._speech_onset_sample = cut_sample
            self._last_active_sample = active_after[-1]
            trailing_silence = 0
            for _, f_rms in reversed(self._frame_energies):
                if f_rms < end_thr:
                    trailing_silence += 1
                else:
                    break
            self._silence_frames = trailing_silence
        else:
            self._in_speech = False
            self._candidate_frames = 0
            self._silence_frames = 0
            self._frame_energies.clear()
            keep_from = max(
                self._min_allowed_start,
                self._framed_until - self.config.preroll_samples,
            )
            self._discard_before(keep_from)

        return segment

    def _process_frame(self, frame_start: int, frame_end: int, rms: float) -> FrozenSegment | None:
        cfg = self.config
        if not self._in_speech:
            if rms >= self.start_threshold:
                if self._candidate_frames == 0:
                    self._candidate_start_sample = frame_start
                self._candidate_frames += 1
                if self._candidate_frames >= cfg.speech_start_frames:
                    self._in_speech = True
                    self._segment_start_sample = max(
                        self._min_allowed_start,
                        self._candidate_start_sample - cfg.preroll_samples,
                    )
                    self._speech_onset_sample = self._candidate_start_sample
                    self._last_active_sample = frame_end
                    self._silence_frames = 0
                    self._candidate_frames = 0
                    self._frame_energies.clear()
                    self._frame_energies.append((frame_end, rms))
                    self._discard_before(self._segment_start_sample)
            else:
                self._candidate_frames = 0
                self._adapt_noise_floor(rms, in_speech=False)
                keep_from = max(
                    self._min_allowed_start,
                    frame_end - cfg.preroll_samples,
                )
                self._discard_before(keep_from)
            return None

        self._frame_energies.append((frame_end, rms))
        if rms >= self.end_threshold:
            self._silence_frames = 0
            self._last_active_sample = frame_end
        else:
            self._silence_frames += 1
            self._adapt_noise_floor(rms, in_speech=True)

        if self._silence_frames >= cfg.pause_frames:
            cut_sample = min(
                frame_end,
                self._last_active_sample + cfg.tail_pad_samples,
            )
            cut_sample = max(cut_sample, self._segment_start_sample + cfg.frame_samples)
            return self._cut_active_segment(cut_sample, "pause")

        seg_len = frame_end - self._segment_start_sample
        if seg_len >= cfg.hard_max_samples:
            decision = self._pick_split_point(frame_end, force=True)
            assert decision is not None
            return self._cut_active_segment(decision[0], decision[1])
        if seg_len >= cfg.soft_max_samples:
            decision = self._pick_split_point(frame_end, force=False)
            if decision is not None:
                return self._cut_active_segment(decision[0], decision[1])

        return None

    def push(self, pcm: np.ndarray) -> list[FrozenSegment]:
        """Ingest 16 kHz mono float32 PCM and return any newly finalized segments."""
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError("Expected 1D mono float32 PCM")
        if len(arr) == 0:
            return []

        self._chunks.append(np.ascontiguousarray(arr, dtype=np.float32))
        self._total_samples += len(arr)

        frame_n = self.config.frame_samples
        emitted: list[FrozenSegment] = []
        while self._framed_until + frame_n <= self._total_samples:
            frame_start = self._framed_until
            frame_end = frame_start + frame_n
            frame = self._slice(frame_start, frame_end)
            rms = float(np.sqrt(np.mean(frame * frame)))
            self._framed_until = frame_end
            segment = self._process_frame(frame_start, frame_end, rms)
            if segment is not None:
                emitted.append(segment)
        return emitted

    def flush(self) -> list[FrozenSegment]:
        """Flush any active speech or short active tail at end/commit."""
        emitted: list[FrozenSegment] = []
        tail_start = self._framed_until
        tail_end = self._total_samples
        tail_active = False
        if tail_end > tail_start:
            tail = self._slice(tail_start, tail_end)
            tail_rms = float(np.sqrt(np.mean(tail * tail)))
            tail_active = tail_rms >= self.start_threshold

        start: int | None = None
        if self._in_speech:
            start = self._segment_start_sample
        elif self._candidate_frames > 0:
            start = max(
                self._min_allowed_start,
                self._candidate_start_sample - self.config.preroll_samples,
            )
        elif tail_active:
            start = max(
                self._min_allowed_start,
                tail_start - self.config.preroll_samples,
            )

        if start is not None and self._total_samples > start:
            cursor = start
            while self._total_samples - cursor > MAX_SAMPLES:
                cut = cursor + MAX_SAMPLES
                emitted.append(
                    FrozenSegment(
                        start_sample=cursor,
                        end_sample=cut,
                        pcm=self._slice(cursor, cut),
                        reason="hard_cut",
                    )
                )
                cursor = cut
            emitted.append(
                FrozenSegment(
                    start_sample=cursor,
                    end_sample=self._total_samples,
                    pcm=self._slice(cursor, self._total_samples),
                    reason="flush",
                )
            )

        self._min_allowed_start = self._total_samples
        self._framed_until = self._total_samples
        self._discard_before(self._total_samples)
        self._in_speech = False
        self._candidate_frames = 0
        self._silence_frames = 0
        self._frame_energies.clear()
        return emitted
