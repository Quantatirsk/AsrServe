"""Shared quasi-realtime session state machine for native and OpenAI WS APIs."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.backends.protocol import (
    MAX_SAMPLES,
    RATE,
    BackendError,
    BusyError,
    Clip,
    Hypothesis,
    parse_language,
)
from app.diarization.protocol import Diarizer, DiarizerStream

from .endpoint import EndpointConfig, EnergyEndpoint, FrozenSegment
from .events import (
    DoneEvent,
    ErrorEvent,
    FinalEvent,
    OverloadError,
    PartialEvent,
    RealtimeEvent,
    SessionMetrics,
    SpeakerEvent,
    join_delta,
)

logger = logging.getLogger(__name__)


class SchedulerProtocol(Protocol):
    async def decode(self, clips: list[Clip], *, priority: str = "final") -> list[Hypothesis]: ...


@dataclass(frozen=True)
class RealtimeConfig:
    endpoint: EndpointConfig = field(default_factory=EndpointConfig)
    enable_previews: bool = True
    first_preview_ms: int = 900
    preview_interval_ms: int = 750
    max_preview_interval_ms: int = 4_000
    max_inflight_finals: int = 2
    max_pending_finals: int = 4
    max_queued_audio_seconds: float = 60.0
    max_session_seconds: float = 3600.0
    max_turn_seconds: float = 3600.0
    diarizer_finish_timeout_s: float = 10.0

    @property
    def first_preview_samples(self) -> int:
        return RATE * self.first_preview_ms // 1000

    @property
    def preview_interval_samples(self) -> int:
        return RATE * self.preview_interval_ms // 1000

    @property
    def max_preview_interval_samples(self) -> int:
        return RATE * self.max_preview_interval_ms // 1000

    @property
    def max_queued_audio_samples(self) -> int:
        return int(RATE * self.max_queued_audio_seconds)

    @property
    def max_session_samples(self) -> int:
        return int(RATE * self.max_session_seconds)

    @property
    def max_turn_samples(self) -> int:
        return int(RATE * self.max_turn_seconds)


@dataclass(frozen=True)
class _PreviewSnapshot:
    generation: int
    turn_id: int
    segment_id: int
    start_sample: int
    end_sample: int
    pcm: np.ndarray
    language: str | None


@dataclass(frozen=True)
class _FinalOutcome:
    segment_id: int
    start_sample: int
    end_sample: int
    text: str = ""
    error: Exception | None = None


@dataclass
class _TurnState:
    generation: int
    turn_id: int
    language: str | None
    active_segment_id: int | None = None
    preview_rev: int = 0
    last_preview_end_sample: int = 0
    preview_interval_samples: int = 0
    frozen_segments: set[int] = field(default_factory=set)
    emitted_partial_segments: set[int] = field(default_factory=set)
    emitted_final_segments: set[int] = field(default_factory=set)
    frozen_order: deque[int] = field(default_factory=deque)
    final_results: dict[int, _FinalOutcome] = field(default_factory=dict)
    final_tasks: set[asyncio.Task] = field(default_factory=set)
    queued_final_count: int = 0
    queued_final_samples: int = 0
    preview_task: asyncio.Task | None = None
    pending_preview: _PreviewSnapshot | None = None
    turn_samples: int = 0
    turn_text: str = ""
    finished: bool = False
    error: Exception | None = None
    diarizer_stream: DiarizerStream | None = None
    diarizer_failed: bool = False
    pending_speaker_labels: dict[int, str | None] = field(default_factory=dict)
    awaiting_speaker_segments: deque[int] = field(default_factory=deque)
    emitted_speaker_segments: set[int] = field(default_factory=set)


class RealtimeSession:
    """Coalescing preview + strictly ordered finalization + best-effort speaker labeling."""

    def __init__(
        self,
        scheduler: SchedulerProtocol,
        *,
        language: str | None = None,
        config: RealtimeConfig | None = None,
        diarizer: Diarizer | None = None,
    ):
        self.scheduler = scheduler
        self.config = config or RealtimeConfig()
        self._diarizer = diarizer
        self._language: str | None = parse_language(language)
        self._endpoint = EnergyEndpoint(self.config.endpoint)
        self._events: asyncio.Queue[RealtimeEvent] = asyncio.Queue()
        self._final_sem = asyncio.Semaphore(self.config.max_inflight_finals)
        self._dying_tasks: set[asyncio.Task] = set()

        self._generation: int = 1
        self._turn_id: int = 1
        self._next_segment_id: int = 1
        self._next_clip_id: int = 1
        self._closed: bool = False
        self.metrics = SessionMetrics()
        self._turn = self._new_turn_state()

    def _new_turn_state(self) -> _TurnState:
        return _TurnState(
            generation=self._generation,
            turn_id=self._turn_id,
            language=self._language,
            preview_interval_samples=self.config.preview_interval_samples,
        )

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def turn_id(self) -> int:
        return self._turn_id

    @property
    def language(self) -> str | None:
        return self._language

    @property
    def closed(self) -> bool:
        return self._closed

    def set_language(self, language: str | None) -> None:
        """Update language for subsequent turns."""
        self._language = parse_language(language)

    def _alloc_segment_id(self) -> int:
        seg_id = self._next_segment_id
        self._next_segment_id += 1
        return seg_id

    def _alloc_clip_id(self) -> int:
        clip_id = self._next_clip_id
        self._next_clip_id += 1
        return clip_id

    def _emit(self, event: RealtimeEvent) -> None:
        if not self._closed:
            self._events.put_nowait(event)

    def _ensure_diarizer_stream(self, turn: _TurnState) -> DiarizerStream | None:
        if self._diarizer is None or turn.diarizer_failed:
            return None
        if turn.diarizer_stream is None:
            try:
                turn.diarizer_stream = self._diarizer.open_stream()
            except Exception:
                logger.warning(
                    "Failed to open realtime diarizer stream; continuing without speakers"
                )
                turn.diarizer_failed = True
                return None
        return turn.diarizer_stream

    def _drain_ready_speakers(self, turn: _TurnState, *, force_default: bool = False) -> None:
        if self._turn is not turn or turn.error is not None:
            return
        if turn.diarizer_stream is not None:
            try:
                for seg_id, speaker in turn.diarizer_stream.drain_ready():
                    turn.pending_speaker_labels[seg_id] = speaker
            except Exception:
                logger.warning("Failed draining diarizer labels; degrading remaining labels")
                turn.diarizer_failed = True

        remaining: deque[int] = deque()
        while turn.awaiting_speaker_segments:
            seg_id = turn.awaiting_speaker_segments.popleft()
            if seg_id in turn.emitted_speaker_segments:
                turn.pending_speaker_labels.pop(seg_id, None)
                continue
            if seg_id in turn.pending_speaker_labels:
                speaker = turn.pending_speaker_labels.pop(seg_id)
                turn.emitted_speaker_segments.add(seg_id)
                self._emit(
                    SpeakerEvent(
                        generation=turn.generation,
                        turn_id=turn.turn_id,
                        segment_id=seg_id,
                        speaker=speaker,
                    )
                )
            elif force_default or turn.diarizer_failed:
                turn.emitted_speaker_segments.add(seg_id)
                self._emit(
                    SpeakerEvent(
                        generation=turn.generation,
                        turn_id=turn.turn_id,
                        segment_id=seg_id,
                        speaker=None,
                    )
                )
            else:
                remaining.append(seg_id)
        turn.awaiting_speaker_segments = remaining

    def _purge_stale_events(self, valid_generation: int) -> None:
        kept: list[RealtimeEvent] = []
        while True:
            try:
                ev = self._events.get_nowait()
            except asyncio.QueueEmpty:
                break
            if ev.generation == valid_generation:
                kept.append(ev)
        for ev in kept:
            self._events.put_nowait(ev)

    async def next_event(self) -> RealtimeEvent:
        return await self._events.get()

    def drain_events_nowait(self) -> list[RealtimeEvent]:
        out: list[RealtimeEvent] = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except asyncio.QueueEmpty:
                return out

    def _retire_task(self, task: asyncio.Task | None) -> None:
        if task is None or task.done():
            return
        task.cancel()
        self._dying_tasks.add(task)
        task.add_done_callback(self._dying_tasks.discard)

    def _fail_turn(self, turn: _TurnState, error: Exception, code: str) -> None:
        if self._turn is not turn or turn.error is not None:
            return
        turn.error = error
        self._retire_task(turn.preview_task)
        turn.preview_task = None
        turn.pending_preview = None
        self._emit(
            ErrorEvent(
                generation=turn.generation,
                turn_id=turn.turn_id,
                code=code,
                message=str(error) or code,
            )
        )

    async def _decode_single(self, clip: Clip, *, priority: str) -> Hypothesis:
        started = time.monotonic()
        results = await self.scheduler.decode([clip], priority=priority)
        self.metrics.total_decode_wait_ms += (time.monotonic() - started) * 1000.0
        if not isinstance(results, list) or len(results) != 1:
            raise BackendError("Scheduler returned unexpected hypothesis count")
        hyp = results[0]
        if hyp.id != clip.id:
            raise BackendError(f"Scheduler returned mismatched hypothesis id {hyp.id} != {clip.id}")
        return hyp

    def _schedule_preview_if_due(self, turn: _TurnState) -> None:
        if not self.config.enable_previews or turn.finished or turn.error is not None:
            return
        if not self._endpoint.in_speech:
            return
        # Under backlog (pending finals), shed previews so finals stay responsive.
        if turn.queued_final_count > 0:
            return

        if turn.active_segment_id is None:
            turn.active_segment_id = self._alloc_segment_id()
            turn.preview_rev = 0
            turn.last_preview_end_sample = 0

        if self._endpoint.active_speech_samples < self.config.first_preview_samples:
            return

        snapshot_data = self._endpoint.active_snapshot()
        if snapshot_data is None:
            return
        start_sample, end_sample, pcm = snapshot_data
        if (
            turn.last_preview_end_sample > 0
            and end_sample - turn.last_preview_end_sample < turn.preview_interval_samples
        ):
            return

        snapshot = _PreviewSnapshot(
            generation=turn.generation,
            turn_id=turn.turn_id,
            segment_id=turn.active_segment_id,
            start_sample=start_sample,
            end_sample=end_sample,
            pcm=pcm,
            language=turn.language,
        )
        turn.last_preview_end_sample = end_sample

        if turn.preview_task is not None and not turn.preview_task.done():
            if turn.pending_preview is not None:
                self.metrics.preview_coalesced += 1
            turn.pending_preview = snapshot
            return

        self._launch_preview(turn, snapshot)

    def _launch_preview(self, turn: _TurnState, snapshot: _PreviewSnapshot) -> None:
        task = asyncio.create_task(self._run_preview(turn, snapshot))
        turn.preview_task = task

    async def _run_preview(self, turn: _TurnState, snapshot: _PreviewSnapshot) -> None:
        try:
            clip = Clip(
                id=self._alloc_clip_id(),
                start_sample=snapshot.start_sample,
                end_sample=snapshot.end_sample,
                pcm=snapshot.pcm,
                language=snapshot.language,
            )
            self.metrics.preview_count += 1
            self.metrics.decoded_samples_preview += len(snapshot.pcm)
            hyp = await self._decode_single(clip, priority="preview")

            if (
                self._turn is not turn
                or turn.finished
                or turn.error is not None
                or snapshot.segment_id in turn.frozen_segments
                or snapshot.segment_id != turn.active_segment_id
            ):
                self.metrics.preview_dropped_stale += 1
                return

            # Relax overload backoff after a successful preview.
            if turn.preview_interval_samples > self.config.preview_interval_samples:
                turn.preview_interval_samples = max(
                    self.config.preview_interval_samples,
                    turn.preview_interval_samples // 2,
                )

            if hyp.finish_reason == "length":
                # Do not silently display truncated preview output.
                return

            text = hyp.text.strip()
            if text:
                turn.preview_rev += 1
                turn.emitted_partial_segments.add(snapshot.segment_id)
                self._emit(
                    PartialEvent(
                        generation=turn.generation,
                        turn_id=turn.turn_id,
                        segment_id=snapshot.segment_id,
                        revision=turn.preview_rev,
                        start_sample=snapshot.start_sample,
                        end_sample=snapshot.end_sample,
                        text=text,
                    )
                )
        except asyncio.CancelledError:
            return
        except BusyError:
            # Overload: shed this preview and back off preview frequency.
            self.metrics.preview_busy_drops += 1
            if self._turn is turn:
                turn.preview_interval_samples = min(
                    self.config.max_preview_interval_samples,
                    max(
                        self.config.preview_interval_samples * 2,
                        turn.preview_interval_samples * 2,
                    ),
                )
        except BackendError as exc:
            self._fail_turn(turn, exc, "backend_error")
            return
        except Exception as exc:
            self._fail_turn(turn, exc, "stream_failed")
            return
        finally:
            if turn.preview_task is asyncio.current_task():
                turn.preview_task = None

        if (
            self._turn is turn
            and not turn.finished
            and turn.error is None
            and turn.pending_preview is not None
        ):
            nxt = turn.pending_preview
            turn.pending_preview = None
            if (
                nxt.segment_id not in turn.frozen_segments
                and nxt.segment_id == turn.active_segment_id
                and turn.queued_final_count == 0
            ):
                self._launch_preview(turn, nxt)
            else:
                self.metrics.preview_dropped_stale += 1

    async def _enqueue_final(self, turn: _TurnState, segment: FrozenSegment) -> None:
        if len(segment.pcm) == 0:
            return
        if len(segment.pcm) > MAX_SAMPLES:
            raise OverloadError("Segment exceeds maximum backend duration")

        if (
            turn.queued_final_count >= self.config.max_pending_finals
            or turn.queued_final_samples + len(segment.pcm) > self.config.max_queued_audio_samples
        ):
            raise OverloadError(
                "Overloaded: too many audio segments waiting for final transcription"
            )

        seg_id = (
            turn.active_segment_id
            if turn.active_segment_id is not None
            else self._alloc_segment_id()
        )
        turn.active_segment_id = None
        turn.preview_rev = 0
        turn.last_preview_end_sample = 0
        turn.frozen_segments.add(seg_id)
        turn.pending_preview = None
        if turn.preview_task is not None:
            self._retire_task(turn.preview_task)
            turn.preview_task = None

        dstream = self._ensure_diarizer_stream(turn)
        if dstream is not None:
            try:
                await dstream.track(seg_id, segment.start_sample, segment.end_sample)
            except Exception:
                logger.warning("Failed tracking utterance on diarizer; degrading")
                turn.diarizer_failed = True

        turn.frozen_order.append(seg_id)
        turn.queued_final_count += 1
        turn.queued_final_samples += len(segment.pcm)

        task = asyncio.create_task(self._run_final(turn, seg_id, segment))
        turn.final_tasks.add(task)
        task.add_done_callback(turn.final_tasks.discard)

    async def _run_final(self, turn: _TurnState, seg_id: int, segment: FrozenSegment) -> None:
        try:
            async with self._final_sem:
                if self._turn is not turn or turn.error is not None:
                    return
                clip = Clip(
                    id=self._alloc_clip_id(),
                    start_sample=segment.start_sample,
                    end_sample=segment.end_sample,
                    pcm=segment.pcm,
                    language=turn.language,
                )
                self.metrics.final_count += 1
                self.metrics.decoded_samples_final += len(segment.pcm)
                hyp = await self._decode_single(clip, priority="final")
                if hyp.finish_reason == "length":
                    raise BackendError("Truncated final decode: reached max tokens without EOS")
                outcome = _FinalOutcome(
                    segment_id=seg_id,
                    start_sample=segment.start_sample,
                    end_sample=segment.end_sample,
                    text=hyp.text.strip(),
                )
        except asyncio.CancelledError:
            return
        except (BusyError, BackendError) as exc:
            outcome = _FinalOutcome(
                segment_id=seg_id,
                start_sample=segment.start_sample,
                end_sample=segment.end_sample,
                error=exc,
            )
        except Exception as exc:
            outcome = _FinalOutcome(
                segment_id=seg_id,
                start_sample=segment.start_sample,
                end_sample=segment.end_sample,
                error=exc,
            )
        finally:
            turn.queued_final_count = max(0, turn.queued_final_count - 1)
            turn.queued_final_samples = max(0, turn.queued_final_samples - len(segment.pcm))

        if self._turn is not turn:
            return

        turn.final_results[seg_id] = outcome
        self._drain_ready_finals(turn)

    def _drain_ready_finals(self, turn: _TurnState) -> None:
        if self._turn is not turn or turn.error is not None:
            return
        while turn.frozen_order and turn.frozen_order[0] in turn.final_results:
            seg_id = turn.frozen_order.popleft()
            outcome = turn.final_results.pop(seg_id)
            if outcome.error is not None:
                code = (
                    "busy"
                    if isinstance(outcome.error, BusyError)
                    else "backend_error"
                    if isinstance(outcome.error, BackendError)
                    else "stream_failed"
                )
                self._fail_turn(turn, outcome.error, code)
                return
            if seg_id in turn.emitted_final_segments:
                continue
            turn.emitted_final_segments.add(seg_id)

            delta = join_delta(turn.turn_text, outcome.text)
            if delta:
                turn.turn_text += delta
                self._emit(
                    FinalEvent(
                        generation=turn.generation,
                        turn_id=turn.turn_id,
                        segment_id=seg_id,
                        start_sample=outcome.start_sample,
                        end_sample=outcome.end_sample,
                        text=outcome.text,
                    )
                )
                if self._diarizer is not None:
                    turn.awaiting_speaker_segments.append(seg_id)
                    self._drain_ready_speakers(turn)
            else:
                turn.pending_speaker_labels.pop(seg_id, None)
                if seg_id in turn.emitted_partial_segments:
                    # Clear previously displayed draft if final audio decoded to empty.
                    self._emit(
                        FinalEvent(
                            generation=turn.generation,
                            turn_id=turn.turn_id,
                            segment_id=seg_id,
                            start_sample=outcome.start_sample,
                            end_sample=outcome.end_sample,
                            text="",
                        )
                    )

    async def push_audio(self, pcm: np.ndarray) -> None:
        """Feed 16 kHz mono float32 PCM samples into the active turn."""
        if self._closed:
            raise RuntimeError("RealtimeSession is closed")
        turn = self._turn
        if turn.finished:
            raise RuntimeError("Current turn already finished; start a new turn first")
        if turn.error is not None:
            raise turn.error

        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError("Expected 1D mono float32 PCM")
        if len(arr) == 0:
            return

        if self.metrics.audio_samples_received + len(arr) > self.config.max_session_samples:
            raise OverloadError("Maximum session audio duration exceeded")
        if turn.turn_samples + len(arr) > self.config.max_turn_samples:
            raise OverloadError("Maximum turn audio duration exceeded")

        self.metrics.audio_samples_received += len(arr)
        turn.turn_samples += len(arr)

        dstream = self._ensure_diarizer_stream(turn)
        if dstream is not None:
            try:
                await dstream.feed(arr)
            except Exception:
                logger.warning("Realtime diarizer feed failed; continuing without speakers")
                turn.diarizer_failed = True

        frozen_segments = self._endpoint.push(arr)
        for seg in frozen_segments:
            await self._enqueue_final(turn, seg)

        if self._diarizer is not None:
            self._drain_ready_speakers(turn)

        if self._endpoint.in_speech:
            if turn.active_segment_id is None:
                turn.active_segment_id = self._alloc_segment_id()
                turn.preview_rev = 0
                turn.last_preview_end_sample = 0
            self._schedule_preview_if_due(turn)

    async def finish_turn(self) -> str:
        """Flush tail audio, drain finals and speaker labels in order, then emit DoneEvent."""
        if self._closed:
            raise RuntimeError("RealtimeSession is closed")
        turn = self._turn
        if turn.error is not None:
            raise turn.error
        if turn.finished:
            return turn.turn_text

        turn.finished = True
        turn.pending_preview = None
        if turn.preview_task is not None:
            self._retire_task(turn.preview_task)
            turn.preview_task = None

        tail_segments = self._endpoint.flush()
        for seg in tail_segments:
            await self._enqueue_final(turn, seg)

        # Wait until every final task belonging to this turn completes.
        while turn.final_tasks and self._turn is turn and turn.error is None:
            pending = list(turn.final_tasks)
            await asyncio.gather(*pending, return_exceptions=True)

        if self._turn is not turn:
            return ""
        self._drain_ready_finals(turn)
        if turn.error is not None:
            raise turn.error

        if turn.diarizer_stream is not None:
            try:
                final_labels = await asyncio.wait_for(
                    turn.diarizer_stream.finish(),
                    timeout=self.config.diarizer_finish_timeout_s,
                )
                for seg_id, speaker in final_labels:
                    turn.pending_speaker_labels[seg_id] = speaker
            except Exception:
                logger.warning("Realtime diarizer finish failed; degrading remaining labels")
                turn.diarizer_failed = True
                with suppress(Exception):
                    await turn.diarizer_stream.close()
            self._drain_ready_speakers(turn, force_default=True)
        elif self._diarizer is not None and turn.awaiting_speaker_segments:
            self._drain_ready_speakers(turn, force_default=True)

        self._emit(
            DoneEvent(
                generation=turn.generation,
                turn_id=turn.turn_id,
                text=turn.turn_text,
            )
        )
        return turn.turn_text

    async def clear(self) -> None:
        """Cancel in-flight work, advance generation, and reset endpoint/turn state."""
        old = self._turn
        self._generation += 1
        self._turn_id += 1
        self._turn = self._new_turn_state()
        self._endpoint.reset()

        self._retire_task(old.preview_task)
        for task in list(old.final_tasks):
            self._retire_task(task)
        old.final_tasks.clear()
        old.pending_preview = None
        if old.diarizer_stream is not None:
            with suppress(Exception):
                await old.diarizer_stream.close()
            old.diarizer_stream = None
        self._purge_stale_events(self._generation)

    async def start_next_turn(self) -> None:
        """Advance to a clean turn after finish_turn()."""
        await self.clear()

    async def close(self) -> None:
        """Close the session and cancel/reap all background decode tasks."""
        if self._closed:
            return
        self._closed = True
        old = self._turn
        self._generation += 1
        self._endpoint.reset()

        tasks: list[asyncio.Task] = []
        if old.preview_task is not None:
            old.preview_task.cancel()
            tasks.append(old.preview_task)
            old.preview_task = None
        for task in list(old.final_tasks):
            task.cancel()
            tasks.append(task)
        old.final_tasks.clear()
        for task in list(self._dying_tasks):
            task.cancel()
            tasks.append(task)

        if old.diarizer_stream is not None:
            with suppress(Exception):
                await old.diarizer_stream.close()
            old.diarizer_stream = None

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._dying_tasks.clear()
