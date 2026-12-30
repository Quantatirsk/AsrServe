"""In-process pure-PyTorch Nemotron-3-Diarization adapter."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import DiarizerError, SpeakerSpan

logger = logging.getLogger(__name__)


DEFAULT_STREAM_QUEUE_SIZE = 128
DEFAULT_FINISH_TIMEOUT_S = 10.0


class LocalDiarizerStream:
    """Non-blocking per-connection wrapper over `NemotronStreamingSession`."""

    def __init__(
        self,
        session: Any,
        *,
        semaphore: asyncio.Semaphore | None = None,
        max_queue_size: int = DEFAULT_STREAM_QUEUE_SIZE,
        finish_timeout: float = DEFAULT_FINISH_TIMEOUT_S,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be >= 1")
        if finish_timeout <= 0:
            raise ValueError("finish_timeout must be > 0")
        self._session = session
        self._semaphore = semaphore
        self._max_queue_size = max_queue_size
        self._finish_timeout = finish_timeout
        # Reserve one extra slot for the terminal ("finish", None) sentinel so
        # finish() never blocks on a full queue while feed/track stay bounded.
        self._queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue(
            maxsize=max_queue_size + 1
        )
        self._ready: deque[tuple[int, str | None]] = deque()
        self._tracked: deque[int] = deque()
        self._emitted_ids: set[int] = set()
        self._failed = False
        self._closed = False
        self._worker = asyncio.create_task(self._run())

    def _record_ready(self, labels: list[tuple[int, str | None]]) -> None:
        for seg_id, speaker in labels:
            if seg_id not in self._emitted_ids:
                self._emitted_ids.add(seg_id)
                self._ready.append((seg_id, speaker))

    def _degrade_pending(self) -> None:
        self._failed = True
        while self._tracked:
            seg_id = self._tracked.popleft()
            if seg_id not in self._emitted_ids:
                self._emitted_ids.add(seg_id)
                self._ready.append((seg_id, None))

    def _degrade_and_cancel(self) -> None:
        self._degrade_pending()
        if not self._worker.done():
            self._worker.cancel()

    async def _call_session(self, fn: Any) -> list[tuple[int, str | None]]:
        if self._semaphore is None:
            return await asyncio.to_thread(fn)
        async with self._semaphore:
            return await asyncio.to_thread(fn)

    async def _run(self) -> None:
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    return
                kind, payload = item
                if kind == "feed":
                    self._session.feed(payload)
                    labels = await self._call_session(self._session.advance)
                    self._record_ready(labels)
                elif kind == "track":
                    seg_id, start_s, end_s = payload
                    self._session.track(seg_id, start_s, end_s)
                    self._record_ready(self._session.ready())
                elif kind == "finish":
                    labels = await self._call_session(self._session.finish)
                    self._record_ready(labels)
                    return
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("Realtime diarization failed; degrading remaining labels")
            self._degrade_pending()

    async def feed(self, pcm: np.ndarray) -> None:
        if self._failed or self._closed or len(pcm) == 0:
            return
        if self._queue.qsize() >= self._max_queue_size:
            logger.warning("Realtime diarizer queue full; degrading remaining labels")
            self._degrade_and_cancel()
            return
        self._queue.put_nowait(("feed", pcm))

    async def track(self, segment_id: int, start_sample: int, end_sample: int) -> None:
        if self._closed:
            return
        if self._failed:
            if segment_id not in self._emitted_ids:
                self._emitted_ids.add(segment_id)
                self._ready.append((segment_id, None))
            return
        self._tracked.append(segment_id)
        if self._queue.qsize() >= self._max_queue_size:
            logger.warning("Realtime diarizer queue full; degrading remaining labels")
            self._degrade_and_cancel()
            return
        self._queue.put_nowait(("track", (segment_id, start_sample, end_sample)))

    def drain_ready(self) -> list[tuple[int, str | None]]:
        out: list[tuple[int, str | None]] = []
        while self._ready:
            out.append(self._ready.popleft())
        return out

    async def finish(self) -> list[tuple[int, str | None]]:
        if not self._closed and not self._failed and not self._worker.done():
            self._queue.put_nowait(("finish", None))
            try:
                await asyncio.wait_for(self._worker, timeout=self._finish_timeout)
            except TimeoutError:
                logger.warning("Realtime diarizer finish timed out; degrading remaining labels")
                self._degrade_and_cancel()
            except Exception:
                self._degrade_and_cancel()
        self._degrade_pending()
        self._closed = True
        return self.drain_ready()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._worker.cancel()
        with suppress(Exception):
            await self._worker


class LocalDiarizer:
    """In-process Nemotron-3-Diarization adapter loaded during app lifespan."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cpu",
        attn_impl: str = "sdpa",
        streaming_mode: str = "low_latency",
        cpu_threads: int | None = None,
        max_concurrency: int = 2,
        stream_queue_size: int = DEFAULT_STREAM_QUEUE_SIZE,
        stream_finish_timeout: float = DEFAULT_FINISH_TIMEOUT_S,
        engine: Any = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if stream_queue_size < 1:
            raise ValueError("stream_queue_size must be >= 1")
        if stream_finish_timeout <= 0:
            raise ValueError("stream_finish_timeout must be > 0")
        self._model_dir = Path(model_dir)
        self._device = device
        self._attn_impl = attn_impl
        self._streaming_mode = streaming_mode
        self._cpu_threads = cpu_threads
        self._stream_queue_size = stream_queue_size
        self._stream_finish_timeout = stream_finish_timeout
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._engine: Any = engine
        self._closed = False

    async def start(self) -> None:
        if self._engine is not None:
            return
        from diarizer.nemotron import NemotronDiarizerEngine

        self._engine = await asyncio.to_thread(
            NemotronDiarizerEngine,
            self._model_dir,
            device=self._device,
            attn_impl=self._attn_impl,
            streaming_mode=self._streaming_mode,
            num_threads=self._cpu_threads,
        )

    async def healthy(self) -> bool:
        return not self._closed and self._engine is not None

    async def diarize(self, pcm: np.ndarray) -> list[SpeakerSpan]:
        if self._closed or self._engine is None:
            raise DiarizerError("LocalDiarizer is not started")
        if len(pcm) == 0:
            return []
        async with self._semaphore:
            try:
                spans = await asyncio.to_thread(self._engine.diarize_pcm, pcm)
            except Exception as exc:
                raise DiarizerError(f"Speaker diarization failed: {exc}") from exc
        return [SpeakerSpan(s.start_sample, s.end_sample, s.speaker, s.confidence) for s in spans]

    def open_stream(self) -> LocalDiarizerStream:
        if self._closed or self._engine is None:
            raise DiarizerError("LocalDiarizer is not started")
        return LocalDiarizerStream(
            self._engine.create_stream(),
            semaphore=self._semaphore,
            max_queue_size=self._stream_queue_size,
            finish_timeout=self._stream_finish_timeout,
        )

    async def close(self) -> None:
        self._closed = True
        self._engine = None
