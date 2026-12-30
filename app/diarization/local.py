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


class LocalDiarizerStream:
    """Non-blocking per-connection wrapper over `NemotronStreamingSession`."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self._queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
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

    async def _run(self) -> None:
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    return
                kind, payload = item
                if kind == "feed":
                    self._session.feed(payload)
                    labels = await asyncio.to_thread(self._session.advance)
                    self._record_ready(labels)
                elif kind == "track":
                    seg_id, start_s, end_s = payload
                    self._session.track(seg_id, start_s, end_s)
                    self._record_ready(self._session.ready())
                elif kind == "finish":
                    labels = await asyncio.to_thread(self._session.finish)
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
        self._queue.put_nowait(("track", (segment_id, start_sample, end_sample)))

    def drain_ready(self) -> list[tuple[int, str | None]]:
        out: list[tuple[int, str | None]] = []
        while self._ready:
            out.append(self._ready.popleft())
        return out

    async def finish(self) -> list[tuple[int, str | None]]:
        if not self._closed and not self._failed:
            self._queue.put_nowait(("finish", None))
            with suppress(Exception):
                await self._worker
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
        engine: Any = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self._model_dir = Path(model_dir)
        self._device = device
        self._attn_impl = attn_impl
        self._streaming_mode = streaming_mode
        self._cpu_threads = cpu_threads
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
        return LocalDiarizerStream(self._engine.create_stream())

    async def close(self) -> None:
        self._closed = True
        self._engine = None
