"""Internal HTTP inference server implementing the VllmBackend contract for Iluvatar CoreX.

Exposes only:
  - GET /health
  - POST /v1/audio/transcriptions (multipart 16 kHz mono PCM16 WAV <= 30s, model='cohere')

All CoreX GPU initialization, weight loading, warmup, and batched decoding execute on
a dedicated single-worker thread so CoreX stream/context affinity stays deterministic.
"""

from __future__ import annotations

import asyncio
import io
import os
import wave
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from secrets import compare_digest
from typing import Protocol

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

from app.backends.protocol import (
    MAX_SAMPLES,
    RATE,
    BackendError,
    BusyError,
    Clip,
    Hypothesis,
    parse_language,
)

SERVED_MODEL = "cohere"
MAX_WAV_BYTES = MAX_SAMPLES * 2 + 65_536
ALLOWED_FIELDS = frozenset({"file", "model", "language", "response_format"})


class WorkerEngine(Protocol):
    def warmup(self) -> None: ...
    def transcribe_batch(self, clips: list[Clip]) -> list[Hypothesis]: ...
    def device_info(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class WorkerSettings:
    accelerator: str = "iluvatar"
    api_key: str = field(default="", repr=False)
    host: str = "0.0.0.0"
    port: int = 8000
    max_batch_size: int = 8
    batch_window_ms: float = 8.0
    max_queue: int = 64
    verify_checksums: bool = True

    def __post_init__(self) -> None:
        if self.max_batch_size < 1:
            raise ValueError("WORKER_MAX_BATCH_SIZE must be >= 1")
        if self.batch_window_ms < 0:
            raise ValueError("WORKER_BATCH_WINDOW_MS must be >= 0")
        if self.max_queue < 1:
            raise ValueError("WORKER_MAX_QUEUE must be >= 1")
        if not 0 < self.port <= 65535:
            raise ValueError("Invalid WORKER_PORT")

    @classmethod
    def from_env(cls, default_accelerator: str = "iluvatar") -> WorkerSettings:
        return cls(
            accelerator=os.getenv("WORKER_ACCELERATOR", default_accelerator).strip().lower(),
            api_key=os.getenv("VLLM_API_KEY", "").strip(),
            host=os.getenv("WORKER_HOST", "0.0.0.0").strip(),
            port=int(os.getenv("WORKER_PORT", "8000")),
            max_batch_size=int(os.getenv("WORKER_MAX_BATCH_SIZE", "8")),
            batch_window_ms=float(os.getenv("WORKER_BATCH_WINDOW_MS", "8.0")),
            max_queue=int(os.getenv("WORKER_MAX_QUEUE", "64")),
            verify_checksums=os.getenv("WORKER_VERIFY_MODEL", "1").strip()
            not in ("0", "false", "no"),
        )


def _decode_strict_pcm16_wav(raw: bytes) -> np.ndarray:
    if not raw:
        raise ValueError("Empty audio upload")
    if len(raw) > MAX_WAV_BYTES:
        raise ValueError("WAV clip exceeds 30s limit")
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            if (
                wf.getcomptype() != "NONE"
                or wf.getnchannels() != 1
                or wf.getsampwidth() != 2
                or wf.getframerate() != RATE
            ):
                raise ValueError("Worker requires uncompressed 16 kHz mono PCM16 WAV")
            nframes = wf.getnframes()
            if nframes <= 0 or nframes > MAX_SAMPLES:
                raise ValueError(f"Clip frame count {nframes} outside 1..{MAX_SAMPLES}")
            pcm_bytes = wf.readframes(nframes)
    except (wave.Error, EOFError) as exc:
        raise ValueError("Malformed WAV payload") from exc

    if len(pcm_bytes) != nframes * 2:
        raise ValueError("Truncated WAV frames")
    pcm = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
    if not np.all(np.isfinite(pcm)):
        raise ValueError("Non-finite audio samples")
    return pcm


@dataclass
class _PendingClip:
    clip: Clip
    future: asyncio.Future[Hypothesis]


class MicroBatchRunner:
    """Coalesces concurrent clip requests onto one dedicated CoreX owner thread."""

    def __init__(
        self,
        engine_factory: Callable[[], WorkerEngine],
        *,
        max_batch_size: int = 8,
        batch_window_ms: float = 8.0,
        max_queue: int = 64,
    ) -> None:
        self._factory = engine_factory
        self._max_batch_size = max_batch_size
        self._window_s = batch_window_ms / 1000.0
        self._max_queue = max_queue

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-corex")
        self._engine: WorkerEngine | None = None
        self._queue: deque[_PendingClip] = deque()
        self._wakeup = asyncio.Event()
        self._loop_task: asyncio.Task[None] | None = None
        self._next_id = 1
        self._active = 0
        self._closed = False

    @property
    def ready(self) -> bool:
        return self._engine is not None and not self._closed

    @property
    def queued(self) -> int:
        return len(self._queue)

    @property
    def active(self) -> int:
        return self._active

    def device_info(self) -> dict[str, object]:
        return self._engine.device_info() if self._engine is not None else {}

    def _init_on_owner_thread(self) -> WorkerEngine:
        engine = self._factory()
        engine.warmup()
        return engine

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self._engine = await loop.run_in_executor(self._pool, self._init_on_owner_thread)
        self._loop_task = asyncio.create_task(self._run_loop())

    async def close(self) -> None:
        self._closed = True
        if self._loop_task is not None:
            self._loop_task.cancel()
            await asyncio.gather(self._loop_task, return_exceptions=True)
        while self._queue:
            item = self._queue.popleft()
            if not item.future.done():
                item.future.set_exception(BackendError("Worker shutting down"))
        await asyncio.get_running_loop().run_in_executor(
            self._pool, self._clear_engine_on_owner_thread
        )
        self._pool.shutdown(wait=True)

    def _clear_engine_on_owner_thread(self) -> None:
        self._engine = None

    async def submit(self, pcm: np.ndarray, language: str | None) -> Hypothesis:
        if not self.ready:
            raise BackendError("Worker is not ready")
        if len(self._queue) >= self._max_queue:
            raise BusyError("Inference worker queue full")

        clip_id = self._next_id
        self._next_id += 1
        clip = Clip(
            id=clip_id,
            start_sample=0,
            end_sample=len(pcm),
            pcm=pcm,
            language=language,
        )
        fut: asyncio.Future[Hypothesis] = asyncio.get_running_loop().create_future()
        entry = _PendingClip(clip=clip, future=fut)
        self._queue.append(entry)
        self._wakeup.set()
        try:
            return await fut
        finally:
            if fut.cancelled():
                try:
                    self._queue.remove(entry)
                except ValueError:
                    pass

    async def _run_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._closed:
            if not self._queue:
                self._wakeup.clear()
                if not self._queue:
                    await self._wakeup.wait()
            if self._closed:
                break

            if self._window_s > 0 and len(self._queue) < self._max_batch_size:
                deadline = loop.time() + self._window_s
                while len(self._queue) < self._max_batch_size:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        break
                    self._wakeup.clear()
                    if len(self._queue) >= self._max_batch_size:
                        break
                    try:
                        await asyncio.wait_for(self._wakeup.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        break

            batch: list[_PendingClip] = []
            while self._queue and len(batch) < self._max_batch_size:
                item = self._queue.popleft()
                if not item.future.done():
                    batch.append(item)
            if not batch:
                continue

            assert self._engine is not None
            clips = [item.clip for item in batch]
            self._active = len(clips)
            try:
                hyps = await loop.run_in_executor(self._pool, self._engine.transcribe_batch, clips)
                by_id = {h.id: h for h in hyps}
                if len(hyps) != len(clips) or any(c.id not in by_id for c in clips):
                    raise BackendError("Engine returned mismatched batch hypotheses")
                for item in batch:
                    if not item.future.done():
                        item.future.set_result(by_id[item.clip.id])
            except Exception as exc:
                err = exc if isinstance(exc, BackendError) else BackendError(str(exc))
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(err)
            finally:
                self._active = 0


def _default_engine_factory(settings: WorkerSettings) -> Callable[[], WorkerEngine]:
    def _build() -> WorkerEngine:
        if settings.accelerator == "iluvatar":
            from worker.iluvatar import build_iluvatar_engine

            return build_iluvatar_engine(
                max_batch_size=settings.max_batch_size,
                verify_checksums=settings.verify_checksums,
            )
        raise ValueError(f"Unsupported WORKER_ACCELERATOR={settings.accelerator!r}")

    return _build


def create_worker_app(
    settings: WorkerSettings | None = None,
    *,
    engine_factory: Callable[[], WorkerEngine] | None = None,
) -> FastAPI:
    cfg = settings or WorkerSettings.from_env()
    factory = engine_factory or _default_engine_factory(cfg)

    @asynccontextmanager
    async def lifespan(api: FastAPI):
        runner = MicroBatchRunner(
            factory,
            max_batch_size=cfg.max_batch_size,
            batch_window_ms=cfg.batch_window_ms,
            max_queue=cfg.max_queue,
        )
        api.state.runner = runner
        await runner.start()
        try:
            yield
        finally:
            await runner.close()

    api = FastAPI(title="AsrServe Cohere Worker", docs_url=None, redoc_url=None, lifespan=lifespan)
    api.state.settings = cfg

    def verify_key(request: Request) -> None:
        expected = request.app.state.settings.api_key
        if not expected:
            return
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not compare_digest(
            token.strip().encode(), expected.encode()
        ):
            raise HTTPException(401, "Invalid or missing bearer token")

    @api.get("/health")
    async def health(request: Request):
        runner: MicroBatchRunner = request.app.state.runner
        ok = runner.ready
        return JSONResponse(
            {
                "status": "ok" if ok else "starting",
                "model": SERVED_MODEL,
                "accelerator": cfg.accelerator,
                "queued": runner.queued,
                "active": runner.active,
                **runner.device_info(),
            },
            status_code=200 if ok else 503,
        )

    @api.post("/v1/audio/transcriptions", dependencies=[Depends(verify_key)])
    async def transcriptions(request: Request):
        form = await request.form()
        try:
            keys = [k for k, _ in form.multi_items()]
            if len(keys) != len(set(keys)):
                raise HTTPException(400, "Duplicate multipart fields")
            unknown = set(keys) - ALLOWED_FIELDS
            if unknown:
                raise HTTPException(400, f"Unsupported field(s): {', '.join(sorted(unknown))}")

            model = form.get("model")
            if model != SERVED_MODEL:
                raise HTTPException(400, f"Expected model={SERVED_MODEL!r}")

            fmt = form.get("response_format", "json")
            if fmt != "json":
                raise HTTPException(400, "Internal worker only supports response_format='json'")

            lang_raw = form.get("language")
            if lang_raw is not None and not isinstance(lang_raw, str):
                raise HTTPException(400, "Invalid language field")
            try:
                language = parse_language(lang_raw)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise HTTPException(400, "Missing audio file")
            raw = await upload.read(MAX_WAV_BYTES + 1)
            try:
                pcm = _decode_strict_pcm16_wav(raw)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        finally:
            await form.close()

        runner: MicroBatchRunner = request.app.state.runner
        try:
            hyp = await runner.submit(pcm, language)
        except BusyError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=429)
        except BackendError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=502)

        return {"text": hyp.text, "finish_reason": hyp.finish_reason}

    return api


def main() -> None:
    cfg = WorkerSettings.from_env()
    uvicorn.run(
        create_worker_app(cfg),
        host=cfg.host,
        port=cfg.port,
        workers=1,
        access_log=False,
    )


if __name__ == "__main__":
    main()
