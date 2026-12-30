"""One gateway, one backend. Loading a model is a lifespan operation, never an import."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.requests import ClientDisconnect

from app import __version__
from app.api import files, openai_realtime, stream
from app.api.security import authorize
from app.backends.protocol import MODEL, Backend, BackendError, BusyError
from app.config import Settings
from app.core.scheduler import Scheduler
from app.diarization.protocol import Diarizer, DiarizerError

STATIC = Path(__file__).with_name("static")


def make_backend(settings: Settings) -> Backend:
    if settings.backend == "mlx":
        from app.backends.mlx import MlxBackend

        return MlxBackend()
    from app.backends.vllm_http import VllmBackend

    return VllmBackend(
        settings.vllm_url,
        settings.vllm_api_key,
        max_concurrency=settings.vllm_max_concurrency,
    )


def make_diarizer(settings: Settings) -> Diarizer | None:
    if not settings.diarizer_model_dir:
        return None
    from app.diarization.local import LocalDiarizer

    return LocalDiarizer(
        settings.diarizer_model_dir,
        device=settings.diarizer_device,
        attn_impl=settings.diarizer_attn_impl,
        streaming_mode=settings.diarizer_streaming_mode,
        cpu_threads=settings.diarizer_cpu_threads,
        max_concurrency=settings.diarizer_max_concurrency,
    )


def create_app(
    settings: Settings | None = None,
    *,
    backend: Backend | None = None,
    diarizer: Diarizer | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    local = settings.backend == "mlx"

    @asynccontextmanager
    async def lifespan(api: FastAPI):
        model = backend if backend is not None else make_backend(settings)
        active_diarizer = diarizer if diarizer is not None else make_diarizer(settings)
        scheduler = Scheduler(
            model,
            workers=1 if local else settings.scheduler_workers,
            capacity=32 if local else settings.scheduler_capacity,
            interruptible=not local,
        )
        api.state.scheduler = scheduler
        api.state.diarizer = active_diarizer
        api.state.file_slots = asyncio.Semaphore(2 if local else settings.file_slots)
        api.state.stream_slots = asyncio.Semaphore(1 if local else settings.stream_slots)
        try:
            await model.start()
            if active_diarizer is not None:
                await active_diarizer.start()
            scheduler.start()
            yield
        finally:
            await scheduler.close()
            if active_diarizer is not None:
                await active_diarizer.close()
            await model.close()

    api = FastAPI(
        title="AsrServe", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None
    )
    api.state.settings = settings
    for module in (files, stream, openai_realtime):
        api.include_router(module.router)

    @api.exception_handler(BusyError)
    async def busy(request: Request, exc: BusyError):
        return JSONResponse(
            {"detail": "Service busy; retry shortly"}, 429, headers={"Retry-After": "1"}
        )

    @api.exception_handler(BackendError)
    async def failed(request: Request, exc: BackendError):
        # Do not expose upstream response bodies, keys or file paths.
        return JSONResponse(
            {"detail": "Decode failed or was truncated; no partial result returned"}, 502
        )

    @api.exception_handler(DiarizerError)
    async def diarizer_failed(request: Request, exc: DiarizerError):
        return JSONResponse({"detail": "Speaker diarization failed"}, 502)

    @api.exception_handler(ClientDisconnect)
    async def disconnected(request: Request, exc: ClientDisconnect):
        return JSONResponse({"detail": "Client disconnected"}, 499)

    @api.get("/health", dependencies=[Depends(authorize)])
    async def health():
        scheduler = api.state.scheduler
        ready = await scheduler.backend.healthy()
        active_diarizer = getattr(api.state, "diarizer", None)
        diarizer_ready = await active_diarizer.healthy() if active_diarizer is not None else False
        return JSONResponse(
            {
                "ready": ready,
                "version": __version__,
                "model": MODEL,
                "backend": settings.backend,
                "queued": scheduler.pending,
                "active": scheduler.active,
                "diarization": {
                    "enabled": active_diarizer is not None,
                    "ready": diarizer_ready,
                },
            },
            status_code=200 if ready else 503,
        )

    @api.get("/v1/models", dependencies=[Depends(authorize)])
    async def models():
        return {
            "object": "list",
            "data": [{"object": "model", "id": MODEL, "owned_by": "CohereLabs", "created": 0}],
        }

    @api.get("/realtime", include_in_schema=False)
    async def page():
        return FileResponse(STATIC / "realtime.html", headers={"Cache-Control": "no-store"})

    @api.get("/realtime/recorder.js", include_in_schema=False)
    async def recorder():
        return FileResponse(STATIC / "recorder.js", media_type="text/javascript")

    return api


app = create_app()
