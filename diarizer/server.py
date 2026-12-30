"""Internal HTTP + WebSocket server for CPU Nemotron-3-Diarization."""

from __future__ import annotations

import asyncio
import hmac
import io
import json
import logging
import os
import wave
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from diarizer.assets import DEFAULT_MODEL_DIR, MAX_STREAM_SECONDS, SAMPLE_RATE, SpeakerSpan

logger = logging.getLogger(__name__)

MAX_PCM_BYTES = MAX_STREAM_SECONDS * SAMPLE_RATE * 2 + 4096
MAX_WS_FRAME_BYTES = SAMPLE_RATE * 2 * 10  # Up to 10 s of 16 kHz PCM16 per WS frame.
RECEIVE_TIMEOUT_S = 60.0
SEND_TIMEOUT_S = 5.0


class DiarizerStreamSessionProtocol(Protocol):
    def feed(self, pcm: np.ndarray) -> None: ...
    def track(self, segment_id: int, start_sample: int, end_sample: int) -> None: ...
    def advance(self) -> list[tuple[int, str | None]]: ...
    def ready(self) -> list[tuple[int, str | None]]: ...
    def finish(self) -> list[tuple[int, str | None]]: ...


class DiarizerEngineProtocol(Protocol):
    def diarize_pcm(self, pcm: np.ndarray) -> list[SpeakerSpan]: ...
    def create_stream(self) -> DiarizerStreamSessionProtocol: ...


@dataclass(frozen=True)
class DiarizerServerConfig:
    model_dir: str = str(DEFAULT_MODEL_DIR)
    device: str = "cpu"
    attn_impl: str = "sdpa"
    streaming_mode: str = "low_latency"
    cpu_threads: int | None = None
    api_key: str = ""
    host: str = "0.0.0.0"
    port: int = 8001
    max_offline_concurrency: int = 2
    max_streams: int = 8

    @classmethod
    def from_env(cls) -> DiarizerServerConfig:
        raw_threads = os.getenv("DIARIZER_CPU_THREADS", os.getenv("OMP_NUM_THREADS", "")).strip()
        threads = int(raw_threads) if raw_threads else None
        return cls(
            model_dir=os.getenv("DIARIZER_MODEL_DIR", str(DEFAULT_MODEL_DIR)).strip(),
            device=os.getenv("DIARIZER_DEVICE", "cpu").strip() or "cpu",
            attn_impl=os.getenv("DIARIZER_ATTN_IMPL", "sdpa").strip() or "sdpa",
            streaming_mode=os.getenv("DIARIZER_STREAMING_MODE", "low_latency").strip()
            or "low_latency",
            cpu_threads=threads,
            api_key=os.getenv("DIARIZER_API_KEY", "").strip(),
            host=os.getenv("DIARIZER_HOST", "0.0.0.0").strip() or "0.0.0.0",
            port=int(os.getenv("DIARIZER_PORT", "8001")),
            max_offline_concurrency=max(1, int(os.getenv("DIARIZER_MAX_OFFLINE_CONCURRENCY", "2"))),
            max_streams=max(1, int(os.getenv("DIARIZER_MAX_STREAMS", "8"))),
        )


def _check_bearer(header_value: str | None, expected_key: str) -> bool:
    if not expected_key:
        return True
    if not header_value:
        return False
    scheme, _, token = header_value.partition(" ")
    if scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(token.strip(), expected_key)


def _decode_pcm16_wav_or_raw(payload: bytes, content_type: str) -> np.ndarray:
    if not payload:
        return np.empty(0, dtype=np.float32)
    if len(payload) > MAX_PCM_BYTES:
        raise HTTPException(413, "Audio payload exceeds maximum duration")

    ct = content_type.split(";")[0].strip().lower()
    if ct in ("audio/wav", "audio/x-wav") or payload[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(payload), "rb") as wf:
                if (
                    wf.getnchannels() != 1
                    or wf.getsampwidth() != 2
                    or wf.getframerate() != SAMPLE_RATE
                ):
                    raise HTTPException(400, "Diarizer requires 16 kHz mono 16-bit PCM WAV audio")
                raw = wf.readframes(wf.getnframes())
        except HTTPException:
            raise
        except wave.Error as exc:
            raise HTTPException(400, f"Invalid WAV audio: {exc}") from exc
    else:
        if len(payload) % 2 != 0:
            raise HTTPException(400, "Raw PCM16 audio must have an even byte length")
        raw = payload

    if len(raw) > MAX_STREAM_SECONDS * SAMPLE_RATE * 2:
        raise HTTPException(413, "Audio exceeds maximum 3600 second duration")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def create_diarizer_app(
    config: DiarizerServerConfig | None = None,
    *,
    engine: DiarizerEngineProtocol | None = None,
) -> FastAPI:
    cfg = config or DiarizerServerConfig.from_env()

    @asynccontextmanager
    async def lifespan(api: FastAPI):
        if engine is not None:
            loaded: Any = engine
        else:
            from diarizer.nemotron import NemotronDiarizerEngine

            loaded = await asyncio.to_thread(
                NemotronDiarizerEngine,
                cfg.model_dir,
                device=cfg.device,
                attn_impl=cfg.attn_impl,
                streaming_mode=cfg.streaming_mode,
                num_threads=cfg.cpu_threads,
            )
        api.state.engine = loaded
        api.state.offline_sem = asyncio.Semaphore(cfg.max_offline_concurrency)
        api.state.stream_sem = asyncio.Semaphore(cfg.max_streams)
        api.state.active_offline = 0
        api.state.active_streams = 0
        yield

    api = FastAPI(title="AsrServe Diarizer", lifespan=lifespan, docs_url=None, redoc_url=None)
    api.state.config = cfg

    @api.get("/health")
    async def health(request: Request):
        if not _check_bearer(request.headers.get("authorization"), cfg.api_key):
            raise HTTPException(401, "Unauthorized")
        ready = getattr(api.state, "engine", None) is not None
        return JSONResponse(
            {
                "status": "ok" if ready else "loading",
                "model": "nemotron-3-diarization",
                "device": cfg.device,
                "streaming_mode": cfg.streaming_mode,
                "active_offline": getattr(api.state, "active_offline", 0),
                "active_streams": getattr(api.state, "active_streams", 0),
            },
            status_code=200 if ready else 503,
        )

    @api.post("/v1/diarize")
    async def diarize(request: Request):
        if not _check_bearer(request.headers.get("authorization"), cfg.api_key):
            raise HTTPException(401, "Unauthorized")
        sem: asyncio.Semaphore = api.state.offline_sem
        if sem.locked():
            return JSONResponse({"detail": "Diarizer busy"}, status_code=429)

        content_type = request.headers.get("content-type", "")
        if content_type.split(";")[0].strip().lower() == "multipart/form-data":
            form = await request.form()
            try:
                upload = form.get("file")
                if upload is None or not hasattr(upload, "read"):
                    raise HTTPException(400, "Missing multipart file field")
                body = await upload.read()
                pcm = _decode_pcm16_wav_or_raw(body, getattr(upload, "content_type", "") or "")
            finally:
                await form.close()
        else:
            body = await request.body()
            pcm = _decode_pcm16_wav_or_raw(body, content_type)

        async with sem:
            api.state.active_offline += 1
            try:
                spans = await asyncio.to_thread(api.state.engine.diarize_pcm, pcm)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            finally:
                api.state.active_offline -= 1

        return {
            "sample_rate": SAMPLE_RATE,
            "num_samples": len(pcm),
            "duration": round(len(pcm) / SAMPLE_RATE, 4),
            "segments": [
                {
                    "start_sample": span.start_sample,
                    "end_sample": span.end_sample,
                    "speaker": span.speaker,
                    "confidence": span.confidence,
                }
                for span in spans
            ],
        }

    @api.websocket("/v1/diarize/stream")
    async def diarize_stream(ws: WebSocket):
        await ws.accept()
        if not _check_bearer(ws.headers.get("authorization"), cfg.api_key):
            with suppress(Exception):
                await ws.send_json(
                    {"type": "error", "code": "unauthorized", "message": "Unauthorized"}
                )
            with suppress(Exception):
                await ws.close(code=1008)
            return

        sem: asyncio.Semaphore = api.state.stream_sem
        if sem.locked():
            with suppress(Exception):
                await ws.send_json({"type": "error", "code": "busy", "message": "Too many streams"})
            with suppress(Exception):
                await ws.close(code=1013)
            return

        await sem.acquire()
        api.state.active_streams += 1
        close_code = 1000
        try:
            session = api.state.engine.create_stream()
            await asyncio.wait_for(
                ws.send_json({"type": "ready", "sample_rate": SAMPLE_RATE}),
                SEND_TIMEOUT_S,
            )

            while True:
                msg = await asyncio.wait_for(ws.receive(), RECEIVE_TIMEOUT_S)
                if msg["type"] == "websocket.disconnect":
                    return

                data = msg.get("bytes")
                if data is not None:
                    if not data or len(data) % 2 != 0 or len(data) > MAX_WS_FRAME_BYTES:
                        close_code = 1008
                        await ws.send_json(
                            {"type": "error", "code": "invalid_audio", "message": "Invalid PCM16"}
                        )
                        return
                    pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                    session.feed(pcm)
                    ready_labels = await asyncio.to_thread(session.advance)
                    for seg_id, speaker in ready_labels:
                        await asyncio.wait_for(
                            ws.send_json({"type": "speaker", "id": seg_id, "speaker": speaker}),
                            SEND_TIMEOUT_S,
                        )
                    continue

                raw_text = msg.get("text")
                if raw_text is None:
                    continue
                try:
                    cmd = json.loads(raw_text)
                except ValueError:
                    close_code = 1008
                    await ws.send_json(
                        {"type": "error", "code": "invalid_message", "message": "Expected JSON"}
                    )
                    return

                msg_type = cmd.get("type") if isinstance(cmd, dict) else None
                if msg_type == "track":
                    seg_id = cmd.get("id")
                    start_s = cmd.get("start_sample")
                    end_s = cmd.get("end_sample")
                    if (
                        not isinstance(seg_id, int)
                        or isinstance(seg_id, bool)
                        or not isinstance(start_s, int)
                        or not isinstance(end_s, int)
                    ):
                        close_code = 1008
                        await ws.send_json(
                            {
                                "type": "error",
                                "code": "invalid_message",
                                "message": "Invalid track payload",
                            }
                        )
                        return
                    session.track(seg_id, start_s, end_s)
                    for ready_id, speaker in session.ready():
                        await asyncio.wait_for(
                            ws.send_json({"type": "speaker", "id": ready_id, "speaker": speaker}),
                            SEND_TIMEOUT_S,
                        )
                elif msg_type == "end":
                    final_labels = await asyncio.to_thread(session.finish)
                    for seg_id, speaker in final_labels:
                        await asyncio.wait_for(
                            ws.send_json({"type": "speaker", "id": seg_id, "speaker": speaker}),
                            SEND_TIMEOUT_S,
                        )
                    await asyncio.wait_for(ws.send_json({"type": "done"}), SEND_TIMEOUT_S)
                    return
                else:
                    close_code = 1008
                    await ws.send_json(
                        {
                            "type": "error",
                            "code": "invalid_message",
                            "message": f"Unknown command: {msg_type!r}",
                        }
                    )
                    return
        except WebSocketDisconnect:
            pass
        except TimeoutError:
            close_code = 1008
        except Exception:
            logger.exception("Unhandled error in /v1/diarize/stream")
            close_code = 1011
            with suppress(Exception):
                await ws.send_json(
                    {"type": "error", "code": "diarizer_failed", "message": "Diarizer failed"}
                )
        finally:
            api.state.active_streams -= 1
            sem.release()
            with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
                await asyncio.wait_for(ws.close(code=close_code), 2.0)

    return api


def main() -> None:
    import uvicorn

    cfg = DiarizerServerConfig.from_env()
    uvicorn.run(
        create_diarizer_app(cfg),
        host=cfg.host,
        port=cfg.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
