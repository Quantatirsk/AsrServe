"""Native AsrServe WebSocket streaming endpoint (WS /v1/stream)."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.security import check_socket
from app.backends.protocol import RATE, BackendError, BusyError, parse_language
from app.realtime import (
    DoneEvent,
    ErrorEvent,
    OverloadError,
    RealtimeConfig,
    RealtimeSession,
    StreamProtocolError,
    pcm16_bytes_to_float32,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Realtime Stream"])

HANDSHAKE_TIMEOUT_S = 10.0
RECEIVE_TIMEOUT_S = 30.0
SEND_TIMEOUT_S = 5.0
MAX_HANDSHAKE_BYTES = 4096
MAX_FRAME_BYTES = RATE * 2 * 10  # Up to 10 s of 16 kHz PCM16 per WS frame.

_ALLOWED_HANDSHAKE_KEYS = frozenset({"language", "api_key", "enable_speaker_diarization"})
_UNSUPPORTED_KEYS = frozenset(
    {
        "context",
        "prompt",
        "hotwords",
        "keywords",
        "temperature",
        "languages",
        "timestamp_granularities",
        "word_timestamps",
        "alignment_mode",
        "model",
    }
)


def _parse_handshake(raw: str) -> tuple[str | None, str | None, bool | None]:
    if len(raw.encode("utf-8")) > MAX_HANDSHAKE_BYTES:
        raise StreamProtocolError("invalid_config", "Handshake message exceeds size limit")
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise StreamProtocolError(
            "invalid_config", "Handshake must be a valid JSON object"
        ) from exc

    if not isinstance(payload, dict):
        raise StreamProtocolError(
            "invalid_config",
            "Handshake must be a JSON object ({} or {language, api_key, enable_speaker_diarization})",
        )

    unknown = sorted(set(payload.keys()) - _ALLOWED_HANDSHAKE_KEYS)
    if unknown:
        removed = [k for k in unknown if k in _UNSUPPORTED_KEYS]
        hint = " Prompts, hotwords and word alignment options are not supported." if removed else ""
        raise StreamProtocolError(
            "invalid_config",
            f"Unsupported handshake field(s): {', '.join(unknown)}. "
            f"Only optional 'language', 'api_key' and 'enable_speaker_diarization' are accepted.{hint}",
        )

    raw_api_key = payload.get("api_key")
    if raw_api_key is not None and not isinstance(raw_api_key, str):
        raise StreamProtocolError("invalid_config", "'api_key' must be a string or null")

    raw_language = payload.get("language")
    if raw_language is not None and not isinstance(raw_language, str):
        raise StreamProtocolError("invalid_config", "'language' must be a string or null")

    raw_diarization = payload.get("enable_speaker_diarization")
    if raw_diarization is not None and not isinstance(raw_diarization, bool):
        raise StreamProtocolError(
            "invalid_config", "'enable_speaker_diarization' must be a boolean or null"
        )

    try:
        language = parse_language(raw_language)
    except ValueError as exc:
        raise StreamProtocolError("invalid_config", str(exc)) from exc

    return language, raw_api_key, raw_diarization


async def _try_acquire_slot(sem: asyncio.Semaphore | None) -> bool:
    if sem is None:
        return True
    if sem.locked():
        return False
    await sem.acquire()
    return True


async def _send_error(ws: WebSocket, code: str, message: str) -> None:
    with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
        await asyncio.wait_for(
            ws.send_json({"type": "error", "code": code, "message": message}),
            SEND_TIMEOUT_S,
        )


@router.websocket("/v1/stream")
async def stream(ws: WebSocket) -> None:
    await ws.accept()

    stream_slots: asyncio.Semaphore | None = getattr(ws.app.state, "stream_slots", None)
    slot_acquired = False
    session: RealtimeSession | None = None
    error_sent = False
    close_code = 1000

    try:
        # 1. Read and validate handshake before checking authentication.
        first = await asyncio.wait_for(ws.receive(), HANDSHAKE_TIMEOUT_S)
        if first["type"] == "websocket.disconnect":
            return
        text = first.get("text")
        if text is None:
            raise StreamProtocolError(
                "invalid_config",
                "First message must be a JSON handshake ({} or {language, api_key})",
            )
        language, api_key, want_diarization = _parse_handshake(text)

        # 2. Authenticate via host-provided synchronous check_socket.
        try:
            check_socket(ws, api_key=api_key)
        except ValueError as exc:
            close_code = 1008
            await _send_error(ws, "unauthorized", str(exc) or "Authentication failed")
            error_sent = True
            return

        if ws.query_params:
            raise StreamProtocolError(
                "invalid_config", "Send language and credentials in the handshake, not the URL"
            )

        # 3. Enforce concurrency limit via stream_slots semaphore.
        if not await _try_acquire_slot(stream_slots):
            close_code = 1013
            await _send_error(ws, "busy", "Too many concurrent realtime streams")
            error_sent = True
            return
        slot_acquired = stream_slots is not None

        scheduler = getattr(ws.app.state, "scheduler", None)
        if scheduler is None:
            raise BackendError("Inference scheduler is not configured")

        app_diarizer = getattr(ws.app.state, "diarizer", None)
        active_diarizer = (
            app_diarizer if (app_diarizer is not None and want_diarization is not False) else None
        )

        config: RealtimeConfig | None = getattr(ws.app.state, "realtime_config", None)
        session = RealtimeSession(
            scheduler,
            language=language,
            config=config,
            diarizer=active_diarizer,
        )

        # 4. Signal readiness.
        await asyncio.wait_for(
            ws.send_json(
                {
                    "type": "ready",
                    "sample_rate": RATE,
                    "diarization": active_diarizer is not None,
                }
            ),
            SEND_TIMEOUT_S,
        )

        async def receiver() -> bool:
            assert session is not None
            ended = False
            while True:
                message = await asyncio.wait_for(ws.receive(), RECEIVE_TIMEOUT_S)
                if message["type"] == "websocket.disconnect":
                    return False
                if ended:
                    raise StreamProtocolError(
                        "session_finished", "No messages are allowed after 'end'"
                    )
                data = message.get("bytes")
                if data is not None:
                    if not data or len(data) % 2 != 0 or len(data) > MAX_FRAME_BYTES:
                        raise StreamProtocolError(
                            "invalid_audio",
                            "Expected non-empty 16 kHz mono little-endian PCM16 frames",
                        )
                    await session.push_audio(pcm16_bytes_to_float32(data))
                    continue

                msg_text = message.get("text")
                if msg_text == "end":
                    ended = True
                    await session.finish_turn()
                    return True

                raise StreamProtocolError(
                    "invalid_message",
                    "Send 16 kHz PCM16 binary frames or the text 'end'",
                )

        async def sender() -> None:
            nonlocal error_sent
            assert session is not None
            while True:
                event = await session.next_event()
                if isinstance(event, ErrorEvent):
                    await asyncio.wait_for(ws.send_json(event.to_native_dict()), SEND_TIMEOUT_S)
                    error_sent = True
                    return
                await asyncio.wait_for(ws.send_json(event.to_native_dict()), SEND_TIMEOUT_S)
                if isinstance(event, DoneEvent):
                    return

        recv_task = asyncio.create_task(receiver())
        send_task = asyncio.create_task(sender())
        try:
            done, _ = await asyncio.wait(
                {recv_task, send_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if recv_task in done:
                exc = recv_task.exception()
                if exc is not None:
                    send_task.cancel()
                    await asyncio.gather(send_task, return_exceptions=True)
                    raise exc
                if recv_task.result():
                    # Client sent 'end'; wait for sender to emit DoneEvent.
                    await asyncio.wait_for(send_task, RECEIVE_TIMEOUT_S)
                else:
                    # Client disconnected cleanly before 'end'.
                    send_task.cancel()
                    await asyncio.gather(send_task, return_exceptions=True)
            else:
                # Sender finished first (DoneEvent, ErrorEvent, or send failure).
                exc = send_task.exception()
                recv_task.cancel()
                await asyncio.gather(recv_task, return_exceptions=True)
                if exc is not None:
                    raise exc
        finally:
            for task in (recv_task, send_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(recv_task, send_task, return_exceptions=True)

    except WebSocketDisconnect:
        pass
    except StreamProtocolError as exc:
        close_code = 1008
        if not error_sent:
            await _send_error(ws, exc.code, str(exc))
            error_sent = True
    except (BusyError, OverloadError) as exc:
        close_code = 1013
        if not error_sent:
            await _send_error(ws, "busy", str(exc) or "Service overloaded")
            error_sent = True
    except BackendError as exc:
        close_code = 1011
        if not error_sent:
            await _send_error(ws, "backend_error", str(exc) or "Transcription backend failed")
            error_sent = True
    except TimeoutError:
        close_code = 1008
        if not error_sent:
            await _send_error(ws, "session_timeout", "Session timed out")
            error_sent = True
    except Exception:
        logger.exception("Unhandled error in /v1/stream")
        close_code = 1011
        if not error_sent:
            await _send_error(ws, "stream_failed", "Realtime transcription failed")
            error_sent = True
    finally:
        try:
            if session is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(session.close(), 5.0)
        finally:
            if slot_acquired and stream_slots is not None:
                stream_slots.release()
                slot_acquired = False
        with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
            await asyncio.wait_for(ws.close(code=close_code), 2.0)
