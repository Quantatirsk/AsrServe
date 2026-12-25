"""Minimal OpenAI Realtime transcription adapter (WS /v1/realtime?intent=transcription)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import uuid
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import soxr
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.security import check_socket
from app.backends.protocol import (
    MODEL,
    RATE,
    BackendError,
    BusyError,
    parse_language,
)
from app.realtime import (
    DoneEvent,
    ErrorEvent,
    FinalEvent,
    OverloadError,
    RealtimeConfig,
    RealtimeSession,
    join_delta,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["OpenAI Realtime"])

OPENAI_SAMPLE_RATE = 24_000
MAX_APPEND_BYTES = OPENAI_SAMPLE_RATE * 2 * 10  # 10 s at 24 kHz PCM16.
MAX_EVENT_BYTES = (MAX_APPEND_BYTES + 2) // 3 * 4 + 4096
RECEIVE_TIMEOUT_S = 30.0
SEND_TIMEOUT_S = 5.0
COMMIT_TIMEOUT_S = 60.0

DELTA_EVENT = "conversation.item.input_audio_transcription.delta"
COMPLETED_EVENT = "conversation.item.input_audio_transcription.completed"
FAILED_EVENT = "conversation.item.input_audio_transcription.failed"

_REMOVED_TRANSCRIPTION_KEYS = frozenset(
    {"prompt", "hotwords", "keywords", "languages", "temperature"}
)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


class _ClientError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        fatal: bool = False,
        error_type: str = "invalid_request_error",
    ):
        super().__init__(message)
        self.code = code
        self.fatal = fatal
        self.error_type = error_type


class PCMResampler:
    """Continuous streaming PCM16 -> 16 kHz float32 resampler using soxr."""

    def __init__(self, rate: int):
        if rate not in (RATE, OPENAI_SAMPLE_RATE):
            raise ValueError("Only 16000 Hz or 24000 Hz PCM16 input is supported")
        self.rate = rate
        self.stream = soxr.ResampleStream(rate, RATE, 1, dtype="float32") if rate != RATE else None

    def push(self, data: bytes, *, final: bool = False) -> np.ndarray:
        if len(data) % 2 != 0:
            raise ValueError("PCM16 payload must contain complete 16-bit samples")
        if data:
            audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        else:
            audio = np.empty(0, dtype=np.float32)
        if self.stream is None:
            return audio
        output = self.stream.resample_chunk(audio, last=final)
        return np.clip(output, -1.0, 1.0).astype(np.float32, copy=False)


@dataclass(frozen=True)
class TranscriptionSessionConfig:
    rate: Literal[16000, 24000] = OPENAI_SAMPLE_RATE
    language: str | None = None
    model: str = MODEL

    def update(self, data: dict) -> TranscriptionSessionConfig:
        """Validate and apply partial updates atomically."""
        if not isinstance(data, dict):
            raise ValueError("session must be an object")

        raw = dict(data)
        flat_keys = {"input_audio_format", "input_audio_transcription", "turn_detection"}
        if flat_keys.intersection(raw):
            if "audio" in raw:
                raise ValueError("Use nested 'audio' or flat audio fields, not both")
            audio_input: dict = {}
            if "input_audio_format" in raw:
                fmt = raw.pop("input_audio_format")
                if fmt != "pcm16":
                    raise ValueError("Only 'pcm16' input_audio_format is supported")
                audio_input["format"] = {
                    "type": "audio/pcm",
                    "rate": OPENAI_SAMPLE_RATE,
                }
            if "input_audio_transcription" in raw:
                audio_input["transcription"] = raw.pop("input_audio_transcription")
            if "turn_detection" in raw:
                audio_input["turn_detection"] = raw.pop("turn_detection")
            raw["audio"] = {"input": audio_input}

        allowed_top = {"type", "audio", "include"}
        extra_top = sorted(set(raw.keys()) - allowed_top)
        if extra_top:
            raise ValueError(f"Unsupported session field(s): {', '.join(extra_top)}")

        if "type" in raw and raw["type"] != "transcription":
            raise ValueError("Only session type 'transcription' is supported")

        if "include" in raw:
            inc = raw["include"]
            if not isinstance(inc, list) or len(inc) > 0:
                raise ValueError("Non-empty 'include' options are not supported")

        new_rate = self.rate
        new_language = self.language

        if "audio" in raw:
            audio = raw["audio"]
            if not isinstance(audio, dict):
                raise ValueError("'audio' must be an object")
            extra_audio = sorted(set(audio.keys()) - {"input"})
            if extra_audio:
                raise ValueError(f"Unsupported audio field(s): {', '.join(extra_audio)}")
            if "input" in audio:
                inp = audio["input"]
                if not isinstance(inp, dict):
                    raise ValueError("'audio.input' must be an object")
                allowed_inp = {
                    "format",
                    "transcription",
                    "turn_detection",
                    "noise_reduction",
                }
                extra_inp = sorted(set(inp.keys()) - allowed_inp)
                if extra_inp:
                    raise ValueError(f"Unsupported audio.input field(s): {', '.join(extra_inp)}")
                if "turn_detection" in inp and inp["turn_detection"] is not None:
                    raise ValueError(
                        "Only turn_detection=null is supported; client owns commit/clear boundaries"
                    )
                if "noise_reduction" in inp and inp["noise_reduction"] is not None:
                    raise ValueError("noise_reduction is not supported")

                if "format" in inp:
                    fmt = inp["format"]
                    if not isinstance(fmt, dict):
                        raise ValueError("'audio.input.format' must be an object")
                    extra_fmt = sorted(set(fmt.keys()) - {"type", "rate"})
                    if extra_fmt:
                        raise ValueError(f"Unsupported format field(s): {', '.join(extra_fmt)}")
                    if "type" in fmt and fmt["type"] != "audio/pcm":
                        raise ValueError("Only 'audio/pcm' format is supported")
                    if "rate" in fmt:
                        rate_val = fmt["rate"]
                        if type(rate_val) is not int or rate_val not in (
                            RATE,
                            OPENAI_SAMPLE_RATE,
                        ):
                            raise ValueError("audio.input.format.rate must be 24000 or 16000")
                        new_rate = rate_val

                if "transcription" in inp:
                    trans = inp["transcription"]
                    if not isinstance(trans, dict):
                        raise ValueError("'audio.input.transcription' must be an object")
                    allowed_trans = {"model", "language"}
                    extra_trans = sorted(set(trans.keys()) - allowed_trans)
                    if extra_trans:
                        removed = [k for k in extra_trans if k in _REMOVED_TRANSCRIPTION_KEYS]
                        hint = (
                            " Free-form prompts, hotwords, keywords and multi-language "
                            "lists were removed in AsrServe 2.0."
                            if removed
                            else ""
                        )
                        raise ValueError(
                            f"Unsupported transcription field(s): {', '.join(extra_trans)}.{hint}"
                        )
                    if trans.get("model", MODEL) != MODEL:
                        raise ValueError(
                            f"Only model={MODEL} is supported; omit it for the default"
                        )
                    if "language" in trans:
                        lang_val = trans["language"]
                        if lang_val is not None and not isinstance(lang_val, str):
                            raise ValueError("'language' must be a string or null")
                        new_language = parse_language(lang_val)

        return replace(self, rate=new_rate, language=new_language)

    def snapshot(self, session_id: str, *, legacy: bool = False) -> dict:
        transcription = {"model": MODEL, "language": self.language}
        if legacy:
            return {
                "id": session_id,
                "object": "realtime.transcription_session",
                "input_audio_format": "pcm16",
                "input_audio_transcription": transcription,
                "turn_detection": None,
            }
        return {
            "id": session_id,
            "object": "realtime.transcription_session",
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": self.rate},
                    "transcription": transcription,
                    "turn_detection": None,
                    "noise_reduction": None,
                }
            },
            "include": [],
        }


@dataclass
class _Turn:
    generation: int
    item_id: str
    previous_item_id: str | None
    rate: int
    resampler: PCMResampler
    input_samples: int = 0
    text: str = ""
    committed: bool = False
    failed: bool = False
    done: asyncio.Event = field(default_factory=asyncio.Event)


class _OpenAIRealtimeConnection:
    def __init__(
        self,
        ws: WebSocket,
        session: RealtimeSession,
        *,
        legacy: bool,
    ):
        self.ws = ws
        self.session = session
        self.session_id = _new_id("sess")
        self.config = TranscriptionSessionConfig()
        self.legacy = legacy
        self.previous_item_id: str | None = None
        self.turn: _Turn | None = None
        self._send_lock = asyncio.Lock()
        self._failure: asyncio.Future[Exception] = asyncio.get_running_loop().create_future()
        self._failed_error_sent = False

    async def send(self, kind: str, **fields) -> None:
        async with self._send_lock:
            await asyncio.wait_for(
                self.ws.send_json({"type": kind, "event_id": _new_id("event"), **fields}),
                SEND_TIMEOUT_S,
            )

    async def send_error(
        self,
        code: str,
        message: str,
        *,
        event_id: str | None = None,
        param: str | None = None,
        error_type: str = "invalid_request_error",
    ) -> None:
        await self.send(
            "error",
            error={
                "type": error_type,
                "code": code,
                "message": message,
                "param": param,
                "event_id": event_id,
            },
        )

    async def send_item(self, turn: _Turn, kind: str, *, transcript: str | None = None) -> None:
        await self.send(
            kind,
            previous_item_id=turn.previous_item_id,
            item={
                "id": turn.item_id,
                "object": "realtime.item",
                "type": "message",
                "role": "user",
                "status": "completed",
                "content": [{"type": "input_audio", "transcript": transcript}],
            },
        )

    async def _fail_turn(self, turn: _Turn | None, code: str, message: str, exc: Exception) -> None:
        if turn is not None and not turn.failed:
            turn.failed = True
            turn.done.set()
            await self.send(
                FAILED_EVENT,
                item_id=turn.item_id,
                content_index=0,
                error={"type": "server_error", "code": code, "message": message},
            )
        if not self._failure.done():
            self._failure.set_result(exc)

    def _ensure_turn(self) -> _Turn:
        if self.turn is None:
            self.session.set_language(self.config.language)
            self.turn = _Turn(
                generation=self.session.generation,
                item_id=_new_id("item"),
                previous_item_id=self.previous_item_id,
                rate=self.config.rate,
                resampler=PCMResampler(self.config.rate),
            )
        return self.turn

    async def _forward_events(self) -> None:
        while True:
            event = await self.session.next_event()
            turn = self.turn
            if turn is None or event.generation != turn.generation:
                continue

            if isinstance(event, FinalEvent):
                delta = join_delta(turn.text, event.text)
                if delta:
                    turn.text += delta
                    await self.send(
                        DELTA_EVENT,
                        item_id=turn.item_id,
                        content_index=0,
                        delta=delta,
                    )
            elif isinstance(event, DoneEvent):
                if turn.text != event.text:
                    err = BackendError("OpenAI realtime transcript mismatch")
                    await self._fail_turn(turn, "upstream_error", str(err), err)
                    return
                await self.send(
                    COMPLETED_EVENT,
                    item_id=turn.item_id,
                    content_index=0,
                    transcript=turn.text,
                )
                if not self.legacy:
                    await self.send_item(turn, "conversation.item.done", transcript=turn.text)
                turn.done.set()
            elif isinstance(event, ErrorEvent):
                err = _ClientError(
                    event.code,
                    event.message,
                    fatal=True,
                    error_type="server_error",
                )
                await self._fail_turn(turn, event.code, event.message, err)
                return

    async def _dispatch(self, event: dict) -> None:
        kind = event.get("type")
        allowed = {"event_id", "type"}
        if kind in ("session.update", "transcription_session.update"):
            allowed.add("session")
        elif kind == "input_audio_buffer.append":
            allowed.add("audio")
        if set(event) - allowed:
            raise _ClientError(
                "invalid_event",
                "Unexpected event fields; prompts and other ASR options are unsupported",
            )
        if kind in ("session.update", "transcription_session.update"):
            data = event.get("session")
            if not isinstance(data, dict):
                raise _ClientError("invalid_session", "session must be an object")
            try:
                updated = self.config.update(data)
            except ValueError as exc:
                raise _ClientError("invalid_session", str(exc)) from exc

            legacy = self.legacy or kind == "transcription_session.update"
            if legacy and updated.rate != OPENAI_SAMPLE_RATE:
                raise _ClientError(
                    "invalid_session", "Legacy pcm16 sessions require 24000 Hz audio"
                )
            if self.turn is not None and legacy != self.legacy:
                raise _ClientError(
                    "invalid_session",
                    "Commit or clear before changing the event schema",
                )
            if self.turn is not None and updated.rate != self.config.rate:
                raise _ClientError(
                    "invalid_session",
                    "Commit or clear the current turn before changing audio format",
                )

            self.config = updated
            self.legacy = legacy
            # Apply updated language for the next turn (and current turn if not started).
            self.session.set_language(self.config.language)
            if self.turn is None:
                # Sync idle turn state's language immediately.
                await self.session.clear()
            prefix = "transcription_session" if self.legacy else "session"
            await self.send(
                f"{prefix}.updated",
                session=self.config.snapshot(self.session_id, legacy=self.legacy),
            )
            return

        if kind == "input_audio_buffer.append":
            encoded = event.get("audio")
            if not isinstance(encoded, str) or len(encoded) > (MAX_APPEND_BYTES + 2) // 3 * 4:
                raise _ClientError(
                    "invalid_audio",
                    "audio must be Base64 PCM16, at most 10 seconds at 24 kHz per append",
                )
            try:
                raw_pcm = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise _ClientError("invalid_audio", "audio must be valid Base64") from exc
            if len(raw_pcm) % 2 != 0 or len(raw_pcm) > MAX_APPEND_BYTES:
                raise _ClientError(
                    "invalid_audio",
                    "audio must contain complete little-endian PCM16 samples",
                )
            if not raw_pcm:
                return

            turn = self._ensure_turn()
            pcm_16k = turn.resampler.push(raw_pcm, final=False)
            if len(pcm_16k) > 0:
                try:
                    await self.session.push_audio(pcm_16k)
                except OverloadError as exc:
                    raise _ClientError("session_limit", str(exc), fatal=True) from exc
            turn.input_samples += len(raw_pcm) // 2
            return

        if kind == "input_audio_buffer.commit":
            turn = self.turn
            if turn is None or turn.input_samples < turn.rate // 10:
                raise _ClientError(
                    "input_audio_buffer_commit_empty",
                    "Commit requires at least 100 ms of audio",
                )

            turn.committed = True
            await self.send(
                "input_audio_buffer.committed",
                item_id=turn.item_id,
                previous_item_id=turn.previous_item_id,
            )
            await self.send_item(
                turn,
                "conversation.item.created" if self.legacy else "conversation.item.added",
            )
            self.previous_item_id = turn.item_id

            try:
                tail = turn.resampler.push(b"", final=True)
                if len(tail) > 0:
                    await self.session.push_audio(tail)
                await self.session.finish_turn()
                await asyncio.wait_for(turn.done.wait(), COMMIT_TIMEOUT_S)
                if self._failure.done():
                    raise self._failure.result()
            except asyncio.CancelledError:
                raise
            except (BackendError, BusyError, OverloadError) as exc:
                code = (
                    "capacity_exceeded"
                    if isinstance(exc, (BusyError, OverloadError))
                    else "backend_error"
                )
                await self._fail_turn(turn, code, str(exc) or code, exc)
                raise
            finally:
                self.turn = None
                self.session.set_language(self.config.language)
                await self.session.start_next_turn()
            return

        if kind == "input_audio_buffer.clear":
            self.turn = None
            self.session.set_language(self.config.language)
            await self.session.clear()
            await self.send("input_audio_buffer.cleared")
            return

        raise _ClientError(
            "unsupported_event",
            "Supported events: session.update, input_audio_buffer.append, "
            "input_audio_buffer.commit, input_audio_buffer.clear",
        )

    async def run(self) -> None:
        prefix = "transcription_session" if self.legacy else "session"
        await self.send(
            f"{prefix}.created",
            session=self.config.snapshot(self.session_id, legacy=self.legacy),
        )

        event_queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=16)

        async def receive() -> None:
            while True:
                message = await asyncio.wait_for(self.ws.receive(), RECEIVE_TIMEOUT_S)
                if message["type"] == "websocket.disconnect":
                    return
                text = message.get("text")
                if text is None or len(text.encode("utf-8")) > MAX_EVENT_BYTES:
                    await self.send_error("invalid_event", "Expected a bounded JSON text event")
                    continue
                try:
                    event = json.loads(text)
                except ValueError:
                    await self.send_error("invalid_event", "Invalid JSON")
                    continue
                if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                    await self.send_error(
                        "invalid_event", "Event must be a JSON object with a 'type'"
                    )
                    continue
                event_id = event.get("event_id")
                if event_id is not None and (not isinstance(event_id, str) or len(event_id) > 512):
                    await self.send_error(
                        "invalid_event",
                        "event_id must be a string of at most 512 characters",
                    )
                    continue
                await asyncio.wait_for(event_queue.put(event), SEND_TIMEOUT_S)

        async def consume() -> None:
            while True:
                event = await event_queue.get()
                try:
                    await self._dispatch(event)
                except _ClientError as exc:
                    if exc.fatal:
                        raise
                    await self.send_error(
                        exc.code,
                        str(exc),
                        event_id=event.get("event_id"),
                        error_type=exc.error_type,
                    )

        async def watch_failure() -> None:
            exc = await self._failure
            raise exc

        tasks = [
            asyncio.create_task(receive()),
            asyncio.create_task(consume()),
            asyncio.create_task(self._forward_events()),
            asyncio.create_task(watch_failure()),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def _extract_subprotocol_api_key(protocols: list[str]) -> str | None:
    prefix = "openai-insecure-api-key."
    for proto in protocols:
        if proto.startswith(prefix):
            return proto.removeprefix(prefix)
    return None


async def _try_acquire_slot(sem: asyncio.Semaphore | None) -> bool:
    if sem is None:
        return True
    if sem.locked():
        return False
    await sem.acquire()
    return True


@router.websocket("/v1/realtime")
async def openai_realtime(ws: WebSocket) -> None:
    protocols = list(ws.scope.get("subprotocols", []))
    await ws.accept(subprotocol="realtime" if "realtime" in protocols else None)

    stream_slots: asyncio.Semaphore | None = getattr(ws.app.state, "stream_slots", None)
    slot_acquired = False
    session: RealtimeSession | None = None
    conn: _OpenAIRealtimeConnection | None = None
    close_code = 1000

    try:
        # 1. Authenticate after accept via header (or OpenAI subprotocol key if supplied).
        subproto_key = _extract_subprotocol_api_key(protocols)
        try:
            if subproto_key is not None:
                check_socket(ws, api_key=subproto_key)
            else:
                check_socket(ws)
        except ValueError as exc:
            close_code = 1008
            with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
                await asyncio.wait_for(
                    ws.send_json(
                        {
                            "type": "error",
                            "event_id": _new_id("event"),
                            "error": {
                                "type": "authentication_error",
                                "code": "unauthorized",
                                "message": str(exc) or "Authentication failed",
                                "param": None,
                                "event_id": None,
                            },
                        }
                    ),
                    SEND_TIMEOUT_S,
                )
            return

        # 2. Validate intent query parameter.
        if ws.query_params.multi_items() not in ([], [("intent", "transcription")]):
            close_code = 1008
            with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
                await asyncio.wait_for(
                    ws.send_json(
                        {
                            "type": "error",
                            "event_id": _new_id("event"),
                            "error": {
                                "type": "invalid_request_error",
                                "code": "unsupported_session",
                                "message": "Only intent=transcription sessions are supported",
                                "param": "intent",
                                "event_id": None,
                            },
                        }
                    ),
                    SEND_TIMEOUT_S,
                )
            return

        # 3. Enforce concurrency limit via stream_slots semaphore.
        if not await _try_acquire_slot(stream_slots):
            close_code = 1013
            with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
                await asyncio.wait_for(
                    ws.send_json(
                        {
                            "type": "error",
                            "event_id": _new_id("event"),
                            "error": {
                                "type": "server_error",
                                "code": "capacity_exceeded",
                                "message": "Too many concurrent realtime streams",
                                "param": None,
                                "event_id": None,
                            },
                        }
                    ),
                    SEND_TIMEOUT_S,
                )
            return
        slot_acquired = stream_slots is not None

        scheduler = getattr(ws.app.state, "scheduler", None)
        if scheduler is None:
            raise BackendError("Inference scheduler is not configured")

        base_config: RealtimeConfig | None = getattr(ws.app.state, "realtime_config", None)
        # OpenAI /v1/realtime only emits irreversible final deltas; do not waste
        # compute on preview decodes that would be discarded.
        rt_config = (
            replace(base_config, enable_previews=False)
            if base_config is not None
            else RealtimeConfig(enable_previews=False)
        )
        session = RealtimeSession(scheduler, config=rt_config)

        legacy = (
            "realtime=v1" in ws.headers.get("openai-beta", "")
            and ws.query_params.get("intent") == "transcription"
        )
        conn = _OpenAIRealtimeConnection(ws, session, legacy=legacy)
        await conn.run()

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        if isinstance(exc, _ClientError):
            code, message, error_type = exc.code, str(exc), exc.error_type
            close_code = 1008 if error_type == "invalid_request_error" else 1011
        elif isinstance(exc, (BusyError, OverloadError)):
            code, message, error_type = (
                "capacity_exceeded",
                str(exc) or "Service overloaded",
                "server_error",
            )
            close_code = 1013
        elif isinstance(exc, BackendError):
            code, message, error_type = (
                "backend_error",
                str(exc) or "Transcription backend failed",
                "server_error",
            )
            close_code = 1011
        elif isinstance(exc, TimeoutError):
            code, message, error_type = (
                "session_timeout",
                "Session timed out or consumer is too slow",
                "server_error",
            )
            close_code = 1008
        else:
            logger.exception("Unhandled error in /v1/realtime")
            code, message, error_type = (
                "stream_failed",
                "Realtime transcription failed",
                "server_error",
            )
            close_code = 1011
        if conn is not None:
            with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
                await conn.send_error(code, message, error_type=error_type)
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
