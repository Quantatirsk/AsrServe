"""Tests for AsrServe 2.0 OpenAI Realtime adapter (WS /v1/realtime?intent=transcription)."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import app.api.openai_realtime as rt_mod
from app.api.openai_realtime import (
    COMPLETED_EVENT,
    DELTA_EVENT,
    FAILED_EVENT,
    OPENAI_SAMPLE_RATE,
    PCMResampler,
)
from app.backends.protocol import MODEL, RATE, BackendError, Clip, Hypothesis


def _tone_pcm16(
    seconds: float, *, rate: int = OPENAI_SAMPLE_RATE, amp: float = 0.25, freq: float = 440.0
) -> bytes:
    n = int(round(seconds * rate))
    t = np.arange(n, dtype=np.float32) / rate
    audio = np.sin(2.0 * np.pi * freq * t) * amp
    return np.clip(np.rint(audio * 32767.0), -32768, 32767).astype("<i2").tobytes()


def _silence_pcm16(seconds: float, *, rate: int = OPENAI_SAMPLE_RATE) -> bytes:
    return np.zeros(int(round(seconds * rate)), dtype="<i2").tobytes()


class FakeScheduler:
    def __init__(
        self,
        handler: Callable[[list[Clip], str], list[Hypothesis]] | None = None,
    ):
        self.handler = handler
        self.calls: list[tuple[str, list[Clip]]] = []

    async def decode(self, clips: list[Clip], *, priority: str = "final") -> list[Hypothesis]:
        self.calls.append((priority, list(clips)))
        if self.handler is not None:
            result = self.handler(clips, priority)
            if asyncio.iscoroutine(result):
                return await result
            return result
        return [
            Hypothesis(id=c.id, text=f"seg{len(self.calls)}", finish_reason="eos") for c in clips
        ]


def _make_app(scheduler: FakeScheduler, *, slots: int = 4) -> FastAPI:
    app = FastAPI()
    app.include_router(rt_mod.router)
    app.state.scheduler = scheduler
    app.state.stream_slots = asyncio.Semaphore(slots)
    return app


def _append(ws, pcm: bytes) -> None:
    ws.send_json(
        {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm).decode("ascii"),
        }
    )


def _commit_until_done(ws, *, legacy: bool = False) -> list[dict]:
    ws.send_json({"type": "input_audio_buffer.commit"})
    events = []
    terminal = COMPLETED_EVENT if legacy else "conversation.item.done"
    while True:
        ev = ws.receive_json()
        events.append(ev)
        if ev["type"] == terminal:
            return events
        if ev["type"] == "error":
            raise AssertionError(f"Unexpected error during commit: {ev}")


# ---------------------------------------------------------------------------
# 1. Streaming soxr resampler tests
# ---------------------------------------------------------------------------


def test_resampler_24k_continuous_chunks_match_single_pass_and_flush():
    raw = _tone_pcm16(1.0, rate=24000)
    chunked = PCMResampler(24000)
    parts = [chunked.push(raw[i : i + 638]) for i in range(0, len(raw), 638)]
    parts.append(chunked.push(b"", final=True))
    out_chunked = np.concatenate(parts)

    single = PCMResampler(24000)
    out_single = np.concatenate([single.push(raw), single.push(b"", final=True)])

    assert len(out_chunked) == RATE
    assert out_chunked.dtype == np.float32
    assert np.allclose(out_chunked, out_single, atol=1e-6)

    # Empty flush and 16 kHz passthrough
    assert len(PCMResampler(24000).push(b"", final=True)) == 0
    raw16 = _tone_pcm16(0.1, rate=16000)
    assert len(PCMResampler(16000).push(raw16)) == 1600
    assert len(PCMResampler(16000).push(b"", final=True)) == 0


# ---------------------------------------------------------------------------
# 2. WS /v1/realtime integration tests
# ---------------------------------------------------------------------------


def test_realtime_24k_final_only_deltas_and_multi_turn_commit_clear(monkeypatch):
    monkeypatch.setattr(rt_mod, "check_socket", lambda ws, api_key=None: None)
    responses = iter(["你好，", "世界。", "Second turn."])

    def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
        assert priority == "final"  # Never waste preview decodes in OpenAI adapter.
        return [Hypothesis(id=clips[0].id, text=next(responses), finish_reason="eos")]

    scheduler = FakeScheduler(handler)
    app = _make_app(scheduler)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime?intent=transcription") as ws:
            created = ws.receive_json()
            assert created["type"] == "session.created"
            assert created["session"]["type"] == "transcription"
            assert created["session"]["audio"]["input"]["format"]["rate"] == 24000
            assert created["session"]["audio"]["input"]["transcription"]["model"] == MODEL

            # Turn 1: two segments separated by pause -> first final delta arrives before commit!
            _append(ws, _tone_pcm16(0.5, rate=24000))
            _append(ws, _silence_pcm16(0.7, rate=24000))
            early_delta = ws.receive_json()
            assert early_delta["type"] == DELTA_EVENT
            assert early_delta["delta"] == "你好，"
            item1 = early_delta["item_id"]

            # Second segment in same turn + commit
            _append(ws, _tone_pcm16(0.5, rate=24000))
            events = _commit_until_done(ws)
            types_seen = [e["type"] for e in events]
            assert types_seen == [
                "input_audio_buffer.committed",
                "conversation.item.added",
                DELTA_EVENT,
                COMPLETED_EVENT,
                "conversation.item.done",
            ]
            assert events[0]["item_id"] == item1
            assert events[0]["previous_item_id"] is None
            assert events[2]["delta"] == "世界。"
            assert events[3]["transcript"] == early_delta["delta"] + events[2]["delta"]
            assert events[3]["transcript"] == "你好，世界。"
            assert events[4]["item"]["content"][0]["transcript"] == "你好，世界。"

            # Aborted turn via clear (must not advance previous_item_id or leak text)
            _append(ws, _tone_pcm16(0.4, rate=24000))
            ws.send_json({"type": "input_audio_buffer.clear"})
            assert ws.receive_json()["type"] == "input_audio_buffer.cleared"

            # Turn 2 after clear -> chains previous_item_id to item1
            _append(ws, _tone_pcm16(0.5, rate=24000))
            events2 = _commit_until_done(ws)
            item2 = events2[0]["item_id"]
            assert item2 != item1
            assert events2[0]["previous_item_id"] == item1
            deltas2 = [e["delta"] for e in events2 if e["type"] == DELTA_EVENT]
            completed2 = next(e for e in events2 if e["type"] == COMPLETED_EVENT)
            assert "".join(deltas2) == completed2["transcript"] == "Second turn."

    # Verify every scheduler call was priority="final" and 16 kHz float32
    assert all(p == "final" for p, _ in scheduler.calls)
    assert all(c.pcm.dtype == np.float32 for _, clips in scheduler.calls for c in clips)


def test_realtime_session_update_validation_and_legacy_schema(monkeypatch):
    monkeypatch.setattr(rt_mod, "check_socket", lambda ws, api_key=None: None)
    seen_langs: list[str | None] = []

    def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
        seen_langs.append(clips[0].language)
        return [Hypothesis(id=clips[0].id, text="ok", finish_reason="eos")]

    app = _make_app(FakeScheduler(handler))
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime?intent=transcription") as ws:
            ws.receive_json()

            # Removed v1 fields and unsupported options must fail atomically with invalid_session
            for bad in (
                {"type": "realtime"},
                {"audio": {"input": {"format": {"rate": 48000}}}},
                {"audio": {"input": {"turn_detection": {"type": "server_vad"}}}},
                {"audio": {"input": {"transcription": {"prompt": "no prompts"}}}},
                {"audio": {"input": {"transcription": {"keywords": ["Ada"]}}}},
                {"audio": {"input": {"transcription": {"languages": ["en", "zh"]}}}},
                {"audio": {"input": {"transcription": {"language": "invalid"}}}},
                {"audio": {"input": {"transcription": {"model": "whisper-1"}}}},
                {"input_audio_transcription": {"model": "gpt-4o-transcribe"}},
            ):
                ws.send_json({"type": "session.update", "session": bad, "event_id": "e1"})
                err = ws.receive_json()
                assert err["type"] == "error"
                assert err["error"]["code"] == "invalid_session"
                assert err["error"]["event_id"] == "e1"

            for event in (
                {"type": "input_audio_buffer.append", "audio": "AA==", "prompt": "old"},
                {"type": "input_audio_buffer.clear", "hotwords": "old"},
                {"type": "session.update", "session": {}, "temperature": 0},
            ):
                ws.send_json(event)
                assert ws.receive_json()["error"]["code"] == "invalid_event"

            # Valid update: language="en", rate=16000
            ws.send_json(
                {
                    "type": "session.update",
                    "session": {
                        "type": "transcription",
                        "audio": {
                            "input": {
                                "format": {"type": "audio/pcm", "rate": 16000},
                                "transcription": {
                                    "model": MODEL,
                                    "language": "en",
                                },
                                "turn_detection": None,
                            }
                        },
                    },
                }
            )
            updated = ws.receive_json()
            assert updated["type"] == "session.updated"
            assert updated["session"]["audio"]["input"]["transcription"]["model"] == MODEL
            assert updated["session"]["audio"]["input"]["transcription"]["language"] == "en"

            _append(ws, _tone_pcm16(0.3, rate=16000))
            # Changing format mid-turn must fail without breaking turn
            ws.send_json(
                {
                    "type": "session.update",
                    "session": {"audio": {"input": {"format": {"rate": 24000}}}},
                }
            )
            assert ws.receive_json()["error"]["code"] == "invalid_session"

            events = _commit_until_done(ws)
            assert next(e for e in events if e["type"] == COMPLETED_EVENT)["transcript"] == "ok"

        # Legacy OpenAI-Beta: realtime=v1 flat schema
        with client.websocket_connect(
            "/v1/realtime?intent=transcription",
            headers={"OpenAI-Beta": "realtime=v1"},
        ) as ws:
            assert ws.receive_json()["type"] == "transcription_session.created"
            ws.send_json(
                {
                    "type": "transcription_session.update",
                    "session": {
                        "input_audio_format": "pcm16",
                        "input_audio_transcription": {"model": MODEL, "language": "zh"},
                        "turn_detection": None,
                    },
                }
            )
            assert ws.receive_json()["type"] == "transcription_session.updated"
            _append(ws, _tone_pcm16(0.3, rate=24000))
            events = _commit_until_done(ws, legacy=True)
            assert [e["type"] for e in events] == [
                "input_audio_buffer.committed",
                "conversation.item.created",
                DELTA_EVENT,
                COMPLETED_EVENT,
            ]

    assert seen_langs == ["en", "zh"]


def test_realtime_auth_intent_recoverable_errors_slots_and_backend_failure(monkeypatch):
    def fake_check(ws, api_key=None):
        auth = ws.headers.get("authorization")
        if auth == "Bearer good-token" or api_key == "good-token":
            return
        raise ValueError("Invalid token")

    monkeypatch.setattr(rt_mod, "check_socket", fake_check)
    fail_backend = False

    def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
        if fail_backend:
            raise BackendError("decode crashed")
        return [Hypothesis(id=clips[0].id, text="hi", finish_reason="eos")]

    scheduler = FakeScheduler(handler)
    app = _make_app(scheduler, slots=1)

    with TestClient(app) as client:
        # Unauthorized -> error + close 1008
        with client.websocket_connect("/v1/realtime?intent=transcription") as ws:
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["error"]["code"] == "unauthorized"
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 1008

        # Unsupported intent -> error + close 1008
        with client.websocket_connect(
            "/v1/realtime?intent=realtime",
            headers={"Authorization": "Bearer good-token"},
        ) as ws:
            err = ws.receive_json()
            assert err["error"]["code"] == "unsupported_session"

        # Subprotocol auth + recoverable client errors + concurrency limit
        with client.websocket_connect(
            "/v1/realtime?intent=transcription",
            subprotocols=["realtime", "openai-insecure-api-key.good-token"],
        ) as ws:
            assert ws.accepted_subprotocol == "realtime"
            assert ws.receive_json()["type"] == "session.created"

            # Second concurrent session rejected by stream_slots
            with client.websocket_connect(
                "/v1/realtime?intent=transcription",
                headers={"Authorization": "Bearer good-token"},
            ) as second:
                err = second.receive_json()
                assert err["error"]["code"] == "capacity_exceeded"

            # Recoverable errors keep connection open
            ws.send_text("{bad-json")
            assert ws.receive_json()["error"]["code"] == "invalid_event"
            for bad_ev in (
                {"type": "input_audio_buffer.append", "audio": "%%%"},
                {"type": "input_audio_buffer.append", "audio": "YQ=="},  # 1 byte (odd)
                {"type": "input_audio_buffer.commit"},  # empty
                {"type": "response.create"},  # unsupported
            ):
                ws.send_json({**bad_ev, "event_id": "req_1"})
                err = ws.receive_json()
                assert err["type"] == "error"
                assert err["error"]["event_id"] == "req_1"

            # Pure silence commit -> empty transcript, zero deltas, zero backend calls
            _append(ws, _silence_pcm16(0.2, rate=24000))
            events = _commit_until_done(ws)
            assert [e["type"] for e in events] == [
                "input_audio_buffer.committed",
                "conversation.item.added",
                COMPLETED_EVENT,
                "conversation.item.done",
            ]
            assert events[2]["transcript"] == ""
            assert scheduler.calls == []

        # Backend failure emits FAILED_EVENT + error and still releases stream_slots
        fail_backend = True
        with client.websocket_connect(
            "/v1/realtime?intent=transcription",
            headers={"Authorization": "Bearer good-token"},
        ) as ws:
            assert ws.receive_json()["type"] == "session.created"
            _append(ws, _tone_pcm16(0.3, rate=24000))
            ws.send_json({"type": "input_audio_buffer.commit"})
            seen = []
            for _ in range(4):
                seen.append(ws.receive_json())
            assert [e["type"] for e in seen] == [
                "input_audio_buffer.committed",
                "conversation.item.added",
                FAILED_EVENT,
                "error",
            ]

        # Slot released -> subsequent connection succeeds
        fail_backend = False
        with client.websocket_connect(
            "/v1/realtime?intent=transcription",
            headers={"Authorization": "Bearer good-token"},
        ) as ws:
            assert ws.receive_json()["type"] == "session.created"
            _append(ws, _tone_pcm16(0.3, rate=24000))
            events = _commit_until_done(ws)
            assert next(e for e in events if e["type"] == COMPLETED_EVENT)["transcript"] == "hi"


def test_realtime_clear_cancels_inflight_pause_decode_without_leaking(monkeypatch):
    monkeypatch.setattr(rt_mod, "check_socket", lambda ws, api_key=None: None)
    call_count = 0

    async def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
        nonlocal call_count
        call_count += 1
        clip = clips[0]
        if call_count == 1:
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                # Even if a slow worker completes late, generation fencing must drop it.
                return [Hypothesis(id=clip.id, text="STALE_DELTA", finish_reason="eos")]
        return [Hypothesis(id=clip.id, text="Fresh turn", finish_reason="eos")]

    app = _make_app(FakeScheduler(handler))
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime?intent=transcription") as ws:
            assert ws.receive_json()["type"] == "session.created"
            # Trigger an in-flight final via pause, then immediately clear before it returns.
            _append(ws, _tone_pcm16(0.4, rate=24000))
            _append(ws, _silence_pcm16(0.7, rate=24000))
            ws.send_json({"type": "input_audio_buffer.clear"})
            assert ws.receive_json()["type"] == "input_audio_buffer.cleared"

            # Next turn must only contain Fresh turn, with previous_item_id=None.
            _append(ws, _tone_pcm16(0.4, rate=24000))
            events = _commit_until_done(ws)
            assert events[0]["previous_item_id"] is None
            deltas = [e["delta"] for e in events if e["type"] == DELTA_EVENT]
            completed = next(e for e in events if e["type"] == COMPLETED_EVENT)
            assert "".join(deltas) == completed["transcript"] == "Fresh turn"


def test_realtime_disconnect_mid_decode_cancels_and_releases_slot(monkeypatch):
    monkeypatch.setattr(rt_mod, "check_socket", lambda ws, api_key=None: None)
    started = False
    cancelled = False

    async def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
        nonlocal started, cancelled
        if not started:
            started = True
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelled = True
                raise
        return [Hypothesis(id=clips[0].id, text="recovered", finish_reason="eos")]

    app = _make_app(FakeScheduler(handler), slots=1)
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime?intent=transcription") as ws:
            assert ws.receive_json()["type"] == "session.created"
            _append(ws, _tone_pcm16(0.4, rate=24000))
            _append(ws, _silence_pcm16(0.7, rate=24000))
            # Abrupt disconnect while pause-triggered final decode is blocked.
        assert started
        assert cancelled

        with client.websocket_connect("/v1/realtime?intent=transcription") as ws2:
            assert ws2.receive_json()["type"] == "session.created"
            _append(ws2, _tone_pcm16(0.3, rate=24000))
            events = _commit_until_done(ws2)
            assert (
                next(e for e in events if e["type"] == COMPLETED_EVENT)["transcript"] == "recovered"
            )
