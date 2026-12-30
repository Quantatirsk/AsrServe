"""Tests for AsrServe 2.0 endpointing, realtime session state machine, and WS /v1/stream."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import app.api.stream as stream_mod
from app.backends.protocol import RATE, BackendError, BusyError, Clip, Hypothesis
from app.realtime import (
    DoneEvent,
    EnergyEndpoint,
    ErrorEvent,
    FinalEvent,
    OverloadError,
    PartialEvent,
    RealtimeConfig,
    RealtimeSession,
)


def _tone_f32(seconds: float, *, amp: float = 0.2, freq: float = 440.0) -> np.ndarray:
    n = int(round(seconds * RATE))
    t = np.arange(n, dtype=np.float32) / RATE
    return (np.sin(2.0 * np.pi * freq * t) * amp).astype(np.float32)


def _silence_f32(seconds: float) -> np.ndarray:
    return np.zeros(int(round(seconds * RATE)), dtype=np.float32)


def _f32_to_pcm16(audio: np.ndarray) -> bytes:
    return np.clip(np.rint(audio * 32767.0), -32768, 32767).astype("<i2").tobytes()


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
            Hypothesis(
                id=c.id,
                text=f"{priority}:{c.start_sample}-{c.end_sample}",
                finish_reason="eos",
            )
            for c in clips
        ]


def _make_app(
    scheduler: FakeScheduler,
    *,
    slots: int = 4,
    realtime_config: RealtimeConfig | None = None,
) -> FastAPI:
    app = FastAPI()
    app.include_router(stream_mod.router)
    app.state.scheduler = scheduler
    app.state.stream_slots = asyncio.Semaphore(slots)
    if realtime_config is not None:
        app.state.realtime_config = realtime_config
    return app


# ---------------------------------------------------------------------------
# 1. EnergyEndpoint unit tests
# ---------------------------------------------------------------------------


def test_endpoint_pure_silence_and_low_noise_emit_nothing():
    ep = EnergyEndpoint()
    rng = np.random.default_rng(42)
    # 2 seconds of pure digital silence + 2 seconds of gentle stationary noise (< abs_start_rms)
    assert ep.push(_silence_f32(2.0)) == []
    noise = (rng.standard_normal(RATE * 2) * 0.003).astype(np.float32)
    assert ep.push(noise) == []
    assert not ep.in_speech
    assert ep.flush() == []


def test_endpoint_preroll_short_pause_and_pause_finalization():
    ep = EnergyEndpoint()
    # 0.5 s silence -> 0.4 s speech -> 0.2 s short pause (must NOT cut) -> 0.4 s speech -> 0.7 s pause (MUST cut)
    assert ep.push(_silence_f32(0.5)) == []
    assert ep.push(_tone_f32(0.4)) == []
    assert ep.in_speech
    assert ep.push(_silence_f32(0.2)) == []
    assert ep.in_speech  # Short pause must not finalize.
    assert ep.push(_tone_f32(0.4)) == []
    segs = ep.push(_silence_f32(0.7))
    assert len(segs) == 1
    seg = segs[0]
    assert seg.reason == "pause"
    # Preroll should include ~200 ms before speech onset at 0.5 s (= 8000 samples).
    assert seg.start_sample == int(0.3 * RATE)
    assert seg.end_sample - seg.start_sample == len(seg.pcm)
    assert not ep.in_speech
    assert ep.flush() == []


def test_endpoint_soft_cut_at_low_energy_dip_and_exact_continuity():
    ep = EnergyEndpoint()
    # 10.2 s continuous speech, then 0.2 s dip (below end_threshold), then 1.0 s speech -> reaches soft_max (11s)
    audio = np.concatenate(
        [
            _tone_f32(10.2, amp=0.25),
            _tone_f32(0.2, amp=0.002),  # low-energy dip around 10.2..10.4s
            _tone_f32(1.2, amp=0.25),
        ]
    )
    segs = ep.push(audio)
    assert len(segs) == 1
    assert segs[0].reason == "soft_cut"
    assert int(10.1 * RATE) <= segs[0].end_sample <= int(10.5 * RATE)
    assert ep.in_speech
    tail = ep.flush()
    assert len(tail) == 1
    # Exact contiguous boundary: no overlap, no dropped samples.
    assert tail[0].start_sample == segs[0].end_sample
    assert tail[0].end_sample == len(audio)
    reconstructed = np.concatenate([segs[0].pcm, tail[0].pcm])
    assert np.array_equal(reconstructed, audio)


def test_endpoint_hard_cut_continuous_loud_speech_covers_all_samples():
    ep = EnergyEndpoint()
    audio = _tone_f32(16.5, amp=0.3)
    segs = ep.push(audio)
    assert len(segs) == 1
    assert segs[0].reason == "hard_cut"
    assert segs[0].end_sample - segs[0].start_sample <= ep.config.hard_max_samples
    tail = ep.flush()
    assert len(tail) == 1
    assert tail[0].start_sample == segs[0].end_sample
    assert tail[0].end_sample == len(audio)
    assert np.array_equal(np.concatenate([segs[0].pcm, tail[0].pcm]), audio)


def test_endpoint_short_tail_captured_on_flush():
    ep = EnergyEndpoint()
    # 40 ms speech (< speech_start_ms=60ms) followed immediately by flush.
    audio = _tone_f32(0.04, amp=0.25)
    assert ep.push(audio) == []
    segs = ep.flush()
    assert len(segs) == 1
    assert segs[0].reason == "flush"
    assert segs[0].end_sample == len(audio)


# ---------------------------------------------------------------------------
# 2. RealtimeSession state machine tests (asyncio.run)
# ---------------------------------------------------------------------------


def test_session_preview_coalescing_and_late_preview_invalidation():
    async def scenario():
        preview_started = asyncio.Event()
        release_preview = asyncio.Event()
        preview_calls = 0

        async def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
            nonlocal preview_calls
            clip = clips[0]
            if priority == "preview":
                preview_calls += 1
                if preview_calls == 1:
                    preview_started.set()
                    await release_preview.wait()
                return [Hypothesis(id=clip.id, text=f"draft-{preview_calls}", finish_reason="eos")]
            return [Hypothesis(id=clip.id, text="final text.", finish_reason="eos")]

        cfg = RealtimeConfig(first_preview_ms=400, preview_interval_ms=300)
        session = RealtimeSession(FakeScheduler(handler), config=cfg)

        # Trigger first preview and hold it in flight.
        await session.push_audio(_tone_f32(0.5))
        await asyncio.wait_for(preview_started.wait(), 2.0)

        # Push three more chunks while preview 1 is still in flight -> intermediate snapshots coalesce.
        await session.push_audio(_tone_f32(0.4))
        await session.push_audio(_tone_f32(0.4))
        await session.push_audio(_tone_f32(0.4))
        assert session.metrics.preview_coalesced >= 2

        # Freeze the segment via pause while preview 1 is STILL running.
        await session.push_audio(_silence_f32(0.7))
        # Release the late preview now -> it must NOT be emitted after freeze.
        release_preview.set()
        text = await session.finish_turn()
        assert text == "final text."

        events = session.drain_events_nowait()
        assert [type(e) for e in events] == [FinalEvent, DoneEvent]
        assert events[0].text == "final text."
        assert events[1].text == "final text."
        # Preview 1 finished late and was dropped; coalesced previews were invalidated on freeze.
        assert preview_calls == 1
        assert session.metrics.final_count == 1
        await session.close()

    asyncio.run(scenario())


def test_session_out_of_order_finals_emit_in_strict_segment_order():
    async def scenario():
        seg1_release = asyncio.Event()
        seg2_done = asyncio.Event()
        call_idx = 0

        async def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
            nonlocal call_idx
            clip = clips[0]
            call_idx += 1
            if call_idx == 1:
                # Delay segment 1 until after segment 2 completes.
                await seg1_release.wait()
                return [Hypothesis(id=clip.id, text="First sentence.", finish_reason="eos")]
            seg2_done.set()
            return [Hypothesis(id=clip.id, text="Second sentence.", finish_reason="eos")]

        cfg = RealtimeConfig(enable_previews=False)
        session = RealtimeSession(FakeScheduler(handler), config=cfg)

        # Segment 1 + pause -> starts final decode 1 (blocked).
        await session.push_audio(_tone_f32(0.5))
        await session.push_audio(_silence_f32(0.7))
        # Segment 2 + pause -> starts final decode 2 (completes immediately).
        await session.push_audio(_tone_f32(0.5))
        await session.push_audio(_silence_f32(0.7))
        await asyncio.wait_for(seg2_done.wait(), 2.0)

        # Segment 2 must wait behind segment 1!
        assert session.drain_events_nowait() == []

        seg1_release.set()
        full = await session.finish_turn()
        assert full == "First sentence. Second sentence."

        events = session.drain_events_nowait()
        finals = [e for e in events if isinstance(e, FinalEvent)]
        assert [f.segment_id for f in finals] == [1, 2]
        assert [f.text for f in finals] == ["First sentence.", "Second sentence."]
        assert isinstance(events[-1], DoneEvent)
        assert events[-1].text == full
        await session.close()

    asyncio.run(scenario())


def test_session_clear_fences_uncancellable_old_generation():
    async def scenario():
        started = asyncio.Event()
        allow_finish = asyncio.Event()
        call_num = 0

        async def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
            nonlocal call_num
            call_num += 1
            clip = clips[0]
            if call_num == 1:
                started.set()
                try:
                    await allow_finish.wait()
                except asyncio.CancelledError:
                    # Simulate an unpreemptible backend returning a late result anyway.
                    await allow_finish.wait()
                return [Hypothesis(id=clip.id, text="STALE TURN 1", finish_reason="eos")]
            return [Hypothesis(id=clip.id, text="CLEAN TURN 2", finish_reason="eos")]

        cfg = RealtimeConfig(enable_previews=False)
        session = RealtimeSession(FakeScheduler(handler), config=cfg)

        await session.push_audio(_tone_f32(0.5))
        await session.push_audio(_silence_f32(0.7))
        await asyncio.wait_for(started.wait(), 2.0)

        await session.clear()
        allow_finish.set()
        await asyncio.sleep(0.02)

        # No stale event from generation 1 may appear.
        assert session.drain_events_nowait() == []

        await session.push_audio(_tone_f32(0.5))
        text = await session.finish_turn()
        assert text == "CLEAN TURN 2"
        events = session.drain_events_nowait()
        assert all("STALE" not in getattr(e, "text", "") for e in events)
        await session.close()

    asyncio.run(scenario())


def test_session_preview_busy_degrades_without_failing_and_overload_cap_triggers():
    async def scenario():
        def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
            if priority == "preview":
                raise BusyError("preview queue full")
            return [Hypothesis(id=clips[0].id, text="ok", finish_reason="eos")]

        cfg = RealtimeConfig(first_preview_ms=300, preview_interval_ms=200)
        session = RealtimeSession(FakeScheduler(handler), config=cfg)

        await session.push_audio(_tone_f32(0.4))
        await asyncio.sleep(0.02)
        assert session.metrics.preview_busy_drops == 1

        text = await session.finish_turn()
        assert text == "ok"
        await session.close()

    asyncio.run(scenario())

    async def overload_scenario():
        gate = asyncio.Event()

        async def slow_handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
            await gate.wait()
            return [Hypothesis(id=clips[0].id, text="late", finish_reason="eos")]

        cfg = RealtimeConfig(enable_previews=False, max_pending_finals=2)
        session = RealtimeSession(FakeScheduler(slow_handler), config=cfg)
        for _ in range(2):
            await session.push_audio(_tone_f32(0.4))
            await session.push_audio(_silence_f32(0.7))
        with pytest.raises(OverloadError):
            await session.push_audio(_tone_f32(0.4))
            await session.push_audio(_silence_f32(0.7))
        gate.set()
        await session.close()

    asyncio.run(overload_scenario())


def test_session_truncated_final_fails_loudly():
    async def scenario():
        def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
            return [Hypothesis(id=clips[0].id, text="cut off", finish_reason="length")]

        cfg = RealtimeConfig(enable_previews=False)
        session = RealtimeSession(FakeScheduler(handler), config=cfg)
        await session.push_audio(_tone_f32(0.4))
        with pytest.raises(BackendError):
            await session.finish_turn()
        events = session.drain_events_nowait()
        assert any(isinstance(e, ErrorEvent) and e.code == "backend_error" for e in events)
        assert not any(isinstance(e, DoneEvent) for e in events)
        await session.close()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 3. WS /v1/stream FastAPI integration tests
# ---------------------------------------------------------------------------


def test_v2_stream_handshake_partial_final_done_and_auth(monkeypatch):
    auth_seen: list[str | None] = []

    def fake_check(ws, api_key=None):
        auth_seen.append(api_key)
        if api_key != "secret":
            raise ValueError("Bad API key")

    monkeypatch.setattr(stream_mod, "check_socket", fake_check)

    def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
        c = clips[0]
        assert c.language == "zh"
        if priority == "preview":
            return [Hypothesis(id=c.id, text="今天我们", finish_reason="eos")]
        return [Hypothesis(id=c.id, text="今天我们讨论部署。", finish_reason="eos")]

    scheduler = FakeScheduler(handler)
    cfg = RealtimeConfig(first_preview_ms=300, preview_interval_ms=300)
    app = _make_app(scheduler, realtime_config=cfg)

    with TestClient(app) as client:
        # Bad auth -> error + close 1008
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"language": "zh", "api_key": "wrong"})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "unauthorized"
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 1008

        # Valid auth -> ready -> partial -> final -> done
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"language": "zh", "api_key": "secret"})
            ready = ws.receive_json()
            assert ready == {"type": "ready", "sample_rate": 16000, "diarization": False}

            ws.send_bytes(_f32_to_pcm16(_tone_f32(0.5)))
            partial = ws.receive_json()
            assert partial["type"] == "partial"
            assert partial["id"] == 1
            assert partial["rev"] == 1
            assert partial["turn_id"] == 1
            assert partial["segment_id"] == 1
            assert partial["revision"] == 1
            assert partial["text"] == "今天我们"

            ws.send_bytes(_f32_to_pcm16(_tone_f32(0.2)))
            ws.send_text("end")

            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "done":
                    break
            finals = [e for e in events if e["type"] == "final"]
            assert len(finals) == 1
            assert finals[0]["id"] == 1
            assert finals[0]["text"] == "今天我们讨论部署。"
            assert finals[0]["end"] > finals[0]["start"] >= 0.0
            assert events[-1]["type"] == "done"
            assert events[-1]["text"] == "今天我们讨论部署。"

    assert auth_seen == ["wrong", "secret"]


def test_v2_stream_rejects_removed_v1_fields_and_invalid_inputs(monkeypatch):
    monkeypatch.setattr(stream_mod, "check_socket", lambda ws, api_key=None: None)
    scheduler = FakeScheduler()
    app = _make_app(scheduler)

    with TestClient(app) as client:
        for bad_handshake in (
            {"context": "legacy"},
            {"prompt": "hints"},
            {"hotwords": ["Ada"]},
            {"enable_speaker_diarization": "yes"},
            {"language": "klingon"},
        ):
            with client.websocket_connect("/v1/stream") as ws:
                ws.send_json(bad_handshake)
                err = ws.receive_json()
                assert err["type"] == "error"
                assert err["code"] == "invalid_config"

        # Odd PCM bytes -> invalid_audio
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({})
            assert ws.receive_json()["type"] == "ready"
            ws.send_bytes(b"odd")
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "invalid_audio"

        # Pure silence + end -> done with empty text, zero scheduler calls
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({})
            assert ws.receive_json()["type"] == "ready"
            ws.send_bytes(_f32_to_pcm16(_silence_f32(0.5)))
            ws.send_text("end")
            done = ws.receive_json()
            assert done["type"] == "done"
            assert done["text"] == ""
    assert scheduler.calls == []


def test_v2_stream_slots_limit_and_release_and_backend_error(monkeypatch):
    monkeypatch.setattr(stream_mod, "check_socket", lambda ws, api_key=None: None)
    fail_backend = False

    def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
        if fail_backend:
            raise BackendError("GPU OOM")
        return [Hypothesis(id=clips[0].id, text="ok", finish_reason="eos")]

    app = _make_app(FakeScheduler(handler), slots=1)
    with TestClient(app) as client:
        with client.websocket_connect("/v1/stream") as first:
            first.send_json({})
            assert first.receive_json()["type"] == "ready"

            # Second concurrent stream must be rejected by stream_slots semaphore.
            with client.websocket_connect("/v1/stream") as second:
                second.send_json({})
                err = second.receive_json()
                assert err["type"] == "error"
                assert err["code"] == "busy"

            first.send_text("end")
            assert first.receive_json()["type"] == "done"

        # Slot released -> next stream works, and backend errors report cleanly.
        fail_backend = True
        with client.websocket_connect("/v1/stream") as third:
            third.send_json({})
            assert third.receive_json()["type"] == "ready"
            third.send_bytes(_f32_to_pcm16(_tone_f32(0.4)))
            third.send_text("end")
            err = third.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "backend_error"

        # Slot still released even after backend error.
        fail_backend = False
        with client.websocket_connect("/v1/stream") as fourth:
            fourth.send_json({})
            assert fourth.receive_json()["type"] == "ready"
            fourth.send_text("end")
            assert fourth.receive_json()["type"] == "done"


def test_v2_stream_disconnect_cancels_inflight_decode_and_releases_slot(monkeypatch):
    monkeypatch.setattr(stream_mod, "check_socket", lambda ws, api_key=None: None)
    decode_started = False
    decode_cancelled = False

    async def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
        nonlocal decode_started, decode_cancelled
        decode_started = True
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            decode_cancelled = True
            raise
        return [Hypothesis(id=clips[0].id, text="never", finish_reason="eos")]

    cfg = RealtimeConfig(first_preview_ms=200, preview_interval_ms=200)
    app = _make_app(FakeScheduler(handler), slots=1, realtime_config=cfg)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({})
            assert ws.receive_json()["type"] == "ready"
            ws.send_bytes(_f32_to_pcm16(_tone_f32(0.4)))
            # Closing context disconnects client mid-decode.
        assert decode_started
        assert decode_cancelled

        # Verify slot was released after abrupt disconnect.
        with client.websocket_connect("/v1/stream") as ws2:
            ws2.send_json({})
            assert ws2.receive_json()["type"] == "ready"
            ws2.send_text("end")
            assert ws2.receive_json()["type"] == "done"


def test_session_multiple_revisions_and_empty_final_clears_draft():
    async def scenario():
        revs = iter(["今天", "今天我们"])

        def handler(clips: list[Clip], priority: str) -> list[Hypothesis]:
            c = clips[0]
            if priority == "preview":
                return [Hypothesis(id=c.id, text=next(revs), finish_reason="eos")]
            return [Hypothesis(id=c.id, text="", finish_reason="eos")]

        cfg = RealtimeConfig(first_preview_ms=300, preview_interval_ms=300)
        session = RealtimeSession(FakeScheduler(handler), config=cfg)

        await session.push_audio(_tone_f32(0.4))
        await asyncio.sleep(0.01)
        await session.push_audio(_tone_f32(0.4))
        await asyncio.sleep(0.01)
        full = await session.finish_turn()
        assert full == ""

        events = session.drain_events_nowait()
        partials = [e for e in events if isinstance(e, PartialEvent)]
        finals = [e for e in events if isinstance(e, FinalEvent)]
        assert [(p.segment_id, p.revision, p.text) for p in partials] == [
            (1, 1, "今天"),
            (1, 2, "今天我们"),
        ]
        # Empty final still emitted to clear previously shown draft for segment 1.
        assert len(finals) == 1
        assert finals[0].segment_id == 1
        assert finals[0].text == ""
        assert isinstance(events[-1], DoneEvent)
        assert events[-1].text == ""
        assert session.metrics.redecode_factor > 1.0
        await session.close()

    asyncio.run(scenario())


def test_v2_stream_integration_with_real_scheduler_and_security():
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from app.core.scheduler import Scheduler

    class StubBackend:
        async def start(self) -> None:
            pass

        async def healthy(self) -> bool:
            return True

        async def decode_batch(self, clips: list[Clip]) -> list[Hypothesis]:
            return [Hypothesis(id=c.id, text="集成通过。", finish_reason="eos") for c in clips]

        async def close(self) -> None:
            pass

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        scheduler = Scheduler(StubBackend(), workers=1, capacity=16)
        scheduler.start()
        app.state.scheduler = scheduler
        app.state.stream_slots = asyncio.Semaphore(2)
        app.state.settings = SimpleNamespace(api_key="tok-123")
        try:
            yield
        finally:
            await scheduler.close()

    app = FastAPI(lifespan=lifespan)
    app.include_router(stream_mod.router)

    with TestClient(app) as client:
        # Missing API key rejected by real check_socket.
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "unauthorized"

        # Valid API key in handshake succeeds end-to-end through real Scheduler.
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"api_key": "tok-123", "language": "zh"})
            assert ws.receive_json() == {
                "type": "ready",
                "sample_rate": 16000,
                "diarization": False,
            }
            ws.send_bytes(_f32_to_pcm16(_tone_f32(0.4)))
            ws.send_text("end")
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "done":
                    break
            assert any(e["type"] == "final" and e["text"] == "集成通过。" for e in events)
            assert events[-1]["text"] == "集成通过。"
