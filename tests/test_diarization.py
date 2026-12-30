"""Interface-level tests for offline & realtime speaker diarization."""

from __future__ import annotations

import asyncio
import io
import threading
import time
import wave
from collections import deque

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import stream as stream_mod
from app.backends.protocol import MAX_SAMPLES, RATE, Clip, Hypothesis
from app.config import Settings
from app.diarization.local import LocalDiarizer
from app.diarization.protocol import DiarizerError, SpeakerSpan
from app.diarization.segmentation import build_speaker_cuts
from app.main import create_app
from app.realtime import EndpointConfig, RealtimeConfig, RealtimeSession, SpeakerEvent
from diarizer.assets import FILES as DIARIZER_FILES


def _wav_bytes(samples: np.ndarray) -> bytes:
    pcm16 = np.rint(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _speech(seconds: float, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(RATE * seconds), dtype=np.float32) / RATE
    return (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(RATE * seconds), dtype=np.float32)


def _f32_to_pcm16(pcm: np.ndarray) -> bytes:
    return np.rint(np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class FakeBackend:
    def __init__(self, reply_fn=None) -> None:
        self.calls: list[Clip] = []
        self.ready = True
        self._reply_fn = reply_fn

    async def start(self) -> None:
        return

    async def healthy(self) -> bool:
        return self.ready

    async def decode_batch(self, clips: list[Clip]) -> list[Hypothesis]:
        self.calls.extend(clips)
        out: list[Hypothesis] = []
        for idx, clip in enumerate(clips):
            if self._reply_fn is not None:
                text = self._reply_fn(clip, idx)
            else:
                text = f"段{clip.start_sample // RATE}"
            out.append(Hypothesis(clip.id, text, "eos"))
        return out

    async def close(self) -> None:
        self.ready = False


class FakeDiarizerStream:
    def __init__(
        self,
        *,
        label_fn=None,
        delay_samples: int = RATE,
        fail_on_feed: bool = False,
        fail_on_finish: bool = False,
    ) -> None:
        self._label_fn = label_fn or (lambda seg_id, start, end: f"说话人{1 if seg_id % 2 else 2}")
        self._delay_samples = delay_samples
        self._fail_on_feed = fail_on_feed
        self._fail_on_finish = fail_on_finish
        self.received_samples = 0
        self.tracked: deque[tuple[int, int, int]] = deque()
        self.closed = False

    async def feed(self, pcm: np.ndarray) -> None:
        if self._fail_on_feed:
            raise RuntimeError("diarizer crashed")
        self.received_samples += len(pcm)

    async def track(self, segment_id: int, start_sample: int, end_sample: int) -> None:
        self.tracked.append((segment_id, start_sample, end_sample))

    def drain_ready(self) -> list[tuple[int, str | None]]:
        out: list[tuple[int, str | None]] = []
        while self.tracked and self.received_samples >= self.tracked[0][2] + self._delay_samples:
            seg_id, start_s, end_s = self.tracked.popleft()
            out.append((seg_id, self._label_fn(seg_id, start_s, end_s)))
        return out

    async def finish(self) -> list[tuple[int, str | None]]:
        if self._fail_on_finish:
            raise RuntimeError("diarizer finish crashed")
        out: list[tuple[int, str | None]] = []
        while self.tracked:
            seg_id, start_s, end_s = self.tracked.popleft()
            out.append((seg_id, self._label_fn(seg_id, start_s, end_s)))
        return out

    async def close(self) -> None:
        self.closed = True


class FakeDiarizer:
    def __init__(
        self,
        spans: list[SpeakerSpan] | None = None,
        *,
        stream_factory=None,
        fail_offline: bool = False,
        ready: bool = True,
    ) -> None:
        self.spans = spans if spans is not None else []
        self.stream_factory = stream_factory or (lambda: FakeDiarizerStream())
        self.fail_offline = fail_offline
        self.ready = ready
        self.offline_calls = 0
        self.streams: list[FakeDiarizerStream] = []

    async def start(self) -> None:
        return

    async def healthy(self) -> bool:
        return self.ready

    async def diarize(self, pcm: np.ndarray) -> list[SpeakerSpan]:
        self.offline_calls += 1
        if self.fail_offline:
            raise DiarizerError("diarizer offline error")
        return list(self.spans)

    def open_stream(self) -> FakeDiarizerStream:
        s = self.stream_factory()
        self.streams.append(s)
        return s

    async def close(self) -> None:
        self.ready = False


# --- 1. Pure speaker-aware segmentation ---


def test_build_speaker_cuts_splits_turns_absorbs_short_interjection_and_bounds_duration():
    pcm = _speech(40.0)
    spans = [
        # Speaker 1 talks 0..30s with a brief 0.3s interjection from Speaker 2 at 10s
        SpeakerSpan(0, int(10.0 * RATE), "说话人1", 0.95),
        SpeakerSpan(int(10.0 * RATE), int(10.3 * RATE), "说话人2", 0.90),
        SpeakerSpan(int(10.4 * RATE), int(30.0 * RATE), "说话人1", 0.95),
        # Real speaker switch at 30.2..40s
        SpeakerSpan(int(30.2 * RATE), int(40.0 * RATE), "说话人2", 0.92),
    ]
    cuts = build_speaker_cuts(pcm, spans, short=False)
    assert cuts
    # Every cut is ordered, non-overlapping, and <= MAX_SAMPLES
    for prev, cur in zip(cuts, cuts[1:]):
        assert prev.end_sample <= cur.start_sample
    assert all(0 < c.end_sample - c.start_sample <= MAX_SAMPLES for c in cuts)
    # 30s turn from Speaker 1 was sub-split into multiple clips inheriting Speaker 1
    sp1_cuts = [c for c in cuts if c.speaker == "说话人1"]
    sp2_cuts = [c for c in cuts if c.speaker == "说话人2"]
    assert len(sp1_cuts) >= 2
    assert len(sp2_cuts) == 1
    assert sp1_cuts[-1].end_sample <= sp2_cuts[0].start_sample


def test_build_speaker_cuts_preserves_long_audible_uncovered_gap_and_empty_fallback():
    pcm = _speech(10.0)
    # Empty spans -> falls back cleanly with speaker=None
    fallback = build_speaker_cuts(pcm, [], short=False)
    assert len(fallback) == 1
    assert fallback[0].speaker is None
    assert fallback[0].start_sample == 0 and fallback[0].end_sample == len(pcm)

    # Gap > 2s with audible speech stays preserved as speaker=None
    spans = [
        SpeakerSpan(0, int(2.0 * RATE), "说话人1", 0.9),
        SpeakerSpan(int(7.0 * RATE), int(10.0 * RATE), "说话人2", 0.9),
    ]
    cuts = build_speaker_cuts(pcm, spans, short=False)
    assert [c.speaker for c in cuts] == ["说话人1", None, "说话人2"]
    assert cuts[0].start_sample == 0
    assert cuts[-1].end_sample == len(pcm)


# --- 2. Offline HTTP API with diarization ---


def test_offline_transcription_with_diarizer_verbose_and_subtitles():
    audio = np.concatenate([_speech(2.0), _silence(0.2), _speech(2.0)])
    spans = [
        SpeakerSpan(0, int(2.0 * RATE), "说话人1", 0.94),
        SpeakerSpan(int(2.2 * RATE), int(4.2 * RATE), "说话人2", 0.91),
    ]
    backend = FakeBackend(lambda clip, _: "你好" if clip.start_sample == 0 else "欢迎")
    diarizer = FakeDiarizer(spans)
    app = create_app(Settings(backend="mlx"), backend=backend, diarizer=diarizer)

    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["ready"] is True
        assert health["diarization"] == {"enabled": True, "ready": True}

        # Default (diarization disabled) does not invoke diarizer
        plain = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", _wav_bytes(audio), "audio/wav")},
            data={"response_format": "verbose_json"},
        )
        assert plain.status_code == 200
        assert diarizer.offline_calls == 0
        assert "speaker_segments" not in plain.json()
        assert all("speaker" not in s for s in plain.json()["segments"])

        # Diarization enabled returns speaker on each segment + raw speaker_segments
        resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", _wav_bytes(audio), "audio/wav")},
            data={"response_format": "verbose_json", "enable_speaker_diarization": "true"},
        )
        assert resp.status_code == 200
        assert diarizer.offline_calls == 1
        body = resp.json()
        assert body["text"] == "你好欢迎"
        assert [s["speaker"] for s in body["segments"]] == ["说话人1", "说话人2"]
        assert len(body["speaker_segments"]) == 2
        assert body["speaker_segments"][0]["speaker"] == "说话人1"

        # SRT includes speaker prefixes
        srt = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", _wav_bytes(audio), "audio/wav")},
            data={"response_format": "srt", "enable_speaker_diarization": "true"},
        )
        assert srt.status_code == 200
        assert "说话人1: 你好" in srt.text
        assert "说话人2: 欢迎" in srt.text


def test_offline_diarization_errors_503_when_unconfigured_and_502_on_failure():
    audio = _speech(1.0)
    app_no_diarizer = create_app(Settings(backend="mlx"), backend=FakeBackend())
    with TestClient(app_no_diarizer) as client:
        assert client.get("/health").json()["diarization"] == {"enabled": False, "ready": False}
        resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", _wav_bytes(audio), "audio/wav")},
            data={"enable_speaker_diarization": "true"},
        )
        assert resp.status_code == 503

    app_failing = create_app(
        Settings(backend="mlx"),
        backend=FakeBackend(),
        diarizer=FakeDiarizer(fail_offline=True),
    )
    with TestClient(app_failing) as client:
        resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", _wav_bytes(audio), "audio/wav")},
            data={"enable_speaker_diarization": "true"},
        )
        assert resp.status_code == 502


# --- 3. Realtime WS /v1/stream with speaker events ---


def test_realtime_stream_emits_speaker_events_before_done_and_honors_opt_out(monkeypatch):
    monkeypatch.setattr(stream_mod, "check_socket", lambda ws, api_key=None: None)
    utterances = iter(["第一句。", "第二句。"])
    backend = FakeBackend(lambda clip, _: next(utterances, ""))
    diarizer = FakeDiarizer(
        stream_factory=lambda: FakeDiarizerStream(
            label_fn=lambda seg_id, s, e: "说话人1" if seg_id == 1 else "说话人2",
            delay_samples=int(RATE * 0.5),
        )
    )
    app = create_app(Settings(backend="mlx"), backend=backend, diarizer=diarizer)
    app.state.realtime_config = RealtimeConfig(
        endpoint=EndpointConfig(speech_start_ms=60, pause_ms=240),
        enable_previews=False,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({})
            ready = ws.receive_json()
            assert ready == {"type": "ready", "sample_rate": RATE, "diarization": True}

            # Two distinct utterances separated by a pause
            stream_audio = np.concatenate(
                [_speech(0.4), _silence(0.5), _speech(0.4), _silence(0.4)]
            )
            step = RATE // 10
            for i in range(0, len(stream_audio), step):
                ws.send_bytes(_f32_to_pcm16(stream_audio[i : i + step]))
            ws.send_text("end")

            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] in ("done", "error"):
                    break

        assert events[-1]["type"] == "done"
        assert events[-1]["text"] == "第一句。第二句。"
        finals = [e for e in events if e["type"] == "final"]
        speakers = [e for e in events if e["type"] == "speaker"]
        assert [(f["id"], f["text"]) for f in finals] == [(1, "第一句。"), (2, "第二句。")]
        assert [(s["id"], s["speaker"]) for s in speakers] == [(1, "说话人1"), (2, "说话人2")]
        # Every SpeakerEvent arrives after its FinalEvent and before DoneEvent
        for seg_id in (1, 2):
            f_idx = next(
                i for i, e in enumerate(events) if e["type"] == "final" and e["id"] == seg_id
            )
            s_idx = next(
                i for i, e in enumerate(events) if e["type"] == "speaker" and e["id"] == seg_id
            )
            assert f_idx < s_idx < len(events) - 1

        # Opting out via handshake disables diarization for this connection
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({"enable_speaker_diarization": False})
            ready = ws.receive_json()
            assert ready == {"type": "ready", "sample_rate": RATE, "diarization": False}
            ws.send_text("end")
            assert ws.receive_json()["type"] == "done"


def test_realtime_stream_degrades_gracefully_when_diarizer_fails(monkeypatch):
    monkeypatch.setattr(stream_mod, "check_socket", lambda ws, api_key=None: None)
    backend = FakeBackend(lambda clip, _: "继续正常转写。")
    diarizer = FakeDiarizer(
        stream_factory=lambda: FakeDiarizerStream(fail_on_feed=True, fail_on_finish=True)
    )
    app = create_app(Settings(backend="mlx"), backend=backend, diarizer=diarizer)
    app.state.realtime_config = RealtimeConfig(
        endpoint=EndpointConfig(speech_start_ms=60, pause_ms=240),
        enable_previews=False,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/v1/stream") as ws:
            ws.send_json({})
            assert ws.receive_json()["type"] == "ready"
            ws.send_bytes(_f32_to_pcm16(_speech(0.4)))
            ws.send_text("end")
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] in ("done", "error"):
                    break

    assert events[-1]["type"] == "done"
    assert events[-1]["text"] == "继续正常转写。"
    speakers = [e for e in events if e["type"] == "speaker"]
    assert len(speakers) == 1
    assert speakers[0]["speaker"] is None


def test_realtime_session_clear_closes_diarizer_and_drops_stale_speakers():
    class SimpleScheduler:
        async def decode(self, clips: list[Clip], *, priority: str = "final") -> list[Hypothesis]:
            return [Hypothesis(c.id, "第二轮。", "eos") for c in clips]

    async def run():
        diarizer = FakeDiarizer(
            stream_factory=lambda: FakeDiarizerStream(
                label_fn=lambda seg_id, s, e: "说话人1",
                delay_samples=0,
            ),
        )
        session = RealtimeSession(
            SimpleScheduler(),
            config=RealtimeConfig(
                endpoint=EndpointConfig(speech_start_ms=60, pause_ms=200),
                enable_previews=False,
            ),
            diarizer=diarizer,
        )
        await session.push_audio(_speech(0.3))
        first_stream = diarizer.streams[0]
        await session.clear()
        assert first_stream.closed is True

        await session.push_audio(_speech(0.3))
        text = await session.finish_turn()
        assert text == "第二轮。"
        events = session.drain_events_nowait()
        speaker_events = [e for e in events if isinstance(e, SpeakerEvent)]
        assert len(speaker_events) == 1
        assert speaker_events[0].turn_id == 2
        assert speaker_events[0].speaker == "说话人1"
        await session.close()

    asyncio.run(run())


# --- 4. LocalDiarizer in-process adapter & settings ---


class _FakeLocalStream:
    def __init__(
        self,
        *,
        fail_on_advance: bool = False,
        block_event: threading.Event | None = None,
        block_on_finish: threading.Event | None = None,
        active_counter: list[int] | None = None,
    ) -> None:
        self.samples = 0
        self.pending: deque[tuple[int, int, int]] = deque()
        self.fail_on_advance = fail_on_advance
        self.block_event = block_event
        self.block_on_finish = block_on_finish
        self.active_counter = active_counter

    def feed(self, pcm: np.ndarray) -> None:
        self.samples += len(pcm)

    def track(self, segment_id: int, start_sample: int, end_sample: int) -> None:
        self.pending.append((segment_id, start_sample, end_sample))

    def advance(self) -> list[tuple[int, str | None]]:
        if self.active_counter is not None:
            self.active_counter[0] += 1
            self.active_counter[1] = max(self.active_counter[1], self.active_counter[0])
        try:
            if self.block_event is not None:
                self.block_event.wait(timeout=5.0)
            if self.fail_on_advance:
                raise RuntimeError("nemotron error")
            return self.ready()
        finally:
            if self.active_counter is not None:
                self.active_counter[0] -= 1

    def ready(self) -> list[tuple[int, str | None]]:
        out: list[tuple[int, str | None]] = []
        while self.pending and self.samples >= self.pending[0][2]:
            seg_id, _, _ = self.pending.popleft()
            out.append((seg_id, f"说话人{seg_id}"))
        return out

    def finish(self) -> list[tuple[int, str | None]]:
        if self.block_on_finish is not None:
            self.block_on_finish.wait(timeout=5.0)
        out: list[tuple[int, str | None]] = []
        while self.pending:
            seg_id, _, _ = self.pending.popleft()
            out.append((seg_id, f"说话人{seg_id}"))
        return out


class _FakeLocalEngine:
    def __init__(
        self,
        *,
        fail_stream: bool = False,
        block_event: threading.Event | None = None,
        block_on_finish: threading.Event | None = None,
        active_counter: list[int] | None = None,
    ) -> None:
        self.fail_stream = fail_stream
        self.block_event = block_event
        self.block_on_finish = block_on_finish
        self.active_counter = active_counter

    def diarize_pcm(self, pcm: np.ndarray) -> list[SpeakerSpan]:
        if self.active_counter is not None:
            self.active_counter[0] += 1
            self.active_counter[1] = max(self.active_counter[1], self.active_counter[0])
        try:
            if self.block_event is not None:
                self.block_event.wait(timeout=5.0)
            if len(pcm) == 0:
                return []
            mid = len(pcm) // 2
            return [
                SpeakerSpan(0, mid, "说话人1", 0.95),
                SpeakerSpan(mid, len(pcm), "说话人2", 0.9),
            ]
        finally:
            if self.active_counter is not None:
                self.active_counter[0] -= 1

    def create_stream(self) -> _FakeLocalStream:
        return _FakeLocalStream(
            fail_on_advance=self.fail_stream,
            block_event=self.block_event,
            block_on_finish=self.block_on_finish,
            active_counter=self.active_counter,
        )


def test_local_diarizer_offline_and_streaming_lifecycle():
    async def run():
        diarizer = LocalDiarizer("/unused", engine=_FakeLocalEngine())
        assert await diarizer.healthy() is True
        spans = await diarizer.diarize(_speech(2.0))
        assert [s.speaker for s in spans] == ["说话人1", "说话人2"]

        stream = diarizer.open_stream()
        await stream.feed(_speech(0.5))
        await stream.track(1, 0, 8000)
        await stream.track(2, 8000, 16000)
        labels = await stream.finish()
        assert labels == [(1, "说话人1"), (2, "说话人2")]
        await stream.close()

        # Failing streaming engine degrades to None instead of raising
        failing = LocalDiarizer("/unused", engine=_FakeLocalEngine(fail_stream=True))
        bad_stream = failing.open_stream()
        await bad_stream.track(1, 0, 8000)
        await bad_stream.feed(_speech(0.5))
        degraded = await bad_stream.finish()
        assert degraded == [(1, None)]
        await bad_stream.close()

        await diarizer.close()
        assert await diarizer.healthy() is False

    asyncio.run(run())


def test_local_diarizer_bounds_queue_shares_semaphore_and_times_out_finish():
    async def run():
        # 1. Queue overflow degrades remaining tracked segments to None without blocking
        gate = threading.Event()
        diarizer = LocalDiarizer(
            "/unused",
            engine=_FakeLocalEngine(block_event=gate),
            stream_queue_size=2,
            stream_finish_timeout=0.5,
        )
        stream = diarizer.open_stream()
        await stream.feed(_speech(0.1))  # picked up by worker and blocked on gate
        await asyncio.sleep(0.02)
        await stream.track(1, 0, 1600)
        await stream.feed(_speech(0.1))
        await stream.feed(_speech(0.1))  # exceeds max_queue_size=2 -> degrades cleanly
        labels = await stream.finish()
        gate.set()
        assert labels == [(1, None)]
        await stream.close()

        # 2. Finish timeout degrades remaining segments promptly
        finish_gate = threading.Event()
        slow_diarizer = LocalDiarizer(
            "/unused",
            engine=_FakeLocalEngine(block_on_finish=finish_gate),
            stream_finish_timeout=0.05,
        )
        slow_stream = slow_diarizer.open_stream()
        await slow_stream.track(7, 0, 1600)
        t0 = time.monotonic()
        timed_out = await slow_stream.finish()
        elapsed = time.monotonic() - t0
        finish_gate.set()
        assert timed_out == [(7, None)]
        assert elapsed < 1.0
        await slow_stream.close()

        # 3. Shared semaphore caps offline + streaming concurrency together
        counter = [0, 0]
        shared_gate = threading.Event()
        capped = LocalDiarizer(
            "/unused",
            engine=_FakeLocalEngine(block_event=shared_gate, active_counter=counter),
            max_concurrency=1,
        )
        s = capped.open_stream()
        await s.feed(_speech(0.1))
        offline_task = asyncio.create_task(capped.diarize(_speech(0.2)))
        await asyncio.sleep(0.03)
        shared_gate.set()
        await offline_task
        await s.finish()
        await s.close()
        assert counter[1] == 1

    asyncio.run(run())


def test_realtime_session_times_out_stalled_diarizer_finish_and_emits_done():
    class SimpleScheduler:
        async def decode(self, clips: list[Clip], *, priority: str = "final") -> list[Hypothesis]:
            return [Hypothesis(c.id, "说完。", "eos") for c in clips]

    class HangingDiarizerStream(FakeDiarizerStream):
        async def finish(self) -> list[tuple[int, str | None]]:
            await asyncio.sleep(5.0)
            return []

    async def run():
        diarizer = FakeDiarizer(
            stream_factory=lambda: HangingDiarizerStream(delay_samples=RATE * 60)
        )
        session = RealtimeSession(
            SimpleScheduler(),
            config=RealtimeConfig(
                endpoint=EndpointConfig(speech_start_ms=60, pause_ms=200),
                enable_previews=False,
                diarizer_finish_timeout_s=0.05,
            ),
            diarizer=diarizer,
        )
        await session.push_audio(_speech(0.3))
        t0 = time.monotonic()
        text = await session.finish_turn()
        elapsed = time.monotonic() - t0
        assert text == "说完。"
        assert elapsed < 1.0
        assert diarizer.streams[0].closed is True
        events = session.drain_events_nowait()
        assert any(isinstance(e, SpeakerEvent) and e.speaker is None for e in events)
        assert events[-1].__class__.__name__ == "DoneEvent"
        await session.close()

    asyncio.run(run())


def test_settings_and_diarizer_assets_validation():
    cfg = Settings(
        backend="mlx",
        diarizer_model_dir="/models/nemotron-3-diarization",
        diarizer_cpu_threads=4,
        diarizer_max_concurrency=2,
    )
    assert cfg.diarizer_model_dir == "/models/nemotron-3-diarization"
    with pytest.raises(ValueError):
        Settings(backend="mlx", diarizer_cpu_threads=0)
    assert set(DIARIZER_FILES.keys()) == {
        "config.json",
        "processor_config.json",
        "model.safetensors",
    }
