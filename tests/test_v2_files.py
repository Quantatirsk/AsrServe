"""Gateway integration with actual multipart, decoding, scheduling and WebSockets."""

import asyncio
import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.backends.protocol import MODEL, RATE, Hypothesis
from app.config import Settings
from app.core import audio
from app.core.segmenter import find_segment_boundaries
from app.core.transcript import Segment, subtitles
from app.main import create_app

PATH = "/v1/audio/transcriptions"


def wav(size=RATE, *, amplitude=500, rate=RATE, channels=1):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((channels, 2, rate, 0, "NONE", ""))
        f.writeframes(np.full(size * channels, amplitude, dtype="<i2").tobytes())
    return buf.getvalue()


class Model:
    def __init__(self):
        self.ready = False
        self.calls = []
        self.limit = RATE * 30

    async def start(self):
        self.ready = True

    async def healthy(self):
        return self.ready

    async def decode_batch(self, clips):
        self.calls.extend(clips)
        return [
            Hypothesis(
                c.id,
                "Hello" if not c.start_sample else "again.",
                "length" if len(c.pcm) > self.limit else "eos",
            )
            for c in reversed(clips)
        ]

    async def close(self):
        self.ready = False


@pytest.fixture
def client():
    model = Model()
    with TestClient(create_app(Settings(), backend=model)) as conn:
        yield conn, model
    assert not model.ready


def send(client, data=None, raw=None, **kwargs):
    return client.post(
        PATH,
        files={"file": ("voice.wav", wav() if raw is None else raw, "audio/wav")},
        data=data,
        **kwargs,
    )


def test_minimal_and_discovery(client):
    conn, model = client
    assert conn.get("/health").json()["ready"]
    assert conn.get("/v1/models").json()["data"][0]["id"] == MODEL
    assert conn.get("/v1/config").status_code == 404
    assert "/v1/stream" in conn.get("/realtime").text
    assert "registerProcessor" in conn.get("/realtime/recorder.js").text
    assert send(conn).json() == {"text": "Hello"}
    assert model.calls[0].language is None
    assert (
        send(conn, {"response_format": "text", "model": MODEL, "language": "auto"}).text == "Hello"
    )
    schema = conn.get("/openapi.json").json()["paths"][PATH]["post"]["requestBody"]
    assert set(schema["content"]["multipart/form-data"]["schema"]["properties"]) == {
        "file",
        "model",
        "language",
        "response_format",
        "enable_speaker_diarization",
    }
    model.ready = False
    assert conn.get("/health").status_code == 503


@pytest.mark.parametrize(
    "name",
    [
        "audio_address",
        "temperature",
        "word_timestamps",
        "prompt",
        "hotwords",
        "keywords",
        "enable_speaker_diarization",
        "timestamp_granularities[]",
        "unknown",
        "response_format",
        "model",
        "language",
    ],
)
def test_reject_old_or_invalid(client, name):
    conn, model = client
    assert send(conn, {name: "invalid"}).status_code == 400
    assert not model.calls


def test_malformed_uploads(client, monkeypatch):
    conn, model = client
    assert conn.post(PATH).status_code == 400
    assert (
        conn.post(
            PATH,
            files=[
                ("file", ("t.wav", wav())),
                ("language", (None, "en")),
                ("language", (None, "zh")),
            ],
        ).status_code
        == 400
    )
    assert send(conn, raw=b"").status_code == 400
    assert send(conn, raw=wav()[:-2]).status_code == 400
    assert send(conn, raw=b"garbage").status_code == 400
    monkeypatch.setattr(audio, "MAX_SECONDS", 1)
    assert send(conn, raw=wav(RATE + 1)).status_code == 413
    monkeypatch.setattr("app.api.files.MAX_UPLOAD", 1)
    assert send(conn, raw=wav(4 * RATE)).status_code == 413
    assert send(conn).status_code == 413
    assert not model.calls


def test_truncated_multipart_never_decodes_completed_file(client):
    conn, model = client
    body = (
        b'--test\r\nContent-Disposition: form-data; name="file"; filename="voice.wav"\r\n\r\n'
        + wav()
        + b'\r\n--test\r\nContent-Disposition: form-data; name="prompt"\r\n\r\nunclosed'
    )
    response = conn.post(
        PATH, content=body, headers={"content-type": "multipart/form-data; boundary=test"}
    )
    assert response.status_code == 400 and not model.calls


def test_auth_and_origin_before_work():
    model = Model()
    with TestClient(create_app(Settings(api_key="secret"), backend=model)) as conn:
        assert conn.get("/health").status_code == 401
        assert send(conn).status_code == 401
        headers = {"Authorization": "Bearer secret"}
        assert send(conn, headers={**headers, "Origin": "https://other.invalid"}).status_code == 401
        assert send(conn, headers=headers).status_code == 200
        with conn.websocket_connect("/v1/stream?token=secret") as ws:
            ws.send_json({})
            assert ws.receive_json()["type"] == "error"
        with conn.websocket_connect(
            "/v1/stream", headers={"Origin": "https://other.invalid"}
        ) as ws:
            ws.send_json({"api_key": "secret"})
            assert ws.receive_json()["code"] == "unauthorized"
        with conn.websocket_connect("/v1/stream") as ws:
            ws.send_json({"api_key": "secret", "language": "zh"})
            assert ws.receive_json()["type"] == "ready"
            ws.send_bytes(wav()[44:])
            ws.send_text("end")
            events = []
            while True:
                item = ws.receive_json()
                events.append(item)
                if item["type"] in ("error", "done"):
                    break
            assert events[-1]["type"] == "done" and events[-1]["text"] == "Hello"
            assert sum(e["type"] == "final" for e in events) == 1


def test_real_audio_converter(client):
    conn, model = client
    response = send(
        conn,
        {"language": "en", "response_format": "verbose_json"},
        wav(44100, rate=44100, channels=2),
    )
    assert response.status_code == 200, response.text
    assert response.json()["duration"] == pytest.approx(1, abs=0.01)
    assert model.calls[0].language == "en" and model.calls[0].pcm.dtype == np.float32


def test_long_and_truncation(client):
    conn, model = client
    r = send(conn, {"response_format": "verbose_json"}, wav(30 * RATE + 1))
    assert r.status_code == 200
    data = r.json()
    assert (
        "language" not in data
        and "words" not in data
        and "x-word-timestamp-method" not in r.headers
    )
    assert data["text"] == "Hello again."
    a, b = data["segments"]
    assert (
        a["start"] == 0
        and a["end"] == b["start"]
        and b["end"] == data["duration"] == (30 * RATE + 1) / RATE
    )
    model.limit = 3 * RATE
    assert send(conn, raw=wav(4 * RATE)).json() == {"text": "Hello again."}
    model.limit = 0
    assert send(conn, raw=wav(4 * RATE)).status_code == 502


def test_subtitles_and_zero(client):
    conn, model = client
    assert send(conn, raw=wav(amplitude=0)).json() == {"text": ""}
    assert not model.calls
    for fmt in ["vtt", "srt"]:
        response = send(conn, {"response_format": fmt}, wav(11 * RATE))
        assert response.status_code == 200
        assert response.text.count("-->") == 2
        assert response.text.startswith("WEBVTT") == (fmt == "vtt")
    assert max(len(c.pcm) for c in model.calls) <= RATE * 10
    assert "00:01:00,000" in subtitles([Segment(0, 60 * RATE - 1, "ok")], vtt=False)


@pytest.mark.parametrize("size", [480000, 480001, 480040, 480239, 480399, 959999, 960001, 2161920])
def test_exact_sample_boundaries(size):
    pcm = np.random.default_rng(size).standard_normal(size, dtype=np.float32)
    spans = find_segment_boundaries(pcm)
    assert all(0 < b - a <= 480000 for a, b in spans)
    np.testing.assert_array_equal(np.concatenate([pcm[a:b] for a, b in spans]), pcm)


def test_server_dispatch_offline_concurrently():
    class Parallel(Model):
        async def decode_batch(self, clips):
            assert len(clips) == 1
            if clips[0].start_sample == 0:
                await asyncio.wait_for(self.started.wait(), 2)
            else:
                self.started.set()
            return await super().decode_batch(clips)

    model = Parallel()
    model.started = asyncio.Event()
    with TestClient(
        create_app(Settings(backend="vllm", vllm_url="http://vllm:8000"), backend=model)
    ) as conn:
        assert send(conn, raw=wav(31 * RATE)).json() == {"text": "Hello again."}
        assert model.calls[-1].start_sample == 0


def test_server_pipelines_more_than_four_clips_and_bisects_without_deadlock():
    class WideParallel(Model):
        def __init__(self):
            super().__init__()
            self.inflight = 0
            self.peak_inflight = 0
            self.five_active = asyncio.Event()

        async def decode_batch(self, clips):
            assert len(clips) == 1
            clip = clips[0]
            self.inflight += 1
            self.peak_inflight = max(self.peak_inflight, self.inflight)
            if self.inflight >= 5:
                self.five_active.set()
            try:
                await asyncio.wait_for(self.five_active.wait(), 2)
                return [Hypothesis(clip.id, f"seg{clip.start_sample}", "eos")]
            finally:
                self.inflight -= 1

    model = WideParallel()
    settings = Settings(
        backend="vllm",
        vllm_url="http://vllm:8000",
        scheduler_workers=8,
        file_clip_concurrency=6,
    )
    with TestClient(create_app(settings, backend=model)) as conn:
        # 155 s audio -> 6+ segments; verifies >4 clips run in flight concurrently in order.
        resp = send(conn, {"response_format": "verbose_json"}, raw=wav(155 * RATE))
        assert resp.status_code == 200
        segs = resp.json()["segments"]
        assert len(segs) >= 6
        assert model.peak_inflight >= 5
        assert [s["text"] for s in segs] == [f"seg{round(s['start'] * RATE)}" for s in segs]

    # Verify bisect works with file_clip_concurrency=1 (no semaphore deadlock on recursion).
    bisect_model = Model()
    bisect_model.limit = 20 * RATE
    narrow_settings = Settings(
        backend="vllm",
        vllm_url="http://vllm:8000",
        scheduler_workers=4,
        file_clip_concurrency=1,
    )
    with TestClient(create_app(narrow_settings, backend=bisect_model)) as conn:
        resp = send(conn, {"response_format": "verbose_json"}, raw=wav(50 * RATE))
        assert resp.status_code == 200
        assert len(resp.json()["segments"]) >= 3


def test_many_concurrent_files_do_not_overflow_scheduler_capacity():
    """Regression: many concurrent files must share offline slots without BusyError."""
    from app.core.scheduler import Scheduler
    from app.core.transcript import transcribe

    class SlowModel(Model):
        async def decode_batch(self, clips):
            await asyncio.sleep(0.01)
            return [Hypothesis(c.id, f"t{c.start_sample}", "eos") for c in clips]

    async def _run():
        sched = Scheduler(SlowModel(), workers=4, capacity=4)
        sched.start()
        try:
            pcm = np.full(130 * RATE, 0.2, dtype=np.float32)  # ~6 segments per file
            # 8 concurrent files * 6 segments = 48 clips >> scheduler capacity=4
            results = await asyncio.gather(
                *(transcribe(sched, pcm, "en", short=False, max_concurrency=8) for _ in range(8))
            )
            assert len(results) == 8
            assert all(len(segs) >= 5 for segs in results)
        finally:
            await sched.close()

    asyncio.run(_run())
