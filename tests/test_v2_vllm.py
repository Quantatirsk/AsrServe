"""Contract and resilience tests for VllmBackend using httpx.MockTransport."""

from __future__ import annotations

import asyncio
import io
import wave
from email.parser import BytesParser
from email.policy import default as email_policy

import httpx
import numpy as np
import pytest

from app.backends.protocol import RATE, Backend, BackendError, Clip, Hypothesis
from app.backends.vllm_http import PROBE_SAMPLES, VLLM_MODEL, VllmBackend


def _make_clip(
    clip_id: int,
    *,
    num_samples: int = 1600,
    language: str | None = None,
    amplitude: float = 0.25,
) -> Clip:
    t = np.linspace(0.0, 1.0, num_samples, endpoint=False, dtype=np.float32)
    pcm = (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    return Clip(
        id=clip_id,
        start_sample=clip_id * num_samples,
        end_sample=(clip_id + 1) * num_samples,
        pcm=pcm,
        language=language,
    )


def _parse_multipart(request: httpx.Request) -> dict[str, tuple[str | None, str | None, bytes]]:
    content_type = request.headers.get("content-type")
    assert content_type is not None and content_type.startswith("multipart/form-data")
    raw = (f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n").encode(
        "ascii"
    ) + request.content
    msg = BytesParser(policy=email_policy).parsebytes(raw)
    assert msg.is_multipart()
    parts: dict[str, tuple[str | None, str | None, bytes]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        part_ct = part.get_content_type()
        payload = part.get_payload(decode=True)
        assert isinstance(name, str)
        assert isinstance(payload, bytes)
        parts[name] = (filename, part_ct, payload)
    return parts


def _read_wav(wav_bytes: bytes) -> tuple[int, int, int, np.ndarray]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    samples = np.frombuffer(frames, dtype="<i2")
    return channels, sampwidth, framerate, samples


def test_constructor_validation_and_trust_env_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")

    with pytest.raises(ValueError):
        VllmBackend("")
    with pytest.raises(ValueError):
        VllmBackend("cohere-vllm:8000")
    with pytest.raises(ValueError):
        VllmBackend("ftp://cohere-vllm:8000")
    with pytest.raises(ValueError):
        VllmBackend("http://cohere-vllm:8000", max_concurrency=0)

    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"text": "ok"}))
    backend = VllmBackend("http://cohere-vllm:8000", transport=transport)
    assert backend._client._trust_env is False

    # Protocol shape check
    for attr in ("start", "healthy", "decode_batch", "close"):
        assert callable(getattr(backend, attr))
    assert Backend is not None

    asyncio.run(backend.close())


def test_multipart_wav_fixed_model_optional_language_and_auth() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        parts = _parse_multipart(request)
        assert parts["model"][2] == VLLM_MODEL.encode("utf-8")
        assert parts["response_format"][2] == b"json"
        filename, part_ct, wav_bytes = parts["file"]
        assert filename == "clip.wav"
        assert part_ct == "audio/wav"
        channels, sampwidth, framerate, samples = _read_wav(wav_bytes)
        assert (channels, sampwidth, framerate) == (1, 2, RATE)
        assert len(samples) == 1600
        lang = parts["language"][2].decode("utf-8") if "language" in parts else "none"
        return httpx.Response(200, json={"text": f"lang={lang}"})

    async def scenario() -> None:
        b_no_auth = VllmBackend(
            "http://cohere-vllm:8000/",
            transport=httpx.MockTransport(handler),
        )
        res_auto = await b_no_auth.decode_batch([_make_clip(1, language=None)])
        assert res_auto == [Hypothesis(id=1, text="lang=none", finish_reason="unknown")]
        assert "authorization" not in seen[-1].headers
        assert str(seen[-1].url) == "http://cohere-vllm:8000/v1/audio/transcriptions"
        assert "language" not in _parse_multipart(seen[-1])
        await b_no_auth.close()

        b_auth = VllmBackend(
            "http://proxy.internal:8080/asr",
            api_key="vllm-token-123",
            transport=httpx.MockTransport(handler),
        )
        res_zh = await b_auth.decode_batch([_make_clip(2, language="zh")])
        assert res_zh == [Hypothesis(id=2, text="lang=zh", finish_reason="unknown")]
        assert seen[-1].headers.get("authorization") == "Bearer vllm-token-123"
        assert str(seen[-1].url) == "http://proxy.internal:8080/asr/v1/audio/transcriptions"
        assert _parse_multipart(seen[-1])["language"][2] == b"zh"
        await b_auth.close()

    asyncio.run(scenario())


def test_empty_text_and_finish_reason_mapping() -> None:
    responses = iter(
        [
            httpx.Response(200, json={"text": ""}),
            httpx.Response(200, json={"text": "done", "finish_reason": "stop"}),
            httpx.Response(200, json={"text": "done2", "finish_reason": "eos"}),
            httpx.Response(200, json={"text": "trunc", "finish_reason": "length"}),
            httpx.Response(200, json={"text": "other", "finish_reason": "unexpected"}),
        ]
    )

    backend = VllmBackend(
        "http://cohere-vllm:8000",
        transport=httpx.MockTransport(lambda req: next(responses)),
    )

    async def scenario() -> None:
        try:
            r0 = await backend.decode_batch([_make_clip(10)])
            r1 = await backend.decode_batch([_make_clip(11)])
            r2 = await backend.decode_batch([_make_clip(12)])
            r3 = await backend.decode_batch([_make_clip(13)])
            r4 = await backend.decode_batch([_make_clip(14)])
            assert r0 == [Hypothesis(id=10, text="", finish_reason="unknown")]
            assert r1 == [Hypothesis(id=11, text="done", finish_reason="eos")]
            assert r2 == [Hypothesis(id=12, text="done2", finish_reason="eos")]
            assert r3 == [Hypothesis(id=13, text="trunc", finish_reason="length")]
            assert r4 == [Hypothesis(id=14, text="other", finish_reason="unknown")]
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_start_short_audio_probe_and_routine_health_check() -> None:
    paths: list[tuple[str, str]] = []
    health_status = 200

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append((request.method, request.url.path))
        if request.url.path == "/v1/audio/transcriptions":
            parts = _parse_multipart(request)
            assert parts["model"][2] == b"cohere"
            assert "language" not in parts
            channels, sampwidth, framerate, samples = _read_wav(parts["file"][2])
            assert (channels, sampwidth, framerate) == (1, 2, RATE)
            assert len(samples) == PROBE_SAMPLES
            return httpx.Response(200, json={"text": ""})
        if request.url.path == "/health":
            return httpx.Response(health_status)
        raise AssertionError(f"Unexpected path: {request.url.path}")

    async def scenario() -> None:
        nonlocal health_status
        backend = VllmBackend(
            "http://cohere-vllm:8000",
            api_key="probe-key",
            transport=httpx.MockTransport(handler),
        )
        await backend.start()
        assert paths == [("POST", "/v1/audio/transcriptions")]

        assert await backend.healthy() is True
        assert paths[-1] == ("GET", "/health")

        health_status = 503
        assert await backend.healthy() is False

        await backend.close()
        assert await backend.healthy() is False

    asyncio.run(scenario())


def test_start_probe_failure_raises_backend_error() -> None:
    backend = VllmBackend(
        "http://cohere-vllm:8000",
        transport=httpx.MockTransport(lambda req: httpx.Response(503, text="loading")),
    )

    async def scenario() -> None:
        try:
            with pytest.raises(BackendError, match="503"):
                await backend.start()
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_healthy_does_not_block_on_full_inference_semaphore() -> None:
    decode_started = asyncio.Event()
    release_decode = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            decode_started.set()
            await release_decode.wait()
            return httpx.Response(200, json={"text": "done"})
        if request.url.path == "/health":
            return httpx.Response(200)
        raise AssertionError(f"Unexpected path: {request.url.path}")

    async def scenario() -> None:
        backend = VllmBackend(
            "http://cohere-vllm:8000",
            transport=httpx.MockTransport(handler),
            max_concurrency=1,
        )
        try:
            decode_task = asyncio.create_task(backend.decode_batch([_make_clip(1)]))
            await decode_started.wait()
            assert await asyncio.wait_for(backend.healthy(), timeout=1.0) is True
            release_decode.set()
            res = await decode_task
            assert res == [Hypothesis(id=1, text="done", finish_reason="unknown")]
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_healthy_handles_network_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    backend = VllmBackend(
        "http://cohere-vllm:8000",
        transport=httpx.MockTransport(handler),
    )

    async def scenario() -> None:
        try:
            assert await backend.healthy() is False
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_out_of_order_protection_and_bounded_concurrency() -> None:
    # Distinct sample counts identify each clip inside the mock transport.
    clip_specs = [
        (30, 3200, "first-slow"),
        (10, 2400, "second-fast"),
        (20, 4000, "third-mid"),
        (5, 1600, "fourth-fast"),
        (99, 4800, "fifth"),
        (7, 2000, "sixth"),
    ]
    by_len = {n: text for _, n, text in clip_specs}

    in_flight = 0
    max_in_flight = 0
    completion_order: list[str] = []
    two_active = asyncio.Event()
    second_done = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        parts = _parse_multipart(request)
        _, _, _, samples = _read_wav(parts["file"][2])
        text = by_len[len(samples)]
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if in_flight == 2:
            two_active.set()
        try:
            if text == "first-slow":
                await second_done.wait()
            elif text == "second-fast":
                await two_active.wait()
                completion_order.append(text)
                second_done.set()
                return httpx.Response(200, json={"text": text})
            else:
                await asyncio.sleep(0)
            completion_order.append(text)
            return httpx.Response(200, json={"text": text})
        finally:
            in_flight -= 1

    clips = [_make_clip(cid, num_samples=n) for cid, n, _ in clip_specs]

    async def scenario() -> None:
        backend = VllmBackend(
            "http://cohere-vllm:8000",
            transport=httpx.MockTransport(handler),
            max_concurrency=2,
        )
        try:
            assert await backend.decode_batch([]) == []
            hyps = await backend.decode_batch(clips)
            assert [h.id for h in hyps] == [30, 10, 20, 5, 99, 7]
            assert [h.text for h in hyps] == [text for _, _, text in clip_specs]
            assert max_in_flight == 2
            # Slow first clip must finish after second-fast, proving reordering was handled.
            assert completion_order[0] == "second-fast"
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_duplicate_clip_ids_rejected() -> None:
    backend = VllmBackend(
        "http://cohere-vllm:8000",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"text": "ok"})),
    )

    async def scenario() -> None:
        try:
            with pytest.raises(ValueError, match="Duplicate"):
                await backend.decode_batch([_make_clip(1), _make_clip(1)])
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_error_handling_redaction_and_invalid_payloads() -> None:
    secret = "super-secret-vllm-key"
    cases = [
        httpx.Response(401, text=f"invalid token {secret}"),
        httpx.Response(500, text="internal error"),
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json=["not", "a", "dict"]),
        httpx.Response(200, json={"missing": "text"}),
        httpx.Response(200, json={"text": 123}),
        httpx.Response(200, json={"text": "x" * 512}),
    ]
    it = iter(cases)

    backend = VllmBackend(
        "http://cohere-vllm:8000",
        api_key=secret,
        transport=httpx.MockTransport(lambda req: next(it)),
        max_response_bytes=128,
    )

    async def scenario() -> None:
        try:
            with pytest.raises(BackendError) as exc_401:
                await backend.decode_batch([_make_clip(1)])
            assert "401" in str(exc_401.value)
            assert secret not in str(exc_401.value)
            assert "[REDACTED]" in str(exc_401.value)

            for idx in range(2, len(cases) + 1):
                with pytest.raises(BackendError):
                    await backend.decode_batch([_make_clip(idx)])
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_timeout_network_and_non_finite_pcm_errors() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable", request=request)

    async def scenario() -> None:
        b_timeout = VllmBackend(
            "http://cohere-vllm:8000",
            transport=httpx.MockTransport(timeout_handler),
        )
        try:
            with pytest.raises(BackendError, match="timed out"):
                await b_timeout.decode_batch([_make_clip(1)])
        finally:
            await b_timeout.close()

        b_conn = VllmBackend(
            "http://cohere-vllm:8000",
            transport=httpx.MockTransport(connect_handler),
        )
        try:
            with pytest.raises(BackendError, match="ConnectError"):
                await b_conn.decode_batch([_make_clip(2)])
        finally:
            await b_conn.close()

        called = False

        def fail_if_called(request: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return httpx.Response(200, json={"text": "nope"})

        b_nan = VllmBackend(
            "http://cohere-vllm:8000",
            transport=httpx.MockTransport(fail_if_called),
        )
        try:
            bad_pcm = np.array([0.0, np.nan, 0.1], dtype=np.float32)
            bad_clip = Clip(id=3, start_sample=0, end_sample=3, pcm=bad_pcm)
            with pytest.raises(BackendError, match="non-finite"):
                await b_nan.decode_batch([bad_clip])
            assert called is False
        finally:
            await b_nan.close()

    asyncio.run(scenario())


def test_partial_batch_failure_cancels_siblings_and_close_semantics() -> None:
    cancelled_siblings = 0
    slow_started = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal cancelled_siblings
        parts = _parse_multipart(request)
        _, _, _, samples = _read_wav(parts["file"][2])
        if len(samples) == 1600:
            await slow_started.wait()
            return httpx.Response(500, text="boom")
        slow_started.set()
        try:
            await asyncio.sleep(10.0)
            return httpx.Response(200, json={"text": "late"})
        except asyncio.CancelledError:
            cancelled_siblings += 1
            raise

    async def scenario() -> None:
        backend = VllmBackend(
            "http://cohere-vllm:8000",
            transport=httpx.MockTransport(handler),
            max_concurrency=2,
        )
        with pytest.raises(BackendError, match="500"):
            await backend.decode_batch(
                [
                    _make_clip(1, num_samples=3200),
                    _make_clip(2, num_samples=1600),
                ]
            )
        assert cancelled_siblings == 1

        await backend.close()
        await backend.close()  # idempotent

        with pytest.raises(BackendError, match="closed"):
            await backend.start()
        with pytest.raises(BackendError, match="closed"):
            await backend.decode_batch([_make_clip(3)])

    asyncio.run(scenario())


def test_external_cancellation_propagates() -> None:
    started = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(10.0)
        return httpx.Response(200, json={"text": "never"})

    async def scenario() -> None:
        backend = VllmBackend(
            "http://cohere-vllm:8000",
            transport=httpx.MockTransport(handler),
        )
        try:
            task = asyncio.create_task(backend.decode_batch([_make_clip(1)]))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_multi_worker_urls_probe_all_and_balance_clips() -> None:
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen_hosts.append(request.url.host)
        return httpx.Response(200, json={"text": f"ok:{request.url.host}", "finish_reason": "eos"})

    async def scenario() -> None:
        backend = VllmBackend(
            "http://worker-0:8000,http://worker-1:8000",
            transport=httpx.MockTransport(handler),
            max_concurrency=16,
        )
        try:
            await backend.start()
            assert set(seen_hosts) == {"worker-0", "worker-1"}
            seen_hosts.clear()
            assert await backend.healthy() is True

            clips = [_make_clip(i) for i in range(1, 7)]
            hyps = await backend.decode_batch(clips)
            assert [h.id for h in hyps] == list(range(1, 7))
            assert seen_hosts.count("worker-0") == 3
            assert seen_hosts.count("worker-1") == 3
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_large_clip_wav_encoding_offloaded_and_valid() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        parts = _parse_multipart(request)
        channels, sampwidth, framerate, samples = _read_wav(parts["file"][2])
        assert (channels, sampwidth, framerate) == (1, 2, RATE)
        assert len(samples) == RATE * 5
        return httpx.Response(200, json={"text": "five-seconds", "finish_reason": "eos"})

    async def scenario() -> None:
        backend = VllmBackend(
            "http://cohere-vllm:8000",
            transport=httpx.MockTransport(handler),
        )
        try:
            res = await backend.decode_batch([_make_clip(7, num_samples=RATE * 5)])
            assert res == [Hypothesis(id=7, text="five-seconds", finish_reason="eos")]
        finally:
            await backend.close()

    asyncio.run(scenario())
