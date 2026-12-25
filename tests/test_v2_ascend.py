"""Hardware-free and end-to-end contract tests for Ascend 910B (aarch64) worker."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import wave
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.backends.protocol import MAX_SAMPLES, RATE, BackendError, Clip, Hypothesis
from app.backends.vllm_http import VLLM_MODEL, VllmBackend
from app.config import Settings
from app.main import create_app
from worker.ascend import (
    ASCEND_ENCODER_HEAD_PAD,
    ASCEND_ENV_DEFAULTS,
    AscendTorchOps,
    apply_ascend_env_defaults,
    check_host_arch,
    init_ascend_ops,
    parse_npu_device,
)
from worker.server import SERVED_MODEL, WorkerSettings, create_worker_app


def _pcm16_wav_bytes(samples: int = 3200, *, rate: int = RATE, channels: int = 1) -> bytes:
    t = np.linspace(0.0, 1.0, samples * channels, endpoint=False, dtype=np.float32)
    pcm16 = np.rint(0.2 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class FakeAscendEngine:
    def __init__(self, *, delay_s: float = 0.0, fail: bool = False) -> None:
        self.delay_s = delay_s
        self.fail = fail
        self.warmed_up = False
        self.batches: list[list[Clip]] = []

    def warmup(self) -> None:
        self.warmed_up = True

    def device_info(self) -> dict[str, object]:
        return {
            "device": "npu:0",
            "dtype": "torch.bfloat16",
            "encoder_head_pad_to": ASCEND_ENCODER_HEAD_PAD,
            "arch": "aarch64",
        }

    def transcribe_batch(self, clips: list[Clip]) -> list[Hypothesis]:
        if self.delay_s > 0:
            import time

            time.sleep(self.delay_s)
        if self.fail:
            raise BackendError("Simulated NPU ACL execution error")
        self.batches.append(list(clips))
        return [
            Hypothesis(
                id=c.id,
                text=f"npu:{c.language or 'auto'}:{len(c.pcm)}",
                finish_reason="eos",
            )
            for c in clips
        ]


def test_served_model_matches_gateway_vllm_backend() -> None:
    assert SERVED_MODEL == VLLM_MODEL == "cohere"


def test_parse_npu_device_and_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ASCEND_DEVICE", raising=False)
    monkeypatch.setenv("ASCEND_NPU", "3")
    assert parse_npu_device() == ("npu:3", 3)
    assert parse_npu_device("npu") == ("npu:0", 0)
    assert parse_npu_device("npu:7") == ("npu:7", 7)

    with pytest.raises(ValueError, match="Expected Ascend device"):
        parse_npu_device("cuda:0")
    with pytest.raises(ValueError, match="Expected Ascend device"):
        parse_npu_device("npu:x")

    env: dict[str, str] = {"OMP_NUM_THREADS": "8"}
    applied = apply_ascend_env_defaults(env)
    assert applied["OMP_NUM_THREADS"] == "8"
    assert applied["PYTORCH_NPU_ALLOC_CONF"] == ASCEND_ENV_DEFAULTS["PYTORCH_NPU_ALLOC_CONF"]
    assert applied["HCCL_OP_EXPANSION_MODE"] == "AIV"
    assert applied["TASK_QUEUE_ENABLE"] == "1"


def test_aarch64_host_guard_and_mocked_torch_npu_init(monkeypatch: pytest.MonkeyPatch) -> None:
    assert check_host_arch(machine="aarch64", strict=True) == "aarch64"
    assert check_host_arch(machine="arm64", strict=True) == "arm64"
    with pytest.raises(RuntimeError, match="aarch64"):
        check_host_arch(machine="x86_64", strict=True)

    npu_ns = SimpleNamespace(
        is_available=Mock(return_value=True),
        device_count=Mock(return_value=2),
        set_device=Mock(),
        get_device_name=Mock(return_value="Ascend910B2"),
        synchronize=Mock(),
    )
    fake_torch = SimpleNamespace(
        npu=npu_ns,
        bfloat16="bf16",
        device=lambda s: f"dev({s})",
    )
    fake_torch_npu = SimpleNamespace(
        npu_rms_norm=Mock(side_effect=lambda x, w, epsilon: ("npu_normed", "rstd"))
    )
    monkeypatch.setattr("platform.machine", lambda: "aarch64")

    ops = init_ascend_ops(
        "npu:1",
        strict_aarch64=True,
        torch_mod=fake_torch,
        torch_npu_mod=fake_torch_npu,
    )
    assert isinstance(ops, AscendTorchOps)
    assert ops.device == "dev(npu:1)"
    assert ops.device_name == "Ascend910B2"
    assert ops.encoder_head_pad_to == 256
    npu_ns.set_device.assert_called_once_with(1)
    ops.synchronize()
    npu_ns.synchronize.assert_called_once_with("dev(npu:1)")

    # Out-of-range NPU index rejected cleanly
    with pytest.raises(RuntimeError, match="only 2 Ascend NPU"):
        init_ascend_ops(
            "npu:2", strict_aarch64=True, torch_mod=fake_torch, torch_npu_mod=fake_torch_npu
        )

    # Unavailable NPU driver rejected cleanly
    npu_ns.is_available.return_value = False
    with pytest.raises(RuntimeError, match="not available"):
        init_ascend_ops(
            "npu:0", strict_aarch64=True, torch_mod=fake_torch, torch_npu_mod=fake_torch_npu
        )


def test_worker_http_validation_and_bearer_auth() -> None:
    fake = FakeAscendEngine()
    app = create_worker_app(
        WorkerSettings(accelerator="ascend", api_key="npu-secret-key"),
        engine_factory=lambda: fake,
    )
    wav = _pcm16_wav_bytes(1600)
    headers = {"Authorization": "Bearer npu-secret-key"}

    with TestClient(app) as client:
        assert fake.warmed_up is True
        # /health stays accessible for container healthcheck without token
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["accelerator"] == "ascend"
        assert h.json()["encoder_head_pad_to"] == 256

        # Missing / wrong token rejected with 401
        assert (
            client.post(
                "/v1/audio/transcriptions",
                data={"model": "cohere"},
                files={"file": ("clip.wav", wav, "audio/wav")},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/v1/audio/transcriptions",
                headers={"Authorization": "Bearer wrong"},
                data={"model": "cohere"},
                files={"file": ("clip.wav", wav, "audio/wav")},
            ).status_code
            == 401
        )

        # Bad model / bad language / stereo WAV / wrong sample rate / oversize WAV rejected with 400
        assert (
            client.post(
                "/v1/audio/transcriptions",
                headers=headers,
                data={"model": "whisper-1"},
                files={"file": ("clip.wav", wav, "audio/wav")},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/audio/transcriptions",
                headers=headers,
                data={"model": "cohere", "language": "tlh"},
                files={"file": ("clip.wav", wav, "audio/wav")},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/audio/transcriptions",
                headers=headers,
                data={"model": "cohere"},
                files={"file": ("clip.wav", _pcm16_wav_bytes(1600, channels=2), "audio/wav")},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/audio/transcriptions",
                headers=headers,
                data={"model": "cohere"},
                files={"file": ("clip.wav", _pcm16_wav_bytes(1600, rate=24000), "audio/wav")},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/audio/transcriptions",
                headers=headers,
                data={"model": "cohere"},
                files={"file": ("clip.wav", _pcm16_wav_bytes(MAX_SAMPLES + 1), "audio/wav")},
            ).status_code
            == 400
        )

        # Valid request succeeds
        ok = client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            data={"model": "cohere", "language": "zh", "response_format": "json"},
            files={"file": ("clip.wav", wav, "audio/wav")},
        )
        assert ok.status_code == 200
        assert ok.json() == {"text": "npu:zh:1600", "finish_reason": "eos"}


def test_end_to_end_gateway_vllm_backend_to_ascend_worker_microbatching() -> None:
    """Verify AsrServe 2.0 gateway -> VllmBackend -> Ascend worker app with mixed-language coalescing."""
    fake = FakeAscendEngine(delay_s=0.015)
    worker_app = create_worker_app(
        WorkerSettings(
            accelerator="ascend",
            api_key="internal-910b-token",
            max_batch_size=4,
            batch_window_ms=25.0,
        ),
        engine_factory=lambda: fake,
    )

    async def scenario() -> None:
        async with worker_app.router.lifespan_context(worker_app):
            transport = httpx.ASGITransport(app=worker_app)
            backend = VllmBackend(
                "http://cohere-ascend:8000",
                api_key="internal-910b-token",
                transport=transport,
            )
            try:
                await backend.start()
                assert await backend.healthy() is True

                # Submit 4 clips concurrently with mixed languages (zh, en, None)
                clips = [
                    Clip(1, 0, 1600, np.zeros(1600, dtype=np.float32), "zh"),
                    Clip(2, 1600, 4800, np.zeros(3200, dtype=np.float32), "en"),
                    Clip(3, 4800, 7200, np.zeros(2400, dtype=np.float32), None),
                    Clip(4, 7200, 9200, np.zeros(2000, dtype=np.float32), "zh"),
                ]
                hyps = await backend.decode_batch(clips)
                assert [h.text for h in hyps] == [
                    "npu:zh:1600",
                    "npu:en:3200",
                    "npu:auto:2400",
                    "npu:zh:2000",
                ]
                assert all(h.finish_reason == "eos" for h in hyps)
                # Micro-batcher coalesced concurrent clips onto fewer NPU batch calls than 1+4
                assert any(len(batch) >= 2 for batch in fake.batches)

                # Also verify public FastAPI gateway /v1/audio/transcriptions over the same backend
                gw = create_app(
                    Settings(backend="vllm", vllm_url="http://cohere-ascend:8000"),
                    backend=backend,
                )
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=gw), base_url="http://gateway.local"
                ) as gw_client:
                    async with gw.router.lifespan_context(gw):
                        resp = await gw_client.post(
                            "/v1/audio/transcriptions",
                            files={"file": ("speech.wav", _pcm16_wav_bytes(8000), "audio/wav")},
                            data={"language": "zh", "response_format": "verbose_json"},
                        )
                        assert resp.status_code == 200
                        body = resp.json()
                        assert body["text"] == "npu:zh:8000"
                        assert body["duration"] == 0.5
            finally:
                await backend.close()

    asyncio.run(scenario())


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="PyTorch not installed in gateway venv"
)
def test_ascend_torch_ops_padding_and_rms_norm_equivalence() -> None:
    import torch

    from worker.cohere_torch import default_encoder_attention, default_rms_norm

    fake_npu = SimpleNamespace(
        npu_rms_norm=lambda x, w, epsilon: (default_rms_norm(x, w, epsilon), None)
    )
    ops = AscendTorchOps(
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        torch_mod=torch,
        torch_npu_mod=fake_npu,
        encoder_head_pad_to=256,
    )
    torch.manual_seed(0)
    q = torch.randn(1, 8, 19, 160, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 19, 160, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 19, 160, dtype=torch.bfloat16)
    scale = 160**-0.5
    padded_out = ops.encoder_attention(q, k, v, scale)
    unpadded_out = default_encoder_attention(q, k, v, scale, pad_head_to=None)
    assert padded_out.shape == (1, 8, 19, 160)
    assert torch.allclose(padded_out.float(), unpadded_out.float(), atol=1e-2, rtol=1e-2)


def test_multi_worker_vllm_backend_load_balances_across_dual_910b_replicas() -> None:
    """Verify comma-separated VLLM_URL probes all 4 workers and spreads clips across cards 6 & 7."""
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen_hosts.append(request.url.host)
        return httpx.Response(
            200, json={"text": f"from:{request.url.host}", "finish_reason": "eos"}
        )

    urls = (
        "http://cohere-ascend-6a:8000,"
        "http://cohere-ascend-6b:8000,"
        "http://cohere-ascend-7a:8000,"
        "http://cohere-ascend-7b:8000"
    )
    settings = Settings(backend="vllm", vllm_url=urls, vllm_max_concurrency=64)
    assert settings.vllm_max_concurrency == 64

    async def scenario() -> None:
        backend = VllmBackend(urls, transport=httpx.MockTransport(handler), max_concurrency=64)
        try:
            await backend.start()
            # start() must probe every replica (4/4)
            assert set(seen_hosts) == {
                "cohere-ascend-6a",
                "cohere-ascend-6b",
                "cohere-ascend-7a",
                "cohere-ascend-7b",
            }
            seen_hosts.clear()
            assert await backend.healthy() is True

            clips = [Clip(i, 0, 1600, np.zeros(1600, dtype=np.float32), "zh") for i in range(1, 9)]
            hyps = await backend.decode_batch(clips)
            assert [h.id for h in hyps] == list(range(1, 9))
            # 8 concurrent clips distributed evenly across all 4 replicas (2 per replica)
            for host in (
                "cohere-ascend-6a",
                "cohere-ascend-6b",
                "cohere-ascend-7a",
                "cohere-ascend-7b",
            ):
                assert seen_hosts.count(host) == 2
        finally:
            await backend.close()

    asyncio.run(scenario())
