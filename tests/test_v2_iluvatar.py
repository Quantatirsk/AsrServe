"""Hardware-free and end-to-end contract tests for Iluvatar CoreX (ivcore11) worker."""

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
from worker.iluvatar import (
    ILUVATAR_ENCODER_HEAD_PAD,
    TARGET_COREX_ARCH,
    IluvatarTorchOps,
    apply_iluvatar_env_defaults,
    init_iluvatar_ops,
    parse_iluvatar_device,
    verify_corex_arch,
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


class FakeIluvatarEngine:
    def __init__(self, *, delay_s: float = 0.0, fail: bool = False) -> None:
        self.delay_s = delay_s
        self.fail = fail
        self.warmed_up = False
        self.batches: list[list[Clip]] = []

    def warmup(self) -> None:
        self.warmed_up = True

    def device_info(self) -> dict[str, object]:
        return {
            "device": "cuda:0",
            "dtype": "torch.bfloat16",
            "encoder_head_pad_to": ILUVATAR_ENCODER_HEAD_PAD,
            "corex_arch": TARGET_COREX_ARCH,
        }

    def transcribe_batch(self, clips: list[Clip]) -> list[Hypothesis]:
        if self.delay_s > 0:
            import time

            time.sleep(self.delay_s)
        if self.fail:
            raise BackendError("Simulated CoreX kernel failure")
        self.batches.append(list(clips))
        return [
            Hypothesis(
                id=c.id,
                text=f"ivcore11:{c.language or 'auto'}:{len(c.pcm)}",
                finish_reason="eos",
            )
            for c in clips
        ]


def test_served_model_matches_gateway_vllm_backend() -> None:
    assert SERVED_MODEL == VLLM_MODEL == "cohere"


def test_parse_iluvatar_device_and_corex_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ILUVATAR_DEVICE", raising=False)
    monkeypatch.setenv("ILUVATAR_GPU", "2")
    assert parse_iluvatar_device() == ("cuda:2", 2)
    assert parse_iluvatar_device("cuda") == ("cuda:0", 0)
    assert parse_iluvatar_device("cuda:5") == ("cuda:5", 5)

    with pytest.raises(ValueError, match="Expected CoreX CUDA device"):
        parse_iluvatar_device("npu:0")
    with pytest.raises(ValueError, match="Expected CoreX CUDA device"):
        parse_iluvatar_device("cuda:bad")

    env: dict[str, str] = {}
    applied = apply_iluvatar_env_defaults(env)
    assert applied["COREX_ARCH"] == "ivcore11"
    assert applied["TORCH_CUDA_ARCH_LIST"] == "ivcore11"
    assert applied["OMP_NUM_THREADS"] == "4"


def test_ivcore11_arch_guard_blocks_silent_garbled_mismatch() -> None:
    ixf_ok = SimpleNamespace(cuda=SimpleNamespace(cuda_arch="ivcore11"))
    assert verify_corex_arch(ixf_ok, expected_arch="ivcore11") == "ivcore11"
    assert verify_corex_arch(None, expected_arch="ivcore11") == "ivcore11"

    ixf_wrong = SimpleNamespace(cuda=SimpleNamespace(cuda_arch="ivcore30"))
    with pytest.raises(RuntimeError, match="arch mismatch.*ivcore30.*ivcore11"):
        verify_corex_arch(ixf_wrong, expected_arch="ivcore11", allow_mismatch=False)

    # Explicit override allowed only when allow_mismatch=True
    assert verify_corex_arch(ixf_wrong, expected_arch="ivcore11", allow_mismatch=True) == "ivcore30"


def test_mocked_corex_init_reenables_sdp_and_validates_devices() -> None:
    sdp_calls: list[tuple[str, bool]] = []
    backends_cuda = SimpleNamespace(
        enable_cudnn_sdp=lambda v: sdp_calls.append(("cudnn", v)),
        enable_flash_sdp=lambda v: sdp_calls.append(("flash", v)),
        enable_mem_efficient_sdp=lambda v: sdp_calls.append(("mem_efficient", v)),
    )
    cuda_ns = SimpleNamespace(
        is_available=Mock(return_value=True),
        device_count=Mock(return_value=2),
        set_device=Mock(),
        get_device_name=Mock(return_value="Iluvatar MR-V100"),
        synchronize=Mock(),
    )
    fake_torch = SimpleNamespace(
        cuda=cuda_ns,
        backends=SimpleNamespace(cuda=backends_cuda),
        bfloat16="bf16",
        device=lambda s: f"dev({s})",
    )
    ixf_ok = SimpleNamespace(cuda=SimpleNamespace(cuda_arch="ivcore11"))
    fake_fa = Mock()

    ops = init_iluvatar_ops(
        "cuda:1",
        expected_arch="ivcore11",
        torch_mod=fake_torch,
        ixformer_mod=ixf_ok,
        ixformer_fa_fn=fake_fa,
    )
    assert isinstance(ops, IluvatarTorchOps)
    assert ops.device == "dev(cuda:1)"
    assert ops.device_name == "Iluvatar MR-V100"
    assert ops.corex_arch == "ivcore11"
    assert ops.encoder_head_pad_to == 256
    assert ops.ixformer_fa_fn is fake_fa
    assert ("cudnn", True) in sdp_calls
    cuda_ns.set_device.assert_called_once_with(1)
    ops.synchronize()
    cuda_ns.synchronize.assert_called_once_with("dev(cuda:1)")

    # Wrong ixformer arch fails fast during init
    ixf_bad = SimpleNamespace(cuda=SimpleNamespace(cuda_arch="ivcore30"))
    with pytest.raises(RuntimeError, match="arch mismatch"):
        init_iluvatar_ops(
            "cuda:0",
            expected_arch="ivcore11",
            allow_arch_mismatch=False,
            torch_mod=fake_torch,
            ixformer_mod=ixf_bad,
        )

    # Out-of-range GPU index fails fast
    with pytest.raises(RuntimeError, match="only 2 CoreX GPU"):
        init_iluvatar_ops("cuda:3", torch_mod=fake_torch, ixformer_mod=ixf_ok)

    # Missing CoreX libcuda mount / unavailable device fails fast
    cuda_ns.is_available.return_value = False
    with pytest.raises(RuntimeError, match="not available"):
        init_iluvatar_ops("cuda:0", torch_mod=fake_torch, ixformer_mod=ixf_ok)


def test_worker_http_validation_and_bearer_auth() -> None:
    fake = FakeIluvatarEngine()
    app = create_worker_app(
        WorkerSettings(accelerator="iluvatar", api_key="corex-secret-key"),
        engine_factory=lambda: fake,
    )
    wav = _pcm16_wav_bytes(1600)
    headers = {"Authorization": "Bearer corex-secret-key"}

    with TestClient(app) as client:
        assert fake.warmed_up is True
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["accelerator"] == "iluvatar"
        assert h.json()["corex_arch"] == "ivcore11"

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
                headers=headers,
                data={"model": "cohere"},
                files={"file": ("clip.wav", _pcm16_wav_bytes(MAX_SAMPLES + 1), "audio/wav")},
            ).status_code
            == 400
        )

        ok = client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            data={"model": "cohere", "language": "en", "response_format": "json"},
            files={"file": ("clip.wav", wav, "audio/wav")},
        )
        assert ok.status_code == 200
        assert ok.json() == {"text": "ivcore11:en:1600", "finish_reason": "eos"}


def test_end_to_end_gateway_vllm_backend_to_iluvatar_worker_microbatching() -> None:
    fake = FakeIluvatarEngine(delay_s=0.015)
    worker_app = create_worker_app(
        WorkerSettings(
            accelerator="iluvatar",
            api_key="internal-corex-token",
            max_batch_size=4,
            batch_window_ms=25.0,
        ),
        engine_factory=lambda: fake,
    )

    async def scenario() -> None:
        async with worker_app.router.lifespan_context(worker_app):
            transport = httpx.ASGITransport(app=worker_app)
            backend = VllmBackend(
                "http://cohere-iluvatar:8000",
                api_key="internal-corex-token",
                transport=transport,
            )
            try:
                await backend.start()
                assert await backend.healthy() is True

                clips = [
                    Clip(1, 0, 1600, np.zeros(1600, dtype=np.float32), "zh"),
                    Clip(2, 1600, 4800, np.zeros(3200, dtype=np.float32), "en"),
                    Clip(3, 4800, 7200, np.zeros(2400, dtype=np.float32), None),
                ]
                hyps = await backend.decode_batch(clips)
                assert [h.text for h in hyps] == [
                    "ivcore11:zh:1600",
                    "ivcore11:en:3200",
                    "ivcore11:auto:2400",
                ]
                assert any(len(batch) >= 2 for batch in fake.batches)

                gw = create_app(
                    Settings(backend="vllm", vllm_url="http://cohere-iluvatar:8000"),
                    backend=backend,
                )
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=gw), base_url="http://gateway.local"
                ) as gw_client:
                    async with gw.router.lifespan_context(gw):
                        resp = await gw_client.post(
                            "/v1/audio/transcriptions",
                            files={"file": ("speech.wav", _pcm16_wav_bytes(8000), "audio/wav")},
                            data={"language": "zh"},
                        )
                        assert resp.status_code == 200
                        assert resp.json() == {"text": "ivcore11:zh:8000"}
            finally:
                await backend.close()

    asyncio.run(scenario())


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="PyTorch not installed in gateway venv"
)
def test_iluvatar_torch_ops_padding_equivalence() -> None:
    import torch

    from worker.cohere_torch import default_encoder_attention

    ops = IluvatarTorchOps(
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        torch_mod=torch,
        ixformer_fa_fn=None,
        encoder_head_pad_to=256,
    )
    torch.manual_seed(0)
    q = torch.randn(1, 8, 17, 160, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 17, 160, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 17, 160, dtype=torch.bfloat16)
    scale = 160**-0.5
    padded_out = ops.encoder_attention(q, k, v, scale)
    unpadded_out = default_encoder_attention(q, k, v, scale, pad_head_to=None)
    assert padded_out.shape == (1, 8, 17, 160)
    assert torch.allclose(padded_out.float(), unpadded_out.float(), atol=1e-2, rtol=1e-2)

    # Also verify ixformer varlen FA dispatch shape/padding contract (160 -> 256 -> 160)
    captured: dict[str, object] = {}

    def fake_ixformer_varlen_fa(q3, k3, v3, cu_q, cu_kv, max_q, max_kv, *, softmax_scale, causal):
        captured["q3_shape"] = tuple(q3.shape)
        captured["cu_q"] = cu_q.tolist()
        captured["max_q"] = max_q
        captured["scale"] = softmax_scale
        captured["causal"] = causal
        qf = q3.transpose(0, 1).unsqueeze(0)
        kf = k3.transpose(0, 1).unsqueeze(0)
        vf = v3.transpose(0, 1).unsqueeze(0)
        out = torch.nn.functional.scaled_dot_product_attention(qf, kf, vf, scale=softmax_scale)
        return out.squeeze(0).transpose(0, 1).contiguous()

    class _CudaView(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    ops_ixf = IluvatarTorchOps(
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        torch_mod=torch,
        ixformer_fa_fn=fake_ixformer_varlen_fa,
        encoder_head_pad_to=256,
    )
    ixf_out = ops_ixf.encoder_attention(q.as_subclass(_CudaView), k, v, scale)
    assert captured == {
        "q3_shape": (17, 8, 256),
        "cu_q": [0, 17],
        "max_q": 17,
        "scale": scale,
        "causal": False,
    }
    assert ixf_out.shape == (1, 8, 17, 160)
    assert torch.allclose(ixf_out.float(), unpadded_out.float(), atol=1e-2, rtol=1e-2)


def test_multi_worker_vllm_backend_load_balances_across_dual_iluvatar_gpus() -> None:
    """Verify comma-separated VLLM_URL probes both workers and distributes clips across 2 GPUs."""
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen_hosts.append(request.url.host)
        return httpx.Response(
            200, json={"text": f"from:{request.url.host}", "finish_reason": "eos"}
        )

    urls = "http://worker-0:8000,http://worker-1:8000"
    settings = Settings(backend="vllm", vllm_url=urls, vllm_max_concurrency=32)
    assert settings.vllm_max_concurrency == 32

    async def scenario() -> None:
        backend = VllmBackend(urls, transport=httpx.MockTransport(handler), max_concurrency=32)
        try:
            await backend.start()
            assert set(seen_hosts) == {"worker-0", "worker-1"}
            seen_hosts.clear()
            assert await backend.healthy() is True

            clips = [Clip(i, 0, 1600, np.zeros(1600, dtype=np.float32), "zh") for i in range(1, 7)]
            hyps = await backend.decode_batch(clips)
            assert [h.id for h in hyps] == list(range(1, 7))
            assert seen_hosts.count("worker-0") == 3
            assert seen_hosts.count("worker-1") == 3
        finally:
            await backend.close()

    asyncio.run(scenario())
