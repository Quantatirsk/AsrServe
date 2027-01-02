"""Tests for lazy vLLM sitecustomize hook and BatchNorm folding."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

OPT_DIR = Path(__file__).resolve().parents[1] / "deploy" / "vllm_opt"


def test_sitecustomize_does_not_eagerly_import_torch_or_vllm():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(OPT_DIR)
    env["COHERE_VLLM_FUSE_CONV"] = "1"
    env["COHERE_VLLM_FP8_ENCODER"] = "0"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, urllib.request; "
                "loaded = [m for m in ('torch', 'numpy', 'triton', 'vllm') if m in sys.modules]; "
                "assert not loaded, f'eagerly imported: {loaded}'"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    assert proc.returncode == 0


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="PyTorch not installed in gateway venv"
)
def test_sitecustomize_bn_fold_matches_unfolded_conv(monkeypatch):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    spec = importlib.util.spec_from_file_location("cohere_opt_sc", OPT_DIR / "sitecustomize.py")
    assert spec is not None and spec.loader is not None
    sc = importlib.util.module_from_spec(spec)
    monkeypatch.setenv("COHERE_VLLM_FUSE_CONV", "1")
    monkeypatch.setenv("COHERE_VLLM_FP8_ENCODER", "0")
    spec.loader.exec_module(sc)

    torch.manual_seed(0)
    d_model, k = 8, 3

    class FakeConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, 1)
            self.depthwise_conv = nn.Conv1d(d_model, d_model, k, groups=d_model)
            self.depthwise_conv._left_padding = 1
            self.depthwise_conv._right_padding = 1
            self.batch_norm = nn.BatchNorm1d(d_model)
            self.batch_norm.eval()
            self.batch_norm.running_mean.copy_(torch.randn(d_model) * 0.2)
            self.batch_norm.running_var.copy_(torch.rand(d_model) + 0.5)
            self.batch_norm.weight.data.copy_(torch.rand(d_model) + 0.5)
            self.batch_norm.bias.data.copy_(torch.randn(d_model) * 0.1)
            self.activation = nn.SiLU()
            self.pointwise_conv2 = nn.Conv1d(d_model, d_model, 1)

    class FakeFrames:
        def __init__(self, n: int):
            self.lengths = torch.tensor([n])

        def unpack_padded(self, x, lp, rp):
            return F.pad(x.unsqueeze(0), (0, 0, lp, rp))

        def pack(self, x):
            return x.squeeze(0)

    conv = FakeConv()
    x = torch.randn(6, d_model)
    frames = FakeFrames(6)

    # Reference output before folding
    with torch.no_grad():
        ref = F.linear(x, conv.pointwise_conv1.weight.squeeze(-1), conv.pointwise_conv1.bias)
        ref = F.glu(ref, dim=-1)
        ref = frames.unpack_padded(ref, 1, 1)
        ref = F.conv2d(
            ref.transpose(1, 2).unsqueeze(2),
            conv.depthwise_conv.weight.unsqueeze(2),
            conv.depthwise_conv.bias,
            groups=d_model,
        )
        ref = frames.pack(ref.squeeze(2).transpose(1, 2))
        ref = conv.activation(conv.batch_norm(ref))
        ref = F.linear(ref, conv.pointwise_conv2.weight.squeeze(-1), conv.pointwise_conv2.bias)

    fake_ca = ModuleType("vllm.model_executor.models.cohere_asr")

    class FakeModel:
        def __init__(self):
            self.model = SimpleNamespace(
                encoder=SimpleNamespace(arch_version=2, layers=[SimpleNamespace(conv=conv)])
            )

        def load_weights(self, weights):
            return set(weights)

    fake_ca.CohereAsrForConditionalGeneration = FakeModel
    sc._patch_cohere_asr_module(fake_ca)

    m = FakeModel()
    m.load_weights([])
    assert isinstance(conv.batch_norm, nn.Identity)
    with torch.no_grad():
        got = conv.forward_packed(x, frames)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
