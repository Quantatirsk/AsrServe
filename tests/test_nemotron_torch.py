"""PyTorch-backed unit tests for `diarizer.nemotron`.

`verify_nemotron_engine()` has no `pytest` dependency so CI and container checks
can invoke the exact same assertions directly inside the production image.
"""

from __future__ import annotations

import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def _tiny_config_dict() -> dict:
    return {
        "audio_config": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_mel_bins": 128,
            "subsampling_factor": 8,
            "max_position_embeddings": 512,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
            "hidden_act": "gelu",
        },
        "head_config": {
            "audio_hidden_size": 32,
            "hidden_size": 16,
            "num_speakers": 4,
            "subsampling_factor": 8,
        },
        "streaming_config": {
            "fifo_length": 6,
            "speaker_cache_length": 16,
            "speaker_cache_update_period": 4,
            "speaker_cache_silence_frames_per_speaker": 1,
            "prediction_score_threshold": 0.25,
            "latest_frames_score_boost": 0.05,
            "min_positive_scores_rate": 0.5,
            "strong_boost_rate": 0.75,
            "weak_boost_rate": 1.5,
            "num_speakers": 4,
            "subsampling_factor": 8,
        },
        "chunk_length": 8,
        "chunk_right_context": 2,
        "fifo_length": 6,
        "speaker_cache_update_period": 4,
    }


def _processor_dict() -> dict:
    return {
        "feature_extractor": {
            "feature_size": 128,
            "sampling_rate": 16000,
            "hop_length": 160,
            "n_fft": 512,
            "win_length": 400,
            "preemphasis": 0.97,
        },
        "subsampling_factor": 8,
        "streaming_mode": "low_latency",
        "streaming_modes": {
            "low_latency": [9, 4],
            "very_low_latency": [6, 2],
            "ultra_low_latency": [3, 1],
        },
    }


def _tone(num_samples: int, freq: float = 220.0) -> np.ndarray:
    t = np.arange(num_samples, dtype=np.float32) / 16000.0
    return (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def verify_nemotron_engine() -> None:
    import torch
    from safetensors.torch import save_file

    from diarizer.nemotron import (
        NemotronConfig,
        NemotronDiarizationModel,
        NemotronDiarizerEngine,
        NemotronFeatureExtractor,
        NemotronStreamingSession,
        extract_speaker_spans,
    )

    torch.manual_seed(0)
    cfg_dict = _tiny_config_dict()
    proc_dict = _processor_dict()
    cfg = NemotronConfig.from_dict(cfg_dict)
    model = NemotronDiarizationModel(cfg, attn_impl="sdpa").eval()
    extractor = NemotronFeatureExtractor.from_dict(proc_dict, streaming_mode="low_latency")

    # 1. Offline forward across multiple chunks exercises AOSC cache compression
    long_audio = _tone(56_000)
    feats, mask, lookahead = extractor.extract(long_audio, is_streaming=False)
    assert lookahead is None
    with torch.inference_mode():
        logits, returned_cache = model(feats, attention_mask=mask)
    assert returned_cache is None
    assert logits.shape == (1, feats.shape[1], cfg.head.num_speakers)
    assert torch.isfinite(logits).all()

    # 2. Arrival-order span extraction from synthetic logits
    synth_logits = torch.full((1, 200, 4), -4.0)
    synth_logits[0, 10:50, 2] = 4.0  # first speaker to appear -> 说话人1
    synth_logits[0, 70:120, 0] = 4.0  # second speaker to appear -> 说话人2
    synth_mask = torch.ones((1, 200), dtype=torch.bool)
    spans = extract_speaker_spans(synth_logits, synth_mask, num_samples=200 * 160, hop_length=160)
    assert [(s.speaker, s.start_sample, s.end_sample) for s in spans] == [
        ("说话人1", 10 * 160, 50 * 160),
        ("说话人2", 70 * 160, 120 * 160),
    ]

    # 3. Streaming session across edge lengths + multi-chunk AOSC compression
    for length in (0, 399, 400, 16_680, 28_305, 56_000):
        session = NemotronStreamingSession(model, extractor, device=torch.device("cpu"))
        audio = _tone(length)
        session.track(1, 0, max(160, length))
        emitted: list[tuple[int, str | None]] = []
        step = 2560
        for start in range(0, len(audio), step):
            session.feed(audio[start : start + step])
            emitted.extend(session.advance())
        emitted.extend(session.finish())
        assert [seg_id for seg_id, _ in emitted] == [1]
        label = emitted[0][1]
        assert label is None or label.startswith("说话人")
        if length == 56_000:
            assert session._cache is not None
            assert session._cache.is_compressed is True

    # 4. Real NemotronDiarizerEngine checkpoint load + concurrent offline calls
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
        (root / "processor_config.json").write_text(json.dumps(proc_dict), encoding="utf-8")
        save_file(
            {k: v.contiguous() for k, v in model.state_dict().items()},
            str(root / "model.safetensors"),
        )

        engine = NemotronDiarizerEngine(root, device="cpu", streaming_mode="low_latency")
        assert engine.diarize_pcm(_tone(399)) == []
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(engine.diarize_pcm, _tone(20_000, 220.0))
            f2 = pool.submit(engine.diarize_pcm, _tone(20_000, 330.0))
            assert isinstance(f1.result(), list)
            assert isinstance(f2.result(), list)


def test_nemotron_pytorch_offline_and_streaming_edge_lengths() -> None:
    import pytest

    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    verify_nemotron_engine()
