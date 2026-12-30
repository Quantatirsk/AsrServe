"""Self-contained pure-PyTorch Nemotron-3-Diarization engine (offline + streaming).

Implements the exact architecture, Slaney Log-Mel feature extractor, AOSC/FIFO
speaker cache, and streaming chunk boundaries of `nvidia/Nemotron-3-Diarization`
without requiring `transformers` or `librosa`. Runs identically on CPU (Linux
amd64/arm64, macOS) as well as PyTorch accelerators.
"""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from diarizer.assets import MAX_STREAM_SECONDS, SAMPLE_RATE, SpeakerSpan

LOG_ZERO_GUARD_VALUE = 2.0**-24


@dataclass(frozen=True)
class AudioConfig:
    hidden_size: int = 512
    intermediate_size: int = 2048
    num_hidden_layers: int = 31
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    num_mel_bins: int = 128
    subsampling_factor: int = 8
    max_position_embeddings: int = 5000
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 1.0
    hidden_act: str = "gelu"


@dataclass(frozen=True)
class HeadConfig:
    audio_hidden_size: int = 512
    hidden_size: int = 192
    num_speakers: int = 8
    subsampling_factor: int = 8


@dataclass(frozen=True)
class StreamingConfig:
    fifo_length: int = 264
    speaker_cache_length: int = 264
    speaker_cache_update_period: int = 222
    speaker_cache_silence_frames_per_speaker: int = 1
    prediction_score_threshold: float = 0.25
    latest_frames_score_boost: float = 0.05
    min_positive_scores_rate: float = 0.5
    strong_boost_rate: float = 0.75
    weak_boost_rate: float = 1.5
    num_speakers: int = 8
    subsampling_factor: int = 8


@dataclass(frozen=True)
class NemotronConfig:
    audio: AudioConfig
    head: HeadConfig
    streaming: StreamingConfig
    chunk_length: int = 340
    chunk_right_context: int = 40
    fifo_length: int = 40
    speaker_cache_update_period: int = 300

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NemotronConfig:
        raw_audio = data.get("audio_config", {})
        rope = raw_audio.get("rope_parameters", {})
        audio = AudioConfig(
            hidden_size=int(raw_audio.get("hidden_size", 512)),
            intermediate_size=int(raw_audio.get("intermediate_size", 2048)),
            num_hidden_layers=int(raw_audio.get("num_hidden_layers", 31)),
            num_attention_heads=int(raw_audio.get("num_attention_heads", 8)),
            num_key_value_heads=int(raw_audio.get("num_key_value_heads", 8)),
            num_mel_bins=int(raw_audio.get("num_mel_bins", 128)),
            subsampling_factor=int(raw_audio.get("subsampling_factor", 8)),
            max_position_embeddings=int(raw_audio.get("max_position_embeddings", 5000)),
            rope_theta=float(rope.get("rope_theta", raw_audio.get("rope_theta", 10000.0))),
            partial_rotary_factor=float(
                rope.get("partial_rotary_factor", raw_audio.get("partial_rotary_factor", 1.0))
            ),
            hidden_act=str(raw_audio.get("hidden_act", "gelu")),
        )
        raw_head = data.get("head_config", {})
        head = HeadConfig(
            audio_hidden_size=int(raw_head.get("audio_hidden_size", audio.hidden_size)),
            hidden_size=int(raw_head.get("hidden_size", 192)),
            num_speakers=int(raw_head.get("num_speakers", 8)),
            subsampling_factor=int(raw_head.get("subsampling_factor", audio.subsampling_factor)),
        )
        raw_stream = data.get("streaming_config", {})
        streaming = StreamingConfig(
            fifo_length=int(raw_stream.get("fifo_length", 264)),
            speaker_cache_length=int(raw_stream.get("speaker_cache_length", 264)),
            speaker_cache_update_period=int(raw_stream.get("speaker_cache_update_period", 222)),
            speaker_cache_silence_frames_per_speaker=int(
                raw_stream.get("speaker_cache_silence_frames_per_speaker", 1)
            ),
            prediction_score_threshold=float(raw_stream.get("prediction_score_threshold", 0.25)),
            latest_frames_score_boost=float(raw_stream.get("latest_frames_score_boost", 0.05)),
            min_positive_scores_rate=float(raw_stream.get("min_positive_scores_rate", 0.5)),
            strong_boost_rate=float(raw_stream.get("strong_boost_rate", 0.75)),
            weak_boost_rate=float(raw_stream.get("weak_boost_rate", 1.5)),
            num_speakers=int(raw_stream.get("num_speakers", head.num_speakers)),
            subsampling_factor=int(raw_stream.get("subsampling_factor", audio.subsampling_factor)),
        )
        return cls(
            audio=audio,
            head=head,
            streaming=streaming,
            chunk_length=int(data.get("chunk_length", 340)),
            chunk_right_context=int(data.get("chunk_right_context", 40)),
            fifo_length=int(data.get("fifo_length", 40)),
            speaker_cache_update_period=int(data.get("speaker_cache_update_period", 300)),
        )


def _hz_to_mel_slaney(frequencies: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    mels = (frequencies - f_min) / f_sp
    log_mask = frequencies >= min_log_hz
    mels = np.where(
        log_mask,
        min_log_mel + np.log(np.maximum(frequencies, min_log_hz) / min_log_hz) / logstep,
        mels,
    )
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    freqs = f_min + f_sp * mels
    log_mask = mels >= min_log_mel
    freqs = np.where(log_mask, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
    return freqs


def slaney_mel_filterbank(
    *,
    sampling_rate: int = SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    """Compute Slaney-normalized Mel filterbank matching `librosa.filters.mel`."""
    fmax = float(sampling_rate / 2.0 if fmax is None else fmax)
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sampling_rate)
    min_mel = float(_hz_to_mel_slaney(np.array([fmin], dtype=np.float64))[0])
    max_mel = float(_hz_to_mel_slaney(np.array([fmax], dtype=np.float64))[0])
    mel_f = _mel_to_hz_slaney(np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, len(fftfreqs)), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return torch.from_numpy(weights.astype(np.float32))


class NemotronFeatureExtractor:
    """Log-Mel feature extractor matching `NemotronAsrStreamingFeatureExtractor`."""

    def __init__(
        self,
        *,
        feature_size: int = 128,
        sampling_rate: int = SAMPLE_RATE,
        hop_length: int = 160,
        n_fft: int = 512,
        win_length: int = 400,
        preemphasis: float = 0.97,
        subsampling_factor: int = 8,
        streaming_modes: dict[str, tuple[int, int]] | None = None,
        streaming_mode: str = "low_latency",
    ) -> None:
        self.feature_size = feature_size
        self.sampling_rate = sampling_rate
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.win_length = win_length
        self.preemphasis = preemphasis
        self.subsampling_factor = subsampling_factor
        self.streaming_modes = streaming_modes or {
            "low_latency": (9, 4),
            "very_low_latency": (6, 2),
            "ultra_low_latency": (3, 1),
        }
        if streaming_mode not in self.streaming_modes:
            raise ValueError(f"Unknown streaming_mode: {streaming_mode!r}")
        self.streaming_mode = streaming_mode
        self.mel_filters = slaney_mel_filterbank(
            sampling_rate=sampling_rate, n_fft=n_fft, n_mels=feature_size
        )
        self._window = torch.hann_window(win_length, periodic=False, dtype=torch.float32)

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, streaming_mode: str | None = None
    ) -> NemotronFeatureExtractor:
        fe = data.get("feature_extractor", data)
        raw_modes = data.get("streaming_modes")
        modes = (
            {str(k): (int(v[0]), int(v[1])) for k, v in raw_modes.items()}
            if isinstance(raw_modes, dict)
            else None
        )
        mode = streaming_mode or str(data.get("streaming_mode", "low_latency"))
        return cls(
            feature_size=int(fe.get("feature_size", 128)),
            sampling_rate=int(fe.get("sampling_rate", SAMPLE_RATE)),
            hop_length=int(fe.get("hop_length", 160)),
            n_fft=int(fe.get("n_fft", 512)),
            win_length=int(fe.get("win_length", 400)),
            preemphasis=float(fe.get("preemphasis", 0.97)),
            subsampling_factor=int(data.get("subsampling_factor", 8)),
            streaming_modes=modes,
            streaming_mode=mode,
        )

    @property
    def streaming_chunk_sizes(self) -> tuple[int, int]:
        return self.streaming_modes[self.streaming_mode]

    @property
    def num_mel_frames_per_audio_chunk(self) -> int:
        chunk_length, chunk_right_context = self.streaming_chunk_sizes
        return (chunk_length + chunk_right_context) * self.subsampling_factor

    @property
    def num_samples_first_audio_chunk(self) -> int:
        return (self.num_mel_frames_per_audio_chunk - 1) * self.hop_length + (self.win_length // 2)

    @property
    def num_samples_per_audio_chunk(self) -> int:
        return self.num_mel_frames_per_audio_chunk * self.hop_length + self.win_length

    def audio_chunk_start(self, mel_frame_idx: int) -> int:
        return mel_frame_idx * self.hop_length - self.n_fft // 2

    def extract(
        self,
        audio: np.ndarray,
        *,
        is_streaming: bool = False,
        is_first_audio_chunk: bool = True,
        is_last_audio_chunk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, int | None]:
        """Return `(input_features, attention_mask, num_lookahead_frames)` on CPU."""
        if not is_streaming and (not is_first_audio_chunk or is_last_audio_chunk):
            raise ValueError("Offline extraction requires is_first_audio_chunk=True, is_last=False")

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError("Expected 1D mono float32 audio")
        waveform = torch.from_numpy(arr.copy()).unsqueeze(0)
        audio_len = waveform.shape[1]

        if self.preemphasis:
            waveform = torch.cat(
                [waveform[:, :1], waveform[:, 1:] - self.preemphasis * waveform[:, :-1]],
                dim=1,
            )

        center = is_first_audio_chunk
        if is_last_audio_chunk and not center:
            num_padding = self.n_fft // 2 - self.hop_length
            waveform = F.pad(waveform, (0, num_padding))
            audio_len += num_padding

        stft = torch.stft(
            waveform,
            self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self._window,
            return_complex=True,
            pad_mode="constant",
            center=center,
        )
        magnitudes = torch.view_as_real(stft)
        power = torch.sqrt(magnitudes.pow(2).sum(-1)).pow(2)
        mel_spec = torch.log(self.mel_filters @ power + LOG_ZERO_GUARD_VALUE).permute(0, 2, 1)

        if center:
            num_valid = audio_len // self.hop_length
        else:
            num_valid = (audio_len - self.n_fft) // self.hop_length + 1
        num_valid = max(0, min(int(num_valid), mel_spec.shape[1]))

        attention_mask = torch.arange(mel_spec.shape[1])[None, :] < num_valid
        mel_spec = mel_spec * attention_mask.unsqueeze(-1)

        num_lookahead_frames: int | None = None
        if is_streaming:
            mel_spec = mel_spec[:, :num_valid]
            attention_mask = attention_mask[:, :num_valid]
            if not is_last_audio_chunk:
                expected = self.num_mel_frames_per_audio_chunk
                if num_valid != expected:
                    raise ValueError(
                        f"Streaming chunk produced {num_valid} mel frames, expected {expected}"
                    )
                num_lookahead_frames = self.streaming_chunk_sizes[1]

        return mel_spec, attention_mask, num_lookahead_frames


class NemotronSpeakerCache:
    """Arrival-Order Speaker Cache (AOSC) and FIFO queue for Nemotron-3-Diarization."""

    def __init__(
        self,
        config: StreamingConfig,
        *,
        fifo_length: int | None = None,
        speaker_cache_update_period: int | None = None,
    ) -> None:
        self.fifo_length = config.fifo_length if fifo_length is None else fifo_length
        self.speaker_cache_update_period = (
            config.speaker_cache_update_period
            if speaker_cache_update_period is None
            else speaker_cache_update_period
        )
        self.speaker_cache_length = config.speaker_cache_length
        self.num_silence_frames = config.speaker_cache_silence_frames_per_speaker
        self.prediction_score_threshold = config.prediction_score_threshold
        self.latest_frames_score_boost = config.latest_frames_score_boost
        self.num_speakers = config.num_speakers
        self.subsampling_factor = config.subsampling_factor

        budget = self.speaker_cache_length // self.num_speakers - self.num_silence_frames
        self.min_positive_scores = math.floor(budget * config.min_positive_scores_rate)
        self.num_strong_boosted_frames = math.floor(budget * config.strong_boost_rate)
        self.num_weak_boosted_frames = math.floor(budget * config.weak_boost_rate)

        self.embeds: torch.Tensor | None = None
        self.probs: torch.Tensor | None = None
        self.fifo: torch.Tensor | None = None
        self.num_cache_frames = 0
        self.num_fifo_frames = 0
        self.is_compressed = False
        self.is_initialized = False

    def lazy_initialization(self, chunk_embeds: torch.Tensor) -> None:
        batch_size, _, hidden_size = chunk_embeds.shape
        kw = {"device": chunk_embeds.device, "dtype": chunk_embeds.dtype}
        self.embeds = torch.zeros(batch_size, self.speaker_cache_length, hidden_size, **kw)
        self.probs = torch.zeros(batch_size, self.speaker_cache_length, self.num_speakers, **kw)
        self.fifo = torch.zeros(batch_size, self.fifo_length, hidden_size, **kw)
        self.is_initialized = True

    def get_embeds(self, chunk_embeds: torch.Tensor) -> torch.Tensor:
        if not self.is_initialized:
            self.lazy_initialization(chunk_embeds)
        assert self.embeds is not None and self.fifo is not None
        return torch.cat(
            [self.embeds[:, : self.num_cache_frames], self.fifo[:, : self.num_fifo_frames]],
            dim=1,
        )

    def _pool_probs(self, logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        assert self.probs is not None
        factor = self.subsampling_factor
        probs = F.avg_pool1d(logits.sigmoid().transpose(1, 2), factor, factor).transpose(1, 2)
        if mask is not None:
            probs = probs * mask.to(device=probs.device, dtype=probs.dtype)[..., None]
        return probs.to(self.probs)

    def _num_popped_frames(self, num_fifo_frames: int) -> int:
        if num_fifo_frames <= self.fifo_length:
            return 0
        num_popped = max(self.speaker_cache_update_period, num_fifo_frames - self.fifo_length)
        return min(num_popped, num_fifo_frames)

    def update(
        self,
        chunk_input_embeds: torch.Tensor,
        chunk_logits: torch.Tensor,
        silence_embeds: torch.Tensor,
        num_chunk_frames: int,
        mask: torch.Tensor | None = None,
    ) -> None:
        if not self.is_initialized:
            self.lazy_initialization(chunk_input_embeds)
        assert self.embeds is not None and self.probs is not None and self.fifo is not None

        num_cache_frames, num_fifo_frames = self.num_cache_frames, self.num_fifo_frames
        probs = self._pool_probs(chunk_logits, mask)

        chunk_start = num_cache_frames + num_fifo_frames
        chunk_embeds = chunk_input_embeds[:, chunk_start : chunk_start + num_chunk_frames]
        fifo_embeds = torch.cat([self.fifo[:, :num_fifo_frames], chunk_embeds], dim=1)

        num_popped = self._num_popped_frames(fifo_embeds.shape[1])
        if num_popped:
            fifo_probs = probs[:, num_cache_frames : num_cache_frames + fifo_embeds.shape[1]]
            stored_probs = (
                self.probs[:, :num_cache_frames]
                if self.is_compressed
                else probs[:, :num_cache_frames]
            )
            cache_embeds = torch.cat(
                [self.embeds[:, :num_cache_frames], fifo_embeds[:, :num_popped]], dim=1
            )
            cache_probs = torch.cat([stored_probs, fifo_probs[:, :num_popped]], dim=1)
            fifo_embeds = fifo_embeds[:, num_popped:]

            if cache_embeds.shape[1] > self.speaker_cache_length:
                cache_embeds, cache_probs = self._compress(
                    cache_embeds, cache_probs, silence_embeds
                )
                self.is_compressed = True
            self.num_cache_frames = cache_embeds.shape[1]

            cache_indices = torch.arange(self.num_cache_frames, device=self.embeds.device)
            self.embeds.index_copy_(1, cache_indices, cache_embeds)
            self.probs.index_copy_(1, cache_indices, cache_probs)

        self.num_fifo_frames = fifo_embeds.shape[1]
        self.fifo.index_copy_(
            1, torch.arange(self.num_fifo_frames, device=self.fifo.device), fifo_embeds
        )

    def _get_frame_scores(self, probs: torch.Tensor) -> torch.Tensor:
        threshold = self.prediction_score_threshold
        log_probs = torch.log(probs.clamp(min=threshold))
        log_complements = torch.log((1.0 - probs).clamp(min=threshold))

        scores = (
            log_probs - log_complements + log_complements.sum(dim=-1, keepdim=True) - math.log(0.5)
        )
        is_speech = probs > 0.5
        scores = scores.masked_fill(~is_speech, float("-inf"))
        is_positive = scores > 0
        has_enough_positive = is_positive.sum(dim=1, keepdim=True) >= self.min_positive_scores
        return scores.masked_fill(~is_positive & is_speech & has_enough_positive, float("-inf"))

    def _boost_scores(self, scores: torch.Tensor, num_boosted: int, boost: float) -> torch.Tensor:
        _, topk_indices = torch.topk(scores, num_boosted, dim=1, sorted=False)
        return scores.scatter_add(1, topk_indices, scores.new_full(topk_indices.shape, boost))

    def _compress(
        self, embeds: torch.Tensor, probs: torch.Tensor, silence_embeds: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_frames, num_speakers = probs.shape

        scores = self._get_frame_scores(probs)
        scores[:, self.speaker_cache_length :] += self.latest_frames_score_boost
        scores = self._boost_scores(
            scores, self.num_strong_boosted_frames, boost=-2.0 * math.log(0.5)
        )
        scores = self._boost_scores(scores, self.num_weak_boosted_frames, boost=-math.log(0.5))
        scores = F.pad(scores, (0, 0, 0, self.num_silence_frames), value=float("inf"))
        embeds = torch.cat(
            [embeds, silence_embeds.to(embeds).view(1, 1, -1).expand(batch_size, 1, -1)], dim=1
        )
        probs = F.pad(probs, (0, 0, 0, 1))

        num_scored_frames = num_frames + self.num_silence_frames
        sentinel = num_scored_frames * num_speakers
        flat_scores = scores.transpose(1, 2).reshape(batch_size, -1)

        topk_scores, topk_indices = torch.topk(
            flat_scores, self.speaker_cache_length, dim=1, sorted=False
        )
        topk_indices = topk_indices.masked_fill(topk_scores == float("-inf"), sentinel)
        topk_indices, _ = torch.sort(topk_indices, dim=1)
        frame_indices = torch.where(
            topk_indices == sentinel,
            num_frames,
            (topk_indices % num_scored_frames).clamp(max=num_frames),
        )
        batch_indices = torch.arange(batch_size, device=probs.device)[:, None]
        return (
            embeds[batch_indices.to(embeds.device), frame_indices.to(embeds.device)],
            probs[batch_indices, frame_indices],
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, num_kv_heads, n_rep, slen, head_dim)
        .reshape(batch, num_kv_heads * n_rep, slen, head_dim)
    )


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = torch.cat([(q_rot * cos) + (_rotate_half(q_rot) * sin), q_pass], dim=-1)
    k_embed = torch.cat([(k_rot * cos) + (_rotate_half(k_rot) * sin), k_pass], dim=-1)
    return q_embed, k_embed


class _FeatureStacking(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.subsampling_factor = config.subsampling_factor
        self.projection = nn.Linear(
            config.subsampling_factor * config.num_mel_bins, config.hidden_size, bias=False
        )

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, num_mel_bins = input_features.shape
        padding = -num_frames % self.subsampling_factor
        if padding:
            input_features = F.pad(input_features, (0, 0, 0, padding))
        stacked = input_features.reshape(
            batch_size,
            (num_frames + padding) // self.subsampling_factor,
            num_mel_bins * self.subsampling_factor,
        )
        return self.projection(stacked)


class _RotaryEmbedding(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        dim = int((config.hidden_size // config.num_attention_heads) * config.partial_rotary_factor)
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq
        assert isinstance(inv_freq, torch.Tensor)
        freqs = position_ids[..., None].float() * inv_freq.to(device=x.device, dtype=torch.float32)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class _Attention(nn.Module):
    def __init__(self, config: AudioConfig, *, attn_impl: str = "sdpa") -> None:
        super().__init__()
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attn_impl = attn_impl
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=True
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)
        k = _repeat_kv(k, self.num_key_value_groups)
        v = _repeat_kv(v, self.num_key_value_groups)

        if self.attn_impl == "sdpa":
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scaling,
            )
            out = out.transpose(1, 2).contiguous()
        else:
            weights = torch.matmul(q, k.transpose(2, 3)) * self.scaling
            if attention_mask is not None:
                weights = weights + attention_mask
            weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)
            out = torch.matmul(weights, v).transpose(1, 2).contiguous()

        return self.o_proj(out.reshape(*input_shape, -1))


class _MLP(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.hidden_act = config.hidden_act

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)
        if self.hidden_act == "gelu":
            hidden_states = F.gelu(hidden_states)
        elif self.hidden_act == "silu":
            hidden_states = F.silu(hidden_states)
        else:
            hidden_states = F.relu(hidden_states)
        return self.fc2(hidden_states)


class _AudioLayer(nn.Module):
    def __init__(self, config: AudioConfig, *, attn_impl: str = "sdpa") -> None:
        super().__init__()
        self.self_attn = _Attention(config, attn_impl=attn_impl)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size)
        self.mlp = _MLP(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn(
            self.layer_norm1(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(self.layer_norm2(hidden_states))
        return residual + hidden_states


class _AudioTower(nn.Module):
    def __init__(self, config: AudioConfig, *, attn_impl: str = "sdpa") -> None:
        super().__init__()
        self.config = config
        self.embedder = _FeatureStacking(config)
        self.input_layer_norm = nn.LayerNorm(config.hidden_size)
        self.layers = nn.ModuleList(
            [_AudioLayer(config, attn_impl=attn_impl) for _ in range(config.num_hidden_layers)]
        )
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        self.rotary_emb = _RotaryEmbedding(config)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)[
                None, :
            ]
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

        additive_mask: torch.Tensor | None = None
        if attention_mask is not None and not bool(attention_mask.all()):
            additive_mask = torch.zeros(
                (attention_mask.shape[0], 1, 1, attention_mask.shape[1]),
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            ).masked_fill(
                ~attention_mask[:, None, None, :].bool(), torch.finfo(inputs_embeds.dtype).min
            )

        hidden_states = self.input_layer_norm(inputs_embeds)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=additive_mask,
            )
        return self.layer_norm(hidden_states)


class _SubpixelUpsampler(nn.Module):
    def __init__(self, config: HeadConfig) -> None:
        super().__init__()
        self.upsample_factor = config.subsampling_factor
        self.conv = nn.Conv1d(
            config.hidden_size,
            config.hidden_size * config.subsampling_factor,
            kernel_size=3,
            padding=1,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, hidden_size = hidden_states.shape
        hidden_states = self.conv(hidden_states.transpose(1, 2)).transpose(1, 2)
        return hidden_states.reshape(batch_size, num_frames * self.upsample_factor, hidden_size)


class _ClassificationHead(nn.Module):
    def __init__(self, config: HeadConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.num_speakers)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.relu(self.dense(F.relu(hidden_states))))


class _Backbone(nn.Module):
    def __init__(self, config: NemotronConfig, *, attn_impl: str = "sdpa") -> None:
        super().__init__()
        self.audio_tower = _AudioTower(config.audio, attn_impl=attn_impl)
        self.proj = nn.Linear(config.head.audio_hidden_size, config.head.hidden_size)
        self.upsampler = _SubpixelUpsampler(config.head)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.audio_tower(
            inputs_embeds, attention_mask=attention_mask, position_ids=position_ids
        )
        return self.upsampler(self.proj(hidden))


class NemotronDiarizationModel(nn.Module):
    """Exact state-dict-compatible Nemotron-3-Diarization PyTorch module."""

    def __init__(self, config: NemotronConfig, *, attn_impl: str = "sdpa") -> None:
        super().__init__()
        self.config = config
        self.model = _Backbone(config, attn_impl=attn_impl)
        self.classifier = _ClassificationHead(config.head)
        self.silence_embeds = nn.Parameter(torch.zeros(config.audio.hidden_size))

    def forward(
        self,
        input_features: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        speaker_cache: NemotronSpeakerCache | None = None,
        num_lookahead_frames: int | None = None,
    ) -> tuple[torch.Tensor, NemotronSpeakerCache | None]:
        is_streaming = num_lookahead_frames is not None or speaker_cache is not None
        if speaker_cache is None:
            if is_streaming:
                speaker_cache = NemotronSpeakerCache(self.config.streaming)
            else:
                speaker_cache = NemotronSpeakerCache(
                    self.config.streaming,
                    fifo_length=self.config.fifo_length,
                    speaker_cache_update_period=self.config.speaker_cache_update_period,
                )
        lookahead = 0 if num_lookahead_frames is None else num_lookahead_frames

        batch_size, num_frames, _ = input_features.shape
        inputs_embeds = self.model.audio_tower.embedder(input_features)
        num_embeds = inputs_embeds.shape[1]
        subsampling_factor = self.config.audio.subsampling_factor

        num_chunk_embeds = num_embeds - lookahead
        if lookahead < 0 or num_chunk_embeds < 1:
            raise ValueError(
                f"Invalid num_lookahead_frames={lookahead} for num_embeds={num_embeds}"
            )

        embed_mask = (
            attention_mask[:, ::subsampling_factor].bool() if attention_mask is not None else None
        )
        if is_streaming:
            chunk_length, chunk_right_context = num_chunk_embeds, lookahead
        else:
            chunk_length, chunk_right_context = (
                self.config.chunk_length,
                self.config.chunk_right_context,
            )

        logits_list: list[torch.Tensor] = []
        for start_idx in range(0, num_chunk_embeds, chunk_length):
            end_idx = min(start_idx + chunk_length, num_chunk_embeds)
            num_chunk_frames = end_idx - start_idx
            chunk_embeds = inputs_embeds[
                :, start_idx : min(end_idx + chunk_right_context, num_embeds)
            ]

            cached_embeds = speaker_cache.get_embeds(chunk_embeds)
            cached_length = cached_embeds.shape[1]
            chunk_input_embeds = torch.cat([cached_embeds, chunk_embeds], dim=1)

            step_mask = None
            if embed_mask is not None:
                chunk_mask = embed_mask[:, start_idx : start_idx + chunk_embeds.shape[1]]
                step_mask = torch.cat(
                    [chunk_mask.new_ones(batch_size, cached_length), chunk_mask], dim=1
                )

            position_ids = torch.arange(
                chunk_input_embeds.shape[1], device=chunk_input_embeds.device
            )[None, :]
            hidden = self.model(
                chunk_input_embeds, attention_mask=step_mask, position_ids=position_ids
            )
            chunk_logits = self.classifier(hidden)
            speaker_cache.update(
                chunk_input_embeds,
                chunk_logits,
                self.silence_embeds,
                num_chunk_frames,
                mask=step_mask,
            )

            start_logit_idx = cached_length * subsampling_factor
            end_logit_idx = (cached_length + num_chunk_frames) * subsampling_factor
            logits_list.append(chunk_logits[:, start_logit_idx:end_logit_idx])

        logits = torch.cat(logits_list, dim=1)[:, :num_frames]
        return logits, (speaker_cache if is_streaming else None)


def extract_speaker_spans(
    logits: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    num_samples: int,
    hop_length: int = 160,
    threshold: float = 0.5,
) -> list[SpeakerSpan]:
    """Convert `(1, num_frames, num_speakers)` logits into arrival-ordered `SpeakerSpan`s."""
    probs = logits.sigmoid()[0]
    if attention_mask is not None:
        valid_mask = attention_mask[0].to(device=probs.device, dtype=torch.bool)
        probs = probs.masked_fill(~valid_mask[:, None], 0.0)
    probs_cpu = probs.float().cpu()
    active = (probs_cpu > threshold).to(torch.int32)
    if active.numel() == 0:
        return []

    boundary = torch.zeros((1, active.shape[1]), dtype=torch.int32)
    changes = torch.cat([boundary, active, boundary], dim=0).diff(dim=0)

    raw_intervals: list[tuple[int, int, int, float]] = []
    num_frames, num_speakers = active.shape
    for speaker_col in range(num_speakers):
        starts = (changes[:, speaker_col] == 1).nonzero(as_tuple=False).view(-1).tolist()
        ends = (changes[:, speaker_col] == -1).nonzero(as_tuple=False).view(-1).tolist()
        for start_f, end_f in zip(starts, ends):
            if end_f <= start_f:
                continue
            start_s = min(num_samples, start_f * hop_length)
            end_s = min(num_samples, end_f * hop_length)
            if end_s <= start_s:
                continue
            conf = float(probs_cpu[start_f : min(end_f, num_frames), speaker_col].mean().item())
            raw_intervals.append((start_s, end_s, speaker_col, conf))

    raw_intervals.sort(key=lambda item: (item[0], item[2], item[1]))
    labels: dict[int, str] = {}
    spans: list[SpeakerSpan] = []
    for start_s, end_s, col, conf in raw_intervals:
        label = labels.setdefault(col, f"说话人{len(labels) + 1}")
        spans.append(SpeakerSpan(start_s, end_s, label, round(conf, 4)))
    return spans


class NemotronStreamingSession:
    """Per-connection streaming diarization state over a shared Nemotron model."""

    def __init__(
        self,
        model: NemotronDiarizationModel,
        extractor: NemotronFeatureExtractor,
        *,
        device: torch.device,
        max_seconds: int = MAX_STREAM_SECONDS,
    ) -> None:
        self._model = model
        self._extractor = extractor
        self._device = device
        self._hop = extractor.hop_length
        self._num_speakers = model.config.head.num_speakers
        self._audio = np.empty(0, dtype=np.float32)
        self._offset = 0
        self._samples = 0
        self._frames = 0
        self._activity = np.zeros(
            (max_seconds * SAMPLE_RATE // self._hop + 200, self._num_speakers),
            dtype=bool,
        )
        self._cache: NemotronSpeakerCache | None = None
        self._ended = False
        self._finished = False
        self._pending: deque[tuple[int, int, int]] = deque()
        self._labels: dict[int, str] = {}

    def feed(self, pcm: np.ndarray) -> None:
        if self._finished or self._ended:
            return
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim != 1 or len(arr) == 0:
            return
        self._audio = np.concatenate([self._audio, arr])
        self._samples += len(arr)

    def track(self, segment_id: int, start_sample: int, end_sample: int) -> None:
        self._pending.append((segment_id, max(0, start_sample), max(0, end_sample)))

    def advance(self) -> list[tuple[int, str | None]]:
        while (chunk := self._next_chunk()) is not None:
            audio, first, last = chunk
            active, self._cache = self._infer_chunk(audio, first=first, last=last)
            self._accept(active, last=last)
        return self.ready()

    def finish(self) -> list[tuple[int, str | None]]:
        self._ended = True
        events = self.advance()
        self._finished = True
        events.extend(self.ready())
        return events

    def ready(self) -> list[tuple[int, str | None]]:
        events: list[tuple[int, str | None]] = []
        while self._pending and (self._finished or self._frames * self._hop >= self._pending[0][2]):
            seg_id, start_s, end_s = self._pending.popleft()
            events.append((seg_id, self._label(start_s, end_s)))
        return events

    def _next_chunk(self) -> tuple[np.ndarray, bool, bool] | None:
        if self._finished:
            return None
        first = self._frames == 0
        start = 0 if first else self._extractor.audio_chunk_start(self._frames)
        size = (
            self._extractor.num_samples_first_audio_chunk
            if first
            else self._extractor.num_samples_per_audio_chunk
        )
        last = start + size > self._samples
        if last and not self._ended:
            return None
        rel_start = max(0, start - self._offset)
        chunk = self._audio[rel_start:]
        if last and len(chunk) < self._extractor.win_length:
            self._finished = True
            return None
        return (chunk if last else chunk[:size]).copy(), first, last

    def _infer_chunk(
        self, audio: np.ndarray, *, first: bool, last: bool
    ) -> tuple[np.ndarray, NemotronSpeakerCache | None]:
        feats, mask, lookahead = self._extractor.extract(
            audio,
            is_streaming=True,
            is_first_audio_chunk=first,
            is_last_audio_chunk=last,
        )
        feats = feats.to(device=self._device, dtype=torch.float32)
        mask = mask.to(device=self._device)
        with torch.inference_mode():
            logits, next_cache = self._model(
                feats,
                attention_mask=mask,
                speaker_cache=self._cache,
                num_lookahead_frames=lookahead,
            )
            active = (logits[0].sigmoid() > 0.5).cpu().numpy()
        return active, next_cache

    def _accept(self, active: np.ndarray, *, last: bool) -> None:
        end = min(len(self._activity), self._frames + len(active))
        if end > self._frames:
            self._activity[self._frames : end] = active[: end - self._frames]
        self._frames = end
        self._finished = last
        keep = self._extractor.audio_chunk_start(self._frames)
        if keep > self._offset:
            drop = min(len(self._audio), keep - self._offset)
            self._audio = self._audio[drop:]
            self._offset += drop

    def _label(self, start_sample: int, end_sample: int) -> str | None:
        start_f = max(0, start_sample // self._hop)
        end_f = min(self._frames, max(start_f + 1, (end_sample + self._hop - 1) // self._hop))
        if start_f >= self._frames or end_f <= start_f:
            return None
        counts = self._activity[start_f:end_f].sum(axis=0)
        if not counts.any():
            return None
        column = int(counts.argmax())
        return self._labels.setdefault(column, f"说话人{len(self._labels) + 1}")


class NemotronDiarizerEngine:
    """Thread-safe offline + streaming Nemotron-3-Diarization engine."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        device: str = "cpu",
        attn_impl: str = "sdpa",
        streaming_mode: str = "low_latency",
        num_threads: int | None = None,
    ) -> None:
        root = Path(model_dir)
        config_path = root / "config.json"
        processor_path = root / "processor_config.json"
        weights_path = root / "model.safetensors"
        for p in (config_path, processor_path, weights_path):
            if not p.is_file():
                raise FileNotFoundError(f"Missing Nemotron checkpoint file: {p}")

        if num_threads is not None and num_threads > 0 and device == "cpu":
            torch.set_num_threads(num_threads)

        self.config = NemotronConfig.from_dict(json.loads(config_path.read_text("utf-8")))
        self.extractor = NemotronFeatureExtractor.from_dict(
            json.loads(processor_path.read_text("utf-8")),
            streaming_mode=streaming_mode,
        )
        if self.extractor.sampling_rate != SAMPLE_RATE:
            raise ValueError("Nemotron requires 16 kHz audio")

        self.device = torch.device(device)
        self.model = NemotronDiarizationModel(self.config, attn_impl=attn_impl)
        state = load_file(str(weights_path), device="cpu")
        missing, unexpected = self.model.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Nemotron weight mismatch: missing={missing}, unexpected={unexpected}"
            )
        self.model.to(device=self.device, dtype=torch.float32).eval()
        self._offline_lock = threading.Lock()

    def diarize_pcm(self, pcm: np.ndarray) -> list[SpeakerSpan]:
        """Run full-recording offline diarization on 16 kHz mono float32 PCM."""
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim != 1 or not np.all(np.isfinite(arr)):
            raise ValueError("Diarization requires finite 1D mono float32 audio")
        if arr.size < self.extractor.win_length:
            return []
        with self._offline_lock:
            feats, mask, _ = self.extractor.extract(arr, is_streaming=False)
            feats = feats.to(device=self.device, dtype=torch.float32)
            mask = mask.to(device=self.device)
            with torch.inference_mode():
                logits, _ = self.model(feats, attention_mask=mask)
            return extract_speaker_spans(
                logits,
                mask,
                num_samples=len(arr),
                hop_length=self.extractor.hop_length,
            )

    def create_stream(self) -> NemotronStreamingSession:
        """Create an independent streaming diarization session sharing model weights."""
        return NemotronStreamingSession(self.model, self.extractor, device=self.device)
