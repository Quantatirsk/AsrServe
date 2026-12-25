"""Native Mel-spectrogram feature extractor matching HF CohereAsrFeatureExtractor (zero PyTorch)."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

EPSILON = 1e-5
LOG_ZERO_GUARD_VALUE = float(2.0**-24)


def _hertz_to_mel_slaney(freq: float | np.ndarray) -> float | np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * freq / 200.0
    if isinstance(freq, np.ndarray):
        log_region = freq >= min_log_hertz
        mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
    elif freq >= min_log_hertz:
        mels = min_log_mel + np.log(freq / min_log_hertz) * logstep
    return mels


def _mel_to_hertz_slaney(mels: float | np.ndarray) -> float | np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    if isinstance(mels, np.ndarray):
        log_region = mels >= min_log_mel
        freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
    elif mels >= min_log_mel:
        freq = min_log_hertz * np.exp(logstep * (mels - min_log_mel))
    return freq


def build_slaney_mel_filter_bank(
    num_frequency_bins: int = 257,
    num_mel_filters: int = 128,
    min_frequency: float = 0.0,
    max_frequency: float = 8000.0,
    sampling_rate: int = 16000,
) -> np.ndarray:
    """Pure-NumPy Slaney Mel filterbank bit-exact with transformers.audio_utils.mel_filter_bank.

    Returns contiguous float32 array of shape (num_frequency_bins, num_mel_filters).
    """
    mel_min = _hertz_to_mel_slaney(min_frequency)
    mel_max = _hertz_to_mel_slaney(max_frequency)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes)).astype(np.float32, copy=False)

    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    mel_filters *= np.expand_dims(enorm, 0)
    return np.ascontiguousarray(mel_filters, dtype=np.float32)


class NativeMelFeatureExtractor:
    """Exact native Mel-STFT extractor matching CohereAsrFeatureExtractor without PyTorch.

    Default MLX GPU backend (`backend="mlx"`) runs natively on unified memory with zero host
    sync before `encode()`:
      1. Fused Metal kernel: deterministic dither + preemphasis + center pad + Hann window + n_fft zero-pad
      2. Native `mx.fft.rfft(..., axis=-1)`
      3. Shapeless-compiled MLX post-RFFT: power spectrum -> Slaney Mel matmul -> log(x + 2^-24)
         -> per-bin unbiased mean/std normalization -> BF16 cast

    Also supports `backend="cpu"` (SciPy pocketfft + Accelerate BLAS) for A/B comparison.
    """

    def __init__(
        self,
        feature_size: int = 128,
        sampling_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        preemphasis: float = 0.97,
        dither: float = 1e-5,
        max_audio_clip_s: float = 35.0,
        overlap_chunk_second: float = 5.0,
        min_energy_window_samples: int = 1600,
        backend: str = "mlx",
        fft_workers: int = 2,
    ) -> None:
        self.feature_size = int(feature_size)
        self.sampling_rate = int(sampling_rate)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.preemphasis = float(preemphasis) if preemphasis is not None else 0.0
        self.dither = float(dither)
        self.max_audio_clip_s = float(max_audio_clip_s)
        self.overlap_chunk_second = float(overlap_chunk_second)
        self.min_energy_window_samples = int(min_energy_window_samples)
        self.backend = backend
        self.fft_workers = int(fft_workers)

        self.fast_path_threshold_s = max(0.0, self.max_audio_clip_s - self.overlap_chunk_second)
        self._n_freqs = self.n_fft // 2 + 1
        # Circular-shift magnitude invariance: placing the 400-sample Hann window at [0:400]
        # instead of [56:456] shifts phase only, leaving |RFFT|^2 mathematically identical.
        self._win_pad_left = (self.n_fft - self.win_length) // 2
        self._center_pad_win = self.n_fft // 2 - self._win_pad_left  # 256 - 56 = 200

        # Periodic=False Hann window matching torch.hann_window(win_length, periodic=False)
        self._window_np = np.ascontiguousarray(np.hanning(self.win_length), dtype=np.float32)
        self._mel_filters_np = build_slaney_mel_filter_bank(
            num_frequency_bins=self._n_freqs,
            num_mel_filters=self.feature_size,
            min_frequency=0.0,
            max_frequency=self.sampling_rate / 2.0,
            sampling_rate=self.sampling_rate,
        )

        # Deterministic pre-cached dither buffer (float32 normal * dither) sized for max chunk
        init_cap = max(1, int(round((self.max_audio_clip_s + 5.0) * self.sampling_rate)))
        self._dither_np = self._build_dither_np(init_cap)

        # Reusable CPU scratch buffers (only allocated if backend == "cpu")
        self._scratch_buf: np.ndarray | None = None
        self._scratch_x: np.ndarray | None = None

        # MLX arrays, fused preemph+window Metal kernel, and compiled post-RFFT graph
        self._window_mx = mx.array(self._window_np)
        self._mel_filters_mx = mx.array(self._mel_filters_np)
        self._dither_mx = mx.array(self._dither_np)
        self._k_pre = self._build_pre_kernel()
        self._mlx_post_rfft = self._build_mlx_post_rfft()

    @classmethod
    def from_model_dir(
        cls,
        model_path: str | Path,
        backend: str = "mlx",
        fft_workers: int = 2,
    ) -> NativeMelFeatureExtractor:
        cfg_path = Path(model_path) / "processor_config.json"
        fe_cfg: dict = {}
        if cfg_path.exists():
            proc_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            fe_cfg = proc_cfg.get("feature_extractor", {})
        return cls(
            feature_size=int(fe_cfg.get("feature_size", 128)),
            sampling_rate=int(fe_cfg.get("sampling_rate", 16000)),
            n_fft=int(fe_cfg.get("n_fft", 512)),
            win_length=int(fe_cfg.get("win_length", 400)),
            hop_length=int(fe_cfg.get("hop_length", 160)),
            preemphasis=float(fe_cfg.get("preemphasis", 0.97)),
            dither=float(fe_cfg.get("dither", 1e-5)),
            max_audio_clip_s=float(fe_cfg.get("max_audio_clip_s", 35.0)),
            overlap_chunk_second=float(fe_cfg.get("overlap_chunk_second", 5.0)),
            min_energy_window_samples=int(fe_cfg.get("min_energy_window_samples", 1600)),
            backend=backend,
            fft_workers=fft_workers,
        )

    def _build_dither_np(self, length: int) -> np.ndarray:
        if self.dither <= 0.0:
            return np.zeros(length, dtype=np.float32)
        rng = np.random.default_rng(42)
        return np.ascontiguousarray(rng.standard_normal(length) * self.dither, dtype=np.float32)

    def _ensure_dither_capacity(self, n: int) -> None:
        if n > self._dither_np.shape[0]:
            new_cap = max(n, self._dither_np.shape[0] * 2)
            self._dither_np = self._build_dither_np(new_cap)
            self._dither_mx = mx.array(self._dither_np)

    def _build_pre_kernel(self):
        n_fft = self.n_fft
        win_len = self.win_length
        hop = self.hop_length
        pad_l = self._center_pad_win
        preemph = f"{self.preemphasis:.9g}f"
        return mx.fast.metal_kernel(
            name=f"mel_preemph_win_{n_fft}_{win_len}_{hop}",
            input_names=["wav", "dither", "win"],
            output_names=["out"],
            source=f"""
                uint gid = thread_position_in_grid.x;
                uint j = gid % {n_fft}u;
                uint t = gid / {n_fft}u;
                if (j >= {win_len}u) {{
                    out[gid] = 0.0f;
                    return;
                }}
                int n = int(wav_shape[0]);
                int idx = int(t) * {hop} + int(j) - {pad_l};
                if (idx < 0 || idx >= n) {{
                    out[gid] = 0.0f;
                    return;
                }}
                float cur = wav[idx] + dither[idx];
                float prev = (idx > 0) ? (wav[idx - 1] + dither[idx - 1]) : 0.0f;
                out[gid] = (cur - {preemph} * prev) * win[j];
            """,
        )

    def _build_mlx_post_rfft(self):
        mel_fb = self._mel_filters_mx
        log_guard = LOG_ZERO_GUARD_VALUE
        eps = EPSILON

        def _post_rfft(spec: mx.array, inv_n: mx.array, inv_nm1: mx.array) -> mx.array:
            power = spec.real * spec.real + spec.imag * spec.imag
            mel = mx.log(power @ mel_fb + log_guard)
            mean = mx.sum(mel, axis=0, keepdims=True) * inv_n
            diff = mel - mean
            std = mx.sqrt(mx.sum(diff * diff, axis=0, keepdims=True) * inv_nm1)
            norm = diff / (std + eps)
            return norm[None, :, :].astype(mx.bfloat16)

        return mx.compile(_post_rfft, shapeless=True)

    @staticmethod
    def _to_mono_f32(waveform: np.ndarray) -> np.ndarray:
        wav = np.asarray(waveform, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1, dtype=np.float32)
        if not wav.flags.c_contiguous:
            wav = np.ascontiguousarray(wav, dtype=np.float32)
        return wav

    def _find_split_point_energy(self, waveform: np.ndarray, start_idx: int, end_idx: int) -> int:
        segment = waveform[start_idx:end_idx]
        win = self.min_energy_window_samples
        if segment.shape[0] <= win:
            return (start_idx + end_idx) // 2

        min_energy = float("inf")
        quietest_idx = start_idx
        upper = segment.shape[0] - win
        for i in range(0, upper, win):
            window = segment[i : i + win]
            energy = float(np.sqrt(np.mean(window * window)))
            if energy < min_energy:
                min_energy = energy
                quietest_idx = start_idx + i
        return quietest_idx

    def split_audio_chunks_energy(self, waveform: np.ndarray) -> list[np.ndarray]:
        """Match CohereAsrFeatureExtractor._split_audio_chunks_energy for long audio (>30s)."""
        wav = self._to_mono_f32(waveform)
        duration_s = wav.shape[0] / self.sampling_rate
        if duration_s <= self.fast_path_threshold_s:
            return [wav]

        chunk_size = max(1, int(round(self.max_audio_clip_s * self.sampling_rate)))
        boundary_context_size = max(1, int(round(self.overlap_chunk_second * self.sampling_rate)))
        total_samples = wav.shape[0]
        if total_samples <= chunk_size:
            return [wav]

        chunks: list[np.ndarray] = []
        idx = 0
        while idx < total_samples:
            if idx + chunk_size >= total_samples:
                if total_samples > idx:
                    chunks.append(wav[idx:total_samples])
                break

            search_start = max(idx, idx + chunk_size - boundary_context_size)
            search_end = min(idx + chunk_size, total_samples)
            if search_end <= search_start:
                split_point = idx + chunk_size
            else:
                split_point = self._find_split_point_energy(wav, search_start, search_end)

            split_point = max(idx + 1, min(split_point, total_samples))
            chunks.append(wav[idx:split_point])
            idx = split_point

        return chunks

    def extract_mlx(self, waveform: np.ndarray) -> tuple[mx.array, int]:
        """Extract normalized log-Mel features natively on MLX GPU."""
        wav = self._to_mono_f32(waveform)
        n = int(wav.shape[0])
        valid_len = (n + self.n_fft // 2 * 2 - self.n_fft) // self.hop_length
        if valid_len <= 1:
            return mx.zeros((1, max(0, valid_len), self.feature_size), dtype=mx.bfloat16), max(0, valid_len)

        self._ensure_dither_capacity(n)
        wav_mx = mx.array(wav, dtype=mx.float32)
        frames = self._k_pre(
            inputs=[wav_mx, self._dither_mx, self._window_mx],
            output_shapes=[(valid_len, self.n_fft)],
            output_dtypes=[mx.float32],
            grid=(valid_len * self.n_fft, 1, 1),
            threadgroup=(256, 1, 1),
        )[0]
        spec = mx.fft.rfft(frames, axis=-1)
        inv_n = mx.array(1.0 / valid_len, dtype=mx.float32)
        inv_nm1 = mx.array(1.0 / (valid_len - 1), dtype=mx.float32)
        return self._mlx_post_rfft(spec, inv_n, inv_nm1), valid_len

    def extract_cpu(self, waveform: np.ndarray) -> tuple[mx.array, int]:
        """Extract normalized log-Mel features on CPU via SciPy pocketfft + Accelerate BLAS."""
        import scipy.fft

        wav = self._to_mono_f32(waveform)
        n = int(wav.shape[0])
        valid_len = (n + self.n_fft // 2 * 2 - self.n_fft) // self.hop_length
        if valid_len <= 1:
            return mx.zeros((1, max(0, valid_len), self.feature_size), dtype=mx.bfloat16), max(0, valid_len)

        self._ensure_dither_capacity(n)
        pad_l = self._center_pad_win
        min_len = (valid_len - 1) * self.hop_length + self.win_length
        total_len = max(pad_l + n + pad_l, min_len)

        if self._scratch_buf is None or total_len > self._scratch_buf.shape[0]:
            self._scratch_buf = np.zeros(
                max(total_len + self.n_fft, self._dither_np.shape[0] + self.n_fft), dtype=np.float32
            )
        if self._scratch_x is None or n > self._scratch_x.shape[0]:
            self._scratch_x = np.zeros(max(n, self._dither_np.shape[0]), dtype=np.float32)

        buf = self._scratch_buf[:total_len]
        buf[:pad_l] = 0.0
        buf[pad_l + n :] = 0.0

        if self.dither > 0.0:
            x = self._scratch_x[:n]
            np.add(wav, self._dither_np[:n], out=x)
        else:
            x = wav

        if self.preemphasis != 0.0:
            buf[pad_l] = x[0]
            if n > 1:
                dst = buf[pad_l + 1 : pad_l + n]
                np.multiply(x[:-1], np.float32(self.preemphasis), out=dst)
                np.subtract(x[1:], dst, out=dst)
        else:
            buf[pad_l : pad_l + n] = x

        stride = buf.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            buf,
            shape=(valid_len, self.win_length),
            strides=(self.hop_length * stride, stride),
        )
        windowed = frames * self._window_np
        spec = scipy.fft.rfft(
            windowed,
            n=self.n_fft,
            axis=-1,
            workers=self.fft_workers,
            overwrite_x=True,
        )
        power = spec.real * spec.real + spec.imag * spec.imag

        mel = power @ self._mel_filters_np
        mel += np.float32(LOG_ZERO_GUARD_VALUE)
        np.log(mel, out=mel)

        mel -= mel.mean(axis=0, keepdims=True)
        std = np.sqrt(np.einsum("ij,ij->j", mel, mel) / np.float32(valid_len - 1))
        mel /= std + np.float32(EPSILON)

        return mx.array(mel[None, :, :], dtype=mx.bfloat16), valid_len

    def extract(self, waveform: np.ndarray) -> tuple[mx.array, int]:
        if self.backend == "cpu":
            return self.extract_cpu(waveform)
        return self.extract_mlx(waveform)
