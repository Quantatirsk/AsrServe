"""NumPy pause-based DP segmenter. Copyright (c) 2026 Tao Yang, MIT.
See vendor/cohere_mlx/LICENSE and VENDORED_FROM.md for provenance and changes.
"""

from __future__ import annotations

import math

import numpy as np

_FRAME_WIN_S = 0.025  # 25ms RMS window (400 samples @ 16kHz)
_FRAME_HOP_S = 0.010  # 10ms hop (160 samples @ 16kHz)
_SMOOTH_FRAMES = 5    # 50ms moving average
_MIN_PAUSE_S = 0.080  # 80ms minimum pause duration (8 frames)
_DIGITAL_ZERO_FLOOR_DB = -120.0


def _to_mono_f32(waveform: np.ndarray) -> np.ndarray:
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1, dtype=np.float32)
    if not wav.flags.c_contiguous:
        wav = np.ascontiguousarray(wav, dtype=np.float32)
    return wav


def _frame_rms_db(wav: np.ndarray, win: int, hop: int) -> np.ndarray:
    """Compute per-frame RMS energy in dB in a single vectorized pass (<5 ms for 10 min audio)."""
    n = int(wav.shape[0])
    if n < win:
        rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))) if n > 0 else 0.0
        return np.array([20.0 * math.log10(rms + 1e-8)], dtype=np.float64)

    n_frames = (n - win) // hop + 1
    g = math.gcd(win, hop)
    if g >= 16:
        # Sub-block energy path: for 16kHz (win=400, hop=160), g=80 -> 5 sub-blocks per window,
        # stride 2 sub-blocks per hop. Zero full-length float64 copy, zero cumulative drift.
        win_blocks = win // g
        hop_blocks = hop // g
        needed_blocks = (n_frames - 1) * hop_blocks + win_blocks
        blocks = wav[: needed_blocks * g].reshape(needed_blocks, g)
        block_e = np.einsum("ij,ij->i", blocks, blocks, optimize=True).astype(np.float64, copy=False)
        cs = np.empty(needed_blocks + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(block_e, out=cs[1:])
        starts = np.arange(n_frames, dtype=np.int64) * hop_blocks
        win_e = cs[starts + win_blocks] - cs[starts]
    else:
        needed = (n_frames - 1) * hop + win
        sq = np.multiply(wav[:needed], wav[:needed], dtype=np.float32)
        cs = np.empty(needed + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(sq, dtype=np.float64, out=cs[1:])
        starts = np.arange(n_frames, dtype=np.int64) * hop
        win_e = cs[starts + win] - cs[starts]

    rms = np.sqrt(np.maximum(win_e * (1.0 / win), 0.0))
    return 20.0 * np.log10(rms + 1e-8)


def _smooth_db(db: np.ndarray, kernel_size: int = _SMOOTH_FRAMES) -> np.ndarray:
    """Edge-padded moving average over dB envelope."""
    if db.shape[0] < kernel_size or kernel_size <= 1:
        return db
    pad = kernel_size // 2
    padded = np.pad(db, (pad, kernel_size - 1 - pad), mode="edge")
    cs = np.empty(padded.shape[0] + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(padded, out=cs[1:])
    return (cs[kernel_size:] - cs[:-kernel_size]) * (1.0 / kernel_size)


def _pause_penalty(dur_ms: float, dur_s: float, depth_db: float) -> float:
    """Compute DP cut penalty for a detected pause interval."""
    if dur_ms >= 350.0:
        base = 0.0
    elif dur_ms >= 220.0:
        base = 1.5
    elif dur_ms >= 120.0:
        base = 6.0
    else:
        base = 15.0
    # Prefer genuinely longer & deeper inter-sentence pauses over shallow/brief gaps
    bonus = min(dur_s, 0.8) * 1.5 + min(max(depth_db, 0.0) / 40.0, 1.0) * 0.35
    return base - bonus


def find_segment_boundaries(
    waveform: np.ndarray,
    *,
    max_chunk_s: float = 30.0,
    target_chunk_s: float = 22.0,
    min_chunk_s: float = 6.0,
    sr: int = 16000,
) -> list[tuple[int, int]]:
    """Find globally optimal sentence-boundary (start_sample, end_sample) slices via DP.

    Covers [0, len(waveform)] with zero lost audio and zero overlap duplication.
    For audio <= max_chunk_s, returns [(0, len(waveform))] immediately.
    """
    wav = _to_mono_f32(waveform)
    n_samples = int(wav.shape[0])
    if n_samples == 0:
        return [(0, 0)]

    max_samples = int(round(max_chunk_s * sr))
    if n_samples <= max_samples:
        return [(0, n_samples)]

    duration_s = n_samples / float(sr)
    win = max(1, int(round(_FRAME_WIN_S * sr)))
    hop = max(1, int(round(_FRAME_HOP_S * sr)))
    hop_s = hop / float(sr)

    raw_db = _frame_rms_db(wav, win=win, hop=hop)
    smooth_db = _smooth_db(raw_db, _SMOOTH_FRAMES)
    n_frames = int(smooth_db.shape[0])

    # Adaptive noise-floor & speech-level estimation (robust to pure-zero digital silence)
    active_mask = smooth_db > _DIGITAL_ZERO_FLOOR_DB
    active_count = int(np.count_nonzero(active_mask))
    if active_count >= max(10, n_frames // 20):
        active_db = smooth_db[active_mask]
        noise_db = float(np.percentile(active_db, 10))
        speech_db = float(np.percentile(active_db, 85))
    else:
        noise_db = float(np.percentile(smooth_db, 10))
        speech_db = float(np.percentile(smooth_db, 85))

    snr = max(0.0, speech_db - noise_db)
    thresh_db = min(speech_db - 12.0, noise_db + 0.30 * snr)
    if snr > 3.0 and thresh_db < noise_db + 0.15 * snr:
        thresh_db = noise_db + 0.15 * snr

    # Detect contiguous pause intervals >= 80ms
    min_pause_frames = max(1, int(round(_MIN_PAUSE_S / hop_s)))
    is_pause = smooth_db <= thresh_db
    padded_flag = np.empty(n_frames + 2, dtype=np.int8)
    padded_flag[0] = 0
    padded_flag[1:-1] = is_pause
    padded_flag[-1] = 0
    diffs = np.diff(padded_flag)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)

    # Candidate cut points: map frame -> minimum cut penalty
    # Frame 0 is start, frame n_frames is end (both penalty 0.0)
    cand_map: dict[int, float] = {0: 0.0, n_frames: 0.0}
    long_pause_step = max(1, int(round(2.0 / hop_s)))
    long_pause_margin = max(1, int(round(0.40 / hop_s)))

    for s_f, e_f in zip(starts.tolist(), ends.tolist()):
        dur_frames = e_f - s_f
        if dur_frames < min_pause_frames:
            continue
        dur_s = dur_frames * hop_s
        dur_ms = dur_s * 1000.0
        seg_db = smooth_db[s_f:e_f]
        min_db = float(np.min(seg_db))
        depth_db = max(0.0, speech_db - min_db)
        pen = _pause_penalty(dur_ms, dur_s, depth_db)

        # Quietest frame weighted slightly toward center so both sides keep silence margin
        mid = 0.5 * (dur_frames - 1)
        dist = np.abs(np.arange(dur_frames, dtype=np.float64) - mid) / max(1.0, 0.5 * dur_frames)
        cut_f = s_f + int(np.argmin(seg_db + 3.0 * dist))
        if 0 < cut_f < n_frames:
            prev_pen = cand_map.get(cut_f)
            if prev_pen is None or pen < prev_pen:
                cand_map[cut_f] = pen

        # Inside very long silence (>2.0s), add interior candidate cuts so DP stays balanced
        if dur_frames > long_pause_step + 2 * long_pause_margin:
            for sub_f in range(s_f + long_pause_margin, e_f - long_pause_margin, long_pause_step):
                if 0 < sub_f < n_frames:
                    prev_pen = cand_map.get(sub_f)
                    if prev_pen is None or pen < prev_pen:
                        cand_map[sub_f] = pen

    # Effective chunk bounds (guarantee feasibility even if duration < 2 * min_chunk_s)
    min_chunks = max(2, int(math.ceil(duration_s / max_chunk_s)))
    eff_min_s = min_chunk_s
    if duration_s < 2.0 * min_chunk_s or (min_chunks * min_chunk_s > duration_s):
        eff_min_s = min(min_chunk_s, max(0.5, (duration_s / min_chunks) * 0.75))

    min_f = max(1, int(round(eff_min_s / hop_s)))
    max_f = min(n_frames, int(math.floor(max_chunk_s / hop_s)))
    if max_f <= min_f:
        max_f = min(n_frames, min_f + max(1, int(round(1.0 / hop_s))))

    # Emergency fallback local energy minima ONLY in coarse windows lacking any pause candidate
    # Penalty >= 80.0 ensures DP NEVER chooses a fallback if ANY real pause exists in [min_chunk_s, max_chunk_s]
    fb_step = max(1, int(round(2.0 / hop_s)))
    denom_snr = max(1.0, speech_db - noise_db)
    sorted_pause_frames = sorted(cand_map.keys())
    for idx in range(len(sorted_pause_frames) - 1):
        a = sorted_pause_frames[idx]
        b = sorted_pause_frames[idx + 1]
        if b - a > fb_step:
            pos = a + fb_step
            while pos < b:
                w_lo = max(a + 1, pos - fb_step // 2)
                w_hi = min(b, pos + fb_step // 2)
                if w_hi > w_lo:
                    local_seg = smooth_db[w_lo:w_hi]
                    rel_min = int(np.argmin(local_seg))
                    cf = w_lo + rel_min
                    if 0 < cf < n_frames and cf not in cand_map:
                        norm_e = float(np.clip((local_seg[rel_min] - noise_db) / denom_snr, 0.0, 1.0))
                        cand_map[cf] = 80.0 + norm_e * 20.0
                pos += fb_step

    # Sort candidate frames and run global DP
    frames = sorted(cand_map.keys())
    penalties = [cand_map[f] for f in frames]
    m = len(frames)

    inf = float("inf")
    dp = [inf] * m
    parent = [-1] * m
    dp[0] = 0.0

    # Two-pointer range for j in [frames[i] + min_f, frames[i] + max_f]
    j_lo_hint = 1
    for i in range(m - 1):
        ci = dp[i]
        if ci == inf:
            continue
        fi = frames[i]
        lo_f = fi + min_f
        hi_f = fi + max_f
        while j_lo_hint < m and frames[j_lo_hint] < lo_f:
            j_lo_hint += 1
        j = j_lo_hint
        while j < m:
            fj = frames[j]
            if fj > hi_f:
                break
            # Frame centers differ from the first and final sample positions. The
            # backend's 30 s ceiling applies to samples, even for a one-sample tail.
            left = 0 if fi == 0 else fi * hop + win // 2
            right = n_samples if fj == n_frames else fj * hop + win // 2
            if right - left > max_samples:
                break
            seg_s = (fj - fi) * hop_s
            diff_s = seg_s - target_chunk_s
            cost = ci + penalties[j] + 0.04 * (diff_s * diff_s)
            if cost < dp[j]:
                dp[j] = cost
                parent[j] = i
            j += 1

    # Reconstruct optimal cut path (with deterministic equal-split safety fallback if ever unreachable)
    if dp[m - 1] == inf:
        k = max(2, int(math.ceil(duration_s / max_chunk_s)))
        return [(i * n_samples // k, (i + 1) * n_samples // k) for i in range(k)]

    cut_frames: list[int] = []
    cur = m - 1
    while cur > 0:
        cut_frames.append(frames[cur])
        cur = parent[cur]
    cut_frames.reverse()

    # Convert frame indices to exact contiguous sample slices covering [0, n_samples]
    half_win = win // 2
    sample_cuts: list[int] = [0]
    for f in cut_frames[:-1]:
        samp = min(n_samples - 1, max(sample_cuts[-1] + 1, f * hop + half_win))
        sample_cuts.append(samp)
    sample_cuts.append(n_samples)

    return [(sample_cuts[i], sample_cuts[i + 1]) for i in range(len(sample_cuts) - 1)]


def segment_waveform(
    waveform: np.ndarray,
    *,
    max_chunk_s: float = 30.0,
    target_chunk_s: float = 22.0,
    min_chunk_s: float = 6.0,
    sr: int = 16000,
) -> list[np.ndarray]:
    """Segment a 16kHz mono float32 waveform into sentence-boundary chunks covering [0, len(waveform)]."""
    wav = _to_mono_f32(waveform)
    bounds = find_segment_boundaries(
        wav,
        max_chunk_s=max_chunk_s,
        target_chunk_s=target_chunk_s,
        min_chunk_s=min_chunk_s,
        sr=sr,
    )
    if len(bounds) == 1 and bounds[0] == (0, int(wav.shape[0])):
        return [wav]
    return [wav[s:e] for s, e in bounds]
