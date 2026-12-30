"""Pure speaker-aware offline segmentation over 16 kHz mono audio."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.backends.protocol import RATE
from app.core.segmenter import find_segment_boundaries

from .protocol import SpeakerSpan

FRAME_SAMPLES = RATE // 100  # 10 ms frame step matching Nemotron logits.
SAME_SPEAKER_MERGE_GAP_FRAMES = 100  # 1.0 s pause stays within one turn.
MAX_ABSORB_INTERJECTION_FRAMES = 50  # < 0.5 s sandwiched interjection absorbed.
UNCOVERED_SPLIT_GAP_SAMPLES = RATE * 2  # Gaps > 2.0 s keep audible speech unlabeled.
TURN_PAD_SAMPLES = RATE // 4  # 0.25 s acoustic margin into surrounding silence.


@dataclass(frozen=True)
class SpeakerCut:
    """Sample-accurate clip interval paired with its dominant speaker label."""

    start_sample: int
    end_sample: int
    speaker: str | None


def _dominant_turns(num_samples: int, spans: list[SpeakerSpan]) -> list[tuple[int, int, str]]:
    """Collapse possibly overlapping spans into smoothed, non-overlapping speaker turns."""
    n_frames = max(1, (num_samples + FRAME_SAMPLES - 1) // FRAME_SAMPLES)
    speaker_names: list[str] = []
    speaker_to_idx: dict[str, int] = {}
    valid_spans: list[tuple[int, int, int, float]] = []

    for span in sorted(spans, key=lambda s: (s.start_sample, s.end_sample)):
        start_s = max(0, min(num_samples, span.start_sample))
        end_s = max(0, min(num_samples, span.end_sample))
        if end_s <= start_s or not span.speaker:
            continue
        idx = speaker_to_idx.get(span.speaker)
        if idx is None:
            idx = len(speaker_names)
            speaker_to_idx[span.speaker] = idx
            speaker_names.append(span.speaker)
        start_f = start_s // FRAME_SAMPLES
        end_f = min(n_frames, max(start_f + 1, (end_s + FRAME_SAMPLES - 1) // FRAME_SAMPLES))
        valid_spans.append((start_f, end_f, idx, float(span.confidence)))

    if not valid_spans:
        return []

    n_speakers = len(speaker_names)
    conf = np.zeros((n_frames, n_speakers), dtype=np.float32)
    active = np.zeros((n_frames, n_speakers), dtype=bool)
    for start_f, end_f, idx, score in valid_spans:
        active[start_f:end_f, idx] = True
        conf[start_f:end_f, idx] = np.maximum(conf[start_f:end_f, idx], max(score, 1e-3))

    frame_owner = np.full(n_frames, -1, dtype=np.int32)
    current = -1
    for frame in range(n_frames):
        row = active[frame]
        if not row.any():
            continue
        if current >= 0 and row[current]:
            frame_owner[frame] = current
            continue
        candidates = np.flatnonzero(row)
        if len(candidates) == 1:
            current = int(candidates[0])
        else:
            best_pos = int(np.argmax(conf[frame, candidates]))
            current = int(candidates[best_pos])
        frame_owner[frame] = current

    # Extract contiguous non-empty runs.
    runs: list[list[int]] = []
    frame = 0
    while frame < n_frames:
        owner = int(frame_owner[frame])
        if owner < 0:
            frame += 1
            continue
        end = frame + 1
        while end < n_frames and frame_owner[end] == owner:
            end += 1
        runs.append([frame, end, owner])
        frame = end

    if not runs:
        return []

    def merge_same(items: list[list[int]]) -> list[list[int]]:
        merged: list[list[int]] = []
        for start_f, end_f, owner in items:
            if (
                merged
                and merged[-1][2] == owner
                and start_f - merged[-1][1] <= SAME_SPEAKER_MERGE_GAP_FRAMES
            ):
                merged[-1][1] = end_f
            else:
                merged.append([start_f, end_f, owner])
        return merged

    runs = merge_same(runs)

    # Absorb brief sandwiched interjections (< 0.5 s) so a main speaker's sentence isn't fractured.
    smoothed: list[list[int]] = []
    i = 0
    while i < len(runs):
        if (
            smoothed
            and i + 1 < len(runs)
            and smoothed[-1][2] == runs[i + 1][2]
            and runs[i][1] - runs[i][0] < MAX_ABSORB_INTERJECTION_FRAMES
            and runs[i][0] - smoothed[-1][1] <= SAME_SPEAKER_MERGE_GAP_FRAMES
            and runs[i + 1][0] - runs[i][1] <= SAME_SPEAKER_MERGE_GAP_FRAMES
        ):
            smoothed[-1][1] = runs[i + 1][1]
            i += 2
            continue
        smoothed.append(runs[i])
        i += 1

    runs = merge_same(smoothed)
    return [
        (
            start_f * FRAME_SAMPLES,
            min(num_samples, end_f * FRAME_SAMPLES),
            speaker_names[owner],
        )
        for start_f, end_f, owner in runs
    ]


def _subsplit(
    pcm: np.ndarray, start: int, end: int, speaker: str | None, *, short: bool
) -> list[SpeakerCut]:
    if end <= start:
        return []
    strategy = (
        dict(max_chunk_s=10, target_chunk_s=6, min_chunk_s=2)
        if short
        else dict(max_chunk_s=25, target_chunk_s=20, min_chunk_s=4)
    )
    sub_bounds = find_segment_boundaries(pcm[start:end], **strategy)
    return [SpeakerCut(start + a, start + b, speaker) for a, b in sub_bounds if b > a]


def build_speaker_cuts(
    pcm: np.ndarray,
    spans: list[SpeakerSpan],
    *,
    short: bool = False,
) -> list[SpeakerCut]:
    """Turn diarization spans into bounded, ordered, non-overlapping ASR cuts."""
    num_samples = len(pcm)
    if num_samples == 0:
        return []

    turns = _dominant_turns(num_samples, spans)
    if not turns:
        return _subsplit(pcm, 0, num_samples, None, short=short)

    # Expand turn edges into surrounding silence and keep any long audible gaps unlabeled.
    raw_regions: list[tuple[int, int, str | None]] = []

    first_start = turns[0][0]
    if first_start > UNCOVERED_SPLIT_GAP_SAMPLES:
        lead_end = max(0, first_start - TURN_PAD_SAMPLES)
        if lead_end > 0 and np.any(pcm[:lead_end]):
            raw_regions.append((0, lead_end, None))
        cur_start = lead_end
    else:
        cur_start = 0

    for idx, (_, turn_end, speaker) in enumerate(turns):
        if idx + 1 < len(turns):
            next_start = turns[idx + 1][0]
            gap = next_start - turn_end
            if gap <= 0:
                cut_end = turn_end
                next_cur_start = turn_end
            elif gap <= UNCOVERED_SPLIT_GAP_SAMPLES:
                mid = turn_end + gap // 2
                cut_end = mid
                next_cur_start = mid
            else:
                cut_end = min(num_samples, turn_end + TURN_PAD_SAMPLES)
                next_cur_start = max(cut_end, next_start - TURN_PAD_SAMPLES)
            raw_regions.append((cur_start, cut_end, speaker))
            if next_cur_start > cut_end and np.any(pcm[cut_end:next_cur_start]):
                raw_regions.append((cut_end, next_cur_start, None))
            cur_start = next_cur_start
        else:
            tail_gap = num_samples - turn_end
            if tail_gap <= UNCOVERED_SPLIT_GAP_SAMPLES:
                raw_regions.append((cur_start, num_samples, speaker))
            else:
                cut_end = min(num_samples, turn_end + TURN_PAD_SAMPLES)
                raw_regions.append((cur_start, cut_end, speaker))
                if cut_end < num_samples and np.any(pcm[cut_end:num_samples]):
                    raw_regions.append((cut_end, num_samples, None))

    cuts: list[SpeakerCut] = []
    for start, end, speaker in raw_regions:
        cuts.extend(_subsplit(pcm, start, end, speaker, short=short))
    return cuts
