"""Offline transcription: sample-accurate cuts, bounded batches, ordered results."""

import asyncio
from dataclasses import dataclass
from html import escape

import numpy as np

from app.backends.protocol import RATE, BackendError, Clip, Hypothesis
from app.core.scheduler import Scheduler
from app.core.segmenter import find_segment_boundaries
from app.diarization.protocol import Diarizer, SpeakerSpan
from app.diarization.segmentation import build_speaker_cuts
from app.realtime.events import join_delta


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    text: str
    speaker: str | None = None


def _clock(sample: int, separator: str) -> str:
    ms = (sample * 1000 + RATE // 2) // RATE
    seconds, millis = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{millis:03}"


def subtitles(segments: list[Segment], *, vtt: bool) -> str:
    blocks = ["WEBVTT"] if vtt else []
    sep = "." if vtt else ","
    for index, seg in enumerate((s for s in segments if s.text), 1):
        interval = f"{_clock(seg.start, sep)} --> {_clock(seg.end, sep)}"
        # A recognizer cannot supply markup or insert new cue headers.
        line = escape(" ".join(seg.text.splitlines()), quote=False)
        if seg.speaker:
            line = f"{escape(seg.speaker, quote=False)}: {line}"
        blocks.append(f"{index}\n{interval}\n{line}")
    return "\n\n".join(blocks) + "\n\n"


def payload(
    segments: list[Segment],
    size: int,
    language: str | None,
    verbose: bool,
    *,
    speaker_spans: list[SpeakerSpan] | None = None,
    include_speakers: bool = False,
) -> dict:
    text = ""
    for s in segments:
        text += join_delta(text, s.text)
    result: dict = {"text": text}
    if verbose:
        result["duration"] = size / RATE
        if language is not None:
            result["language"] = language
        serialized_segments = []
        for i, s in enumerate(segments):
            item: dict = {"id": i, "start": s.start / RATE, "end": s.end / RATE, "text": s.text}
            if include_speakers or s.speaker is not None:
                item["speaker"] = s.speaker
            serialized_segments.append(item)
        result["segments"] = serialized_segments
        if speaker_spans is not None:
            result["speaker_segments"] = [
                {
                    "start": round(sp.start_sample / RATE, 3),
                    "end": round(sp.end_sample / RATE, 3),
                    "speaker": sp.speaker,
                    "confidence": sp.confidence,
                }
                for sp in speaker_spans
            ]
    return result


def _bisect(clip: Clip) -> list[Clip]:
    # Choose the quietest 20 ms frame in the middle third, never overlap input.
    width = RATE // 50
    third = len(clip.pcm) // 3
    frames = clip.pcm[third : third + third // width * width].reshape(-1, width)
    offset = third + int(np.argmin(np.mean(frames**2, axis=1))) * width + width // 2
    cut = clip.start_sample + offset
    return [
        Clip(clip.id, clip.start_sample, cut, clip.pcm[:offset], clip.language),
        Clip(cut, cut, clip.end_sample, clip.pcm[offset:], clip.language),
    ]


async def _decode(scheduler: Scheduler, clips: list[Clip]) -> list[Hypothesis]:
    if scheduler.workers == 1 or len(clips) <= 1:
        return await scheduler.decode(clips)
    # Each HTTP request occupies one scheduler slot. Never submit the entire file.
    jobs = [asyncio.create_task(scheduler.decode([c])) for c in clips]
    try:
        return [batch[0] for batch in await asyncio.gather(*jobs)]
    finally:
        for task in jobs:
            task.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


async def _batch(
    scheduler: Scheduler,
    clips: list[Clip],
    speakers: dict[int, str | None],
    depth: int = 0,
) -> list[Segment]:
    # Only digital zero is known silence. Never discard a weak voice by RMS.
    audible = [c for c in clips if np.any(c.pcm)]
    values = {h.id: h for h in await _decode(scheduler, audible)}
    segments: list[Segment] = []
    for clip in clips:
        speaker = speakers.get(clip.id)
        h = values.get(clip.id)
        if h and h.finish_reason == "length":
            if depth >= 2 or len(clip.pcm) < RATE:
                raise BackendError(
                    "Repeated token limit; refusing to return a truncated transcript"
                )
            sub_clips = _bisect(clip)
            sub_speakers = {c.id: speaker for c in sub_clips}
            segments.extend(await _batch(scheduler, sub_clips, sub_speakers, depth + 1))
        else:
            segments.append(
                Segment(clip.start_sample, clip.end_sample, h.text.strip() if h else "", speaker)
            )
    return segments


async def transcribe(
    scheduler: Scheduler,
    pcm: np.ndarray,
    language: str | None,
    *,
    short: bool,
) -> list[Segment]:
    strategy = dict(max_chunk_s=10, target_chunk_s=6, min_chunk_s=2) if short else {}
    bounds = await asyncio.to_thread(find_segment_boundaries, pcm, **strategy)
    segments: list[Segment] = []
    for i in range(0, len(bounds), 4):
        clips = [Clip(a, a, b, pcm[a:b], language) for a, b in bounds[i : i + 4]]
        segments.extend(await _batch(scheduler, clips, {}))
    return segments


async def transcribe_with_diarization(
    scheduler: Scheduler,
    diarizer: Diarizer,
    pcm: np.ndarray,
    language: str | None,
    *,
    short: bool,
) -> tuple[list[Segment], list[SpeakerSpan]]:
    """Diarize whole recording, build speaker-bounded cuts, and batch-decode."""
    spans = await diarizer.diarize(pcm)
    cuts = await asyncio.to_thread(build_speaker_cuts, pcm, spans, short=short)
    segments: list[Segment] = []
    for i in range(0, len(cuts), 4):
        batch_cuts = cuts[i : i + 4]
        clips = [
            Clip(
                cut.start_sample,
                cut.start_sample,
                cut.end_sample,
                pcm[cut.start_sample : cut.end_sample],
                language,
            )
            for cut in batch_cuts
        ]
        speakers = {cut.start_sample: cut.speaker for cut in batch_cuts}
        segments.extend(await _batch(scheduler, clips, speakers))
    return segments, spans
