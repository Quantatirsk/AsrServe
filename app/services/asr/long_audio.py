"""Diarized audio preparation, result assembly, and temporary file ownership."""

from __future__ import annotations

import logging
import os
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional, Sequence

from app.core.config import settings
from app.core.logging import log_inference_metrics
from app.services.asr.engines.base import ASRFullResult, ASRSegmentResult
from app.utils.audio import get_audio_duration, load_audio_file

if TYPE_CHECKING:
    from app.utils.audio_splitter import AudioSegment
    from app.utils.speaker_diarizer import DiarizationResult

logger = logging.getLogger(__name__)


@dataclass
class OfflineASRRequest:
    model_id: str
    audio_path: str
    hotwords: str = ""
    sample_rate: int = 16000
    enable_speaker_diarization: bool = True
    word_timestamps: bool = False
    timestamp_scale: float = 1.0
    task_id: Optional[str] = None


@dataclass
class PreparedLongAudio:
    segments: Sequence[AudioSegment]
    duration: float
    diarization: DiarizationResult | None = None
    _diarization_future: Future[DiarizationResult] | None = field(
        default=None, repr=False, compare=False
    )

    def check_diarization(self) -> None:
        """Raise immediately if background diarization has already failed."""
        if self._diarization_future is not None and self._diarization_future.done():
            self.resolve_diarization()

    def resolve_diarization(self) -> DiarizationResult | None:
        if self.diarization is None and self._diarization_future is not None:
            self.diarization = self._diarization_future.result()
            self._diarization_future = None
        return self.diarization

    def finish(
        self,
        results: Sequence[ASRSegmentResult],
        timestamp_scale: float,
        *,
        word_timestamps: bool = True,
    ) -> ASRFullResult:
        from .speaker_attribution import assign_speakers, consolidate_speaker_turns

        diarization = self.resolve_diarization()
        absolute = [
            replace(result, start_time=segment.start_sec, end_time=segment.end_sec)
            for segment, result in zip(self.segments, results, strict=True)
            if result.text
        ]
        groups = (
            assign_speakers(absolute, diarization)
            if diarization is not None
            else absolute
        )
        output = [
            replace(
                group,
                start_time=group.start_time * timestamp_scale,
                end_time=group.end_time * timestamp_scale,
                word_tokens=[
                    replace(
                        word,
                        start_time=word.start_time * timestamp_scale,
                        end_time=word.end_time * timestamp_scale,
                    )
                    for word in group.word_tokens
                ]
                if group.word_tokens
                else None,
            )
            for group in groups
        ]
        speaker_segments = None
        if diarization is not None:
            output = consolidate_speaker_turns(output)
            speaker_segments = [
                replace(
                    span,
                    start_sec=span.start_sec * timestamp_scale,
                    end_sec=span.end_sec * timestamp_scale,
                )
                for span in diarization.segments
            ]
        if not word_timestamps:
            output = [replace(group, word_tokens=None) for group in output]
        return ASRFullResult(
            text="\n".join(result.text for result in results if result.text),
            segments=output,
            duration=self.duration * timestamp_scale,
            speaker_segments=speaker_segments,
        )


@contextmanager
def prepare_long_audio(
    audio_path: str,
    enable_speaker_diarization: bool,
    model_id: str,
    task_id: str | None = None,
    *,
    write_segment_files: bool = True,
) -> Iterator[PreparedLongAudio]:
    from app.utils.audio_splitter import AudioSplitter
    from app.utils.speaker_diarizer import SpeakerDiarizer, get_speaker_diarizer

    started = time.perf_counter()
    duration = 0.0
    status = "error"
    diarizer_pool: ThreadPoolExecutor | None = None
    diarizer_future: Future[DiarizationResult] | None = None
    try:
        duration = get_audio_duration(audio_path)
        if write_segment_files:
            Path(settings.TEMP_DIR).mkdir(parents=True, exist_ok=True)
            dir_context = tempfile.TemporaryDirectory(
                prefix="asr-segments-", dir=settings.TEMP_DIR
            )
        else:
            dir_context = nullcontext(None)
        # Own the directory, including partial writes; never delete a borrowed input.
        with dir_context as directory:
            mode = getattr(settings, "SEGMENTATION_MODE", "auto")
            audio_data = None
            if mode == "auto" and os.path.isfile(audio_path) and os.path.getsize(audio_path) > 0:
                audio_data, _ = load_audio_file(
                    audio_path, AudioSplitter.DEFAULT_SAMPLE_RATE
                )

            if mode == "nemotron":
                # Legacy mode: wait for Nemotron activity intervals before splitting.
                activity = get_speaker_diarizer().diarize(audio_path)
                if not activity.segments:
                    logger.info(
                        "Nemotron detected no activity; retaining audio for ASR fallback"
                    )
                split_kwargs: dict[str, object] = {
                    "output_dir": directory,
                    "speech_segments": activity.speech_intervals_ms(),
                }
                if not write_segment_files:
                    split_kwargs["write_files"] = False
                segments = AudioSplitter().split_audio_file(audio_path, **split_kwargs)
                yield PreparedLongAudio(
                    segments, duration, activity if enable_speaker_diarization else None
                )
            else:
                # Fast auto mode: pause-based DP split immediately; skip Nemotron
                # when diarization is disabled, or overlap Nemotron concurrently with ASR.
                if enable_speaker_diarization:
                    diarizer = get_speaker_diarizer()
                    diarizer_pool = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="diarize"
                    )
                    if audio_data is not None and isinstance(diarizer, SpeakerDiarizer):
                        diarizer_future = diarizer_pool.submit(
                            diarizer.diarize, audio_path, audio=audio_data
                        )
                    else:
                        diarizer_future = diarizer_pool.submit(
                            diarizer.diarize, audio_path
                        )

                split_kwargs = {
                    "output_dir": directory,
                    "speech_segments": None,
                }
                if audio_data is not None:
                    split_kwargs["audio_data"] = audio_data
                if not write_segment_files:
                    split_kwargs["write_files"] = False
                segments = AudioSplitter().split_audio_file(audio_path, **split_kwargs)
                yield PreparedLongAudio(
                    segments,
                    duration,
                    diarization=None,
                    _diarization_future=diarizer_future,
                )
            status = "success"
    finally:
        if diarizer_future is not None:
            diarizer_future.cancel()
        if diarizer_pool is not None:
            diarizer_pool.shutdown(wait=True, cancel_futures=True)
        log_inference_metrics(
            logger=logger,
            message="Long audio transcription finished",
            task_id=task_id,
            duration_ms=(time.perf_counter() - started) * 1000,
            audio_duration_sec=duration,
            model_id=model_id,
            status=status,
        )
