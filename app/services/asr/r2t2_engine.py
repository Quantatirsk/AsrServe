"""Independent offline recognition through the shared R2T2 inference service."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from app.core.config import settings
from app.core.device import detect_device
from app.services.realtime.client import transcribe_segment
from app.services.realtime.protocol import MODEL_ID, get_offline_concurrency

from .engines import ASRFullResult, ASRSegmentResult, WordToken
from .forced_aligner import ForcedAligner, _load_audio
from .long_audio import prepare_long_audio
from .punctuation import restore_punctuation
from .rust_backend import RustForcedAligner
from .uniform_alignment import uniform_word_timestamps

if TYPE_CHECKING:
    from app.utils.audio_splitter import AudioSegment


class R2T2Engine:
    def __init__(
        self,
        forced_aligner_path: str = "Qwen/Qwen3-ForcedAligner-0.6B",
    ) -> None:
        self.device = (
            settings.DEVICE
            if settings.DEVICE == "npu:0"
            else detect_device(settings.DEVICE)
        )
        self.model_id = MODEL_ID
        self.aligner = (
            None
            if settings.ALIGNMENT_MODE == "uniform"
            else (
                RustForcedAligner(forced_aligner_path)
                if self.device == "cpu"
                else ForcedAligner(forced_aligner_path)
            )
        )

    def close(self) -> None:
        if self.device == "cpu" and self.aligner is not None:
            self.aligner.close()

    def transcribe_segments(
        self,
        segments: Sequence[AudioSegment],
        hotwords: str = "",
        sample_rate: int = 16000,
        word_timestamps: bool = False,
        check_abort: Callable[[], None] | None = None,
    ) -> list[ASRSegmentResult]:
        needs_file_for_aligner = word_timestamps and isinstance(
            self.aligner, RustForcedAligner
        )
        for segment in segments:
            if segment.temp_file is not None:
                if not segment.temp_file or not Path(segment.temp_file).is_file():
                    raise FileNotFoundError(
                        f"Missing audio segment: {segment.temp_file}"
                    )
            elif segment.audio_data is None or needs_file_for_aligner:
                raise FileNotFoundError(f"Missing audio segment: {segment.temp_file}")
        audios = [
            segment.audio_data
            if segment.audio_data is not None
            else _load_audio(segment.temp_file)
            for segment in segments
        ]
        if check_abort is not None:
            check_abort()
        concurrency = max(1, min(get_offline_concurrency(), len(audios) or 1))
        if concurrency <= 1:
            texts = [transcribe_segment(audio, hotwords) for audio in audios]
        else:
            pool = ThreadPoolExecutor(concurrency)
            try:
                texts = list(
                    pool.map(lambda audio: transcribe_segment(audio, hotwords), audios)
                )
            finally:
                pool.shutdown(cancel_futures=True)
        if check_abort is not None:
            check_abort()
        texts = restore_punctuation(texts)
        if check_abort is not None:
            check_abort()
        batch_aligned: list[list[dict[str, float | str]]] | None = None
        if word_timestamps and isinstance(self.aligner, ForcedAligner):
            batch_aligned = self.aligner.align_transcripts(
                [
                    (segment.temp_file, text, audio)
                    for segment, audio, text in zip(segments, audios, texts)
                ]
            )
        results = []
        for idx, (segment, audio, text) in enumerate(zip(segments, audios, texts)):
            words = None
            if word_timestamps and self.aligner is None:
                words = uniform_word_timestamps(text, len(audio) / 16000)
            elif word_timestamps:
                aligned = (
                    batch_aligned[idx]
                    if batch_aligned is not None
                    else self.aligner.align_transcript(
                        audio_path=segment.temp_file, text=text, audio=audio
                    )
                )
                words = [
                    WordToken(
                        text=str(item["text"]),
                        start_time=round(float(item["start_ms"]) / 1000.0, 3),
                        end_time=round(float(item["end_ms"]) / 1000.0, 3),
                    )
                    for item in aligned
                ]
            results.append(
                ASRSegmentResult(
                    text=text,
                    start_time=segment.start_sec,
                    end_time=segment.end_sec,
                    word_tokens=words or None,
                )
            )
        return results

    def transcribe_long_audio(
        self,
        audio_path: str,
        hotwords: str = "",
        sample_rate: int = 16000,
        enable_speaker_diarization: bool = True,
        word_timestamps: bool = False,
        timestamp_scale: float = 1.0,
        task_id: str | None = None,
    ) -> ASRFullResult:
        need_word_timestamps = word_timestamps or enable_speaker_diarization
        write_segment_files = (
            need_word_timestamps and isinstance(self.aligner, RustForcedAligner)
        )
        with prepare_long_audio(
            audio_path,
            enable_speaker_diarization,
            self.model_id,
            task_id,
            write_segment_files=write_segment_files,
        ) as audio:
            results = self.transcribe_segments(
                audio.segments,
                hotwords=hotwords,
                sample_rate=sample_rate,
                word_timestamps=need_word_timestamps,
                check_abort=audio.check_diarization,
            )
            result = audio.finish(
                results, timestamp_scale, word_timestamps=word_timestamps
            )
            if need_word_timestamps:
                result.word_timestamp_method = (
                    "uniform_fallback" if self.aligner is None else "forced_alignment"
                )
            return result
