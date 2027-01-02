"""Regression tests for offline throughput optimizations (main & ascend-910b)."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from app.core.config import settings
from app.services.asr.forced_aligner import ForcedAligner
from app.services.asr.r2t2_engine import R2T2Engine
from app.utils.audio import get_audio_duration, load_audio_file
from app.utils.audio_splitter import AudioSegment, AudioSplitter
from app.utils.segmenter import find_segment_boundaries
from app.utils.speaker_diarizer import DiarizationResult, SpeakerSegment


class PauseSegmenterAndFastIOTest(unittest.TestCase):
    def test_pause_segmenter_covers_full_timeline_with_no_disk_writes(self) -> None:
        sr = 16000
        rng = np.random.default_rng(123)
        # 75 s of speech bursts separated by 0.5 s pauses
        parts = []
        for i in range(15):
            parts.append((rng.normal(0, 0.1, 4500 * 16)).astype(np.float32))
            parts.append(np.zeros(500 * 16, dtype=np.float32))
        audio = np.concatenate(parts)

        bounds = find_segment_boundaries(
            audio, max_chunk_s=30.0, target_chunk_s=22.0, min_chunk_s=6.0, sr=sr
        )
        self.assertGreaterEqual(len(bounds), 3)
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(bounds[-1][1], len(audio))
        for prev, curr in zip(bounds, bounds[1:]):
            self.assertEqual(prev[1], curr[0])
        self.assertTrue(all(0 < e - s <= 30 * sr for s, e in bounds))

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(settings, "MAX_SEGMENT_SEC", 30.0),
            patch.object(settings, "TARGET_SEGMENT_SEC", 22.0),
        ):
            segments = AudioSplitter().split_audio_file(
                "in-memory.wav",
                output_dir=directory,
                speech_segments=None,
                audio_data=audio,
                write_files=False,
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertTrue(all(seg.temp_file is None for seg in segments))
        np.testing.assert_array_equal(
            np.concatenate([seg.audio_data for seg in segments]), audio
        )

    def test_fast_soundfile_duration_and_load(self) -> None:
        sr = 16000
        expected = np.linspace(-0.5, 0.5, sr * 2, dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            wav_path = str(Path(directory) / "sample.wav")
            sf.write(wav_path, expected, sr, subtype="FLOAT")
            with patch(
                "app.utils.audio.librosa.load",
                side_effect=AssertionError("librosa.load should not be called for 16k WAV"),
            ):
                self.assertAlmostEqual(get_audio_duration(wav_path), 2.0, places=4)
                loaded, loaded_sr = load_audio_file(wav_path, target_sr=sr)
            self.assertEqual(loaded_sr, sr)
            np.testing.assert_allclose(loaded, expected, atol=1e-5)


class BatchedForcedAlignerTest(unittest.TestCase):
    def test_align_transcripts_batches_and_skips_empty_units(self) -> None:
        backend = ForcedAligner.__new__(ForcedAligner)
        backend._timestamp_token_id = 42
        backend._timestamp_segment_time = 80
        backend._max_num_seqs = 2
        backend._lock = threading.Lock()

        calls: list[int] = []

        def fake_encode(requests, pooling_task=None):
            self.assertEqual(pooling_task, "token_classify")
            calls.append(len(requests))
            outputs = []
            for req in requests:
                n_ts = req["prompt"].count("<timestamp>")
                bins = list(range(1, n_ts + 1))
                outputs.append(
                    SimpleNamespace(
                        prompt_token_ids=[9] + [42] * n_ts + [10],
                        outputs=SimpleNamespace(data=np.eye(32)[[31] + bins + [31]]),
                    )
                )
            return outputs

        backend._forced_aligner = SimpleNamespace(encode=fake_encode)
        wav = np.zeros(16000, dtype=np.float32)
        aligned = backend.align_transcripts(
            [
                (None, "甲乙", wav),
                (None, "，。！？", wav),
                (None, "丙", wav),
                (None, "丁戊", wav),
            ]
        )
        # 3 non-empty items chunked into batch sizes [2, 1]
        self.assertEqual(calls, [2, 1])
        self.assertEqual([x["text"] for x in aligned[0]], ["甲", "乙"])
        self.assertEqual(aligned[1], [])
        self.assertEqual([x["text"] for x in aligned[2]], ["丙"])
        self.assertEqual([x["text"] for x in aligned[3]], ["丁", "戊"])

    def test_r2t2_engine_uses_batched_forced_aligner_without_temp_files(self) -> None:
        engine = R2T2Engine.__new__(R2T2Engine)
        engine.device = "cuda:0"
        engine.model_id = "confucius4-r2t2"
        aligner = ForcedAligner.__new__(ForcedAligner)
        aligner.align_transcripts = Mock(
            return_value=[
                [{"text": "甲", "start_ms": 100, "end_ms": 300}],
                [{"text": "乙", "start_ms": 200, "end_ms": 400}],
            ]
        )
        engine.aligner = aligner

        wav1 = np.zeros(16000, dtype=np.float32)
        wav2 = np.ones(16000, dtype=np.float32)
        segments = [
            AudioSegment(0, 1000, audio_data=wav1, temp_file=None),
            AudioSegment(1000, 2000, audio_data=wav2, temp_file=None),
        ]
        with (
            patch(
                "app.services.asr.r2t2_engine.transcribe_segment",
                side_effect=lambda a, _: "甲" if a is wav1 else "乙",
            ),
            patch(
                "app.services.asr.r2t2_engine.restore_punctuation",
                side_effect=lambda texts: list(texts),
            ),
        ):
            results = engine.transcribe_segments(segments, word_timestamps=True)
        aligner.align_transcripts.assert_called_once()
        self.assertEqual([r.text for r in results], ["甲", "乙"])
        self.assertEqual(results[0].word_tokens[0].start_time, 0.1)
        self.assertEqual(results[1].word_tokens[0].start_time, 0.2)


class ParallelDiarizationOverlapTest(unittest.TestCase):
    def test_diarization_overlaps_concurrently_with_asr(self) -> None:
        diar_started = threading.Event()
        asr_saw_diar_running = threading.Event()

        def slow_diarize(_audio_path: str) -> DiarizationResult:
            diar_started.set()
            asr_saw_diar_running.wait(timeout=2.0)
            return DiarizationResult(
                segments=[SpeakerSegment(0.0, 2.0, "说话人1", 0.95)],
                probabilities=np.ones((200, 8), dtype=np.float32),
                frame_seconds=0.01,
                duration=2.0,
                speaker_ids=("说话人1",) + (None,) * 7,
            )

        def fake_transcribe(_audio: np.ndarray, _context: str) -> str:
            if diar_started.wait(timeout=2.0):
                asr_saw_diar_running.set()
            return "并行测试"

        engine = R2T2Engine.__new__(R2T2Engine)
        engine.device = "cuda:0"
        engine.model_id = "confucius4-r2t2"
        engine.aligner = None

        with tempfile.TemporaryDirectory() as directory:
            wav_path = str(Path(directory) / "parallel.wav")
            sf.write(wav_path, np.zeros(32000, dtype=np.float32), 16000)
            with (
                patch.object(settings, "TEMP_DIR", directory),
                patch.object(settings, "SEGMENTATION_MODE", "auto"),
                patch(
                    "app.utils.speaker_diarizer.get_speaker_diarizer",
                    return_value=SimpleNamespace(diarize=slow_diarize),
                ),
                patch(
                    "app.services.asr.r2t2_engine.transcribe_segment",
                    side_effect=fake_transcribe,
                ),
                patch(
                    "app.services.asr.r2t2_engine.restore_punctuation",
                    side_effect=lambda texts: list(texts),
                ),
            ):
                result = engine.transcribe_long_audio(
                    wav_path,
                    enable_speaker_diarization=True,
                    word_timestamps=False,
                )
        self.assertTrue(
            asr_saw_diar_running.is_set(),
            "ASR did not run concurrently with Nemotron diarization",
        )
        self.assertEqual(result.text, "并行测试")
        self.assertEqual(result.segments[0].speaker_id, "说话人1")

    def test_failed_background_diarization_stops_before_alignment(self) -> None:
        def failing_diarize(_audio_path: str) -> DiarizationResult:
            raise RuntimeError("Nemotron boom")

        engine = R2T2Engine.__new__(R2T2Engine)
        engine.device = "cuda:0"
        engine.model_id = "confucius4-r2t2"
        engine.aligner = Mock()

        with tempfile.TemporaryDirectory() as directory:
            wav_path = str(Path(directory) / "fail.wav")
            sf.write(wav_path, np.zeros(32000, dtype=np.float32), 16000)
            with (
                patch.object(settings, "TEMP_DIR", directory),
                patch.object(settings, "SEGMENTATION_MODE", "auto"),
                patch(
                    "app.utils.speaker_diarizer.get_speaker_diarizer",
                    return_value=SimpleNamespace(diarize=failing_diarize),
                ),
                patch(
                    "app.services.asr.r2t2_engine.transcribe_segment",
                    return_value="文本",
                ),
                patch(
                    "app.services.asr.r2t2_engine.restore_punctuation",
                    side_effect=lambda texts: list(texts),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "Nemotron boom"):
                    engine.transcribe_long_audio(
                        wav_path,
                        enable_speaker_diarization=True,
                        word_timestamps=True,
                    )
                self.assertEqual(list(Path(directory).iterdir()), [Path(wav_path)])
        engine.aligner.align_transcript.assert_not_called()


class RegressionBugsTest(unittest.TestCase):
    def test_pause_split_long_audio_passes_uniform_alignment_and_assign_speakers(
        self,
    ) -> None:
        """Regression for sub-ms cut rounding crashing assign_speakers on >60s audio."""
        from app.services.asr.engines import ASRSegmentResult
        from app.services.asr.speaker_attribution import assign_speakers
        from app.services.asr.uniform_alignment import uniform_word_timestamps

        sr = 16000
        rng = np.random.default_rng(7)
        parts = []
        for _ in range(15):
            parts.append(rng.normal(0, 0.1, 4500 * 16).astype(np.float32))
            parts.append(np.zeros(500 * 16, dtype=np.float32))
        long_audio = np.concatenate(parts)  # 75.0 s
        tail_sample_audio = np.concatenate([long_audio[: 60 * sr], np.zeros(1, dtype=np.float32)])

        for label, wav in (("75s", long_audio), ("60s+1", tail_sample_audio)):
            with self.subTest(case=label):
                segments = AudioSplitter().split_audio_file(
                    "unused.wav",
                    speech_segments=None,
                    audio_data=wav,
                    write_files=False,
                )
                self.assertGreater(len(segments), 1)
                np.testing.assert_array_equal(
                    np.concatenate([seg.audio_data for seg in segments]), wav
                )
                duration = len(wav) / sr
                diar = DiarizationResult(
                    segments=[SpeakerSegment(0.0, duration, "说话人1", 0.95)],
                    probabilities=np.ones((int(duration * 100) + 1, 8), dtype=np.float32),
                    frame_seconds=0.01,
                    duration=duration,
                    speaker_ids=("说话人1",) + (None,) * 7,
                )
                results = [
                    ASRSegmentResult(
                        text="你好世界测试",
                        start_time=seg.start_sec,
                        end_time=seg.end_sec,
                        word_tokens=uniform_word_timestamps(
                            "你好世界测试", len(seg.audio_data) / sr
                        ),
                    )
                    for seg in segments
                ]
                assigned = assign_speakers(results, diar)
                self.assertEqual(len(assigned), len(segments))

    def test_http_session_disables_env_proxies(self) -> None:
        from app.services.realtime.client import _get_http_session

        self.assertFalse(_get_http_session().trust_env)

    def test_concurrent_files_respect_shared_server_admission_limit(self) -> None:
        """Regression for multiple concurrent files overflowing /v1/transcribe and hitting 503."""
        import json
        import time
        from concurrent.futures import ThreadPoolExecutor

        from app.services.realtime import client as rt_client

        limit = 2
        lock = threading.Lock()
        in_flight = 0
        peak_in_flight = 0
        rejected = 0

        def fake_post(url, *, data, headers, timeout, stream):
            nonlocal in_flight, peak_in_flight, rejected
            with lock:
                in_flight += 1
                if in_flight > limit:
                    rejected += 1
                    in_flight -= 1
                    resp = Mock(status_code=503)
                    resp.__enter__ = Mock(return_value=resp)
                    resp.__exit__ = Mock(return_value=False)
                    return resp
                peak_in_flight = max(peak_in_flight, in_flight)
            try:
                time.sleep(0.02)
                payload = json.dumps({"text": "ok"}).encode()
                resp = Mock(status_code=200)
                resp.iter_content.return_value = [payload]
                resp.__enter__ = Mock(return_value=resp)
                resp.__exit__ = Mock(return_value=False)
                return resp
            finally:
                with lock:
                    in_flight -= 1

        session = Mock()
        session.post.side_effect = fake_post
        engine = R2T2Engine.__new__(R2T2Engine)
        engine.device = "cuda:0"
        engine.model_id = "confucius4-r2t2"
        engine.aligner = None

        segments = [
            AudioSegment(i * 1000, (i + 1) * 1000, audio_data=np.zeros(16000, dtype=np.float32))
            for i in range(6)
        ]

        with (
            patch.object(settings, "DEVICE", "cuda:0"),
            patch.object(settings, "R2T2_OFFLINE_CONCURRENCY", limit),
            patch.object(settings, "R2T2_URL", "http://127.0.0.1:8001"),
            patch.object(rt_client, "_get_http_session", return_value=session),
            patch(
                "app.services.asr.r2t2_engine.restore_punctuation",
                side_effect=lambda texts: list(texts),
            ),
            ThreadPoolExecutor(max_workers=2) as files_pool,
        ):
            f1 = files_pool.submit(engine.transcribe_segments, segments)
            f2 = files_pool.submit(engine.transcribe_segments, segments)
            r1, r2 = f1.result(), f2.result()

        self.assertEqual(rejected, 0)
        self.assertLessEqual(peak_in_flight, limit)
        self.assertEqual(len(r1), 6)
        self.assertEqual(len(r2), 6)


if __name__ == "__main__":
    unittest.main()
