"""Independent Qwen forced alignment; recognition runs in the shared R2T2 service."""

from __future__ import annotations

import importlib
import logging
import os
import threading
import time
from collections.abc import Sequence

import librosa
import numpy as np

from app.infrastructure import resolve_huggingface_snapshot_dir
from app.utils.audio import read_audio_fast

from .qwen3_alignment import repair_timestamps, split_alignment_units

logger = logging.getLogger(__name__)
_DEFAULT_SAMPLE_RATE = 16000


def _load_audio(audio_path: str) -> np.ndarray:
    fast = read_audio_fast(audio_path, _DEFAULT_SAMPLE_RATE)
    if fast is not None:
        return fast
    audio, _sample_rate = librosa.load(audio_path, sr=_DEFAULT_SAMPLE_RATE, mono=True)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _build_alignment_prompt(tokens: list[str]) -> str:
    body = "<timestamp><timestamp>".join(tokens) + "<timestamp><timestamp>"
    return f"<|audio_start|><|audio_pad|><|audio_end|>{body}"


def _gpu_memory_utilization() -> float:
    value = float(os.getenv("FORCED_ALIGNER_GPU_MEMORY_UTILIZATION", "0.15"))
    if not 0.0 < value <= 1.0:
        raise ValueError(
            "FORCED_ALIGNER_GPU_MEMORY_UTILIZATION must be greater than zero and at most one"
        )
    return value


def _max_num_seqs() -> int:
    value = int(os.getenv("FORCED_ALIGNER_MAX_NUM_SEQS", "8"))
    if value < 1:
        raise ValueError("FORCED_ALIGNER_MAX_NUM_SEQS must be greater than zero")
    return value


class ForcedAligner:
    def __init__(self, model_path: str) -> None:
        try:
            vllm_module = importlib.import_module("vllm")
        except ImportError as exc:
            raise RuntimeError(
                "CUDA forced alignment requires vllm[audio]==0.30.0"
            ) from exc
        model_path = str(resolve_huggingface_snapshot_dir(model_path))
        memory = _gpu_memory_utilization()
        max_num_seqs = _max_num_seqs()
        enforce_eager = os.getenv("FORCED_ALIGNER_ENFORCE_EAGER", "1") == "1"
        logger.info(
            "Loading Qwen3 forced aligner: %s (gpu_memory_utilization=%s, max_num_seqs=%s)",
            model_path,
            memory,
            max_num_seqs,
        )
        self._lock = threading.Lock()
        self._max_num_seqs = max_num_seqs
        self._forced_aligner = vllm_module.LLM(
            model=model_path,
            runner="pooling",
            max_num_seqs=max_num_seqs,
            limit_mm_per_prompt={"audio": 1},
            enforce_eager=enforce_eager,
            gpu_memory_utilization=memory,
            hf_overrides={
                "architectures": ["Qwen3ASRForcedAlignerForTokenClassification"],
            },
        )
        config = self._forced_aligner.llm_engine.vllm_config.model_config.hf_config
        self._timestamp_token_id = int(config.timestamp_token_id)
        self._timestamp_segment_time = float(config.timestamp_segment_time)

    def _decode_output(
        self,
        output: object,
        tokens: list[str],
        audio_array: np.ndarray,
        audio_label: str,
    ) -> list[dict[str, float | str]]:
        logits = output.outputs.data
        predictions = (
            logits.argmax(-1)
            if hasattr(logits, "argmax")
            else np.argmax(logits, axis=-1)
        )
        ts_predictions = [
            float(pred.item() if hasattr(pred, "item") else pred)
            * float(self._timestamp_segment_time or 0.0)
            for tid, pred in zip(output.prompt_token_ids, predictions)
            if int(tid) == int(self._timestamp_token_id or -1)
        ]

        expected_timestamps = len(tokens) * 2
        if len(ts_predictions) != expected_timestamps:
            raise RuntimeError(
                "Forced aligner timestamp count mismatch: "
                f"expected={expected_timestamps}, got={len(ts_predictions)}, tokens={len(tokens)}"
            )

        fixed_timestamps = repair_timestamps(
            ts_predictions, len(audio_array) * 1000.0 / _DEFAULT_SAMPLE_RATE
        )
        repaired = sum(a != b for a, b in zip(ts_predictions, fixed_timestamps))
        if repaired:
            logger.warning(
                "Repaired forced alignment timestamps: file=%s changed=%s total=%s",
                audio_label,
                repaired,
                expected_timestamps,
            )
        aligned: list[dict[str, float | str]] = []
        for index, token in enumerate(tokens):
            start_ms = fixed_timestamps[index * 2]
            end_ms = fixed_timestamps[index * 2 + 1]
            aligned.append({"text": token, "start_ms": start_ms, "end_ms": end_ms})
        return aligned

    def align_transcript(
        self,
        audio_path: str,
        text: str,
        audio: np.ndarray | None = None,
    ) -> list[dict[str, float | str]]:
        return self.align_transcripts([(audio_path, text, audio)])[0]

    def align_transcripts(
        self,
        items: Sequence[tuple[str | None, str, np.ndarray | None]],
    ) -> list[list[dict[str, float | str]]]:
        """Batch-align multiple (audio_path, text, audio) tuples in GPU batches."""
        results: list[list[dict[str, float | str]]] = [[] for _ in items]
        pending: list[tuple[int, str, list[str], np.ndarray, dict[str, object]]] = []
        for idx, (audio_path, text, audio) in enumerate(items):
            tokens = split_alignment_units(text)
            if not tokens:
                continue
            if audio is not None:
                audio_array = audio
            elif audio_path:
                audio_array = _load_audio(audio_path)
            else:
                raise ValueError("Alignment requires audio array or audio_path")
            label = os.path.basename(audio_path) if audio_path else f"segment-{idx}"
            pending.append(
                (
                    idx,
                    label,
                    tokens,
                    audio_array,
                    {
                        "prompt": _build_alignment_prompt(tokens),
                        "multi_modal_data": {"audio": audio_array},
                    },
                )
            )
        if not pending:
            return results

        aligner = self._forced_aligner
        lock = getattr(self, "_lock", None)
        batch_size = max(1, int(getattr(self, "_max_num_seqs", 16)))
        stage_started = time.monotonic()
        total_units = sum(len(entry[2]) for entry in pending)
        logger.info(
            "Qwen GPU alignment started: segments=%s units=%s batch_size=%s",
            len(pending),
            total_units,
            batch_size,
        )
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            requests = [entry[4] for entry in chunk]
            if lock is not None:
                with lock:
                    outputs = aligner.encode(requests, pooling_task="token_classify")
            else:
                outputs = aligner.encode(requests, pooling_task="token_classify")
            if len(outputs) != len(chunk):
                raise RuntimeError(
                    f"Forced aligner output count mismatch: expected={len(chunk)}, got={len(outputs)}"
                )
            for (idx, label, tokens, audio_array, _req), output in zip(
                chunk, outputs, strict=True
            ):
                results[idx] = self._decode_output(output, tokens, audio_array, label)
        logger.info(
            "Qwen GPU alignment finished: segments=%s units=%s elapsed_seconds=%.2f",
            len(pending),
            total_units,
            time.monotonic() - stage_started,
        )
        return results
