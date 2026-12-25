"""MLX runs only on its owner thread, including model creation and destruction."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .assets import MODEL_DIR, model_lock, verify
from .protocol import RATE, BackendError, Clip, Hypothesis


class Engine:
    """Adapted from ninehills/cohere-asr-mlx engine.py; see vendor/cohere_mlx/LICENSE."""

    def __init__(self, root: Path):
        import mlx.core as mx

        from vendor.cohere_mlx.features import NativeMelFeatureExtractor
        from vendor.cohere_mlx.mlx_model import CohereAsrV2MLXModel
        from vendor.cohere_mlx.tokenizer import SimpleTokenizer

        if not mx.metal.is_available():
            raise RuntimeError("Apple Silicon with Metal is required")
        self.mx = mx
        config = json.loads((root / "processor_config.json").read_text())
        self.template = config["prompt_template"]
        self.auto = config["prompt_slots"]["language"]["auto"]
        self.tokenizer = SimpleTokenizer(root / "tokenizer.json")
        self.features = NativeMelFeatureExtractor.from_model_dir(root, backend="mlx")
        self.model = CohereAsrV2MLXModel(root, quant_mode="q8-q6")

    def transcribe_batch(self, clips: list[Clip]) -> list[Hypothesis]:
        if not clips:
            return []
        if len(clips) > 8 or len({c.language for c in clips}) != 1:
            raise ValueError("MLX batches must contain up to eight clips of one language")
        language = clips[0].language or self.auto
        prefix = [
            self.tokenizer.token_to_id(t.format(language=language, transcript_mode="verbatim"))
            for t in self.template
        ]
        if None in prefix:
            raise BackendError("Unknown Cohere control token")
        encoded = []
        for clip in clips:
            # Tiny tails do not have enough frames for a feature window. Right padding
            # is only for inference and never changes the public sample clock.
            pcm = clip.pcm
            if len(pcm) < RATE // 10:
                pcm = np.pad(pcm, (0, RATE // 10 - len(pcm)))
            mel, valid_len = self.features.extract(pcm)
            kv = self.model.encode(mel, valid_len=valid_len)
            self.mx.async_eval(*(arr for pair in kv for arr in pair))
            encoded.append(kv)
        sequences = self.model.batch_greedy_decode(prefix, encoded, max_new_tokens=256)
        results = []
        for clip, ids in zip(clips, sequences, strict=True):
            tokens = ids[len(prefix) :]
            if not tokens:
                raise BackendError("MLX returned no generated tokens")
            reason = "eos" if tokens[-1] == self.model.eos_token_id else "length"
            results.append(Hypothesis(clip.id, self.tokenizer.decode(tokens).strip(), reason))
        return results


class MlxBackend:
    def __init__(self, root: Path = MODEL_DIR):
        self.root = root
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-metal")
        self._engine: Engine | None = None

    def _load(self):
        with model_lock(self.root):
            verify(self.root)
            engine = Engine(self.root)
            probe = Clip(0, 0, RATE, np.zeros(RATE, dtype=np.float32), "en")
            if engine.transcribe_batch([probe])[0].finish_reason != "eos":
                raise BackendError("MLX startup probe did not finish")
            self._engine = engine

    async def start(self):
        await asyncio.get_running_loop().run_in_executor(self._pool, self._load)

    async def healthy(self):
        return self._engine is not None

    async def decode_batch(self, clips: list[Clip]) -> list[Hypothesis]:
        if self._engine is None:
            raise BackendError("MLX is not ready")
        return await asyncio.get_running_loop().run_in_executor(
            self._pool, self._engine.transcribe_batch, clips
        )

    def _unload(self):
        self._engine = None

    async def close(self):
        await asyncio.get_running_loop().run_in_executor(self._pool, self._unload)
        self._pool.shutdown()
