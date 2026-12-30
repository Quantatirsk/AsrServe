"""Pinned nvidia/Nemotron-3-Diarization assets. Runtime never fetches anything."""

from __future__ import annotations

import fcntl
import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16000
MAX_STREAM_SECONDS = 3600

MODEL_ID = "nvidia/Nemotron-3-Diarization"
REVISION = "f667ed73aee57d40cc39428eb768b4fd87a0a29e"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "nemotron-3-diarization"


@dataclass(frozen=True)
class SpeakerSpan:
    """Speaker activity interval on the 16 kHz mono sample timeline."""

    start_sample: int
    end_sample: int
    speaker: str
    confidence: float = 1.0


FILES: dict[str, tuple[int, str]] = {
    "config.json": (
        1458,
        "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873",
    ),
    "processor_config.json": (
        623,
        "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
    ),
    "model.safetensors": (
        396954592,
        "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
    ),
}


def valid(path: Path, name: str) -> bool:
    size, digest = FILES[name]
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def verify(root: Path) -> None:
    for name in FILES:
        if not valid(root / name, name):
            raise RuntimeError(
                f"Missing or corrupt Nemotron file {name} in {root}. "
                "Run python -m scripts.prepare_models --with-diarizer first."
            )


@contextmanager
def model_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is preparing the diarizer model") from exc
        yield
