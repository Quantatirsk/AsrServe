"""Pinned, original 2B model only. Runtime never fetches anything."""

import fcntl
import hashlib
from contextlib import contextmanager
from pathlib import Path

REVISION = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / REVISION
FILES = {
    "config.json": (1938, "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68"),
    "processor_config.json": (
        1187,
        "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
    ),
    "tokenizer.json": (1816684, "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
    "model.safetensors": (
        4294823566,
        "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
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
                f"Missing or corrupt {name}. Run python -m scripts.prepare_models first."
            )


@contextmanager
def model_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is preparing this model") from exc
        yield
