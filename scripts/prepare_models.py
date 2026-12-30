"""Download pinned Cohere 2B and optional Nemotron-3-Diarization weights with resume."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

from app.backends.assets import FILES, MODEL_DIR, REVISION, model_lock, valid, verify
from diarizer.assets import (
    DEFAULT_MODEL_DIR as DIARIZER_MODEL_DIR,
)
from diarizer.assets import (
    FILES as DIARIZER_FILES,
)
from diarizer.assets import (
    MODEL_ID as DIARIZER_MODEL_ID,
)
from diarizer.assets import (
    REVISION as DIARIZER_REVISION,
)
from diarizer.assets import (
    model_lock as diarizer_model_lock,
)
from diarizer.assets import (
    valid as diarizer_valid,
)
from diarizer.assets import (
    verify as diarizer_verify,
)

BLOCK = 8 << 20
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
BASE = f"{HF_ENDPOINT}/CohereLabs/cohere-transcribe-2.0/resolve/{REVISION}"
DIARIZER_BASE = f"{HF_ENDPOINT}/{DIARIZER_MODEL_ID}/resolve/{DIARIZER_REVISION}"


def fetch_part(path: Path, base_url: str, name: str, size: int, start: int) -> int:
    end = min(start + BLOCK, size)
    headers = {"Range": f"bytes={start}-{end - 1}"} if size > BLOCK else {}
    for attempt in range(4):
        try:
            with urlopen(Request(f"{base_url}/{name}", headers=headers), timeout=60) as response:
                if (
                    headers
                    and response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{size}"
                ):
                    raise OSError("Unexpected Content-Range")
                chunk = response.read(end - start + 1)
                if len(chunk) != end - start:
                    raise OSError("Incomplete download")
            with path.open("r+b") as f:
                f.seek(start)
                f.write(chunk)
            return start
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def download(
    root: Path,
    name: str,
    *,
    base_url: str | None = None,
    files: dict[str, tuple[int, str]] | None = None,
    validator=None,
):
    resolved_base = BASE if base_url is None else base_url
    resolved_files = FILES if files is None else files
    resolved_validator = valid if validator is None else validator
    target = root / name
    if resolved_validator(target, name):
        return
    if target.exists():
        raise RuntimeError(f"Existing file failed verification; move it aside first: {target}")
    partial = root / (name + ".partial")
    journal = root / f".{name}.{BLOCK}.ranges"
    completed = set()
    if partial.exists() and journal.exists():
        completed = set(journal.read_text().splitlines())
    partial.touch()
    size = resolved_files[name][0]
    offsets = [i for i in range(0, size, BLOCK) if str(i) not in completed]
    print(f"{name}: {len(offsets)} ranges remaining", flush=True)
    with journal.open("a") as log, ThreadPoolExecutor(max_workers=10) as pool:
        tasks = [
            pool.submit(fetch_part, partial, resolved_base, name, size, start) for start in offsets
        ]
        try:
            for n, task in enumerate(as_completed(tasks), 1):
                print(task.result(), file=log, flush=True)
                if n % 10 == 0:
                    print(f"{name}: {n}/{len(tasks)}", flush=True)
        finally:
            for task in tasks:
                task.cancel()
    if not resolved_validator(partial, name):
        raise RuntimeError(f"Bad SHA-256: move {partial} and {journal} aside before retrying")
    partial.replace(target)


def prepare_diarizer(*, verify_only: bool) -> None:
    if verify_only:
        diarizer_verify(DIARIZER_MODEL_DIR)
    else:
        with diarizer_model_lock(DIARIZER_MODEL_DIR):
            for name in DIARIZER_FILES:
                download(
                    DIARIZER_MODEL_DIR,
                    name,
                    base_url=DIARIZER_BASE,
                    files=DIARIZER_FILES,
                    validator=diarizer_valid,
                )
    print("Verified", DIARIZER_MODEL_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="verify files without network or Metal"
    )
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument(
        "--with-diarizer",
        action="store_true",
        help="also prepare nvidia/Nemotron-3-Diarization weights",
    )
    parser.add_argument(
        "--diarizer-only",
        action="store_true",
        help="only prepare nvidia/Nemotron-3-Diarization weights",
    )
    args = parser.parse_args()

    if not args.diarizer_only:
        if args.verify:
            verify(MODEL_DIR)
        else:
            with model_lock(MODEL_DIR):
                for name in FILES:
                    download(MODEL_DIR, name)
                if not args.download_only:
                    from app.backends.mlx import Engine

                    Engine(MODEL_DIR)
        print("Verified", MODEL_DIR)

    if args.with_diarizer or args.diarizer_only:
        prepare_diarizer(verify_only=args.verify)


if __name__ == "__main__":
    main()
