"""Download the pinned MLX inputs with resumable ranges, then populate the Metal cache."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

from app.backends.assets import FILES, MODEL_DIR, REVISION, model_lock, valid, verify

BLOCK = 8 << 20
BASE = f"https://huggingface.co/CohereLabs/cohere-transcribe-2.0/resolve/{REVISION}"


def fetch_part(path: Path, name: str, start: int) -> int:
    size = FILES[name][0]
    end = min(start + BLOCK, size)
    headers = {"Range": f"bytes={start}-{end - 1}"} if size > BLOCK else {}
    for attempt in range(4):
        try:
            with urlopen(Request(f"{BASE}/{name}", headers=headers), timeout=60) as response:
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


def download(root: Path, name: str):
    target = root / name
    if valid(target, name):
        return
    if target.exists():
        raise RuntimeError(f"Existing file failed verification; move it aside first: {target}")
    partial = root / (name + ".partial")
    journal = root / f".{name}.{BLOCK}.ranges"
    completed = set()
    if partial.exists() and journal.exists():
        completed = set(journal.read_text().splitlines())
    partial.touch()
    offsets = [i for i in range(0, FILES[name][0], BLOCK) if str(i) not in completed]
    print(f"{name}: {len(offsets)} ranges remaining", flush=True)
    with journal.open("a") as log, ThreadPoolExecutor(max_workers=10) as pool:
        tasks = [pool.submit(fetch_part, partial, name, start) for start in offsets]
        try:
            for n, task in enumerate(as_completed(tasks), 1):
                print(task.result(), file=log, flush=True)
                if n % 10 == 0:
                    print(f"{name}: {n}/{len(tasks)}", flush=True)
        finally:
            for task in tasks:
                task.cancel()
    if not valid(partial, name):
        raise RuntimeError(f"Bad SHA-256: move {partial} and {journal} aside before retrying")
    partial.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="verify files without network or Metal"
    )
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
