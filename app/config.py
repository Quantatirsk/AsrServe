"""One backend per process. No automatic switch from on-device to remote inference."""

import os
import sys
from dataclasses import dataclass, field
from urllib.parse import urlsplit


def parse_http_url(raw: str, *, label: str) -> str:
    """Validate one private HTTP(S) base URL without credentials, query, or fragment."""
    cleaned = raw.strip().rstrip("/")
    url = urlsplit(cleaned)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        raise ValueError(f"Set {label} to a private HTTP(S) base URL")
    return cleaned


def parse_vllm_urls(raw: str) -> tuple[str, ...]:
    """Parse one or comma-separated private HTTP(S) worker base URLs."""
    parts = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    if not parts:
        raise ValueError("Set VLLM_URL to a private HTTP(S) base URL")
    return tuple(parse_http_url(part, label="VLLM_URL") for part in parts)


@dataclass(frozen=True)
class Settings:
    backend: str = "mlx"
    api_key: str = field(default="", repr=False)
    vllm_url: str = ""
    vllm_api_key: str = field(default="", repr=False)
    vllm_max_concurrency: int = 8
    diarizer_url: str = ""
    diarizer_api_key: str = field(default="", repr=False)
    diarizer_model_dir: str = ""
    diarizer_max_concurrency: int = 4
    scheduler_workers: int = 8
    scheduler_capacity: int = 32
    file_slots: int = 4
    stream_slots: int = 4
    host: str = "127.0.0.1"
    port: int = 18003

    def __post_init__(self):
        if self.backend not in ("mlx", "vllm"):
            raise ValueError("ASR_BACKEND must be mlx or vllm")
        if self.backend == "vllm":
            parse_vllm_urls(self.vllm_url)
        if self.diarizer_url:
            parse_http_url(self.diarizer_url, label="DIARIZER_URL")
        if not 0 < self.port <= 65535:
            raise ValueError("Invalid PORT")
        if self.vllm_max_concurrency < 1:
            raise ValueError("VLLM_MAX_CONCURRENCY must be >= 1")
        if self.diarizer_max_concurrency < 1:
            raise ValueError("DIARIZER_MAX_CONCURRENCY must be >= 1")
        if self.scheduler_workers < 1:
            raise ValueError("ASR_SCHEDULER_WORKERS must be >= 1")
        if self.scheduler_capacity < 1:
            raise ValueError("ASR_SCHEDULER_CAPACITY must be >= 1")
        if self.file_slots < 1 or self.stream_slots < 1:
            raise ValueError("ASR_MAX_FILE_SLOTS and ASR_MAX_STREAM_SLOTS must be >= 1")

    @classmethod
    def from_env(cls):
        raw_url = os.getenv("VLLM_URL", "http://127.0.0.1:8000").strip()
        n_urls = max(1, len([p for p in raw_url.split(",") if p.strip()]))
        return cls(
            backend=os.getenv("ASR_BACKEND", "mlx" if sys.platform == "darwin" else "vllm"),
            api_key=os.getenv("API_KEY", "").strip(),
            vllm_url=",".join(p.strip().rstrip("/") for p in raw_url.split(",") if p.strip()),
            vllm_api_key=os.getenv("VLLM_API_KEY", "").strip(),
            vllm_max_concurrency=int(os.getenv("VLLM_MAX_CONCURRENCY", str(8 * n_urls))),
            diarizer_url=os.getenv("DIARIZER_URL", "").strip().rstrip("/"),
            diarizer_api_key=os.getenv("DIARIZER_API_KEY", "").strip(),
            diarizer_model_dir=os.path.expanduser(os.getenv("DIARIZER_MODEL_DIR", "").strip()),
            diarizer_max_concurrency=int(os.getenv("DIARIZER_MAX_CONCURRENCY", "4")),
            scheduler_workers=int(os.getenv("ASR_SCHEDULER_WORKERS", str(8 * n_urls))),
            scheduler_capacity=int(os.getenv("ASR_SCHEDULER_CAPACITY", str(32 * n_urls))),
            file_slots=int(os.getenv("ASR_MAX_FILE_SLOTS", str(4 * n_urls))),
            stream_slots=int(os.getenv("ASR_MAX_STREAM_SLOTS", str(4 * n_urls))),
            host=os.getenv("HOST", "127.0.0.1"),
            port=int(os.getenv("PORT", "18003")),
        )
