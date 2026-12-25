"""One backend per process. No automatic switch from on-device to remote inference."""

import os
import sys
from dataclasses import dataclass, field
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    backend: str = "mlx"
    api_key: str = field(default="", repr=False)
    vllm_url: str = ""
    vllm_api_key: str = field(default="", repr=False)
    host: str = "127.0.0.1"
    port: int = 18003

    def __post_init__(self):
        if self.backend not in ("mlx", "vllm"):
            raise ValueError("ASR_BACKEND must be mlx or vllm")
        if self.backend == "vllm":
            url = urlsplit(self.vllm_url)
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username is not None
                or url.query
                or url.fragment
            ):
                raise ValueError("Set VLLM_URL to a private HTTP(S) base URL")
        if not 0 < self.port <= 65535:
            raise ValueError("Invalid PORT")

    @classmethod
    def from_env(cls):
        return cls(
            backend=os.getenv("ASR_BACKEND", "mlx" if sys.platform == "darwin" else "vllm"),
            api_key=os.getenv("API_KEY", "").strip(),
            vllm_url=os.getenv("VLLM_URL", "http://127.0.0.1:8000").rstrip("/"),
            vllm_api_key=os.getenv("VLLM_API_KEY", "").strip(),
            host=os.getenv("HOST", "127.0.0.1"),
            port=int(os.getenv("PORT", "18003")),
        )
