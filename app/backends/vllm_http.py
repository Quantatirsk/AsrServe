"""Linux HTTP backend adapter for Cohere Transcribe 2.0 on vLLM."""

from __future__ import annotations

import asyncio
import json
import struct
from typing import Literal
from urllib.parse import urlparse

import httpx
import numpy as np

from .protocol import RATE, BackendError, Clip, Hypothesis

VLLM_MODEL = "cohere"
TRANSCRIPTIONS_PATH = "v1/audio/transcriptions"
HEALTH_PATH = "health"
PROBE_SAMPLES = RATE // 2  # 0.5 s short-audio readiness probe
DEFAULT_TIMEOUT = 60.0
DEFAULT_HEALTH_TIMEOUT = 5.0
DEFAULT_PROBE_TIMEOUT = 30.0
DEFAULT_MAX_CONCURRENCY = 8
DEFAULT_MAX_RESPONSE_BYTES = 1_048_576


def _normalize_base_url(base_url: str) -> str:
    if not isinstance(base_url, str):
        raise ValueError("base_url must be a string")
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid vLLM base_url: {base_url!r}")
    return cleaned


def _normalize_base_urls(base_url: str) -> tuple[str, ...]:
    if not isinstance(base_url, str):
        raise ValueError("base_url must be a string")
    parts = [item.strip() for item in base_url.split(",") if item.strip()]
    if not parts:
        raise ValueError(f"Invalid vLLM base_url: {base_url!r}")
    return tuple(_normalize_base_url(part) for part in parts)


_WAV_ENCODE_THREAD_THRESHOLD = RATE * 4  # offload >=4s clips off the event loop


def _encode_wav_pcm16(pcm: np.ndarray) -> bytes:
    if not np.all(np.isfinite(pcm)):
        raise BackendError("Clip PCM contains non-finite samples")
    clipped = np.clip(pcm, -1.0, 1.0)
    pcm16 = np.rint(clipped * 32767.0).astype("<i2")
    raw = pcm16.tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(raw),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        RATE,
        RATE * 2,
        2,
        16,
        b"data",
        len(raw),
    )
    return header + raw


def _parse_finish_reason(value: object) -> Literal["eos", "length", "unknown"]:
    if value in ("eos", "stop"):
        return "eos"
    if value == "length":
        return "length"
    return "unknown"


async def _read_limited_body(response: httpx.Response, max_bytes: int) -> bytes:
    content_length = response.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                raise BackendError(f"vLLM response exceeded {max_bytes} bytes")
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > max_bytes:
            raise BackendError(f"vLLM response exceeded {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_error_snippet(response: httpx.Response, limit: int = 512) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        remaining = limit - total
        if remaining <= 0:
            break
        chunks.append(chunk[:remaining])
        total += len(chunks[-1])
        if total >= limit:
            break
    return b"".join(chunks)


class VllmBackend:
    """Async HTTP client backend targeting a private vLLM Cohere ASR server."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float | httpx.Timeout = DEFAULT_TIMEOUT,
        health_timeout: float = DEFAULT_HEALTH_TIMEOUT,
        probe_timeout: float = DEFAULT_PROBE_TIMEOUT,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if max_response_bytes < 1:
            raise ValueError("max_response_bytes must be >= 1")
        if health_timeout <= 0 or probe_timeout <= 0:
            raise ValueError("timeouts must be positive")

        self._base_urls = _normalize_base_urls(base_url)
        self._base_url = self._base_urls[0]
        self._api_key = api_key.strip() if isinstance(api_key, str) else ""
        self._health_timeout = health_timeout
        self._probe_timeout = probe_timeout
        self._max_concurrency = max_concurrency
        self._max_response_bytes = max_response_bytes
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._closed = False

        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        per_client_conn = max(
            (max_concurrency + len(self._base_urls) - 1) // len(self._base_urls) + 8, 16
        )
        limits = httpx.Limits(
            max_connections=per_client_conn,
            max_keepalive_connections=max(per_client_conn - 4, 16),
        )
        self._clients = [
            httpx.AsyncClient(
                base_url=f"{url}/",
                headers=headers,
                timeout=timeout,
                limits=limits,
                transport=transport,
                trust_env=False,
                follow_redirects=False,
            )
            for url in self._base_urls
        ]
        self._client = self._clients[0]
        self._inflight = [0] * len(self._clients)
        self._rr_cursor = 0

    def _ensure_open(self) -> None:
        if self._closed:
            raise BackendError("VllmBackend is closed")

    def _sanitize_detail(self, raw: bytes) -> str:
        detail = raw[:256].decode("utf-8", errors="replace").strip()
        if self._api_key and self._api_key in detail:
            detail = detail.replace(self._api_key, "[REDACTED]")
        return detail

    def _pick_client_index(self) -> int:
        n = len(self._clients)
        if n == 1:
            return 0
        start = self._rr_cursor % n
        best = start
        best_load = self._inflight[start]
        for offset in range(1, n):
            idx = (start + offset) % n
            load = self._inflight[idx]
            if load < best_load:
                best = idx
                best_load = load
        self._rr_cursor = (best + 1) % n
        return best

    async def start(self) -> None:
        """Verify all configured worker endpoints with a real short-audio probe."""
        self._ensure_open()
        probe = Clip(
            id=0,
            start_sample=0,
            end_sample=PROBE_SAMPLES,
            pcm=np.zeros(PROBE_SAMPLES, dtype=np.float32),
            language=None,
        )
        if len(self._clients) == 1:
            await self._decode_one(probe, timeout=self._probe_timeout, client_index=0)
            return
        await asyncio.gather(
            *(
                self._decode_one(probe, timeout=self._probe_timeout, client_index=i)
                for i in range(len(self._clients))
            )
        )

    async def healthy(self) -> bool:
        """Lightweight liveness check that does not occupy the inference queue."""
        if self._closed:
            return False

        async def _check(client: httpx.AsyncClient) -> bool:
            try:
                response = await client.get(HEALTH_PATH, timeout=self._health_timeout)
            except httpx.HTTPError:
                return False
            return response.status_code == 200

        if len(self._clients) == 1:
            return await _check(self._clients[0])
        results = await asyncio.gather(*(_check(c) for c in self._clients))
        return any(results)

    async def decode_batch(self, clips: list[Clip]) -> list[Hypothesis]:
        """Decode clips with bounded concurrency while strictly preserving input order."""
        self._ensure_open()
        if not clips:
            return []

        if len({clip.id for clip in clips}) != len(clips):
            raise ValueError("Duplicate clip ids in decode_batch")

        if len(clips) == 1:
            clip = clips[0]
            hyp = await self._decode_one(clip)
            if hyp.id != clip.id:
                raise BackendError(f"Clip id mismatch: expected {clip.id}, got {hyp.id}")
            return [hyp]

        results: list[Hypothesis | None] = [None] * len(clips)

        async def _run_indexed(index: int, clip: Clip) -> None:
            results[index] = await self._decode_one(clip)

        tasks = [asyncio.create_task(_run_indexed(index, clip)) for index, clip in enumerate(clips)]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        hypotheses: list[Hypothesis] = []
        for clip, hyp in zip(clips, results, strict=True):
            if hyp is None or hyp.id != clip.id:
                raise BackendError(f"Clip id mismatch for clip {clip.id}")
            hypotheses.append(hyp)
        return hypotheses

    async def _decode_one(
        self,
        clip: Clip,
        *,
        timeout: float | httpx.Timeout | None = None,
        client_index: int | None = None,
    ) -> Hypothesis:
        self._ensure_open()
        if len(clip.pcm) >= _WAV_ENCODE_THREAD_THRESHOLD:
            wav_bytes = await asyncio.to_thread(_encode_wav_pcm16, clip.pcm)
        else:
            wav_bytes = _encode_wav_pcm16(clip.pcm)
        data: dict[str, str] = {
            "model": VLLM_MODEL,
            "response_format": "json",
        }
        if clip.language is not None:
            data["language"] = clip.language

        files = {"file": ("clip.wav", wav_bytes, "audio/wav")}
        request_kwargs: dict[str, object] = {"data": data, "files": files}
        if timeout is not None:
            request_kwargs["timeout"] = timeout

        async with self._semaphore:
            self._ensure_open()
            idx = self._pick_client_index() if client_index is None else client_index
            client = self._clients[idx]
            self._inflight[idx] += 1
            try:
                async with client.stream(
                    "POST",
                    TRANSCRIPTIONS_PATH,
                    **request_kwargs,
                ) as response:
                    if response.status_code != 200:
                        raw_err = await _read_error_snippet(response)
                        detail = self._sanitize_detail(raw_err)
                        suffix = f": {detail}" if detail else ""
                        raise BackendError(
                            f"vLLM transcription failed with HTTP {response.status_code}{suffix}"
                        )
                    body = await _read_limited_body(response, self._max_response_bytes)
            except BackendError:
                raise
            except httpx.TimeoutException as exc:
                raise BackendError("vLLM transcription timed out") from exc
            except httpx.HTTPError as exc:
                raise BackendError(f"vLLM HTTP request failed: {type(exc).__name__}") from exc
            finally:
                self._inflight[idx] -= 1

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackendError("vLLM returned invalid JSON payload") from exc

        if not isinstance(payload, dict):
            raise BackendError("vLLM response JSON must be an object")

        text = payload.get("text")
        if not isinstance(text, str):
            raise BackendError('vLLM response JSON missing string "text" field')

        finish_reason = _parse_finish_reason(payload.get("finish_reason"))
        return Hypothesis(id=clip.id, text=text, finish_reason=finish_reason)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await asyncio.gather(*(client.aclose() for client in self._clients))
