"""Remote HTTP + WebSocket adapter targeting the internal Nemotron diarizer service."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from contextlib import suppress
from urllib.parse import urlparse, urlunparse

import httpx
import numpy as np
from websockets.asyncio.client import connect as ws_connect

from .protocol import DiarizerError, SpeakerSpan

logger = logging.getLogger(__name__)

HEALTH_PATH = "health"
DIARIZE_PATH = "v1/diarize"
STREAM_PATH = "/v1/diarize/stream"
DEFAULT_TIMEOUT = 180.0
DEFAULT_HEALTH_TIMEOUT = 5.0
DEFAULT_WS_CONNECT_TIMEOUT = 5.0
DEFAULT_WS_FINISH_TIMEOUT = 30.0


def _normalize_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid DIARIZER_URL: {base_url!r}")
    return cleaned


def _to_ws_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    ws_scheme = "wss" if parsed.scheme == "https" else "ws"
    prefix = parsed.path.rstrip("/")
    return urlunparse((ws_scheme, parsed.netloc, f"{prefix}{STREAM_PATH}", "", "", ""))


def _float32_to_pcm16_bytes(pcm: np.ndarray) -> bytes:
    arr = np.asarray(pcm, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise DiarizerError("Audio contains non-finite samples")
    clipped = np.clip(arr, -1.0, 1.0)
    return np.rint(clipped * 32767.0).astype("<i2").tobytes()


class HttpDiarizerStream:
    """Best-effort WebSocket client for one realtime diarization session."""

    def __init__(
        self,
        ws_url: str,
        headers: dict[str, str],
        *,
        connect_timeout: float = DEFAULT_WS_CONNECT_TIMEOUT,
        finish_timeout: float = DEFAULT_WS_FINISH_TIMEOUT,
    ) -> None:
        self._ws_url = ws_url
        self._headers = headers
        self._connect_timeout = connect_timeout
        self._finish_timeout = finish_timeout
        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._ready: deque[tuple[int, str | None]] = deque()
        self._tracked: deque[int] = deque()
        self._emitted_ids: set[int] = set()
        self._done_event = asyncio.Event()
        self._failed = False
        self._closed = False
        self._send_lock = asyncio.Lock()

    async def _ensure_connected(self) -> bool:
        if self._failed or self._closed:
            return False
        if self._ws is not None:
            return True
        try:
            ws = await ws_connect(
                self._ws_url,
                additional_headers=self._headers or None,
                open_timeout=self._connect_timeout,
                close_timeout=2.0,
                max_size=1_048_576,
                proxy=None,
            )
            raw = await asyncio.wait_for(ws.recv(), timeout=self._connect_timeout)
            msg = json.loads(raw) if isinstance(raw, str) else None
            if not isinstance(msg, dict) or msg.get("type") != "ready":
                await ws.close()
                raise RuntimeError("Unexpected diarizer handshake")
            self._ws = ws
            self._recv_task = asyncio.create_task(self._recv_loop())
            return True
        except Exception:
            logger.warning("Realtime diarizer stream unavailable; continuing without speakers")
            self._mark_failed()
            return False

    def _mark_failed(self) -> None:
        self._failed = True
        self._done_event.set()
        while self._tracked:
            seg_id = self._tracked.popleft()
            if seg_id not in self._emitted_ids:
                self._emitted_ids.add(seg_id)
                self._ready.append((seg_id, None))

    async def _recv_loop(self) -> None:
        ws = self._ws
        if ws is None:
            return
        try:
            async for raw in ws:
                if not isinstance(raw, str):
                    continue
                msg = json.loads(raw)
                if not isinstance(msg, dict):
                    continue
                msg_type = msg.get("type")
                if msg_type == "speaker":
                    seg_id = msg.get("id")
                    speaker = msg.get("speaker")
                    if isinstance(seg_id, int) and not isinstance(seg_id, bool):
                        if seg_id not in self._emitted_ids:
                            self._emitted_ids.add(seg_id)
                            self._ready.append(
                                (seg_id, speaker if isinstance(speaker, str) else None)
                            )
                elif msg_type == "done":
                    self._done_event.set()
                    return
                elif msg_type == "error":
                    logger.warning("Diarizer stream error: %s", msg.get("code"))
                    self._mark_failed()
                    return
        except asyncio.CancelledError:
            return
        except Exception:
            logger.warning("Diarizer stream disconnected; degrading remaining labels")
            self._mark_failed()
        finally:
            self._done_event.set()

    async def feed(self, pcm: np.ndarray) -> None:
        if self._failed or self._closed or len(pcm) == 0:
            return
        async with self._send_lock:
            if not await self._ensure_connected():
                return
            assert self._ws is not None
            try:
                await self._ws.send(_float32_to_pcm16_bytes(pcm))
            except Exception:
                logger.warning("Failed sending audio to diarizer stream; degrading")
                self._mark_failed()

    async def track(self, segment_id: int, start_sample: int, end_sample: int) -> None:
        if self._closed:
            return
        if self._failed:
            if segment_id not in self._emitted_ids:
                self._emitted_ids.add(segment_id)
                self._ready.append((segment_id, None))
            return
        self._tracked.append(segment_id)
        async with self._send_lock:
            if not await self._ensure_connected():
                return
            assert self._ws is not None
            try:
                await self._ws.send(
                    json.dumps(
                        {
                            "type": "track",
                            "id": segment_id,
                            "start_sample": int(start_sample),
                            "end_sample": int(end_sample),
                        }
                    )
                )
            except Exception:
                logger.warning("Failed tracking utterance on diarizer stream; degrading")
                self._mark_failed()

    def drain_ready(self) -> list[tuple[int, str | None]]:
        out: list[tuple[int, str | None]] = []
        while self._ready:
            out.append(self._ready.popleft())
        return out

    async def finish(self) -> list[tuple[int, str | None]]:
        if self._closed:
            return self.drain_ready()
        if self._ws is not None and not self._failed:
            async with self._send_lock:
                if self._ws is not None and not self._failed:
                    try:
                        await self._ws.send(json.dumps({"type": "end"}))
                    except Exception:
                        self._mark_failed()
            if not self._failed:
                try:
                    await asyncio.wait_for(self._done_event.wait(), timeout=self._finish_timeout)
                except TimeoutError:
                    logger.warning("Diarizer stream finish timed out; degrading remaining labels")
                    self._mark_failed()
        self._mark_failed()
        await self.close()
        return self.drain_ready()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._done_event.set()
        if self._recv_task is not None:
            self._recv_task.cancel()
            with suppress(Exception):
                await self._recv_task
            self._recv_task = None
        if self._ws is not None:
            with suppress(Exception):
                await self._ws.close()
            self._ws = None


class HttpDiarizer:
    """Async HTTP + WS client adapter for the internal CPU diarizer container."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float | httpx.Timeout = DEFAULT_TIMEOUT,
        health_timeout: float = DEFAULT_HEALTH_TIMEOUT,
        max_concurrency: int = 4,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self._base_url = _normalize_base_url(base_url)
        self._ws_url = _to_ws_url(self._base_url)
        self._api_key = api_key.strip()
        self._headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        self._health_timeout = health_timeout
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._closed = False
        self._client = httpx.AsyncClient(
            base_url=f"{self._base_url}/",
            headers=self._headers,
            timeout=timeout,
            transport=transport,
            trust_env=False,
            follow_redirects=False,
        )

    async def start(self) -> None:
        # Diarizer health is probed asynchronously; do not block ASR gateway startup if warming up.
        return

    async def healthy(self) -> bool:
        if self._closed:
            return False
        try:
            response = await self._client.get(HEALTH_PATH, timeout=self._health_timeout)
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    async def diarize(self, pcm: np.ndarray) -> list[SpeakerSpan]:
        if self._closed:
            raise DiarizerError("HttpDiarizer is closed")
        if len(pcm) == 0:
            return []
        raw = _float32_to_pcm16_bytes(pcm)
        async with self._semaphore:
            try:
                response = await self._client.post(
                    DIARIZE_PATH,
                    content=raw,
                    headers={"Content-Type": "application/octet-stream"},
                )
            except httpx.TimeoutException as exc:
                raise DiarizerError("Speaker diarization timed out") from exc
            except httpx.HTTPError as exc:
                raise DiarizerError(
                    f"Speaker diarization request failed: {type(exc).__name__}"
                ) from exc

        if response.status_code == 429:
            raise DiarizerError("Speaker diarizer is busy")
        if response.status_code != 200:
            raise DiarizerError(f"Speaker diarizer failed with HTTP {response.status_code}")

        try:
            data = response.json()
        except ValueError as exc:
            raise DiarizerError("Speaker diarizer returned invalid JSON") from exc

        raw_segments = data.get("segments") if isinstance(data, dict) else None
        if not isinstance(raw_segments, list):
            raise DiarizerError("Speaker diarizer response missing segments list")

        spans: list[SpeakerSpan] = []
        for item in raw_segments:
            if not isinstance(item, dict):
                continue
            start_s = item.get("start_sample")
            end_s = item.get("end_sample")
            speaker = item.get("speaker")
            conf = item.get("confidence", 1.0)
            if (
                isinstance(start_s, int)
                and isinstance(end_s, int)
                and isinstance(speaker, str)
                and end_s > start_s
            ):
                spans.append(SpeakerSpan(start_s, end_s, speaker, float(conf)))
        return spans

    def open_stream(self) -> HttpDiarizerStream:
        return HttpDiarizerStream(self._ws_url, dict(self._headers))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._client.aclose()
